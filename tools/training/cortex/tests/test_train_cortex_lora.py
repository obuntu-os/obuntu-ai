#!/usr/bin/env python3
"""Unit tests for tools/training/cortex/train_cortex_lora.py."""
from __future__ import annotations

import pathlib
import sys
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "tools" / "training" / "cortex"))
import train_cortex_lora as tc  # noqa: E402


class TrainCortexLoraTests(unittest.TestCase):
    def test_iter_step_groups_keeps_partial_tail(self):
        examples = [{"input_ids": [1] * (10 + i), "labels": [1] * (10 + i)} for i in range(5)]
        groups = tc.iter_step_groups(examples, grad_accum=4, seed=1)
        self.assertEqual(sorted(len(g) for g in groups), [1, 4])

    def test_pad_micro_batch(self):
        ids, mask, lbl = tc.pad_micro_batch(
            [
                {"input_ids": [1, 2], "labels": [-100, 2]},
                {"input_ids": [3, 4, 5, 6], "labels": [-100, -100, 5, 6]},
            ],
            pad_id=0,
        )
        self.assertEqual(ids, [[1, 2, 0, 0], [3, 4, 5, 6]])
        self.assertEqual(mask, [[1, 1, 0, 0], [1, 1, 1, 1]])
        self.assertEqual(lbl, [[-100, 2, -100, -100], [-100, -100, 5, 6]])

    def test_train_epochs_applies_final_partial_group(self):
        try:
            import torch
            import torch.nn as nn
        except ImportError:
            self.skipTest("torch not installed")

        class TinyLM(nn.Module):
            def __init__(self):
                super().__init__()
                self.emb = nn.Embedding(16, 8)
                self.head = nn.Linear(8, 16)

            def forward(self, input_ids, attention_mask=None, labels=None):
                logits = self.head(self.emb(input_ids))
                loss = nn.functional.cross_entropy(logits.reshape(-1, 16), labels.reshape(-1), ignore_index=-100)
                return type("Out", (), {"loss": loss})()

        torch.manual_seed(0)
        model = TinyLM()
        before = model.head.weight.detach().clone()
        opt = torch.optim.SGD(model.parameters(), lr=0.1)
        # 3 examples with grad_accum=8 -> fewer than one full group, must still step!
        examples = [
            {"input_ids": [1, 2, 3], "labels": [-100, 2, 3]},
            {"input_ids": [4, 5, 6, 7], "labels": [-100, -100, 6, 7]},
            {"input_ids": [2, 3], "labels": [-100, 3]},
        ]
        steps, _, paused = tc.train_epochs(
            model,
            opt,
            examples,
            epochs=1,
            grad_accum=8,
            micro_bs=2,
            pad_id=0,
            lr=0.1,
            seed=0,
            device=torch.device("cpu"),
            dtype=torch.float32,
        )
        self.assertEqual(steps, 1)
        self.assertFalse(paused)
        self.assertFalse(torch.allclose(before, model.head.weight))

    def test_assistant_only_ce_loss_matches_full_causal_loss_and_grads(self):
        try:
            import torch
            import torch.nn as nn
        except ImportError:
            self.skipTest("torch not installed")

        class Backbone(nn.Module):
            def __init__(self):
                super().__init__()
                self.emb = nn.Embedding(24, 8)
                self.proj = nn.Linear(8, 8)

            def forward(self, input_ids, attention_mask=None, use_cache=False):
                return (self.proj(self.emb(input_ids)),)

        class SplitCausalLM(nn.Module):
            def __init__(self):
                super().__init__()
                self.model = Backbone()
                self.lm_head = nn.Linear(8, 24, bias=False)

        torch.manual_seed(7)
        m1 = SplitCausalLM()
        m2 = SplitCausalLM()
        m2.load_state_dict(m1.state_dict())

        ids = torch.tensor([[1, 2, 3, 4, 5, 6], [7, 8, 9, 10, 0, 0]], dtype=torch.long)
        mask = torch.tensor([[1, 1, 1, 1, 1, 1], [1, 1, 1, 1, 0, 0]], dtype=torch.long)
        lbl = torch.tensor([[-100, -100, -100, 4, 5, 6], [-100, -100, 9, 10, -100, -100]], dtype=torch.long)

        # Reference full-sequence causal loss
        h_ref = m1.model(ids, attention_mask=mask)[0]
        logits_ref = m1.lm_head(h_ref[:, :-1, :]).float()
        loss_ref = nn.functional.cross_entropy(logits_ref.reshape(-1, 24), lbl[:, 1:].reshape(-1), ignore_index=-100)
        loss_ref.backward()

        # Assistant-only sliced loss
        loss_fast = tc.assistant_only_ce_loss(m2, ids, mask, lbl)
        loss_fast.backward()

        self.assertTrue(torch.allclose(loss_ref, loss_fast, atol=1e-6))
        for (n1, p1), (_, p2) in zip(m1.named_parameters(), m2.named_parameters()):
            self.assertTrue(torch.allclose(p1.grad, p2.grad, atol=1e-6), f"grad mismatch on {n1}")


if __name__ == "__main__":
    unittest.main()
