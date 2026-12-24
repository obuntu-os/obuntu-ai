"""Unit tests for tools/training/scratch/loop_experiment.py (Experiment 4: GLM-5.4 damp-gated loop)."""
from __future__ import annotations

import importlib.util
import math
import pathlib
import sys
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import loop_experiment as LE  # noqa: E402

HAS_TORCH_TF = (
    importlib.util.find_spec("torch") is not None
    and importlib.util.find_spec("transformers") is not None
)


class LoopExperimentTests(unittest.TestCase):
    def test_loop_split_math_and_init_bias(self) -> None:
        self.assertEqual(LE.loop_effective_layers(6, 2, 2, 2), 8)
        self.assertEqual(LE.loop_effective_layers(78, 26, 28, 2), 106)
        self.assertAlmostEqual(LE.damp_gate_init_bias(2), 0.0, places=9)
        self.assertAlmostEqual(LE.damp_gate_init_bias(3), -math.log(2), places=9)
        with self.assertRaises(ValueError):
            LE.loop_effective_layers(6, 4, 3, 2)

    @unittest.skipUnless(HAS_TORCH_TF, "torch/transformers not installed")
    def test_cli_help_does_not_crash(self) -> None:
        with self.assertRaises(SystemExit) as cm:
            LE.main(["--help"])
        self.assertEqual(cm.exception.code, 0)

    @unittest.skipUnless(HAS_TORCH_TF, "torch/transformers not installed")
    def test_damp_gate_init_matches_glm54(self) -> None:
        import torch

        g2 = LE.DampGate(hidden_size=32, cycles=2)
        x0 = torch.randn(2, 5, 32)
        h = torch.randn(2, 5, 32)
        out = g2(x0, h)
        # Weight=0, bias=-log(2-1)=0 => sigmoid(0)=0.5 => exact midpoint between x0 and h
        self.assertAlmostEqual(g2.last_mean_beta, 0.5, places=5)
        self.assertTrue(torch.allclose(out, 0.5 * (x0 + h), atol=1e-5))

        g3 = LE.DampGate(hidden_size=32, cycles=3)
        _ = g3(x0, h)
        self.assertAlmostEqual(g3.last_mean_beta, 1.0 / 3.0, places=4)

    @unittest.skipUnless(HAS_TORCH_TF, "torch/transformers not installed")
    def test_looped_llama_forward_backward_and_flops(self) -> None:
        import torch
        from transformers import LlamaConfig, LlamaForCausalLM

        cfg = LlamaConfig(
            vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=6,
            num_attention_heads=2, num_key_value_heads=2, max_position_embeddings=64,
            rms_norm_eps=1e-5, tie_word_embeddings=True,
        )
        lm = LlamaForCausalLM(cfg)
        n_dense = sum(p.numel() for p in lm.parameters())
        looped = LE.LoopedLlama(lm, prelude=2, loop=2, cycles=2, gated=True)
        self.assertEqual(looped.effective_layers, 8)
        self.assertGreater(looped.flop_params(), n_dense)
        # Physical parameters only grow by the two tiny DampGate modules
        self.assertLess(looped.physical_params() - n_dense, 200)

        x = torch.randint(0, 64, (2, 10))
        logits = looped(x)
        self.assertEqual(tuple(logits.shape), (2, 10, 64))
        logits.sum().backward()
        # Shared loop layers and gates both receive gradients
        self.assertIsNotNone(looped.gates[0].proj.weight.grad)
        self.assertIsNotNone(looped.lm.model.layers[2].mlp.down_proj.weight.grad)

        # Ungated control also runs cleanly
        nogate = LE.LoopedLlama(LlamaForCausalLM(cfg), prelude=2, loop=2, cycles=2, gated=False)
        self.assertEqual(nogate.gate_means(), [])
        self.assertEqual(tuple(nogate(x).shape), (2, 10, 64))


if __name__ == "__main__":
    unittest.main()
