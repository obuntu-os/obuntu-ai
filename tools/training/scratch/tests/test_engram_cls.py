"""Unit tests for tools/training/scratch/engram_cls_experiment.py (Experiment 3)."""
from __future__ import annotations

import importlib.util
import json
import pathlib
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import engram as E  # noqa: E402
import engram_cls_experiment as EC  # noqa: E402

HAS_TORCH_TF = (
    importlib.util.find_spec("torch") is not None
    and importlib.util.find_spec("transformers") is not None
)


class EngramClsExperimentTests(unittest.TestCase):
    def test_row_to_domain_text_and_window_sampling(self) -> None:
        self.assertEqual(EC.row_to_domain_text({"text": "hello world"}), "hello world")
        self.assertIn("open files", EC.row_to_domain_text({"user": "open files", "answer": '{"action":"open_app"}'}))
        arr = np.arange(500, dtype=np.uint16)
        ws = EC.sample_windows(arr, seq_len=16, batch_size=4, n_batches=3, seed=0)
        self.assertEqual(len(ws), 3)
        self.assertEqual(ws[0].shape, (4, 16))

    def test_refuses_eval_only_domain_file(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            root = pathlib.Path(d)
            (root / ".EVAL_ONLY").write_text("")
            p = root / "dom.jsonl"
            p.write_text(json.dumps({"text": "x"}) + "\n")
            with self.assertRaises(SystemExit):
                EC.prepare_domain_tokens(p, root / "tok.json", eos_id=2)

    @unittest.skipUnless(HAS_TORCH_TF, "torch/transformers not installed")
    def test_tables_only_and_lora_freeze_masks_and_step(self) -> None:
        import torch
        from transformers import LlamaConfig, LlamaForCausalLM

        cfg_lm = LlamaConfig(
            vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=4,
            num_attention_heads=2, num_key_value_heads=2, max_position_embeddings=64,
            rms_norm_eps=1e-5, tie_word_embeddings=True,
        )
        with tempfile.TemporaryDirectory() as d:
            root = pathlib.Path(d)
            dense_dir = root / "dense"
            (dense_dir / "hf-pretrained").mkdir(parents=True)
            LlamaForCausalLM(cfg_lm).save_pretrained(dense_dir / "hf-pretrained")

            engram_dir = root / "engram"
            (engram_dir / "hf-backbone").mkdir(parents=True)
            lm_e = LlamaForCausalLM(cfg_lm)
            ecfg = E.EngramConfig(hidden_size=32, token_map=tuple(range(64)), layers=(1,),
                                  max_ngram=3, heads=2, head_dim=8, rows_per_head=17, pad_id=0)
            em = E.EngramLlama(lm_e, ecfg)
            em.lm.save_pretrained(engram_dir / "hf-backbone")
            torch.save({"config": ecfg.to_dict(), "ffn": 64,
                        "state_dict": {k: v for k, v in em.state_dict().items() if not k.startswith("lm.")}},
                       engram_dir / "engram.pt")

            # tables-only: 0 dense trainable params, table trainable
            m_to, dp_to, use_t = EC.configure_arm("engram-tables-only", dense_dir, engram_dir)
            self.assertEqual(len(dp_to), 0)
            self.assertTrue(use_t)
            self.assertTrue(m_to.table.weight.requires_grad)
            self.assertTrue(all(not p.requires_grad for p in m_to.lm.parameters()))

            # tables+lora: only LoRA A/B in dense_params, base frozen
            m_tl, dp_tl, use_tl = EC.configure_arm("engram-tables+lora", dense_dir, engram_dir, lora_rank=4)
            self.assertGreater(len(dp_tl), 0)
            self.assertTrue(use_tl)

            # End-to-end 2-step CPU run for tables-only & dense-lora
            old_val = [torch.randint(0, 64, (2, 12))]
            new_val = [torch.randint(0, 64, (2, 12))]
            train_arr = np.random.default_rng(0).integers(0, 64, size=200, dtype=np.uint16)
            for arm in ("dense-lora", "engram-tables-only", "engram-tables+lora"):
                res = EC.run_arm(
                    arm, seed=0, dense_dir=dense_dir, engram_dir=engram_dir,
                    old_val_batches=old_val, new_val_batches=new_val, new_train_arr=train_arr,
                    vocab=64, steps=2, bs=2, seq_len=12, lr=1e-3, table_lr_mult=5.0,
                    lora_rank=4, device="cpu",
                )
                self.assertEqual(res["arm"], arm)
                self.assertTrue(np.isfinite(res["old_loss_after"]))
                self.assertTrue(np.isfinite(res["new_loss_after"]))


if __name__ == "__main__":
    unittest.main()
