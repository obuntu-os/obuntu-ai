"""Unit tests for tools/training/scratch/qat_experiment.py (BitNet b1.58 & ParetoQ 2-bit STE QAT)."""
from __future__ import annotations

import importlib.util
import pathlib
import sys
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import qat_experiment as QE  # noqa: E402

HAS_TORCH_TF = (
    importlib.util.find_spec("torch") is not None
    and importlib.util.find_spec("transformers") is not None
)


class QatExperimentTests(unittest.TestCase):
    def test_weight_footprint_accounting(self) -> None:
        bf = QE.estimate_weight_bytes(4_000_000, 10_000_000, 10_000, "bf16")
        p2 = QE.estimate_weight_bytes(4_000_000, 10_000_000, 10_000, "paretoq-2bit")
        b1 = QE.estimate_weight_bytes(4_000_000, 10_000_000, 10_000, "bitnet-1.58")
        self.assertGreater(bf["linear_bytes"], p2["linear_bytes"] * 7)
        self.assertGreater(p2["linear_bytes"], b1["linear_bytes"])
        self.assertLess(b1["effective_bits_per_param"], bf["effective_bits_per_param"])

    @unittest.skipUnless(HAS_TORCH_TF, "torch/transformers not installed")
    def test_quantizers_and_ste_gradients(self) -> None:
        import torch
        from transformers import LlamaConfig, LlamaForCausalLM

        w = torch.randn(16, 16, requires_grad=True)
        wb = QE.quantize_bitnet_158(w)
        # Unique magnitudes after dividing by absmean should be in {-1, 0, +1}
        gamma = w.detach().abs().mean().clamp(min=1e-5)
        levels = torch.round(wb.detach() / gamma).unique().tolist()
        self.assertTrue(set(levels).issubset({-1.0, 0.0, 1.0}))
        wb.sum().backward()
        self.assertIsNotNone(w.grad)

        w2 = torch.randn(16, 16, requires_grad=True)
        s = torch.tensor(0.5, requires_grad=True)
        wp = QE.quantize_paretoq_2bit(w2, s)
        levels2 = (wp.detach() / s.detach()).unique().tolist()
        self.assertLessEqual(len(levels2), 4)
        wp.sum().backward()
        self.assertIsNotNone(w2.grad)
        self.assertIsNotNone(s.grad)

        cfg = LlamaConfig(
            vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
            num_attention_heads=2, num_key_value_heads=2, max_position_embeddings=64,
            rms_norm_eps=1e-5, tie_word_embeddings=True,
        )
        for mode in ("paretoq-2bit", "bitnet-1.58"):
            lm = LlamaForCausalLM(cfg)
            replaced, lin_params = QE.convert_llama_to_qat(lm, mode)
            self.assertEqual(replaced, 14)  # 2 layers * 7 linear projections
            self.assertGreater(lin_params, 0)
            x = torch.randint(0, 64, (2, 8))
            out = lm(input_ids=x).logits
            self.assertEqual(tuple(out.shape), (2, 8, 64))
            out.sum().backward()


if __name__ == "__main__":
    unittest.main()
