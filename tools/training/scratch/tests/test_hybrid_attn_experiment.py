"""Unit tests for tools/training/scratch/hybrid_attn_experiment.py (O(1) KV-cache GLA hybrid)."""
from __future__ import annotations

import importlib.util
import pathlib
import sys
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import hybrid_attn_experiment as HA  # noqa: E402

HAS_TORCH_TF = (
    importlib.util.find_spec("torch") is not None
    and importlib.util.find_spec("transformers") is not None
)


class HybridAttnExperimentTests(unittest.TestCase):
    def test_layer_split_and_kv_cache_accounting(self) -> None:
        self.assertEqual(HA.linear_layer_indices(6, full_every=3), (0, 1, 3, 4))
        self.assertEqual(HA.linear_layer_indices(12, full_every=4), (0, 1, 2, 4, 5, 6, 8, 9, 10))
        kv_pure = HA.kv_cache_bytes(n_full_layers=6, n_linear_layers=0, heads=4, kv_heads=2, head_dim=64, seq_len=4096)
        kv_hyb = HA.kv_cache_bytes(n_full_layers=2, n_linear_layers=4, heads=4, kv_heads=2, head_dim=64, seq_len=4096)
        self.assertEqual(kv_pure["compression_ratio"], 1.0)
        self.assertGreater(kv_hyb["compression_ratio"], 2.0)
        # Linear state size is O(1): unchanged from 4k to 32k context
        kv_hyb_32k = HA.kv_cache_bytes(n_full_layers=2, n_linear_layers=4, heads=4, kv_heads=2, head_dim=64, seq_len=32768)
        self.assertEqual(kv_hyb["linear_state_bytes"], kv_hyb_32k["linear_state_bytes"])

    @unittest.skipUnless(HAS_TORCH_TF, "torch/transformers not installed")
    def test_gla_causality_and_hybrid_llama_forward_backward(self) -> None:
        import torch
        from transformers import LlamaConfig, LlamaForCausalLM

        gla = HA.GatedLinearAttention(hidden_size=32, num_heads=4)
        x1 = torch.randn(1, 8, 32)
        x2 = x1.clone()
        x2[:, 5:, :] = torch.randn(1, 3, 32)
        y1, _ = gla(x1)
        y2, _ = gla(x2)
        # Strict causality: changing tokens >= 5 must not affect outputs at positions < 5
        self.assertTrue(torch.allclose(y1[:, :5, :], y2[:, :5, :], atol=1e-5))

        cfg = LlamaConfig(
            vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=6,
            num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=64,
            rms_norm_eps=1e-5, tie_word_embeddings=True,
        )
        lm = LlamaForCausalLM(cfg)
        lin_idx = HA.convert_llama_to_hybrid(lm, full_every=3)
        self.assertEqual(lin_idx, (0, 1, 3, 4))
        ids = torch.randint(0, 64, (2, 12))
        logits = lm(input_ids=ids).logits
        self.assertEqual(tuple(logits.shape), (2, 12, 64))
        logits.sum().backward()
        self.assertIsNotNone(lm.model.layers[0].self_attn.g_proj.weight.grad)


if __name__ == "__main__":
    unittest.main()
