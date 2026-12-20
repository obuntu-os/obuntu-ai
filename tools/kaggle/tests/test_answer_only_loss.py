"""The answer-only `logits_to_keep` loss must equal HF's masked `labels=` loss exactly."""
from __future__ import annotations

import unittest

try:
    import torch
    import torch.nn.functional as F
    from transformers import Qwen2Config, Qwen2ForCausalLM
except Exception:  # noqa: BLE001 - CI has no torch
    torch = None


@unittest.skipIf(torch is None, "torch/transformers not installed")
class AnswerOnlyLossTests(unittest.TestCase):
    def test_matches_masked_label_loss(self) -> None:
        torch.manual_seed(0)
        cfg = Qwen2Config(vocab_size=512, hidden_size=64, intermediate_size=128, num_hidden_layers=2,
                          num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=128)
        model = Qwen2ForCausalLM(cfg).eval()
        ids = torch.randint(0, 512, (1, 40))
        n_prompt = 31
        labels = ids.clone()
        labels[:, :n_prompt] = -100
        with torch.no_grad():
            ref = model(input_ids=ids, labels=labels).loss
            k = ids.shape[1] - n_prompt + 1
            logits = model(input_ids=ids, logits_to_keep=k).logits[:, :-1].float()
            ours = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), ids[:, n_prompt:].reshape(-1))
        self.assertEqual(logits.shape[1], ids.shape[1] - n_prompt)
        torch.testing.assert_close(ours, ref, rtol=1e-5, atol=1e-6)


if __name__ == "__main__":
    unittest.main()
