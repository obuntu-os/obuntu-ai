import json
import pathlib
import sys
import unittest

HERE = pathlib.Path(__file__).resolve().parent
TRAINING = HERE.parents[1]
if str(TRAINING) not in sys.path:
    sys.path.insert(0, str(TRAINING))

import prune_vocab_en as pv  # noqa: E402


class PruneVocabEnTests(unittest.TestCase):
    def _sample_tokenizer_json(self) -> dict:
        b2u = pv.bytes_to_unicode()
        vocab = {}
        # Base 256 single-byte tokens
        for b in range(256):
            vocab[b2u[b]] = b
        # English merges + one CJK merge + one Cyrillic merge
        vocab["cl"] = 256
        vocab["ick"] = 257
        vocab["click"] = 258
        vocab["£5"] = 259  # UTF-8 bytes of £ followed by 5 -> represent in byte-level unicode
        del vocab["£5"]
        pound_tok = "".join(b2u[b] for b in "£".encode("utf-8"))
        cjk_tok = "".join(b2u[b] for b in "设置".encode("utf-8"))
        cyr_tok = "".join(b2u[b] for b in "Привет".encode("utf-8"))
        vocab[pound_tok] = 259
        vocab[cjk_tok] = 260
        vocab[cyr_tok] = 261
        merges = [
            "c l",
            "i c",
            "ic k",
            "cl ick",
            f"{b2u[0xc2]} {b2u[0xa3]}",
        ]
        vocab["ic"] = 262
        added = [
            {"id": 263, "content": "<|im_start|>", "special": True},
            {"id": 264, "content": "<|im_end|>", "special": True},
        ]
        return {
            "version": "1.0",
            "added_tokens": added,
            "model": {"type": "BPE", "vocab": vocab, "merges": merges},
        }

    def test_drops_non_latin_keeps_english_bytes_and_specials(self):
        tj = self._sample_tokenizer_json()
        new_tj, old_ids, mapping = pv.compute_pruned_vocab(tj)
        b2u = pv.bytes_to_unicode()
        pound_tok = "".join(b2u[b] for b in "£".encode("utf-8"))
        cjk_tok = "".join(b2u[b] for b in "设置".encode("utf-8"))
        cyr_tok = "".join(b2u[b] for b in "Привет".encode("utf-8"))

        new_vocab = new_tj["model"]["vocab"]
        self.assertIn("click", new_vocab)
        self.assertIn("cl", new_vocab)
        self.assertIn("ick", new_vocab)
        self.assertIn("ic", new_vocab)
        self.assertIn(pound_tok, new_vocab)
        self.assertNotIn(cjk_tok, new_vocab)
        self.assertNotIn(cyr_tok, new_vocab)

        # Added tokens remapped cleanly and contiguous
        added_ids = {a["content"]: a["id"] for a in new_tj["added_tokens"]}
        self.assertEqual(added_ids["<|im_start|>"], mapping[263])
        self.assertEqual(added_ids["<|im_end|>"], mapping[264])
        self.assertEqual(len(old_ids), len(new_vocab) + 2)
        self.assertEqual(old_ids[mapping[258]], 258)

    def test_config_id_remapping(self):
        cfg = {
            "vocab_size": 151936,
            "eos_token_id": [151645, 151643],
            "vision_start_token_id": 151652,
            "text_config": {"vocab_size": 151936, "bos_token_id": 151643},
        }
        mapping = {151643: 90001, 151645: 90003, 151652: 90010}
        pv._remap_config_dict(cfg, mapping, 90048)
        self.assertEqual(cfg["vocab_size"], 90048)
        self.assertEqual(cfg["eos_token_id"], [90003, 90001])
        self.assertEqual(cfg["vision_start_token_id"], 90010)
        self.assertEqual(cfg["text_config"]["vocab_size"], 90048)
        self.assertEqual(cfg["text_config"]["bos_token_id"], 90001)


if __name__ == "__main__":
    unittest.main()
