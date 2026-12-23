import random
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import bm25
import facts


class Facts(unittest.TestCase):
    def test_make(self):
        items = facts.make(50)
        self.assertEqual({k: sum(i["kind"] == k for i in items) for k in facts.KINDS}, dict.fromkeys(facts.KINDS, 50))
        self.assertEqual(len({i["question"] for i in items}), 250)
        self.assertEqual(items, facts.make(50))

    def test_paraphrase_shares_no_word(self):
        for i in facts.make(50):
            if i["kind"] == "paraphrase":
                self.assertFalse(set(bm25.words(i["question"])) & set(bm25.words(i["facts"][0])), i)

    def test_plant_keeps_order_and_text(self):
        items, s = facts.make(20), [f"Line {i}." for i in range(300)]
        out = facts.plant(s, items, random.Random(3))
        self.assertEqual([x for x in out if x.startswith("Line")], s)
        for i in items:
            pos = [out.index(f) for f in i["facts"]]
            self.assertEqual(pos, sorted(pos))

    def test_correct(self):
        c = {"kind": "count", "answer": "4"}
        self.assertTrue(facts.correct(c, "Four parcels"))
        self.assertFalse(facts.correct(c, "14"))
        u = {"kind": "update", "answer": "12345"}
        self.assertTrue(facts.correct(u, "It is 12345."))
        self.assertFalse(facts.correct(u, "54321, then 12345"))


class Search(unittest.TestCase):
    def test_finds_rare_word(self):
        docs = [f"plain text number {i}" for i in range(50)] + ["the code for the amber anvil is 7"]
        self.assertEqual(bm25.BM25(docs).top("What is the code for the amber anvil?", 1), [50])

    def test_fuse(self):
        self.assertEqual(bm25.fuse([1, 2, 3], [2, 4])[0], 2)


try:
    import torch
    from transformers import DynamicCache, Qwen2Config, Qwen2ForCausalLM
except ImportError:
    torch = None


@unittest.skipIf(torch is None, "needs torch and transformers")
class Window(unittest.TestCase):
    def test_shift_equals_fresh_positions(self):
        """After forgetting, the first layer's keys are what a fresh pass over the kept tokens gives."""
        import window_recall as w
        torch.manual_seed(0)
        m = Qwen2ForCausalLM(Qwen2Config(vocab_size=50, hidden_size=32, intermediate_size=32, num_hidden_layers=1,
                                         num_attention_heads=4, num_key_value_heads=2)).eval()
        x = torch.randint(0, 50, (1, 20))
        a, b = DynamicCache(), DynamicCache()
        with torch.inference_mode():
            m(input_ids=x, past_key_values=a)
            m(input_ids=torch.cat([x[:, :4], x[:, 11:]], 1), past_key_values=b)
            w.shift(a, 7, w.rotation(m))
        self.assertEqual(a.get_seq_length(), 13)
        self.assertTrue(torch.allclose(a.layers[0].keys, b.layers[0].keys, atol=1e-5))
        self.assertTrue(torch.allclose(a.layers[0].values, b.layers[0].values, atol=1e-6))


if __name__ == "__main__":
    unittest.main()
