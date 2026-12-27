"""Unit tests for tools/training/scratch/sft_s2_scratch.py (no torch needed)."""
from __future__ import annotations

import importlib.util
import pathlib
import sys
import tempfile
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import sft_s2_scratch as S  # noqa: E402

PLANNER = "You plan tasks for Obuntu Pilot, which controls a Linux desktop."


def row(system=PLANNER, source="gen_plans", user="Goal: lock my screen", answer='{"steps": []}'):
    return {"messages": [{"role": "system", "content": system}, {"role": "user", "content": user},
                         {"role": "assistant", "content": answer}], "source": source}


class FakeTok:
    """One id per character, eos = 2: enough to check the prompt mask."""
    eos_token_id = 2

    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": [100 + ord(c) % 50 for c in text]}


class SftRowsTests(unittest.TestCase):
    def test_keeps_planner_rows_only(self) -> None:
        self.assertTrue(S.keep_row(row()))
        self.assertFalse(S.keep_row(row(system="You are a function-calling assistant.")))
        self.assertFalse(S.keep_row(row(source="toolace")))
        self.assertFalse(S.keep_row({"messages": [{"role": "user", "content": "x"}]}))

    def test_prompt_is_masked_and_eos_ends_the_answer(self) -> None:
        ids, n_prompt = S.encode_row(FakeTok(), row(user="Goal: a", answer="{}"))
        self.assertEqual(n_prompt, len("<|user|>\nGoal: a\n<|assistant|>\n"))
        self.assertEqual(len(ids), n_prompt + len("{}") + 1)
        self.assertEqual(ids[-1], 2)

    def test_batches_cover_every_example_once(self) -> None:
        ex = [([1] * n, 0) for n in (5, 1, 9, 3, 7, 2, 8)]
        got = sorted(i for g in S.batches(ex, 3, seed=0) for i in g)
        self.assertEqual(got, list(range(len(ex))))
        self.assertEqual(S.batches(ex, 3, seed=1), S.batches(ex, 3, seed=1))

    def test_micro_rows_cover_the_batch_within_the_budget(self) -> None:
        self.assertEqual(S.micro_rows(16, 1024, 4096), [slice(0, 4), slice(4, 8), slice(8, 12), slice(12, 16)])
        self.assertEqual(S.micro_rows(3, 5000, 4096), [slice(0, 1), slice(1, 2), slice(2, 3)])
        self.assertEqual(S.micro_rows(5, 10, 4096), [slice(0, 5)])

    def test_eval_only_marker_is_refused(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            p = pathlib.Path(d) / "sets" / "train.jsonl"
            p.parent.mkdir()
            p.write_text("")
            self.assertFalse(S.eval_only(p))
            (pathlib.Path(d) / ".EVAL_ONLY").write_text("")
            self.assertTrue(S.eval_only(p))

    @unittest.skipUnless(importlib.util.find_spec("jinja2"), "jinja2 not installed")
    def test_chat_template_renders_the_training_format(self) -> None:
        import jinja2
        t = jinja2.Template(S.CHAT_TEMPLATE)
        msgs = [{"role": "system", "content": "ignored"}, {"role": "user", "content": "Goal: a"}]
        self.assertEqual(t.render(messages=msgs, add_generation_prompt=True), "<|user|>\nGoal: a\n<|assistant|>\n")
        full = msgs + [{"role": "assistant", "content": "{}"}]
        self.assertEqual(t.render(messages=full, add_generation_prompt=False),
                         "<|user|>\nGoal: a\n<|assistant|>\n{}<|eos|>")


if __name__ == "__main__":
    unittest.main()
