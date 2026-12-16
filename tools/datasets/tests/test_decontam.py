"""decontam: evaluation data never reaches a training mix."""
import json
import pathlib
import sys
import tempfile
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import decontam as dc  # noqa: E402


def jl(p, rows):
    p.write_text("".join(json.dumps(r) + "\n" for r in rows))


class Decontam(unittest.TestCase):
    def test_drops_eval_images_texts_and_marked_dirs(self):
        with tempfile.TemporaryDirectory() as d:
            d = pathlib.Path(d)
            ev, tr = d / "eval", d / "train"
            ev.mkdir(); tr.mkdir()
            (ev / "a.png").write_bytes(b"same-pixels")
            (tr / "copy.png").write_bytes(b"same-pixels")          # same image, other name
            (tr / "b.png").write_bytes(b"other")
            jl(ev / "records.jsonl", [{"image": "a.png", "instruction": "Click the Workspace 5 button"}])
            (ev / "EVAL_ONLY").write_text("x")
            jl(tr / "mix.jsonl", [
                {"image": str(tr / "copy.png"), "instruction": "Find Settings"},            # image leak
                {"image": str(tr / "b.png"), "instruction": "click the workspace 5 BUTTON!"},  # text leak
                {"image": str(ev / "a.png"), "instruction": "Something new here"},          # eval dir
                {"image": str(tr / "b.png"), "instruction": "Open the Files app"},          # fine
            ])
            dec = dc.Decontaminator([ev])
            why = [dec.why_drop(r, tr) for r, _ in dc._rows(tr / "mix.jsonl")]
            self.assertEqual(why, ["image", "text", "eval-dir", None])
            self.assertEqual(dc.main(["check", "--train", str(tr / "mix.jsonl"), "--eval", str(ev)]), 1)
            out = d / "clean.jsonl"
            dc.main(["filter", "--train", str(tr / "mix.jsonl"), "--eval", str(ev), "--out", str(out)])
            self.assertEqual(len(out.read_text().splitlines()), 1)

    def test_list_valued_goals(self):
        dec = dc.Decontaminator([])
        dec.texts.add(dc.norm_text("turn the clock to 12 hour"))
        self.assertEqual(dec.why_drop({"goal": ["Switch the bar clock", "Turn the clock to 12-hour"]}, pathlib.Path(".")), "text")

    def test_guard_refuses_eval_dir(self):
        with tempfile.TemporaryDirectory() as d:
            (pathlib.Path(d) / "EVAL_ONLY").write_text("x")
            with self.assertRaises(SystemExit):
                dc.guard_paths([pathlib.Path(d) / "records.jsonl"])

    def test_chat_rows_checked(self):
        dec = dc.Decontaminator([])
        dec.texts.add(dc.norm_text("message the team saying hello"))
        row = {"messages": [{"role": "system", "content": "x"}, {"role": "user", "content": "Message the team, saying hello"}]}
        self.assertEqual(dec.why_drop(row, pathlib.Path(".")), "text")


if __name__ == "__main__":
    unittest.main()
