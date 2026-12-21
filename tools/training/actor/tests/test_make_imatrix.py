import json
import pathlib
import sys
import tempfile
import unittest

HERE = pathlib.Path(__file__).resolve().parent
TRAINING = HERE.parents[1]
if str(TRAINING) not in sys.path:
    sys.path.insert(0, str(TRAINING))

import make_imatrix as mi  # noqa: E402


class MakeImatrixTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.base = pathlib.Path(self.tmp.name)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def _jsonl(self, path: pathlib.Path, rows: list[dict]) -> pathlib.Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("".join(json.dumps(r) + "\n" for r in rows))
        return path

    def test_row_text_formats(self) -> None:
        self.assertEqual(mi.row_text({"messages": [{"role": "user", "content": "open files"},
                                                   {"role": "assistant", "content": [{"type": "image"}, {"type": "text", "text": "click(1,2)"}]}]}),
                         "open files\nclick(1,2)")
        self.assertEqual(mi.row_text({"conversations": [{"from": "human", "value": "a"}, {"from": "gpt", "value": "b"}]}), "a\nb")
        self.assertEqual(mi.row_text({"prompt": "p", "completion": "c"}), "p\nc")
        self.assertEqual(mi.row_text({"system": "sys", "user": "GOAL: x", "text": "x", "answer": "{}"}),
                         "sys\nGOAL: x\n{}")
        self.assertEqual(mi.row_text({"text": "only text"}), "only text")

    def test_calibration_skips_eval_rows(self) -> None:
        src = self._jsonl(self.base / "train.jsonl", [
            {"messages": [{"role": "user", "content": "train row"}]},
            {"messages": [{"role": "user", "content": "held out"}], "EVAL_ONLY": True},
        ])
        out = self.base / "calib.txt"
        rep = mi.build_calibration([src], out)
        self.assertEqual(rep["rows"], 1)
        self.assertEqual(rep["skipped_eval_rows"], 1)
        self.assertNotIn("held out", out.read_text())

    def test_refuses_eval_only_tree(self) -> None:
        bench = self.base / "bench"
        src = self._jsonl(bench / "sub" / "rows.jsonl", [{"text": "benchmark item"}])
        (bench / ".EVAL_ONLY").write_text("")
        with self.assertRaises(ValueError):
            mi.build_calibration([src], self.base / "calib.txt")
        calib = bench / "calib.txt"
        calib.write_text("x")
        with self.assertRaises(ValueError):
            mi.run_imatrix(None, self.base / "m.gguf", calib, self.base / "m.imatrix")

    def test_quantize_argv_with_and_without_imatrix(self) -> None:
        src, dst = pathlib.Path("m-f16.gguf"), pathlib.Path("m-Q4_K_M.gguf")
        self.assertEqual(mi.quantize_argv("llama-quantize", src, dst, "Q4_K_M", 4),
                         ["llama-quantize", "m-f16.gguf", "m-Q4_K_M.gguf", "Q4_K_M", "4"])
        self.assertEqual(mi.quantize_argv("llama-quantize", src, dst, "IQ4_XS", 4, pathlib.Path("m.imatrix")),
                         ["llama-quantize", "--imatrix", "m.imatrix", "m-f16.gguf", "m-Q4_K_M.gguf", "IQ4_XS", "4"])


if __name__ == "__main__":
    unittest.main()
