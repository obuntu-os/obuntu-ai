"""tools/bench/engine_ab.py end to end, with a fake engine speaking the obuntu-inferd socket protocol."""
from __future__ import annotations

import contextlib
import io
import json
import pathlib
import sys
import tempfile
import unittest

from PIL import Image

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "bench"))
import engine_ab as AB  # noqa: E402

FAKE = '''
import json, socket, struct, sys
sys.path.insert(0, sys.argv[2])
from inferd_client import _recv_exact
s = socket.socket(socket.AF_UNIX); s.bind(sys.argv[1]); s.listen(4)
while True:
    c, _ = s.accept()
    try:
        m = json.loads(_recv_exact(c, struct.unpack("<I", _recv_exact(c, 4))[0]))
        rgb = _recv_exact(c, struct.unpack("<I", _recv_exact(c, 4))[0])
    except ConnectionError:
        continue
    ok = len(rgb) == m["w"] * m["h"] * 3 and m["op"] == "ground"
    call = {"stage": "screen", "cached": False, "image_tokens": 9, "prep_ms": 1, "encode_ms": 2, "image_ms": 3, "text_ms": 4, "decode_ms": 5}
    b = json.dumps({"ok": ok, "x": float(sys.argv[3]), "y": 5, "stages": 1, "ms": 9, "resize_ms": 0, "recv_ms": 0, "calls": [call]}).encode()
    c.sendall(struct.pack("<I", len(b)) + b)
'''


class EngineABTests(unittest.TestCase):
    def test_interleaved_run_and_report(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            t = pathlib.Path(td)
            (t / "fake.py").write_text(FAKE)
            (t / "bench/groundcua-dev").mkdir(parents=True)
            (t / "bench/.EVAL_ONLY").touch()
            Image.new("RGB", (40, 20)).save(t / "a.png")
            row = {"image": str(t / "a.png"), "bbox": [0, 0, 0.5, 1], "kind": "k"}
            (t / "bench/groundcua-dev/dev.jsonl").write_text(
                "".join(json.dumps({**row, "instruction": f"item {i}"}) + "\n" for i in range(4)))
            arm = lambda x: {"kind": "inferd", "cmd": [sys.executable, str(t / "fake.py"), "{sock}", str(ROOT / "inferd"), x]}  # noqa: E731
            (t / "arms.json").write_text(json.dumps({"good": arm("5"), "bad": arm("35")}))
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                AB.main(["--bench-dir", str(t / "bench"), "--shards", "2", "--arms", str(t / "arms.json"), "--out", str(t / "out")])
            good = json.loads((t / "out/good.json").read_text())
            self.assertEqual([r["i"] for r in good["items"]], [0, 1, 2, 3])
            self.assertEqual(good["accuracy"], 1.0)
            self.assertIn("| bad | 4 | 0.00% | 0/4 |", out.getvalue())
            self.assertIn("| good | screen | 4 | 9 | 1.0 | 2.0 | 3.0 | 4.0 | 5.0 |", out.getvalue())

    def test_order_rotates(self) -> None:
        self.assertEqual(AB.rotated(["a", "b", "c"], 1), ["b", "c", "a"])


if __name__ == "__main__":
    unittest.main()
