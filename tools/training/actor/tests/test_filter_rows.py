"""Unit tests for tools/training/actor/filter_rows.py against a fake chat endpoint (pillow only)."""
from __future__ import annotations

import json
import pathlib
import sys
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer

from PIL import Image

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import filter_rows as FR  # noqa: E402


class Fake(BaseHTTPRequestHandler):
    calls = 0

    def do_POST(self) -> None:  # noqa: N802
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        Fake.calls += 1
        text = body["messages"][0]["content"][1]["text"]
        hit = "always" in text or ("sometimes" in text and body["seed"] % 2 == 0)
        out = json.dumps({"choices": [{"message": {"content": "(150, 150)" if hit else "(900, 900)"}}]}).encode()
        self.send_response(200)
        self.send_header("Content-Length", str(len(out)))
        self.end_headers()
        self.wfile.write(out)

    def log_message(self, *a: object) -> None:
        pass


class FilterRowsTests(unittest.TestCase):
    def test_keeps_only_mixed_rows_and_resumes(self) -> None:
        srv = HTTPServer(("127.0.0.1", 0), Fake)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        try:
            with tempfile.TemporaryDirectory() as d:
                root = pathlib.Path(d)
                Image.new("RGB", (400, 300)).save(root / "a.png")
                rows = [{"image": str(root / "a.png"), "instruction": i, "bbox": [0.1, 0.1, 0.2, 0.2],
                         "view": [0, 0, 200, 130] if i == "sometimes" else None}
                        for i in ("skipped sometimes", "always", "never", "sometimes")]
                (root / "train.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
                argv = ["--rows", str(root / "train.jsonl"), "--server", f"http://127.0.0.1:{srv.server_port}/v1",
                        "--out", str(root / "f.jsonl"), "--skip", "1"]
                self.assertEqual(FR.main(argv), 0)
                kept = [json.loads(x) for x in (root / "f.jsonl").read_text().splitlines()]
                self.assertEqual([(r["instruction"], r["hits"]) for r in kept], [("sometimes", 2)])
                self.assertEqual(kept[0]["view"], [0, 0, 200, 130])
                n = Fake.calls
                self.assertEqual(FR.main(argv), 0)          # everything is scored already: no new requests
                self.assertEqual(Fake.calls, n)
        finally:
            srv.shutdown()
            srv.server_close()

    def test_mix_rows_filters_held_out_and_eval_and_balances(self) -> None:
        import mix_rows as MR

        with tempfile.TemporaryDirectory() as d:
            root = pathlib.Path(d)
            p1 = root / "p.jsonl"
            p2 = root / "s.jsonl"
            p1.write_text("\n".join([
                json.dumps({"image": "/a.png", "instruction": "Center the text in the cell", "bbox": [0.1, 0.1, 0.2, 0.2], "app": "calc"}),
                json.dumps({"image": "/a.png", "instruction": "Center the text in the cell", "bbox": [0.1, 0.1, 0.2, 0.2], "app": "calc"}),
                json.dumps({"image": "/b.png", "instruction": "Open filters", "bbox": [0.1, 0.1, 0.2, 0.2], "app": "GIMP"}),
                json.dumps({"image": "/c.png", "instruction": "Leaked benchmark instruction", "bbox": [0.1, 0.1, 0.2, 0.2], "app": "writer"}),
                json.dumps({"image": "/d.png", "instruction": "Toggle grid lines in the sheet", "bbox": [0.1, 0.1, 0.2, 0.2], "app": "calc"}),
                json.dumps({"image": "/e.png", "instruction": "Insert a new slide comment", "bbox": [0.1, 0.1, 0.2, 0.2], "app": "impress"}),
            ]) + "\n")
            p2.write_text("\n".join([
                json.dumps({"image": "/x.png", "instruction": "Open preferences menu", "bbox": [0.2, 0.2, 0.3, 0.3], "app": "VSCode"}),
                json.dumps({"image": "/y.png", "instruction": "Play the current track", "bbox": [0.2, 0.2, 0.3, 0.3], "app": "VLC Media Player"}),
                json.dumps({"image": "/z.png", "instruction": "Toggle sidebar visibility", "bbox": [0.2, 0.2, 0.3, 0.3], "app": "VSCode"}),
            ]) + "\n")
            eval_texts = {"leaked benchmark instruction"}
            prim, drop_p = MR.load_clean(p1, eval_texts)
            sec, drop_s = MR.load_clean(p2, eval_texts)
            self.assertEqual(len(prim), 3)
            self.assertEqual(drop_p, {"duplicate": 1, "held_out_app": 1, "eval_text": 1})
            self.assertEqual(len(sec), 2)
            self.assertEqual(drop_s, {"held_out_app": 1})
            mixed = MR.mix_lists(prim, sec, secondary_frac=0.25, seed=7)
            self.assertEqual(len(mixed), 4)  # 3 primary + 1 secondary


if __name__ == "__main__":
    unittest.main()
