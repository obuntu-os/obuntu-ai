#!/usr/bin/env python3
"""tools/kaggle/actor_proxy.py: loopback only, adds the key, passes replies and errors through. No network.

    python3 tools/kaggle/tests/test_actor_proxy.py
"""
from __future__ import annotations

import json
import os
import pathlib
import stat
import sys
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import actor_proxy as AP  # noqa: E402

SEEN: list[dict] = []


class Upstream(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def do_POST(self):  # noqa: N802
        n = int(self.headers.get("Content-Length") or 0)
        SEEN.append({"path": self.path, "auth": self.headers.get("Authorization"), "body": self.rfile.read(n)})
        code = 418 if self.path == "/teapot" else 200
        data = json.dumps({"ok": code == 200}).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


def serve(handler) -> ThreadingHTTPServer:
    s = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=s.serve_forever, daemon=True).start()
    return s


class ProxyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.up = serve(Upstream)
        cls.px = serve(AP.make_handler(f"http://127.0.0.1:{cls.up.server_port}", "k3y"))
        cls.base = f"http://127.0.0.1:{cls.px.server_port}"

    @classmethod
    def tearDownClass(cls):
        cls.px.shutdown()
        cls.up.shutdown()

    def post(self, path: str):
        req = urllib.request.Request(self.base + path, data=b'{"x":1}', method="POST",
                                     headers={"Content-Type": "application/json"})
        return urllib.request.urlopen(req, timeout=10)

    def test_adds_key_and_passes_reply(self):
        with self.post("/v1/chat/completions") as r:
            self.assertEqual(json.load(r), {"ok": True})
        self.assertEqual(SEEN[-1]["auth"], "Bearer k3y")
        self.assertEqual(SEEN[-1]["body"], b'{"x":1}')

    def test_upstream_error_code_passes_through(self):
        with self.assertRaises(urllib.error.HTTPError) as cm:
            self.post("/teapot")
        self.assertEqual(cm.exception.code, 418)

    def test_dead_upstream_is_502(self):
        px = serve(AP.make_handler("http://127.0.0.1:9", "k"))
        try:
            with self.assertRaises(urllib.error.HTTPError) as cm:
                urllib.request.urlopen(f"http://127.0.0.1:{px.server_port}/v1/models", timeout=10)
            self.assertEqual(cm.exception.code, 502)
        finally:
            px.shutdown()

    def test_reads_url_and_key_from_kernel_logs(self):
        d = pathlib.Path(tempfile.mkdtemp())
        fake = d / "kaggle"
        fake.write_text("#!/bin/sh\necho 'boot'\necho 'OBUNTU_SERVE url=https://a.trycloudflare.com key=old'\n"
                        "echo 'OBUNTU_SERVE url=https://b.trycloudflare.com key=new'\n")
        fake.chmod(fake.stat().st_mode | stat.S_IEXEC)
        self.assertEqual(AP.from_logs("u/k", str(fake)), ("https://b.trycloudflare.com", "new"))


if __name__ == "__main__":
    os.environ.pop("http_proxy", None)
    unittest.main(verbosity=1)
