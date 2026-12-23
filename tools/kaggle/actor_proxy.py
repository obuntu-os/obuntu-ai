#!/usr/bin/env python3
"""Serve a remote Actor endpoint (tools/kaggle/actor_serve.py) on this machine's 127.0.0.1.

    python3 tools/kaggle/actor_proxy.py --kernel <user>/<slug> --port 18080      # reads the URL and key from the logs
    python3 tools/kaggle/actor_proxy.py --url https://x.trycloudflare.com --key-file KEYFILE --port 18080

Pilot only talks to loopback model servers, and the Gym's VM reaches the host's 127.0.0.1:PORT through its ssh
tunnel (`gym.py run --host-model-port PORT`). This proxy binds 127.0.0.1 only, adds the API key, and forwards
POST/GET to the remote server. Gym train-split traffic only (see actor_serve.py).
"""
from __future__ import annotations

import argparse
import json
import pathlib
import re
import subprocess
import sys
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

LINE = re.compile(r"OBUNTU_SERVE url=(https://\S+) key=(\S+)")


def from_logs(kernel: str, kaggle: str = "kaggle") -> tuple[str, str]:
    out = subprocess.run([kaggle, "kernels", "logs", kernel], capture_output=True, text=True, timeout=120)
    found = LINE.findall(out.stdout + out.stderr)
    if not found:
        raise SystemExit(f"no OBUNTU_SERVE line in the logs of {kernel} yet")
    return found[-1]


def make_handler(url: str, key: str):
    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _fwd(self, method: str) -> None:
            n = int(self.headers.get("Content-Length") or 0)
            body = self.rfile.read(n) if n else None
            req = urllib.request.Request(url.rstrip("/") + self.path, data=body, method=method,
                                         headers={"Content-Type": self.headers.get("Content-Type") or "application/json",
                                                  "Authorization": f"Bearer {key}"})
            try:
                with urllib.request.urlopen(req, timeout=300) as r:
                    data, code, ctype = r.read(), r.status, r.headers.get("Content-Type", "application/json")
            except urllib.error.HTTPError as e:
                data, code, ctype = e.read(), e.code, "application/json"
            except Exception as e:  # tunnel hiccup: the caller retries like any model error
                data, code, ctype = json.dumps({"error": str(e)[:200]}).encode(), 502, "application/json"
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):  # noqa: N802
            self._fwd("GET")

        def do_POST(self):  # noqa: N802
            self._fwd("POST")
    return H


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--kernel", default="")
    ap.add_argument("--url", default="")
    ap.add_argument("--key-file", type=pathlib.Path)
    ap.add_argument("--port", type=int, default=18080)
    ap.add_argument("--kaggle", default="kaggle")
    a = ap.parse_args(argv)
    if a.kernel:
        url, key = from_logs(a.kernel, a.kaggle)
    else:
        url, key = a.url, a.key_file.read_text().strip() if a.key_file else ""
    srv = ThreadingHTTPServer(("127.0.0.1", a.port), make_handler(url, key))
    print(f"proxy 127.0.0.1:{a.port} -> {url}", flush=True)
    srv.serve_forever()
    return 0


if __name__ == "__main__":
    sys.exit(main())
