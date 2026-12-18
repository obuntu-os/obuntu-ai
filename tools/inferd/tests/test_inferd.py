"""Unit tests for tools/inferd/inferd_client.py binary Unix-socket framing."""
from __future__ import annotations

import json
import pathlib
import socket
import struct
import sys
import tempfile
import threading
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import inferd_client as IC  # noqa: E402


class InferdClientTests(unittest.TestCase):
    def test_encode_request_framing(self) -> None:
        rgb = bytes([10, 20, 30] * 4)
        pkt = IC.encode_request({"w": 2, "h": 2, "instruction": "Click OK"}, rgb)
        mlen = struct.unpack("<I", pkt[:4])[0]
        meta = json.loads(pkt[4 : 4 + mlen].decode("utf-8"))
        rlen = struct.unpack("<I", pkt[4 + mlen : 8 + mlen])[0]
        self.assertEqual(meta["instruction"], "Click OK")
        self.assertEqual(rlen, len(rgb))
        self.assertEqual(pkt[8 + mlen :], rgb)

    def test_unix_socket_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            sp = str(pathlib.Path(td) / "test.sock")
            srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            srv.bind(sp)
            srv.listen(1)

            def serve_once():
                cli, _ = srv.accept()
                mlen = struct.unpack("<I", IC._recv_exact(cli, 4))[0]
                meta = json.loads(IC._recv_exact(cli, mlen).decode("utf-8"))
                rlen = struct.unpack("<I", IC._recv_exact(cli, 4))[0]
                raw = IC._recv_exact(cli, rlen)
                reply = json.dumps({"ok": True, "x": 120.5, "y": 45.0, "bytes": len(raw), "w": meta["w"]}).encode()
                cli.sendall(struct.pack("<I", len(reply)) + reply)
                cli.close()
                srv.close()

            th = threading.Thread(target=serve_once, daemon=True)
            th.start()
            res = IC.ground_rgb(bytes(2 * 2 * 3), 2, 2, "Save", sock_path=sp)
            th.join(timeout=2.0)
            self.assertTrue(res["ok"])
            self.assertEqual(res["bytes"], 12)
            self.assertEqual(res["x"], 120.5)


if __name__ == "__main__":
    unittest.main()
