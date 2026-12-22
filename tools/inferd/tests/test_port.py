"""obuntu-inferd must be able to start right after another engine used its port. Needs a built engine: INFERD_BIN=path."""
from __future__ import annotations

import os
import socket
import subprocess
import tempfile
import unittest

BIN = os.environ.get("INFERD_BIN", "")


@unittest.skipUnless(BIN, "set INFERD_BIN to a built obuntu-inferd")
class PortTests(unittest.TestCase):
    def start(self, port: int) -> str:
        """The port is taken before the model loads, so a missing model shows whether that worked."""
        with tempfile.TemporaryDirectory() as td:
            return subprocess.run([BIN, "-m", "/nonexistent.gguf", "--mmproj", "/nonexistent.gguf", "--port", str(port),
                                   "--socket", td + "/s"], capture_output=True, text=True, timeout=60).stderr

    def test_port_with_closing_connections_is_free(self) -> None:
        with socket.create_server(("127.0.0.1", 0)) as srv:
            port = srv.getsockname()[1]
            cli = socket.create_connection(("127.0.0.1", port))
            srv.accept()[0].close()  # the server closes first, so its side stays in TIME_WAIT
            cli.recv(1)
            cli.close()
        self.assertNotIn("cannot listen", self.start(port))

    def test_port_in_use_is_refused(self) -> None:
        with socket.create_server(("127.0.0.1", 0)) as srv:
            self.assertIn("cannot listen", self.start(srv.getsockname()[1]))


if __name__ == "__main__":
    unittest.main()
