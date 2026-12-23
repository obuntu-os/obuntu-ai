#!/usr/bin/env python3
"""tools/bench/osworld/sites.py and run_pilot.route_sites. No containers, no network.

    python3 tools/bench/tests/test_osworld_sites.py
"""
from __future__ import annotations

import pathlib
import socket
import sys
import unittest
from unittest import mock

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "osworld"))
import run_pilot as RP  # noqa: E402

try:
    import sites as S
except ImportError:   # PyYAML
    S = None


@unittest.skipIf(S is None, "PyYAML is not installed")
class SitesTests(unittest.TestCase):
    def test_caddyfile_from_labels(self):
        hosts, cf = S.routes([{"services": {"b": {}, "f": {"labels": {
            "caddy": "${CADDY_SCHEME-http://}tube.${HOST_SUFFIX:-localhost}, ${CADDY_SCHEME-http://}studio.tube.${HOST_SUFFIX:-localhost}",
            "caddy.0_reverse_proxy": "/api* b:8000", "caddy.1_reverse_proxy": "f:80"}}}}])
        self.assertEqual(hosts, [f"tube.{S.SUF}", f"studio.tube.{S.SUF}"])
        self.assertIn(f"http://tube.{S.SUF}, http://studio.tube.{S.SUF} {{", cf)
        self.assertLess(cf.index("handle /api* {\n\t\treverse_proxy b:8000"), cf.index("handle {\n\t\treverse_proxy f:80"))

    def test_local_spec(self):
        d = S.local_spec({"services": {"r": {"command": ["redis-server", "--appendonly", True]}, "x": {"command": "run"}},
                          "networks": {"web": None}})
        self.assertEqual(d["services"]["r"]["command"], ["redis-server", "--appendonly", "yes"])
        self.assertEqual(d["services"]["x"]["command"], "run")
        self.assertEqual(d["networks"]["web"], {"external": True, "name": "osworld-web"})


class RouteTests(unittest.TestCase):
    def test_only_site_names_are_rerouted(self):
        seen = []
        with mock.patch.object(socket, "getaddrinfo", lambda h, p, *a, **k: seen.append((h, p)) or []):
            RP.route_sites("osworld.test", 18081)
            socket.getaddrinfo("mailhub.osworld.test", 80)
            socket.getaddrinfo("example.com", 80)
            socket.getaddrinfo("notosworld.test", 80)
            with self.assertRaises(socket.gaierror):   # so OSWorld's https probe falls back to http
                socket.getaddrinfo("mailhub.osworld.test", 443)
        self.assertEqual(seen, [("127.0.0.1", 18081), ("example.com", 80), ("notosworld.test", 80)])


if __name__ == "__main__":
    unittest.main(verbosity=1)
