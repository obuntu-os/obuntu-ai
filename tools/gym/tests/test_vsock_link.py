#!/usr/bin/env python3
"""Unit tests for the Gym agent-layer VM link (tools/gym/vsock_link.py, VmBackend --vsock and the
vhost-vsock device in tools/vm/obuntu_vm.py). Fakes only: no VM, no /dev/vhost-vsock, no network.
The real vsock path is UNTESTED (it needs the kvm group to boot a VM).

    python3 tools/gym/tests/test_vsock_link.py
"""
from __future__ import annotations

import sys

sys.dont_write_bytecode = True

import inspect  # noqa: E402
import json  # noqa: E402
import pathlib  # noqa: E402
import random  # noqa: E402
import socket  # noqa: E402
import types  # noqa: E402
import unittest  # noqa: E402
from unittest import mock  # noqa: E402

GYM = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(GYM.parent))
sys.path.insert(0, str(GYM))
import obuntu_paths as _paths  # noqa: E402

_paths.add_vm_tools()
try:
    import obuntu_vm  # noqa: E402
except ImportError:
    obuntu_vm = None
import vsock_link as VL  # noqa: E402


class FakeSock:
    """Answers one JSON line like obuntu-agentd would."""

    def __init__(self, answer: dict) -> None:
        self.answer = answer
        self.sent = b""
        self.closed = False
        self._out = (json.dumps(answer) + "\n").encode()

    def sendall(self, b: bytes) -> None:
        self.sent += b

    def settimeout(self, t: float) -> None:
        pass

    def recv(self, n: int) -> bytes:
        out, self._out = self._out[:n], self._out[n:]
        return out

    def close(self) -> None:
        self.closed = True


class LinkTests(unittest.TestCase):
    def test_cid_rules(self):
        self.assertFalse(VL.valid_cid(2))
        self.assertTrue(VL.valid_cid(3))
        self.assertFalse(VL.valid_cid(0xFFFFFFFF))
        c = VL.pick_cid(random.Random(1))
        self.assertTrue(VL.valid_cid(c))
        self.assertEqual(VL.qemu_device_args(1234), ["-device", "vhost-vsock-pci,guest-cid=1234"])
        with self.assertRaises(ValueError):
            VL.qemu_device_args(2)

    def test_vsock_first(self):
        socks = []

        def connect(cid, port, t):
            self.assertEqual((cid, port), (4242, 7351))
            socks.append(FakeSock({"ok": True, "proto": 1}))
            return socks[-1]
        ssh = mock.Mock()
        link = VL.AgentLink(4242, 7351, ssh, connect=connect)
        self.assertEqual(link.call("ping"), {"ok": True, "proto": 1})
        self.assertEqual(link.transport, "vsock")
        self.assertEqual(json.loads(socks[0].sent), {"method": "ping", "params": {}})
        self.assertTrue(socks[0].closed)
        ssh.assert_not_called()

    def test_ssh_fallback_is_redacted_and_sticky(self):
        def connect(cid, port, t):
            raise ConnectionRefusedError()
        calls = []

        def ssh(cmd, timeout):
            calls.append(cmd)
            return 0, "noise\n" + json.dumps({"ok": True, "windows": []}) + "\n"
        link = VL.AgentLink(4242, 7351, ssh, connect=connect)
        for _ in range(4):
            self.assertTrue(link.call("snapshot", elements=False)["ok"])
        self.assertEqual(link.transport, "ssh")
        self.assertEqual(calls[0][:3], ["obuntu-agentd", "call", "snapshot"])
        self.assertEqual(json.loads(calls[0][3]), {"elements": False})
        self.assertEqual(calls[0][-1], "--remote")             # the guest redacts as for any remote caller
        self.assertFalse(link.use_vsock)                       # gave up on vsock after 3 failures

    def test_no_cid_means_ssh_only(self):
        link = VL.AgentLink(0, 7351, lambda c, t: (0, '{"ok": true}'),
                            connect=lambda *a: self.fail("vsock used without a CID"))
        self.assertTrue(link.call("ping")["ok"])

    def test_unreachable(self):
        link = VL.AgentLink(4242, 7351, None, connect=mock.Mock(side_effect=OSError()))
        with self.assertRaises(ConnectionError):
            link.call("ping")
        link = VL.AgentLink(0, 7351, lambda c, t: (255, "ssh: connect failed"))
        with self.assertRaises(ConnectionError):
            link.call("ping")
        self.assertFalse(link.wait_ready(0.01, sleep=lambda s: None))

    def test_host_support_check(self):
        ok, why = VL.host_supports_vsock("/nonexistent/vhost-vsock")
        self.assertFalse(ok)
        self.assertIn("missing", why)

    def test_guest_start_uses_shipped_unit(self):
        argv = VL.guest_start_argv(7351)
        self.assertIn("OBUNTU_AGENTD_VSOCK_PORT=7351", argv[-1])
        self.assertIn("obuntu-agentd.service", argv[-1])


@unittest.skipUnless(
    obuntu_vm is not None and "vsock_cid" in inspect.signature(obuntu_vm.qemu_argv).parameters,
    "obuntu_vm.qemu_argv lacks vsock_cid on this OBUNTU_OS_DIR checkout",
)
class QemuArgvTests(unittest.TestCase):
    def argv(self, **kw):
        p = pathlib.Path("/x")
        with mock.patch.object(obuntu_vm, "first_existing", return_value="/ovmf.fd"):
            return obuntu_vm.qemu_argv(disk=p / "d.qcow2", vars_fd=p / "v.fd", ssh_port=2222,
                                       serial_log=p / "s.log", **kw)

    def test_vsock_device_passes_isolation(self):
        a = self.argv(vsock_cid=4242)
        i = a.index("vhost-vsock-pci,guest-cid=4242")
        self.assertEqual(a[i - 1], "-device")
        self.assertNotIn("vhost-vsock-pci", " ".join(self.argv()))   # off unless asked

    def test_isolation_rejects_vsock_extras(self):
        a = self.argv(vsock_cid=4242)
        i = a.index("vhost-vsock-pci,guest-cid=4242")
        for bad in ("vhost-vsock-pci,guest-cid=4242,vhostfd=3", "vhost-vsock-pci"):
            b = list(a)
            b[i] = bad
            with self.assertRaises(obuntu_vm.VmError):
                obuntu_vm.check_isolation(b)

    def test_bad_cid_refused(self):
        for bad in (1, 2, 0xFFFFFFFF):
            with self.assertRaises(obuntu_vm.VmError):
                self.argv(vsock_cid=bad)


class VmBackendTests(unittest.TestCase):
    def test_vsock_flags_reach_boot(self):
        import gym
        b = gym.VmBackend.__new__(gym.VmBackend)
        b.vsock, b.vsock_port, b.vsock_cid = True, 0, 0
        with mock.patch.object(VL, "host_supports_vsock", return_value=(True, "")), \
                mock.patch.object(VL, "pick_cid", return_value=5555):
            self.assertEqual(b.vsock_boot_kwargs(), {"vsock_cid": 5555})
        b.vsock_cid = 0
        with mock.patch.object(VL, "host_supports_vsock", return_value=(False, "no kvm group")), \
                mock.patch("sys.stderr"):
            self.assertEqual(b.vsock_boot_kwargs(), {})
        b.vsock = False
        self.assertEqual(b.vsock_boot_kwargs(), {})

    def test_start_agent_link_falls_back_to_ssh(self):
        import gym
        b = gym.VmBackend.__new__(gym.VmBackend)
        b.vsock, b.vsock_port, b.vsock_cid = True, 0, 0
        b.vm_dir, b.clone = pathlib.Path("/vm"), "gym-x"
        cmds = []

        def ssh(vm_dir, name, cmd, check=False, timeout=None):
            cmds.append(cmd)
            out = json.dumps({"ok": True}) if cmd[:2] == ["obuntu-agentd", "call"] else ""
            return types.SimpleNamespace(returncode=0, stdout=out)
        b.V = types.SimpleNamespace(ssh=ssh)
        with mock.patch("sys.stderr"):
            link = b.start_agent_link()
        self.assertEqual(link.transport, "ssh")
        self.assertIn("OBUNTU_AGENTD_VSOCK_PORT=7351", cmds[0][-1])

    def test_cli_flag(self):
        import gym
        with mock.patch.object(gym, "run_suite", side_effect=SystemExit(0)) as rs, \
                mock.patch.object(gym, "VmBackend") as VB, mock.patch("sys.stdout"), mock.patch("sys.stderr"):
            try:
                gym.main(["run", "--vsock", "--vsock-port", "9000"])
            except SystemExit:
                pass
        if not VB.called:
            self.skipTest("task set did not validate here; flag wiring not reached")
        self.assertTrue(VB.call_args.kwargs["vsock"])
        self.assertEqual(VB.call_args.kwargs["vsock_port"], 9000)
        rs.assert_called_once()


@unittest.skipUnless(hasattr(socket, "AF_VSOCK"), "no AF_VSOCK")
class AgentdVsockGuardTests(unittest.TestCase):
    """The guest side refuses vsock on bare metal and answers only the host CID (fakes, no socket)."""

    def test_guards(self):
        lib = _paths.obuntu_lib_dir()
        sys.path.insert(0, str(lib))
        try:
            from computer import agentd
        except Exception as e:  # pragma: no cover - lib needs its deps
            self.skipTest(f"agentd import failed: {e}")
        self.assertTrue(agentd.Agentd.peer_allowed(None, (2, 50000), remote=True))
        self.assertFalse(agentd.Agentd.peer_allowed(None, (1, 50000), remote=True))
        d = agentd.Agentd(agentd.DesktopModel(lambda c: None, lambda *a: []), loop=None,
                          socket_path=pathlib.Path("/nonexistent/s"))
        with mock.patch.object(agentd, "log"):
            self.assertFalse(d.listen_vsock(VL.DEFAULT_PORT, vm_check=lambda: False))


if __name__ == "__main__":
    unittest.main()
