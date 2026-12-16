"""Host side of the agent-layer VM link: talk to obuntu-agentd inside a Gym VM over virtio-vsock,
with ssh as the fallback. UNTESTED on a real VM (only unit-tested with fakes); see docs/agent-layer.md.

    QEMU:  -device vhost-vsock-pci,guest-cid=<CID>     (needs rw on the host's /dev/vhost-vsock)
    guest: obuntu-agentd --vsock-port 7351             (VM-only listener; answers the host CID only,
                                                        window titles and field values redacted)
    host:  AgentLink(cid, port, ssh).call("snapshot")  (vsock first, else `ssh guest obuntu-agentd call`)

No TCP is involved on either side: vsock is a host<->guest channel, not a network.
"""
from __future__ import annotations

import json
import os
import random
import socket
import time
from typing import Any, Callable

DEFAULT_PORT = 7351
CID_MIN, CID_MAX = 3, 0xFFFFFFFE          # 0-2 are reserved (hypervisor, local, host); -1 = any


def valid_cid(cid: int) -> bool:
    return isinstance(cid, int) and CID_MIN <= cid <= CID_MAX


def pick_cid(rng: random.Random | None = None) -> int:
    """A random guest CID (QEMU refuses one already in use, so collisions fail loudly, not silently)."""
    return (rng or random.SystemRandom()).randint(1000, 0x7FFFFFFF)


def qemu_device_args(cid: int) -> list[str]:
    if not valid_cid(cid):
        raise ValueError(f"bad vsock guest CID {cid!r}")
    return ["-device", f"vhost-vsock-pci,guest-cid={int(cid)}"]


def host_supports_vsock(dev: str = "/dev/vhost-vsock") -> tuple[bool, str]:
    if not hasattr(socket, "AF_VSOCK"):
        return False, "this Python has no AF_VSOCK"
    if not os.path.exists(dev):
        return False, f"{dev} missing (modprobe vhost_vsock)"
    if not os.access(dev, os.R_OK | os.W_OK):
        return False, f"no rw access to {dev} (kvm group)"
    return True, ""


def guest_start_argv(port: int) -> list[str]:
    """Starts the guest's own obuntu-agentd user unit with the vsock listener (disposable VM only)."""
    return ["sh", "-c", f"systemctl --user set-environment OBUNTU_AGENTD_VSOCK_PORT={int(port)} "
                        "&& systemctl --user restart obuntu-agentd.service"]


SshFn = Callable[[list[str], float], tuple[int, str]]


class AgentLink:
    """JSON-lines client for the guest's obuntu-agentd. `transport` says which path answered last."""

    def __init__(self, cid: int, port: int = DEFAULT_PORT, ssh: SshFn | None = None, *,
                 connect: Callable[[int, int, float], socket.socket] | None = None,
                 use_vsock: bool = True) -> None:
        self.cid, self.port, self.ssh = cid, int(port), ssh
        self._connect = connect or _vsock_connect
        self.use_vsock = use_vsock and valid_cid(cid)
        self.transport = ""
        self.vsock_failures = 0

    def call(self, method: str, timeout: float = 5.0, **params: Any) -> dict[str, Any]:
        if self.use_vsock:
            try:
                d = self._call_vsock(method, params, timeout)
                self.transport = "vsock"
                return d
            except (OSError, ValueError):
                self.vsock_failures += 1
                if self.vsock_failures >= 3:
                    self.use_vsock = False     # stop paying the connect timeout on every call
        if self.ssh is None:
            raise ConnectionError("agentd unreachable over vsock and no ssh fallback")
        rc, out = self.ssh(["obuntu-agentd", "call", method, json.dumps(params), "--remote"], timeout + 10)
        self.transport = "ssh"
        line = (out or "").strip().splitlines()[-1:] or [""]
        try:
            d = json.loads(line[0])
        except ValueError:
            raise ConnectionError(f"agentd over ssh failed (exit {rc})") from None
        if not isinstance(d, dict):
            raise ConnectionError("agentd over ssh: bad answer")
        return d

    def _call_vsock(self, method: str, params: dict[str, Any], timeout: float) -> dict[str, Any]:
        s = self._connect(self.cid, self.port, timeout)
        try:
            s.sendall((json.dumps({"method": method, "params": params}) + "\n").encode())
            buf = b""
            deadline = time.monotonic() + timeout
            while b"\n" not in buf:
                left = deadline - time.monotonic()
                if left <= 0:
                    raise TimeoutError("agentd vsock timeout")
                s.settimeout(left)
                chunk = s.recv(65536)
                if not chunk:
                    break
                buf += chunk
            d = json.loads(buf.split(b"\n", 1)[0].decode())
            if not isinstance(d, dict):
                raise ValueError("bad answer")
            return d
        finally:
            s.close()

    def wait_ready(self, within: float = 30.0, sleep: Callable[[float], None] = time.sleep) -> bool:
        end = time.monotonic() + within
        while time.monotonic() < end:
            try:
                if self.call("ping", timeout=2.0).get("ok"):
                    return True
            except ConnectionError:
                pass
            sleep(1.0)
        return False


def _vsock_connect(cid: int, port: int, timeout: float) -> socket.socket:
    s = socket.socket(socket.AF_VSOCK, socket.SOCK_STREAM)
    s.settimeout(min(timeout, 3.0))
    try:
        s.connect((cid, port))
    except OSError:
        s.close()
        raise
    return s
