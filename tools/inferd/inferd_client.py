#!/usr/bin/env python3
"""Unix-socket client for `obuntu-inferd` (length-prefixed JSON plus raw RGB24, no image encoding)."""
from __future__ import annotations

import json
import os
import socket
import struct
from typing import Any


def default_socket_path() -> str:
    xdg = os.environ.get("XDG_RUNTIME_DIR") or "/tmp"
    return os.path.join(xdg, "obuntu-inferd.sock")


def encode_request(meta: dict[str, Any], rgb_bytes: bytes = b"") -> bytes:
    meta_b = json.dumps(meta, separators=(",", ":")).encode("utf-8")
    return struct.pack("<I", len(meta_b)) + meta_b + struct.pack("<I", len(rgb_bytes)) + rgb_bytes


def _recv_exact(sock: socket.socket, n: int) -> bytes:
    chunks = bytearray()
    while len(chunks) < n:
        part = sock.recv(n - len(chunks))
        if not part:
            raise ConnectionError("obuntu-inferd closed connection prematurely")
        chunks.extend(part)
    return bytes(chunks)


def call_inferd(meta: dict[str, Any], rgb_bytes: bytes = b"", sock_path: str | None = None, timeout: float = 30.0) -> dict[str, Any]:
    path = sock_path or default_socket_path()
    payload = encode_request(meta, rgb_bytes)
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as s:
        s.settimeout(timeout)
        s.connect(path)
        s.sendall(payload)
        resp_len = struct.unpack("<I", _recv_exact(s, 4))[0]
        return json.loads(_recv_exact(s, resp_len).decode("utf-8"))


def ground_rgb(
    rgb_bytes: bytes,
    width: int,
    height: int,
    instruction: str,
    crop_zoom: int = 1024,
    cascade_tight: int = 512,
    verify_tile: bool = False,
    sock_path: str | None = None,
    agree: float = 0.03,
    start: tuple[float, float] | None = None,
    timeout: float = 30.0,
) -> dict[str, Any]:
    """Find `instruction` on the screen. With `start` (a pixel) stage 1 is skipped and only the zoom stages run."""
    return call_inferd(
        {
            **({"op": "refine", "x": start[0], "y": start[1]} if start else {"op": "ground"}),
            "agree": agree,
            "w": width,
            "h": height,
            "instruction": instruction,
            "crop_zoom": crop_zoom,
            "cascade_tight": cascade_tight,
            "verify_tile": 1 if verify_tile else 0,
        },
        rgb_bytes=rgb_bytes,
        sock_path=sock_path,
        timeout=timeout,
    )
