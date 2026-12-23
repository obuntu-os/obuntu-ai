#!/usr/bin/env python3
"""Runs INSIDE the corpus VM (GNOME on Xorg): one screenshot plus every visible, named AT-SPI element.

    guest_snapshot.py OUT_STEM     -> OUT_STEM.png, OUT_STEM.json

The JSON is {"w", "h", "active_app", "overview", "windows", "elements": [{"app", "pid", "name", "role", "desc",
"bbox": [x0, y0, x1, y1] px, "depth", "parent", "uid"}]}. `windows` is the X11 stack, bottom to top: every mapped
top-level window (popups included) as {"pid", "bbox"}, so the builder can drop targets another app's window covers. `uid` is the element's tree path ("app.child.child..."), so the builder can tell what
is inside an open dialog or menu. Unnamed dialogs and menus are kept too (popups are often unnamed). Boxes use DESKTOP coordinates, which are global screen pixels only under X11 (on Wayland
they are window-relative), so the VM runs the Xorg session. GTK4 apps (Settings, Files) report no global position
even on X11, only window-relative boxes; those are shifted by their window's on-screen content origin. No labels are inferred here: the host-side builder
picks targets and writes instructions.
"""
from __future__ import annotations

import json
import subprocess
import sys

import pyatspi  # python3-pyatspi, present in the VM only

MAX_NODES = 6000
MAX_DEPTH = 40
CONTAINER_ROLES = {"dialog", "alert", "file chooser", "popup menu", "color chooser", "font chooser", "menu"}


def screen_size() -> tuple[int, int]:
    out = subprocess.run(["xdpyinfo"], capture_output=True, text=True, check=True).stdout
    for line in out.splitlines():
        if "dimensions:" in line:
            w, h = line.split()[1].split("x")
            return int(w), int(h)
    raise SystemExit("no screen size from xdpyinfo")


def walk(app, w: int, h: int, out: list[dict], app_idx: int, windows: list[dict]) -> bool:
    """Append app's visible named elements; True if one of its frames is the active window."""
    active = False
    try:
        app_pid = int(app.get_process_id())
    except Exception:  # noqa: BLE001
        app_pid = 0
    try:
        gtk4 = app.get_toolkit_name().upper() == "GTK" and app.get_toolkit_version().startswith("4")
    except Exception:  # noqa: BLE001
        gtk4 = False
    stack = [(app, 0, "", str(app_idx), None)]
    seen = 0
    while stack and seen < MAX_NODES:
        node, depth, parent, uid, origin = stack.pop()
        seen += 1
        try:
            states = node.getState()
            role = node.getRoleName()
            name = (node.name or "").strip()
        except Exception:  # noqa: BLE001 - dead accessibles are common while apps redraw
            continue
        if role == "frame" and states.contains(pyatspi.STATE_ACTIVE):
            active = True
        showing = states.contains(pyatspi.STATE_SHOWING) and states.contains(pyatspi.STATE_VISIBLE)
        if depth > 0 and not showing:
            continue  # a hidden container hides its subtree
        if gtk4 and depth == 1:  # a top-level window: where its content starts on screen
            try:
                ext = node.queryComponent().getExtents(pyatspi.WINDOW_COORDS)
                origin = window_origin(windows, app_pid, (ext.width, ext.height))
            except Exception:  # noqa: BLE001
                origin = None
        if (name or role in CONTAINER_ROLES) and depth > 0:
            try:
                comp = node.queryComponent()
                if gtk4:
                    ext = comp.getExtents(pyatspi.WINDOW_COORDS)
                    if origin is None:
                        raise ValueError("GTK4 window not found on screen")
                    x0, y0, bw, bh = ext.x + origin[0], ext.y + origin[1], ext.width, ext.height
                else:
                    ext = comp.getExtents(pyatspi.DESKTOP_COORDS)
                    x0, y0, bw, bh = ext.x, ext.y, ext.width, ext.height
            except Exception:  # noqa: BLE001
                x0 = y0 = bw = bh = -1
            if bw >= 3 and bh >= 3 and x0 >= 0 and y0 >= 0 and x0 + bw <= w and y0 + bh <= h:
                try:
                    desc = (node.description or "").strip()
                except Exception:  # noqa: BLE001
                    desc = ""
                out.append({"app": app.name, "pid": app_pid, "name": name[:300], "role": role, "desc": desc[:300],
                            "bbox": [x0, y0, x0 + bw, y0 + bh], "depth": depth, "parent": parent[:120],
                            "uid": uid})
        if depth < MAX_DEPTH:
            try:
                kids = [node.getChildAtIndex(i) for i in range(min(node.childCount, 500))]
            except Exception:  # noqa: BLE001
                kids = []
            stack.extend((k, depth + 1, name or parent, f"{uid}.{i}", origin)
                         for i, k in reversed(list(enumerate(kids))) if k is not None)
    return active


def window_stack() -> list[dict]:
    """Mapped root children, bottom to top, with the owning PID (from the window or, under a reparenting window
    manager, from its client child) and the screen rect. Override-redirect popups (menus, Chrome's omnibox) count."""
    from Xlib import X, display  # python3-xlib
    d = display.Display()
    pid_atom = d.intern_atom("_NET_WM_PID")
    gtk_extents = d.intern_atom("_GTK_FRAME_EXTENTS")

    def pid_of(win, depth: int = 0) -> int:
        """The client's PID: a GNOME 46 frame window belongs to mutter-x11-frames, its client child to the app."""
        try:
            if depth < 2:
                for c in win.query_tree().children:
                    got = pid_of(c, depth + 1)
                    if got:
                        return got
            p = win.get_full_property(pid_atom, X.AnyPropertyType)
            if p and p.value:
                return int(p.value[0])
        except Exception:  # noqa: BLE001 - windows vanish while we look
            pass
        return 0

    out = []
    for win in d.screen().root.query_tree().children:
        try:
            if win.get_attributes().map_state != X.IsViewable:
                continue
            g = win.get_geometry()  # a root child's x, y are screen coordinates
            x, y = g.x, g.y
        except Exception:  # noqa: BLE001
            continue
        if g.width < 2 or g.height < 2:
            continue
        # client-side-decorated (GTK4) windows draw an invisible shadow margin: left, right, top, bottom
        try:
            fe = win.get_full_property(gtk_extents, X.AnyPropertyType)
            l, r, t, b = (int(v) for v in fe.value[:4]) if fe and len(fe.value) >= 4 else (0, 0, 0, 0)
        except Exception:  # noqa: BLE001
            l = r = t = b = 0
        out.append({"pid": pid_of(win), "bbox": [x + l, y + t, x + g.width - r, y + g.height - b]})
    return out


def window_origin(windows: list[dict], pid: int, size: tuple[int, int]) -> tuple[int, int] | None:
    """Screen origin of the topmost window of `pid` whose content has this size (a GTK4 top-level's extents)."""
    for win in reversed(windows):
        x0, y0, x1, y1 = win["bbox"]
        if win["pid"] == pid and abs((x1 - x0) - size[0]) <= 2 and abs((y1 - y0) - size[1]) <= 2:
            return x0, y0
    return None


def overview_active() -> bool:
    """GNOME's Activities overview draws windows scaled down, so AT-SPI boxes do not match the pixels then."""
    r = subprocess.run(["gdbus", "call", "--session", "--dest", "org.gnome.Shell", "--object-path", "/org/gnome/Shell",
                        "--method", "org.freedesktop.DBus.Properties.Get", "org.gnome.Shell", "OverviewActive"],
                       capture_output=True, text=True)
    return "true" in r.stdout


def main() -> int:
    stem = sys.argv[1]
    w, h = screen_size()
    elements: list[dict] = []
    active_app = ""
    windows = window_stack()
    desktop = pyatspi.Registry.getDesktop(0)
    for i in range(desktop.childCount):
        app = desktop.getChildAtIndex(i)
        if app is None:
            continue
        try:
            if walk(app, w, h, elements, i, windows):
                active_app = app.name
        except Exception:  # noqa: BLE001
            continue
    # screenshot after the walk, so the boxes describe what is captured (callers wait for the UI to settle first)
    subprocess.run(["import", "-window", "root", stem + ".png"], check=True)
    overview = overview_active()
    with open(stem + ".json", "w", encoding="utf-8") as fh:
        json.dump({"w": w, "h": h, "active_app": active_app, "overview": overview, "windows": windows,
                   "elements": elements}, fh,
                  ensure_ascii=False)
    print(json.dumps({"elements": len(elements), "active_app": active_app, "overview": overview, "w": w, "h": h}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
