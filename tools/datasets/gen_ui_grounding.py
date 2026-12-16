#!/usr/bin/env python3
"""gen_ui_grounding: (screenshot, AT-SPI tree, instruction, target bbox) records from Obuntu's own
Quickshell panels. Two stages:

  BUILD (anywhere, CPU only, starts nothing):
    python3 tools/datasets/gen_ui_grounding.py --build CAPTURE_DIR [--limit 50] [--per-scene N]
      reads CAPTURE_DIR/captures.json + images/ + a11y/ + baselines/ and writes records.jsonl, manifest.json.
      This is what the unit tests run, against hand-made fixture files.

  CAPTURE (DISPOSABLE VM / CI RUNNER ONLY; refuses on a workstation):
    OBUNTU_DATAGEN_DISPOSABLE=1 python3 tools/datasets/gen_ui_grounding.py --disposable-vm \
        --out DIR --sway-root DIR [--max-scenes 12] [--themes 3]
    python3 tools/datasets/gen_ui_grounding.py --fetch-sway DIR    # apt-get download + extract, installs nothing
    ... --print-sandbox                                             # print the command line, run nothing

  The capture stage starts a headless compositor. On 2026-12-15 a person's desktop session on the
  development laptop was logged out while private compositor test runs were going on, so the capture stage
  never runs where someone is signed in: it needs --disposable-vm AND OBUNTU_DATAGEN_DISPOSABLE=1, and
  refuses if any Wayland/X11 session socket is visible -- except inside the throwaway VM built by
  tools/vm/obuntu_vm.py (in_disposable_vm(): datagen SMBIOS product name + seed marker + hypervisor), whose
  own Hyprland session is what tools/vm/guest/obuntu_capture.py captures.

Isolation (non-negotiable; the outer process builds it, the inner process re-checks it and aborts):
  * bubblewrap: read-only host root; fresh /dev with NO GPU nodes (no /dev/dri, no /dev/nvidia*), and an
    empty directory bound over /dev/dri; new pid/ipc/net/uts namespaces (no network at all); tmpfs over
    /home, /root, /run, /tmp, /var/tmp, /media, /mnt, so the person's files, sessions, sockets and the
    live Wayland/Hyprland/PipeWire/D-Bus sockets are not even visible.
  * its own XDG_RUNTIME_DIR, HOME (demo data only), private D-Bus session + private AT-SPI bus
    (AppArmor mediation off for those private buses only; they live inside the sandbox).
  * sway, run from an extracted .deb (never installed), with WLR_BACKENDS=headless and
    WLR_RENDERER=pixman: pure CPU rendering. Quickshell runs with QT_QUICK_BACKEND=software.
  * the shell's QML is the repo's overlay copy, mounted read-only.
  * never the real screen, mic, clipboard or the user's files.

Each scene opens one panel through Quickshell IPC (`qs -p shell.qml ipc call ...`), waits, captures the
headless output with grim and walks the AT-SPI tree of the quickshell process. Bounding boxes come from
AT-SPI extents (Qt reports layer-surface-relative coordinates; only full-screen and full-width-top
surfaces are used, whose origin is known to be 0,0). Themes rotate per scene for visual variety.

Output (DIR):
  images/<scene>.png        1920x1080 screenshots
  a11y/<scene>.json         the AT-SPI elements of that scene
  records.jsonl             {"id","image","width","height","scene","theme","instruction","target":{
                              "name","role","bbox":[x1,y1,x2,y2],"point":[cx,cy],"point_norm":[x,y] (0..1000)},
                              "task":"ground"|"ocr"|"describe", "source":"obuntu-synthetic"}
  manifest.json             sandbox facts proven at run time, counts, tool versions
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import random
import shutil
import subprocess
import sys
import tempfile
import time
from typing import Any

HERE = pathlib.Path(__file__).resolve().parent
REPO = HERE.parents[1]
if str(REPO / "tools") not in sys.path:
    sys.path.insert(0, str(REPO / "tools"))
import obuntu_paths as _paths  # noqa: E402

OVERLAY = _paths.overlay_dir()
QS_DIR = OVERLAY / "usr/share/obuntu/quickshell"
MENU_JSON = OVERLAY / "usr/share/obuntu/menu/obuntu-menu.json"
THEMES_DIR = OVERLAY / "usr/share/obuntu/themes"
SWAY_PKGS = ("sway", "libwlroots-0.19", "libliftoff0", "libxcb-ewmh2")

# Mount points inside the sandbox (under its own tmpfs /tmp, so the RO host root is never written)
IN_GEN, IN_CFG, IN_SWAY, IN_QS, IN_OUT, IN_THEMES = (
    "/tmp/gen", "/tmp/cfg", "/tmp/sway", "/tmp/qs", "/tmp/out", "/tmp/themes")
IN_MENU = "/usr/share/obuntu/menu/obuntu-menu.json"  # the repo copy is mounted over the path the launcher reads
W, H = 1920, 1080

ROLES_KEEP = {"push button", "button", "toggle button", "check box", "radio button", "list item", "menu item",
              "page tab", "text", "entry", "combo box", "slider", "spin button", "link", "label", "heading",
              "static", "table cell", "tree item", "image", "icon", "switch"}


# ------------------------------------------------------------------------------------------------ outer
def private_dbus_configs(cfg: pathlib.Path) -> None:
    """Session + accessibility bus configs for the sandbox. Only the a11y bus is activatable."""
    (cfg / "svc").mkdir(parents=True, exist_ok=True)
    (cfg / "svc/org.a11y.Bus.service").write_text(
        "[D-BUS Service]\nName=org.a11y.Bus\nExec=/usr/libexec/at-spi-bus-launcher\n")
    (cfg / "session.conf").write_text(f"""<!DOCTYPE busconfig PUBLIC "-//freedesktop//DTD D-Bus Bus Configuration 1.0//EN"
 "http://www.freedesktop.org/standards/dbus/1.0/busconfig.dtd">
<busconfig>
  <type>session</type>
  <keep_umask/>
  <listen>unix:tmpdir=/tmp</listen>
  <auth>EXTERNAL</auth>
  <servicedir>{IN_CFG}/svc</servicedir>
  <apparmor mode="disabled"/>
  <policy context="default"><allow send_destination="*" eavesdrop="true"/><allow eavesdrop="true"/><allow own="*"/></policy>
</busconfig>
""")
    src = pathlib.Path("/usr/share/defaults/at-spi2/accessibility.conf")
    text = src.read_text() if src.is_file() else (
        '<!DOCTYPE busconfig PUBLIC "-//freedesktop//DTD D-Bus Bus Configuration 1.0//EN" '
        '"http://www.freedesktop.org/standards/dbus/1.0/busconfig.dtd">\n<busconfig><type>accessibility</type>'
        '<auth>EXTERNAL</auth><listen>unix:dir=/tmp</listen><policy context="default"><allow user="root"/>'
        '<allow send_destination="*"/><allow own="*"/></policy></busconfig>')
    if "<apparmor" not in text:
        text = text.replace("</busconfig>", '  <apparmor mode="disabled"/>\n</busconfig>')
    (cfg / "accessibility.conf").write_text(text)
    (cfg / "empty").mkdir(exist_ok=True)


def build_sandbox_argv(*, sway_root: pathlib.Path, out: pathlib.Path, cfg: pathlib.Path,
                       inner_args: list[str], qs_dir: pathlib.Path = QS_DIR) -> list[str]:
    """The bwrap command line. Pure function: unit-tested for every isolation flag."""
    argv = [
        "bwrap",
        "--ro-bind", "/", "/",
        "--dev", "/dev",                                   # fresh minimal /dev: no dri, no nvidia, no input
        "--ro-bind", str(cfg / "empty"), "/dev/dri",       # and an empty dir over /dev/dri, explicitly
        "--proc", "/proc",
        "--tmpfs", "/tmp", "--tmpfs", "/var/tmp", "--tmpfs", "/run",
        "--tmpfs", "/home", "--tmpfs", "/root", "--tmpfs", "/media", "--tmpfs", "/mnt",
        # host hardware state is not demo data: hide battery, backlight and network devices from the shell
        "--tmpfs", "/sys/class/power_supply", "--tmpfs", "/sys/class/backlight", "--tmpfs", "/sys/class/net",
        "--ro-bind", str(HERE), IN_GEN,
        "--ro-bind", str(cfg), IN_CFG,
        "--ro-bind", str(sway_root), IN_SWAY,
        "--ro-bind", str(qs_dir), IN_QS,
        "--ro-bind", str(THEMES_DIR), IN_THEMES,
        "--ro-bind", str(MENU_JSON), IN_MENU,
        "--ro-bind", str(cfg / "accessibility.conf"), "/usr/share/defaults/at-spi2/accessibility.conf",
        "--bind", str(out), IN_OUT,
        "--unshare-all",                                   # pid, ipc, net, uts, cgroup (+user when possible)
        "--hostname", "obuntu-demo",                       # demo hostname: never the real one in a screenshot
        "--die-with-parent", "--new-session",
        "--clearenv",
        "--setenv", "PATH", "/usr/local/bin:/usr/bin:/bin",
        "--setenv", "HOME", "/tmp/home",
        "--setenv", "LANG", "C.UTF-8", "--setenv", "LC_ALL", "C.UTF-8",
        "--setenv", "OBUNTU_DATAGEN_SANDBOX", "1",
        "--setenv", "OBUNTU_DATAGEN_DISPOSABLE", "1",
        "dbus-run-session", f"--config-file={IN_CFG}/session.conf", "--",
        "python3", "-I", f"{IN_GEN}/gen_ui_grounding.py", "--inner", *inner_args,
    ]
    return argv


def has_graphical_session() -> str:
    """Name of a sign that a person's desktop runs on this machine ('' = none seen)."""
    run_user = pathlib.Path("/run/user")
    try:
        for d in run_user.iterdir():
            if any(d.glob("wayland-*")) or (d / "hypr").exists():
                return f"a Wayland session socket under {d}"
    except OSError:
        pass
    for x in pathlib.Path("/tmp/.X11-unix").glob("X*"):
        return "an X11 display socket"
    return ""


DATAGEN_VM_PRODUCT = "obuntu-datagen-vm"          # SMBIOS product name set by tools/vm/obuntu_vm.py
DATAGEN_VM_MARKER = "/etc/obuntu-datagen/disposable"  # written into the guest by its install seed


def in_disposable_vm(dmi_product: str = "/sys/class/dmi/id/product_name", marker: str = DATAGEN_VM_MARKER,
                     detect_virt: list[str] | None = None) -> bool:
    """True only inside a throwaway VM built by tools/vm/obuntu_vm.py: the hypervisor reports the datagen
    SMBIOS product name (the host sets it on the QEMU command line; real hardware never has it), the install
    seed's marker file exists, and systemd-detect-virt sees a VM. All three, or it is not that VM."""
    try:
        if pathlib.Path(dmi_product).read_text().strip() != DATAGEN_VM_PRODUCT:
            return False
    except OSError:
        return False
    if not pathlib.Path(marker).is_file():
        return False
    try:
        r = subprocess.run(detect_virt or ["systemd-detect-virt", "--vm"], capture_output=True, text=True, timeout=10)
    except (OSError, subprocess.TimeoutExpired):
        return False
    return r.returncode == 0 and r.stdout.strip() not in ("", "none")


def disposable_refusal(disposable_vm: bool, print_only: bool = False) -> str:
    """The capture stage starts a compositor. Even headless, software-only and sandboxed, it must never run
    on a machine someone is using (a compositor can contend for the seat and end their session). It only
    runs on a throwaway VM / CI runner, confirmed twice: --disposable-vm AND OBUNTU_DATAGEN_DISPOSABLE=1,
    and only when no desktop session is visible. Returns the reason to refuse, or ''."""
    if print_only:
        return ""
    if not disposable_vm or os.environ.get("OBUNTU_DATAGEN_DISPOSABLE") != "1":
        return ("capture needs a disposable VM or CI runner: pass --disposable-vm and set "
                "OBUNTU_DATAGEN_DISPOSABLE=1 there. On a workstation use --build on captures made elsewhere.")
    sess = has_graphical_session()
    if sess and not in_disposable_vm():
        # the one exception: the datagen VM's own (throwaway) Hyprland session, which is what gets captured
        return f"refusing: {sess} exists, so this is not a disposable machine"
    return ""


def resource_wrapper(*, memory_max: str = "4G", cpu_quota: str = "400%") -> list[str]:
    """Run politely: lowest CPU and idle I/O priority, and (when systemd-run exists) a transient scope
    with a memory cap and a CPU quota so a runaway software renderer cannot starve the desktop."""
    w: list[str] = []
    if memory_max and shutil.which("systemd-run"):
        w += ["systemd-run", "--scope", "--quiet", "--collect", "-p", f"MemoryMax={memory_max}",
              "-p", f"CPUQuota={cpu_quota}", "--"]
    w += ["nice", "-n", "19"]
    if shutil.which("ionice"):
        w += ["ionice", "-c", "3"]
    return w


def fetch_sway(dest: pathlib.Path) -> pathlib.Path:
    """apt-get download sway + its two missing libs into DEST and extract them. Installs nothing."""
    debs = dest / "debs"
    root = dest / "root"
    debs.mkdir(parents=True, exist_ok=True)
    subprocess.run(["apt-get", "download", *SWAY_PKGS], cwd=debs, check=True)
    root.mkdir(exist_ok=True)
    for d in sorted(debs.glob("*.deb")):
        subprocess.run(["dpkg-deb", "-x", str(d), str(root)], check=True)
    return root


def run_outer(a: argparse.Namespace) -> int:
    if a.fetch_sway:
        print(fetch_sway(pathlib.Path(a.fetch_sway).resolve()))
        return 0
    if not a.out or not a.sway_root:
        sys.exit("--out and --sway-root are required (get sway with --fetch-sway DIR)")
    refuse = disposable_refusal(a.disposable_vm, a.print_sandbox)
    if refuse:
        sys.exit(refuse)
    if not shutil.which("bwrap"):
        sys.exit("bubblewrap (bwrap) is required: the generator never renders outside a private sandbox")
    sway_root = pathlib.Path(a.sway_root).resolve()
    if not (sway_root / "usr/bin/sway").is_file():
        sys.exit(f"{sway_root}/usr/bin/sway not found (use --fetch-sway)")
    out = pathlib.Path(a.out).resolve()
    if REPO in out.parents or out == REPO:
        sys.exit("refusing to write dataset samples inside the repository")
    out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="obuntu-datagen-") as td:
        cfg = pathlib.Path(td)
        private_dbus_configs(cfg)
        inner = ["--max-scenes", str(a.max_scenes), "--limit", str(a.limit), "--themes", str(a.themes), "--seed", str(a.seed), "--settle", str(a.settle)]
        argv = build_sandbox_argv(sway_root=sway_root, out=out, cfg=cfg, inner_args=inner)
        if a.print_sandbox:
            print(" ".join(resource_wrapper(memory_max=a.memory_max, cpu_quota=a.cpu_quota) + argv))
            return 0
        full = resource_wrapper(memory_max=a.memory_max, cpu_quota=a.cpu_quota) + argv
        proc = subprocess.Popen(full)  # only this PID (and its sandbox, via --die-with-parent) is ever stopped
        try:
            return proc.wait(timeout=a.timeout)
        except subprocess.TimeoutExpired:
            proc.terminate()
            try:
                return proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
                return 124


# ------------------------------------------------------------------------------------------------ inner
class NotSandboxed(SystemExit):
    pass


def assert_sandboxed() -> dict[str, Any]:
    """Refuse to render anything unless we are provably inside the private, GPU-less namespace."""
    facts: dict[str, Any] = {}
    if os.environ.get("OBUNTU_DATAGEN_SANDBOX") != "1" or os.environ.get("OBUNTU_DATAGEN_DISPOSABLE") != "1":
        raise NotSandboxed("not started by the sandbox launcher on a disposable machine")
    dri = pathlib.Path("/dev/dri")
    facts["dev_dri_entries"] = sorted(os.listdir(dri)) if dri.is_dir() else []
    gpu_nodes = [p for p in os.listdir("/dev") if p.startswith(("nvidia", "dri", "kfd", "accel"))]
    facts["dev_gpu_nodes"] = [p for p in gpu_nodes if p != "dri"]
    if facts["dev_dri_entries"] or facts["dev_gpu_nodes"]:
        raise NotSandboxed(f"GPU device nodes are visible: {facts}")
    for var in ("WAYLAND_DISPLAY", "DISPLAY", "HYPRLAND_INSTANCE_SIGNATURE", "XDG_RUNTIME_DIR"):
        if os.environ.get(var):
            raise NotSandboxed(f"{var} leaked into the sandbox")
    facts["run_user_empty"] = not pathlib.Path("/run/user").exists() or not os.listdir("/run/user")
    facts["home_empty"] = not any(pathlib.Path("/home").iterdir())
    if not facts["run_user_empty"] or not facts["home_empty"]:
        raise NotSandboxed("host /home or /run/user is visible")
    # no network: only loopback may exist in this process's net namespace (/proc/net is per-namespace;
    # /sys/class/net would show the host's, and is masked anyway)
    ifaces = net_ifaces()
    facts["net_ifaces"] = ifaces
    if any(i != "lo" for i in ifaces):
        raise NotSandboxed(f"network interfaces visible: {ifaces}")
    facts["hostname"] = os.uname().nodename
    facts["pid1"] = pathlib.Path("/proc/1/comm").read_text().strip()
    if facts["pid1"] not in ("bwrap", "dbus-run-sessi", "python3"):
        raise NotSandboxed(f"pid 1 is {facts['pid1']!r}: not in a private pid namespace")
    return facts


def net_ifaces(path: str = "/proc/net/dev") -> list[str]:
    try:
        lines = pathlib.Path(path).read_text().splitlines()[2:]
    except OSError:
        return []
    return [ln.split(":", 1)[0].strip() for ln in lines if ":" in ln]


def write_demo_home(home: pathlib.Path, theme: dict[str, Any] | None) -> None:
    (home / ".config/obuntu/current").mkdir(parents=True, exist_ok=True)
    (home / ".local/state/obuntu").mkdir(parents=True, exist_ok=True)
    if theme:
        (home / ".config/obuntu/current/shell.json").write_text(json.dumps(theme))
    (home / ".config/obuntu/defaults.json").write_text(json.dumps({"browser": "zen", "terminal": "ghostty"}))


def load_themes(limit: int, rng: random.Random) -> list[dict[str, Any]]:
    import tomllib
    out = []
    base = pathlib.Path(IN_THEMES)
    names = sorted(p.name for p in base.iterdir() if (p / "colors.toml").is_file())
    for n in rng.sample(names, min(limit, len(names))):
        try:
            c = tomllib.loads((base / n / "colors.toml").read_text())["colors"]
            meta = tomllib.loads((base / n / "theme.toml").read_text()).get("theme", {})
        except Exception:
            continue
        out.append({"name": n, "displayName": meta.get("display_name", n), "appearance": meta.get("appearance", "dark"),
                    "colors": c})
    return out


def scenes(menu_ids: list[str]) -> list[dict[str, Any]]:
    """Panels reachable through Quickshell IPC; each has an open and a close call."""
    sc: list[dict[str, Any]] = []
    for m in menu_ids:
        sc.append({"name": f"launcher-{m}", "open": ["launcher", "open", m], "close": ["launcher", "close"]})
    for s in ("audio", "network", "bluetooth", "power", "display", "perf", "calendar", "voice", "appearance",
              "tailscale", "share", "security", "session", "titlebars"):
        sc.append({"name": f"panel-{s}", "open": ["panel", "open", s], "close": ["panel", "close"]})
    sc += [
        {"name": "pilot", "open": ["pilot", "open"], "close": ["pilot", "close"]},
        {"name": "notifications", "open": ["notifications", "open"], "close": ["notifications", "toggle"]},
        {"name": "barsettings", "open": ["barsettings", "open"], "close": ["barsettings", "close"]},
        {"name": "launcher-search-wifi", "open": ["launcher", "search", "wifi"], "close": ["launcher", "close"]},
        {"name": "launcher-search-theme", "open": ["launcher", "search", "theme"], "close": ["launcher", "close"]},
        {"name": "form-demo", "open": ["form", "ask", json.dumps({
            "title": "Rename file", "fields": [{"id": "name", "label": "New name", "value": "demo-report.pdf"},
                                               {"id": "keep", "label": "Keep a copy", "type": "toggle"}]})],
         "close": ["form", "cancel"]},
    ]
    return sc


def walk_atspi(max_nodes: int = 600) -> list[dict[str, Any]]:
    import gi
    gi.require_version("Atspi", "2.0")
    from gi.repository import Atspi  # type: ignore
    out: list[dict[str, Any]] = []
    desk = Atspi.get_desktop(0)

    def visit(node: Any, depth: int, frame: dict[str, Any] | None, clip: list[int] | None = None) -> None:
        if len(out) >= max_nodes or depth > 40:
            return
        try:
            role = node.get_role_name()
            name = node.get_name() or ""
            ext = None
            if node.get_component_iface() is not None:
                e = node.get_extents(Atspi.CoordType.WINDOW)
                ext = [e.x, e.y, e.width, e.height]
            st = node.get_state_set()
            showing = st.contains(Atspi.StateType.SHOWING) and st.contains(Atspi.StateType.VISIBLE)
        except Exception:
            return
        if role == "frame":
            frame = {"ext": ext}
            clip = ext
        if depth > 0 and role != "frame":
            out.append({"role": role, "name": name, "ext": ext, "showing": bool(showing),
                        "frame": (frame or {}).get("ext"), "clip": clip, "depth": depth})
            if ext and ext[2] > 0 and ext[3] > 0 and role in ("list", "scroll pane", "viewport", "panel", "filler",
                                                              "table", "tree", "page tab list", "dialog"):
                clip = intersect(clip, ext) if clip else ext
        try:
            n = node.get_child_count()
        except Exception:
            n = 0
        for i in range(n):
            try:
                visit(node.get_child_at_index(i), depth + 1, frame, clip)
            except Exception:
                continue

    for i in range(desk.get_child_count()):
        app = desk.get_child_at_index(i)
        if (app.get_name() or "").lower().startswith("quickshell"):
            visit(app, 0, None)
    return out


def intersect(a: list[int] | None, b: list[int] | None) -> list[int] | None:
    if not a or not b:
        return a or b
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[0] + a[2], b[0] + b[2]), min(a[1] + a[3], b[1] + b[3])
    return [x1, y1, max(0, x2 - x1), max(0, y2 - y1)]


def inside_fraction(ext: list[int], clip: list[int] | None) -> float:
    if not clip:
        return 1.0
    i = intersect(ext, clip)
    return (i[2] * i[3]) / max(1, ext[2] * ext[3])


def diff_bbox(base_png: str, shot_png: str, *, skip_top: int = 26, thresh: int = 12) -> list[int] | None:
    """Bounding box [x, y, w, h] of what changed between the baseline (nothing open, same theme) and
    the scene, ignoring the top bar's rows. PIL only (C loops), no numpy."""
    from PIL import Image, ImageChops
    a = Image.open(base_png).convert("L")
    b = Image.open(shot_png).convert("L")
    diff = ImageChops.difference(a, b).point(lambda v: 255 if v > thresh else 0)
    if skip_top:
        diff.paste(0, (0, 0, diff.width, skip_top))
    bb = diff.getbbox()
    return [bb[0], bb[1], bb[2] - bb[0], bb[3] - bb[1]] if bb else None


def localize_by_content(db: list[int] | None, frame: list[int], content: list[int] | None,
                        tol: int = 40) -> tuple[int, int] | None:
    """Origin of a layer surface whose AT-SPI extents are surface-relative.

    `content` is the union of the surface's visible element extents (surface coordinates), `db` the
    on-screen diff box. Panels draw a card with even padding around their content, so the content box
    sits centred in the diff box. Refused unless the sizes agree within `tol` and the surface fits."""
    if not db or not content:
        return None
    dx, dy, dw, dh = db
    cx, cy, cw, ch = content
    if cw <= 0 or ch <= 0 or dw + 2 < cw or dh + 2 < ch or dw - cw > tol or dh - ch > tol:
        return None
    ox = dx + (dw - cw) // 2 - cx
    oy = dy + (dh - ch) // 2 - cy
    if ox < -2 or oy < -2 or ox + frame[2] > W + 2 or oy + frame[3] > H + 2:
        return None
    return max(0, ox), max(0, oy)


def union(exts: list[list[int]]) -> list[int] | None:
    exts = [e for e in exts if e and e[2] > 0 and e[3] > 0]
    if not exts:
        return None
    x1 = min(e[0] for e in exts)
    y1 = min(e[1] for e in exts)
    x2 = max(e[0] + e[2] for e in exts)
    y2 = max(e[1] + e[3] for e in exts)
    return [x1, y1, x2 - x1, y2 - y1]


def origin_known(frame: list[int] | None) -> bool:
    """Layer surfaces report window-relative extents. Full-screen ones and the full-width top bar sit at 0,0."""
    if not frame:
        return False
    x, y, w, h = frame
    return (w, h) == (W, H) or (w == W and h <= 48)


def usable(el: dict[str, Any], origins: dict[str, tuple[int, int]] | None = None) -> bool:
    """Named, showing, on screen, not clipped by a scrolled list, in a surface whose origin is known."""
    if not el.get("showing") or not el.get("name") or not el.get("ext"):
        return False
    fr = el.get("frame")
    if not origin_known(fr) and not (origins and str(fr) in (origins or {})):
        return False
    if el["ext"][2] < 6 or el["ext"][3] < 6 or inside_fraction(el["ext"], el.get("clip")) < 0.9:
        return False
    x, y, w, h = to_screen(el, origins)
    if w < 6 or h < 6 or w * h > 0.5 * W * H:
        return False
    return x >= 0 and y >= 0 and x + w <= W and y + h <= H and el["role"] in ROLES_KEEP


def to_screen(el: dict[str, Any], origins: dict[str, tuple[int, int]] | None = None) -> list[int]:
    x, y, w, h = el["ext"]
    if origins and not origin_known(el.get("frame")):
        ox, oy = origins[str(el["frame"])]
        return [x + ox, y + oy, w, h]
    return [x, y, w, h]


def is_topbar(el: dict[str, Any]) -> bool:
    fr = el.get("frame") or [0, 0, 0, 0]
    return fr[2] == W and fr[3] <= 48


INSTR = {
    "ground": ("Click {name}", "Click the {name} {role}", "Where is the {name} {role}?", "Find {name}",
               "Point at {name}", "Select {name}"),
    "ocr": ("Read the text of the {role} at this box", "What does the {role} at this box say?"),
}


def make_records(scene: str, theme: str, image_rel: str, elements: list[dict[str, Any]],
                 rng: random.Random, budget: int, *, origins: dict[str, tuple[int, int]] | None = None,
                 seen: set | None = None, renderer: str = "sway-headless-pixman+qt-software",
                 source: str = "obuntu-synthetic") -> list[dict[str, Any]]:
    """Scene elements first; the always-visible top bar only fills what is left, and the same
    (name, bbox, theme) is never emitted twice across scenes."""
    recs = []
    seen = seen if seen is not None else set()
    good = [e for e in elements if usable(e, origins)]
    rng.shuffle(good)
    good.sort(key=is_topbar)  # stable: scene elements before top-bar ones
    picked = []
    for el in good:
        key = (el["name"], tuple(to_screen(el, origins)), theme if not is_topbar(el) else "")
        if key in seen:
            continue
        seen.add(key)
        picked.append(el)
        if len(picked) >= budget:
            break
    for el in picked:
        x, y, w, h = to_screen(el, origins)
        cx, cy = x + w // 2, y + h // 2
        task = "ocr" if el["role"] in ("label", "static", "heading", "text") and rng.random() < 0.3 else "ground"
        instr = rng.choice(INSTR[task]).format(name=el["name"][:60], role=el["role"].replace("push ", ""))
        recs.append({
            "id": f"{scene}-{len(recs):03d}", "image": image_rel, "width": W, "height": H, "scene": scene,
            "theme": theme, "task": task, "instruction": instr,
            "target": {"name": el["name"], "role": el["role"], "bbox": [x, y, x + w, y + h], "point": [cx, cy],
                       "point_norm": [round(cx * 1000 / W), round(cy * 1000 / H)]},
            "answer": el["name"] if task == "ocr" else None,
            "origin": el.get("origin") or ("layer-0,0" if origin_known(el.get("frame")) else "diff-localised"),
            "source": source, "renderer": renderer,
        })
    return recs


def run_inner(a: argparse.Namespace) -> int:
    facts = assert_sandboxed()
    rng = random.Random(a.seed)
    rt = pathlib.Path(f"/run/user/{os.getuid()}")
    rt.mkdir(parents=True, exist_ok=True)
    os.chmod(rt, 0o700)
    home = pathlib.Path(os.environ["HOME"])
    themes = load_themes(a.themes, rng) or [None]
    write_demo_home(home, themes[0])
    out = pathlib.Path(IN_OUT)
    (out / "images").mkdir(exist_ok=True)
    (out / "a11y").mkdir(exist_ok=True)
    logs = pathlib.Path("/tmp/logs")
    logs.mkdir(exist_ok=True)
    procs: list[subprocess.Popen] = []

    base_env = {k: v for k, v in os.environ.items()}
    base_env.update(XDG_RUNTIME_DIR=str(rt))
    procs.append(subprocess.Popen(["/usr/libexec/at-spi-bus-launcher", "--launch-immediately"], env=base_env,
                                  stdout=open(logs / "atspi.log", "w"), stderr=subprocess.STDOUT))
    swaycfg = pathlib.Path("/tmp/sway.cfg")
    swaycfg.write_text(f"output HEADLESS-1 resolution {W}x{H} position 0 0\ndefault_border none\n")
    sway_env = dict(base_env, WLR_BACKENDS="headless", WLR_RENDERER="pixman", WLR_HEADLESS_OUTPUTS="1",
                    WLR_LIBINPUT_NO_DEVICES="1", LD_LIBRARY_PATH=f"{IN_SWAY}/usr/lib/x86_64-linux-gnu")
    procs.append(subprocess.Popen([f"{IN_SWAY}/usr/bin/sway", "-c", str(swaycfg)], env=sway_env,
                                  stdout=open(logs / "sway.log", "w"), stderr=subprocess.STDOUT))
    sock = None
    for _ in range(100):
        socks = [p for p in rt.glob("wayland-*") if not p.name.endswith(".lock")]
        if socks:
            sock = socks[0].name
            break
        time.sleep(0.1)
    if not sock:
        sys.stderr.write((logs / "sway.log").read_text())
        return 4
    env = dict(base_env, WAYLAND_DISPLAY=sock, QT_QPA_PLATFORM="wayland", QT_QUICK_BACKEND="software",
               QT_LINUX_ACCESSIBILITY_ALWAYS_ON="1", QT_ACCESSIBILITY="1", LIBGL_ALWAYS_SOFTWARE="1",
               QT_WAYLAND_DISABLE_WINDOWDECORATION="1")
    os.environ.update(env)  # AT-SPI walk in this process needs the same session/a11y bus
    shell = f"{IN_QS}/shell.qml"
    procs.append(subprocess.Popen(["qs", "-p", shell], env=env, stdout=open(logs / "qs.log", "w"),
                                  stderr=subprocess.STDOUT))

    def ipc(*args: str, timeout: float = 8) -> subprocess.CompletedProcess:
        return subprocess.run(["qs", "-p", shell, "ipc", "call", *args], env=env, capture_output=True,
                              text=True, timeout=timeout)

    ready = False
    for _ in range(60):
        r = subprocess.run(["qs", "-p", shell, "ipc", "show"], env=env, capture_output=True, text=True, timeout=8)
        if "target launcher" in r.stdout and "target panel" in r.stdout:
            ready = True
            break
        time.sleep(0.5)
    if not ready:
        sys.stderr.write((logs / "qs.log").read_text()[-3000:])
        return 5
    time.sleep(a.settle)

    menu_ids = list(json.loads(pathlib.Path(IN_MENU).read_text()).get("menus") or {"root": 1})
    all_scenes = scenes(menu_ids)
    rng.shuffle(all_scenes)
    captures: list[dict[str, Any]] = []
    (out / "baselines").mkdir(exist_ok=True)
    baselines: dict[str, str] = {}
    cur_theme = None
    for i, sc in enumerate(all_scenes[:max(1, a.max_scenes)]):
        theme = themes[i % len(themes)]
        tname = (theme or {}).get("name", "default")
        if theme is not cur_theme:
            write_demo_home(home, theme)
            time.sleep(0.6)
            cur_theme = theme
        if tname not in baselines:  # nothing open, same theme: the reference for localising popups
            bp = out / "baselines" / f"{tname}.png"
            if subprocess.run(["grim", str(bp)], env=env, capture_output=True, timeout=20).returncode == 0:
                baselines[tname] = f"baselines/{tname}.png"
        if ipc(*sc["open"]).returncode != 0:
            continue
        time.sleep(a.settle)
        img = out / "images" / f"{sc['name']}.png"
        if subprocess.run(["grim", str(img)], env=env, capture_output=True, timeout=20).returncode == 0:
            try:
                els = walk_atspi()
            except Exception as e:  # pragma: no cover - depends on the a11y bus
                els = []
                sys.stderr.write(f"atspi walk failed: {e}\n")
            (out / "a11y" / f"{sc['name']}.json").write_text(json.dumps(els, ensure_ascii=False))
            captures.append({"scene": sc["name"], "theme": tname, "image": f"images/{sc['name']}.png",
                             "a11y": f"a11y/{sc['name']}.json", "baseline": baselines.get(tname, "")})
        ipc(*sc["close"])
        time.sleep(0.3)
    (out / "captures.json").write_text(json.dumps({
        "captures": captures, "resolution": [W, H], "sandbox": facts,
        "renderer": {"WLR_BACKENDS": "headless", "WLR_RENDERER": "pixman", "QT_QUICK_BACKEND": "software"},
        "generated": time.strftime("%Y-%m-%dT%H:%M:%S"), "data": "demo only (empty HOME, no network, no user files)",
    }, indent=1))
    for p in reversed(procs):  # only the PIDs this process started
        p.terminate()
    for p in procs:
        try:
            p.wait(timeout=5)
        except subprocess.TimeoutExpired:
            p.kill()
    stats = build_records(out, limit=a.limit, seed=a.seed)
    print(json.dumps(stats))
    return 0 if stats["records"] else 6


# ------------------------------------------------------------------------------------------------ build
def popup_origins(els: list[dict[str, Any]], db: list[int] | None) -> dict[str, tuple[int, int]]:
    """Origins of popup layer surfaces (surface-relative AT-SPI extents), from the scene's diff box."""
    origins: dict[str, tuple[int, int]] = {}
    if not db:
        return origins
    frames: dict[str, list[int]] = {}
    for e in els:
        fr = e.get("frame")
        if fr and not origin_known(fr) and e.get("showing") and e.get("ext"):
            frames.setdefault(str(fr), fr)
    # one diff box can only be explained by one popup; the dock is in the baseline too, so it never matches
    for key, fr in sorted(frames.items(), key=lambda kv: -kv[1][2] * kv[1][3]):
        content = union([e["ext"] for e in els if str(e.get("frame")) == key and e.get("showing") and e.get("ext")
                         and inside_fraction(e["ext"], [0, 0, fr[2], fr[3]]) >= 0.99])
        o = localize_by_content(db, fr, content)
        if o:
            origins[key] = o
            break
    return origins


def build_records(cap_dir: pathlib.Path, *, limit: int = 50, seed: int = 7, per_scene: int = 0) -> dict[str, Any]:
    """Turn raw captures (captures.json + images + a11y + baselines) into records.jsonl. No compositor,
    no display, no D-Bus: runs anywhere, and is what the unit tests exercise with fixture files."""
    cap_dir = pathlib.Path(cap_dir)
    meta = json.loads((cap_dir / "captures.json").read_text())
    rng = random.Random(seed)
    caps = list(meta.get("captures") or [])
    per_scene = per_scene or max(2, min(8, limit // 8 or 2))
    records: list[dict[str, Any]] = []
    seen: set = set()
    used: list[str] = []
    for c in caps:
        if len(records) >= limit:
            break
        els = json.loads((cap_dir / c["a11y"]).read_text())
        db = None
        if c.get("baseline") and (cap_dir / c["baseline"]).is_file():
            db = diff_bbox(str(cap_dir / c["baseline"]), str(cap_dir / c["image"]))
        recs = make_records(c["scene"], c.get("theme", "default"), c["image"], els, rng,
                            min(per_scene, limit - len(records)), origins=popup_origins(els, db), seen=seen,
                            renderer=meta.get("renderer_tag") or "sway-headless-pixman+qt-software",
                            source=meta.get("source") or "obuntu-synthetic")
        if recs:
            records += recs
            used.append(c["scene"])
    with (cap_dir / "records.jsonl").open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    stats = {"records": len(records), "scenes": used,
             "by_origin": {k: sum(1 for r in records if r["origin"] == k)
                           for k in sorted({r["origin"] for r in records})},
             "by_task": {k: sum(1 for r in records if r["task"] == k) for k in ("ground", "ocr")}}
    (cap_dir / "manifest.json").write_text(json.dumps({**{k: v for k, v in meta.items() if k != "captures"},
                                                        **stats}, indent=1))
    return stats


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out")
    ap.add_argument("--sway-root")
    ap.add_argument("--fetch-sway", metavar="DIR")
    ap.add_argument("--limit", type=int, default=50)
    ap.add_argument("--themes", type=int, default=3)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--settle", type=float, default=1.2, help="seconds to wait after opening a panel")
    ap.add_argument("--timeout", type=int, default=900)
    ap.add_argument("--print-sandbox", action="store_true")
    ap.add_argument("--memory-max", default="4G", help="transient scope memory cap ('' = no scope)")
    ap.add_argument("--cpu-quota", default="400%")
    ap.add_argument("--per-scene", type=int, default=0, help="max records per scene (default limit/8)")
    ap.add_argument("--max-scenes", type=int, default=12, help="panels to capture (capture stage)")
    ap.add_argument("--build", metavar="CAPTURE_DIR",
                    help="offline: rebuild records.jsonl from an existing capture dir (no compositor)")
    ap.add_argument("--disposable-vm", action="store_true",
                    help="required for the capture stage: confirms this is a throwaway VM / CI runner")
    ap.add_argument("--inner", action="store_true", help=argparse.SUPPRESS)
    a = ap.parse_args(argv)
    if a.build:
        print(json.dumps(build_records(pathlib.Path(a.build), limit=a.limit, seed=a.seed, per_scene=a.per_scene)))
        return 0
    return run_inner(a) if a.inner else run_outer(a)


if __name__ == "__main__":
    sys.exit(main())
