#!/usr/bin/env python3
"""gym_guest: the Obuntu Gym's helper INSIDE a throwaway datagen VM.

The host (tools/gym/gym.py) copies tools/gym/ to ~/gym/ in the guest, plus tools/vm/guest/obuntu_capture.py
and tools/datasets/gen_ui_grounding.py into ~/gym/guest/, then runs every task command through here so it
gets the guest's Hyprland session environment (obuntu_capture.Session: XDG_RUNTIME_DIR, WAYLAND_DISPLAY,
HYPRLAND_INSTANCE_SIGNATURE, the session D-Bus, accessibility on).

  gym_guest.py exec 'SHELL CMD'          run CMD with sh -c in the session; prints its stdout, exits with its rc
  gym_guest.py spawn ARGV...             start a GUI app detached (setsid) in the session
  gym_guest.py wait-window REGEX [-t S]  wait until a window whose class or title matches REGEX exists
  gym_guest.py open-url URL              open URL in the default browser (detached)
  gym_guest.py make-png PATH [W H]       write a small solid-colour PNG (stdlib only)
  gym_guest.py make-pdf PATH TEXT        write a one-page PDF showing TEXT (stdlib only)
  gym_guest.py mockweb-start             start the mock web suite on 127.0.0.1:8765 (detached), wait for it
  gym_guest.py mock-reset [SEED]         put the mock web suite back to its seed state (SEED: a seeded world)
  gym_guest.py mock-say CONTACT TEXT     an incoming chat message from CONTACT (id) in the mock Chat app
  gym_guest.py close-class REGEX         politely close every window whose class matches REGEX
  gym_guest.py mark-start                note "the task starts now" (browser_visited only counts later visits)
  gym_guest.py browser-prep              create an empty default login keyring if there is none, so a
                                         Chromium-family browser doesn't stop at a "choose a keyring password" prompt
  gym_guest.py wait-visited REGEX [-t S] wait until the browser's history has a page whose URL matches REGEX
                                         (oracle solutions of real-site tasks: pages load at the internet's pace)
  gym_guest.py type TEXT                 type TEXT into the focused window (wtype; oracle solutions)
  gym_guest.py clients                   window addresses as JSON (before a task)
  gym_guest.py close-new ADDR,ADDR,...   close every window NOT in that list (after a task)
  gym_guest.py perturb SEED [--no-theme] [--no-windows] [--no-monitor]
                                         cheap layout variety that keeps checkers valid (seeded): screen size,
                                         a colour theme, 0-2 distractor terminal windows; prints what it did
  gym_guest.py perturb-reset             undo it (screen size back to the display's own, default theme)
  gym_guest.py observe [--shot PATH]     a compact observation for the trajectory recorder: the active window,
                                         open windows and an element list (AT-SPI + Obuntu's own UI description,
                                         PII-redacted, as computer/perception.py builds it); --shot also saves a
                                         screenshot of THIS VM's display to PATH (grim)

Task setup/teardown commands can call this as "$GYMCTL <subcommand>".
Refuses to run anywhere but an obuntu_vm datagen VM (same guard as obuntu_capture.py), because task
setup deletes and rewrites files and settings in the user's home.
"""
from __future__ import annotations

import json
import os
import pathlib
import re
import signal
import struct
import subprocess
import sys
import tempfile
import time
import urllib.parse
import urllib.request
import zlib
from typing import Any, Callable

HERE = pathlib.Path(__file__).resolve().parent
GYM_HOME = HERE.parent
MOCK_PORT = 8765


def session():
    sys.path.insert(0, str(HERE))
    import obuntu_capture as C  # noqa: E402  (pushed next to this file by gym.py)
    why = C.refusal(True)
    if why:
        sys.exit(f"gym_guest: {why}")
    s = C.Session()
    s.env.update(GYM_HOME=str(GYM_HOME), GYMCTL=f"{sys.executable} {pathlib.Path(__file__).resolve()}",
                 MOCKWEB=f"http://127.0.0.1:{MOCK_PORT}", OBUNTU_DATAGEN_DISPOSABLE="1",
                 # Pilot keeps a full-size frame + the accessibility text per turn (only on this throwaway VM)
                 # so plan and grounding changes can be replayed offline.
                 OBUNTU_PILOT_KEEP_FRAMES="1")
    return s


NEEDS_PERSON = ("handoff", "needs_foreground", "needs_you")   # Pilot task states only a person can end
HANDED_OFF_RC = 125


def _waiting_on_person(env: dict[str, str], pgid: int) -> str:
    """The question/handoff of a Pilot task started by this exec (same process group) that waits for a person."""
    idx = pathlib.Path(env.get("XDG_RUNTIME_DIR", "")) / "obuntu" / "computer" / "tasks" / "index.json"
    try:
        rows = json.loads(idx.read_text())
    except Exception:
        return ""
    for r in rows if isinstance(rows, list) else []:
        if not isinstance(r, dict) or r.get("status") not in NEEDS_PERSON:
            continue
        try:
            if os.getpgid(int(r.get("pid") or 0)) == pgid:
                return f"{r.get('status')}: {r.get('question') or r.get('caption') or ''}"[:300]
        except (OSError, ValueError):
            continue
    return ""


def run_group(cmd: str, env: dict[str, str], timeout: float, handoff_grace: float = 0.0) -> tuple[int, str, str]:
    """sh -c CMD in its own process group. On timeout (rc 124) the WHOLE group is killed: killing only `sh` left
    the agent running, still holding Pilot's control record, and every later task waited behind it.
    handoff_grace > 0: a Pilot task of this group that waits for a person (handoff / question) that long is
    ended too (rc 125): nobody answers in the Gym, so it would only burn the rest of the timeout."""
    with tempfile.TemporaryFile() as fo, tempfile.TemporaryFile() as fe:
        p = subprocess.Popen(["sh", "-c", cmd], env=env, stdout=fo, stderr=fe, stdin=subprocess.DEVNULL,
                             start_new_session=True)
        end = time.monotonic() + timeout
        waiting_since, why, rc = None, "", None
        while rc is None:
            try:
                rc = p.wait(timeout=1.0)
                break
            except subprocess.TimeoutExpired:
                pass
            if time.monotonic() > end:
                rc = 124
            elif handoff_grace > 0:
                w = _waiting_on_person(env, p.pid)
                if not w:
                    waiting_since = None
                elif waiting_since is None:
                    waiting_since, why = time.monotonic(), w
                elif time.monotonic() - waiting_since >= handoff_grace:
                    rc = HANDED_OFF_RC
        if rc in (124, HANDED_OFF_RC):
            _kill_group(p)       # only then: a normal setup command may leave apps it started with &
        fo.seek(0)
        fe.seek(0)
        out = fo.read().decode(errors="replace")   # replace: a check may read a binary file
        err = fe.read().decode(errors="replace")
    if rc == HANDED_OFF_RC:
        err += f"\ngym_guest: ended after {handoff_grace:.0f}s waiting for a person ({why})\n"
    return rc, out, err


def _kill_group(p: subprocess.Popen) -> None:
    """TERM, then KILL, the exec's whole process group."""
    for sig, wait in ((signal.SIGTERM, 3.0), (signal.SIGKILL, 1.0)):
        try:
            os.killpg(p.pid, sig)
        except ProcessLookupError:
            return
        t = time.monotonic() + wait
        while time.monotonic() < t:
            try:
                os.killpg(p.pid, 0)
            except ProcessLookupError:
                return
            time.sleep(0.1)
    if p.poll() is None:
        p.wait(timeout=5)


FORM_LAYER = "obuntu-form"   # the shell's modal form: it dims the screen and holds the keyboard until answered
SHELL_CFG = "/usr/share/obuntu/quickshell/shell.qml"
FIRST_RUN = ("obuntu-first-boot", "obuntu-apps-setup", "obuntu-form")


def form_open(layers: Any) -> bool:
    """Is the shell's modal form on screen? `layers` is `hyprctl layers -j`."""
    return any(l.get("namespace") == FORM_LAYER for mon in (layers or {}).values()
               for lvl in (mon.get("levels") or {}).values() for l in lvl or [])


def plain_desktop(layers: Callable[[], Any], close: Callable[[], None], *, wait: float = 30.0, still: float = 3.0,
                  sleep: Callable[[float], None] = time.sleep, clock: Callable[[], float] = time.monotonic) -> bool:
    """Close any first-run or left-over form, and say whether the desktop then stays clear for `still` seconds.
    A form that opens during the wait (first boot races with us) is closed too."""
    end, clear = clock() + wait, None
    close()
    while clock() < end:
        if form_open(layers()):
            clear = None
            close()
        else:
            clear = clock() if clear is None else clear
            if clock() - clear >= still:
                return True
        sleep(0.5)
    return False


def close_forms(env: dict[str, str]) -> None:
    """End the first-run scripts (parents first, so none opens the next form), then dismiss what is on screen."""
    state = pathlib.Path(env.get("XDG_STATE_HOME") or pathlib.Path.home() / ".local/state") / "obuntu"
    state.mkdir(parents=True, exist_ok=True)
    (state / "first-boot-done").touch()
    for name in FIRST_RUN:
        subprocess.run(["pkill", "-f", f"/{name}( |$)"], env=env, check=False)
    user = pathlib.Path(env.get("XDG_CONFIG_HOME") or pathlib.Path.home() / ".config") / "quickshell/obuntu/shell.qml"
    cfg = str(user) if user.is_file() else SHELL_CFG   # the same choice obuntu-form makes
    try:
        subprocess.run(["qs", "-p", cfg, "ipc", "call", "form", "cancel"], env=env, check=False, timeout=10,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    except (OSError, subprocess.TimeoutExpired):
        pass   # plain_desktop looks again and reports what is still there


def png_bytes(w: int, h: int, rgb: tuple[int, int, int] = (70, 130, 180)) -> bytes:
    row = b"\x00" + bytes(rgb) * w
    raw = zlib.compress(row * h, 9)

    def chunk(kind: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data) & 0xFFFFFFFF)
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
            + chunk(b"IDAT", raw) + chunk(b"IEND", b""))


# The Secret Service's "create a collection without a prompt" call (gnome-keyring's internal interface),
# over one D-Bus connection: an empty-password "login" keyring set as the default.
KEYRING_PY = """
import dbus
bus = dbus.SessionBus()
svc = bus.get_object("org.freedesktop.secrets", "/org/freedesktop/secrets")
S = dbus.Interface(svc, "org.freedesktop.Secret.Service")
if S.ReadAlias("default") != "/":
    print("default keyring exists")
else:
    _, sess = S.OpenSession("plain", dbus.String("", variant_level=1))
    I = dbus.Interface(svc, "org.gnome.keyring.InternalUnsupportedGuiltRiddenInterface")
    col = I.CreateWithMasterPassword({"org.freedesktop.Secret.Collection.Label": dbus.String("login", variant_level=1)},
                                     (sess, dbus.ByteArray(b""), dbus.ByteArray(b""), "text/plain"))
    S.SetAlias("default", col)
    print("created an empty default keyring")
"""


def pdf_bytes(text: str) -> bytes:
    t = text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
    content = f"BT /F1 16 Tf 24 100 Td ({t}) Tj ET".encode("latin-1", "replace")
    objs = [b"<</Type/Catalog/Pages 2 0 R>>", b"<</Type/Pages/Kids[3 0 R]/Count 1>>",
            b"<</Type/Page/Parent 2 0 R/MediaBox[0 0 420 200]/Contents 4 0 R/Resources<</Font<</F1 5 0 R>>>>>>",
            b"<</Length %d>>stream\n" % len(content) + content + b"\nendstream",
            b"<</Type/Font/Subtype/Type1/BaseFont/Helvetica>>"]
    out, offs = bytearray(b"%PDF-1.4\n"), []
    for i, o in enumerate(objs, 1):
        offs.append(len(out))
        out += b"%d 0 obj\n" % i + o + b"\nendobj\n"
    xref = len(out)
    out += b"xref\n0 %d\n0000000000 65535 f \n" % (len(objs) + 1)
    out += b"".join(b"%010d 00000 n \n" % o for o in offs)
    out += b"trailer<</Size %d/Root 1 0 R>>\nstartxref\n%d\n%%%%EOF\n" % (len(objs) + 1, xref)
    return bytes(out)


def mock_up() -> bool:
    try:
        urllib.request.urlopen(f"http://127.0.0.1:{MOCK_PORT}/state?app=wiki", timeout=2).read()
        return True
    except Exception:
        return False


OBS_MAX_ELEMENTS = 80
OBS_KEYS = ("id", "role", "name", "value", "source", "focused", "checked", "editable")


def compact_element(e: dict) -> dict:
    """UIElement.to_dict() -> the recorder's compact form: no empty or false fields, rect as [x, y, w, h]."""
    out = {k: e[k] for k in OBS_KEYS if k in e and e[k] not in ("", None, False)}
    r = e.get("rect") or {}
    out["rect"] = [int(r.get("x", 0)), int(r.get("y", 0)), int(r.get("w", 0)), int(r.get("h", 0))]
    return out


def observe(s, shot: str = "") -> dict:
    """What an actor would see right now, from perception.observe_desktop (tier atspi: the accessibility
    tree plus `qs ipc call ui describe` for Obuntu's own panels, bar and dock). Never raises: a failed
    observation is recorded as {"error": ...} so a trajectory still has its actions."""
    os.environ.update(s.env)
    sys.path.insert(0, "/usr/local/lib/obuntu")
    obs: dict = {}
    try:
        from computer import perception as P  # noqa: E402
        st = P.observe_desktop(tier="atspi", redact_pii=True, max_elements=OBS_MAX_ELEMENTS)
        for _ in range(2):  # under host load the shell's ipc sometimes answers late: an empty list is retried
            if st.elements:
                break
            time.sleep(1.5)
            st = P.observe_desktop(tier="atspi", redact_pii=True, max_elements=OBS_MAX_ELEMENTS)
        obs = {"active": {k: st.active_window.get(k) for k in ("class", "title", "x", "y", "w", "h")
                          if k in st.active_window},
               "windows": [{"class": w.get("class", ""), "title": str(w.get("title", ""))[:80]}
                           for w in st.windows][:20],
               "elements": [compact_element(e.to_dict()) for e in st.elements][:OBS_MAX_ELEMENTS],
               "tiers": list(st.tiers_used)}
        try:
            P.cleanup_state_files(st)
        except Exception:
            pass
    except Exception as e:  # perception unavailable (older image): windows from Hyprland only
        obs = {"error": f"{type(e).__name__}: {e}"[:200],
               "windows": [{"class": c.get("class", ""), "title": str(c.get("title", ""))[:80]}
                           for c in s.hypr("clients") or []][:20]}
    if shot:
        try:
            pathlib.Path(shot).parent.mkdir(parents=True, exist_ok=True)
            r = subprocess.run(["grim", "-l", "1", shot], env=s.env, capture_output=True, timeout=20)
            if r.returncode == 0:
                obs["screenshot"] = pathlib.Path(shot).name
        except Exception:
            pass
    return obs


PERTURB_MODES = ["1920x1080@75.00", "1920x1200@59.88", "1680x1050@59.95", "1440x900@59.89", "1360x768@60.02",
                 "1280x1024@60.02", "1024x768@60.00"]
PERTURB_SCALES = [1, 1, 1, 1.25]
PERTURB_THEMES = ["catppuccin", "catppuccin-latte", "dracula", "everforest", "gruvbox", "kanagawa", "nord",
                  "rose-pine", "rose-pine-dawn", "solarized", "tokyo-night", "obuntu-obsidian"]
PERTURB_TITLES = ["scratch notes", "build log", "todo", "logs", "scratch", "monitor", "tmp", "session 2"]
DEFAULT_THEME = "obuntu-obsidian"
PERTURB_STATE = pathlib.Path.home() / ".local/state/obuntu-gym/perturb.json"


def perturb(s, seed: int, theme: bool = True, windows: bool = True, monitor: bool = True) -> dict:
    """Seeded layout variety before a task's setup. None of it touches what the checkers read (files, settings,
    the mock apps, window classes of the apps tasks use): the screen size, the colour theme (skipped for
    settings tasks) and distractor terminals of their own class (skipped for window tasks)."""
    import random
    rng = random.Random(seed)
    done: dict = {"seed": seed}
    if monitor:
        mons = s.hypr("monitors") or []
        if mons:
            mode, scale = rng.choice(PERTURB_MODES), rng.choice(PERTURB_SCALES)
            r = s.run("hyprctl", "keyword", "monitor", f"{mons[0]['name']},{mode},0x0,{scale}")
            if r.returncode == 0:
                done.update(mode=mode.split("@")[0], scale=scale)
                time.sleep(1.0)
    th = rng.choice(PERTURB_THEMES)
    if theme and rng.random() < 0.35:   # a theme switch reloads the whole shell (slow): only some attempts
        r = s.run("obuntu-theme-set", th, timeout=60)
        if r.returncode == 0:
            done["theme"] = th
    if windows:
        for i in range(rng.choice([0, 0, 1, 2])):
            title = rng.choice(PERTURB_TITLES)
            subprocess.Popen(["setsid", "-f", "foot", "-a", f"gym-distractor-{i}", "-T", title, "sleep", "3600"],
                             env=s.env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                             stdin=subprocess.DEVNULL, start_new_session=True)
            done.setdefault("windows", []).append(title)
        if done.get("windows"):
            time.sleep(2.0)
    PERTURB_STATE.parent.mkdir(parents=True, exist_ok=True)
    PERTURB_STATE.write_text(json.dumps(done))
    return done


def perturb_reset(s) -> None:
    prev = json.loads(PERTURB_STATE.read_text()) if PERTURB_STATE.is_file() else {}
    if "mode" in prev:
        mons = s.hypr("monitors") or []
        if mons:
            s.run("hyprctl", "keyword", "monitor", f"{mons[0]['name']},1920x1080@75.00,0x0,1")
    if "theme" in prev:
        s.run("obuntu-theme-set", DEFAULT_THEME, timeout=60)
    PERTURB_STATE.unlink(missing_ok=True)


def main(argv: list[str]) -> int:
    if not argv:
        print(__doc__)
        return 2
    cmd, args = argv[0], argv[1:]
    if cmd == "make-png":  # no session needed
        w, h = (int(args[1]), int(args[2])) if len(args) >= 3 else (640, 400)
        p = pathlib.Path(os.path.expanduser(args[0]))
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(png_bytes(w, h))
        return 0
    if cmd == "make-pdf":
        p = pathlib.Path(os.path.expanduser(args[0]))
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(pdf_bytes(" ".join(args[1:]) or "Obuntu Gym"))
        return 0
    s = session()
    if cmd == "exec":
        rc, out, err = run_group(" ".join(args), s.env, float(os.environ.get("GYM_EXEC_TIMEOUT", "900")),
                                 float(os.environ.get("GYM_HANDOFF_GRACE", "0") or 0))
        sys.stdout.write(out)
        sys.stderr.write(err[-4000:])
        return rc
    if cmd == "spawn":
        subprocess.Popen(["setsid", "-f", *args], env=s.env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                         stdin=subprocess.DEVNULL, start_new_session=True)
        return 0
    if cmd == "open-url":
        subprocess.Popen(["setsid", "-f", "xdg-open", args[0]], env=s.env, stdout=subprocess.DEVNULL,
                         stderr=subprocess.DEVNULL, stdin=subprocess.DEVNULL, start_new_session=True)
        return 0
    if cmd == "wait-window":
        timeout = float(args[args.index("-t") + 1]) if "-t" in args else 30.0
        rx = re.compile(args[0])
        end = time.time() + timeout
        while time.time() < end:
            for c in s.hypr("clients") or []:
                if rx.search(str(c.get("class", ""))) or rx.search(str(c.get("title", ""))):
                    time.sleep(1.0)  # let it finish mapping before the agent looks
                    return 0
            time.sleep(0.5)
        print(f"no window matching {args[0]!r} after {timeout:.0f}s", file=sys.stderr)
        return 1
    if cmd == "mockweb-start":
        if mock_up():
            return 0
        state = pathlib.Path.home() / ".local/state/obuntu-gym/mockweb.json"
        subprocess.Popen(["setsid", "-f", sys.executable, str(GYM_HOME / "mockweb" / "server.py"), "serve",
                          "--port", str(MOCK_PORT), "--state", str(state)], env=s.env, stdout=subprocess.DEVNULL,
                         stderr=subprocess.DEVNULL, stdin=subprocess.DEVNULL, start_new_session=True)
        for _ in range(40):
            if mock_up():
                return 0
            time.sleep(0.25)
        return 1
    if cmd == "mock-reset":
        seed = int(args[0]) if args else 0
        urllib.request.urlopen(urllib.request.Request(f"http://127.0.0.1:{MOCK_PORT}/reset",
                                                      data=f"seed={seed}".encode(), method="POST"), timeout=5).read()
        return 0
    if cmd == "mock-say":
        data = urllib.parse.urlencode({"contact": args[0], "text": " ".join(args[1:])}).encode()
        urllib.request.urlopen(urllib.request.Request(f"http://127.0.0.1:{MOCK_PORT}/inject", data=data,
                                                      method="POST"), timeout=5).read()
        return 0
    if cmd == "close-class":
        rx = re.compile(args[0])
        for c in s.hypr("clients") or []:
            if rx.search(str(c.get("class", ""))) or rx.search(str(c.get("initialClass", ""))):
                s.dispatch("closewindow", f"address:{c['address']}")
        for _ in range(20):
            if not any(rx.search(str(c.get("class", ""))) for c in s.hypr("clients") or []):
                return 0
            time.sleep(0.25)
        # ignored the polite close (imv sometimes does): end the process, only in this throwaway VM
        for c in s.hypr("clients") or []:
            if (rx.search(str(c.get("class", ""))) or rx.search(str(c.get("initialClass", "")))) and c.get("pid", 0) > 1:
                s.run("kill", str(c["pid"]))
        for _ in range(12):
            if not any(rx.search(str(c.get("class", ""))) for c in s.hypr("clients") or []):
                return 0
            time.sleep(0.25)
        return 0
    if cmd == "mark-start":
        p = pathlib.Path.home() / ".local/state/obuntu-gym/task-start"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(f"{time.time():.3f}\n")
        return 0
    if cmd == "browser-prep":
        r = subprocess.run([sys.executable, "-c", KEYRING_PY], env=s.env, capture_output=True, text=True, timeout=30)
        print((r.stdout + r.stderr).strip()[-300:])
        return 0  # best effort: a guest without gnome-keyring simply has no prompt to avoid
    if cmd == "wait-visited":
        timeout = float(args[args.index("-t") + 1]) if "-t" in args else 60.0
        sys.path.insert(0, str(GYM_HOME))
        import checkers as K  # noqa: E402
        end = time.time() + timeout
        while time.time() < end:
            r = subprocess.run([sys.executable, "-c", K.HIST_PY], env=s.env, capture_output=True, text=True,
                               errors="replace", timeout=30)
            try:
                visits = json.loads(r.stdout.strip().splitlines()[-1]).get("visits", [])
            except (ValueError, IndexError, AttributeError):
                visits = []
            if any(re.search(args[0], str(v.get("url", "")), re.I) for v in visits):
                return 0
            time.sleep(2)
        print(f"no visited page matching {args[0]!r} after {timeout:.0f}s", file=sys.stderr)
        return 1
    if cmd == "type":
        r = subprocess.run(["wtype", "--", " ".join(args)], env=s.env, timeout=120)
        return r.returncode
    if cmd == "plain-desktop":
        ok = plain_desktop(lambda: s.hypr("layers"), lambda: close_forms(s.env))
        print("clear" if ok else "a form still covers the desktop")
        return 0 if ok else 1
    if cmd == "clients":
        print(json.dumps(sorted(c.get("address", "") for c in s.hypr("clients") or [])))
        return 0
    if cmd == "close-new":
        keep = set(a for a in (args[0] if args else "").split(",") if a)
        for c in s.hypr("clients") or []:
            if c.get("address") not in keep:
                s.dispatch("closewindow", f"address:{c['address']}")
        time.sleep(1.0)
        for c in s.hypr("clients") or []:  # anything that ignored the polite close (only windows the task opened)
            if c.get("address") not in keep and c.get("pid", 0) > 1:
                s.run("kill", str(c["pid"]))
        return 0
    if cmd == "perturb":
        print(json.dumps(perturb(s, int(args[0]), "--no-theme" not in args, "--no-windows" not in args,
                                 "--no-monitor" not in args)))
        return 0
    if cmd == "perturb-reset":
        perturb_reset(s)
        return 0
    if cmd == "observe":
        shot = args[args.index("--shot") + 1] if "--shot" in args else ""
        print(json.dumps(observe(s, shot), separators=(",", ":")))
        return 0
    print(f"unknown command {cmd!r}\n{__doc__}", file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
