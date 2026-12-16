#!/usr/bin/env python3
"""Obuntu AI latency benchmark: voice command -> S1 -> action, perception, UI-describe, screen detector,
Pilot step overhead. Reads only: no clicks, no keys, no screenshots of the real screen, no clipboard.

  python3 tools/bench/ai_latency.py [--runs 15] [--only s1,perception,describe,det,pilot,startup] [--json out.json]

agentd is started as a throw-away process of this user (private temp socket dir is NOT used: the real
perception client looks at $XDG_RUNTIME_DIR/obuntu/agentd.sock, so a second daemon is only started when
none is running) and its PID, only that PID, is stopped at the end.
The screen detector is timed on a synthetic 1920x1080 picture (onnxruntime from $BENCH_PY if the system
python has none), never on a capture of the real desktop.
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import shutil
import statistics
import subprocess
import sys
import tempfile
import time

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
import obuntu_paths as _paths  # noqa: E402

LIB = _paths.add_obuntu_lib()

PHRASES = ["turn the volume up", "set the brightness to 40", "open firefox", "mute the sound", "switch to dark mode",
           "search for cheap flights to rome", "open the settings", "turn wifi off"]


def stats(xs: list[float]) -> dict:
    xs = sorted(xs)
    return {"n": len(xs), "median_ms": round(statistics.median(xs), 2), "p90_ms": round(xs[min(len(xs) - 1, int(len(xs) * 0.9))], 2),
            "min_ms": round(xs[0], 2)}


def ms_since(t0: float) -> float:
    return (time.perf_counter() - t0) * 1000.0


def timed(fn, runs: int) -> dict:
    out = []
    for _ in range(runs):
        t0 = time.perf_counter()
        fn()
        out.append(ms_since(t0))
    return stats(out)


# ---------------------------------------------------------------- S1 (voice command -> decision)
def bench_s1(runs: int) -> dict:
    from voice import s1
    d, binary = s1.find_model(), shutil.which("obuntu-s1")
    if not d or not binary:
        return {"error": "obuntu-s1 or its model is not installed"}
    env = {**os.environ, "OBUNTU_S1_DIR": str(d)}
    res: dict = {"model_dir": str(d)}
    res["cold_process_per_command"] = timed(lambda: subprocess.run([binary, "classify", PHRASES[0]], env=env, capture_output=True), max(5, runs // 3))
    h = s1.S1(d, binary)
    t0 = time.perf_counter()
    h.predict("hello")
    res["resident_first_call_incl_load"] = {"ms": round(ms_since(t0), 1)}
    i = [0]

    def one():
        h.predict(PHRASES[i[0] % len(PHRASES)])
        i[0] += 1
    res["resident_predict"] = timed(one, runs * 3)
    res["resident_suggest_incl_slots"] = timed(lambda: h.suggest(PHRASES[(i.__setitem__(0, i[0] + 1) or i[0]) % len(PHRASES)]), runs * 3)
    h.close()
    # what a CLI (obuntu-computer / obuntu-tasks) pays when it is its own process
    code = ("import sys,time;sys.path.insert(0,%r);t=time.perf_counter();from voice import s1;"
            "r=s1.suggest(%r);print((time.perf_counter()-t)*1000)" % (str(LIB), PHRASES[0]))
    cli = []
    for _ in range(max(3, runs // 4)):
        t0 = time.perf_counter()
        subprocess.run([sys.executable, "-I", "-c", code], capture_output=True, text=True, env={**os.environ, "OBUNTU_S1_DAEMON": "0"})
        cli.append(ms_since(t0))
    res["fresh_python_process_own_model_no_daemon"] = stats(cli)
    # the shared per-user daemon (obuntu-s1 daemon): needs a runner that has the `daemon` command
    tmp = tempfile.mkdtemp(prefix="s1-bench-")
    denv = {**os.environ, "XDG_RUNTIME_DIR": tmp, "OBUNTU_S1_SOCKET": ""}
    denv.pop("OBUNTU_S1_SOCKET")
    old = {k: os.environ.get(k) for k in ("XDG_RUNTIME_DIR", "OBUNTU_S1_SOCKET")}
    os.environ["XDG_RUNTIME_DIR"] = tmp
    os.environ.pop("OBUNTU_S1_SOCKET", None)
    try:
        dm = s1.S1(d, binary, daemon=True)
        t0 = time.perf_counter()
        ok = dm.predict("hello") is not None and dm._proc is None
        res["daemon_first_call_incl_start"] = {"ms": round(ms_since(t0), 1), "used_daemon": ok}
        if ok:
            res["daemon_suggest_incl_slots"] = timed(lambda: dm.suggest(PHRASES[(i.__setitem__(0, i[0] + 1) or i[0]) % len(PHRASES)]), runs * 3)
            code2 = code.replace("from voice import s1;", "from voice import s1;s1._shared=s1.S1(s1.find_model(),%r,daemon=True);" % binary).replace("r=s1.suggest", "r=s1._shared.suggest")
            via = []
            for _ in range(max(3, runs // 4)):
                t0 = time.perf_counter()
                subprocess.run([sys.executable, "-I", "-c", code2], capture_output=True, text=True, env=denv)
                via.append(ms_since(t0))
            res["fresh_python_process_via_daemon"] = stats(via)
        # stop only the daemon we started: its pid answers the ping
        pong = s1.ask_socket(s1.socket_path(), '{"op":"ping"}')
        if pong and pong.get("pid"):
            os.kill(int(pong["pid"]), 15)
    finally:
        for k, v in old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        shutil.rmtree(tmp, ignore_errors=True)
    return res


# ---------------------------------------------------------------- describe + perception
def _no_clipboard(P):
    P.clipboard_state = lambda *a, **k: ({}, "")          # never touch the clipboard, even to list its types


def bench_describe(runs: int) -> dict:
    from computer import perception as P
    if not os.environ.get("WAYLAND_DISPLAY"):
        return {"error": "no WAYLAND_DISPLAY (needs the live Quickshell)"}
    t0 = time.perf_counter()
    d = P.describe_obuntu_ui()
    first = ms_since(t0)
    return {"first": round(first, 1), "windows": len((d or {}).get("windows", [])) if d else None,
            "steady": timed(P.describe_obuntu_ui, max(5, runs // 2))}


def _perception(runs: int, label: str) -> dict:
    from computer import perception as P
    _no_clipboard(P)
    t0 = time.perf_counter()
    st = P.observe_desktop(tier="atspi")
    first = ms_since(t0)
    r = timed(lambda: P.observe_desktop(tier="atspi"), runs)
    return {"label": label, "first": round(first, 1), "elements": len(st.elements), "tiers": st.tiers_used, "steady": r}


def bench_perception(runs: int) -> dict:
    from computer import agentd_client
    res: dict = {}
    os.environ["OBUNTU_AGENTD"] = "0"
    agentd_client._avail_cache = (0.0, False)
    res["agentd_off"] = _perception(runs, "direct")
    del os.environ["OBUNTU_AGENTD"]
    agentd_client._avail_cache = (0.0, False)
    proc = None
    if not agentd_client.available(refresh=True):
        tmp = tempfile.mkdtemp(prefix="agentd-bench-")
        proc = subprocess.Popen([sys.executable, str(_paths.overlay_dir() / "usr/local/bin/obuntu-agentd")],
                                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, cwd=tmp)
        pid = proc.pid
        try:
            for _ in range(100):
                time.sleep(0.1)
                if agentd_client.available(refresh=True):
                    break
            time.sleep(1.5)      # first background walk
            if agentd_client.available(refresh=True):
                res["agentd_on"] = _perception(runs, f"agentd (own process {pid}, stopped afterwards)")
            else:
                res["agentd_on"] = {"error": "agentd did not come up"}
        finally:
            proc.terminate()
            try:
                proc.wait(5)
            except subprocess.TimeoutExpired:
                proc.kill()
            shutil.rmtree(tmp, ignore_errors=True)
    else:
        res["agentd_on"] = _perception(runs, "agentd (already running)")
    return res


# ---------------------------------------------------------------- screen detector
def _synthetic_screen(path: str) -> None:
    from PIL import Image, ImageDraw
    im = Image.new("RGB", (1920, 1080), (30, 30, 34))
    d = ImageDraw.Draw(im)
    for i in range(14):
        x, y = 80 + (i % 5) * 340, 100 + (i // 5) * 220
        d.rounded_rectangle((x, y, x + 280, y + 56), 8, fill=(60, 60, 70), outline=(120, 120, 130))
        d.text((x + 16, y + 20), f"Button number {i}", fill=(230, 230, 230))
    d.rectangle((80, 900, 900, 950), outline=(160, 160, 170))
    im.save(path)


def bench_det(runs: int) -> dict:
    from computer import screen_det
    py = os.environ.get("BENCH_PY")
    try:
        import onnxruntime  # noqa: F401
    except ImportError:
        if not py:
            return {"error": "python3-onnxruntime is not installed for the system python (the detector is silently OFF for users); "
                             "set BENCH_PY=/path/to/python-with-onnxruntime"}
        r = subprocess.run([py, __file__, "--only", "det", "--json", "-"], capture_output=True, text=True)
        return json.loads(r.stdout)["det"]
    m = screen_det.find_model()
    if not m:
        return {"error": "no detector model"}
    tmp = tempfile.mkdtemp(prefix="det-bench-")
    img = os.path.join(tmp, "s.png")
    _synthetic_screen(img)
    res: dict = {"model": m.name}
    t0 = time.perf_counter()
    det = screen_det.Detector(m)
    res["load_ms"] = round(ms_since(t0), 1)
    t0 = time.perf_counter()
    det.detect(img)
    res["first_detect_ms"] = round(ms_since(t0), 1)
    res["warm_detect"] = timed(lambda: det.detect(img), runs)
    x, _ = det.preprocess(img)
    res["warm_preprocess_only"] = timed(lambda: det.preprocess(img), runs)
    res["warm_session_run_only"] = timed(lambda: det.session.run(None, {det.input: x}), runs)
    shutil.rmtree(tmp, ignore_errors=True)
    return res


# ---------------------------------------------------------------- Pilot loop overhead (no model, no screen)
def bench_pilot(runs: int) -> dict:
    """Runs in a child process inside a throw-away HOME/XDG sandbox (never the live session's Pilot files)."""
    home = tempfile.mkdtemp(prefix="pilot-bench-")
    env = {k: v for k, v in os.environ.items() if k not in ("WAYLAND_DISPLAY", "HYPRLAND_INSTANCE_SIGNATURE", "DBUS_SESSION_BUS_ADDRESS")}
    env.update(HOME=home, XDG_STATE_HOME=f"{home}/state", XDG_CACHE_HOME=f"{home}/cache", XDG_CONFIG_HOME=f"{home}/config",
               XDG_RUNTIME_DIR=f"{home}/run", OBUNTU_TESTING="1", NO_AT_BRIDGE="1")
    pathlib.Path(f"{home}/run").mkdir(parents=True)
    r = subprocess.run([sys.executable, __file__, "--only", "pilot_inner", "--runs", str(runs), "--json", "-"],
                       capture_output=True, text=True, env=env, timeout=300)
    shutil.rmtree(home, ignore_errors=True)
    try:
        return json.loads(r.stdout)["pilot_inner"]
    except Exception:
        return {"error": (r.stderr or r.stdout)[-300:]}


def bench_pilot_inner(runs: int) -> dict:
    sys.path.insert(0, str(LIB / "computer"))
    import importlib
    t = importlib.import_module("computer.pilot_loop_tests")
    PL, P = t.PL, t.P
    res: dict = {}
    steps = 8

    def one_task() -> float:
        calls = [{"content": [t.tool(f"t{i}", "left_click", {"coordinate": [250 + 7 * i, 115 + 3 * i]})], "stop_reason": "tool_use"}
                 for i in range(steps)] + [t.END]
        rec = t.Recorder(*calls)
        t.PAUSE_FLAG_PATH.unlink(missing_ok=True)
        (PL.RUNTIME_DIR / "abort").unlink(missing_ok=True)
        be = P.AnthropicComputerUse(transport=rec, key_lookup=t.keys)
        t0 = time.perf_counter()
        t.run(be, steps=steps + 2)
        return ms_since(t0)
    one_task()
    per = [one_task() / steps for _ in range(max(3, runs // 3))]
    res["loop_overhead_per_step_ms_with_zero_cost_model_screen_actuator_and_sleeps_shortened"] = stats(per)
    # the fixed waits the real loop adds between steps
    res["fixed_waits_per_step_ms"] = {"after_each_step (pilot_loop sleep)": 250,
                                      "settle_wait_agentd_known_idle": 0,
                                      "settle_wait_agentd_off (2-4 screenshots 150 ms apart)": "150-450 + capture/dhash each"}
    return res


# ---------------------------------------------------------------- python start-up on hot paths
def bench_startup(runs: int) -> dict:
    res = {}
    for name, code in {"python_bare": "pass", "import_voice_router": "import voice.router",
                       "import_computer_perception": "import computer.perception",
                       "import_computer_agent": "import computer.agent"}.items():
        full = f"import sys;sys.path.insert(0,{str(LIB)!r});" + code
        xs = []
        for _ in range(max(3, runs // 3)):
            t0 = time.perf_counter()
            subprocess.run([sys.executable, "-I", "-c", full], capture_output=True)
            xs.append(ms_since(t0))
        res[name] = stats(xs)
    return res


SECTIONS = {"s1": bench_s1, "describe": bench_describe, "perception": bench_perception, "det": bench_det,
            "pilot": bench_pilot, "pilot_inner": bench_pilot_inner, "startup": bench_startup}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=15)
    ap.add_argument("--only", default="s1,startup,describe,perception,det,pilot")
    ap.add_argument("--json", default="")
    a = ap.parse_args()
    out = {}
    for k in a.only.split(","):
        try:
            out[k] = SECTIONS[k](a.runs)
        except Exception as e:  # noqa: BLE001
            out[k] = {"error": f"{type(e).__name__}: {e}"}
        if a.json != "-":
            print(f"== {k}\n{json.dumps(out[k], indent=1)}", flush=True)
    if a.json == "-":
        print(json.dumps(out))
    elif a.json:
        pathlib.Path(a.json).write_text(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
