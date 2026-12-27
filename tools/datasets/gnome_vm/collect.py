#!/usr/bin/env python3
"""Drive the GNOME corpus VM (run.sh) over ssh and save snapshots: <out>/<app>-<NNNN>.png + .json.

    collect.py --vm-dir ~/obuntu-models/gnome-vm --out ~/obuntu-models/gnome-vm/snapshots [--steps 60] [--apps writer,calc]

Per app: launch it on made-up content, snapshot, then a random walk. Each step clicks a safe element from the
last snapshot (menus, tabs, buttons; never quit/close/delete-like names) or presses Escape, waits for the UI to
settle, and snapshots again. The VM is a throwaway overlay, so nothing here needs undoing. Labels are built
later by build_rows.py from the accessibility tree, not from these clicks.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import random
import re
import shlex
import subprocess
import sys
import time
from typing import Any

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import build_rows as BR  # noqa: E402

# the desktop session's environment; gnome-control-center exits without XDG_CURRENT_DESKTOP
ENV = ("export DISPLAY=:0 XAUTHORITY=/run/user/1000/gdm/Xauthority DBUS_SESSION_BUS_ADDRESS=unix:path=/run/user/1000/bus "
       "XDG_CURRENT_DESKTOP=ubuntu:GNOME XDG_SESSION_TYPE=x11 XDG_RUNTIME_DIR=/run/user/1000;")
ELECTRON = "--no-first-run --no-default-browser-check --force-renderer-accessibility --password-store=basic"
# app label -> shell command run in the guest session. Writer/Calc/Impress open the made-up files from setup.
APPS: dict[str, str] = {
    "writer": "soffice --norestore --writer ~/Documents/report.odt",
    "calc": "soffice --norestore --calc ~/Documents/budget.ods",
    "impress": "soffice --norestore --impress ~/Documents/slides.odp",
    "chrome": f"google-chrome {ELECTRON} file://$HOME/site/index.html",
    "vscode": f"code {ELECTRON} --disable-workspace-trust ~/project ~/project/app.py",
    "thunderbird": "thunderbird",
    "files": "nautilus ~/Documents",
    "settings": "gnome-control-center {panel}",
    "text-editor": "gnome-text-editor ~/Documents/notes.txt",
    "calculator": "gnome-calculator",
}
SETTINGS_PANELS = ("display", "sound", "power", "mouse", "keyboard", "background", "notifications", "search",
                   "multitasking", "applications", "privacy", "sharing", "region", "universal-access",
                   "system", "online-accounts", "wellbeing", "network")
UNSAFE = re.compile(r"\b(quit|exit|close|log ?out|power|shut ?down|restart|reboot|delete|remove|trash|erase|"
                    r"uninstall|sign ?out|lock|suspend|reset|discard|don.t save|kill|end session)\b", re.I)
SAFE_ROLES = {"push button", "toggle button", "menu", "menu item", "page tab", "list item", "check box",
              "radio button", "combo box", "link", "tree item", "icon"}

OVERVIEW_OFF = ("gdbus call --session --dest org.gnome.Shell --object-path /org/gnome/Shell --method "
                "org.freedesktop.DBus.Properties.Set org.gnome.Shell OverviewActive '<false>' >/dev/null 2>&1;")
# per session: the "upgrade to the next release" prompt would cover every screen ([c]: pkill must not match itself)
SESSION_FIXES = ("dpkg -s python3-xlib >/dev/null 2>&1 || sudo DEBIAN_FRONTEND=noninteractive apt-get install -y -q "
                 "python3-xlib >/dev/null 2>&1; sudo sed -i 's/^Prompt=.*/Prompt=never/' /etc/update-manager/release-upgrades; "
                 "pkill -f '[c]heck-new-release'; "
                 # the crash reporter's dialogs steal focus and cover the app being walked
                 "sudo systemctl disable --now apport >/dev/null 2>&1; sudo sed -i 's/^enabled=1/enabled=0/' "
                 "/etc/default/apport; pkill -f '[a]pport-gtk'; sudo rm -f /var/crash/*; " + OVERVIEW_OFF + " true")
# [x]-patterns: `pkill -f` would otherwise match this very ssh command line and kill it half-way
CLOSE_APPS = ("pkill -f '[s]office'; pkill -f '/opt/google/[c]hrome/'; pkill -f '/usr/share/[c]ode/'; "
              "pkill -f '[t]hunderbird'; pkill -x nautilus; pkill -f '[g]nome-control-center'; "
              "pkill -f '[g]nome-text-editor'; pkill -f '[g]nome-calculator'; "
              # Thunderbird opens its sign-in and donate links in the snap Firefox, which outlived the walk
              "pkill -f '/snap/[f]irefox/'; pkill -f '[a]pport-gtk'; sleep 1; true")
SETUP = r'''
set -e
mkdir -p ~/Documents ~/project ~/site
cd ~/Documents
python3 - <<'PY'
import csv, random
r = random.Random(7)
items = ["Rent", "Groceries", "Transport", "Utilities", "Insurance", "Phone", "Internet", "Books", "Gym", "Gifts"]
with open("budget.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["Item", "January", "February", "March", "Total"])
    for i, it in enumerate(items, 2):
        w.writerow([it] + [r.randint(20, 900) for _ in range(3)] + [f"=SUM(B{i}:D{i})"])
open("report.html", "w").write("<h1>Quarterly Field Report</h1><h2>Summary</h2><p>" + " ".join(
    r.choice(["The survey", "Our team", "Each site", "The pilot"]) + " " + r.choice(["measured", "reviewed", "planned"])
    + " " + r.choice(["water quality.", "soil samples.", "the route.", "costs."]) for _ in range(60)) +
    "</p><h2>Results</h2><ul><li>North site: stable</li><li>East site: improving</li></ul>")
open("notes.txt", "w").write("Shopping list\n- apples\n- rice\n\nCall the plumber on Tuesday.\n")
open("slides.html", "w").write("<h1>Project Kickoff</h1><p>Goals, timeline, team.</p>")
for n in ("invoice-2025-03.txt", "holiday-plan.txt", "minutes-team-meeting.txt", "recipe-lentil-soup.txt"):
    open(n, "w").write(n + "\n")
PY
soffice --headless --convert-to ods budget.csv >/dev/null 2>&1
soffice --headless --convert-to odt report.html >/dev/null 2>&1
soffice --headless --convert-to odp slides.html >/dev/null 2>&1 || cp report.odt slides.odp
mkdir -p Photos Archive Letters
cat > ~/project/app.py <<'PY'
"""A small inventory tool (made-up sample project)."""
from dataclasses import dataclass


@dataclass
class Item:
    name: str
    count: int


def restock(items: list[Item], minimum: int = 5) -> list[str]:
    return [i.name for i in items if i.count < minimum]
PY
printf '# Inventory\n\nRun `python3 app.py`.\n' > ~/project/README.md
python3 - <<'PY'
import pathlib
site = pathlib.Path.home() / "site"
nav = '<nav><a href="index.html">Home</a> | <a href="form.html">Sign up</a> | <a href="table.html">Prices</a></nav>'
(site / "index.html").write_text(f"<title>Green Valley Library</title>{nav}<h1>Green Valley Library</h1>"
    "<p>Opening hours, events and the catalogue.</p><button>Search catalogue</button> <button>Renew a loan</button>"
    "<h2>Events</h2><ul><li><a href='#'>Story time</a></li><li><a href='#'>Chess club</a></li></ul>")
(site / "form.html").write_text(f"<title>Sign up</title>{nav}<h1>Membership</h1><form><label>Full name <input></label><br>"
    "<label>Email <input type=email></label><br><label><input type=checkbox> Newsletter</label><br>"
    "<select><option>Adult</option><option>Child</option></select> <button>Submit</button></form>")
(site / "table.html").write_text(f"<title>Prices</title>{nav}<h1>Room hire</h1><table border=1><tr><th>Room</th><th>Hour</th></tr>"
    "<tr><td>Hall</td><td>12</td></tr><tr><td>Studio</td><td>8</td></tr></table>")
PY
'''


# The host's hardened ssh client allows only post-quantum hybrid key exchange; noble's OpenSSH 9.6 offers the same
# sntrup761 hybrid under its older @openssh.com name.
SSH_OPTS = ["-o", "StrictHostKeyChecking=no", "-o", "UserKnownHostsFile=/dev/null", "-o", "LogLevel=ERROR",
            "-o", "ConnectTimeout=10", "-o", "KexAlgorithms=sntrup761x25519-sha512@openssh.com,sntrup761x25519-sha512"]


class VM:
    def __init__(self, vm_dir: pathlib.Path, port: int) -> None:
        self.key, self.port = vm_dir / "key", port

    def ssh(self, cmd: str, timeout: int = 120, check: bool = False) -> subprocess.CompletedProcess:
        return subprocess.run(
            ["ssh", "-i", str(self.key), "-p", str(self.port), *SSH_OPTS, "ubuntu@127.0.0.1", ENV + cmd],
            capture_output=True, text=True, timeout=timeout, check=check)

    def fetch(self, remote: str, local: pathlib.Path) -> None:
        subprocess.run(["scp", "-q", "-i", str(self.key), "-P", str(self.port), *SSH_OPTS,
                        f"ubuntu@127.0.0.1:{remote}", str(local)], check=True, timeout=120)

    def put(self, local: pathlib.Path, remote: str) -> None:
        subprocess.run(["scp", "-q", "-i", str(self.key), "-P", str(self.port), *SSH_OPTS,
                        str(local), f"ubuntu@127.0.0.1:{remote}"], check=True, timeout=120)

    def wait_session(self, timeout_s: int = 600) -> None:
        t0 = time.time()
        while time.time() - t0 < timeout_s:
            try:
                if self.ssh("xdpyinfo >/dev/null && pgrep -u ubuntu gnome-shell >/dev/null && echo up", 30).stdout.strip() == "up":
                    return
            except subprocess.TimeoutExpired:
                pass
            time.sleep(10)
        raise SystemExit("the VM's GNOME session did not come up")


def choose_action(snap: dict[str, Any], rng: random.Random, apps: tuple[str, ...] | None = None) -> dict[str, Any] | None:
    """A random safe element to click, or None (press Escape instead). With `apps` (BR.SCREEN_APPS[label]) only the
    walked app's own elements: never a browser window that app opened, which would then be walked instead."""
    els = [e for e in snap.get("elements", [])
           if e["role"] in SAFE_ROLES and e["name"].strip() and not UNSAFE.search(e["name"])
           and not BR.held_out(e.get("app", "")) and e.get("app") != "gnome-shell"
           and (apps is None or e.get("app", "").lower() in apps)]
    if not els or rng.random() < 0.2:
        return None
    return rng.choice(els)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--vm-dir", type=pathlib.Path, required=True)
    ap.add_argument("--out", type=pathlib.Path, required=True)
    ap.add_argument("--port", type=int, default=2222)
    ap.add_argument("--steps", type=int, default=60, help="snapshots per app (settings: per panel group)")
    ap.add_argument("--apps", default=",".join(APPS))
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    rng = random.Random(a.seed)
    vm = VM(a.vm_dir, a.port)
    a.out.mkdir(parents=True, exist_ok=True)
    vm.wait_session()
    vm.put(HERE / "guest_snapshot.py", "/tmp/guest_snapshot.py")
    if vm.ssh("test -f ~/Documents/budget.ods && echo ok").stdout.strip() != "ok":
        r = vm.ssh(SETUP, timeout=600)
        print(json.dumps({"setup_rc": r.returncode, "err": r.stderr[-400:]}), flush=True)
    vm.ssh(SESSION_FIXES)
    for app in [x for x in a.apps.split(",") if x]:
        if BR.held_out(app):
            continue
        vm.ssh(SESSION_FIXES)
        done = len(list(a.out.glob(f"{app}-*.json")))
        fails = 0
        while done < a.steps and fails < 5:
            vm.ssh(CLOSE_APPS)  # one app on screen at a time
            time.sleep(2)
            cmd = APPS[app].format(panel=rng.choice(SETTINGS_PANELS))
            vm.ssh(f"nohup sh -c {shlex.quote(cmd)} >/dev/null 2>&1 & sleep 1; true")
            time.sleep(12 if app in ("writer", "calc", "impress", "vscode", "thunderbird", "chrome") else 6)
            # maximise the new window about half of the time: OSWorld screens are mostly maximised apps
            if rng.random() < 0.6:
                vm.ssh("xdotool getactivewindow windowsize 100% 100% 2>/dev/null; xdotool key super+Up; true")
                time.sleep(1.5)
            walk = rng.randint(4, 10)
            for _ in range(walk):
                if done >= a.steps:
                    break
                stem = f"{app}-{done:04d}"
                r = vm.ssh(f"{OVERVIEW_OFF} sleep 0.5; python3 /tmp/guest_snapshot.py /tmp/{stem}", timeout=180)
                if r.returncode != 0:
                    print(json.dumps({"app": app, "snapshot_failed": r.stderr[-300:]}), flush=True)
                    fails += 1
                    break
                vm.fetch(f"/tmp/{stem}.json", a.out / f"{stem}.json")
                vm.fetch(f"/tmp/{stem}.png", a.out / f"{stem}.png")
                vm.ssh(f"rm -f /tmp/{stem}.png /tmp/{stem}.json")
                snap = json.loads((a.out / f"{stem}.json").read_text(encoding="utf-8"))
                print(json.dumps({"app": app, "n": done, "elements": len(snap["elements"]),
                                  "active": snap["active_app"]}), flush=True)
                done += 1
                if not BR.candidates(snap, BR.SCREEN_APPS.get(app)):
                    break  # the app's window is gone (AT-SPI can keep a stale tree): relaunch it
                act = choose_action(snap, rng, BR.SCREEN_APPS.get(app))
                if act is None:
                    vm.ssh("xdotool key Escape; true")
                else:
                    x0, y0, x1, y1 = act["bbox"]
                    vm.ssh(f"xdotool mousemove {int((x0 + x1) / 2)} {int((y0 + y1) / 2)} click 1; true")
                time.sleep(2.5)
            vm.ssh(CLOSE_APPS)
            time.sleep(3)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
