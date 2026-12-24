#!/usr/bin/env python3
"""Obuntu Gym: verifiable computer-use tasks for Obuntu (benchmark + training-data source).

  gym.py list [--split train|heldout] [--tag T]
  gym.py validate                         schema, known checkers, and "doing nothing can't pass" lint
  gym.py run [--tasks GLOB] [--agent CMD] [--vm-dir DIR] [--attempts K] [--out DIR] [--dry-run] ...
  gym.py report DIR [--json]              success rate overall / per tag / difficulty / split, pass@k, steps
  gym.py export DIR --out DIR             TRAIN split only: sft.jsonl (successes) + pairs.jsonl (success vs fail)
  gym.py proven RUN_DIR... --out FILE     merge oracle runs into a checker-proof manifest (per family:
                                          proven / passes before / fails after); `run --proven FILE` then
                                          runs only tasks whose checker is proven
  gym.py run --oracle ...                 run each task's scripted "oracle" solution instead of an agent: proves
                                          the checker fails before and passes after (rows are never exported)

Generated task pools (tools/gym/gen_tasks.py) live outside git, e.g.
  gym.py validate --tasks '~/obuntu-models/gym/tasks-gen/*/*.json'
  gym.py run --oracle --per-family 2 --tasks '~/obuntu-models/gym/tasks-gen/train/*.json'

`run` clones a throwaway VM (tools/vm/obuntu_vm.py), boots it, syncs this checkout's overlay, copies the
gym into the guest, starts the mock web suite, then per task and attempt:
  setup -> pre-check (must FAIL, else the task is discarded) -> agent -> check -> collect -> teardown
and destroys the VM at the end. results.jsonl gets one row per attempt.

The agent is a command template run in the guest's desktop session. Placeholders (shell-quoted):
  {goal} {task_id} {max_steps} {timeout}
Default: obuntu-computer run --json --no-confirm --task-id {task_id} --max-steps {max_steps} -- {goal}

Rewards come ONLY from checkers reading the guest's state (files, settings, `hyprctl`, the mock apps'
/state). What the agent says (its summary, its "ok") is recorded but never counted.
"""
from __future__ import annotations

import argparse
import contextlib
import glob as globmod
import hashlib
import json
import math
import os
import pathlib
import re
import shlex
import subprocess
import sys
import time
import zlib
from collections import defaultdict
from itertools import zip_longest
from typing import Any, Callable, Iterable

HERE = pathlib.Path(__file__).resolve().parent
REPO = HERE.parents[1]
if str(REPO / "tools") not in sys.path:
    sys.path.insert(0, str(REPO / "tools"))
sys.path.insert(0, str(HERE))
import obuntu_paths as _paths  # noqa: E402
import checkers as K  # noqa: E402
import recorder as REC  # noqa: E402

SCHEMA_ID = "obuntu-gym/1"
TAGS = ("settings", "files", "apps", "web", "multi-app", "planner", "install", "games", "internet", "pixel")
SPLITS = ("train", "heldout")
DEFAULT_TASKS = str(HERE / "tasks" / "*.json")
DEFAULT_AGENT = "obuntu-computer run --json --no-confirm --task-id {task_id} --max-steps {max_steps} -- {goal}"
DEFAULT_VM_DIR = pathlib.Path(os.environ.get("OBUNTU_VM_DIR") or (pathlib.Path.home() / "obuntu-models" / "vm"))
DEFAULT_OUT_ROOT = pathlib.Path.home() / "obuntu-models" / "gym"
ID_RE = re.compile(r"^[a-z0-9][a-z0-9-]{2,60}$")
REQUIRED = {"schema", "id", "family", "goal", "setup", "check", "teardown", "tags", "difficulty", "split", "max_steps"}
OPTIONAL = {"requires", "timeout_s", "notes", "oracle", "meta"}
VALID_STATUSES = ("success", "fail")


# ------------------------------------------------------------------------------------------ tasks
def load_tasks(pattern: str = DEFAULT_TASKS) -> list[dict[str, Any]]:
    tasks = []
    for f in sorted(globmod.glob(os.path.expanduser(pattern))):
        try:
            t = json.loads(pathlib.Path(f).read_text())
        except json.JSONDecodeError as e:
            t = {"_error": f"bad JSON: {e}"}
        t["_file"] = f
        tasks.append(t)
    return tasks


def _blank_runner(rc: int) -> Callable[[str], tuple[int, str]]:
    return lambda cmd: (rc, "")


def validate_task(t: dict[str, Any]) -> list[str]:
    name = t.get("id") or pathlib.Path(t.get("_file", "?")).stem
    if "_error" in t:
        return [f"{name}: {t['_error']}"]
    e = [f"{name}: missing {k!r}" for k in sorted(REQUIRED - t.keys())]
    e += [f"{name}: unknown key {k!r}" for k in sorted(t.keys() - REQUIRED - OPTIONAL - {"_file"})]
    if e:
        return e
    if t["schema"] != SCHEMA_ID:
        e.append(f"{name}: schema must be {SCHEMA_ID!r}")
    if not ID_RE.fullmatch(str(t["id"])):
        e.append(f"{name}: bad id")
    if t.get("_file") and pathlib.Path(t["_file"]).stem != t["id"]:
        e.append(f"{name}: file name must be <id>.json")
    if not isinstance(t["goal"], list) or len(t["goal"]) < 3 or not all(isinstance(g, str) and len(g) > 10 for g in t["goal"]):
        e.append(f"{name}: goal needs 3+ phrasings")
    elif len(set(g.lower() for g in t["goal"])) != len(t["goal"]):
        e.append(f"{name}: duplicate goal phrasings")
    for k in ("setup", "teardown", "requires", "oracle"):
        if k in t and (not isinstance(t[k], list) or not all(isinstance(c, str) and c.strip() for c in t[k])):
            e.append(f"{name}: {k} must be a list of shell commands")
    if not t["setup"]:
        e.append(f"{name}: setup is empty (it must put the guest in a known state)")
    if not isinstance(t["tags"], list) or not t["tags"] or any(x not in TAGS for x in t["tags"]):
        e.append(f"{name}: tags must be a non-empty subset of {TAGS}")
    if t["difficulty"] not in (1, 2, 3):
        e.append(f"{name}: difficulty must be 1, 2 or 3")
    if t["split"] not in SPLITS:
        e.append(f"{name}: split must be one of {SPLITS}")
    if not isinstance(t["max_steps"], int) or not 1 <= t["max_steps"] <= 150:
        e.append(f"{name}: max_steps must be 1..150")
    if "meta" in t and not isinstance(t["meta"], dict):
        e.append(f"{name}: meta must be an object")
    if "timeout_s" in t and (not isinstance(t["timeout_s"], int) or t["timeout_s"] < 30):
        e.append(f"{name}: timeout_s must be an int >= 30")
    ce = K.validate_check(t["check"])
    e += [f"{name}: {x}" for x in ce]
    if not ce:
        # Lint: a check that passes whether every guest command succeeds silently or fails silently does
        # not depend on the guest at all, so it would reward doing nothing. (The runtime pre-check right
        # after setup is the real guard; this catches degenerate checks before any VM boots.)
        if all(K.run_check(t["check"], _blank_runner(rc))["passed"] for rc in (0, 1)):
            e.append(f"{name}: check passes against a blank guest (it does not depend on the guest's state)")
    return e


def validate_all(tasks: list[dict[str, Any]]) -> list[str]:
    errs: list[str] = []
    for t in tasks:
        errs += validate_task(t)
    seen: dict[str, str] = {}
    fam_split: dict[str, set[str]] = defaultdict(set)
    for t in tasks:
        if t.get("id") in seen:
            errs.append(f"{t['id']}: duplicate id (also {seen[t['id']]})")
        seen[t.get("id", "?")] = t.get("_file", "?")
        if "family" in t and "split" in t:
            fam_split[t["family"]].add(t["split"])
    for fam, sp in fam_split.items():
        if len(sp) > 1:
            errs.append(f"family {fam}: tasks are in both splits (hold out whole families)")
    return errs


# ------------------------------------------------------------------------------------------ backends
class DryRunBackend:
    """Executes nothing. Answers commands from `responses` ([(regex, rc, stdout)], first match wins; else
    (0, "")), and logs every command. Used by `run --dry-run` and the tests to check the flow."""

    name = "dry-run"

    def __init__(self, responses: list[tuple[str, int, str]] | None = None) -> None:
        self.responses = list(responses or [])
        self.log: list[str] = []

    def start(self) -> None:
        self.log.append("<start>")

    def stop(self) -> None:
        self.log.append("<stop>")

    def run(self, cmd: str, timeout: float = 120, handoff_grace: float = 0) -> tuple[int, str]:
        self.log.append(cmd)
        for rx, rc, out in self.responses:
            if re.search(rx, cmd):
                return rc, out
        return 0, ""

    def pull(self, guest_dir: str, dest: pathlib.Path) -> bool:
        self.log.append(f"<pull {guest_dir}>")
        return False


class VmBackend:
    """A throwaway obuntu_vm clone. Reuses tools/vm/obuntu_vm.py (clone, boot, ssh, push, pull_tar,
    sync_overlay, wait_for_session, destroy); nothing here talks to the host's own desktop."""

    name = "vm"

    def __init__(self, vm_dir: pathlib.Path, *, cpus: int = 4, mem_mb: int = 8192, sync: bool = True,
                 keep: bool = False, host_model_port: int = 0, guest_model_port: int = 8080,
                 vsock: bool = False, vsock_port: int = 0, guest_prep: list[str] | None = None) -> None:
        _paths.add_vm_tools()
        import obuntu_vm  # noqa: E402
        self.V = obuntu_vm
        self.vm_dir = vm_dir
        self.cpus, self.mem_mb, self.sync, self.keep = cpus, mem_mb, sync, keep
        self.clone = "gym-" + time.strftime("%Y%m%d-%H%M%S")
        self._lock: contextlib.ExitStack | None = None
        # A model server on the host (bound to the host's 127.0.0.1 only) shown to the guest as its own
        # 127.0.0.1:<guest_model_port> through an ssh reverse tunnel: Pilot's loopback-only rule holds
        # in the guest and nothing is opened on the network.
        self.host_model_port, self.guest_model_port = int(host_model_port or 0), int(guest_model_port)
        self._tunnel: subprocess.Popen | None = None
        # --vsock (UNTESTED on a real VM): reach the guest's obuntu-agentd over virtio-vsock, ssh as fallback
        self.vsock, self.vsock_port, self.vsock_cid = vsock, int(vsock_port or 0), 0
        self.agent: Any = None
        self.guest_prep = list(guest_prep or [])   # commands run once in the guest session after boot (a run condition)

    def start(self) -> None:
        V = self.V
        V.clone(self.vm_dir, self.clone)
        self._lock = contextlib.ExitStack()
        self._lock.enter_context(V.vm_lock(self.vm_dir))
        V.boot(self.vm_dir, self.clone, cpus=self.cpus, mem_mb=self.mem_mb, **self.vsock_boot_kwargs())
        V.wait_for_session(self.vm_dir, self.clone)
        if self.sync:
            V.sync_overlay(self.vm_dir, self.clone)
        if self.vsock:
            self.agent = self.start_agent_link()
        V.ssh(self.vm_dir, self.clone, ["rm", "-rf", "gym"])
        V.push(self.vm_dir, self.clone, [str(HERE)], "gym")
        guest_files = [str(_paths.vm_tools_dir() / "guest/obuntu_capture.py"),
                       str(REPO / "tools/datasets/gen_ui_grounding.py")]
        vm_guard = _paths.vm_tools_dir() / "guest/vm_guard.py"
        if vm_guard.is_file():
            guest_files.append(str(vm_guard))
        V.push(self.vm_dir, self.clone, guest_files, "gym/guest/")
        r = V.ssh(self.vm_dir, self.clone, ["env", "OBUNTU_DATAGEN_DISPOSABLE=1", "python3", "gym/guest/gym_guest.py",
                                           "mockweb-start"], check=False, timeout=60)
        if r.returncode != 0:
            raise RuntimeError(f"mock web suite did not start in the guest: {r.stderr[-300:]}")
        # A fresh clone starts the daily apt jobs, whose unattended-upgrade holds the dpkg lock for minutes:
        # install tasks would fail at random. This VM is thrown away, so stop them (they stop between packages).
        self.run("sudo -n systemctl stop apt-daily.timer apt-daily-upgrade.timer apt-daily.service "
                 "apt-daily-upgrade.service unattended-upgrades.service >/dev/null 2>&1; true", timeout=300)
        # The base image boots into its first-run windows. The old welcome is a terminal; the newer "Set up your Obuntu"
        # and "Welcome" are modal forms that cover every app and hold the keyboard, and whether they win the race with
        # this code varies from boot to boot. Close them, and never start measuring on a covered desktop.
        self.run("hyprctl dispatch closewindow 'title:^(Welcome to Obuntu.*)$' >/dev/null; true", timeout=60)
        rc, out = self.run(gymctl("plain-desktop"), timeout=90)
        if rc != 0:
            raise RuntimeError(f"the guest's desktop is not clear for a run: {out.strip()[-200:]}")
        # no "choose a password for the new keyring" prompt in front of the browser (best effort)
        V.ssh(self.vm_dir, self.clone, ["env", "OBUNTU_DATAGEN_DISPOSABLE=1", "python3", "gym/guest/gym_guest.py",
                                        "browser-prep"], check=False, timeout=60)
        for cmd in self.guest_prep:
            rc, out = self.run(cmd, timeout=300)
            print(f"gym: guest prep {cmd!r}: rc={rc} {out.strip()[-200:]}", file=sys.stderr)
        if self.host_model_port:
            self._tunnel = self.open_model_tunnel()

    def vsock_boot_kwargs(self) -> dict[str, Any]:
        if not self.vsock:
            return {}
        import vsock_link  # noqa: E402
        ok, why = vsock_link.host_supports_vsock()
        if not ok:
            print(f"gym: --vsock: {why}; using ssh for the agent link", file=sys.stderr)
            return {}
        self.vsock_cid = vsock_link.pick_cid()
        return {"vsock_cid": self.vsock_cid}

    def start_agent_link(self) -> Any:
        import vsock_link  # noqa: E402
        port = self.vsock_port or vsock_link.DEFAULT_PORT
        self.V.ssh(self.vm_dir, self.clone, vsock_link.guest_start_argv(port), check=False, timeout=60)

        def ssh_fn(cmd: list[str], timeout: float) -> tuple[int, str]:
            r = self.V.ssh(self.vm_dir, self.clone, cmd, check=False, timeout=timeout)
            return r.returncode, r.stdout or ""
        link = vsock_link.AgentLink(self.vsock_cid, port, ssh_fn, use_vsock=bool(self.vsock_cid))
        ready = link.wait_ready(30)
        print(f"gym: agent link {'ready over ' + link.transport if ready else 'not ready'}", file=sys.stderr)
        return link

    def tunnel_argv(self) -> list[str]:
        argv, dest = self.V.ssh_base_argv(self.vm_dir, self.clone)
        return [*argv, "-N", "-o", "ExitOnForwardFailure=yes",
                "-R", f"127.0.0.1:{self.guest_model_port}:127.0.0.1:{self.host_model_port}", dest]

    def open_model_tunnel(self) -> subprocess.Popen:
        env = {k: v for k, v in os.environ.items() if k != "SSH_AUTH_SOCK"}
        t = subprocess.Popen(self.tunnel_argv(), env=env, stdin=subprocess.DEVNULL,
                             stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        time.sleep(2)
        if t.poll() is not None:
            raise RuntimeError(f"model tunnel failed: {(t.stderr.read() or b'').decode()[-300:]}")
        return t

    def stop(self) -> None:
        try:
            if self._tunnel and self._tunnel.poll() is None:
                self._tunnel.terminate()
                try:
                    self._tunnel.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    self._tunnel.kill()
            if not self.keep:
                self.V.destroy(self.vm_dir, self.clone)
        finally:
            if self._lock:
                self._lock.close()

    def run(self, cmd: str, timeout: float = 120, handoff_grace: float = 0) -> tuple[int, str]:
        r = self.V.ssh(self.vm_dir, self.clone, ["env", "OBUNTU_DATAGEN_DISPOSABLE=1", f"GYM_EXEC_TIMEOUT={int(timeout)}",
                                                f"GYM_HANDOFF_GRACE={handoff_grace:g}", "python3", "gym/guest/gym_guest.py", "exec", cmd],
                       check=False, timeout=timeout + 30)
        return r.returncode, r.stdout or ""

    def pull(self, guest_dir: str, dest: pathlib.Path) -> bool:
        try:
            self.V.pull_tar(self.vm_dir, self.clone, guest_dir, dest)
            return True
        except (SystemExit, Exception):  # VmError is a SystemExit
            return False


# ------------------------------------------------------------------------------------------ running
def agent_command(template: str, *, goal: str, task_id: str, max_steps: int, timeout: int) -> str:
    vals = {"goal": goal, "task_id": task_id, "max_steps": str(max_steps), "timeout": str(timeout)}
    if "{goal}" not in template:
        raise ValueError("the agent template needs a {goal} placeholder")
    out = template
    for k, v in vals.items():
        out = out.replace("{" + k + "}", shlex.quote(v))
    return out


def parse_agent_json(out: str) -> dict[str, Any]:
    """The last JSON object in the agent's stdout (obuntu-computer --json prints one, indented)."""
    try:
        d = json.loads(out)
        return d if isinstance(d, dict) else {}
    except (json.JSONDecodeError, TypeError):
        pass
    starts = [m.start() for m in re.finditer(r"(?m)^\{", out or "")]
    for s in reversed(starts):
        try:
            d = json.loads(out[s:])
            if isinstance(d, dict):
                return d
        except json.JSONDecodeError:
            continue
    return {}


def pick_goal(task: dict[str, Any], attempt: int, phrasing: str) -> tuple[int, str]:
    goals = task["goal"]
    i = 0 if phrasing == "first" else attempt % len(goals)
    return i, goals[i]


def gymctl(sub: str) -> str:
    return f'$GYMCTL {sub}'


ORACLE = "<oracle>"


# Families whose checks or oracles look at windows, the focused window or the terminal itself get no distractor
# windows; settings and theme families keep their own theme. Everything else varies freely.
NO_DISTRACTORS = ("gen-window-", "gen-workspace-", "gen-app-open", "gen-default-terminal", "gen-install-launch",
                  "window-", "workspace-")


def perturb_args(task: dict[str, Any], attempt: int) -> str:
    fam = str(task.get("family", ""))
    flags = []
    if "settings" in task.get("tags", []) or "theme" in fam or "settings" in fam or "dock" in fam:
        flags.append("--no-theme")
    if fam.startswith(NO_DISTRACTORS) or "terminal" in fam:
        flags.append("--no-windows")
    seed = zlib.crc32(f"{task['id']}/{attempt}".encode())
    return " ".join([str(seed), *flags])


def task_sha(task: dict[str, Any]) -> str:
    """Fingerprint of what a checker proof depends on: change the setup, check, oracle or teardown and an
    earlier proof no longer counts."""
    core = {k: task.get(k) for k in ("setup", "check", "oracle", "teardown", "requires")}
    return hashlib.sha256(json.dumps(core, sort_keys=True).encode()).hexdigest()[:16]


def proof_outcome(r: dict[str, Any]) -> str:
    """One oracle row -> proven | passes_before | fails_after | oracle_error | skipped."""
    st = r.get("status")
    if st == "discarded_precheck":
        return "passes_before"
    if st in ("skipped_requires", "skipped_no_oracle", "setup_failed") or st not in VALID_STATUSES:
        return "skipped"
    if (r.get("precheck") or {}).get("passed"):
        return "passes_before"
    if st == "success":
        return "proven"
    return "oracle_error" if (r.get("agent") or {}).get("rc") not in (0, None) else "fails_after"


def build_proven(run_dirs: list[pathlib.Path], tasks: list[dict[str, Any]] | None = None,
                 old: dict[str, Any] | None = None) -> dict[str, Any]:
    """Merge oracle runs into a proof manifest: per task, the latest outcome for its CURRENT fingerprint.
    A checker counts as proven only after it failed before and passed after the scripted solution."""
    cur = {t["id"]: t for t in tasks or []}
    entries: dict[str, dict[str, Any]] = dict((old or {}).get("tasks", {}))
    for d in run_dirs:
        for r in load_results(d):
            if not r.get("oracle"):
                continue
            sha = r.get("task_sha") or (task_sha(cur[r["task"]]) if r["task"] in cur else "")
            out = proof_outcome(r)
            prev = entries.get(r["task"])
            if out == "skipped" and prev and prev.get("sha") == sha:
                continue  # a skip (no network...) doesn't undo an earlier proof of the same checker
            entries[r["task"]] = {"sha": sha, "family": r["family"], "split": r["split"], "outcome": out,
                                  "run": d.name, **({"detail": str((r.get("check") or {}).get("detail") or
                                                                   r.get("detail", ""))[:200]} if out != "proven" else {})}
    if cur:  # drop proofs of tasks that changed since
        for tid, e in list(entries.items()):
            if tid in cur and e.get("sha") != task_sha(cur[tid]):
                entries[tid] = dict(e, outcome="stale")
    fam: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    for e in entries.values():
        fam[e["family"]][e["outcome"]] += 1
        fam[e["family"]]["tested"] += 1
    return {"schema": "obuntu-gym-proven/1", "updated": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "proven": sum(1 for e in entries.values() if e["outcome"] == "proven"), "tested": len(entries),
            "families": {k: dict(v) for k, v in sorted(fam.items())}, "tasks": dict(sorted(entries.items()))}


def proven_ids(manifest: dict[str, Any], tasks: list[dict[str, Any]]) -> set[str]:
    m = manifest.get("tasks", {})
    return {t["id"] for t in tasks if m.get(t["id"], {}).get("outcome") == "proven"
            and m[t["id"]].get("sha") == task_sha(t)}


class EpisodeLog:
    """Collects one attempt's steps for the trajectory recorder (recorder.py): an observation before each
    oracle command (or before the agent starts), the action, its result, and the end state."""

    def __init__(self, rec: "REC.Recorder | None", backend: Any, run_id: str, shots: bool) -> None:
        self.rec, self.backend, self.run_id, self.shots = rec, backend, run_id, shots
        self.guest_dir = ""

    def begin(self, task: dict[str, Any], attempt: int) -> None:
        self.guest_dir = f"/tmp/obuntu-gym-shots/{task['id']}-{attempt}" if self.rec and self.shots else ""
        self.n = 0

    def observe(self) -> dict[str, Any] | None:
        if not self.rec:
            return None
        self.n += 1
        shot = f" --shot {shlex.quote(self.guest_dir + f'/s{self.n:02d}.png')}" if self.guest_dir else ""
        rc, out = self.backend.run(gymctl("observe" + shot), timeout=60)
        try:
            return json.loads(out.strip().splitlines()[-1]) if rc == 0 and out.strip() else None
        except (json.JSONDecodeError, IndexError):
            return None

    def record(self, row: dict[str, Any], task: dict[str, Any], *, source: str, steps: list[dict[str, Any]],
               final_obs: dict[str, Any] | None) -> str | None:
        if not self.rec:
            return None
        rec = REC.episode(row, task, run_id=self.run_id, source=source, steps=steps, final_obs=final_obs)
        split = self.rec.write(rec)
        if split and self.guest_dir:
            dest = self.rec.root / "shots" / self.run_id / task["id"] / str(row.get("attempt", 0))
            self.backend.pull(self.guest_dir, dest)
        if self.guest_dir:
            self.backend.run(f"rm -rf {shlex.quote(self.guest_dir)}", timeout=30)
        return split


def run_task(task: dict[str, Any], backend: Any, *, agent: str, attempts: int, out_dir: pathlib.Path,
             phrasing: str = "rotate", log: Callable[[str], None] = lambda s: None,
             ep: EpisodeLog | None = None, perturb: bool = False,
             perturb_share: float = 1.0, handoff_grace: float = 30.0) -> list[dict[str, Any]]:
    """agent == ORACLE runs the task's own scripted solution instead (a checker test). With an EpisodeLog every
    judged attempt is also recorded as a trajectory (recorder.py decides its split)."""
    ep = ep or EpisodeLog(None, backend, "", False)
    rows: list[dict[str, Any]] = []
    base = {"task": task["id"], "family": task["family"], "split": task["split"], "tags": task["tags"],
            "difficulty": task["difficulty"], "task_sha": task_sha(task)}
    if agent == ORACLE:
        base["oracle"] = True
        if not task.get("oracle"):
            return [{**base, "attempt": 0, "status": "skipped_no_oracle", "success": False, "reward": 0.0}]
    for req in task.get("requires", []):
        rc, _ = backend.run(req, timeout=30)
        if rc != 0:
            log(f"  {task['id']}: skipped, requirement not met: {req}")
            return [{**base, "attempt": 0, "status": "skipped_requires", "success": False, "reward": 0.0,
                     "detail": f"requirement not met: {req}"}]
    timeout = int(task.get("timeout_s") or (60 + 20 * task["max_steps"]))
    for attempt in range(attempts):
        gi, goal = pick_goal(task, attempt, phrasing)
        row: dict[str, Any] = {**base, "attempt": attempt, "goal_index": gi, "goal": goal}
        t0 = time.time()
        _, before = backend.run(gymctl("clients"), timeout=30)
        try:
            keep: str | None = ",".join(json.loads(before))  # windows open before the task: never closed
        except (json.JSONDecodeError, TypeError):
            keep = None  # unknown: close nothing rather than everything
        try:
            pert = perturb and zlib.crc32(f"share/{task['id']}/{attempt}".encode()) % 1000 < perturb_share * 1000
            if pert:
                rc, pout = backend.run(gymctl("perturb " + perturb_args(task, attempt)), timeout=120)
                try:
                    row["perturb"] = json.loads(pout.strip().splitlines()[-1]) if rc == 0 else {}
                except (json.JSONDecodeError, IndexError):
                    row["perturb"] = {}
            # plain-desktop first: a shell form left open would cover this task's apps
            for cmd in (gymctl("plain-desktop"), *task["setup"]):
                rc, _ = backend.run(cmd, timeout=180)
                if rc != 0:
                    row.update(status="setup_failed", success=False, reward=0.0, detail=f"setup failed (rc={rc}): {cmd}")
                    break
            else:
                pre = K.run_check(task["check"], backend.run)
                row["precheck"] = pre
                if pre["passed"]:
                    # The task would reward doing nothing: drop it (and its other attempts).
                    row.update(status="discarded_precheck", success=False, reward=0.0,
                               detail="check already passes right after setup")
                    rows.append(row)
                    log(f"  {task['id']}: DISCARDED (pre-check passed)")
                    break
                tid = f"gym-{task['id']}-{attempt}-{int(t0)}"[:60]
                ep.begin(task, attempt)
                ocmds: list[str] = []
                ores: list[tuple[int, str]] = []
                oobs: list[dict[str, Any] | None] = []
                ta = time.time()
                if agent == ORACLE:
                    arc, aout = 0, ""
                    for ocmd in task["oracle"]:
                        oobs.append(ep.observe())
                        orc, oout = backend.run(ocmd, timeout=timeout)
                        ocmds.append(ocmd)
                        ores.append((orc, oout))
                        aout += f"$ {ocmd}\n{oout}"
                        if orc != 0:
                            arc = orc
                            aout += f"(rc={orc})\n"
                            break
                else:
                    oobs.append(ep.observe())
                    ta = time.time()
                    cmd = agent_command(agent, goal=goal, task_id=tid, max_steps=task["max_steps"], timeout=timeout)
                    arc, aout = backend.run(cmd, timeout=timeout, handoff_grace=handoff_grace)
                agent_s = time.time() - ta
                res = parse_agent_json(aout)
                chk = K.run_check(task["check"], backend.run)
                traj = out_dir / "trajectories" / task["id"] / str(attempt)
                traj.mkdir(parents=True, exist_ok=True)
                (traj / "agent_stdout.txt").write_text(aout[-200000:])
                (traj / "check.json").write_text(json.dumps({"precheck": pre, "check": chk}, indent=1))
                _, clients = backend.run("hyprctl -j clients", timeout=30)
                (traj / "final_clients.json").write_text(clients or "")
                _, rt = backend.run('printf %s "$XDG_RUNTIME_DIR"', timeout=30)
                pulled = agent != ORACLE and bool(rt.strip()) and backend.pull(f"{rt.strip()}/obuntu/computer/tasks/{tid}", traj / "pilot")
                steps_file = traj / "pilot" / "steps.jsonl"
                n_steps = res.get("steps")
                if not isinstance(n_steps, int):
                    n_steps = sum(1 for _ in steps_file.open()) if steps_file.is_file() else None
                row.update(
                    status="success" if chk["passed"] else "fail",
                    success=bool(chk["passed"]),          # ONLY the checker decides
                    reward=chk["score"],
                    check=chk,
                    agent={"rc": arc, "status": res.get("status"), "claimed_ok": res.get("ok"),
                           "summary": str(res.get("summary", ""))[:300], "backend": res.get("backend"),
                           "seconds": round(agent_s, 1), "timed_out": arc == 124,
                           "handed_off": arc == 125},
                    steps=n_steps, agent_task_id=tid, trajectory=str(traj), pilot_log=pulled,
                )
                final_obs = ep.observe()
                if agent == ORACLE:
                    rsteps = REC.oracle_steps(ocmds, ores, oobs)
                else:
                    lines = [json.loads(x) for x in steps_file.read_text().splitlines() if x.strip()] \
                        if steps_file.is_file() else []
                    rsteps = REC.pilot_steps(lines, oobs[0] if oobs else None)
                row["recorded"] = ep.record(row, task, source="oracle" if agent == ORACLE else "agent",
                                            steps=rsteps, final_obs=final_obs)
        finally:
            for cmd in task["teardown"]:
                backend.run(cmd, timeout=120)
            if keep is not None:
                backend.run(gymctl(f"close-new {shlex.quote(keep)}"), timeout=60)
            if pert:
                backend.run(gymctl("perturb-reset"), timeout=120)
        row["time_s"] = round(time.time() - t0, 1)
        rows.append(row)
        log(f"  {task['id']}#{attempt}: {row['status']} reward={row.get('reward')} "
            f"steps={row.get('steps')} ({row['time_s']}s)")
    return rows


def run_suite(tasks: list[dict[str, Any]], backend: Any, *, agent: str = DEFAULT_AGENT, attempts: int = 1,
              out_dir: pathlib.Path, phrasing: str = "rotate", log: Callable[[str], None] = print,
              record: pathlib.Path | None = None, shots: bool = False, perturb: bool = False,
              perturb_share: float = 1.0, handoff_grace: float = 30.0) -> pathlib.Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    res_path = out_dir / "results.jsonl"
    meta = {"started": time.time(), "backend": backend.name, "agent": agent, "attempts": attempts,
            "guest_prep": list(getattr(backend, "guest_prep", []) or []), "handoff_grace": handoff_grace,
            "phrasing": phrasing, "tasks": [t["id"] for t in tasks]}
    (out_dir / "run.json").write_text(json.dumps(meta, indent=1))
    rec = REC.Recorder(record) if record else None
    ep = EpisodeLog(rec, backend, out_dir.name, shots)
    try:
        backend.start()
        with res_path.open("a") as f:
            for t in tasks:
                log(f"{t['id']} ({t['split']}, d{t['difficulty']})")
                for row in run_task(t, backend, agent=agent, attempts=attempts, out_dir=out_dir,
                                    phrasing=phrasing, log=log, ep=ep, perturb=perturb, perturb_share=perturb_share,
                                    handoff_grace=handoff_grace):
                    row["backend"] = backend.name
                    f.write(json.dumps(row) + "\n")
                    f.flush()
    finally:
        backend.stop()
        if rec:
            meta["recorded"] = dict(rec.counts)
            st = rec.finish()
            log(f"trajectories: {rec.root} " + ", ".join(f"{k} {v['episodes']}" for k, v in st["splits"].items()))
        meta["finished"] = time.time()
        (out_dir / "run.json").write_text(json.dumps(meta, indent=1))
    return res_path


# ------------------------------------------------------------------------------------------ report
def load_results(d: pathlib.Path) -> list[dict[str, Any]]:
    p = d / "results.jsonl" if d.is_dir() else d
    return [json.loads(line) for line in p.read_text().splitlines() if line.strip()]


def pass_at_k(n: int, c: int, k: int) -> float:
    """Unbiased pass@k (Chen et al. 2021): chance at least one of k samples out of n (c correct) passes."""
    if n - c < k:
        return 1.0
    return 1.0 - math.comb(n - c, k) / math.comb(n, k)


def _rate(rows: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(rows)
    s = sum(1 for r in rows if r["success"])
    return {"n": n, "success": s, "rate": round(s / n, 4) if n else None,
            "avg_reward": round(sum(r.get("reward", 0) for r in rows) / n, 4) if n else None}


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    valid = [r for r in rows if r.get("status") in VALID_STATUSES]
    other: dict[str, int] = defaultdict(int)
    for r in rows:
        if r.get("status") not in VALID_STATUSES:
            other[r.get("status", "?")] += 1
    rep: dict[str, Any] = {"overall": _rate(valid), "excluded": dict(other)}
    for key in ("split", "difficulty"):
        groups: dict[str, list] = defaultdict(list)
        for r in valid:
            groups[str(r[key])].append(r)
        rep[f"by_{key}"] = {g: _rate(v) for g, v in sorted(groups.items())}
    tg: dict[str, list] = defaultdict(list)
    for r in valid:
        for t in r["tags"]:
            tg[t].append(r)
    rep["by_tag"] = {g: _rate(v) for g, v in sorted(tg.items())}
    per_task: dict[str, list] = defaultdict(list)
    for r in valid:
        per_task[r["task"]].append(r)
    kmax = max((len(v) for v in per_task.values()), default=0)
    rep["pass_at_k"] = {}
    for k in range(1, kmax + 1):
        vals = [pass_at_k(len(v), sum(x["success"] for x in v), k) for v in per_task.values() if len(v) >= k]
        if vals:
            rep["pass_at_k"][str(k)] = round(sum(vals) / len(vals), 4)
    def avg(xs: list) -> float | None:
        xs = [x for x in xs if isinstance(x, (int, float))]
        return round(sum(xs) / len(xs), 2) if xs else None
    rep["avg_steps"] = {"all": avg([r.get("steps") for r in valid]),
                        "success": avg([r.get("steps") for r in valid if r["success"]])}
    rep["avg_time_s"] = avg([r.get("time_s") for r in valid])
    claims = [r for r in valid if (r.get("agent") or {}).get("claimed_ok") is not None]
    rep["agent_claims"] = {
        "claimed_ok_but_failed": sum(1 for r in claims if r["agent"]["claimed_ok"] and not r["success"]),
        "claimed_fail_but_passed": sum(1 for r in claims if not r["agent"]["claimed_ok"] and r["success"]),
        "n": len(claims)}
    rep["tasks"] = {t: _rate(v) for t, v in sorted(per_task.items())}
    return rep


def format_report(rep: dict[str, Any]) -> str:
    def line(name: str, r: dict) -> str:
        rate = "-" if r["rate"] is None else f"{100 * r['rate']:5.1f}%"
        return f"  {name:<14} {rate}  ({r['success']}/{r['n']}, avg reward {r['avg_reward']})"
    out = ["Obuntu Gym report", line("overall", rep["overall"])]
    if rep["excluded"]:
        out.append("  excluded: " + ", ".join(f"{k}={v}" for k, v in rep["excluded"].items()))
    for sect in ("by_split", "by_difficulty", "by_tag"):
        out.append(sect.replace("by_", "by ") + ":")
        out += [line(k, v) for k, v in rep[sect].items()]
    out.append("pass@k: " + ", ".join(f"pass@{k}={100 * v:.1f}%" for k, v in rep["pass_at_k"].items()))
    out.append(f"avg steps: all={rep['avg_steps']['all']} success={rep['avg_steps']['success']}; "
               f"avg time {rep['avg_time_s']} s")
    c = rep["agent_claims"]
    out.append(f"agent said done but checker failed: {c['claimed_ok_but_failed']}/{c['n']}; "
               f"said failed but passed: {c['claimed_fail_but_passed']}/{c['n']}")
    return "\n".join(out)


# ------------------------------------------------------------------------------------------ export
def export(run_dir: pathlib.Path, dest: pathlib.Path) -> dict[str, int]:
    """Training data from a run, TRAIN split only (heldout rows are never exported):
    sft.jsonl   one row per successful attempt (goal + the Pilot's step log)
    pairs.jsonl chosen = a successful attempt, rejected = a failed one, same task (for DPO)."""
    rows = [r for r in load_results(run_dir) if r.get("status") in VALID_STATUSES and r.get("split") == "train"
            and not r.get("oracle")]  # oracle runs test the checkers; they are not the agent's trajectories
    dest.mkdir(parents=True, exist_ok=True)

    def traj(r: dict) -> list[dict]:
        p = pathlib.Path(r.get("trajectory", "")) / "pilot" / "steps.jsonl"
        return [json.loads(x) for x in p.read_text().splitlines() if x.strip()] if p.is_file() else []
    n_sft = n_pairs = 0
    by_task: dict[str, list] = defaultdict(list)
    with (dest / "sft.jsonl").open("w") as f:
        for r in rows:
            by_task[r["task"]].append(r)
            if r["success"]:
                f.write(json.dumps({"task": r["task"], "goal": r["goal"], "steps": traj(r), "reward": r["reward"],
                                    "trajectory": r.get("trajectory")}) + "\n")
                n_sft += 1
    with (dest / "pairs.jsonl").open("w") as f:
        for task, rs in by_task.items():
            good = [r for r in rs if r["success"]]
            bad = [r for r in rs if not r["success"]]
            for g, b in zip(good, bad):
                f.write(json.dumps({"task": task, "goal": g["goal"], "chosen": traj(g), "rejected": traj(b),
                                    "chosen_reward": g["reward"], "rejected_reward": b["reward"]}) + "\n")
                n_pairs += 1
    return {"sft": n_sft, "pairs": n_pairs, "heldout_rows_skipped": sum(
        1 for r in load_results(run_dir) if r.get("split") == "heldout")}


def format_proven(m: dict[str, Any]) -> str:
    keys = ("proven", "passes_before", "fails_after", "oracle_error", "skipped", "stale")
    lines = [f"{'family':<30} {'tested':>6} " + " ".join(f"{k:>13}" for k in keys)]
    for f, c in m["families"].items():
        lines.append(f"{f:<30} {c.get('tested', 0):>6} " + " ".join(f"{c.get(k, 0):>13}" for k in keys))
    lines.append(f"{m['proven']} of {m['tested']} tested checker(s) proven (fail before, pass after the oracle)")
    return "\n".join(lines)


# ------------------------------------------------------------------------------------------ cli
def select_tasks(tasks: Iterable[dict], split: str | None, tag: str | None, ids: str | None = None,
                 per_family: int = 0) -> list[dict]:
    out = []
    fam_n: dict[str, int] = defaultdict(int)
    for t in tasks:
        if split and t.get("split") != split:
            continue
        if tag and tag not in t.get("tags", []):
            continue
        if ids and not re.search(ids, t.get("id", "")):
            continue
        if per_family:
            fam_n[t.get("family", "")] += 1
            if fam_n[t.get("family", "")] > per_family:
                continue
        out.append(t)
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("list")
    p.add_argument("--tasks", default=DEFAULT_TASKS)
    p.add_argument("--split", choices=SPLITS)
    p.add_argument("--tag", choices=TAGS)
    p.add_argument("--json", action="store_true")
    p = sub.add_parser("validate")
    p.add_argument("--tasks", default=DEFAULT_TASKS)
    p = sub.add_parser("run")
    p.add_argument("--tasks", default=DEFAULT_TASKS)
    p.add_argument("--only", help="regex on task ids")
    p.add_argument("--split", choices=SPLITS)
    p.add_argument("--tag", choices=TAGS)
    p.add_argument("--agent", default=DEFAULT_AGENT, help="command template run in the guest session")
    p.add_argument("--vm-dir", type=pathlib.Path, default=DEFAULT_VM_DIR)
    p.add_argument("--attempts", type=int, default=1)
    p.add_argument("--out", type=pathlib.Path)
    p.add_argument("--phrasing", choices=("rotate", "first"), default="rotate",
                   help="rotate: attempt k uses goal phrasing k (mod n); first: always the first phrasing")
    p.add_argument("--cpus", type=int, default=4)
    p.add_argument("--mem", type=int, default=8192)
    p.add_argument("--no-sync", action="store_true", help="test the release as installed, not this checkout")
    p.add_argument("--keep-vm", action="store_true")
    p.add_argument("--vsock", action="store_true",
                   help="agent layer link: vhost-vsock-pci device + guest obuntu-agentd on vsock, ssh fallback (untested)")
    p.add_argument("--vsock-port", type=int, default=0, help="guest vsock port for obuntu-agentd (default 7351)")
    p.add_argument("--host-model-port", type=int, default=0,
                   help="a model server on the host's 127.0.0.1:PORT, shown to the guest as 127.0.0.1:8080 "
                        "(ssh reverse tunnel), e.g. for --agent '... --provider local-openai --model M ...'")
    p.add_argument("--guest-prep", action="append", default=[], metavar="CMD",
                   help="a command run once in the guest session after boot, before any task (a run condition, "
                        "e.g. 'obuntu-agent-layer on'); repeatable, recorded in run.json")
    p.add_argument("--handoff-grace", type=float, default=30.0, metavar="S",
                   help="end an agent run whose Pilot task has waited S seconds for a person (handoff / question): "
                        "nobody answers in the Gym (agent rc 125, handed_off in results); 0 waits for the timeout")
    p.add_argument("--dry-run", action="store_true", help="execute nothing: check task schema and the run flow")
    p.add_argument("--oracle", action="store_true",
                   help="run each task's scripted oracle solution instead of an agent (checker test)")
    p.add_argument("--per-family", type=int, default=0, help="at most N tasks per family (a quick sample)")
    p.add_argument("--proven", type=pathlib.Path,
                   help="a proof manifest (gym.py proven): run only tasks whose checker it proves")
    p.add_argument("--record", type=pathlib.Path, default=REC.DEFAULT_ROOT,
                   help="trajectory dataset directory (train/failures/eval .jsonl; default %(default)s)")
    p.add_argument("--no-record", action="store_true", help="do not record trajectories")
    p.add_argument("--record-shots", action="store_true", help="also save a screenshot of the VM per observation")
    p.add_argument("--perturb", action="store_true",
                   help="vary screen size, colour theme and distractor windows per attempt (seeded; checkers unaffected)")
    p.add_argument("--skip-recorded", type=pathlib.Path, nargs="*", metavar="DIR",
                   help="skip tasks that already have an episode in these trajectory directories (default: --record)")
    p.add_argument("--interleave", action="store_true", help="order the selected tasks round-robin across families")
    p.add_argument("--perturb-share", type=float, default=0.7,
                   help="with --perturb: the share of attempts that get a variant (seeded; default %(default)s)")
    p.add_argument("--shard", metavar="I/N", help="run only every N-th selected task, starting at I (two VMs: 0/2 and 1/2)")
    p.add_argument("--max-tasks", type=int, default=0, help="stop after N selected tasks (after sharding)")
    p = sub.add_parser("record-merge", help="merge trajectory directories into one, dropping duplicates")
    p.add_argument("--into", type=pathlib.Path, default=REC.DEFAULT_ROOT)
    p.add_argument("srcs", type=pathlib.Path, nargs="+")
    p = sub.add_parser("record-dedupe", help="drop duplicate episodes inside a trajectory directory (rewrites its files)")
    p.add_argument("dir", type=pathlib.Path, nargs="?", default=REC.DEFAULT_ROOT)
    p = sub.add_parser("record-verify", help="check a trajectory directory's split rules and print its counts")
    p.add_argument("dir", type=pathlib.Path, nargs="?", default=REC.DEFAULT_ROOT)
    p = sub.add_parser("proven", help="merge oracle runs into a checker-proof manifest")
    p.add_argument("dirs", type=pathlib.Path, nargs="+")
    p.add_argument("--tasks", default=DEFAULT_TASKS, help="current task files (fingerprints; stale proofs)")
    p.add_argument("--out", type=pathlib.Path, required=True, help="manifest JSON (merged into if it exists)")
    p = sub.add_parser("report")
    p.add_argument("dir", type=pathlib.Path)
    p.add_argument("--json", action="store_true")
    p = sub.add_parser("export")
    p.add_argument("dir", type=pathlib.Path)
    p.add_argument("--out", type=pathlib.Path, required=True)
    a = ap.parse_args(argv)

    if a.cmd == "list":
        ts = select_tasks(load_tasks(a.tasks), a.split, a.tag)
        if a.json:
            print(json.dumps([{k: v for k, v in t.items() if k != "_file"} for t in ts], indent=1))
        else:
            for t in ts:
                print(f"{t.get('id', '?'):<34} {t.get('split', '?'):<8} d{t.get('difficulty', '?')} "
                      f"{','.join(t.get('tags', [])):<22} {t.get('goal', ['?'])[0]}")
            print(f"{len(ts)} task(s)")
        return 0
    if a.cmd == "validate":
        ts = load_tasks(a.tasks)
        errs = validate_all(ts)
        for e in errs:
            print(e)
        counts: dict[str, int] = defaultdict(int)
        for t in ts:
            counts[t.get("split", "?")] += 1
        print(f"{len(ts)} task(s), {len({t.get('family') for t in ts})} families, "
              + ", ".join(f"{k}={v}" for k, v in sorted(counts.items())) + f"; {len(errs)} problem(s)")
        return 1 if errs else 0
    if a.cmd == "run":
        ts = select_tasks(load_tasks(a.tasks), a.split, a.tag, a.only)
        if a.proven:
            ok = proven_ids(json.loads(a.proven.expanduser().read_text()), ts)
            ts = [t for t in ts if t["id"] in ok]
        record0 = None if (a.no_record or a.dry_run) else a.record.expanduser().resolve()
        done_dirs = [d.expanduser() for d in (a.skip_recorded if a.skip_recorded is not None else
                                              ([record0] if record0 else []))]
        if done_dirs:
            have = REC.recorded_tasks(done_dirs)
            ts = [t for t in ts if t["id"] not in have]
        ts = select_tasks(ts, None, None, None, a.per_family)
        if a.interleave:
            byfam: dict[str, list[dict]] = defaultdict(list)
            for t in ts:
                byfam[t["family"]].append(t)
            ts = [t for grp in zip_longest(*byfam.values()) for t in grp if t]
        if a.shard:
            i, n = (int(x) for x in a.shard.split("/"))
            ts = ts[i::n]
        if a.max_tasks:
            ts = ts[:a.max_tasks]
        errs = validate_all(ts)
        if errs:
            print("\n".join(errs), file=sys.stderr)
            return 1
        if not ts:
            print("no tasks selected", file=sys.stderr)
            return 1
        out = a.out or DEFAULT_OUT_ROOT / ("run-" + time.strftime("%Y%m%d-%H%M%S"))
        out = out.expanduser().resolve()
        if out == REPO or REPO in out.parents:
            print("refusing to write run output inside the repository", file=sys.stderr)
            return 1
        backend = DryRunBackend() if a.dry_run else VmBackend(a.vm_dir.expanduser(), cpus=a.cpus, mem_mb=a.mem,
                                                              sync=not a.no_sync, keep=a.keep_vm,
                                                              host_model_port=a.host_model_port,
                                                              vsock=a.vsock, vsock_port=a.vsock_port,
                                                              guest_prep=a.guest_prep)
        record = None if (a.no_record or a.dry_run) else a.record.expanduser().resolve()
        if record and (record == REPO or REPO in record.parents):
            print("refusing to record trajectories inside the repository", file=sys.stderr)
            return 1
        res = run_suite(ts, backend, agent=ORACLE if a.oracle else a.agent, attempts=max(1, a.attempts), out_dir=out,
                        phrasing=a.phrasing, record=record, shots=a.record_shots, perturb=a.perturb, perturb_share=a.perturb_share,
                        handoff_grace=a.handoff_grace)
        print(format_report(summarize(load_results(res))))
        print(f"results: {res}")
        return 0
    if a.cmd == "proven":
        out = a.out.expanduser()
        old_m = json.loads(out.read_text()) if out.is_file() else None
        m = build_proven([d.expanduser() for d in a.dirs], load_tasks(a.tasks), old_m)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(m, indent=1) + "\n")
        print(format_proven(m))
        return 0
    if a.cmd == "record-merge":
        print(json.dumps(REC.merge(a.into.expanduser(), [d.expanduser() for d in a.srcs])))
        return 0
    if a.cmd == "record-dedupe":
        print(json.dumps(REC.dedupe(a.dir.expanduser())))
        return 0
    if a.cmd == "record-verify":
        d = a.dir.expanduser()
        probs = REC.verify(d)
        print("\n".join(probs) or "split rules hold")
        print(json.dumps(REC.summarize(d)["splits"], indent=1))
        return 1 if probs else 0
    if a.cmd == "report":
        rep = summarize(load_results(a.dir))
        print(json.dumps(rep, indent=1) if a.json else format_report(rep))
        return 0
    if a.cmd == "export":
        print(json.dumps(export(a.dir, a.out)))
        return 0
    return 2


if __name__ == "__main__":
    sys.exit(main())
