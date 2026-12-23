#!/usr/bin/env python3
"""OSWorld 2.1's mock websites on rootless Podman, reachable from this machine and the test VM only (EVAL_ONLY).

    python3 tools/bench/osworld/sites.py build [site...]   # images, one site at a time (run it through cpu-turn)
    python3 tools/bench/osworld/sites.py up [site...]      # start the sites and their proxy
    python3 tools/bench/osworld/sites.py check             # one HTTP status per host name
    python3 tools/bench/osworld/sites.py down

$OSWORLD_DIR (default ~/obuntu-models/benchmarks/osworld-v2) holds `web/`, the Task-Web/OSWorld-web checkout at tag
osworld-v2.1 with its submodules. Upstream's proxy needs the container engine's socket and ports 80 and 443 on every
interface. Here every site joins the private network `osworld-web`, and one Caddy with a generated Caddyfile routes by
host name: the VM joins that network and finds the names in its DNS, and this machine uses 127.0.0.1:18081 (see
`route_sites` in run_pilot.py). Needs podman-compose, PyYAML, and Podman's `pasta` and `aardvark-dns` helpers.
"""
from __future__ import annotations

import os
import pathlib
import re
import subprocess
import sys
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import yaml

O = pathlib.Path(os.environ.get("OSWORLD_DIR") or "~/obuntu-models/benchmarks/osworld-v2").expanduser()
W = O / "web"
SUF = os.environ.get("WEBSITE_HOST_SUFFIX") or "osworld.test"
PORT = 18081
ENV = {**os.environ, "HOST_SUFFIX": SUF, "CADDY_SCHEME": "http://"}
for var, name in (("CONTAINERS_CONF_OVERRIDE", "containers.conf"), ("CONTAINERS_REGISTRIES_CONF", "registries.conf")):
    if (O / name).is_file():   # optional local Podman settings for this benchmark only
        ENV.setdefault(var, str(O / name))


def pod(*a: str) -> subprocess.CompletedProcess:
    return subprocess.run(["podman", *a], env=ENV, text=True, capture_output=True)


def sites() -> list[str]:
    return sorted(p.parent.name for p in W.glob("*_web/web-compose.yml"))


def load(name: str) -> dict:
    return yaml.safe_load((W / name / "web-compose.yml").read_text())


def routes(specs: list[dict]) -> tuple[list[str], str]:
    """Host names and the Caddyfile, from the caddy labels the sites carry for upstream's proxy."""
    hosts, out = [], ["{\n\tauto_https off\n\tadmin off\n}"]
    for spec in specs:
        for svc in spec["services"].values():
            lab = svc.get("labels") or {}
            if "caddy" not in lab:
                continue
            names = [f"{h}.{SUF}" for h in re.findall(r"([a-z.-]+)\.\$\{HOST_SUFFIX", lab["caddy"])]
            hosts += names
            body = []
            for k in sorted(k for k in lab if k.endswith("reverse_proxy")):
                match, _, upstream = lab[k].rpartition(" ")
                body.append(f"\thandle {match + ' ' if match else ''}{{\n\t\treverse_proxy {upstream}\n\t}}")
            out.append(", ".join(f"http://{h}" for h in names) + " {\n" + "\n".join(body) + "\n}")
    return hosts, "\n".join(out) + "\n"


def local_spec(spec: dict) -> dict:
    """A site's compose file on the shared private network. A bare `yes` in a command is a YAML boolean, which
    podman-compose passes on as "True" (Overleaf's Redis exits on that), so it goes back to yes/no."""
    spec["networks"] = {**(spec.get("networks") or {}), "web": {"external": True, "name": "osworld-web"}}
    for svc in spec["services"].values():
        if isinstance(svc.get("command"), list):
            svc["command"] = [("yes" if c else "no") if isinstance(c, bool) else c for c in svc["command"]]
    return spec


def compose(name: str, *cmd: str) -> tuple[str, int, str]:
    (W / name / "osworld-up.yml").write_text(yaml.safe_dump(local_spec(load(name)), sort_keys=False))
    r = subprocess.run(["podman-compose", "--in-pod", "false", "-p", "osworld", "-f", f"{name}/osworld-up.yml", *cmd],
                       cwd=W, env=ENV, text=True, capture_output=True)
    return name, r.returncode, (r.stderr or r.stdout or "")[-300:]


def build(names: list[str]) -> int:
    bad = 0
    for n in names:
        _, rc, err = compose(n, "build")
        bad += bool(rc)
        print(n, "built" if not rc else f"FAIL {err}", flush=True)
    return bad


def up(names: list[str]) -> int:
    if pod("network", "exists", "osworld-web").returncode:
        pod("network", "create", "--subnet", "172.30.77.0/24", "osworld-web")   # Overleaf trusts proxies in 172.16.0.0/12
    bad = 0
    with ThreadPoolExecutor(3) as ex:
        for n, rc, err in ex.map(lambda n: compose(n, "up", "-d", "--no-build"), names):
            bad += bool(rc)
            print(n, "up" if not rc else f"FAIL {err}", flush=True)
    hosts, caddyfile = routes([load(n) for n in names])
    (O / "Caddyfile").write_text(caddyfile)
    (O / "hosts.txt").write_text("\n".join(hosts) + "\n")
    pod("rm", "-f", "osworld_caddy")
    r = pod("run", "-d", "--name", "osworld_caddy", "--network", "osworld-web:" + ",".join(f"alias={h}" for h in hosts),
            "-p", f"127.0.0.1:{PORT}:80", "-v", f"{O}/Caddyfile:/etc/caddy/Caddyfile:ro", "docker.io/library/caddy:2.8-alpine")
    print("proxy", "up" if not r.returncode else f"FAIL {r.stderr[-300:]}")
    return bad + bool(r.returncode)


def check() -> int:
    class NoRedirect(urllib.request.HTTPRedirectHandler):
        def redirect_request(self, *a):
            return None

    def one(h: str) -> tuple[str, int]:
        req = urllib.request.Request(f"http://127.0.0.1:{PORT}/", headers={"Host": h})
        try:
            return h, urllib.request.build_opener(NoRedirect).open(req, timeout=10).status
        except urllib.error.HTTPError as e:
            return h, e.code
        except OSError:
            return h, 0

    with ThreadPoolExecutor(8) as ex:
        res = list(ex.map(one, (O / "hosts.txt").read_text().split()))
    bad = [f"{h} {c}" for h, c in res if not 200 <= c < 400]
    print(f"{len(res) - len(bad)}/{len(res)} answer", *bad, sep="\n")
    return len(bad)


def down() -> int:
    def ours() -> list[str]:
        return [n for n in pod("ps", "-a", "--format", "{{.Names}}").stdout.split() if n.startswith("osworld_")]

    first = left = ours()
    for _ in range(4):   # `rm` stops at a container that another one still depends on
        if not left:
            break
        pod("rm", "-f", "-t", "5", "--depend", *left)
        left = ours()
    print(f"{len(first) - len(left)} containers removed", *left)
    return len(left)


def main() -> int:
    cmd, names = (sys.argv[1] if len(sys.argv) > 1 else ""), sys.argv[2:] or [s for s in sites() if s != "basesite"]
    if cmd not in ("build", "up", "check", "down"):
        print(__doc__)
        return 2
    return min({"build": lambda: build(names), "up": lambda: up(names), "check": check, "down": down}[cmd](), 1)


if __name__ == "__main__":
    sys.exit(main())
