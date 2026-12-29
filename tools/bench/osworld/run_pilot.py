#!/usr/bin/env python3
"""Run Obuntu Pilot (pilot_agent.ObuntuPilotAgent) through OSWorld's own runner (EVAL_ONLY).

Run from an OSWorld-V2 checkout pinned to `osworld-v2.1`, with this repository on the path:

    cd ~/obuntu-models/benchmarks/osworld-v2/src
    uv run python /path/to/obuntu-ai/tools/bench/osworld/run_pilot.py \
        --provider_name docker --headless --observation_type screenshot_a11y_tree --max_steps 500 \
        --pilot-url http://127.0.0.1:8080/v1 --pilot-model obuntu-actor-vl --pilot-ground retry \
        --result_dir ~/obuntu-models/benchmarks/osworld-v2/results --domain <domain>

Everything else (`--test_all_meta_path`, `--domain`, `--max_steps`, the provider, task loading, the checkers,
resuming unfinished tasks) is OSWorld's own `run.py`, unchanged. Only the agent is swapped in, and each task's
`clicks.jsonl` (Pilot's per-click log) is written next to OSWorld's `traj.jsonl`.
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent


def split_args(argv: list[str]) -> tuple[argparse.Namespace, list[str]]:
    ap = argparse.ArgumentParser(add_help=False)
    ap.add_argument("--pilot-url", default=os.environ.get("OBUNTU_PILOT_URL", "http://127.0.0.1:8080/v1"))
    ap.add_argument("--pilot-model", default="obuntu-actor-vl")
    ap.add_argument("--pilot-planner-url", default="", help="Optional local Planner LLM OpenAI URL for Dual-Model mode")
    ap.add_argument("--pilot-planner-model", default="qwen3.5-4b")
    ap.add_argument("--pilot-planner-vision", action="store_true", help="Send screenshot directly to a multimodal Planner VLM")
    ap.add_argument("--pilot-planner-max-edge", type=int, default=1280, help="Max screenshot edge px sent to multimodal Planner")
    ap.add_argument("--pilot-native-owl", action="store_true", help="Run native GUI-Owl-1.5 / Qwen3-VL computer_use multi-step agent")
    ap.add_argument("--pilot-history-n", type=int, default=3, help="Sliding visual history length for --pilot-native-owl")
    ap.add_argument("--pilot-crop-zoom", type=int, default=1024)
    ap.add_argument("--pilot-cascade-tight", type=int, default=512)
    ap.add_argument("--pilot-ground", default="retry", choices=("off", "a11y", "snap", "retry"))
    ap.add_argument("--sites-network", default="", help="Podman network of the mock sites (sites.py): osworld-web")
    ap.add_argument("--sites-port", type=int, default=18081, help="their proxy on 127.0.0.1")
    ap.add_argument("--shard-index", type=int, default=0, help="0-based worker shard index for parallel VM runs")
    ap.add_argument("--shard-count", type=int, default=1, help="Total parallel worker shards (1 = no sharding)")
    ap.add_argument("--judge", default="claude-subscription", choices=("claude-subscription", "osworld"),
                    help="LLM checks: Sonnet 5.6 through `claude -p`, or OSWorld's own OSWORLD_EVAL_MODEL_* settings")
    return ap.parse_known_args(argv)


def shard_tasks(meta: dict[str, list[str]], shard_index: int, shard_count: int) -> dict[str, list[str]]:
    """Deterministically partition a domain->task_ids manifest into shard_count balanced slices."""
    if shard_count <= 1:
        return meta
    if not (0 <= shard_index < shard_count):
        raise ValueError(f"shard_index={shard_index} out of range for shard_count={shard_count}")
    flat = [(dom, tid) for dom in sorted(meta) for tid in meta[dom]]
    mine = [pair for i, pair in enumerate(flat) if i % shard_count == shard_index]
    out: dict[str, list[str]] = {}
    for dom, tid in mine:
        out.setdefault(dom, []).append(tid)
    return out


def route_sites(suffix: str, port: int) -> None:
    """OSWorld's setup and checkers run here and open http://<site>.<suffix>/. Send those names, and only those, to the
    mock sites' proxy on 127.0.0.1:<port> (sites.py). The guest resolves the same names on the sites' own network."""
    import socket
    orig = socket.getaddrinfo

    def getaddrinfo(host, p, *a, **kw):
        name = host.decode() if isinstance(host, bytes) else host
        if isinstance(name, str) and name.lower().rstrip(".").endswith("." + suffix.lower()):
            if p in (80, "80", "http"):
                return orig("127.0.0.1", port, *a, **kw)
            raise socket.gaierror(socket.EAI_NONAME, f"{name}: the mock sites serve http on port 80 only")
        return orig(host, p, *a, **kw)

    socket.getaddrinfo = getaddrinfo


def patch_controller_timeouts(controller_mod=None, default_timeout: float = 30.0) -> None:
    """Ensure OSWorld's PythonController HTTP calls always have a finite timeout.

    Upstream `desktop_env/controllers/python.py` calls `requests.get(.../accessibility)` and
    several other endpoints without `timeout=`, which hangs indefinitely if a guest VM freezes.
    """
    if controller_mod is None:
        from desktop_env.controllers import python as controller_mod  # type: ignore
    orig_requests = getattr(controller_mod, "requests", None)
    if orig_requests is None or getattr(orig_requests, "_obuntu_timeout_patched", False):
        return

    class _TimeoutRequests:
        _obuntu_timeout_patched = True

        def _wrap(self, method: str):
            fn = getattr(orig_requests, method)

            def call(*a, **kw):
                kw.setdefault("timeout", default_timeout)
                return fn(*a, **kw)

            return call

        def __getattr__(self, name: str):
            if name in ("get", "post", "put", "delete", "head", "patch", "request"):
                return self._wrap(name)
            return getattr(orig_requests, name)

    controller_mod.requests = _TimeoutRequests()


def keep_vm_local(provider_cls=None, network: str = "") -> None:
    """OSWorld's Docker provider publishes the VM's control API, VNC and Chrome ports on every interface, and may take
    port 8080, which the model server uses. Bind them to 127.0.0.1 and start the VLC port search at 18080. The guest
    gets QEMU's user-mode network with the same three ports forwarded: the image's default (tap + NAT) needs a TUN
    device, IP forwarding and the legacy iptables kernel modules, which rootless Podman does not provide."""
    if provider_cls is None:
        from desktop_env.providers.docker.provider import DockerProvider as provider_cls  # type: ignore
    orig_init, orig_port = provider_cls.__init__, provider_cls._get_available_port

    def init(self, *a, **kw):
        orig_init(self, *a, **kw)
        api = getattr(self.client, "api", None)
        if api is not None:
            api.timeout = max(300, int(getattr(api, "timeout", 60) or 60))
        run = self.client.containers.run

        def local_run(image, *ra, **rk):
            rk["ports"] = {c: ("127.0.0.1", h) if isinstance(h, int) else h for c, h in (rk.get("ports") or {}).items()}
            rk["environment"] = {**(rk.get("environment") or {}), "NETWORK": "user", "USER_PORTS": "5000,9222,8080"}
            if network:
                rk["network"] = network   # the mock sites' private network: the guest finds them by name there
            return run(image, *ra, **rk)

        client = self.client

        class Containers:
            def __getattr__(self, name):
                return local_run if name == "run" else getattr(client.containers, name)

        class Client:
            containers = Containers()

            def __getattr__(self, name):
                return getattr(client, name)

        self.client = Client()

    provider_cls.__init__ = init
    provider_cls._get_available_port = lambda self, start: orig_port(self, 18080 if start == 8080 else start)


def main(argv: list[str] | None = None) -> int:
    pa, rest = split_args(sys.argv[1:] if argv is None else argv)
    sys.path.insert(0, os.getcwd())     # the OSWorld checkout
    sys.path.insert(0, str(HERE))
    os.makedirs("logs", exist_ok=True)  # run.py opens its log files at import
    import lib_run_single  # type: ignore
    import run as osworld_run  # type: ignore
    from pilot_agent import ObuntuPilotAgent
    from dual_pilot import ObuntuDualPilotAgent
    from native_owl_agent import ObuntuNativeOwlAgent

    patch_controller_timeouts(default_timeout=30.0)
    if "docker" in rest:
        keep_vm_local(network=pa.sites_network)
    if pa.sites_network:
        route_sites(os.environ["WEBSITE_HOST_SUFFIX"], pa.sites_port)
    if pa.judge == "claude-subscription":
        import claude_judge
        claude_judge.install()
    agents: list[Any] = []

    def make_agent(**kw):  # run.test() builds the agent with PromptAgent(...) keyword arguments
        if pa.pilot_native_owl:
            a = ObuntuNativeOwlAgent(
                base_url=pa.pilot_url,
                model=pa.pilot_model,
                history_n=pa.pilot_history_n,
                max_edge=pa.pilot_planner_max_edge,
            )
        elif pa.pilot_planner_url:
            a = ObuntuDualPilotAgent(
                planner_url=pa.pilot_planner_url,
                planner_model=pa.pilot_planner_model,
                planner_vision=pa.pilot_planner_vision,
                planner_max_edge=pa.pilot_planner_max_edge,
                grounder_url=pa.pilot_url,
                grounder_model=pa.pilot_model,
                ground_mode=pa.pilot_ground,
                observation_type=kw.get("observation_type", "screenshot_a11y_tree"),
                crop_zoom=pa.pilot_crop_zoom,
                cascade_tight=pa.pilot_cascade_tight,
            )
        else:
            a = ObuntuPilotAgent(base_url=pa.pilot_url, model=pa.pilot_model, ground_mode=pa.pilot_ground,
                                 observation_type=kw.get("observation_type", "screenshot_a11y_tree"))
        agents.append(a)
        return a

    osworld_run.PromptAgent = make_agent
    orig_setup = lib_run_single.setup_logger

    def setup_logger(example, example_result_dir):   # each task's folder gets Pilot's click log
        for a in agents:
            a.log_dir = pathlib.Path(example_result_dir)
        return orig_setup(example, example_result_dir)

    lib_run_single.setup_logger = setup_logger

    sys.argv = [sys.argv[0], *rest]
    args = osworld_run.config()
    if pa.pilot_native_owl:
        args.model = f"obuntu-native-owl-{pa.pilot_model}"
    elif pa.pilot_planner_url:
        vis = "-vl" if pa.pilot_planner_vision else ""
        args.model = f"obuntu-dual-{pa.pilot_planner_model}{vis}-{pa.pilot_model}-ground-{pa.pilot_ground}"
    else:
        args.model = f"obuntu-pilot-{pa.pilot_model}-ground-{pa.pilot_ground}"   # names the result folder
    out = pathlib.Path(args.result_dir, args.action_space, args.observation_type, args.model)
    out.mkdir(parents=True, exist_ok=True)
    (out / "args.json").write_text(json.dumps({**vars(args), "pilot": vars(pa)}, indent=1))
    meta_path = args.test_all_meta_path
    with open(meta_path, encoding="utf-8") as f:
        meta = json.load(f)
    if args.domain != "all":
        meta = {args.domain: meta[args.domain]}
    todo = osworld_run.get_unfinished(args.action_space, args.model, args.observation_type, args.result_dir, meta)
    todo = shard_tasks(todo, pa.shard_index, pa.shard_count)
    if not any(todo.values()):
        return 0
    osworld_run.test(args, todo)
    return 0


if __name__ == "__main__":
    sys.exit(main())
