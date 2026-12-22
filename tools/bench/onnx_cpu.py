#!/usr/bin/env python3
"""Where the time goes in a small ONNX model on the CPU, and a fair A/B between models or runtimes.

    onnx_cpu.py profile --model det=screen-det.onnx [--threads 8] [--runs 10] [--top 12]
    onnx_cpu.py bench --model old=a.onnx --model new=b.onnx [--runtime ort] [--runtime openvino] \\
                      [--threads 4] [--seconds 40] [--json out.json]

profile: ONNX Runtime's own per-operator timings, grouped by operator and by node, with the multiply-adds (MACs)
of every convolution and matrix product, so "slow" and "big" can be told apart.

bench: every model x runtime x thread count is one arm. The arms run in turn (A B C, then B C A, ...), so a busy
moment on the machine hits all of them alike. The result gives n, best, median, the median of the per-round ratio to
the first arm, and the load average and busiest-CPU share before and after. On a busy machine trust the ratio, not
the milliseconds. Outputs with the same shapes are compared with the first arm's.

Inputs are synthetic (seeded). Shapes come from the model: 4-D = picture (--hw), (B,T,80) = speech features,
integers = token ids (--batch, --tokens). Use the system Python to test the ONNX Runtime that Obuntu ships.
"""
from __future__ import annotations

import argparse
import collections
import json
import math
import os
import pathlib
import statistics
import tempfile
import time
from typing import Any, Callable


def parse_named(items: list[str]) -> list[tuple[str, pathlib.Path]]:
    out = []
    for it in items:
        name, sep, p = it.partition("=")
        out.append((name, pathlib.Path(p).expanduser()) if sep else (pathlib.Path(it).stem, pathlib.Path(it).expanduser()))
    if len({n for n, _ in out}) != len(out):
        raise SystemExit("every --model needs its own name (name=path)")
    return out


# ---------------------------------------------------------------- MACs and profile parsing (standard library only)
def _shapes(entry: Any) -> list[list[int]]:
    """ORT writes shapes as [{"float": [1, 3, 8, 8]}, ...]."""
    return [list(v) for d in (entry or []) for v in d.values()]


def macs(op: str, ins: list[list[int]], outs: list[list[int]]) -> int | None:
    """Multiply-adds of one Conv / matrix product from its run-time shapes; 0 for everything else,
    None when ORT has packed the weights away and no longer reports their shape (int8 convolutions).
    NCHWc convolutions keep the logical (padded) channel counts in their shapes, so they come out right to within
    the padding to a multiple of 8."""
    if "Conv" in op and len(ins) > 1 and outs:
        w = next((s for s in ins[1:] if len(s) >= 3), None)
        if w is None:
            return None
        return math.prod(outs[0]) * math.prod(w[1:])
    if op in ("MatMul", "FusedMatMul", "MatMulInteger", "MatMulIntegerToFloat", "DynamicQuantizeMatMul", "QLinearMatMul", "Gemm") \
            and len(ins) > 1 and outs and ins[0]:
        return math.prod(outs[0]) * ins[0][-1]
    return 0


def summarise(events: list[dict], skip_runs: int = 1) -> dict[str, Any]:
    """Per-run milliseconds by operator and by node from an ORT profile. The first `skip_runs` runs warm up."""
    runs = -1
    by_op: dict[str, float] = collections.defaultdict(float)
    nodes: dict[str, dict[str, Any]] = {}
    total = 0.0
    starts = sorted(e["ts"] for e in events if e.get("name") == "model_run")
    if not starts:
        raise SystemExit("no model_run events in the profile")
    first = starts[min(skip_runs, len(starts) - 1)]
    runs = sum(s >= first for s in starts)
    for e in events:
        if e.get("ts", 0) < first:
            continue
        if e.get("name") == "model_run":
            total += e["dur"]
            continue
        if e.get("cat") != "Node" or not e["name"].endswith("_kernel_time"):
            continue
        a = e.get("args", {})
        op, name = a.get("op_name", "?"), e["name"][:-len("_kernel_time")]
        by_op[op] += e["dur"]
        ins, outs = _shapes(a.get("input_type_shape")), _shapes(a.get("output_type_shape"))
        n = nodes.setdefault(name, {"op": op, "us": 0.0, "in": ins, "out": outs, "macs": macs(op, ins, outs)})
        n["us"] += e["dur"]
    ms = lambda us: round(us / runs / 1000, 3)  # noqa: E731
    kern = sum(by_op.values()) or 1.0
    rows = sorted(nodes.items(), key=lambda kv: -kv[1]["us"])
    return {"runs": runs, "run_ms": ms(total), "kernel_ms": ms(kern),
            "gmacs": round(sum(n["macs"] or 0 for n in nodes.values()) / 1e9, 3),
            "macs_unknown_nodes": sum(n["macs"] is None for n in nodes.values()),
            "by_op": [{"op": k, "ms": ms(v), "share": round(v / kern, 3)} for k, v in sorted(by_op.items(), key=lambda kv: -kv[1])],
            "nodes": [{"node": k, "op": v["op"], "ms": ms(v["us"]), "share": round(v["us"] / kern, 3),
                       "gmacs": None if v["macs"] is None else round(v["macs"] / 1e9, 3), "in": v["in"][:2], "out": v["out"][:1]} for k, v in rows]}


# ---------------------------------------------------------------- machine state
def _cpu_times() -> tuple[int, int]:
    v = [int(x) for x in open("/proc/stat").readline().split()[1:]]
    return sum(v[:8]), v[3] + v[4]


def machine(sample_s: float = 0.5) -> dict[str, Any]:
    t0, i0 = _cpu_times()
    time.sleep(sample_s)
    t1, i1 = _cpu_times()
    return {"load": [round(x, 1) for x in os.getloadavg()], "cpus": os.cpu_count(),
            "busy": round(1 - (i1 - i0) / max(1, t1 - t0), 2)}


# ---------------------------------------------------------------- runtimes
def feeds(inputs: list[tuple[str, list[Any], str]], a: argparse.Namespace) -> dict[str, Any]:
    import numpy as np
    rng = np.random.default_rng(0)
    f: dict[str, Any] = {}
    for name, shape, typ in inputs:
        if "int" in typ:
            sh = [a.batch, a.tokens]
            f[name] = (np.ones(sh) if "mask" in name else np.zeros(sh) if "type" in name else rng.integers(5, 900, sh)).astype(np.int64)
        elif len(shape) == 4:
            c = shape[1] if isinstance(shape[1], int) else 3
            h, w = a.hw
            if isinstance(shape[2], int):
                h = shape[2]
            f[name] = rng.random([1, c, h, w], dtype=np.float32) * 4 - 2
        else:
            f[name] = rng.standard_normal([1, a.tokens, shape[-1]], dtype=np.float32)
    return f


def ort_session(path: pathlib.Path, threads: int, profile_prefix: str = "", spin: bool = True):
    import onnxruntime as ort
    so = ort.SessionOptions()
    so.intra_op_num_threads, so.inter_op_num_threads = threads, 1
    so.log_severity_level = 3
    if not spin:
        so.add_session_config_entry("session.intra_op.allow_spinning", "0")
    if profile_prefix:
        so.enable_profiling, so.profile_file_prefix = True, profile_prefix
    return ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])


def ort_inputs(s) -> list[tuple[str, list[Any], str]]:
    return [(i.name, list(i.shape), i.type) for i in s.get_inputs()]


def make_arm(runtime: str, path: pathlib.Path, threads: int, f: dict[str, Any]) -> Callable[[], list[Any]]:
    if runtime in ("ort", "ort-nospin"):
        s = ort_session(path, threads, spin=runtime == "ort")
        return lambda: s.run(None, f)
    if runtime == "openvino":
        import openvino as ov
        core = ov.Core()
        m = core.read_model(str(path))
        m.reshape({k: list(v.shape) for k, v in f.items()})
        c = core.compile_model(m, "CPU", {"PERFORMANCE_HINT": "LATENCY", "INFERENCE_NUM_THREADS": threads, "ENABLE_CPU_PINNING": False})
        r = c.create_infer_request()
        return lambda: [r.infer(f)[o] for o in c.outputs]
    if runtime == "litert":                          # the .tflite twin next to the .onnx
        from ai_edge_litert.interpreter import Interpreter
        it = Interpreter(str(path.with_suffix(".tflite")), num_threads=threads)
        it.allocate_tensors()
        ins, outs = it.get_input_details(), it.get_output_details()

        def run():
            for d, v in zip(ins, f.values()):
                it.set_tensor(d["index"], v)
            it.invoke()
            return [it.get_tensor(o["index"]) for o in outs]
        return run
    raise SystemExit(f"unknown runtime {runtime}")


def max_diff(a: list[Any], b: list[Any]) -> float | None:
    """Largest absolute difference, matching outputs by position; None when the shapes differ."""
    import numpy as np
    if len(a) != len(b) or any(np.shape(x) != np.shape(y) for x, y in zip(a, b)):
        return None
    return max(float(np.abs(np.asarray(x, np.float64) - np.asarray(y, np.float64)).max()) for x, y in zip(a, b))


def interleave(arms: dict[str, Callable[[], Any]], seconds: float, max_rounds: int = 2000, min_rounds: int = 5,
               clock: Callable[[], float] = time.perf_counter) -> dict[str, list[float]]:
    """Runs the arms in turn, rotating who goes first, until the time is up. Milliseconds per call."""
    names, t = list(arms), {n: [] for n in arms}
    end = clock() + seconds
    r = 0
    while r < min_rounds or (r < max_rounds and clock() < end):
        for i in range(len(names)):
            n = names[(i + r) % len(names)]
            t0 = clock()
            arms[n]()
            t[n].append((clock() - t0) * 1e3)
        r += 1
    return t


def stats(times: dict[str, list[float]]) -> dict[str, dict[str, float]]:
    base = times[next(iter(times))]
    return {n: {"n": len(v), "best_ms": round(min(v), 2), "median_ms": round(statistics.median(v), 2),
                "ratio_to_first": round(statistics.median(x / b for x, b in zip(v, base)), 3)} for n, v in times.items()}


# ---------------------------------------------------------------- commands
def cmd_profile(a: argparse.Namespace) -> list[dict[str, Any]]:
    res = []
    for name, path in parse_named(a.model):
        for th in a.threads or [4]:
            with tempfile.TemporaryDirectory() as td:
                before = machine()
                s = ort_session(path, th, os.path.join(td, "p"))
                f = feeds(ort_inputs(s), a)
                for _ in range(a.runs + 1):
                    s.run(None, f)
                ev = json.loads(pathlib.Path(s.end_profiling()).read_text())
            r = {"model": name, "threads": th, "machine": before, "input": {k: list(v.shape) for k, v in f.items()}, **summarise(ev)}
            res.append(r)
            print(f"\n{name}  threads {th}  input {r['input']}  load {before['load'][0]} on {before['cpus']} CPUs, {before['busy']:.0%} busy")
            print(f"  {r['run_ms']} ms per run (n={r['runs']}), {r['kernel_ms']} ms in operators, {r['gmacs']} GMAC"
                  + (f" + {r['macs_unknown_nodes']} int8 convolutions not counted" if r["macs_unknown_nodes"] else ""))
            for o in r["by_op"][:8]:
                print(f"  {o['share']:6.1%} {o['ms']:9.3f} ms  {o['op']}")
            print("  heaviest nodes:")
            for n in r["nodes"][:a.top]:
                print(f"  {n['share']:6.1%} {n['ms']:9.3f} ms {'?' if n['gmacs'] is None else format(n['gmacs'], '.3f'):>7} GMAC  {n['op']:<18} {n['node'][:52]:<52} {n['in']} -> {n['out']}")
    return res


def cmd_bench(a: argparse.Namespace) -> dict[str, Any]:
    models, arms, ref = parse_named(a.model), {}, None
    f0: dict[str, Any] = {}
    for name, path in models:
        s = ort_session(path, 1)
        f = feeds(ort_inputs(s), a)
        del s
        f0[name] = {k: list(v.shape) for k, v in f.items()}
        for rt in a.runtime or ["ort"]:
            for th in a.threads or [4]:
                arms[f"{name}/{rt}/t{th}"] = make_arm(rt, path, th, f)
    diffs = {}
    for n, fn in arms.items():                        # also the warm-up
        o = fn()
        ref = o if ref is None else ref
        diffs[n] = max_diff(ref, o)
    before = machine()
    t = interleave(arms, a.seconds)
    res = {"input": f0, "machine_before": before, "machine_after": machine(), "arms": stats(t)}
    for n, d in diffs.items():
        res["arms"][n]["max_diff_to_first"] = d
    print(f"load {before['load'][0]} -> {res['machine_after']['load'][0]} on {before['cpus']} CPUs, "
          f"{before['busy']:.0%} -> {res['machine_after']['busy']:.0%} busy; input {f0[models[0][0]]}")
    for n, v in res["arms"].items():
        d = v["max_diff_to_first"]
        print(f"  {n:<34} n={v['n']:<4} best {v['best_ms']:9.2f}  median {v['median_ms']:9.2f} ms  x{v['ratio_to_first']:<6} "
              f"{'' if d is None else f'max diff {d:.2g}'}")
    return res


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for c in ("profile", "bench"):
        p = sub.add_parser(c)
        p.add_argument("--model", action="append", required=True, help="name=path.onnx (repeatable)")
        p.add_argument("--threads", action="append", type=int, help="repeatable; default 4")
        p.add_argument("--hw", type=lambda s: tuple(int(x) for x in s.split("x")), default=(576, 1024), help="picture size, HxW")
        p.add_argument("--batch", type=int, default=1)
        p.add_argument("--tokens", type=int, default=16, help="token count, or speech frames")
        p.add_argument("--json", default="", help="also write the full result here")
        if c == "profile":
            p.add_argument("--runs", type=int, default=10)
            p.add_argument("--top", type=int, default=12)
        else:
            p.add_argument("--runtime", action="append", choices=("ort", "ort-nospin", "openvino", "litert"))
            p.add_argument("--seconds", type=float, default=40)
    a = ap.parse_args(argv)
    res = {"profile": cmd_profile, "bench": cmd_bench}[a.cmd](a)
    if a.json:
        pathlib.Path(a.json).write_text(json.dumps(res, indent=1) + "\n")


if __name__ == "__main__":
    main()
