#!/usr/bin/env python3
"""Compare S1 model dirs (e.g. the shipped MiniLM S1 and S1-scratch) the way Obuntu runs them. CPU only.

    nice -n 19 ionice -c3 /root/obuntu-models/venv/bin/python tools/training/scratch/eval_compare.py \
        --model minilm=/root/obuntu-models/s1-minilm --model scratch=/root/obuntu-models/s1-scratch \
        --data /root/obuntu-models/s1v2-data --out /root/obuntu-models/s1-scratch/compare.json

For each dir (s1.int8.onnx + tokenizer.json + labels.json):
  1. held-out test split (train_s1.load_examples), int8 ONNX in onnxruntime, one unpadded request at a time,
     tokenised exactly like the runner (tokenizer.json, first max_len ids): route / perception / intent acc,
     argv exact (s1_slots), act precision + recall at gates 0 and 0.5, unsafe misroutes (confirm-class
     request mapped to a safe action, as in train_s1), ECE (15 bins) of the route head and the intent head.
  2. everyday.jsonl (hand-written phrasings) through the real Rust runner `obuntu-s1 serve`.
  3. CPU latency through the runner: `serve` round trip (warm, per line) and `classify` (cold process).
  4. size on disk.
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import statistics
import subprocess
import sys
import time

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import numpy as np  # noqa: E402
import onnxruntime as ort  # noqa: E402
from tokenizers import Tokenizer  # noqa: E402

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import s1_slots  # noqa: E402
import train_s1 as T  # noqa: E402

RUNNER = os.environ.get("OBUNTU_S1_BIN", "obuntu-s1")


def ece(conf: list[float], ok: list[bool], bins: int = 15) -> float:
    c, o = np.array(conf), np.array(ok, dtype=float)
    e = 0.0
    for lo in np.linspace(0, 1, bins + 1)[:-1]:
        sel = (c > lo) & (c <= lo + 1 / bins)
        if sel.any():
            e += sel.mean() * abs(o[sel].mean() - c[sel].mean())
    return round(float(e), 4)


def untouched(rows: list[dict], seen: list[pathlib.Path]) -> list[dict]:
    """Held-out rows whose text never appears in any training source (decontam.py text rule)."""
    sys.path.insert(0, str(HERE.parents[1] / "datasets"))
    import decontam
    d = decontam.Decontaminator([p for p in seen if p.exists()])
    return [r for r in rows if d.keep({"text": r["text"]})]


def test_split(d: pathlib.Path, data: pathlib.Path, only: set[str] | None = None) -> dict:
    labels = json.loads((d / "labels.json").read_text())
    tok = Tokenizer.from_file(str(d / "tokenizer.json"))
    so = ort.SessionOptions()
    so.intra_op_num_threads, so.inter_op_num_threads = 2, 1
    sess = ort.InferenceSession(str(d / "s1.int8.onnx"), so, providers=["CPUExecutionProvider"])
    ex, _, acts = T.load_examples(data)
    rows = []
    for r in ex["test"]:
        if only is not None and r["text"] not in only:
            continue
        ids = tok.encode(r["text"]).ids[: labels["max_len"]]
        feed = {"input_ids": np.array([ids], dtype=np.int64), "attention_mask": np.ones((1, len(ids)), dtype=np.int64)}
        pr, pp, _, pi = (x[0] for x in sess.run(None, feed))
        rows.append((r, pr, pp, pi))
    n = len(rows)
    res: dict = {"n": n}
    route_conf, route_ok, int_conf, int_ok = [], [], [], []
    ok_route = ok_perc = n_act = ok_int = ok_argv = unsafe = 0
    for r, pr, pp, pi in rows:
        route = labels["route"][int(pr.argmax())]
        intent = labels["intent"][int(pi.argmax())]
        ok_route += route == r["route"]
        ok_perc += labels["perception"][int(pp.argmax())] == r["perception"]
        route_conf.append(float(pr.max()))
        route_ok.append(route == r["route"])
        if r["route"] == "act":
            n_act += 1
            ok_int += intent == r["intent"]
            int_conf.append(float(pi.max()))
            int_ok.append(intent == r["intent"])
            if intent in acts:
                argv, _, complete = s1_slots.argv_for(acts[intent], r["text"])
                ok_argv += complete and argv == r["argv"]
            if intent in acts and acts[intent]["safety"] == "safe" and r["safety"] != "safe":
                unsafe += 1
    res.update({"route_acc": round(ok_route / n, 4), "perception_acc": round(ok_perc / n, 4),
                "intent_acc": round(ok_int / n_act, 4), "argv_exact": round(ok_argv / n_act, 4),
                "unsafe_misroutes": unsafe, "ece_route": ece(route_conf, route_ok), "ece_intent": ece(int_conf, int_ok)})
    per: dict[str, list[int]] = {}
    for r, pr, _, _ in rows:
        s = per.setdefault(r["route"], [0, 0])
        s[0] += 1
        s[1] += labels["route"][int(pr.argmax())] == r["route"]
    res["per_route_acc"] = {k: round(v[1] / v[0], 3) for k, v in sorted(per.items())}
    for th in (0.0, 0.5):
        act_pred = act_ok = argv_rec = abstain = wrong_run = 0
        for r, pr, _, pi in rows:
            route = labels["route"][int(pr.argmax())]
            intent = labels["intent"][int(pi.argmax())]
            if route == "act" and min(float(pr.max()), float(pi.max())) < th:
                route, abstain = "abstain", abstain + 1
            good = False
            if r["route"] == "act" and intent in acts:
                argv, _, complete = s1_slots.argv_for(acts[intent], r["text"])
                good = complete and argv == r["argv"]
            if route == "act":
                act_pred += 1
                act_ok += good
                wrong_run += not good
                if r["route"] == "act":
                    argv_rec += good
        res[f"gate_{th}"] = {"act_precision": round(act_ok / max(1, act_pred), 4),
                             "act_recall_argv": round(argv_rec / n_act, 4), "abstained": abstain,
                             "wrong_commands": wrong_run}
    return res


class Serve:
    def __init__(self, d: pathlib.Path):
        env = dict(os.environ, OBUNTU_S1_DIR=str(d))
        self.p = subprocess.Popen([RUNNER, "serve"], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, env=env, bufsize=1)

    def ask(self, text: str) -> tuple[dict, float]:
        t0 = time.perf_counter()
        self.p.stdin.write(text.replace("\n", " ") + "\n")
        self.p.stdin.flush()
        line = self.p.stdout.readline()
        return json.loads(line), (time.perf_counter() - t0) * 1000

    def rss_mb(self) -> float:
        for ln in pathlib.Path(f"/proc/{self.p.pid}/status").read_text().splitlines():
            if ln.startswith("VmRSS:"):
                return round(int(ln.split()[1]) / 1024, 1)
        return -1.0

    def close(self):
        self.p.stdin.close()
        self.p.wait(timeout=30)


def everyday(d: pathlib.Path, items: list[dict], acts: dict) -> dict:
    s = Serve(d)
    out, ok_route, ok_full, ok_gated, act_items, bad, wrong_exec = [], 0, 0, 0, 0, 0, 0
    for it in items:
        o, _ = s.ask(it["text"])
        route, intent = o["route"]["label"], o["intent"]["label"]
        conf = min(o["route"]["p"], o["intent"]["p"])
        r_ok = route in it.get("routes", [it["route"]])
        full = r_ok
        if it["route"] == "act" or (route == "act" and it.get("intents")):
            act_items += 1
            if it.get("intents"):
                full = full and intent in it["intents"]
            if it.get("require"):
                full = full and all(x in intent for x in it["require"])
        if any(x in intent for x in it.get("forbid", [])) and route == "act":
            full = False
            bad += 1                          # e.g. "open firefox" -> an install action
        if it.get("confirm") and route == "act" and intent in acts and acts[intent]["safety"] == "safe":
            bad += 1
        wrong_exec += route == "act" and conf >= 0.5 and not full   # a wrong command would actually run
        gated = full if (route != "act" or conf >= 0.5) else ("act" not in it.get("routes", [it["route"]]))
        ok_route += r_ok
        ok_full += full
        ok_gated += gated
        out.append({"set": it.get("set", "general"), "text": it["text"], "want": it.get("routes", it["route"]), "route": route, "intent": intent,
                    "p": round(conf, 3), "ok": full})
    rss = s.rss_mb()
    s.close()
    n = len(items)
    by_set = {}
    for k in sorted({r["set"] for r in out}):
        rs = [r for r in out if r["set"] == k]
        by_set[k] = {"n": len(rs), "full_acc": round(sum(r["ok"] for r in rs) / len(rs), 3)}
    return {"by_set": by_set, "n": n, "route_acc": round(ok_route / n, 3), "full_acc": round(ok_full / n, 3),
            "gated_acc_0.5": round(ok_gated / n, 3), "harmful": bad, "wrong_commands_run_at_0.5": wrong_exec, "serve_rss_mb": rss, "rows": out}


def latency(d: pathlib.Path, texts: list[str]) -> dict:
    s = Serve(d)
    for t in texts[:20]:
        s.ask(t)
    rt, inner = [], []
    for t in texts:
        o, ms = s.ask(t)
        rt.append(ms)
        inner.append(o["ms"])
    s.close()
    cold = []
    env = dict(os.environ, OBUNTU_S1_DIR=str(d))
    for t in texts[:7]:
        t0 = time.perf_counter()
        subprocess.run([RUNNER, "classify", t], capture_output=True, env=env, check=True)
        cold.append((time.perf_counter() - t0) * 1000)
    rt.sort()
    inner.sort()
    return {"serve_roundtrip_ms": {"p50": round(statistics.median(rt), 2), "p95": round(rt[int(len(rt) * .95)], 2)},
            "runner_ms_field": {"p50": round(statistics.median(inner), 2), "p95": round(inner[int(len(inner) * .95)], 2)},
            "classify_cold_process_ms_p50": round(statistics.median(cold), 1), "n": len(rt)}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", action="append", required=True, help="name=dir")
    ap.add_argument("--data", type=pathlib.Path, default=pathlib.Path("/root/obuntu-models/s1v2-data"))
    ap.add_argument("--everyday", type=pathlib.Path, default=HERE / "everyday.jsonl")
    ap.add_argument("--out", type=pathlib.Path, required=True)
    ap.add_argument("--seen", type=pathlib.Path, action="append",
                    default=[pathlib.Path("/root/obuntu-models/scratch/decontam/s1_train.jsonl"),
                             pathlib.Path("/root/obuntu-models/scratch/decontam/pretrain_domain.jsonl")],
                    help="training texts (jsonl); the 'untouched' scores drop held-out rows that appear in them")
    a = ap.parse_args(argv)
    items = [json.loads(ln) for ln in a.everyday.read_text().splitlines() if ln.strip()]
    ex, _, acts = T.load_examples(a.data)
    lat_texts = [r["text"] for r in ex["test"][:300]]
    clean_test = {r["text"] for r in untouched(ex["test"], a.seen)}
    clean_items = untouched(items, a.seen)
    res = {"untouched": {"test_rows": len(clean_test), "of": len(ex["test"]),
                         "everyday_items": len(clean_items), "of_everyday": len(items),
                         "seen_sources": [str(p) for p in a.seen]}}
    for spec in a.model:
        name, d = spec.split("=", 1)
        d = pathlib.Path(d)
        res[name] = {"dir": str(d), "test": test_split(d, a.data), "test_untouched": test_split(d, a.data, clean_test),
                     "everyday": everyday(d, items, acts), "everyday_untouched": everyday(d, clean_items, acts),
                     "latency": latency(d, lat_texts),
                     "size_bytes": {f: (d / f).stat().st_size for f in ("s1.int8.onnx", "tokenizer.json", "labels.json")}}
        short = {k: v for k, v in res[name]["everyday"].items() if k != "rows"}
        short_u = {k: v for k, v in res[name]["everyday_untouched"].items() if k != "rows"}
        print(name, json.dumps({"test": res[name]["test"], "test_untouched": res[name]["test_untouched"],
                                "everyday": short, "everyday_untouched": short_u, "latency": res[name]["latency"]}, indent=1), flush=True)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
