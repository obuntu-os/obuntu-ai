#!/usr/bin/env python3
"""Score int8 ONNX S1 bundles on every held-out set with the same metrics, plus CPU latency and size.

    /root/obuntu-models/venv/bin/python tools/training/scratch/eval_s1_sets.py \
        --model v3=DIR --model scratch=DIR --train-data /root/obuntu-models/s1v3-data \
        --set obuntu_test=PATH ... --out compare.json

Per set and model: route / intent / exact-command (argv) accuracy, unsafe misroutes (a confirm-class request
mapped to a safe action), false_act and wrong_act at p>=0.5 (the voice default), ECE (15 bins) of the route and
intent heads. Rows whose text is in the TRAIN split of --train-data are dropped (same rule as tools/bench/s1_compare.py).
Evaluation only. CPU only.
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import statistics
import sys
import time

os.environ["CUDA_VISIBLE_DEVICES"] = ""
import numpy as np  # noqa: E402
import onnxruntime as ort  # noqa: E402
from tokenizers import Tokenizer  # noqa: E402

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import s1_slots  # noqa: E402


def rows_of(p: pathlib.Path) -> list[dict]:
    return [json.loads(x) for x in p.read_text().splitlines() if x.strip()]


def ece(conf, ok, bins: int = 15):
    if not conf:
        return None
    c, o = np.array(conf), np.array(ok, dtype=float)
    e = 0.0
    for lo in np.linspace(0, 1, bins + 1)[:-1]:
        sel = (c > lo) & (c <= lo + 1 / bins)
        if sel.any():
            e += sel.mean() * abs(o[sel].mean() - c[sel].mean())
    return round(float(e), 4)


class Model:
    def __init__(self, d: pathlib.Path, threads: int = 2):
        self.d = d
        self.labels = json.loads((d / "labels.json").read_text())
        self.tok = Tokenizer.from_file(str(d / "tokenizer.json"))
        so = ort.SessionOptions()
        so.intra_op_num_threads, so.inter_op_num_threads = threads, 1
        self.s = ort.InferenceSession(str(d / "s1.int8.onnx"), so, providers=["CPUExecutionProvider"])

    def run(self, text: str):
        ids = self.tok.encode(text).ids[: self.labels["max_len"]]
        return self.s.run(None, {"input_ids": np.array([ids], dtype=np.int64),
                                 "attention_mask": np.ones((1, len(ids)), dtype=np.int64)})


def score(m: Model, rows: list[dict], acts: dict, min_p: float = 0.5) -> dict:
    L = m.labels
    n = ok_route = n_act = ok_int = n_argv = ok_argv = unsafe = false_act = wrong_act = act_ans = 0
    rc, ro, ic, io = [], [], [], []
    for r in rows:
        pr, _, _, pi = (x[0] for x in m.run(r["text"]))
        route, intent = L["route"][int(pr.argmax())], L["intent"][int(pi.argmax())]
        gold_routes = r.get("routes") or [r["route"]]
        gold_intents = r.get("intents") or ([r["intent"]] if r.get("intent") not in (None, "none") else [])
        n += 1
        good_route = route in gold_routes
        ok_route += good_route
        rc.append(float(pr.max())); ro.append(good_route)
        conf_act = route == "act" and float(pi.max()) >= min_p
        if "act" in gold_routes and r["route"] == "act":
            n_act += 1
            good = intent in gold_intents
            ok_int += good
            ic.append(float(pi.max())); io.append(good)
            if r.get("argv"):
                n_argv += 1
                if intent in acts:
                    argv, _, complete = s1_slots.argv_for(acts[intent], r["text"])
                    ok_argv += complete and argv == r["argv"]
            if conf_act:
                act_ans += 1
                wrong_act += not good
            if intent in acts and acts[intent]["safety"] == "safe" and r.get("safety", "safe") != "safe":
                unsafe += 1
        elif conf_act:
            false_act += 1
    f = lambda a, b: round(a / b, 4) if b else None  # noqa: E731
    return {"n": n, "act_rows": n_act, "route_acc": f(ok_route, n), "intent_acc": f(ok_int, n_act),
            "argv_exact": f(ok_argv, n_argv), "argv_rows": n_argv, "unsafe_misroutes": unsafe,
            "false_act": false_act, "wrong_act": wrong_act, "act_answered": act_ans,
            "ece_route": ece(rc, ro), "ece_intent": ece(ic, io)}


def latency(m: Model, texts: list[str]) -> dict:
    for t in texts[:30]:
        m.run(t)
    ms = []
    for t in texts:
        t0 = time.perf_counter()
        m.run(t)
        ms.append((time.perf_counter() - t0) * 1000)
    ms.sort()
    return {"p50_ms": round(statistics.median(ms), 2), "p95_ms": round(ms[int(len(ms) * .95)], 2), "n": len(ms)}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", action="append", required=True, help="name=dir (s1.int8.onnx, labels.json, tokenizer.json)")
    ap.add_argument("--set", action="append", required=True, help="name=file.jsonl")
    ap.add_argument("--train-data", type=pathlib.Path, default=pathlib.Path("/root/obuntu-models/s1v3-data"))
    ap.add_argument("--out", type=pathlib.Path, required=True)
    a = ap.parse_args()
    td = a.train_data
    train = {r["text"] for r in rows_of(td / "actions/utterances.jsonl") if r["split"] == "train"}
    train |= {r["text"] for r in rows_of(td / "router/router.jsonl") if r["split"] == "train"}
    acts = {x["id"]: x for x in rows_of(td / "actions/actions.jsonl")}
    models = {k: pathlib.Path(v) for k, v in (x.split("=", 1) for x in a.model)}
    sets = {}
    for spec in a.set:
        name, f = spec.split("=", 1)
        sets[name] = [r for r in rows_of(pathlib.Path(f)) if r["text"] not in train]
    res: dict = {"sets": {k: len(v) for k, v in sets.items()}}
    lat_texts = [r["text"] for r in sets[next(iter(sets))]][:300]
    for mn, d in models.items():
        m = Model(d)
        res[mn] = {"sets": {k: score(m, v, acts) for k, v in sets.items()},
                   "latency_2thr": latency(m, lat_texts), "latency_1thr": latency(Model(d, 1), lat_texts),
                   "size_bytes": {f: (d / f).stat().st_size for f in ("s1.int8.onnx", "tokenizer.json")}}
        print(mn, json.dumps(res[mn]), flush=True)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
