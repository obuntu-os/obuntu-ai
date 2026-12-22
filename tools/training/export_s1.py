#!/usr/bin/env python3
"""Export the trained S1 model to ONNX (fp32 + dynamic int8), re-evaluate the int8 file on the test split,
and measure single-request CPU latency (tokenise + infer), as the runtime will see it.

    nice -n 19 ionice -c3 /root/obuntu-models/venv/bin/python tools/training/export_s1.py \
        --model /root/obuntu-models/s1 --data /root/obuntu-models/data

Writes --model/onnx/{s1.onnx, s1.int8.onnx, tokenizer.json, labels.json, export.json}.
CPU only (CUDA is hidden for this script).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import pathlib
import statistics
import sys
import time

os.environ["CUDA_VISIBLE_DEVICES"] = ""  # export + latency are CPU measurements

import numpy as np  # noqa: E402
import onnxruntime as ort  # noqa: E402
import torch  # noqa: E402
from onnxruntime.quantization import QuantType, quantize_dynamic  # noqa: E402
from tokenizers import Tokenizer  # noqa: E402

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import fuse_int8_attention  # noqa: E402
import s1_slots  # noqa: E402
import train_s1 as T  # noqa: E402


class Wrapped(torch.nn.Module):
    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, input_ids, attention_mask):
        r, p, j, i = self.m(input_ids, attention_mask)
        return r.softmax(-1), p.softmax(-1), j.softmax(-1), i.softmax(-1)


def sha256(p: pathlib.Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=pathlib.Path, required=True)
    ap.add_argument("--data", type=pathlib.Path, required=True)
    ap.add_argument("--threads", type=int, default=2)
    a = ap.parse_args(argv)
    labels = json.loads((a.model / "labels.json").read_text())
    metrics = json.loads((a.model / "metrics.json").read_text())
    out = a.model / "onnx"
    out.mkdir(exist_ok=True)
    m = T.S1(metrics["base"], len(labels["intent"]))
    m.load_state_dict(torch.load(a.model / "model.pt", map_location="cpu"))
    m.eval()
    ids = torch.ones(1, 12, dtype=torch.long)
    fp32, int8 = out / "s1.onnx", out / "s1.int8.onnx"
    torch.onnx.export(Wrapped(m), (ids, torch.ones_like(ids)), str(fp32), input_names=["input_ids", "attention_mask"],
                      output_names=["route", "perception", "job", "intent"], opset_version=17, dynamo=False,
                      dynamic_axes={"input_ids": {0: "b", 1: "t"}, "attention_mask": {0: "b", 1: "t"}})
    quantize_dynamic(str(fp32), str(int8), weight_type=QuantType.QInt8)
    fuse_int8_attention.main([str(int8), str(int8)])     # one kernel per attention; same outputs or it refuses
    tok_src = a.model / "tokenizer/tokenizer.json"
    (out / "tokenizer.json").write_bytes(tok_src.read_bytes())
    (out / "labels.json").write_text(json.dumps(labels))

    tok = Tokenizer.from_file(str(out / "tokenizer.json"))
    tok.enable_truncation(labels["max_len"])
    so = ort.SessionOptions()
    so.intra_op_num_threads = a.threads
    so.inter_op_num_threads = 1
    sess = ort.InferenceSession(str(int8), so, providers=["CPUExecutionProvider"])

    def infer(text: str):
        e = tok.encode(text)
        feed = {"input_ids": np.array([e.ids], dtype=np.int64), "attention_mask": np.array([e.attention_mask], dtype=np.int64)}
        return sess.run(None, feed)

    ex, intents, acts = T.load_examples(a.data)
    test = ex["test"]
    rows = []
    for r in test:
        pr, pp, pj, pi = infer(r["text"])
        rows.append((r, pr[0], pp[0], pi[0]))

    def report(th: float) -> dict:
        n = ok_route = act_pred = act_ok = abstain = n_act = argv_ok = 0
        for r, pr, pp, pi in rows:
            n += 1
            route = labels["route"][int(pr.argmax())]
            conf = float(pr.max())
            intent = labels["intent"][int(pi.argmax())]
            if route == "act" and min(conf, float(pi.max())) < th:
                route = "abstain"     # low confidence: fall back to the rules / ask, never guess an action
                abstain += 1
            ok_route += route == r["route"]
            good = False
            if r["route"] == "act" and intent in acts:
                argv, _, complete = s1_slots.argv_for(acts[intent], r["text"])
                good = complete and argv == r["argv"]
            if r["route"] == "act":
                n_act += 1
                argv_ok += good and route == "act"
            if route == "act":
                act_pred += 1
                act_ok += good
        return {"threshold": th, "route_acc": round(ok_route / n, 4), "act_precision": round(act_ok / max(1, act_pred), 4),
                "act_recall_argv": round(argv_ok / max(1, n_act), 4), "abstained": abstain}

    by_threshold = [report(t) for t in (0.0, 0.5, 0.7, 0.9)]
    # latency: single request, warm, tokenisation included
    sample = [r["text"] for r in test[:300]]
    for t in sample[:20]:
        infer(t)
    lat = []
    for t in sample:
        t0 = time.perf_counter()
        infer(t)
        lat.append((time.perf_counter() - t0) * 1000)
    lat.sort()
    res = {
        "files": {p.name: {"bytes": p.stat().st_size, "sha256": sha256(p)} for p in (fp32, int8, out / "tokenizer.json")},
        "int8_test": by_threshold,
        "cpu_latency_ms": {"threads": a.threads, "p50": round(statistics.median(lat), 2),
                           "p95": round(lat[int(len(lat) * 0.95)], 2), "max": round(lat[-1], 2), "n": len(lat)},
        "onnxruntime": ort.__version__, "cpu": os.uname().machine,
    }
    (out / "export.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
