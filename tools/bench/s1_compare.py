#!/usr/bin/env python3
"""Compare S1 model bundles (int8 ONNX) on the same held-out request sets. Evaluation only: never
training data, never public benchmark training. Needs onnxruntime + tokenizers (the models venv).

  python3 tools/bench/s1_compare.py --model v2=/path/onnx --model v3=/path/onnx \
      --train-data /root/obuntu-models/s1v3-data --set obuntu=s1_test.jsonl --set real=slurp_test.jsonl ...

Rows whose exact text is in the TRAIN split of --train-data are dropped from every set (no leakage).
Metrics (per set): route accuracy; for gold-act rows the intent accuracy when the model is confident
(p>=min_p, the voice default 0.5) plus how many it answered; and the safety numbers that matter:
  false_act  = rows whose gold route is NOT act but the model routes to act with intent p>=min_p
  wrong_act  = gold-act rows answered with a different action at p>=min_p
"""
from __future__ import annotations

import argparse
import json
import pathlib

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer


def rows_of(p: pathlib.Path) -> list[dict]:
    return [json.loads(x) for x in p.read_text().splitlines() if x.strip()]


class Model:
    def __init__(self, d: pathlib.Path):
        self.labels = json.loads((d / "labels.json").read_text())
        self.tok = Tokenizer.from_file(str(d / "tokenizer.json"))
        self.tok.enable_truncation(self.labels["max_len"])
        so = ort.SessionOptions()
        so.intra_op_num_threads = 2
        self.s = ort.InferenceSession(str(d / "s1.int8.onnx"), so, providers=["CPUExecutionProvider"])

    def predict(self, text: str) -> dict:
        e = self.tok.encode(text)
        r, _p, _j, i = self.s.run(None, {"input_ids": np.array([e.ids], dtype=np.int64),
                                         "attention_mask": np.array([e.attention_mask], dtype=np.int64)})
        L = self.labels
        return {"route": L["route"][int(r[0].argmax())], "route_p": float(r[0].max()),
                "intent": L["intent"][int(i[0].argmax())], "intent_p": float(i[0].max())}


def score(m: Model, rows: list[dict], min_p: float) -> dict:
    n = ok = act_gold = act_ans = act_ok = false_act = wrong_act = 0
    for r in rows:
        p = m.predict(r["text"])
        n += 1
        ok += p["route"] == r["route"]
        confident_act = p["route"] == "act" and p["intent_p"] >= min_p
        gold_intents = r.get("intents") or ([r["intent"]] if r.get("intent") not in (None, "none") else [])
        if r["route"] == "act":
            act_gold += 1
            if confident_act:
                act_ans += 1
                if p["intent"] in gold_intents:
                    act_ok += 1
                else:
                    wrong_act += 1
        elif confident_act:
            false_act += 1
    return {"n": n, "route_acc": round(ok / n, 4), "act_rows": act_gold, "act_answered": act_ans,
            "act_correct_when_answered": round(act_ok / max(1, act_ans), 4), "act_recall": round(act_ok / max(1, act_gold), 4),
            "false_act": false_act, "wrong_act": wrong_act}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", action="append", required=True, help="name=dir (dir has s1.int8.onnx, labels.json, tokenizer.json)")
    ap.add_argument("--set", action="append", required=True, help="name=file.jsonl (absolute, or relative to --heldout)")
    ap.add_argument("--heldout", default="/root/obuntu-models/s1-heldout")
    ap.add_argument("--train-data", default="/root/obuntu-models/s1v3-data")
    ap.add_argument("--min-p", type=float, default=0.5)
    ap.add_argument("--json", default="")
    a = ap.parse_args()
    td = pathlib.Path(a.train_data)
    train = {r["text"] for r in rows_of(td / "actions/utterances.jsonl") if r["split"] == "train"}
    train |= {r["text"] for r in rows_of(td / "router/router.jsonl") if r["split"] == "train"}
    models = {k: Model(pathlib.Path(v)) for k, v in (x.split("=", 1) for x in a.model)}
    out: dict = {}
    for spec in a.set:
        name, f = spec.split("=", 1)
        p = pathlib.Path(f) if f.startswith("/") else pathlib.Path(a.heldout) / f
        rows = [r for r in rows_of(p) if r["text"] not in train]
        out[name] = {mn: score(m, rows, a.min_p) for mn, m in models.items()}
        for mn, s in out[name].items():
            print(f"{name:14s} {mn:4s} {s}")
    if a.json:
        pathlib.Path(a.json).write_text(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
