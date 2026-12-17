#!/usr/bin/env python3
"""Train Obuntu's System-1 model: one small encoder, several heads (router + voice intent).

    nice -n 19 ionice -c3 /root/obuntu-models/venv/bin/python tools/training/train_s1.py \
        --data /root/obuntu-models/data --base /root/obuntu-models/base/all-MiniLM-L6-v2 \
        --out /root/obuntu-models/s1 [--epochs 8] [--device cuda]

Heads (one forward pass, < 20 ms CPU after int8 ONNX export):
  route       act | type | answer | describe | ground | pilot | escalate | stop
  perception  none | atspi | vision            (needs_screen = perception != none)
  job         none | fast | chat | smart | deep | coding | summarize
  intent      one of the actions in actions.jsonl, or "none"  (slots: s1_slots.fill, deterministic)

Data: gen_actions utterances.jsonl (route=act, intent=action) + gen_router router.jsonl (non-act routes,
intent=none). Splits come from the generators (template families, so test phrasings are unseen).
Device: CUDA on the NVIDIA card only (CUDA_VISIBLE_DEVICES=0 and the name is checked), else CPU.
Never uses the Intel iGPU (torch has no path to it here; there is no XPU/Vulkan backend in use).

Outputs (--out): model.pt, labels.json, tokenizer files, metrics.json, then export_s1.py makes ONNX int8.
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import random
import sys
import time
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import s1_slots  # noqa: E402

ROUTES = ["act", "type", "answer", "describe", "ground", "pilot", "escalate", "stop"]
PERCEPTION = ["none", "atspi", "vision"]
JOBS = ["none", "fast", "chat", "smart", "deep", "coding", "summarize"]
MAX_LEN = 40


def read_jsonl(p: pathlib.Path) -> list[dict[str, Any]]:
    return [json.loads(ln) for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()]


def load_examples(data: pathlib.Path) -> tuple[dict[str, list[dict[str, Any]]], list[str], dict[str, Any]]:
    acts = {a["id"]: a for a in read_jsonl(data / "actions/actions.jsonl")}
    intents = ["none"] + sorted(acts)
    ex: dict[str, list[dict[str, Any]]] = {"train": [], "dev": [], "test": []}
    for u in read_jsonl(data / "actions/utterances.jsonl"):
        ex[u["split"]].append({"text": u["text"], "route": "act", "perception": "none", "job": "none",
                               "intent": u["action_id"], "argv": u["argv"], "safety": u.get("safety", "safe")})
    for r in read_jsonl(data / "router/router.jsonl"):
        if r["route"] == "act":
            continue  # act rows are the utterances above (same split assignment)
        ex[r["split"]].append({"text": r["text"], "route": r["route"], "perception": r["perception"],
                               "job": r.get("job") or "none", "intent": "none", "argv": None, "safety": "safe"})
    return ex, intents, acts


class S1(nn.Module):
    def __init__(self, base: str, n_intent: int):
        super().__init__()
        self.enc = AutoModel.from_pretrained(base)
        h = self.enc.config.hidden_size
        self.drop = nn.Dropout(0.1)
        self.route = nn.Linear(h, len(ROUTES))
        self.perc = nn.Linear(h, len(PERCEPTION))
        self.job = nn.Linear(h, len(JOBS))
        self.intent = nn.Linear(h, n_intent)

    def forward(self, input_ids, attention_mask):
        out = self.enc(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        m = attention_mask.unsqueeze(-1).to(out.dtype)
        pooled = (out * m).sum(1) / m.sum(1).clamp(min=1e-6)   # mean pooling (as the base was trained)
        z = self.drop(pooled)
        return self.route(z), self.perc(z), self.job(z), self.intent(z)


def pick_device(want: str) -> torch.device:
    if want == "cpu":
        return torch.device("cpu")
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "0":
        raise SystemExit("set CUDA_VISIBLE_DEVICES=0 (the NVIDIA card) or use --device cpu")
    if not torch.cuda.is_available():
        raise SystemExit("CUDA not available; use --device cpu")
    name = torch.cuda.get_device_name(0)
    if "NVIDIA" not in name.upper() and "RTX" not in name.upper():
        raise SystemExit(f"refusing non-NVIDIA device {name!r}")
    return torch.device("cuda:0")


def batches(rows, tok, lab, bs, shuffle, rng):
    idx = list(range(len(rows)))
    if shuffle:
        rng.shuffle(idx)
    for i in range(0, len(idx), bs):
        chunk = [rows[j] for j in idx[i:i + bs]]
        enc = tok([r["text"] for r in chunk], padding=True, truncation=True, max_length=MAX_LEN, return_tensors="pt")
        y = {k: torch.tensor([lab[k][r[k]] for r in chunk]) for k in ("route", "perception", "job", "intent")}
        yield chunk, enc, y


def evaluate(model, rows, tok, lab, inv, acts, device) -> dict[str, Any]:
    model.eval()
    n = ok_route = ok_perc = ok_intent = ok_argv = n_act = act_pred = act_pred_ok = wrong_confirm = 0
    per_route: dict[str, list[int]] = {}
    with torch.no_grad():
        for chunk, enc, y in batches(rows, tok, lab, 128, False, None):
            lr, lp, lj, li = model(enc["input_ids"].to(device), enc["attention_mask"].to(device))
            pr, pp, pi = lr.argmax(-1).cpu(), lp.argmax(-1).cpu(), li.argmax(-1).cpu()
            for k, r in enumerate(chunk):
                n += 1
                route = inv["route"][int(pr[k])]
                ok_route += route == r["route"]
                ok_perc += inv["perception"][int(pp[k])] == r["perception"]
                pr_stats = per_route.setdefault(r["route"], [0, 0])
                pr_stats[0] += 1
                pr_stats[1] += route == r["route"]
                intent = inv["intent"][int(pi[k])]
                argv_ok = False
                if r["route"] == "act" and intent in acts:
                    argv, _, complete = s1_slots.argv_for(acts[intent], r["text"])
                    argv_ok = complete and argv == r["argv"]
                if route == "act":
                    act_pred += 1
                    act_pred_ok += argv_ok          # precision at the level that matters: the command run
                if r["route"] == "act":
                    n_act += 1
                    ok_intent += intent == r["intent"]
                    ok_argv += argv_ok
                    if intent in acts and acts[intent]["safety"] == "safe" and r["safety"] != "safe":
                        wrong_confirm += 1  # would run a confirm-class action without asking
    return {"n": n, "route_acc": round(ok_route / max(1, n), 4), "perception_acc": round(ok_perc / max(1, n), 4),
            "intent_acc": round(ok_intent / max(1, n_act), 4), "argv_exact": round(ok_argv / max(1, n_act), 4),
            "act_precision": round(act_pred_ok / max(1, act_pred), 4), "unsafe_misroutes": wrong_confirm,
            "per_route_acc": {k: round(v[1] / v[0], 3) for k, v in sorted(per_route.items())}}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=pathlib.Path, required=True)
    ap.add_argument("--base", required=True)
    ap.add_argument("--out", type=pathlib.Path, required=True)
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--lr", type=float, default=8e-5)
    ap.add_argument("--non_act_weight", type=int, default=6, help="oversample non-act rows (they are rarer)")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args(argv)
    torch.manual_seed(a.seed)
    rng = random.Random(a.seed)
    device = pick_device(a.device)
    ex, intents, acts = load_examples(a.data)
    lab = {"route": {k: i for i, k in enumerate(ROUTES)}, "perception": {k: i for i, k in enumerate(PERCEPTION)},
           "job": {k: i for i, k in enumerate(JOBS)}, "intent": {k: i for i, k in enumerate(intents)}}
    inv = {k: {i: n for n, i in v.items()} for k, v in lab.items()}
    tok = AutoTokenizer.from_pretrained(a.base)
    model = S1(a.base, len(intents)).to(device)
    train = [r for r in ex["train"] for _ in range(1 if r["route"] == "act" else a.non_act_weight)]
    head_params = [p for n, p in model.named_parameters() if not n.startswith("enc.")]
    opt = torch.optim.AdamW([{"params": model.enc.parameters(), "lr": a.lr},
                             {"params": head_params, "lr": a.lr * 20}], weight_decay=0.01)
    steps = a.epochs * ((len(train) + a.bs - 1) // a.bs)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[a.lr, a.lr * 20], total_steps=steps, pct_start=0.1)
    t0 = time.time()
    best, best_state = -1.0, None
    log = []
    for ep in range(a.epochs):
        model.train()
        tot = 0.0
        for _, enc, y in batches(train, tok, lab, a.bs, True, rng):
            lr_, lp, lj, li = model(enc["input_ids"].to(device), enc["attention_mask"].to(device))
            y = {k: v.to(device) for k, v in y.items()}
            loss = (F.cross_entropy(lr_, y["route"]) + 0.5 * F.cross_entropy(lp, y["perception"])
                    + 0.3 * F.cross_entropy(lj, y["job"]) + F.cross_entropy(li, y["intent"], label_smoothing=0.05))
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            tot += float(loss.detach())
        dev = evaluate(model, ex["dev"], tok, lab, inv, acts, device)
        score = dev["route_acc"] + dev["intent_acc"]
        log.append({"epoch": ep + 1, "loss": round(tot, 2), **{k: dev[k] for k in ("route_acc", "intent_acc", "argv_exact")}})
        print(json.dumps(log[-1]), flush=True)
        if score > best:
            best, best_state = score, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    test = evaluate(model, ex["test"], tok, lab, inv, acts, device)
    a.out.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), a.out / "model.pt")
    tok.save_pretrained(a.out / "tokenizer")
    (a.out / "labels.json").write_text(json.dumps({"route": ROUTES, "perception": PERCEPTION, "job": JOBS,
                                                   "intent": intents, "max_len": MAX_LEN}))
    metrics = {"device": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
               "train_rows": len(train), "dev_rows": len(ex["dev"]), "test_rows": len(ex["test"]),
               "train_seconds": round(time.time() - t0, 1), "epochs": log, "test": test, "base": a.base}
    (a.out / "metrics.json").write_text(json.dumps(metrics, indent=1))
    print(json.dumps({"test": test, "train_seconds": metrics["train_seconds"]}, indent=1))
    return 0


if __name__ == "__main__":
    sys.path.append(str(__import__("pathlib").Path(__file__).resolve().parents[1]))
    try:
        import heavy_guard  # tools/heavy_guard.py: runs inside obuntu-heavy.slice (cap, low priority, pause when hot)
        heavy_guard.reexec()
    except ImportError:
        pass
    sys.exit(main())
