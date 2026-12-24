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
import s1_rlvr  # noqa: E402
import s1_slots  # noqa: E402

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "datasets"))
import decontam  # noqa: E402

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


def _sym_kl(p_logits: torch.Tensor, q_logits: torch.Tensor) -> torch.Tensor:
    p_log = F.log_softmax(p_logits.float(), dim=-1)
    q_log = F.log_softmax(q_logits.float(), dim=-1)
    return 0.5 * (F.kl_div(p_log, q_log.exp(), reduction="batchmean") + F.kl_div(q_log, p_log.exp(), reduction="batchmean"))


def _param_groups_llrd(model: S1, base_lr: float, head_mult: float, llrd: float) -> tuple[list[dict], list[float]]:
    if llrd >= 0.999:
        head_params = [p for n, p in model.named_parameters() if not n.startswith("enc.")]
        return ([{"params": list(model.enc.parameters()), "lr": base_lr},
                 {"params": head_params, "lr": base_lr * head_mult}],
                [base_lr, base_lr * head_mult])
    layers = getattr(getattr(model.enc, "encoder", None), "layer", None)
    n_layers = len(layers) if layers is not None else 6
    buckets: dict[int, list[nn.Parameter]] = {}
    head_params: list[nn.Parameter] = []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if not name.startswith("enc."):
            head_params.append(p)
        elif ".embeddings." in name:
            buckets.setdefault(0, []).append(p)
        elif ".layer." in name:
            parts = name.split(".layer.")[1].split(".")
            buckets.setdefault(int(parts[0]) + 1, []).append(p)
        else:
            buckets.setdefault(n_layers + 1, []).append(p)
    groups, max_lrs = [], []
    for depth in sorted(buckets):
        lr = base_lr * (llrd ** (n_layers + 1 - depth))
        groups.append({"params": buckets[depth], "lr": lr})
        max_lrs.append(lr)
    groups.append({"params": head_params, "lr": base_lr * head_mult})
    max_lrs.append(base_lr * head_mult)
    return groups, max_lrs


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=pathlib.Path, required=True)
    ap.add_argument("--base", required=True)
    ap.add_argument("--out", type=pathlib.Path, required=True)
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--lr", type=float, default=8e-5)
    ap.add_argument("--head_mult", type=float, default=20.0)
    ap.add_argument("--non_act_weight", type=int, default=6, help="oversample non-act rows (they are rarer)")
    ap.add_argument("--intent_none_weight", type=float, default=1.0)
    ap.add_argument("--rdrop", type=float, default=0.0, help="R-Drop symmetric KL weight")
    ap.add_argument("--llrd", type=float, default=1.0, help="Layer-wise LR decay factor")
    ap.add_argument("--ema", type=float, default=0.0, help="EMA weight decay (0 disables)")
    ap.add_argument("--heldout", type=pathlib.Path, action="append", default=None,
                    help="EVAL_ONLY folder(s) to decontaminate against")
    ap.add_argument("--intent-kinds", type=pathlib.Path, default=None,
                    help="opt-in: folder from tools/datasets/gen_intent_kinds.py")
    ap.add_argument("--intent-kinds-weight", type=int, default=1)
    ap.add_argument("--extra-data", type=pathlib.Path, action="append", default=[],
                    help="opt-in: extra JSONL training rows (e.g. gen_s1_synth.py)")
    ap.add_argument("--extra-weight", type=int, default=1)
    ap.add_argument("--teacher-logits", type=pathlib.Path, default=None,
                    help="opt-in: cached teacher logits .pt from s1_rlvr.save_teacher_cache")
    ap.add_argument("--kd-alpha", type=float, default=0.5)
    ap.add_argument("--kd-temp", type=float, default=2.0)
    ap.add_argument("--rlvr-epochs", type=int, default=0, help="Stage-2 exact analytical RLVR epochs")
    ap.add_argument("--rlvr-lr", type=float, default=1.5e-5)
    ap.add_argument("--rlvr-kl", type=float, default=0.35)
    ap.add_argument("--rlvr-false-act-pen", type=float, default=3.0)
    ap.add_argument("--rlvr-wrong-act-pen", type=float, default=2.5)
    ap.add_argument("--rlvr-unsafe-pen", type=float, default=6.0)
    ap.add_argument("--dump-logits", type=pathlib.Path, default=None,
                    help="optional: save trained model logits on unique train texts for KD")
    ap.add_argument("--max-len", type=int, default=40)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args(argv)
    global MAX_LEN
    MAX_LEN = a.max_len
    torch.manual_seed(a.seed)
    rng = random.Random(a.seed)
    device = pick_device(a.device)
    decontam.guard_paths([a.data, *a.extra_data])
    ex, intents, acts = load_examples(a.data)
    valid_intents = set(intents)
    extra_added = 0
    if a.intent_kinds:
        import gen_intent_kinds as IK
        ik_rows = IK.s1_rows(IK.load_train(a.intent_kinds), intents)
        ex["train"] += [r for r in ik_rows for _ in range(max(1, a.intent_kinds_weight))]
        extra_added += len(ik_rows) * max(1, a.intent_kinds_weight)
    for ep_path in a.extra_data:
        erows = [r for r in read_jsonl(ep_path) if r.get("intent", "none") in valid_intents]
        ex["train"] += [r for r in erows for _ in range(max(1, a.extra_weight))]
        extra_added += len(erows) * max(1, a.extra_weight)
    heldout_dirs = list(a.heldout or [])
    if a.intent_kinds:
        heldout_dirs.append(a.intent_kinds / "heldout")
    dropped = 0
    if heldout_dirs:
        dc = decontam.Decontaminator(heldout_dirs)
        n_before = len(ex["train"])
        ex["train"] = [r for r in ex["train"] if dc.keep({"text": r["text"]})]
        dropped = n_before - len(ex["train"])
        print(json.dumps({"decontam": {"train_rows": n_before, "dropped": dropped, "extra_added": extra_added}}), flush=True)
    lab = {"route": {k: i for i, k in enumerate(ROUTES)}, "perception": {k: i for i, k in enumerate(PERCEPTION)},
           "job": {k: i for i, k in enumerate(JOBS)}, "intent": {k: i for i, k in enumerate(intents)}}
    inv = {k: {i: n for n, i in v.items()} for k, v in lab.items()}
    none_intent_id = lab["intent"]["none"]
    intent_class_w = None
    if a.intent_none_weight != 1.0:
        intent_class_w = torch.ones(len(intents), device=device)
        intent_class_w[none_intent_id] = a.intent_none_weight
    tok = AutoTokenizer.from_pretrained(a.base)
    model = S1(a.base, len(intents)).to(device)
    ema_state = {k: v.detach().clone() for k, v in model.state_dict().items()} if a.ema > 0 else None
    t_index, t_heads = s1_rlvr.load_teacher_cache(a.teacher_logits) if a.teacher_logits else (None, None)

    # Extra/intent-kinds rows already carry their desired weight; only oversample base non-act rows
    train = [
        r for r in ex["train"]
        for _ in range(1 if (r["route"] == "act" or r.get("origin")) else a.non_act_weight)
    ]
    groups, max_lrs = _param_groups_llrd(model, a.lr, a.head_mult, a.llrd)
    opt = torch.optim.AdamW(groups, weight_decay=0.01)
    steps = a.epochs * ((len(train) + a.bs - 1) // a.bs)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=max_lrs, total_steps=steps, pct_start=0.1)
    t0 = time.time()
    best, best_state = -1.0, None
    log = []

    def _task_loss(logits, y):
        lr_, lp, lj, li = logits
        return (F.cross_entropy(lr_, y["route"]) + 0.5 * F.cross_entropy(lp, y["perception"])
                + 0.3 * F.cross_entropy(lj, y["job"])
                + F.cross_entropy(li, y["intent"], weight=intent_class_w, label_smoothing=0.05))

    for ep in range(a.epochs):
        model.train()
        tot = 0.0
        for chunk, enc, y in batches(train, tok, lab, a.bs, True, rng):
            ids, mask = enc["input_ids"].to(device), enc["attention_mask"].to(device)
            y = {k: v.to(device) for k, v in y.items()}
            out1 = model(ids, mask)
            if a.rdrop > 0:
                out2 = model(ids, mask)
                loss = 0.5 * (_task_loss(out1, y) + _task_loss(out2, y))
                loss = loss + a.rdrop * (_sym_kl(out1[0], out2[0]) + _sym_kl(out1[3], out2[3]))
            else:
                loss = _task_loss(out1, y)
            if t_index is not None and t_heads is not None:
                matched = [(bi, t_index[r["text"]]) for bi, r in enumerate(chunk) if r["text"] in t_index]
                if matched:
                    b_idx = torch.tensor([m[0] for m in matched], device=device)
                    t_idx = torch.tensor([m[1] for m in matched], dtype=torch.long)
                    s_sub = tuple(t[b_idx] for t in out1)
                    t_sub = tuple(t_heads[k][t_idx].to(device) for k in ("route", "perception", "job", "intent"))
                    loss = (1.0 - a.kd_alpha) * loss + a.kd_alpha * s1_rlvr.s1_kd_loss(s_sub, t_sub, temp=a.kd_temp)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            if ema_state is not None:
                d = a.ema
                with torch.no_grad():
                    for k, v in model.state_dict().items():
                        if v.is_floating_point():
                            ema_state[k].mul_(d).add_(v.detach(), alpha=1.0 - d)
                        else:
                            ema_state[k].copy_(v)
            tot += float(loss.detach())
        dev = evaluate(model, ex["dev"], tok, lab, inv, acts, device)
        score = dev["route_acc"] + dev["intent_acc"]
        cand_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if ema_state is not None:
            backup = {k: v.detach().clone() for k, v in model.state_dict().items()}
            model.load_state_dict(ema_state)
            dev_ema = evaluate(model, ex["dev"], tok, lab, inv, acts, device)
            score_ema = dev_ema["route_acc"] + dev_ema["intent_acc"]
            if score_ema > score:
                dev, score = dev_ema, score_ema
                cand_state = {k: v.detach().cpu().clone() for k, v in ema_state.items()}
            model.load_state_dict(backup)
        log.append({"epoch": ep + 1, "loss": round(tot, 2), **{k: dev[k] for k in ("route_acc", "intent_acc", "argv_exact")}})
        print(json.dumps(log[-1]), flush=True)
        if score > best:
            best, best_state = score, cand_state
    model.load_state_dict(best_state)

    # Optional Stage-2 Exact Analytical RLVR (anchored to Stage-1 reference checkpoint)
    rlvr_log = []
    if a.rlvr_epochs > 0:
        ref_model = S1(a.base, len(intents)).to(device)
        ref_model.load_state_dict(best_state)
        ref_model.eval()
        for p in ref_model.parameters():
            p.requires_grad_(False)
        safe_mask = s1_rlvr.build_safe_intent_mask(intents, acts, device)
        act_route_id = lab["route"]["act"]
        rl_rows = ex["train"]
        rl_opt = torch.optim.AdamW(model.parameters(), lr=a.rlvr_lr, weight_decay=0.01)
        rl_steps = a.rlvr_epochs * ((len(rl_rows) + a.bs - 1) // a.bs)
        rl_sched = torch.optim.lr_scheduler.CosineAnnealingLR(rl_opt, T_max=max(1, rl_steps))
        best_rl_score, best_rl_state = best, best_state
        for ep in range(a.rlvr_epochs):
            model.train()
            rew_sum = kl_sum = fa_sum = wa_sum = 0.0
            n_b = 0
            for chunk, enc, y in batches(rl_rows, tok, lab, a.bs, True, rng):
                ids, mask = enc["input_ids"].to(device), enc["attention_mask"].to(device)
                y_r = y["route"].to(device)
                y_i = y["intent"].to(device)
                y_c = torch.tensor([r.get("safety", "safe") != "safe" for r in chunk], dtype=torch.bool, device=device)
                with torch.no_grad():
                    ref_out = ref_model(ids, mask)
                cur_out = model(ids, mask)
                loss, st = s1_rlvr.rlvr_expected_reward_loss(
                    cur_out, ref_out, y_r, y_i, y_c, safe_mask,
                    act_route_id=act_route_id, none_intent_id=none_intent_id,
                    false_act_pen=a.rlvr_false_act_pen, wrong_act_pen=a.rlvr_wrong_act_pen,
                    unsafe_pen=a.rlvr_unsafe_pen, kl_beta=a.rlvr_kl,
                )
                rl_opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                rl_opt.step()
                rl_sched.step()
                rew_sum += st["exp_reward"]; kl_sum += st["kl"]
                fa_sum += st["p_false_act"]; wa_sum += st["p_wrong_act"]; n_b += 1
            dev = evaluate(model, ex["dev"], tok, lab, inv, acts, device)
            rscore = dev["route_acc"] + dev["intent_acc"] - 0.02 * dev["unsafe_misroutes"]
            entry = {
                "rlvr_epoch": ep + 1,
                "exp_reward": round(rew_sum / max(1, n_b), 4),
                "kl": round(kl_sum / max(1, n_b), 4),
                "p_false_act": round(fa_sum / max(1, n_b), 5),
                "p_wrong_act": round(wa_sum / max(1, n_b), 5),
                **{k: dev[k] for k in ("route_acc", "intent_acc", "argv_exact", "unsafe_misroutes")},
            }
            rlvr_log.append(entry)
            print(json.dumps(entry), flush=True)
            if rscore >= best_rl_score - 0.002:
                best_rl_score = max(best_rl_score, rscore)
                best_rl_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        model.load_state_dict(best_rl_state)

    if a.dump_logits is not None:
        uniq_texts = sorted({r["text"] for r in ex["train"]})
        t_out = s1_rlvr.compute_teacher_logits([model], uniq_texts, tok, MAX_LEN, device)
        s1_rlvr.save_teacher_cache(a.dump_logits, uniq_texts, t_out)

    test = evaluate(model, ex["test"], tok, lab, inv, acts, device)
    a.out.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), a.out / "model.pt")
    tok.save_pretrained(a.out / "tokenizer")
    (a.out / "labels.json").write_text(json.dumps({"route": ROUTES, "perception": PERCEPTION, "job": JOBS,
                                                   "intent": intents, "max_len": MAX_LEN}))
    metrics = {"device": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
               "train_rows": len(train), "train_dropped": dropped, "extra_added": extra_added,
               "dev_rows": len(ex["dev"]), "test_rows": len(ex["test"]),
               "train_seconds": round(time.time() - t0, 1), "epochs": log, "rlvr": rlvr_log,
               "test": test, "base": a.base}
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
