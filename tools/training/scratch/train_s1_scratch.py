#!/usr/bin/env python3
"""Train S1-scratch: Obuntu's S1 router/intent heads on top of the from-scratch obuntu-enc encoder.

    CUDA_VISIBLE_DEVICES=0 nice -n 19 ionice -c3 /root/obuntu-models/venv/bin/python \
        tools/training/scratch/train_s1_scratch.py --data /root/obuntu-models/s1v2-data \
        --enc /root/obuntu-models/scratch/enc/obuntu-enc.pt --tokenizer /root/obuntu-models/scratch/tokenizer.json \
        --out /root/obuntu-models/scratch/s1-scratch-train [--epochs 12] [--device cuda]

Same data, splits, heads (route / perception / job / intent), mean pooling, loss weights and
evaluation as tools/training/train_s1.py (imported from there), so the numbers compare 1:1 with the
fine-tuned MiniLM S1. Only the encoder and tokenizer differ. --enc random trains with no pretraining
(the ablation that shows what pretraining buys).
Decontamination: training rows whose text appears in the EVAL_ONLY held-out folder (--heldout: S1
test + dev + everyday phrasings, written by decontam_sets.py) are dropped before training.
Intent kinds (--intent-kinds DIR, opt-in): add router rows from the TRAIN split of
tools/datasets/gen_intent_kinds.py, --intent-kinds-weight times each. They teach S1 that an action inside an
open app ("new tab", "reply to that email") is a job for Pilot and never os.open_app; DIR/heldout (EVAL_ONLY)
joins --heldout, so its phrasings are dropped from training like every other held-out text.
Outputs (--out): model.pt, labels.json, tokenizer.json, metrics.json; export with export_s1_scratch.py.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import random
import sys
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import s1_rlvr  # noqa: E402
import train_s1 as T  # noqa: E402  (load_examples, evaluate, batches, ROUTES/PERCEPTION/JOBS, pick_device)
from gpu_meter import fused_adamw_kwargs  # noqa: E402
from model import EncConfig, Encoder, mean_pool  # noqa: E402

sys.path.insert(0, str(HERE.parents[1] / "datasets"))
import decontam  # noqa: E402  (never train on evaluation data)

MAX_LEN = 64
T.MAX_LEN = MAX_LEN   # train_s1.batches() reads the module global


class S1Scratch(nn.Module):
    def __init__(self, cfg: EncConfig, n_intent: int):
        super().__init__()
        self.enc = Encoder(cfg)
        h = cfg.d
        self.drop = nn.Dropout(0.1)
        self.route = nn.Linear(h, len(T.ROUTES))
        self.perc = nn.Linear(h, len(T.PERCEPTION))
        self.job = nn.Linear(h, len(T.JOBS))
        self.intent = nn.Linear(h, n_intent)

    def encode(self, input_ids, attention_mask):
        return mean_pool(self.enc(input_ids, attention_mask), attention_mask)

    def forward_with_emb(self, input_ids, attention_mask):
        emb = self.encode(input_ids, attention_mask)
        z = self.drop(emb)
        return (self.route(z), self.perc(z), self.job(z), self.intent(z)), emb

    def forward(self, input_ids, attention_mask):
        z = self.drop(self.encode(input_ids, attention_mask))
        return self.route(z), self.perc(z), self.job(z), self.intent(z)


def symmetric_kl(p_logits: torch.Tensor, q_logits: torch.Tensor) -> torch.Tensor:
    """R-Drop symmetric KL divergence between two dropout passes."""
    p_log = F.log_softmax(p_logits.float(), dim=-1)
    q_log = F.log_softmax(q_logits.float(), dim=-1)
    p = p_log.exp()
    q = q_log.exp()
    return 0.5 * (F.kl_div(p_log, q, reduction="batchmean") + F.kl_div(q_log, p, reduction="batchmean"))


def supcon_loss(emb: torch.Tensor, labels: torch.Tensor, ignore_index: int = -1, tau: float = 0.07) -> torch.Tensor:
    """Supervised contrastive InfoNCE loss pulling same-intent embeddings together."""
    valid = labels != ignore_index
    if int(valid.sum()) < 2:
        return emb.new_tensor(0.0)
    z = F.normalize(emb[valid].float(), p=2, dim=-1)
    y = labels[valid]
    n = z.size(0)
    sim = (z @ z.t()) / tau
    eye = torch.eye(n, dtype=torch.bool, device=z.device)
    sim = sim.masked_fill(eye, -1e9)
    pos = (y.unsqueeze(0) == y.unsqueeze(1)) & (~eye)
    has_pos = pos.any(dim=1)
    if not bool(has_pos.any()):
        return emb.new_tensor(0.0)
    log_prob = F.log_softmax(sim, dim=-1)
    mean_pos = (log_prob * pos.float()).sum(dim=1) / pos.float().sum(dim=1).clamp(min=1.0)
    return -mean_pos[has_pos].mean()


def param_groups_llrd(model: S1Scratch, base_lr: float, head_mult: float, llrd: float) -> tuple[list[dict], list[float]]:
    """Build AdamW parameter groups with layer-wise learning rate decay."""
    if llrd >= 0.999:
        head_params = [p for n, p in model.named_parameters() if not n.startswith("enc.")]
        groups = [
            {"params": list(model.enc.parameters()), "lr": base_lr},
            {"params": head_params, "lr": base_lr * head_mult},
        ]
        return groups, [base_lr, base_lr * head_mult]
    n_layers = len(model.enc.blocks)
    buckets: dict[int, list[nn.Parameter]] = {}
    head_params: list[nn.Parameter] = []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if not name.startswith("enc."):
            head_params.append(p)
        elif name.startswith("enc.tok") or name.startswith("enc.pos"):
            buckets.setdefault(0, []).append(p)
        elif name.startswith("enc.blocks.") or name.startswith("enc.attn_res."):
            idx = int(name.split(".")[2]) + 1
            buckets.setdefault(idx, []).append(p)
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


def hf_tokenizer(path: pathlib.Path):
    from transformers import PreTrainedTokenizerFast
    return PreTrainedTokenizerFast(tokenizer_file=str(path), pad_token="[PAD]", unk_token="[UNK]",
                                   cls_token="[CLS]", sep_token="[SEP]", mask_token="[MASK]")


def build(enc_path: str, n_intent: int, vocab: int) -> tuple[S1Scratch, dict]:
    if enc_path == "random":
        cfg = EncConfig(vocab=vocab)
        return S1Scratch(cfg, n_intent), cfg.to_dict()
    st = torch.load(enc_path, map_location="cpu")
    cfg = EncConfig(**st["config"])
    m = S1Scratch(cfg, n_intent)
    m.enc.load_state_dict(st["encoder"])
    return m, cfg.to_dict()


def add_intent_kinds(ex: dict, intents: list[str], root: pathlib.Path, weight: int) -> int:
    """Opt-in: append gen_intent_kinds' train rows that S1 has a label for to ex["train"] (weight times each).
    Returns how many distinct rows were added."""
    import gen_intent_kinds as IK      # tools/datasets (on sys.path for decontam)
    rows = IK.s1_rows(IK.load_train(root), intents)
    ex["train"] += [r for r in rows for _ in range(max(1, weight))]
    return len(rows)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=pathlib.Path, default=pathlib.Path("/root/obuntu-models/s1v2-data"))
    ap.add_argument("--enc", default="/root/obuntu-models/scratch/enc/obuntu-enc.pt")
    ap.add_argument("--init-s1", type=pathlib.Path, default=None,
                    help="opt-in: full S1Scratch checkpoint (e.g. from distill_s1_scratch.py) to initialize encoder + heads")
    ap.add_argument("--tokenizer", type=pathlib.Path, default=pathlib.Path("/root/obuntu-models/scratch/tokenizer.json"))
    ap.add_argument("--out", type=pathlib.Path, required=True)
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--head_mult", type=float, default=5.0)
    ap.add_argument("--non_act_weight", type=int, default=6)
    ap.add_argument("--intent_none_weight", type=float, default=1.0,
                    help="Weight on intent='none' rows in intent CE loss (e.g. 0.15 prevents non-act rows drowning act intents)")
    ap.add_argument("--rdrop", type=float, default=0.0, help="R-Drop symmetric KL weight (e.g. 0.8)")
    ap.add_argument("--supcon", type=float, default=0.0, help="Supervised contrastive loss weight on act intents (e.g. 0.2)")
    ap.add_argument("--llrd", type=float, default=1.0, help="Layer-wise LR decay factor (e.g. 0.90)")
    ap.add_argument("--ema", type=float, default=0.0, help="EMA weight decay (e.g. 0.997; 0 disables)")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--heldout", type=pathlib.Path, action="append", default=None,
                    help="EVAL_ONLY folder (decontam_sets.py; repeatable): training rows whose text appears there are dropped")
    ap.add_argument("--intent-kinds", type=pathlib.Path, default=None,
                    help="opt-in: folder from tools/datasets/gen_intent_kinds.py (TRAIN rows added, held-out decontaminated)")
    ap.add_argument("--intent-kinds-weight", type=int, default=1, help="--intent-kinds: copies of each added row")
    ap.add_argument("--extra-data", type=pathlib.Path, action="append", default=[],
                    help="opt-in: extra JSONL training rows (e.g. gen_s1_synth.py)")
    ap.add_argument("--extra-weight", type=int, default=1)
    ap.add_argument("--teacher-logits", type=pathlib.Path, default=None,
                    help="opt-in: cached teacher logits .pt for offline soft-label KD")
    ap.add_argument("--kd-alpha", type=float, default=0.5)
    ap.add_argument("--kd-temp", type=float, default=2.0)
    ap.add_argument("--rlvr-epochs", type=int, default=0, help="Stage-2 exact analytical RLVR epochs")
    ap.add_argument("--rlvr-lr", type=float, default=2e-5)
    ap.add_argument("--rlvr-kl", type=float, default=0.35)
    ap.add_argument("--rlvr-false-act-pen", type=float, default=3.0)
    ap.add_argument("--rlvr-wrong-act-pen", type=float, default=2.5)
    ap.add_argument("--rlvr-unsafe-pen", type=float, default=6.0)
    ap.add_argument("--rlvr-non-act-weight", type=int, default=1,
                    help="oversample base non-act rows during Stage-2 RLVR to keep public-set false_act low")
    ap.add_argument("--dump-logits", type=pathlib.Path, default=None,
                    help="optional: save trained model logits on unique train texts for born-again KD")
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args(argv)
    torch.manual_seed(a.seed)
    rng = random.Random(a.seed)
    device = T.pick_device(a.device)
    decontam.guard_paths([a.data, *a.extra_data])
    a.heldout = a.heldout or [pathlib.Path("/root/obuntu-models/s1-heldout")]
    if a.intent_kinds:
        a.heldout.append(a.intent_kinds / "heldout")
    for h in a.heldout:
        if not (h / decontam.MARKER).exists():
            raise SystemExit(f"{h} is not an EVAL_ONLY folder: run decontam_sets.py first")
    ex, intents, acts = T.load_examples(a.data)
    valid_intents = set(intents)
    if a.intent_kinds:
        n_ik = add_intent_kinds(ex, intents, a.intent_kinds, a.intent_kinds_weight)
        print(json.dumps({"intent_kinds": {"rows": n_ik, "weight": a.intent_kinds_weight}}), flush=True)
    for ep_path in a.extra_data:
        erows = [r for r in T.read_jsonl(ep_path) if r.get("intent", "none") in valid_intents]
        ex["train"] += [r for r in erows for _ in range(max(1, a.extra_weight))]
        print(json.dumps({"extra_data": {"path": str(ep_path), "rows": len(erows), "weight": a.extra_weight}}), flush=True)
    dc = decontam.Decontaminator(a.heldout)
    n_before = len(ex["train"])
    ex["train"] = [r for r in ex["train"] if dc.keep({"text": r["text"]})]
    dropped = n_before - len(ex["train"])
    print(json.dumps({"decontam": {"train_rows": n_before, "dropped_eval_overlap": dropped}}), flush=True)
    lab = {"route": {k: i for i, k in enumerate(T.ROUTES)}, "perception": {k: i for i, k in enumerate(T.PERCEPTION)},
           "job": {k: i for i, k in enumerate(T.JOBS)}, "intent": {k: i for i, k in enumerate(intents)}}
    inv = {k: {i: n for n, i in v.items()} for k, v in lab.items()}
    none_intent_id = lab["intent"].get("none", -1)
    intent_class_w = None
    if a.intent_none_weight != 1.0 and none_intent_id >= 0:
        intent_class_w = torch.ones(len(intents), device=device)
        intent_class_w[none_intent_id] = a.intent_none_weight
    tok = hf_tokenizer(a.tokenizer)
    if a.init_s1 is not None:
        st_full = torch.load(a.init_s1, map_location="cpu", weights_only=False)
        cfg = st_full["config"]
        model = S1Scratch(EncConfig(**cfg), len(intents))
        model.load_state_dict(st_full["state"])
    else:
        model, cfg = build(a.enc, len(intents), tok.vocab_size)
    model.to(device)
    ema_state = {k: v.detach().clone() for k, v in model.state_dict().items()} if a.ema > 0 else None
    t_index, t_heads = s1_rlvr.load_teacher_cache(a.teacher_logits) if a.teacher_logits else (None, None)
    train = [
        r for r in ex["train"]
        for _ in range(1 if (r["route"] == "act" or r.get("origin")) else a.non_act_weight)
    ]
    groups, max_lrs = param_groups_llrd(model, a.lr, a.head_mult, a.llrd)
    opt = torch.optim.AdamW(groups, weight_decay=0.01, **fused_adamw_kwargs(groups))
    steps = a.epochs * ((len(train) + a.bs - 1) // a.bs)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=max_lrs, total_steps=steps, pct_start=0.1)
    t0 = time.time()
    best, best_state, log = -1.0, None, []

    def _task_loss(logits, y):
        lr_, lp, lj, li = logits
        return (F.cross_entropy(lr_, y["route"]) + 0.5 * F.cross_entropy(lp, y["perception"])
                + 0.3 * F.cross_entropy(lj, y["job"])
                + F.cross_entropy(li, y["intent"], weight=intent_class_w, label_smoothing=0.05))

    for ep in range(a.epochs):
        model.train()
        tot = torch.zeros((), dtype=torch.float64, device=device)   # GPU-side epoch loss; read once per epoch
        for chunk, enc, y in T.batches(train, tok, lab, a.bs, True, rng):
            ids = enc["input_ids"].to(device)
            mask = enc["attention_mask"].to(device)
            y = {k: v.to(device) for k, v in y.items()}
            if a.rdrop > 0:
                out1, emb1 = model.forward_with_emb(ids, mask)
                out2, emb2 = model.forward_with_emb(ids, mask)
                loss = 0.5 * (_task_loss(out1, y) + _task_loss(out2, y))
                loss = loss + a.rdrop * (symmetric_kl(out1[0], out2[0]) + symmetric_kl(out1[3], out2[3]))
                if a.supcon > 0:
                    loss = loss + a.supcon * supcon_loss(torch.cat([emb1, emb2], dim=0),
                                                         torch.cat([y["intent"], y["intent"]], dim=0),
                                                         ignore_index=none_intent_id)
            else:
                out1, emb1 = model.forward_with_emb(ids, mask)
                loss = _task_loss(out1, y)
                if a.supcon > 0:
                    loss = loss + a.supcon * supcon_loss(emb1, y["intent"], ignore_index=none_intent_id)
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
            tot += loss.detach().double()
        dev = T.evaluate(model, ex["dev"], tok, lab, inv, acts, device)
        score = dev["route_acc"] + dev["intent_acc"]
        cand_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if ema_state is not None:
            live_backup = {k: v.detach().clone() for k, v in model.state_dict().items()}
            model.load_state_dict(ema_state)
            dev_ema = T.evaluate(model, ex["dev"], tok, lab, inv, acts, device)
            score_ema = dev_ema["route_acc"] + dev_ema["intent_acc"]
            if score_ema > score:
                dev, score = dev_ema, score_ema
                cand_state = {k: v.detach().cpu().clone() for k, v in ema_state.items()}
            model.load_state_dict(live_backup)
        log.append({"epoch": ep + 1, "loss": round(float(tot), 2), **{k: dev[k] for k in ("route_acc", "intent_acc", "argv_exact")}})
        print(json.dumps(log[-1]), flush=True)
        if score > best:
            best, best_state = score, cand_state
    model.load_state_dict(best_state)
    rlvr_log = []
    if a.rlvr_epochs > 0:
        ref_model = S1Scratch(EncConfig(**cfg), len(intents)).to(device)
        ref_model.load_state_dict(best_state)
        ref_model.eval()
        for p in ref_model.parameters():
            p.requires_grad_(False)
        safe_mask = s1_rlvr.build_safe_intent_mask(intents, acts, device)
        act_route_id = lab["route"]["act"]
        rl_rows = [
            r for r in ex["train"]
            for _ in range(1 if (r["route"] == "act" or r.get("origin")) else max(1, a.rlvr_non_act_weight))
        ]
        rl_opt = torch.optim.AdamW(model.parameters(), lr=a.rlvr_lr, weight_decay=0.01)
        rl_steps = a.rlvr_epochs * ((len(rl_rows) + a.bs - 1) // a.bs)
        rl_sched = torch.optim.lr_scheduler.CosineAnnealingLR(rl_opt, T_max=max(1, rl_steps))
        best_rl_score, best_rl_state = best, best_state
        for ep in range(a.rlvr_epochs):
            model.train()
            rew_sum = kl_sum = fa_sum = wa_sum = 0.0
            n_b = 0
            for chunk, enc, y in T.batches(rl_rows, tok, lab, a.bs, True, rng):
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
            dev = T.evaluate(model, ex["dev"], tok, lab, inv, acts, device)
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
    test = T.evaluate(model, ex["test"], tok, lab, inv, acts, device)
    a.out.mkdir(parents=True, exist_ok=True)
    torch.save({"state": model.state_dict(), "config": cfg}, a.out / "model.pt")
    (a.out / "tokenizer.json").write_bytes(a.tokenizer.read_bytes())
    (a.out / "labels.json").write_text(json.dumps({"route": T.ROUTES, "perception": T.PERCEPTION, "job": T.JOBS,
                                                   "intent": intents, "max_len": MAX_LEN}))
    metrics = {"device": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu", "encoder": a.enc,
               "train_rows": len(train), "train_dropped_eval_overlap": dropped, "dev_rows": len(ex["dev"]), "test_rows": len(ex["test"]),
               "train_seconds": round(time.time() - t0, 1), "epochs": log, "test": test,
               "hparams": {k: v for k, v in vars(a).items() if k in ("epochs", "bs", "lr", "head_mult", "non_act_weight",
                                                                      "intent_none_weight", "rdrop", "supcon", "llrd", "ema", "seed")},
               "heldout": [str(h) for h in a.heldout],
               "intent_kinds": {"dir": str(a.intent_kinds), "weight": a.intent_kinds_weight} if a.intent_kinds else None}
    (a.out / "metrics.json").write_text(json.dumps(metrics, indent=1))
    print(json.dumps({"test": test, "train_seconds": metrics["train_seconds"]}, indent=1))
    return 0


if __name__ == "__main__":
    sys.path.append(str(pathlib.Path(__file__).resolve().parents[2]))
    try:
        import heavy_guard  # tools/heavy_guard.py: runs inside obuntu-heavy.slice (cap, low priority, pause when hot)
        heavy_guard.reexec()
    except ImportError:
        pass
    sys.exit(main())
