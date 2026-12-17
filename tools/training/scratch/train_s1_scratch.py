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
import train_s1 as T  # noqa: E402  (load_examples, evaluate, batches, ROUTES/PERCEPTION/JOBS, pick_device)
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

    def forward(self, input_ids, attention_mask):
        z = self.drop(mean_pool(self.enc(input_ids, attention_mask), attention_mask))
        return self.route(z), self.perc(z), self.job(z), self.intent(z)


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


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=pathlib.Path, default=pathlib.Path("/root/obuntu-models/s1v2-data"))
    ap.add_argument("--enc", default="/root/obuntu-models/scratch/enc/obuntu-enc.pt")
    ap.add_argument("--tokenizer", type=pathlib.Path, default=pathlib.Path("/root/obuntu-models/scratch/tokenizer.json"))
    ap.add_argument("--out", type=pathlib.Path, required=True)
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--head_mult", type=float, default=5.0)
    ap.add_argument("--non_act_weight", type=int, default=6)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--heldout", type=pathlib.Path, action="append", default=None,
                    help="EVAL_ONLY folder (decontam_sets.py; repeatable): training rows whose text appears there are dropped")
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args(argv)
    torch.manual_seed(a.seed)
    rng = random.Random(a.seed)
    device = T.pick_device(a.device)
    decontam.guard_paths([a.data])
    a.heldout = a.heldout or [pathlib.Path("/root/obuntu-models/s1-heldout")]
    for h in a.heldout:
        if not (h / decontam.MARKER).exists():
            raise SystemExit(f"{h} is not an EVAL_ONLY folder: run decontam_sets.py first")
    ex, intents, acts = T.load_examples(a.data)
    dc = decontam.Decontaminator(a.heldout)
    n_before = len(ex["train"])
    ex["train"] = [r for r in ex["train"] if dc.keep({"text": r["text"]})]
    dropped = n_before - len(ex["train"])
    print(json.dumps({"decontam": {"train_rows": n_before, "dropped_eval_overlap": dropped}}), flush=True)
    lab = {"route": {k: i for i, k in enumerate(T.ROUTES)}, "perception": {k: i for i, k in enumerate(T.PERCEPTION)},
           "job": {k: i for i, k in enumerate(T.JOBS)}, "intent": {k: i for i, k in enumerate(intents)}}
    inv = {k: {i: n for n, i in v.items()} for k, v in lab.items()}
    tok = hf_tokenizer(a.tokenizer)
    model, cfg = build(a.enc, len(intents), tok.vocab_size)
    model.to(device)
    train = [r for r in ex["train"] for _ in range(1 if r["route"] == "act" else a.non_act_weight)]
    head_params = [p for n, p in model.named_parameters() if not n.startswith("enc.")]
    opt = torch.optim.AdamW([{"params": model.enc.parameters(), "lr": a.lr},
                             {"params": head_params, "lr": a.lr * a.head_mult}], weight_decay=0.01)
    steps = a.epochs * ((len(train) + a.bs - 1) // a.bs)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[a.lr, a.lr * a.head_mult], total_steps=steps, pct_start=0.1)
    t0 = time.time()
    best, best_state, log = -1.0, None, []
    for ep in range(a.epochs):
        model.train()
        tot = 0.0
        for _, enc, y in T.batches(train, tok, lab, a.bs, True, rng):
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
        dev = T.evaluate(model, ex["dev"], tok, lab, inv, acts, device)
        score = dev["route_acc"] + dev["intent_acc"]
        log.append({"epoch": ep + 1, "loss": round(tot, 2), **{k: dev[k] for k in ("route_acc", "intent_acc", "argv_exact")}})
        print(json.dumps(log[-1]), flush=True)
        if score > best:
            best, best_state = score, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    test = T.evaluate(model, ex["test"], tok, lab, inv, acts, device)
    a.out.mkdir(parents=True, exist_ok=True)
    torch.save({"state": model.state_dict(), "config": cfg}, a.out / "model.pt")
    (a.out / "tokenizer.json").write_bytes(a.tokenizer.read_bytes())
    (a.out / "labels.json").write_text(json.dumps({"route": T.ROUTES, "perception": T.PERCEPTION, "job": T.JOBS,
                                                   "intent": intents, "max_len": MAX_LEN}))
    metrics = {"device": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu", "encoder": a.enc,
               "train_rows": len(train), "train_dropped_eval_overlap": dropped, "dev_rows": len(ex["dev"]), "test_rows": len(ex["test"]),
               "train_seconds": round(time.time() - t0, 1), "epochs": log, "test": test,
               "hparams": {k: v for k, v in vars(a).items() if k in ("epochs", "bs", "lr", "head_mult", "non_act_weight", "seed")}, "heldout": [str(h) for h in a.heldout]}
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
