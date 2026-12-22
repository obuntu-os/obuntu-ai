#!/usr/bin/env python3
"""Equal-compute test of Engram n-gram memory (engram.py) on the small Llama proxy of growth_experiment.py.

Question: for one training-FLOPs budget, does a model with hashed n-gram tables reach a lower held-out loss than
the same compute spent on a plain dense model?
    dense             the dense baseline for the whole budget (growth_experiment.py's "small" arm)
    dense --layers N  a deeper dense model: more parameters the dense way, so fewer tokens for the same budget
    engram            the baseline plus Engram tables of --table-mult x the baseline's parameters

FLOPs are 6 * flop_params * tokens, where flop_params is every parameter a token is multiplied with: the backbone
and Engram's key/value projections. The tables are looked up, not multiplied, and are counted separately
(engram.account). So that the Engram arm does not get its projections for free, --match-flops picks how they are
paid for:
    ffn      (default) the backbone's FFN shrinks until backbone + projections <= the baseline's parameters:
             equal training FLOPs, equal tokens and equal inference FLOPs per token
    tokens   the backbone is unchanged and the arm trains on proportionally fewer tokens (inference costs more)

One process per arm; every arm is scored on the same held-out windows at the same FLOPs milestones, with the
optimizer, peak lr, warmup and WSD decay of growth_experiment.py. The table is stepped by lazy Adam at
--table-lr-mult x the schedule's lr without weight decay (the paper's setting: 5x).

    engram_experiment.py run MANIFEST OUT --arm dense  --seed 0
    engram_experiment.py run MANIFEST OUT --arm engram --seed 0 --table-mult 2
    engram_experiment.py run MANIFEST OUT --arm engram --seed 0 --table-mult 2 --host-table
    engram_experiment.py run MANIFEST OUT --arm dense  --seed 0 --layers 13
    engram_experiment.py report OUT            # markdown tables + OUT/report.json

Wall time, tokens/s, peak GPU memory and (for --host-table) the host RAM of the table are reported next to FLOPs:
a lookup is free in FLOPs and not free in time. On a shared GPU run each arm under the GPU lock.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import resource
import sys
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import engram as E  # noqa: E402
import grow as G  # noqa: E402
import growth_experiment as GE  # noqa: E402
import token_loader as TL  # noqa: E402
from wsd import WSD  # noqa: E402


def arm_name(a) -> str:
    if a.arm == "dense":
        return "dense" if a.layers in (None, a.small_layers) else f"dense-L{a.layers}"
    name = f"engram-x{a.table_mult:g}"
    name += "" if a.match_flops == "ffn" else "-tokens"
    name += f"-ffn{a.ffn_multiple}x" if a.match_flops == "ffn" and a.ffn_multiple > 1 else ""
    name += "" if a.engram_layers == "1,3" else "-at" + a.engram_layers.replace(",", "+")
    name += "" if a.token_map == "compressed" else "-ident"
    name += "" if a.gate else "-nogate"
    name += f"-conv{a.conv_kernel}" if a.conv_kernel else ""
    name += "" if a.table_lr_mult == 5 else f"-lr{a.table_lr_mult:g}"
    name += "" if (a.hash_heads, a.head_dim, a.max_ngram) == (8, 16, 3) else f"-h{a.hash_heads}x{a.head_dim}n{a.max_ngram}"
    name += ("-host" + ("" if a.table_dtype == "float32" else "-" + a.table_dtype)) if a.host_table else ""
    return name


def build_dense_optimizer(params, lr: float, fused: bool):
    """s2_sharded_pretrain.build_optimizer over an explicit parameter list (the table is not in it)."""
    import torch
    return torch.optim.AdamW([{"params": [p for p in params if p.dim() >= 2], "weight_decay": 0.05},
                              {"params": [p for p in params if p.dim() < 2], "weight_decay": 0.0}],
                             lr=lr, betas=(0.9, 0.95), fused=fused)


def run(a) -> int:
    import torch
    import torch.nn.functional as F

    cuda = torch.cuda.is_available() and a.device != "cpu"
    dev = torch.device("cuda" if cuda else "cpu")
    use_bf16 = cuda and torch.cuda.get_device_capability(dev)[0] >= 8
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=(cuda and not use_bf16))
    manifest = pathlib.Path(a.manifest)
    man = json.loads(manifest.read_text())
    vocab, eos_id = int(man["tokenizer"]["vocab_size"]), int(man["tokenizer"]["eos_id"])
    out = pathlib.Path(a.out) / f"seed{a.seed}" / arm_name(a)
    out.mkdir(parents=True, exist_ok=True)
    if (out / "result.json").exists() and not a.force:
        print(f"{out} already has a result; --force to rerun", flush=True)
        return 0

    per_step = a.bs * a.seq_len
    n_base = E.llama_params(vocab, a.d, a.ffn, a.small_layers, a.heads, a.kv_heads)
    budget = G.train_flops(n_base, a.small_tokens)
    warmup = int(a.warmup_frac * a.small_tokens) // per_step * per_step
    torch.manual_seed(a.seed)
    acc = None
    if a.arm == "dense":
        layers, ffn = a.layers or a.small_layers, a.ffn
        model = GE.build_llama(vocab, eos_id, a, layers)
        flop_params = G.n_params(model)
        dense_params = list(model.parameters())
    else:
        tok_file = manifest.parent / str(man["tokenizer"].get("file", ""))
        if a.token_map == "compressed" and tok_file.is_file():
            token_map, _ = E.token_map_from_tokenizer(tok_file)
        else:                                   # identity: every token keeps its own id (also the byte tokenizer)
            token_map = list(range(vocab))
        e_layers = tuple(int(i) for i in a.engram_layers.split(","))
        rows = E.rows_for_table_params(a.table_mult * n_base, len(e_layers), a.max_ngram, a.hash_heads, a.head_dim)
        cfg = E.EngramConfig(hidden_size=a.d, token_map=tuple(token_map), layers=e_layers, max_ngram=a.max_ngram,
                             heads=a.hash_heads, head_dim=a.head_dim, rows_per_head=rows, pad_id=0, seed=a.seed,
                             gate=a.gate, conv_kernel=a.conv_kernel, norm_eps=1e-5)
        layers = a.small_layers
        ffn = E.ffn_for_equal_flops(a.ffn, a.d, layers, cfg.dense_params()) if a.match_flops == "ffn" else a.ffn
        if a.match_flops == "ffn" and a.ffn_multiple > 1:     # a width llama-quantize can pack (see the doc)
            ffn = ffn // a.ffn_multiple * a.ffn_multiple
        ns = argparse.Namespace(**{**vars(a), "ffn": ffn})
        model = E.EngramLlama(GE.build_llama(vocab, eos_id, ns, layers), cfg, host_table=a.host_table,
                              table_dtype=getattr(torch, a.table_dtype))
        acc = E.account(model)
        flop_params = acc["flop_params"]
        dense_params = model.dense_parameters()
    assert sum(p.numel() for p in dense_params) == flop_params
    if a.arm == "dense" or a.match_flops == "ffn":
        backbone = E.llama_params(vocab, a.d, ffn, layers, a.heads, a.kv_heads)
        assert backbone + (acc["engram_dense_params"] if acc else 0) == flop_params
    stop = int(budget / G.train_flops(flop_params, 1) + 1e-6) // per_step * per_step
    model.to(dev)
    sched = WSD(a.peak_lr, stop, warmup, a.decay_frac)
    opt = build_dense_optimizer(dense_params, a.peak_lr, cuda)
    tab = E.TableAdam(model) if acc else None

    # ---- held-out windows: identical for every arm and seed (and to growth_experiment.py)
    vl = TL.TokenLoader(manifest, a.seq_len, GE.VAL_BS, seed=1, split="val", holdout_last=a.holdout)
    val = [torch.from_numpy(vl.next_batch()).to(dev) for _ in range(a.final_val_batches)]

    def val_loss(n: int) -> float:
        was = model.training
        model.eval()
        tot = torch.zeros((), device=dev)
        with torch.no_grad():
            for x in val[:n]:
                with torch.amp.autocast(device_type=dev.type, dtype=amp_dtype, enabled=cuda):
                    lg = model(input_ids=x[:, :-1]).logits
                tot += F.cross_entropy(lg.float().reshape(-1, vocab), x[:, 1:].reshape(-1))
        model.train(was)
        return float(tot) / n

    loader = TL.TokenLoader(manifest, a.seq_len, a.bs, seed=a.seed, holdout_last=a.holdout)
    pre = TL.PrefetchLoader(loader, depth=8, pin_memory=cuda)
    milestones = [budget * k / a.evals for k in range(1, a.evals + 1)]
    logf = (out / "log.jsonl").open("w")
    head = {"event": "start", "arm": arm_name(a), "seed": a.seed, "layers": layers, "ffn": ffn,
            "flop_params": flop_params, "baseline_params": n_base, "account": acc, "budget_flops": budget,
            "stop_tokens": stop, "tokens_per_step": per_step, "schedule": sched.to_dict(), "device": str(dev),
            "amp": str(amp_dtype).split(".")[-1] if cuda else "fp32",
            "table": None if acc is None else {"host": a.host_table, "dtype": a.table_dtype, "lr_mult": a.table_lr_mult}}
    print(json.dumps(head), flush=True)
    logf.write(json.dumps(head) + "\n")

    def sync() -> None:
        if cuda:
            torch.cuda.synchronize()

    if cuda:
        torch.cuda.reset_peak_memory_stats()
    model.train()
    tokens, flops, train_s, eval_s, curve = 0, 0.0, 0.0, 0.0, []
    loss_sum, loss_n = torch.zeros((), device=dev), 0
    sync()
    t_mark = time.time()
    while tokens < stop:
        lr = sched.lr_at(tokens)
        for g in opt.param_groups:
            g["lr"] = lr
        x = pre.next().to(dev, non_blocking=True)
        with torch.amp.autocast(device_type=dev.type, dtype=amp_dtype, enabled=cuda):
            logits = model(input_ids=x[:, :-1]).logits
        loss = F.cross_entropy(logits.float().reshape(-1, vocab), x[:, 1:].reshape(-1))
        opt.zero_grad(set_to_none=True)
        if tab:
            tab.zero_grad()
        if scaler.is_enabled():
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(dense_params, 1.0)
            scaler.step(opt)
            if tab:
                tab.step(lr * a.table_lr_mult, scaler)
            scaler.update()
        else:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(dense_params, 1.0)
            opt.step()
            if tab:
                tab.step(lr * a.table_lr_mult)
        loss_sum, loss_n = loss_sum + loss.detach(), loss_n + 1
        tokens += per_step
        flops += G.train_flops(flop_params, per_step)
        due = bool(milestones) and flops >= milestones[0] - 1e-6 * budget
        if due or tokens >= stop:
            sync()
            train_s += time.time() - t_mark
            while milestones and flops >= milestones[0] - 1e-6 * budget:
                milestones.pop(0)
            t_ev = time.time()
            final = tokens >= stop
            rec = {"flops": flops, "budget_frac": round(flops / budget, 4), "tokens": tokens,
                   "val_loss": val_loss(a.final_val_batches if final else a.val_batches),
                   "train_loss": float(loss_sum) / max(1, loss_n), "lr": lr, "phase": sched.phase(tokens - per_step),
                   "train_seconds": round(train_s, 2), "final": final}
            sync()
            eval_s += time.time() - t_ev
            loss_sum, loss_n = torch.zeros((), device=dev), 0
            curve.append(rec)
            print(json.dumps(rec), flush=True)
            logf.write(json.dumps(rec) + "\n")
            logf.flush()
            sync()
            t_mark = time.time()
    pre.close()
    table_host = model.table.host_bytes() if (acc and a.host_table) else 0
    result = {"arm": arm_name(a), "seed": a.seed, "layers": layers, "ffn": ffn, "flop_params": flop_params,
              "table_params": acc["table_params"] if acc else 0,
              "total_params": acc["total_params"] if acc else flop_params, "baseline_params": n_base, "account": acc,
              "tokens": tokens, "flops": flops, "budget_flops": budget, "val_loss": curve[-1]["val_loss"],
              "val_tokens": a.final_val_batches * GE.VAL_BS * a.seq_len, "train_seconds": round(train_s, 1),
              "tokens_per_s": round(tokens / max(1e-9, train_s)), "eval_seconds": round(eval_s, 1),
              "peak_gpu_mb": int(torch.cuda.max_memory_allocated() / 2**20) if cuda else 0,
              "host_rss_peak_mb": int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024),
              "table_host_mb": round(table_host / 2**20, 1), "table": head["table"], "schedule": sched.to_dict(),
              "curve": curve, "vocab": vocab, "tokenizer_sha256": man["tokenizer"].get("sha256"),
              "config": {k: getattr(a, k) for k in ("d", "heads", "kv_heads", "ffn", "small_layers", "seq_len", "bs",
                                                    "small_tokens", "peak_lr", "warmup_frac", "decay_frac", "evals",
                                                    "val_batches", "final_val_batches", "match_flops")}}
    if a.save:                                  # the same layout as s2_sharded_pretrain: what convert_engram_gguf.py reads
        model.eval().cpu()
        lm = model.lm if acc else model
        hf_dir = out / ("hf-backbone" if acc else "hf-pretrained")
        lm.save_pretrained(hf_dir)
        if acc:
            torch.save({"config": model.cfg.to_dict(), "ffn": ffn,
                        "state_dict": {k: v for k, v in model.state_dict().items() if not k.startswith("lm.")}},
                       out / "engram.pt")
        tok_file = manifest.parent / str(man["tokenizer"].get("file", ""))
        if tok_file.is_file():
            from transformers import PreTrainedTokenizerFast
            PreTrainedTokenizerFast(tokenizer_file=str(tok_file), bos_token="<|bos|>", eos_token="<|eos|>",
                                    pad_token="<|pad|>", unk_token="<|unk|>").save_pretrained(hf_dir)
    (out / "result.json").write_text(json.dumps(result, indent=1) + "\n")
    logf.close()
    print("DONE", json.dumps({k: result[k] for k in ("arm", "seed", "flop_params", "table_params", "tokens", "flops",
                                                     "val_loss", "train_seconds", "tokens_per_s", "peak_gpu_mb",
                                                     "host_rss_peak_mb", "table_host_mb")}), flush=True)
    return 0


# ----------------------------------------------------------------------------- report
def load_results(out) -> list[dict]:
    return [json.loads(p.read_text()) for p in sorted(pathlib.Path(out).glob("seed*/*/result.json"))]


def summarise(results: list[dict]) -> list[dict]:
    """One entry per arm, the dense baseline first: per-seed final loss and curve (keyed by FLOPs milestone), the
    mean, and the difference to the baseline paired by seed."""
    arms: dict[str, dict] = {}
    for r in results:
        e = arms.setdefault(r["arm"], {k: r[k] for k in ("arm", "layers", "ffn", "flop_params", "table_params",
                                                         "total_params", "tokens", "flops")} | {"seeds": {}})
        evals = r["config"]["evals"]
        e["seeds"][r["seed"]] = {
            "val_loss": r["val_loss"], "train_seconds": r["train_seconds"], "tokens_per_s": r["tokens_per_s"],
            "peak_gpu_mb": r["peak_gpu_mb"], "host_rss_peak_mb": r["host_rss_peak_mb"], "table_host_mb": r["table_host_mb"],
            "curve": {round(c["budget_frac"] * evals): c["val_loss"] for c in r["curve"]}, "evals": evals}
    base = arms.get("dense")
    for e in arms.values():
        runs = list(e["seeds"].values())
        for k in ("val_loss", "train_seconds", "tokens_per_s", "peak_gpu_mb"):
            e["mean_" + k] = sum(s[k] for s in runs) / len(runs)
        both = [s for s in e["seeds"] if base and s in base["seeds"]]
        e["vs_dense"] = ([e["seeds"][s]["val_loss"] - base["seeds"][s]["val_loss"] for s in both]
                         if both and e is not base else None)
    return sorted(arms.values(), key=lambda e: (e["arm"] != "dense", not e["arm"].startswith("dense"), e["arm"]))


def report(a) -> int:
    results = load_results(a.out)
    if not results:
        raise SystemExit(f"no result.json under {a.out}")
    arms = summarise(results)
    seeds = sorted({r["seed"] for r in results})

    def m(v) -> str:
        return f"{v / 1e6:.2f}M"

    lines = ["Final held-out loss (nats/token) at equal training FLOPs; vs dense is paired by seed (mean, then each seed)", "",
             "| arm | layers | ffn | FLOP params | table params | tokens | train FLOPs | " +
             " | ".join(f"seed {s}" for s in seeds) + " | mean | vs dense | tok/s | peak GPU MB | table host MB |",
             "|---|---|---|---|---|---|---|" + "---|" * (len(seeds) + 5)]
    for e in arms:
        per = [f"{e['seeds'][s]['val_loss']:.4f}" if s in e["seeds"] else "-" for s in seeds]
        d = e["vs_dense"]
        vs = "-" if not d else f"{sum(d) / len(d):+.4f} (" + ", ".join(f"{v:+.4f}" for v in d) + ")"
        host = max(s["table_host_mb"] for s in e["seeds"].values())
        lines.append(f"| {e['arm']} | {e['layers']} | {e['ffn']} | {m(e['flop_params'])} | {m(e['table_params'])} | "
                     f"{m(e['tokens'])} | {e['flops']:.3e} | " + " | ".join(per) + f" | {e['mean_val_loss']:.4f} | {vs} | "
                     f"{e['mean_tokens_per_s']:.0f} | {e['mean_peak_gpu_mb']:.0f} | {host or '-'} |")
    for s in seeds:
        cols = [e for e in arms if s in e["seeds"]]
        evals = cols[0]["seeds"][s]["evals"]
        lines += ["", f"Held-out loss vs share of the FLOPs budget, seed {s} (the last row is after the lr decay)", "",
                  "| budget | " + " | ".join(e["arm"] for e in cols) + " |", "|---|" + "---|" * len(cols)]
        for k in range(1, evals + 1):
            row = [f"{e['seeds'][s]['curve'][k]:.4f}" if k in e["seeds"][s]["curve"] else "-" for e in cols]
            lines.append(f"| {k / evals:.0%} | " + " | ".join(row) + " |")
    text = "\n".join(lines) + "\n"
    print(text)
    pathlib.Path(a.out, "report.json").write_text(json.dumps({"arms": arms, "seeds": seeds}, indent=1) + "\n")
    pathlib.Path(a.out, "report.md").write_text(text)
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("run", help="train one arm")
    p.add_argument("manifest")
    p.add_argument("out")
    p.add_argument("--arm", choices=["dense", "engram"], required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--layers", type=int, default=None, help="dense arm: depth (default --small-layers, the baseline)")
    p.add_argument("--table-mult", type=float, default=2.0, help="engram: table parameters / baseline parameters")
    p.add_argument("--engram-layers", default="1,3", help="engram: block indices whose input gets the memory")
    p.add_argument("--max-ngram", type=int, default=3)
    p.add_argument("--hash-heads", type=int, default=8, help="engram: hash heads per n-gram order")
    p.add_argument("--head-dim", type=int, default=16, help="engram: width of a table row")
    p.add_argument("--table-lr-mult", type=float, default=5.0, help="engram: table lr / schedule lr")
    p.add_argument("--match-flops", choices=["ffn", "tokens"], default="ffn")
    p.add_argument("--token-map", choices=["compressed", "identity"], default="compressed")
    p.add_argument("--no-gate", dest="gate", action="store_false", help="engram: add the value without a gate")
    p.add_argument("--conv-kernel", type=int, default=0, help="engram: the paper's causal depthwise conv (4); 0 = none")
    p.add_argument("--host-table", action="store_true", help="engram: keep the table in host RAM")
    p.add_argument("--table-dtype", choices=["float32", "bfloat16", "float16"], default="float32")
    p.add_argument("--device", default="cuda")
    p.add_argument("--force", action="store_true")
    p.add_argument("--save", action="store_true", help="also write the weights (hf-backbone/ + engram.pt, or hf-pretrained/)")
    p.add_argument("--ffn-multiple", type=int, default=1, help="engram, --match-flops ffn: round the FFN width down to this multiple")
    GE.add_config(p)
    p.set_defaults(fn=run)
    p = sub.add_parser("report", help="tables from every result.json under OUT")
    p.add_argument("out")
    p.set_defaults(fn=report)
    a = ap.parse_args(argv)
    return a.fn(a)


if __name__ == "__main__":
    sys.exit(main())
