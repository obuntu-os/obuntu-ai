#!/usr/bin/env python3
"""Equal-compute test of model growth on a small Llama proxy of S2-scratch.

Question: for one training-FLOPs budget (6 * params * tokens, summed over phases), which gives the lowest
held-out loss?
    small   the small model for the whole budget
    big     the bigger model from random init
    grow    the small model for --grow-frac of the budget, then grown to the bigger model (grow.py) and continued

One process per arm, so a shared GPU can be released between them. The small arm saves a checkpoint at every
--grow-fracs point; a grow arm starts from that checkpoint, so its first phase IS the small arm's run (same
weights, optimizer state and data position) and only the part after growth is trained again.

    growth_experiment.py run MANIFEST OUT --arm small --seed 0
    growth_experiment.py run MANIFEST OUT --arm big   --seed 0
    growth_experiment.py run MANIFEST OUT --arm grow  --seed 0 --grow-frac 0.3 --mode stack --new-block-scale 1 --opt reset
    growth_experiment.py report OUT            # markdown tables + OUT/report.json

MANIFEST is a shard_corpus.py manifest; the last --holdout shards are the held-out set (never trained on) and
every arm is scored on the same held-out windows, at the same FLOPs milestones. All arms share the optimizer,
peak lr, warmup length and WSD decay; the grow arm re-warms after growth (grow.continue_schedule). Wall time is
reported next to FLOPs because 6NT ignores per-step overheads that do not scale with the model.

The defaults are the proxy that was measured (docs/models/s2-scratch-shards.md): d=256 Llama, 6 -> 10 layers
(5.48M -> 8.43M parameters with a 4,096-token vocabulary), 44M small-model tokens, about 6 GPU-minutes per
full-budget arm on an RTX 2000 Ada. On a shared GPU run each arm under the GPU lock.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import grow as G  # noqa: E402
import token_loader as TL  # noqa: E402
from wsd import WSD  # noqa: E402

VAL_BS = 32          # windows per held-out batch


def add_config(p: argparse.ArgumentParser) -> None:
    p.add_argument("--d", type=int, default=256, help="hidden size")
    p.add_argument("--heads", type=int, default=4)
    p.add_argument("--kv-heads", type=int, default=2)
    p.add_argument("--ffn", type=int, default=704, help="SwiGLU intermediate size")
    p.add_argument("--small-layers", type=int, default=6)
    p.add_argument("--big-layers", type=int, default=10)
    p.add_argument("--seq-len", type=int, default=256)
    p.add_argument("--bs", type=int, default=32)
    p.add_argument("--small-tokens", type=float, default=44e6, help="budget = 6 * small params * this many tokens")
    p.add_argument("--peak-lr", type=float, default=1e-3)
    p.add_argument("--warmup-frac", type=float, default=0.03, help="warmup tokens, as a share of --small-tokens (all arms)")
    p.add_argument("--decay-frac", type=float, default=0.1, help="WSD decay, as a share of each arm's own tokens")
    p.add_argument("--grow-fracs", default="0.15,0.3,0.5", help="small arm: save a growth checkpoint at these budget shares")
    p.add_argument("--holdout", type=int, default=1, help="shards per source kept as the held-out set")
    p.add_argument("--evals", type=int, default=12, help="held-out evaluations, evenly spaced in FLOPs")
    p.add_argument("--val-batches", type=int, default=32, help=f"batches of {VAL_BS} windows per curve point")
    p.add_argument("--final-val-batches", type=int, default=128, help=f"batches of {VAL_BS} windows for the final score")


def build_llama(vocab: int, eos_id: int, a, layers: int):
    from transformers import LlamaConfig, LlamaForCausalLM
    cfg = LlamaConfig(vocab_size=vocab, hidden_size=a.d, intermediate_size=a.ffn, num_hidden_layers=layers,
                      num_attention_heads=a.heads, num_key_value_heads=a.kv_heads, max_position_embeddings=2048,
                      rms_norm_eps=1e-5, rope_theta=10000.0, tie_word_embeddings=True, bos_token_id=1,
                      eos_token_id=eos_id, pad_token_id=0)
    return LlamaForCausalLM(cfg)


def arm_name(a) -> str:
    if a.arm != "grow":
        return a.arm
    return f"grow-{a.mode}-scale{a.new_block_scale:g}-opt{a.opt}-at{a.grow_frac:g}"


def ckpt_name(frac: float) -> str:
    return f"grow_at_{frac:g}.pt"


def run(a) -> int:
    import torch
    import torch.nn.functional as F
    from s2_sharded_pretrain import build_optimizer

    cuda = torch.cuda.is_available() and a.device != "cpu"
    dev = torch.device("cuda" if cuda else "cpu")
    use_bf16 = cuda and torch.cuda.get_device_capability(dev)[0] >= 8
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=(cuda and not use_bf16))
    manifest = pathlib.Path(a.manifest)
    man = json.loads(manifest.read_text())
    vocab, eos_id = int(man["tokenizer"]["vocab_size"]), int(man["tokenizer"]["eos_id"])
    seed_dir = pathlib.Path(a.out) / f"seed{a.seed}"
    out = seed_dir / arm_name(a)
    out.mkdir(parents=True, exist_ok=True)
    if (out / "result.json").exists() and not a.force:
        print(f"{out} already has a result; --force to rerun", flush=True)
        return 0

    per_step = a.bs * a.seq_len
    torch.manual_seed(a.seed)
    small = build_llama(vocab, eos_id, a, a.small_layers)
    n_small = G.n_params(small)
    n_big = n_small + (a.big_layers - a.small_layers) * sum(p.numel() for p in small.model.layers[0].parameters())
    fracs = [float(f) for f in a.grow_fracs.split(",") if f]
    plan = G.equal_flops_plan(n_small, n_big, small_tokens=a.small_tokens, round_to=per_step,
                              grow_frac=a.grow_frac if a.arm == "grow" else (fracs[0] if fracs else 0.25))
    budget = plan.budget_flops
    warmup = int(a.warmup_frac * a.small_tokens) // per_step * per_step

    # ---- held-out windows: identical for every arm and seed
    vl = TL.TokenLoader(manifest, a.seq_len, VAL_BS, seed=1, split="val", holdout_last=a.holdout)
    val = [torch.from_numpy(vl.next_batch()).to(dev) for _ in range(a.final_val_batches)]

    def val_loss(model, n: int) -> float:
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
    tokens = 0
    flops = train_s = 0.0
    curve: list[dict] = []
    growth = None
    saves: dict[int, float] = {}

    if a.arm == "small":
        model, stop = small.to(dev), plan.small_tokens
        sched = WSD(a.peak_lr, stop, warmup, a.decay_frac)
        opt = build_optimizer(model, a.peak_lr, cuda)
        for f in fracs:
            at = G.equal_flops_plan(n_small, n_big, small_tokens=a.small_tokens, round_to=per_step, grow_frac=f).grow_at_tokens
            if sched.phase(at) != "stable":
                raise SystemExit(f"--grow-fracs {f}: {at} tokens is not in the stable phase of the small run")
            saves[at] = f
    elif a.arm == "big":
        del small
        model, stop = build_llama(vocab, eos_id, a, a.big_layers).to(dev), plan.big_tokens
        sched = WSD(a.peak_lr, stop, warmup, a.decay_frac)
        opt = build_optimizer(model, a.peak_lr, cuda)
    else:
        src = seed_dir / "small" / ckpt_name(a.grow_frac)
        if not src.exists():
            raise SystemExit(f"{src} not found: run --arm small with --grow-fracs including {a.grow_frac:g} first")
        ck = torch.load(src, map_location="cpu", weights_only=False)
        if ck["tokens"] != plan.grow_at_tokens or ck["n_params"] != n_small:
            raise SystemExit("the growth checkpoint was made with a different configuration")
        small.load_state_dict(ck["model"])
        small.to(dev)
        small_opt = build_optimizer(small, a.peak_lr, cuda)
        small_opt.load_state_dict(ck["opt"])
        if scaler.is_enabled() and ck.get("scaler"):
            scaler.load_state_dict(ck["scaler"])
        pre.load_state_dict(ck["loader"])
        tokens, flops, train_s, curve = ck["tokens"], ck["flops"], ck["train_seconds"], list(ck["curve"])
        before = val_loss(small, a.final_val_batches)
        model, info = G.grow_llama_depth(small, a.big_layers, mode=a.mode, new_block_scale=a.new_block_scale)
        opt = build_optimizer(model, a.peak_lr, cuda)
        carried = G.carry_optimizer_state(small_opt, small, opt, model, info, a.opt)
        after = val_loss(model, a.final_val_batches)
        stop = plan.total_tokens
        rewarm = int(a.rewarm_frac * a.small_tokens) // per_step * per_step
        sched = G.continue_schedule(WSD.from_dict(ck["sched"]), tokens, stop, rewarm_tokens=rewarm,
                                    rewarm_from=a.rewarm_from)
        growth = {**info.to_dict(), "at_tokens": tokens, "at_flops": flops, "optimizer": a.opt,
                  "optimizer_tensors_carried": carried, "val_loss_before": before, "val_loss_after": after,
                  "rewarm_tokens": rewarm, "rewarm_from": a.rewarm_from}
        print(json.dumps({"event": "grown", **growth}), flush=True)
        del small, small_opt
    n = G.n_params(model)
    assert n == (n_small if a.arm == "small" else n_big), (n, n_small, n_big)

    milestones = [budget * k / a.evals for k in range(1, a.evals + 1)]
    milestones = [m for m in milestones if m > flops + 1e-6 * budget]
    logf = (out / "log.jsonl").open("w")
    head = {"event": "start", "arm": arm_name(a), "seed": a.seed, "params": n, "params_small": n_small,
            "params_big": n_big, "budget_flops": budget, "plan": plan.to_dict(), "stop_tokens": stop,
            "tokens_per_step": per_step, "schedule": sched.to_dict(), "device": str(dev),
            "amp": str(amp_dtype).split(".")[-1] if cuda else "fp32", "start_tokens": tokens, "growth": growth}
    print(json.dumps(head), flush=True)
    logf.write(json.dumps(head) + "\n")

    def sync() -> None:
        if cuda:
            torch.cuda.synchronize()

    if cuda:
        torch.cuda.reset_peak_memory_stats()
    model.train()
    acc, acc_n, eval_s = torch.zeros((), device=dev), 0, 0.0
    phase_tokens, phase_s = 0, 0.0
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
        if scaler.is_enabled():
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
        else:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        acc, acc_n = acc + loss.detach(), acc_n + 1
        tokens += per_step
        phase_tokens += per_step
        flops += G.train_flops(n, per_step)
        due = bool(milestones) and flops >= milestones[0] - 1e-6 * budget
        if due or tokens in saves or tokens >= stop:
            sync()
            dt = time.time() - t_mark
            train_s, phase_s = train_s + dt, phase_s + dt
            if tokens in saves:
                torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.to_dict(),
                            "scaler": scaler.state_dict() if scaler.is_enabled() else None,
                            "loader": pre.state_dict(), "tokens": tokens, "flops": flops, "n_params": n,
                            "train_seconds": train_s, "curve": list(curve)}, out / ckpt_name(saves[tokens]))
            if due or tokens >= stop:
                while milestones and flops >= milestones[0] - 1e-6 * budget:
                    milestones.pop(0)
                t_ev = time.time()
                final = tokens >= stop
                rec = {"flops": flops, "budget_frac": round(flops / budget, 4), "tokens": tokens, "params": n,
                       "val_loss": val_loss(model, a.final_val_batches if final else a.val_batches),
                       "train_loss": float(acc) / max(1, acc_n), "lr": lr, "phase": sched.phase(tokens - per_step),
                       "train_seconds": round(train_s, 2), "final": final}
                sync()
                eval_s += time.time() - t_ev
                acc, acc_n = torch.zeros((), device=dev), 0
                curve.append(rec)
                print(json.dumps(rec), flush=True)
                logf.write(json.dumps(rec) + "\n")
                logf.flush()
            sync()
            t_mark = time.time()
    pre.close()
    result = {"arm": arm_name(a), "seed": a.seed, "params": n, "params_small": n_small, "params_big": n_big,
              "layers": model.config.num_hidden_layers, "tokens": tokens, "flops": flops, "budget_flops": budget,
              "val_loss": curve[-1]["val_loss"], "val_tokens": a.final_val_batches * VAL_BS * a.seq_len,
              "train_seconds": round(train_s, 1), "phase_train_seconds": round(phase_s, 1),
              "phase_tokens_per_s": round(phase_tokens / max(1e-9, phase_s)), "eval_seconds": round(eval_s, 1),
              "peak_mb": int(torch.cuda.max_memory_allocated() / 2**20) if cuda else 0, "growth": growth,
              "schedule": sched.to_dict(), "curve": curve,
              "config": {k: getattr(a, k) for k in ("d", "heads", "kv_heads", "ffn", "small_layers", "big_layers",
                                                    "seq_len", "bs", "small_tokens", "peak_lr", "warmup_frac",
                                                    "decay_frac", "evals", "val_batches", "final_val_batches")},
              "vocab": vocab, "tokenizer_sha256": man["tokenizer"]["sha256"]}
    (out / "result.json").write_text(json.dumps(result, indent=1) + "\n")
    logf.close()
    print("DONE", json.dumps({k: result[k] for k in ("arm", "seed", "params", "tokens", "flops", "val_loss",
                                                     "train_seconds", "phase_tokens_per_s", "peak_mb")}), flush=True)
    return 0


# ----------------------------------------------------------------------------- report
def load_results(out) -> list[dict]:
    return [json.loads(p.read_text()) for p in sorted(pathlib.Path(out).glob("seed*/*/result.json"))]


def summarise(results: list[dict]) -> list[dict]:
    """One entry per arm (small, big, then the grow arms): per-seed final loss, growth jump and loss curve.
    A curve is keyed by FLOPs milestone k (k / evals of the budget), so arms line up exactly."""
    arms: dict[str, dict] = {}
    for r in results:
        e = arms.setdefault(r["arm"], {"arm": r["arm"], "params": r["params"], "layers": r["layers"],
                                       "tokens": r["tokens"], "flops": r["flops"], "seeds": {}})
        evals = r["config"]["evals"]
        g = r["growth"]
        e["seeds"][r["seed"]] = {
            "val_loss": r["val_loss"], "train_seconds": r["train_seconds"], "tokens_per_s": r["phase_tokens_per_s"],
            "growth_jump": [g["val_loss_before"], g["val_loss_after"]] if g else None,
            "curve": {round(c["budget_frac"] * evals): c["val_loss"] for c in r["curve"]}, "evals": evals}
    for e in arms.values():
        runs = list(e["seeds"].values())
        e["mean_val_loss"] = sum(s["val_loss"] for s in runs) / len(runs)
        e["mean_train_seconds"] = sum(s["train_seconds"] for s in runs) / len(runs)
        for ref in ("small", "big"):                      # paired difference over the seeds both arms have
            both = [s for s in e["seeds"] if ref in arms and s in arms[ref]["seeds"]]
            e[f"vs_{ref}"] = (sum(e["seeds"][s]["val_loss"] - arms[ref]["seeds"][s]["val_loss"] for s in both) / len(both)
                              if both and e["arm"] != ref else None)
    return sorted(arms.values(), key=lambda e: (e["arm"] != "small", e["arm"] != "big", e["arm"]))


def report(a) -> int:
    results = load_results(a.out)
    if not results:
        raise SystemExit(f"no result.json under {a.out}")
    arms = summarise(results)
    seeds = sorted({r["seed"] for r in results})

    def signed(v) -> str:
        return "-" if v is None else f"{v:+.4f}"

    out = ["Final held-out loss (nats/token) at equal training FLOPs; vs small / vs big are paired by seed", "",
           "| arm | layers | params | tokens | train FLOPs | " + " | ".join(f"seed {s}" for s in seeds) +
           " | mean | vs small | vs big | train s |", "|---|---|---|---|---|" + "---|" * (len(seeds) + 4)]
    for e in arms:
        per = [f"{e['seeds'][s]['val_loss']:.4f}" if s in e["seeds"] else "-" for s in seeds]
        out.append(f"| {e['arm']} | {e['layers']} | {e['params'] / 1e6:.2f}M | {e['tokens'] / 1e6:.2f}M | "
                   f"{e['flops']:.3e} | " + " | ".join(per) + f" | {e['mean_val_loss']:.4f} | {signed(e['vs_small'])} | "
                   f"{signed(e['vs_big'])} | {e['mean_train_seconds']:.0f} |")
    for s in seeds:
        cols = [e for e in arms if s in e["seeds"]]
        evals = cols[0]["seeds"][s]["evals"]
        out += ["", f"Held-out loss vs share of the FLOPs budget, seed {s} (the last row is after the lr decay)", "",
                "| budget | " + " | ".join(e["arm"] for e in cols) + " |", "|---|" + "---|" * len(cols)]
        for k in range(1, evals + 1):
            row = [f"{e['seeds'][s]['curve'][k]:.4f}" if k in e["seeds"][s]["curve"] else "-" for e in cols]
            out.append(f"| {k / evals:.0%} | " + " | ".join(row) + " |")
    jumps = [(e["arm"], s, r["growth_jump"]) for e in arms for s, r in sorted(e["seeds"].items()) if r["growth_jump"]]
    if jumps:
        out += ["", "Held-out loss just before and just after growth", "", "| arm | seed | before | after | jump |",
                "|---|---|---|---|---|"]
        out += [f"| {arm} | {s} | {b:.4f} | {af:.4f} | {af - b:+.4f} |" for arm, s, (b, af) in jumps]
    text = "\n".join(out) + "\n"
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
    p.add_argument("--arm", choices=["small", "big", "grow"], required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--grow-frac", type=float, default=0.3, help="grow arm: share of the budget spent before growth")
    p.add_argument("--mode", choices=G.MODES, default="stack")
    p.add_argument("--new-block-scale", type=float, default=1.0, help="0 = function-preserving growth")
    p.add_argument("--opt", choices=["reset", "copy"], default="reset", help="Adam state across growth")
    p.add_argument("--rewarm-frac", type=float, default=0.01, help="re-warm tokens, as a share of --small-tokens")
    p.add_argument("--rewarm-from", type=float, default=0.1)
    p.add_argument("--device", default="cuda")
    p.add_argument("--force", action="store_true")
    add_config(p)
    p.set_defaults(fn=run)
    p = sub.add_parser("report", help="tables from every result.json under OUT")
    p.add_argument("out")
    p.set_defaults(fn=report)
    a = ap.parse_args(argv)
    return a.fn(a)


if __name__ == "__main__":
    sys.exit(main())
