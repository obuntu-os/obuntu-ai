#!/usr/bin/env python3
"""Pretrain the from-scratch 135M S2 planner from pre-tokenised shards, across chained sessions.

Used by `tools/kaggle/s2_scratch_train.py` when OBUNTU_S2_SHARDS points at a manifest.json written by
shard_corpus.py; it can also run alone (`python s2_sharded_pretrain.py MANIFEST OUT_DIR`, or under torchrun
for DDP). It replaces the streamed 30M-token pretrain with: memmap shards -> rank-disjoint random windows
(token_loader.py), a Warmup-Stable-Decay schedule defined by planned total tokens (wsd.py), and atomic
checkpoints every N minutes and before the session budget runs out (resume.py).

Session chaining. Run 1 starts from scratch, stops when OBUNTU_SESSION_BUDGET_MIN minus the reserve is used,
saves `ckpt.pt` in OUT_DIR and exits 0 ("paused"). Run 2 mounts run 1's output (OBUNTU_S2_RESUME_DIR, or the same
OUT_DIR) and continues from the exact token and data position. Raise OBUNTU_S2_TOTAL_TOKENS on the resume to
extend the run: legal while the checkpoint is still in the stable phase of the old plan. When tokens_seen reaches
the total the run writes `hf-pretrained/` (HF Llama + tokenizer) and `pretrain_metrics.json`.

Environment (defaults in brackets): OBUNTU_S2_TOTAL_TOKENS [2.7e9], OBUNTU_S2_PEAK_LR [6e-4],
OBUNTU_S2_WARMUP_TOKENS [1% of total], OBUNTU_S2_DECAY_FRAC [0.1], OBUNTU_S2_DECAY [sqrt|linear],
OBUNTU_S2_SEQ_LEN [512], OBUNTU_S2_BS [16 * GPUs, global micro-batch], OBUNTU_S2_ACCUM [8], OBUNTU_S2_SEED [0],
OBUNTU_S2_WEIGHTS [JSON {source: weight}, default the corpus mix], OBUNTU_S2_HOLDOUT_SHARDS [0],
OBUNTU_S2_CKPT_MIN [20], OBUNTU_S2_RESUME_DIR, OBUNTU_SESSION_BUDGET_MIN, OBUNTU_SESSION_RESERVE_MIN [10].
"""
from __future__ import annotations

import json
import os
import pathlib
import sys
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import token_loader as TL  # noqa: E402
import resume as R  # noqa: E402
from wsd import WSD  # noqa: E402

SPECIALS = ["<|pad|>", "<|bos|>", "<|eos|>", "<|unk|>", "<|system|>", "<|user|>", "<|assistant|>"]


def hyperparams(env=os.environ, n_gpus: int = 1) -> dict:
    total = int(float(env.get("OBUNTU_S2_TOTAL_TOKENS", "2.7e9")))
    return {
        "total_tokens": total,
        "peak_lr": float(env.get("OBUNTU_S2_PEAK_LR", "6e-4")),
        "warmup_tokens": int(float(env.get("OBUNTU_S2_WARMUP_TOKENS", total * 0.01))),
        "decay_frac": float(env.get("OBUNTU_S2_DECAY_FRAC", "0.1")),
        "decay": env.get("OBUNTU_S2_DECAY", "sqrt"),
        "seq_len": int(env.get("OBUNTU_S2_SEQ_LEN", "512")),
        "bs": int(env.get("OBUNTU_S2_BS", str(16 * max(1, n_gpus)))),
        "accum": int(env.get("OBUNTU_S2_ACCUM", "8")),
        "seed": int(env.get("OBUNTU_S2_SEED", "0")),
        "weights": json.loads(env["OBUNTU_S2_WEIGHTS"]) if env.get("OBUNTU_S2_WEIGHTS") else None,
        "holdout": int(env.get("OBUNTU_S2_HOLDOUT_SHARDS", "0")),
        "ckpt_min": float(env.get("OBUNTU_S2_CKPT_MIN", "20")),
        "resume_dir": env.get("OBUNTU_S2_RESUME_DIR") or None,
    }


def build_model(vocab: int, eos_id: int, small: bool = False):
    """The same 135M Llama as s2_scratch_train.py (`small` = tiny CPU smoke config)."""
    from transformers import LlamaConfig, LlamaForCausalLM
    dims = dict(hidden_size=64, intermediate_size=128, num_hidden_layers=2, num_attention_heads=4,
                num_key_value_heads=2) if small else dict(hidden_size=768, intermediate_size=2048,
                                                          num_hidden_layers=16, num_attention_heads=12,
                                                          num_key_value_heads=4)
    cfg = LlamaConfig(vocab_size=vocab, max_position_embeddings=2048, rms_norm_eps=1e-5, rope_theta=10000.0,
                      tie_word_embeddings=True, bos_token_id=1, eos_token_id=eos_id, pad_token_id=0, **dims)
    return LlamaForCausalLM(cfg)


def run(manifest, out_dir, *, env=os.environ, small: bool = False, device=None, max_steps: int | None = None) -> int:
    import torch
    import torch.nn.functional as F
    import torch.distributed as dist

    manifest, out_dir = pathlib.Path(manifest), pathlib.Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    distributed = dist.is_available() and dist.is_initialized()
    rank = dist.get_rank() if distributed else 0
    world = dist.get_world_size() if distributed else 1
    cuda = torch.cuda.is_available() and (device is None or str(device).startswith("cuda"))
    n_gpus = torch.cuda.device_count() if cuda else 0
    dev = torch.device(device) if device else (
        torch.device("cuda", int(env.get("LOCAL_RANK", rank % max(1, n_gpus)))) if cuda else torch.device("cpu"))
    use_bf16 = cuda and torch.cuda.get_device_capability(dev)[0] >= 8      # real bf16 cores only; T4/P100: fp16 + scaler
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    hp = hyperparams(env, n_gpus)
    log = (lambda *a: print(*a, flush=True)) if rank == 0 else (lambda *a: None)

    man = json.loads(manifest.read_text())
    vocab, eos_id = int(man["tokenizer"]["vocab_size"]), int(man["tokenizer"]["eos_id"])
    sched = WSD(hp["peak_lr"], hp["total_tokens"], hp["warmup_tokens"], hp["decay_frac"], hp["decay"])
    per_proc_bs = hp["bs"] // world if distributed else hp["bs"]
    tokens_per_step = hp["bs"] * hp["accum"] * hp["seq_len"]
    loader = TL.TokenLoader(manifest, hp["seq_len"], per_proc_bs, rank=rank, world_size=world, seed=hp["seed"],
                            weights=hp["weights"], holdout_last=hp["holdout"])
    pre = TL.PrefetchLoader(loader, depth=4, pin_memory=cuda)

    torch.manual_seed(hp["seed"])
    model = build_model(vocab, eos_id, small).to(dev)
    n_params = sum(p.numel() for p in model.parameters())
    decay_p = [p for p in model.parameters() if p.dim() >= 2]
    other_p = [p for p in model.parameters() if p.dim() < 2]
    opt = torch.optim.AdamW([{"params": decay_p, "weight_decay": 0.05}, {"params": other_p, "weight_decay": 0.0}],
                            lr=hp["peak_lr"], betas=(0.9, 0.95), fused=cuda)
    scaler = torch.amp.GradScaler("cuda", enabled=(cuda and not use_bf16))

    # ---- resume: newest checkpoint among the previous session's output and this one's
    ckpt = R.Checkpointer(out_dir, every_min=hp["ckpt_min"])
    cands = [ckpt] + ([R.Checkpointer(hp["resume_dir"])] if hp["resume_dir"] and
                      pathlib.Path(hp["resume_dir"]).resolve() != out_dir.resolve() else [])
    states = [s for s in (c.load() for c in cands) if s is not None]
    tokens_seen = step = 0
    if states:
        state = max(states, key=lambda s: s["tokens_seen"])
        problems = WSD.from_dict(state["sched"]).problems_resuming(sched, state["tokens_seen"])
        if problems:
            raise SystemExit("cannot resume with this schedule:\n  " + "\n  ".join(problems))
        tokens_seen, step = R.apply_state(state, model, opt, scaler, pre)
        log(f"resumed at {tokens_seen:,} tokens (step {step}); plan {hp['total_tokens']:,} tokens, "
            f"decay starts at {sched.decay_start:,}")
    else:
        log(f"fresh run: {n_params / 1e6:.1f}M params, plan {hp['total_tokens']:,} tokens "
            f"({hp['total_tokens'] / n_params:.1f} tokens/param), {tokens_per_step:,} tokens/step")

    net = model
    if distributed:
        net = torch.nn.parallel.DistributedDataParallel(model, device_ids=[dev.index] if cuda else None)
    elif n_gpus > 1:
        net = torch.nn.DataParallel(model)

    def sync_flag(flag: bool) -> bool:        # rank 0 decides; every rank must agree on save/stop
        if not distributed:
            return flag
        t = torch.tensor([int(flag)], device=dev)
        dist.broadcast(t, 0)
        return bool(t.item())

    def save() -> None:
        ls = loader_states()
        if rank == 0:
            ckpt.save(R.make_state(model, opt, scaler, sched, ls, tokens_seen, step, {"n_params": n_params}))
            log(f"checkpoint at {tokens_seen:,} tokens, step {step}")

    def loader_states():
        mine = pre.state_dict()
        if not distributed:
            return [mine]
        out = [None] * world
        dist.all_gather_object(out, mine)
        return out

    def val_loss(n_batches: int = 20) -> float | None:
        if not hp["holdout"] or rank != 0:
            return None
        vl = TL.TokenLoader(manifest, hp["seq_len"], per_proc_bs, seed=1, split="val", holdout_last=hp["holdout"])
        model.eval()
        tot = 0.0
        with torch.no_grad():
            for _ in range(n_batches):
                x = torch.from_numpy(vl.next_batch()).to(dev)
                with torch.amp.autocast(device_type=dev.type, dtype=amp_dtype, enabled=cuda):
                    lg = model(input_ids=x[:, :-1]).logits
                tot += float(F.cross_entropy(lg.float().reshape(-1, vocab), x[:, 1:].reshape(-1)))
        model.train()
        return tot / n_batches

    clock = R.SessionClock()
    t0, acc, acc_n, paused = time.time(), 0.0, 0, False
    model.train()
    ran = 0
    while tokens_seen < sched.total_tokens:
        lr = sched.lr_at(tokens_seen)
        for g in opt.param_groups:
            g["lr"] = lr
        opt.zero_grad(set_to_none=True)
        loss_sum = 0.0
        for micro in range(hp["accum"]):
            x = pre.next().to(dev, non_blocking=True)
            sync = distributed and micro < hp["accum"] - 1
            ctx = net.no_sync() if sync else torch.enable_grad()
            with ctx:
                with torch.amp.autocast(device_type=dev.type, dtype=amp_dtype, enabled=cuda):
                    logits = net(input_ids=x[:, :-1]).logits
                loss = F.cross_entropy(logits.float().reshape(-1, vocab), x[:, 1:].reshape(-1))
                (scaler.scale(loss / hp["accum"]) if scaler.is_enabled() else loss / hp["accum"]).backward()
            loss_sum += float(loss.detach())
        if scaler.is_enabled():
            scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        if scaler.is_enabled():
            scaler.step(opt)
            scaler.update()
        else:
            opt.step()
        tokens_seen += tokens_per_step
        step += 1
        ran += 1
        acc, acc_n = acc + loss_sum / hp["accum"], acc_n + 1
        if step % 50 == 0:
            log(json.dumps({"step": step, "tokens": tokens_seen, "phase": sched.phase(tokens_seen), "lr": round(lr, 7),
                            "loss": round(acc / acc_n, 4), "min": round((time.time() - t0) / 60.0, 1),
                            "tok_per_s": round(ran * tokens_per_step / max(1e-9, time.time() - t0))}))
            acc, acc_n = 0.0, 0
        stop = sync_flag(clock.should_stop())
        if sync_flag(ckpt.due()) or stop:
            v = val_loss()
            if v is not None:
                log(json.dumps({"step": step, "tokens": tokens_seen, "val_loss": round(v, 4)}))
            save()
        if stop:
            paused = tokens_seen < sched.total_tokens
            break
        if max_steps is not None and ran >= max_steps:
            save()
            paused = True
            break

    if paused:
        log(f"PAUSED at {tokens_seen:,}/{sched.total_tokens:,} tokens; resume with the same command and this output dir")
        pre.close()
        return 0
    save()
    if rank == 0:
        model.eval().cpu()
        hf_dir = out_dir / "hf-pretrained"
        model.save_pretrained(hf_dir)
        tok_file = man["tokenizer"].get("file")
        if tok_file:
            from transformers import PreTrainedTokenizerFast
            PreTrainedTokenizerFast(tokenizer_file=str(manifest.parent / tok_file), bos_token="<|bos|>",
                                    eos_token="<|eos|>", pad_token="<|pad|>", unk_token="<|unk|>").save_pretrained(hf_dir)
        meta = {"name": "obuntu-s2-scratch-pretrain", "params": n_params, "pretrain_tokens": tokens_seen,
                "tokens_per_param": round(tokens_seen / n_params, 2), "steps": step, "schedule": sched.to_dict(),
                "tokenizer_sha256": man["tokenizer"]["sha256"], "source_mix": man["totals"]["mix"],
                "val_loss": val_loss()}
        (out_dir / "pretrain_metrics.json").write_text(json.dumps(meta, indent=2) + "\n")
        log("PRETRAIN DONE:", json.dumps(meta))
    pre.close()
    return 0


def main(argv=None) -> int:
    a = list(sys.argv[1:] if argv is None else argv)
    if len(a) != 2:
        raise SystemExit(__doc__)
    import torch
    import torch.distributed as dist
    if "RANK" in os.environ and "WORLD_SIZE" in os.environ and not dist.is_initialized():
        dist.init_process_group("nccl" if torch.cuda.is_available() else "gloo")
        if torch.cuda.is_available():
            torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", 0)))
    return run(a[0], a[1])


if __name__ == "__main__":
    sys.exit(main())
