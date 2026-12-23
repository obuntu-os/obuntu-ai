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
OBUNTU_S2_CKPT_MIN [20], OBUNTU_S2_RESUME_DIR, OBUNTU_SESSION_BUDGET_MIN, OBUNTU_SESSION_RESERVE_MIN [10],
OBUNTU_S2_LAYERS [16], OBUNTU_S2_PAUSE_AT_TOKENS (checkpoint and exit 0 when this many tokens are reached).

Model growth (grow.py). Resuming with OBUNTU_S2_LAYERS larger than the checkpoint's depth grows the model at that
point and continues: OBUNTU_S2_GROW_MODE [stack|interleave|random], OBUNTU_S2_GROW_NEW_SCALE [1.0; 0 = the grown
model starts function-identical], OBUNTU_S2_GROW_OPT [reset|copy] (Adam state), OBUNTU_S2_GROW_REWARM_TOKENS
[= warmup] and OBUNTU_S2_GROW_REWARM_FROM [0.1] (lr re-warm after growth). The checkpoint must be in the stable
phase and OBUNTU_S2_TOTAL_TOKENS is the total of the whole run, before and after growth (`grow.py plan` gives the
equal-compute split; OBUNTU_S2_PAUSE_AT_TOKENS stops the small model exactly at the growth point). Training FLOPs
(6 * params * tokens per phase) are logged and saved with every checkpoint.

Engram n-gram memory (engram.py). OBUNTU_S2_ENGRAM_TABLE_MULT [0 = off] adds hashed 2/3-gram tables with that many
times the dense model's parameters: OBUNTU_S2_ENGRAM_LAYERS [1 and depth // 2] (blocks whose input gets the memory),
OBUNTU_S2_ENGRAM_LR_MULT [5] (table lr / schedule lr), OBUNTU_S2_FFN_MULTIPLE [0 = 32 from 512 wide] (round
the narrowed FFN down to a multiple of this; 256 is the shape that ships), OBUNTU_S2_ENGRAM_HOST_TABLE [0; 1 keeps the table in host
RAM]. The FFN is narrowed until backbone + Engram projections have no more parameters than the plain model, so the
run costs the same FLOPs per token; `params` and `train_flops` count those, the table is reported separately. One
process on one GPU only (set CUDA_VISIBLE_DEVICES), not with model growth. A resumed run takes its Engram settings
from the checkpoint. The result is `hf-backbone/` + `engram.pt`: the backbone alone is not the trained model, and
neither the SFT stage nor the GGUF export reads the memory yet.
"""
from __future__ import annotations

import json
import os
import pathlib
import sys
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import grow as G  # noqa: E402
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
        "layers": int(env["OBUNTU_S2_LAYERS"]) if env.get("OBUNTU_S2_LAYERS") else None,
        "pause_at": int(float(env["OBUNTU_S2_PAUSE_AT_TOKENS"])) if env.get("OBUNTU_S2_PAUSE_AT_TOKENS") else None,
        "grow_mode": env.get("OBUNTU_S2_GROW_MODE", "stack"),
        "grow_new_scale": float(env.get("OBUNTU_S2_GROW_NEW_SCALE", "1.0")),
        "grow_opt": env.get("OBUNTU_S2_GROW_OPT", "reset"),
        "grow_rewarm_tokens": int(float(env["OBUNTU_S2_GROW_REWARM_TOKENS"])) if env.get("OBUNTU_S2_GROW_REWARM_TOKENS") else None,
        "grow_rewarm_from": float(env.get("OBUNTU_S2_GROW_REWARM_FROM", "0.1")),
        "engram_mult": float(env.get("OBUNTU_S2_ENGRAM_TABLE_MULT", "0")),
        "engram_layers": ([int(i) for i in env["OBUNTU_S2_ENGRAM_LAYERS"].split(",")]
                          if env.get("OBUNTU_S2_ENGRAM_LAYERS") else None),
        "engram_lr_mult": float(env.get("OBUNTU_S2_ENGRAM_LR_MULT", "5")),
        "engram_host": env.get("OBUNTU_S2_ENGRAM_HOST_TABLE", "0") not in ("", "0"),
        "ffn_multiple": int(env.get("OBUNTU_S2_FFN_MULTIPLE", "0")),
    }


def llama_config(vocab: int, eos_id: int, small: bool = False, layers: int | None = None, ffn: int | None = None):
    """Config of the 135M Llama of s2_scratch_train.py (`small` = tiny CPU smoke config; `layers` overrides the
    depth, `ffn` the SwiGLU width)."""
    from transformers import LlamaConfig
    dims = dict(hidden_size=64, intermediate_size=128, num_hidden_layers=2, num_attention_heads=4,
                num_key_value_heads=2) if small else dict(hidden_size=768, intermediate_size=2048,
                                                          num_hidden_layers=16, num_attention_heads=12,
                                                          num_key_value_heads=4)
    if layers:
        dims["num_hidden_layers"] = layers
    if ffn:
        dims["intermediate_size"] = ffn
    return LlamaConfig(vocab_size=vocab, max_position_embeddings=2048, rms_norm_eps=1e-5, rope_theta=10000.0,
                       tie_word_embeddings=True, bos_token_id=1, eos_token_id=eos_id, pad_token_id=0, **dims)


def build_model(vocab: int, eos_id: int, small: bool = False, layers: int | None = None, ffn: int | None = None):
    from transformers import LlamaForCausalLM
    return LlamaForCausalLM(llama_config(vocab, eos_id, small, layers, ffn))


def build_optimizer(model, lr: float, fused: bool, params=None):
    """AdamW with weight decay on matrices only (shared with growth_experiment.py). `params` restricts it to a
    list of parameters (an Engram model: everything but the table)."""
    import torch
    params = list(model.parameters()) if params is None else params
    decay_p = [p for p in params if p.dim() >= 2]
    other_p = [p for p in params if p.dim() < 2]
    return torch.optim.AdamW([{"params": decay_p, "weight_decay": 0.05}, {"params": other_p, "weight_decay": 0.0}],
                             lr=lr, betas=(0.9, 0.95), fused=fused)


def build_engram_model(vocab: int, eos_id: int, small: bool, layers: int, hp: dict, tokenizer_file, saved: dict | None):
    """(EngramLlama, the `engram` entry of the checkpoint's extra). A fresh run sizes the table as
    OBUNTU_S2_ENGRAM_TABLE_MULT x the plain model's parameters and narrows the FFN to pay for the projections; a
    resumed run rebuilds exactly what `saved` describes."""
    import engram as E
    if saved:
        cfg, ffn = E.EngramConfig.from_dict(saved["config"]), saved["ffn"]
        host, lr_mult = saved["host_table"], saved["lr_mult"]
    else:
        plain = llama_config(vocab, eos_id, small, layers)
        d, n_plain = plain.hidden_size, E.llama_params(vocab, plain.hidden_size, plain.intermediate_size, layers,
                                                       plain.num_attention_heads, plain.num_key_value_heads)
        tok = pathlib.Path(tokenizer_file) if tokenizer_file else None
        token_map = E.token_map_from_tokenizer(tok)[0] if tok and tok.is_file() else list(range(vocab))
        e_layers = hp["engram_layers"] or sorted({min(1, layers - 1), layers // 2})
        # 2 orders x 8 heads x head_dim values per position and layer. head_dim and the FFN are multiples of 32 so
        # llama.cpp can quantise the table and ffn_down (d // 16 = 48 and FFN 1983 at 768 wide stayed f16 at Q4_K_M).
        align = 32 if d >= 512 else 1              # not for the 64-wide CPU smoke model
        head_dim = max(1, -(-(d // 16) // align) * align)
        rows = E.rows_for_table_params(hp["engram_mult"] * n_plain, len(e_layers), 3, 8, head_dim)
        cfg = E.EngramConfig(hidden_size=d, token_map=tuple(token_map), layers=tuple(e_layers), max_ngram=3, heads=8,
                             head_dim=head_dim, rows_per_head=rows, pad_id=0, seed=hp["seed"], norm_eps=1e-5)
        # OBUNTU_S2_FFN_MULTIPLE=256 gives the shape that ships: every ffn_down a K-quant, generation as fast as plain.
        ffn_mult = int(hp["ffn_multiple"] or align)
        ffn = E.ffn_for_equal_flops(plain.intermediate_size, d, layers, cfg.dense_params(), multiple=ffn_mult)
        host, lr_mult = hp["engram_host"], hp["engram_lr_mult"]
    model = E.EngramLlama(build_model(vocab, eos_id, small, layers, ffn=ffn), cfg, host_table=host)
    return model, {"config": cfg.to_dict(), "ffn": ffn, "host_table": host, "lr_mult": lr_mult}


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

    scaler = torch.amp.GradScaler("cuda", enabled=(cuda and not use_bf16))

    # ---- resume: newest checkpoint among the previous session's output and this one's
    ckpt = R.Checkpointer(out_dir, every_min=hp["ckpt_min"])
    cands = [ckpt] + ([R.Checkpointer(hp["resume_dir"])] if hp["resume_dir"] and
                      pathlib.Path(hp["resume_dir"]).resolve() != out_dir.resolve() else [])
    states = [s for s in (c.load() for c in cands) if s is not None]
    state = max(states, key=lambda s: s["tokens_seen"]) if states else None
    saved_engram = ((state.get("extra") or {}).get("engram") if state else None)
    had_layers = (G.count_layers(state["model"], "lm." + G.LLAMA_LAYERS[0] if saved_engram else G.LLAMA_LAYERS[0])
                  if state else None)
    use_engram = bool(saved_engram) or hp["engram_mult"] > 0
    if use_engram and state and not saved_engram:
        raise SystemExit("the checkpoint has no Engram tables; OBUNTU_S2_ENGRAM_TABLE_MULT cannot add them mid-run")
    if use_engram and (distributed or n_gpus > 1):
        raise SystemExit("Engram runs in one process on one GPU: set CUDA_VISIBLE_DEVICES to a single device")

    torch.manual_seed(hp["seed"])
    tab = engram_meta = None
    if use_engram:
        import engram as E
        model, engram_meta = build_engram_model(vocab, eos_id, small, had_layers or hp["layers"] or (2 if small else 16),
                                                hp, manifest.parent / str(man["tokenizer"].get("file") or ""),
                                                saved_engram)
        model.to(dev)
        dense_params = model.dense_parameters()
        tab = E.TableAdam(model)
    else:
        model = build_model(vocab, eos_id, small, had_layers or hp["layers"]).to(dev)
        dense_params = list(model.parameters())
    opt = build_optimizer(model, hp["peak_lr"], cuda, dense_params)
    n_params = sum(p.numel() for p in dense_params)        # what a token is multiplied with; an Engram table is not
    tokens_seen = step = 0
    flops = 0.0
    if state:
        problems = WSD.from_dict(state["sched"]).problems_resuming(sched, state["tokens_seen"])
        if problems:
            raise SystemExit("cannot resume with this schedule:\n  " + "\n  ".join(problems))
        tokens_seen, step = R.apply_state(state, model, opt, scaler, pre)
        extra = state.get("extra") or {}
        flops = float(extra.get("train_flops", G.train_flops(n_params, tokens_seen)))
        if tab:
            tab.load_state_dict(saved_engram["table_opt"])
        want_layers = hp["layers"] or had_layers
        if tab and want_layers != had_layers:
            raise SystemExit("model growth is not supported with Engram tables")
        if want_layers < had_layers:
            raise SystemExit(f"the checkpoint has {had_layers} layers; OBUNTU_S2_LAYERS={want_layers} would shrink it")
        if want_layers > had_layers:                          # model growth: continue as the deeper model
            try:
                sched = G.continue_schedule(sched, tokens_seen, sched.total_tokens, rewarm_from=hp["grow_rewarm_from"],
                                            rewarm_tokens=hp["grow_rewarm_tokens"])
            except ValueError as e:
                raise SystemExit(f"cannot grow here: {e}") from None
            small_model, small_opt = model, opt
            model, info = G.grow_llama_depth(small_model, want_layers, mode=hp["grow_mode"],
                                             new_block_scale=hp["grow_new_scale"])
            opt = build_optimizer(model, hp["peak_lr"], cuda)
            carried = G.carry_optimizer_state(small_opt, small_model, opt, model, info, hp["grow_opt"])
            del small_model, small_opt
            log(f"GREW {had_layers} -> {want_layers} layers at {tokens_seen:,} tokens ({hp['grow_mode']}, new-block "
                f"scale {hp['grow_new_scale']}, optimizer {hp['grow_opt']}: {carried} tensors carried): "
                f"{info.params_before / 1e6:.1f}M -> {info.params_after / 1e6:.1f}M params; re-warm "
                f"{sched.rewarm_tokens:,} tokens")
        elif state["sched"].get("rewarm_tokens"):             # an already-grown run keeps its re-warm window
            sched = G.GrownWSD.from_dict({**sched.to_dict(), **{k: state["sched"][k] for k in
                                                                ("grow_at", "rewarm_tokens", "rewarm_from")}})
    if not tab:
        dense_params = list(model.parameters())               # growth may have replaced the model
        n_params = G.n_params(model)
    if tab:
        ea = E.account(model)
        log(f"Engram: layers {list(model.cfg.layers)}, table {ea['table_params'] / 1e6:.1f}M params "
            f"({ea['table_over_flop_params']:.2f}x the {ea['flop_params'] / 1e6:.1f}M that cost FLOPs), "
            f"{ea['lookups_per_token']} row reads/token, FFN {engram_meta['ffn']}, "
            f"table in {'host RAM' if model.host_table else 'device memory'}, table lr x{engram_meta['lr_mult']:g}")
    if state:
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
            extra = {"n_params": n_params, "train_flops": flops}
            if tab:
                extra["engram"] = {**engram_meta, "table_opt": tab.state_dict()}
            ckpt.save(R.make_state(model, opt, scaler, sched, ls, tokens_seen, step, extra))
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
    pause_at = hp["pause_at"] if hp["pause_at"] is not None and hp["pause_at"] > tokens_seen else None
    t0, acc, acc_n, paused = time.time(), 0.0, 0, False
    model.train()
    ran = 0
    while tokens_seen < sched.total_tokens:
        lr = sched.lr_at(tokens_seen)
        for g in opt.param_groups:
            g["lr"] = lr
        opt.zero_grad(set_to_none=True)
        if tab:
            tab.zero_grad()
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
        torch.nn.utils.clip_grad_norm_(dense_params, 1.0)
        if scaler.is_enabled():
            scaler.step(opt)
            if tab:
                tab.step(lr * engram_meta["lr_mult"], scaler)
            scaler.update()
        else:
            opt.step()
            if tab:
                tab.step(lr * engram_meta["lr_mult"])
        tokens_seen += tokens_per_step
        flops += G.train_flops(n_params, tokens_per_step)
        step += 1
        ran += 1
        acc, acc_n = acc + loss_sum / hp["accum"], acc_n + 1
        if step % 50 == 0:
            log(json.dumps({"step": step, "tokens": tokens_seen, "flops": flops, "phase": sched.phase(tokens_seen),
                            "lr": round(lr, 7),
                            "loss": round(acc / acc_n, 4), "min": round((time.time() - t0) / 60.0, 1),
                            "tok_per_s": round(ran * tokens_per_step / max(1e-9, time.time() - t0))}))
            acc, acc_n = 0.0, 0
        stop = sync_flag(clock.should_stop()) or (pause_at is not None and tokens_seen >= pause_at)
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
        final_val = val_loss()                 # while the model is still on the device the held-out batches go to
        model.eval().cpu()
        lm = model.lm if tab else model
        hf_dir = out_dir / ("hf-backbone" if tab else "hf-pretrained")     # the backbone alone is not the model
        lm.save_pretrained(hf_dir)
        if tab:
            torch.save({"config": engram_meta["config"], "ffn": engram_meta["ffn"],
                        "state_dict": {k: v for k, v in model.state_dict().items() if not k.startswith("lm.")}},
                       out_dir / "engram.pt")
        tok_file = man["tokenizer"].get("file")
        if tok_file:
            from transformers import PreTrainedTokenizerFast
            PreTrainedTokenizerFast(tokenizer_file=str(manifest.parent / tok_file), bos_token="<|bos|>",
                                    eos_token="<|eos|>", pad_token="<|pad|>", unk_token="<|unk|>").save_pretrained(hf_dir)
        meta = {"name": "obuntu-s2-scratch-pretrain", "params": n_params, "pretrain_tokens": tokens_seen,
                "tokens_per_param": round(tokens_seen / n_params, 2), "train_flops": flops,
                "layers": lm.config.num_hidden_layers, "steps": step, "schedule": sched.to_dict(),
                "tokenizer_sha256": man["tokenizer"]["sha256"], "source_mix": man["totals"]["mix"],
                "val_loss": final_val}
        if tab:
            meta["engram"] = {**{k: v for k, v in E.account(model).items() if k != "table_bytes"},
                              "layers": list(model.cfg.layers), "ffn": engram_meta["ffn"],
                              "lr_mult": engram_meta["lr_mult"], "host_table": model.host_table}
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
