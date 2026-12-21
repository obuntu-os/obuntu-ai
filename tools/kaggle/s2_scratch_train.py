#!/usr/bin/env python3
"""100% From-Scratch MIT Obuntu S2 JSON Task Planner (`obuntu-s2-scratch`).

Zero third-party pretrained weights. Builds a standard HF `LlamaForCausalLM`
(~135M parameters, 16-layer GQA SwiGLU RoPE, 16,384-token custom English+JSON
BPE tokenizer) so `llama.cpp/convert_hf_to_gguf.py` exports it directly to
industry-standard `obuntu-s2-scratch-Q4_K_M.gguf` (~85 MB, runs fast on any CPU).

Stage 1 (Pretraining from random init):
  - `HuggingFaceFW/fineweb-edu` (ODC-By 1.0) + permissive JSON/tool-use sequences
Stage 2 (Structured Obuntu Planner SFT):
  - Permissive tool-calling & multi-step planning corpora (`ToolACE` Apache-2.0,
    `Glaive Function Calling v2` Apache-2.0, plus Obuntu JSON plan templates).
"""
from __future__ import annotations

import datetime
import json
import math
import os
import pathlib
import random
import subprocess
import sys
import time
from typing import Any, Iterable, Iterator, Mapping, Sequence

import numpy as np

# --------------------------------------------------------------------------------------------
# Multi-GPU: DistributedDataParallel launched by this script itself.
#
#   * >1 visible GPU and no LOCAL_RANK in the environment: the script re-executes itself under
#     `python -m torch.distributed.run --standalone --nproc_per_node=N`, one process per GPU.
#   * otherwise (1 GPU, CPU, or already a torchrun worker): single process / existing launcher.
#   * OBUNTU_NO_DDP=1 forces single-process training on cuda:0.
#
# `OBUNTU_S2_BS` stays the GLOBAL batch (default 16 per GPU). Each rank trains on
# OBUNTU_S2_BS // world_size blocks, so on 2 x T4 the default is 2 x 16 = 32 blocks per optimiser
# step: the same per-GPU batch and the same effective batch as the old DataParallel run.
# --------------------------------------------------------------------------------------------
GPU_BLOCKS_LIMIT_BYTES = 300 * 1024 * 1024  # keep the packed training blocks on the GPU up to this size


def dist_env(env: Mapping[str, str] | None = None) -> tuple[int, int, int]:
    """(rank, local_rank, world_size) from the torch.distributed launcher environment."""
    e = os.environ if env is None else env
    return int(e.get("RANK", "0")), int(e.get("LOCAL_RANK", "0")), int(e.get("WORLD_SIZE", "1"))


def should_relaunch(n_gpus: int, env: Mapping[str, str] | None = None) -> bool:
    """True when this process should re-exec itself under torch.distributed.run."""
    e = os.environ if env is None else env
    return n_gpus > 1 and "LOCAL_RANK" not in e and e.get("OBUNTU_NO_DDP", "") != "1"


def ddp_launch_command(python: str, script: str, n_gpus: int, argv: Sequence[str] = ()) -> list[str]:
    return [python, "-m", "torch.distributed.run", "--standalone", f"--nproc_per_node={n_gpus}", script, *argv]


def per_rank_batch(global_bs: int, world: int) -> int:
    """Per-rank micro-batch for a requested global batch (never below 1)."""
    return max(1, int(global_bs) // max(1, int(world)))


def rank_epoch_indices(n_items: int, per_rank_bs: int, rank: int, world: int, epoch: int, seed: int = 0) -> np.ndarray:
    """Item indices this rank trains on during `epoch`, as consecutive per-step chunks of `per_rank_bs`.

    All ranks derive the same epoch permutation from (seed, epoch) and take disjoint columns of each
    global batch, so ranks never see the same item in one step and every rank gets the same number of
    steps (DDP needs that). Leftover items (n_items % global_bs) are dropped for the epoch. If the
    dataset is smaller than one global batch, items are drawn with replacement instead.
    """
    global_bs = per_rank_bs * world
    rs = np.random.RandomState((int(seed) + int(epoch)) % (2**32))
    if n_items < global_bs:
        return rs.randint(0, max(1, n_items), size=global_bs).reshape(1, world, per_rank_bs)[:, rank, :].reshape(-1)
    steps = n_items // global_bs
    perm = rs.permutation(n_items)[: steps * global_bs]
    return perm.reshape(steps, world, per_rank_bs)[:, rank, :].reshape(-1)


def steps_per_epoch(n_items: int, per_rank_bs: int, world: int) -> int:
    return max(1, n_items // (per_rank_bs * world))


def pack_encoded(chunks: Iterable[Sequence[Sequence[int]]], eos_id: int, seq_len: int, cap_tokens: int) -> np.ndarray:
    """Concatenate encoded documents (each followed by EOS) into fixed-length int32 blocks.

    Same packing as the old per-document loop: stop after the document that reaches `cap_tokens`,
    then drop the ragged tail so the result is (n_blocks, seq_len).
    """
    pieces: list[np.ndarray] = []
    total = 0
    for chunk in chunks:
        for ids in chunk:
            pieces.append(np.asarray(ids, dtype=np.int32))
            pieces.append(np.asarray([eos_id], dtype=np.int32))
            total += len(ids) + 1
            if total >= cap_tokens:
                break
        if total >= cap_tokens:
            break
    flat = np.concatenate(pieces) if pieces else np.empty((0,), dtype=np.int32)
    n_blk = flat.shape[0] // seq_len
    return flat[: n_blk * seq_len].reshape(n_blk, seq_len)


def encode_in_batches(tokenizer: Any, texts: Sequence[str], chunk: int = 1000) -> Iterator[list[list[int]]]:
    """Batched (Rust-parallel) tokenisation, lazily so packing can stop at the token cap."""
    for i in range(0, len(texts), chunk):
        enc = tokenizer(list(texts[i : i + chunk]), add_special_tokens=False, return_attention_mask=False)
        yield enc["input_ids"]


def blocks_fit_on_gpu(*arrays: Any, limit_bytes: int = GPU_BLOCKS_LIMIT_BYTES) -> bool:
    return sum(int(a.nbytes if hasattr(a, "nbytes") else a.numel() * a.element_size()) for a in arrays) <= limit_bytes


def _script_path() -> str | None:
    f = globals().get("__file__")
    return os.path.abspath(f) if f else None


def maybe_relaunch_ddp(torch: Any) -> int | None:
    """Re-exec under torch.distributed.run when several GPUs are visible. Returns its exit code, or None."""
    n_gpus = torch.cuda.device_count() if torch.cuda.is_available() else 0
    if not should_relaunch(n_gpus):
        return None
    script = _script_path()
    if script is None:
        print("Cannot locate the script file for a DDP relaunch; training on one GPU.", flush=True)
        return None
    env = dict(os.environ)
    env.setdefault("OMP_NUM_THREADS", str(max(1, (os.cpu_count() or 2) // n_gpus)))
    cmd = ddp_launch_command(sys.executable, script, n_gpus, sys.argv[1:])
    print(f"Launching DDP on {n_gpus} GPUs: {' '.join(cmd)}", flush=True)
    return subprocess.call(cmd, env=env)


def force_expanded_gqa() -> bool:
    """Make transformers' SDPA path expand K/V (repeat_kv) instead of passing enable_gqa=True."""
    try:
        import transformers.integrations.sdpa_attention as sdpa_mod
    except ImportError:
        return False
    if not hasattr(sdpa_mod, "use_gqa_in_sdpa"):
        return False  # older transformers always expand K/V
    sdpa_mod.use_gqa_in_sdpa = lambda *args, **kwargs: False
    return True


def sdpa_self_test(torch: Any, model: Any, device: Any, amp_dtype: Any) -> str:
    """D5: one forward under the memory-efficient SDPA backend only (T4/sm_75 has no flash kernel).

    If the kernel is not eligible with enable_gqa on this torch/GPU, expand K/V instead of silently
    running the O(T^2)-memory math attention. Returns a short status string for the log.
    """
    if device.type != "cuda":
        return "skipped (cpu)"
    try:
        from torch.nn.attention import SDPBackend, sdpa_kernel
    except ImportError:
        return "skipped (torch has no sdpa_kernel)"

    vocab = int(model.config.vocab_size)

    def probe() -> None:
        x = torch.randint(0, vocab, (1, 128), device=device)
        with torch.no_grad(), sdpa_kernel([SDPBackend.EFFICIENT_ATTENTION]):
            with torch.amp.autocast(device_type="cuda", dtype=amp_dtype):
                model(input_ids=x, use_cache=False)
        torch.cuda.synchronize(device)

    was_training = model.training
    model.eval()
    try:
        try:
            probe()
            return "memory-efficient SDPA ok (enable_gqa)"
        except RuntimeError as exc:
            first = str(exc).splitlines()[0][:160]
        patched = force_expanded_gqa()
        try:
            probe()
            return f"memory-efficient SDPA ok with expanded K/V (enable_gqa unsupported: {first})"
        except RuntimeError as exc2:
            return (
                f"WARNING: memory-efficient SDPA not usable (patched={patched}): {str(exc2).splitlines()[0][:160]}; "
                "attention may fall back to the math kernel"
            )
    finally:
        model.train(was_training)


def make_block_feeder(torch: Any, blocks: np.ndarray, device: Any, per_rank_bs: int, rank: int, world: int, seed: int, resident: bool):
    """Return get(step0) -> (per_rank_bs, seq_len) int64 token blocks on `device` for this rank.

    Resident: the whole int32 block table lives on the GPU (<= ~300 MB) and batches are gathered there.
    Otherwise: the table is pinned and gathered into rotating pinned staging buffers, so the host->device
    copy is genuinely asynchronous (copies from pageable memory are synchronous even with non_blocking).
    """
    cuda = device.type == "cuda"
    table = torch.from_numpy(blocks)
    on_gpu = bool(resident and cuda)
    if on_gpu:
        table = table.to(device)
    elif cuda:
        table = table.pin_memory()
    spe = steps_per_epoch(blocks.shape[0], per_rank_bs, world)
    state: dict[str, Any] = {"epoch": -1, "idx": None}
    staging = [torch.empty((per_rank_bs, blocks.shape[1]), dtype=table.dtype).pin_memory() for _ in range(2)] if (cuda and not on_gpu) else []
    events: list[Any] = [None, None]

    def get(step0: int):
        epoch, pos = divmod(step0, spe)
        if state["epoch"] != epoch:
            idx = torch.from_numpy(rank_epoch_indices(blocks.shape[0], per_rank_bs, rank, world, epoch, seed)).long()
            state["epoch"], state["idx"] = epoch, (idx.to(device) if on_gpu else idx)
        sl = state["idx"][pos * per_rank_bs : (pos + 1) * per_rank_bs]
        if on_gpu or not cuda:
            return table[sl].long()
        k = step0 % 2
        if events[k] is not None:
            events[k].synchronize()  # previous async copy out of this staging buffer is finished
        torch.index_select(table, 0, sl, out=staging[k])
        x = staging[k].to(device, non_blocking=True)
        ev = torch.cuda.Event()
        ev.record()
        events[k] = ev
        return x.long()

    return get


def build_corpus(out_dir: pathlib.Path, seq_len: int) -> tuple[Any, np.ndarray, np.ndarray]:
    """Stream + tokenise the corpora (single process). Returns (hf_tok, pretrain_blocks, sft_blocks)."""
    from datasets import load_dataset
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
    from transformers import PreTrainedTokenizerFast

    n_pretrain_docs = int(os.environ.get("OBUNTU_S2_PRETRAIN_DOCS", "45000"))
    n_tool_rows = int(os.environ.get("OBUNTU_S2_TOOL_ROWS", "20000"))

    print(f"Streaming FineWeb-Edu ({n_pretrain_docs} docs) + ToolACE ({n_tool_rows} rows)...", flush=True)
    fw_texts: list[str] = []
    ds_fw = load_dataset("HuggingFaceFW/fineweb-edu", "sample-10BT", split="train", streaming=True)
    for row in ds_fw:
        t = str(row.get("text") or "").strip()
        if len(t) >= 200:
            fw_texts.append(t[:4000])
        if len(fw_texts) >= n_pretrain_docs:
            break

    sft_texts: list[str] = []
    try:
        ds_tool = load_dataset("Team-ACE/ToolACE", split="train", streaming=True)
        for row in ds_tool:
            sys_p = str(row.get("system") or "").strip()
            convs = row.get("conversations") or []
            if not convs:
                continue
            parts = [f"<|system|>\n{sys_p[:1000]}"]
            for turn in convs:
                role = str(turn.get("from") or turn.get("role") or "user")
                val = str(turn.get("value") or turn.get("content") or "").strip()
                parts.append(f"<|{role}|>\n{val[:1200]}")
            sft_texts.append("\n".join(parts) + "<|eos|>")
            if len(sft_texts) >= n_tool_rows:
                break
    except Exception as exc:  # noqa: BLE001
        print(f"ToolACE skipped: {exc}", flush=True)

    # Synthetic Obuntu JSON planner trajectories (MIT, zero private data)
    rng = random.Random(42)
    apps = ["Firefox", "Files", "Terminal", "Settings", "Calculator", "LibreOffice Writer", "System Monitor"]
    actions = ["open_app", "focus_window", "click", "type_text", "hotkey", "ask_confirm", "done"]
    for _ in range(4000):
        app = rng.choice(apps)
        ask = rng.random() < 0.2
        plan = {
            "goal": f"Open {app} and perform desktop action",
            "ask_before_acting": ask,
            "steps": [
                {"action": "open_app", "target": app},
                {"action": rng.choice(actions[:5]), "target": f"{app} toolbar"},
                {"action": "done"},
            ],
        }
        sft_texts.append(
            f"<|system|>\nYou are Obuntu S2 Planner. Output valid JSON plan only.\n"
            f"<|user|>\n{plan['goal']}\n<|assistant|>\n{json.dumps(plan)}<|eos|>"
        )

    print(f"Loaded pretrain_docs={len(fw_texts)}, sft_rows={len(sft_texts)}", flush=True)

    # 1. Train 100% from-scratch 16,384-token ByteLevel BPE tokenizer
    tok = Tokenizer(models.BPE(unk_token="<|unk|>"))
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    specials = ["<|pad|>", "<|bos|>", "<|eos|>", "<|unk|>", "<|system|>", "<|user|>", "<|assistant|>"]
    trainer = trainers.BpeTrainer(vocab_size=16384, min_frequency=2, special_tokens=specials)
    tok.train_from_iterator(fw_texts[:15000] + sft_texts[:8000], trainer=trainer)
    hf_tok = PreTrainedTokenizerFast(
        tokenizer_object=tok,
        bos_token="<|bos|>", eos_token="<|eos|>", pad_token="<|pad|>", unk_token="<|unk|>",
    )

    # Batched tokenisation (Rust-parallel encode_batch) instead of one Python call per document.
    t_tok = time.time()
    eos_id = hf_tok.eos_token_id
    pt_blocks = pack_encoded(encode_in_batches(hf_tok, fw_texts), eos_id, seq_len, cap_tokens=30_000_000)
    sft_blocks = pack_encoded(encode_in_batches(hf_tok, sft_texts), eos_id, seq_len, cap_tokens=10_000_000)
    print(f"Tokenised in {time.time() - t_tok:.1f}s", flush=True)
    return hf_tok, pt_blocks, sft_blocks


def _sharded_pretrain(manifest: str, out_dir: pathlib.Path) -> int:
    """Opt-in (OBUNTU_S2_SHARDS=<manifest.json>): pre-tokenised shards + WSD + resumable sessions.

    Pretrains only; the streamed pipeline in main() is untouched and runs when the env var is unset.
    See tools/training/scratch/s2_sharded_pretrain.py. The scratch modules are found via
    OBUNTU_S2_SCRATCH_DIR, this repo checkout, or next to the manifest (copy them into the shard dataset).
    """
    here, mdir = pathlib.Path(__file__).resolve().parent, pathlib.Path(manifest).resolve().parent
    for d in (os.environ.get("OBUNTU_S2_SCRATCH_DIR"), here.parent / "training" / "scratch", mdir):
        if d and (pathlib.Path(d) / "s2_sharded_pretrain.py").exists():
            sys.path.insert(0, str(d))
            break
    else:
        raise SystemExit("s2_sharded_pretrain.py not found; set OBUNTU_S2_SCRATCH_DIR")
    import s2_sharded_pretrain
    return s2_sharded_pretrain.run(manifest, out_dir)


def main() -> int:
    rank, local_rank, world = dist_env()
    if "LOCAL_RANK" not in os.environ and os.environ.get("OBUNTU_SKIP_PIP", "") != "1":
        # Only the launching process installs packages; DDP workers inherit the environment.
        subprocess.run(
            [sys.executable, "-m", "pip", "install", "-q", "transformers>=4.46", "datasets>=2.18,<4.0", "tokenizers>=0.20"],
            check=True,
        )
    import torch
    if os.environ.get("OBUNTU_S2_SHARDS"):
        # Opt-in sharded pretrain (tools/training/scratch/s2_sharded_pretrain.py) manages its own launch.
        work_ = pathlib.Path(os.environ.get("KAGGLE_WORKING", "/kaggle/working"))
        (work_ / "obuntu-s2-scratch").mkdir(parents=True, exist_ok=True)
        return _sharded_pretrain(os.environ["OBUNTU_S2_SHARDS"], work_ / "obuntu-s2-scratch")
    rc = maybe_relaunch_ddp(torch)
    if rc is not None:
        return rc
    from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast

    def log(*args: Any) -> None:
        if rank == 0:
            print(*args, flush=True)

    cuda = torch.cuda.is_available()
    ddp = world > 1
    dist = None
    if ddp:
        import torch.distributed as dist  # noqa: F811
        if cuda:
            torch.cuda.set_device(local_rank)
        device = torch.device(f"cuda:{local_rank}" if cuda else "cpu")
        kwargs: dict[str, Any] = {"backend": "nccl" if cuda else "gloo", "timeout": datetime.timedelta(hours=3)}
        if cuda:
            kwargs["device_id"] = device
        try:
            dist.init_process_group(**kwargs)
        except TypeError:  # torch without device_id
            kwargs.pop("device_id", None)
            dist.init_process_group(**kwargs)
    else:
        device = torch.device("cuda" if cuda else "cpu")

    def barrier() -> None:
        if ddp:
            if cuda:
                dist.barrier(device_ids=[local_rank])
            else:
                dist.barrier()

    work = pathlib.Path(os.environ.get("KAGGLE_WORKING", "/kaggle/working"))
    out_dir = work / "obuntu-s2-scratch"
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = out_dir / "_ddp_cache"

    n_gpus = world if ddp else (1 if cuda else 0)
    use_bf16 = cuda and torch.cuda.get_device_capability(device)[0] >= 8  # real bf16 tensor cores only (sm_80+); T4/P100 emulate it -> fp16 + GradScaler
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    gpu_name = torch.cuda.get_device_name(device) if cuda else "cpu"
    log(f"Device: {gpu_name} (n_gpus={n_gpus}, world_size={world}) | AMP={amp_dtype}")

    seq_len = int(os.environ.get("OBUNTU_S2_SEQ_LEN", "512"))
    bs = int(os.environ.get("OBUNTU_S2_BS", str(16 * max(1, n_gpus))))  # GLOBAL batch, split across ranks
    pretrain_steps = int(os.environ.get("OBUNTU_S2_PRETRAIN_STEPS", "3500"))
    sft_steps = int(os.environ.get("OBUNTU_S2_SFT_STEPS", "1200"))
    n_layers = int(os.environ.get("OBUNTU_S2_LAYERS", "16"))
    rank_bs = per_rank_batch(bs, world)
    global_bs = rank_bs * world
    log(f"Batch: {rank_bs} blocks/rank x {world} rank(s) = {global_bs} blocks ({global_bs * seq_len} tokens) per optimiser step")

    # Rank 0 streams + tokenises once and shares the result through a cache dir, so DDP ranks do not
    # each hit the HF Hub or train different BPE tokenizers.
    if rank == 0:
        hf_tok, pt_np, sft_np = build_corpus(out_dir, seq_len)
        if ddp:
            cache_dir.mkdir(parents=True, exist_ok=True)
            hf_tok.save_pretrained(cache_dir / "tok")
            np.save(cache_dir / "pt_blocks.npy", pt_np)
            np.save(cache_dir / "sft_blocks.npy", sft_np)
    barrier()
    if rank != 0:
        hf_tok = PreTrainedTokenizerFast.from_pretrained(str(cache_dir / "tok"))
        pt_np = np.load(cache_dir / "pt_blocks.npy")
        sft_np = np.load(cache_dir / "sft_blocks.npy")
    if pt_np.shape[0] == 0 or sft_np.shape[0] == 0:
        raise RuntimeError(f"No packed blocks produced (pretrain={pt_np.shape}, sft={sft_np.shape})")
    log(f"Packed blocks: pretrain={tuple(pt_np.shape)}, sft={tuple(sft_np.shape)}")
    resident = cuda and blocks_fit_on_gpu(pt_np, sft_np)
    log(f"Training blocks: {'GPU-resident' if resident else 'pinned host memory' if cuda else 'host memory'} "
        f"({(pt_np.nbytes + sft_np.nbytes) / 1e6:.0f} MB int32)")

    # 2. Initialize 100% from-scratch ~135M LlamaForCausalLM (native GGUF compatible!)
    cfg = LlamaConfig(
        vocab_size=16384,
        hidden_size=768,
        intermediate_size=2048,
        num_hidden_layers=n_layers,
        num_attention_heads=12,
        num_key_value_heads=4,
        max_position_embeddings=2048,
        rms_norm_eps=1e-5,
        rope_theta=10000.0,
        tie_word_embeddings=True,
        bos_token_id=hf_tok.bos_token_id,
        eos_token_id=hf_tok.eos_token_id,
        pad_token_id=hf_tok.pad_token_id,
    )
    model = LlamaForCausalLM(cfg).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    log(f"Obuntu S2 100% from-scratch Llama params: {n_params / 1e6:.2f}M")
    log(f"SDPA self-test: {sdpa_self_test(torch, model, device, amp_dtype)}")

    train_model: Any = model
    if ddp:
        import inspect

        from torch.nn.parallel import DistributedDataParallel as DDP

        ddp_kwargs: dict[str, Any] = {}
        if "forward_sync_buffers" in inspect.signature(DDP.__init__).parameters:
            ddp_kwargs["forward_sync_buffers"] = False  # rotary buffers are identical on every rank
        else:
            ddp_kwargs["broadcast_buffers"] = False
        train_model = DDP(
            model,
            device_ids=[local_rank] if cuda else None,
            output_device=local_rank if cuda else None,
            bucket_cap_mb=50,
            gradient_as_bucket_view=True,
            **ddp_kwargs,
        )
        if cuda and amp_dtype == torch.float16:
            from torch.distributed.algorithms.ddp_comm_hooks import default_hooks

            train_model.register_comm_hook(None, default_hooks.fp16_compress_hook)

    scaler = torch.amp.GradScaler("cuda", enabled=(cuda and not use_bf16))
    t0 = time.time()

    def train_stage(name: str, blocks: np.ndarray, steps: int, lr: float, seed: int) -> None:
        opt_kwargs: dict[str, Any] = {"fused": True} if cuda else {}
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.05, betas=(0.9, 0.95), **opt_kwargs)
        warmup = max(50, int(steps * 0.06))
        train_model.train()
        next_x = make_block_feeder(torch, blocks, device, rank_bs, rank, world, seed, resident)
        acc = torch.zeros((), device=device)
        n_acc = 0
        t_win = time.time()
        for st in range(1, steps + 1):
            cur_lr = lr * st / warmup if st < warmup else lr * (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * (st - warmup) / max(1, steps - warmup))))
            for pg in opt.param_groups:
                pg["lr"] = cur_lr
            x = next_x(st - 1)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=cuda):
                out = train_model(input_ids=x, labels=x)
                loss = out.loss.mean()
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
            acc += loss.detach().float()  # stays on the GPU: no per-step host sync
            n_acc += 1
            if st % 250 == 0 or st == steps:
                if ddp:
                    dist.all_reduce(acc)  # every rank reaches this at the same step
                    acc /= world
                mean_loss = float(acc) / n_acc  # the only sync, once per log window
                now = time.time()
                log(json.dumps({
                    "stage": name, "step": st, "of": steps, "loss": round(mean_loss, 4),
                    "tok_s": round(n_acc * global_bs * seq_len / max(1e-6, now - t_win)),
                    "min": round((now - t0) / 60.0, 1),
                }))
                acc.zero_()
                n_acc = 0
                t_win = now

    train_stage("pretrain", pt_np, pretrain_steps, lr=6e-4, seed=1)
    train_stage("sft", sft_np, sft_steps, lr=2e-4, seed=2)
    barrier()  # all ranks finished training before rank 0 exports

    if rank == 0:
        raw_mod = train_model.module if hasattr(train_model, "module") else train_model  # unwrap DDP
        raw_mod.eval().cpu()
        hf_dir = out_dir / "hf"
        raw_mod.save_pretrained(hf_dir)
        hf_tok.save_pretrained(hf_dir)
        meta = {
            "name": "obuntu-s2-scratch",
            "from_scratch": True,
            "license": "MIT",
            "params": n_params,
            "vocab_size": 16384,
            "pretrain_tokens": int(pt_np.size),
            "sft_tokens": int(sft_np.size),
            "gpus": world,
            "global_batch_blocks": global_bs,
            "train_minutes": round((time.time() - t0) / 60.0, 1),
        }
        (out_dir / "metrics.json").write_text(json.dumps(meta, indent=2) + "\n")
        print("DONE:", json.dumps(meta, indent=2), flush=True)
    barrier()
    if ddp:
        if rank == 0:
            import shutil

            shutil.rmtree(cache_dir, ignore_errors=True)
        dist.destroy_process_group()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
