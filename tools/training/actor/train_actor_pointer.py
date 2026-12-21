#!/usr/bin/env python3
"""Train & export obuntu-actor-pointer: 100% from-scratch MIT cross-encoder UI element selector.

Built directly on Obuntu's from-scratch MIT `obuntu-enc` encoder (`~17.5 MB` ONNX int8, `~25-40 ms`
per full screen on CPU). Scores every structured AT-SPI2 / OCR / browser DOM element against the
active goal + window context in one batched forward pass, selecting the target element without any
third-party LLM weights.

Training uses strictly decontaminated public + synthetic element-selection screens (MIT GroundCUA
train apps + Obuntu synthetic UI screens). Held-out apps (`val_public_elements.jsonl`) are strictly
excluded from training.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import pathlib
import random
import re
import shutil
import sys
import time
from typing import Any

import numpy as np

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    HAVE_TORCH = True
except Exception:  # noqa: BLE001
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]
    F = None  # type: ignore[assignment]
    HAVE_TORCH = False

HERE = pathlib.Path(__file__).resolve().parent
SCRATCH_DIR = HERE.parent / "scratch"
sys.path.insert(0, str(SCRATCH_DIR))
sys.path.insert(0, str(HERE.parents[1] / "datasets"))
sys.path.insert(0, str(HERE.parent))   # tools/training: gpu_meter
from gpu_meter import fused_adamw_kwargs  # noqa: E402

if HAVE_TORCH:
    from model import EncConfig, Encoder, mean_pool  # noqa: E402
else:
    EncConfig = Encoder = mean_pool = None  # type: ignore[assignment]

ELEM_RE = re.compile(r"^\s*\[([a-zA-Z]+\d+)\]\s+(.+?)\s*$")
GOAL_RE = re.compile(r"^GOAL:\s*(.+)$", re.MULTILINE)
WIN_RE = re.compile(r"^ACTIVE WINDOW:\s*(.+)$", re.MULTILINE)


def parse_element_screen(user_text: str) -> tuple[str, list[tuple[str, str]]]:
    """Parse an Obuntu Pilot element-list prompt into (goal_context, [(elem_id, elem_desc), ...])."""
    gm = GOAL_RE.search(user_text)
    wm = WIN_RE.search(user_text)
    goal = gm.group(1).strip() if gm else ""
    win = wm.group(1).strip() if wm else ""
    ctx = f"{goal} | window: {win}" if win and win.lower() != "none" else goal
    elems: list[tuple[str, str]] = []
    for line in user_text.splitlines():
        m = ELEM_RE.match(line)
        if m:
            elems.append((m.group(1), m.group(2).strip()))
    return ctx, elems


def extract_click_target(row: dict[str, Any]) -> str | None:
    """Return the gold element_id if this row is a click-on-element sample, else None."""
    if row.get("gold_elem"):
        return str(row["gold_elem"])
    ans = row.get("answer")
    if not ans:
        return None
    try:
        d = json.loads(ans) if isinstance(ans, str) else ans
    except Exception:
        return None
    if isinstance(d, dict) and d.get("action") == "click" and d.get("element_id"):
        return str(d["element_id"])
    return None


def load_screens(paths: list[pathlib.Path], *, exclude_srcs: set[str] | None = None) -> list[dict[str, Any]]:
    """Load deduplicated click-element screens with (ctx, elems, gold_idx, src)."""
    screens: list[dict[str, Any]] = []
    seen: set[tuple[str, str, int]] = set()
    for path in paths:
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                r = json.loads(line)
                if r.get("image"):
                    continue
                src = str(r.get("src", ""))
                if exclude_srcs and any(src == ex or src.startswith(ex + "/") for ex in exclude_srcs):
                    continue
                gold_id = extract_click_target(r)
                if not gold_id:
                    continue
                ctx, elems = parse_element_screen(str(r.get("user", "")))
                if not ctx or len(elems) < 2:
                    continue
                ids = [e[0] for e in elems]
                if gold_id not in ids:
                    continue
                gold_idx = ids.index(gold_id)
                key = (ctx, elems[gold_idx][1], len(elems))
                if key in seen:
                    continue
                seen.add(key)
                screens.append({"ctx": ctx, "elems": elems, "gold_idx": gold_idx, "gold_id": gold_id, "src": src})
    return screens


if HAVE_TORCH:
    class ActorPointer(nn.Module):
        """Cross-encoder UI element scorer on top of from-scratch obuntu-enc."""

        def __init__(self, cfg: EncConfig):
            super().__init__()
            self.enc = Encoder(cfg)
            self.drop = nn.Dropout(0.1)
            self.score = nn.Linear(cfg.d, 1)

        def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
            z = self.drop(mean_pool(self.enc(input_ids, attention_mask), attention_mask))
            return self.score(z).squeeze(-1)


def hf_tokenizer(path: pathlib.Path):
    from transformers import PreTrainedTokenizerFast
    return PreTrainedTokenizerFast(
        tokenizer_file=str(path),
        pad_token="[PAD]",
        unk_token="[UNK]",
        cls_token="[CLS]",
        sep_token="[SEP]",
        mask_token="[MASK]",
    )


def encode_screen(tok, ctx: str, elems: list[tuple[str, str]], max_len: int):
    a = [ctx] * len(elems)
    b = [desc for _, desc in elems]
    enc = tok(a, b, padding=True, truncation=True, max_length=max_len, return_tensors="pt")
    return enc["input_ids"], enc["attention_mask"]


def evaluate_torch(model, screens: list[dict[str, Any]], tok, max_len: int, device) -> dict[str, Any]:
    model.eval()
    ok = top3 = 0
    with torch.no_grad():
        for sc in screens:
            ids, mask = encode_screen(tok, sc["ctx"], sc["elems"], max_len)
            scores = model(ids.to(device), mask.to(device)).float().cpu()
            pred = int(scores.argmax())
            ok += int(pred == sc["gold_idx"])
            k = min(3, scores.numel())
            top3 += int(sc["gold_idx"] in scores.topk(k).indices.tolist())
    n = max(1, len(screens))
    return {"n": len(screens), "accuracy": round(ok / n, 4), "top3_accuracy": round(top3 / n, 4)}


def export_onnx(
    model: ActorPointer,
    tokenizer_path: pathlib.Path,
    out_dir: pathlib.Path,
    max_len: int,
    eval_screens: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    import onnx
    import onnxruntime as ort
    from onnxruntime.quantization import QuantType, quantize_dynamic

    out_dir.mkdir(parents=True, exist_ok=True)
    m = model.cpu().eval()
    m.enc.set_export_mode(True)

    fp32 = out_dir / "obuntu-actor-pointer-fp32.onnx"
    int8 = out_dir / "obuntu-actor-pointer.int8.onnx"
    ids = torch.randint(5, 1000, (4, 24))
    mask = torch.ones_like(ids)
    mask[3, 18:] = 0

    torch.onnx.export(
        m,
        (ids, mask),
        str(fp32),
        input_names=["input_ids", "attention_mask"],
        output_names=["scores"],
        opset_version=17,
        dynamo=False,
        dynamic_axes={"input_ids": {0: "k", 1: "t"}, "attention_mask": {0: "k", 1: "t"}, "scores": {0: "k"}},
    )
    m.eval()
    mo = onnx.load(str(fp32))
    mo.ir_version = 8
    onnx.checker.check_model(mo)
    onnx.save(mo, str(fp32))

    head_nodes = [
        n.name for n in mo.graph.node
        if n.op_type in ("Gemm", "MatMul") and ("score" in n.name.lower() or any("score" in i.lower() for i in n.input))
    ]
    quantize_dynamic(str(fp32), str(int8), weight_type=QuantType.QInt8, nodes_to_exclude=head_nodes or None)
    mi = onnx.load(str(int8))
    if mi.ir_version != 8:
        mi.ir_version = 8
        onnx.save(mi, str(int8))

    shutil.copyfile(tokenizer_path, out_dir / "tokenizer.json")
    fp32.unlink()

    meta: dict[str, Any] = {
        "name": "obuntu-actor-pointer",
        "license": "MIT",
        "from_scratch": True,
        "max_len": max_len,
        "ir_version": 8,
        "files": {
            p.name: {"bytes": p.stat().st_size, "sha256": hashlib.sha256(p.read_bytes()).hexdigest()}
            for p in (int8, out_dir / "tokenizer.json")
        },
    }

    if eval_screens:
        tok = hf_tokenizer(out_dir / "tokenizer.json")
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 4
        sess = ort.InferenceSession(str(int8), sess_options=opts, providers=["CPUExecutionProvider"])
        ok = top3 = 0
        lat_ms: list[float] = []
        for sc in eval_screens:
            s_ids, s_mask = encode_screen(tok, sc["ctx"], sc["elems"], max_len)
            feed = {"input_ids": s_ids.numpy(), "attention_mask": s_mask.numpy()}
            t0 = time.monotonic()
            scores = sess.run(None, feed)[0]
            lat_ms.append((time.monotonic() - t0) * 1000.0)
            pred = int(np.argmax(scores))
            ok += int(pred == sc["gold_idx"])
            k = min(3, scores.shape[0])
            top3 += int(sc["gold_idx"] in np.argsort(-scores)[:k].tolist())
        lat_ms.sort()
        n = max(1, len(eval_screens))
        meta["onnx_int8_eval"] = {
            "n": len(eval_screens),
            "accuracy": round(ok / n, 4),
            "top3_accuracy": round(top3 / n, 4),
            "p50_ms_cpu": round(lat_ms[len(lat_ms) // 2], 1),
            "p95_ms_cpu": round(lat_ms[int(len(lat_ms) * 0.95)], 1),
        }

    (out_dir / "export.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--train", type=pathlib.Path, action="append", required=True, help="Train JSONL(s)")
    ap.add_argument("--val", type=pathlib.Path, required=True, help="Held-out val_public_elements.jsonl")
    ap.add_argument("--enc", type=pathlib.Path, required=True, help="From-scratch obuntu-enc.pt")
    ap.add_argument("--tokenizer", type=pathlib.Path, required=True, help="From-scratch tokenizer.json")
    ap.add_argument("--out", type=pathlib.Path, required=True, help="Output directory")
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--lr", type=float, default=1.5e-4)
    ap.add_argument("--head-mult", type=float, default=5.0)
    ap.add_argument("--max-len", type=int, default=64)
    ap.add_argument("--max-cands", type=int, default=48, help="Max candidate elements per screen during training")
    ap.add_argument("--accum", type=int, default=8)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--export-onnx", action="store_true", help="Export ONNX int8 + benchmark CPU latency")
    a = ap.parse_args(argv)

    torch.manual_seed(a.seed)
    rng = random.Random(a.seed)
    device = torch.device("cuda" if (a.device == "cuda" and torch.cuda.is_available()) else "cpu")

    val_screens = load_screens([a.val])
    val_srcs = {sc["src"] for sc in val_screens if sc["src"]}
    train_screens = load_screens(a.train, exclude_srcs=val_srcs)
    print(json.dumps({"train_screens": len(train_screens), "val_screens": len(val_screens), "excluded_val_srcs": len(val_srcs)}), flush=True)
    if not train_screens:
        raise SystemExit("No training element screens found")

    st = torch.load(a.enc, map_location="cpu", weights_only=False)
    cfg = EncConfig(**st["config"])
    model = ActorPointer(cfg).to(device)
    model.enc.load_state_dict(st["encoder"])
    tok = hf_tokenizer(a.tokenizer)

    opt = torch.optim.AdamW([
        {"params": list(model.enc.parameters()), "lr": a.lr},
        {"params": list(model.score.parameters()), "lr": a.lr * a.head_mult},
    ], weight_decay=0.01, **fused_adamw_kwargs(model.parameters()))
    total_steps = max(1, (a.epochs * len(train_screens)) // a.accum)
    warmup = max(20, int(total_steps * 0.08))

    def lr_fn(step: int) -> float:
        if step < warmup:
            return (step + 1) / warmup
        prog = (step - warmup) / max(1, total_steps - warmup)
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_fn)
    use_bf16 = device.type == "cuda" and torch.cuda.get_device_capability(device)[0] >= 8  # real bf16 tensor cores only (sm_80+); T4/P100 emulate it -> fp16 + GradScaler
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16

    t0 = time.time()
    best_acc = -1.0
    best_state = None
    log: list[dict[str, Any]] = []

    for ep in range(1, a.epochs + 1):
        model.train()
        rng.shuffle(train_screens)
        tot_loss = torch.zeros((), dtype=torch.float64, device=device)   # GPU-side; read once per epoch
        opt.zero_grad(set_to_none=True)
        for i, sc in enumerate(train_screens, 1):
            elems = sc["elems"]
            gold_idx = sc["gold_idx"]
            if len(elems) > a.max_cands:
                gold_item = elems[gold_idx]
                others = [e for j, e in enumerate(elems) if j != gold_idx]
                picked = rng.sample(others, a.max_cands - 1)
                elems = [gold_item] + picked
                rng.shuffle(elems)
                gold_idx = elems.index(gold_item)
            ids, mask = encode_screen(tok, sc["ctx"], elems, a.max_len)
            if device.type == "cuda":    # pinned host tensors -> truly async copies
                ids, mask = ids.pin_memory(), mask.pin_memory()
            ids, mask = ids.to(device, non_blocking=True), mask.to(device, non_blocking=True)
            target = torch.tensor([gold_idx], dtype=torch.long, device=device)
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
                scores = model(ids, mask).unsqueeze(0)
                loss = F.cross_entropy(scores.float(), target, label_smoothing=0.02) / a.accum
            loss.backward()
            tot_loss += loss.detach().double() * a.accum
            if i % a.accum == 0 or i == len(train_screens):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)

        val = evaluate_torch(model, val_screens, tok, a.max_len, device)
        row = {"epoch": ep, "loss": round(float(tot_loss) / len(train_screens), 4), **val}
        log.append(row)
        print(json.dumps(row), flush=True)
        if val["accuracy"] >= best_acc:
            best_acc = val["accuracy"]
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    a.out.mkdir(parents=True, exist_ok=True)
    torch.save({"state": model.state_dict(), "config": cfg.to_dict()}, a.out / "model.pt")
    shutil.copyfile(a.tokenizer, a.out / "tokenizer.json")
    metrics = {
        "train_screens": len(train_screens),
        "val_screens": len(val_screens),
        "best_val_accuracy": best_acc,
        "train_seconds": round(time.time() - t0, 1),
        "epochs": log,
    }
    (a.out / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    if a.export_onnx:
        exp = export_onnx(model, a.tokenizer, a.out / "export", a.max_len, eval_screens=val_screens)
        print("ONNX EXPORT:", json.dumps(exp, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    sys.path.append(str(pathlib.Path(__file__).resolve().parents[2]))
    try:
        import heavy_guard
        heavy_guard.reexec()
    except ImportError:
        pass
    sys.exit(main())
