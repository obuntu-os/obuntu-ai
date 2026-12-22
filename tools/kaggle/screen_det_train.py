#!/usr/bin/env python3
"""Kaggle runner: train CPU-fast screen detector variants side by side, one per GPU.

Needs two private datasets attached:
  data: pack_screen_dataset.py's output (train.jsonl, dev.jsonl, imgs.tar or the unpacked imgs/)
  code: detect.py, decontam.py, screen_boxes.py, grounding_public.py, gpu_meter.py and teacher.pt (the shipped model)
Each variant is warm-started and distilled from the teacher, and picks its checkpoint on dev.jsonl. Output:
/kaggle/working/<variant>/{best,last}.pt and train.log. Held-out scoring happens locally, never here.
"""
from __future__ import annotations

import json
import os
import pathlib
import shutil
import subprocess
import sys
import tarfile
import time

INPUT, WORK = pathlib.Path("/kaggle/input"), pathlib.Path("/kaggle/working")
# Round 1 trained shared-relu-n96 and -n64 from the teacher (210 min, lr 1e-3). With an init.pt in the code dataset
# (round 1's n96), round 2 carries on from it at a lower rate, with and without one more head layer.
ROUND1 = {"shared-relu-n96": ["--act", "relu", "--head", "shared", "--neck", "96"],
          "shared-relu-n64": ["--act", "relu", "--head", "shared", "--neck", "64"]}
ROUND2 = {"shared-relu-n96-r2": ["--act", "relu", "--head", "shared"], "shared2-relu-n96-r2": ["--act", "relu", "--head", "shared2"]}


def find(name: str) -> pathlib.Path:
    hits = sorted(INPUT.rglob(name))
    if not hits:
        raise SystemExit(f"{name} not found under {INPUT}")
    return hits[0]


def prepare(tmp: pathlib.Path) -> tuple[pathlib.Path, pathlib.Path]:
    """Lay code out as the repository does and put the pictures where the rows point. Returns (detect.py, data dir)."""
    for d, names in {"training/screen": ["detect.py"], "training": ["gpu_meter.py"],
                     "datasets": ["decontam.py", "screen_boxes.py", "grounding_public.py"]}.items():
        (tmp / "tools" / d).mkdir(parents=True, exist_ok=True)
        for n in names:
            shutil.copy(find(n), tmp / "tools" / d / n)
    data = tmp / "data"
    data.mkdir(exist_ok=True)
    for n in ("train.jsonl", "dev.jsonl"):
        shutil.copy(find(n), data / n)
    tar = next(iter(sorted(p for p in INPUT.rglob("imgs.tar") if p.is_file())), None)
    if tar:
        with tarfile.open(tar) as t:
            t.extractall(data, filter="data")
    else:
        first = json.loads((data / "train.jsonl").open().readline())["image"]
        (data / "imgs").symlink_to(find(pathlib.Path(first).name).parent)
    return tmp / "tools/training/screen/detect.py", data


def main() -> int:
    import torch
    gpus = torch.cuda.device_count()
    print({"gpus": [torch.cuda.get_device_name(i) for i in range(gpus)], "cpus": os.cpu_count()}, flush=True)
    if not gpus:
        raise SystemExit("no GPU")
    detect, data = prepare(pathlib.Path("/tmp/det"))
    teacher, procs = find("teacher.pt"), []
    init = next(iter(sorted(INPUT.rglob("init.pt"))), None)
    variants, minutes, lr = (ROUND2, "160", "6e-4") if init else (ROUND1, "210", "1e-3")
    for i, (name, flags) in enumerate(list(variants.items())[:gpus]):
        out = WORK / name
        out.mkdir(parents=True, exist_ok=True)
        cmd = [sys.executable, str(detect), "train", "--data", "train.jsonl", "--val", "dev.jsonl", "--out", str(out),
               "--distill", str(teacher), "--minutes", minutes, "--steps", "60000", "--eval-every", "2500", "--batch", "10",
               "--lr", lr, "--workers", str(max(1, (os.cpu_count() or 4) // gpus)), *flags, *(["--init", str(init)] if init else [])]
        procs.append((name, out / "train.log", subprocess.Popen(
            cmd, cwd=data, env={**os.environ, "CUDA_VISIBLE_DEVICES": str(i), "OMP_NUM_THREADS": "1"},
            stdout=open(out / "train.log", "w"), stderr=subprocess.STDOUT)))
    while any(p.poll() is None for _, _, p in procs):
        time.sleep(120)
        for name, log, _ in procs:
            print(name, (log.read_text().splitlines() or [""])[-1][:300], flush=True)
    for name, log, p in procs:
        print(f"== {name} rc={p.returncode}\n" + "\n".join(log.read_text().splitlines()[-15:]), flush=True)
    return max(abs(p.returncode) for _, _, p in procs)


if __name__ == "__main__":
    raise SystemExit(main())
