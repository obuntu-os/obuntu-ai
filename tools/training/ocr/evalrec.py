#!/usr/bin/env python3
"""Score text recognisers on held-out crops (crops.py shards). CER = edit distance / reference length.

    evalrec.py --crops DIR --engine ppocr --model en_rec.onnx --dict en_dict.txt [--limit N]
    evalrec.py --crops DIR --engine tesseract
    evalrec.py --crops DIR --engine obuntu --model obuntu-ocr-rec-v1.onnx
Reports CER (case-sensitive and case-insensitive), exact-word accuracy and CPU ms/crop (batch 1).
Per-crop predictions go to --dump so engines can be compared on the same subset.
"""
from __future__ import annotations

import argparse
import glob
import json
import pickle
import subprocess
import sys
import tempfile
import time

import numpy as np


def edit(a: str, b: str) -> int:
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[-1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def load(dirp: str, limit: int = 0):
    rows = []
    for f in sorted(glob.glob(dirp + "/*.pkl")):
        rows += pickle.load(open(f, "rb"))
        if limit and len(rows) >= limit:
            break
    return rows[:limit] if limit else rows


def ctc_greedy(logits: np.ndarray, chars: list[str]) -> str:
    """logits (T, C), class 0 = blank, class i -> chars[i-1]."""
    idx = logits.argmax(-1)
    out, prev = [], 0
    for i in idx:
        if i != prev and i != 0:
            out.append(chars[i - 1] if i - 1 < len(chars) else "")
        prev = i
    return "".join(out)


class PPOcr:
    def __init__(self, model: str, dict_path: str, height: int = 48):
        import onnxruntime as ort
        so = ort.SessionOptions()
        so.intra_op_num_threads = 1
        self.s = ort.InferenceSession(model, so, providers=["CPUExecutionProvider"])
        self.chars = open(dict_path, encoding="utf8").read().split("\n")[:-1] + [" "]
        self.h = height

    def __call__(self, a: np.ndarray) -> str:
        from PIL import Image
        w = max(8, round(a.shape[1] * self.h / a.shape[0]))
        im = np.asarray(Image.fromarray(a).resize((w, self.h), Image.BICUBIC), dtype=np.float32)
        x = (im / 255.0 - 0.5) / 0.5
        x = np.repeat(x[None, None], 3, axis=1)
        return ctc_greedy(self.s.run(None, {"x": x})[0][0], self.chars)


class Tesseract:
    def __call__(self, a: np.ndarray) -> str:
        from PIL import Image
        with tempfile.NamedTemporaryFile(suffix=".png") as f:
            Image.fromarray(a).resize((a.shape[1] * 2, a.shape[0] * 2), Image.BICUBIC).save(f.name)
            r = subprocess.run(["tesseract", f.name, "-", "--psm", "7", "-l", "eng"], capture_output=True, text=True)
        return r.stdout.strip()


class ObuntuRec:
    """Obuntu's own reader, loaded straight from the runtime module so the eval scores exactly what ships."""

    def __init__(self, model: str):
        import importlib.util
        import pathlib
        import sys
        tools_dir = str(pathlib.Path(__file__).resolve().parents[2])
        if tools_dir not in sys.path:
            sys.path.insert(0, tools_dir)
        import obuntu_paths as _paths
        lib_dir = _paths.obuntu_lib_dir()
        for p in (str(lib_dir), str(lib_dir / "computer")):
            if p not in sys.path:
                sys.path.insert(0, p)
        src = lib_dir / "computer/screen_ocr.py"
        spec = importlib.util.spec_from_file_location("screen_ocr_rt", src)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        self.r = mod.Reader(pathlib.Path(model))

    def __call__(self, a: np.ndarray) -> str:
        return self.r.read_array(a)[0]


def make(engine: str, model: str, dict_path: str):
    if engine == "ppocr":
        return PPOcr(model, dict_path)
    if engine == "tesseract":
        return Tesseract()
    return ObuntuRec(model)


def score(rows, preds):
    e = e_i = n = n_i = w = 0
    for (_, ref, _), p in zip(rows, preds):
        e += edit(p, ref); n += len(ref)
        e_i += edit(p.lower(), ref.lower()); n_i += len(ref)
        w += p.lower() == ref.lower()
    return {"cer": round(e / max(1, n), 4), "cer_ci": round(e_i / max(1, n_i), 4), "word_acc_ci": round(w / len(rows), 4)}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--crops", required=True)
    ap.add_argument("--engine", choices=("ppocr", "tesseract", "obuntu"), required=True)
    ap.add_argument("--model", default="")
    ap.add_argument("--dict", default="")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--dump", default="")
    ap.add_argument("--items", default="", help="write per-crop hits for paired McNemar / bootstrap")
    a = ap.parse_args(argv)
    rows = load(a.crops, a.limit)
    eng = make(a.engine, a.model, a.dict)
    eng(rows[0][0])
    t0 = time.perf_counter()
    preds = [eng(r[0]) for r in rows]
    ms = (time.perf_counter() - t0) * 1000 / len(rows)
    res = {"engine": a.engine, "crops": len(rows), "ms_per_crop": round(ms, 2), **score(rows, preds)}
    if a.dump:
        json.dump(preds, open(a.dump, "w"))
    if a.items:
        items = [{"i": i, "key": rows[i][2], "hit": int(preds[i].lower() == rows[i][1].lower()),
                  "ref": rows[i][1], "pred": preds[i]} for i in range(len(rows))]
        json.dump({"engine": a.engine, "crops": len(rows), "items": items, **score(rows, preds)}, open(a.items, "w"))
    print(json.dumps(res))
    return 0


if __name__ == "__main__":
    sys.exit(main())
