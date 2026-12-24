#!/usr/bin/env python3
"""Export S1-scratch to ONNX (opset 17, IR 8, fp32 + dynamic int8) in the layout the Rust runner
(rust/obuntu-s1) loads unchanged: s1.int8.onnx, tokenizer.json, labels.json (+ actions.jsonl, export.json).

    nice -n 19 ionice -c3 /root/obuntu-models/venv/bin/python tools/training/scratch/export_s1_scratch.py \
        --model /root/obuntu-models/scratch/s1-scratch-train --out /root/obuntu-models/s1-scratch \
        --actions /root/obuntu-models/s1v2-data/actions/actions.jsonl

Inputs input_ids / attention_mask (int64, dynamic batch and length); outputs route / perception / job /
intent, already softmaxed (same names and order as export_s1.py). CPU only. The fp32 file stays in --model.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import pathlib
import shutil
import sys

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import numpy as np  # noqa: E402
import onnx  # noqa: E402
import onnxruntime as ort  # noqa: E402
import torch  # noqa: E402
from onnxruntime.quantization import QuantType, quantize_dynamic  # noqa: E402

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import fuse_int8_attention  # noqa: E402
from model import EncConfig  # noqa: E402
from train_s1_scratch import S1Scratch  # noqa: E402


class Wrapped(torch.nn.Module):
    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, input_ids, attention_mask):
        r, p, j, i = self.m(input_ids, attention_mask)
        return r.softmax(-1), p.softmax(-1), j.softmax(-1), i.softmax(-1)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=pathlib.Path, required=True)
    ap.add_argument("--out", type=pathlib.Path, required=True)
    ap.add_argument("--actions", type=pathlib.Path, default=pathlib.Path("/root/obuntu-models/s1v2-data/actions/actions.jsonl"))
    ap.add_argument("--no-fuse", action="store_true", help="skip QAttention fusion")
    a = ap.parse_args(argv)
    labels = json.loads((a.model / "labels.json").read_text())
    st = torch.load(a.model / "model.pt", map_location="cpu")
    m = S1Scratch(EncConfig(**st["config"]), len(labels["intent"]))
    m.load_state_dict(st["state"])
    m.eval()
    m.enc.set_export_mode(True)
    a.out.mkdir(parents=True, exist_ok=True)
    fp32, int8 = a.model / "s1.onnx", a.out / "s1.int8.onnx"
    ids = torch.randint(5, 1000, (2, 12))
    mask = torch.ones_like(ids)
    mask[1, 9:] = 0
    torch.onnx.export(Wrapped(m), (ids, mask), str(fp32), input_names=["input_ids", "attention_mask"],
                      output_names=["route", "perception", "job", "intent"], opset_version=17, dynamo=False,
                      dynamic_axes={"input_ids": {0: "b", 1: "t"}, "attention_mask": {0: "b", 1: "t"}})
    m.eval()   # the legacy exporter (torch 2.14) leaves the module in training mode afterwards
    mo = onnx.load(str(fp32))
    mo.ir_version = 8                      # what the system onnxruntime 1.23 + the MiniLM S1 use
    onnx.checker.check_model(mo)
    onnx.save(mo, str(fp32))
    # Exclude the 4 tiny classification output heads from int8 quantization to preserve logit precision
    head_nodes = [
        n.name for n in mo.graph.node
        if n.op_type in ("Gemm", "MatMul") and any(
            k in n.name.lower() or any(h in inp.lower() for inp in n.input for h in ("route", "perc", "job", "intent"))
            for k in ("route", "perc", "job", "intent")
        )
    ]
    quantize_dynamic(str(fp32), str(int8), weight_type=QuantType.QInt8, nodes_to_exclude=head_nodes or None)
    if not a.no_fuse:
        fuse_int8_attention.main([str(int8), str(int8)])
    mi = onnx.load(str(int8))
    if mi.ir_version != 8:
        mi.ir_version = 8
        onnx.save(mi, str(int8))
    for name in ("tokenizer.json", "labels.json"):
        shutil.copyfile(a.model / name, a.out / name)
    if a.actions.exists():
        shutil.copyfile(a.actions, a.out / "actions.jsonl")

    # parity: torch fp32 vs onnx fp32 vs onnx int8 on the dummy batch
    with torch.no_grad():
        ref = [t.numpy() for t in Wrapped(m)(ids, mask)]
    feed = {"input_ids": ids.numpy(), "attention_mask": mask.numpy()}
    diffs = {}
    for f in (fp32, int8):
        out = ort.InferenceSession(str(f), providers=["CPUExecutionProvider"]).run(None, feed)
        diffs[f.name] = round(max(float(np.abs(o - r).max()) for o, r in zip(out, ref)), 5)
    res = {"ir_version": onnx.load(str(int8)).ir_version, "opset": [o.version for o in mi.opset_import if o.domain == ""],
           "max_abs_prob_diff_vs_torch": diffs,
           "files": {p.name: {"bytes": p.stat().st_size, "sha256": hashlib.sha256(p.read_bytes()).hexdigest()}
                     for p in (fp32, int8, a.out / "tokenizer.json", a.out / "labels.json")}}
    (a.out / "export.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
