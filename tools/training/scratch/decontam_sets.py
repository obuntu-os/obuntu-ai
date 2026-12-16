#!/usr/bin/env python3
"""Write the S1 held-out set to an EVAL_ONLY folder and the S1-scratch training texts to jsonl, so
tools/datasets/decontam.py can check them (and filter the fine-tune set). CPU only.

    /root/obuntu-models/venv/bin/python tools/training/scratch/decontam_sets.py \
        --data /root/obuntu-models/s1v2-data --heldout /root/obuntu-models/s1-heldout \
        --work /root/obuntu-models/scratch/decontam

--heldout (gets an EVAL_ONLY marker):  s1_test.jsonl (scored), s1_dev.jsonl (epoch selection only),
                                        everyday.jsonl (the hand-written phrasings)
--work:  s1_train.jsonl (fine-tune rows, as train_s1.load_examples builds them),
         pretrain_domain.jsonl (the Obuntu-domain lines that went into MLM pretraining).
Then:
  python3 tools/datasets/decontam.py check  --train WORK/s1_train.jsonl --eval HELDOUT
  python3 tools/datasets/decontam.py filter --train WORK/s1_train.jsonl --eval HELDOUT --out WORK/s1_train.clean.jsonl
train_s1_scratch.py --clean WORK/s1_train.clean.jsonl trains only on the kept texts.
No public benchmark (SLURP, MASSIVE, HWU64, CLINC150) is used anywhere in obuntu-enc or S1-scratch.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import shutil
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import train_s1 as T  # noqa: E402


def dump(rows, path: pathlib.Path) -> None:
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=pathlib.Path, default=pathlib.Path("/root/obuntu-models/s1v2-data"))
    ap.add_argument("--heldout", type=pathlib.Path, default=pathlib.Path("/root/obuntu-models/s1-heldout"))
    ap.add_argument("--work", type=pathlib.Path, default=pathlib.Path("/root/obuntu-models/scratch/decontam"))
    ap.add_argument("--domain", type=pathlib.Path, default=pathlib.Path("/root/obuntu-models/scratch/corpus/domain.txt"))
    a = ap.parse_args(argv)
    ex, _, _ = T.load_examples(a.data)
    a.heldout.mkdir(parents=True, exist_ok=True)
    (a.heldout / "EVAL_ONLY").write_text("Evaluation data: never train on anything in this folder (tools/datasets/decontam.py).\n")
    keep = ("text", "route", "perception", "job", "intent", "argv", "safety")
    dump([{k: r[k] for k in keep} for r in ex["test"]], a.heldout / "s1_test.jsonl")
    dump([{k: r[k] for k in keep} for r in ex["dev"]], a.heldout / "s1_dev.jsonl")
    shutil.copyfile(HERE / "everyday.jsonl", a.heldout / "everyday.jsonl")
    a.work.mkdir(parents=True, exist_ok=True)
    dump([{k: r[k] for k in keep} for r in ex["train"]], a.work / "s1_train.jsonl")
    if a.domain.exists():
        dump([{"text": ln} for ln in a.domain.read_text(encoding="utf-8").splitlines() if ln.strip()],
             a.work / "pretrain_domain.jsonl")
    print(json.dumps({"test": len(ex["test"]), "dev": len(ex["dev"]), "train": len(ex["train"])}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
