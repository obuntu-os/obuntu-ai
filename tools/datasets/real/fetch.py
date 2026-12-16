#!/usr/bin/env python3
"""Download the real (human-written) intent datasets used for S1 v3, with a sha256 manifest and licences.

    python3 tools/datasets/real/fetch.py [--out /root/obuntu-models/real-data]

Only datasets whose licence allows commercial use of trained weights are fetched (checked on the
official pages, 2026-12-15). Text only. Data never goes into git.

  SLURP text    CC BY 4.0   (audio on Zenodo is CC BY-NC 4.0: NOT downloaded, eval-only if ever used)
  MASSIVE 1.1   CC BY 4.0   (en-US file only is kept; it is the SLURP text, localised)
  HWU64         CC BY 4.0   (NLU-Evaluation-Data; SLURP's text was built on it; KFold_1 test = eval only)
  CLINC150      CC BY 3.0   (includes out-of-scope queries)
  SNIPS 2017-06 CC0 1.0     (repo licence; the authors ask for a citation of Coucke et al. 2018)

Excluded on purpose: Fluent Speech Commands (non-commercial), BNC (restricted), xLAM (NC/research).
Rule: benchmark/eval data is never trained on. Test splits are kept for evaluation only (the HWU64
KFold_1 test folder gets an EVAL_ONLY marker; SLURP/MASSIVE/CLINC test rows are split out by
map_intents.py into an eval folder with an EVAL_ONLY marker).
Writes OUT/manifest.json: per file url, bytes, sha256, licence, attribution.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import pathlib
import sys
import tarfile
import time
import urllib.request

GH = "https://raw.githubusercontent.com"
HWU_KFOLD1_TEST = (f"{GH}/xliuhw/NLU-Evaluation-Data/master/CrossValidation/autoGeneFromRealAnno/"
                   "autoGene_2018_03_22-13_01_25_169/CrossValidation/KFold_1/testset/csv/{f}.csv")
HWU_INTENTS = ("alarm_query alarm_remove alarm_set audio_volume_down audio_volume_mute audio_volume_up calendar_query "
               "calendar_remove calendar_set cooking_recipe datetime_convert datetime_query email_addcontact email_query "
               "email_querycontact email_sendemail general_affirm general_commandstop general_confirm general_dontcare "
               "general_explain general_joke general_negate general_praise general_quirky general_repeat iot_cleaning "
               "iot_coffee iot_hue_lightchange iot_hue_lightdim iot_hue_lightoff iot_hue_lighton iot_hue_lightup "
               "iot_wemo_off iot_wemo_on lists_createoradd lists_query lists_remove music_likeness music_query "
               "music_settings news_query play_audiobook play_game play_music play_podcasts play_radio qa_currency "
               "qa_definition qa_factoid qa_maths qa_stock recommendation_events recommendation_locations "
               "recommendation_movies social_post social_query takeaway_order takeaway_query transport_query "
               "transport_taxi transport_ticket transport_traffic weather_query").split()
EVAL_ONLY_DIRS = ("hwu64/kfold1_test",)   # benchmark test splits that live in their own folder get a marker
SNIPS_INTENTS = ("AddToPlaylist", "BookRestaurant", "GetWeather", "PlayMusic", "RateBook",
                 "SearchCreativeWork", "SearchScreeningEvent")

SOURCES: dict[str, dict] = {
    "slurp": {
        "licence": "CC BY 4.0 (text). Audio: CC BY-NC 4.0 on Zenodo record 4274930 - not downloaded, never trained on.",
        "licence_url": "https://github.com/pswietojanski/slurp#license",
        "attribution": "Bastianelli, Vanzo, Swietojanski, Rieser. SLURP: A Spoken Language Understanding Resource "
                       "Package. EMNLP 2020. https://github.com/pswietojanski/slurp",
        "audio_note": "Audio (6 GB FLAC, slurp_real + slurp_synth) via scripts/download_audio.sh -> "
                      "https://zenodo.org/record/4274930 ; CC BY-NC: usable only to EVALUATE an ASR->S1 chain, never to train.",
        "files": {f"slurp/{n}.jsonl": f"{GH}/pswietojanski/slurp/master/dataset/slurp/{n}.jsonl"
                  for n in ("train", "devel", "test", "train_synthetic")},
    },
    "massive": {
        "licence": "CC BY 4.0",
        "licence_url": "https://github.com/alexa/massive/blob/main/NOTICE.md",
        "attribution": "FitzGerald et al. MASSIVE: A 1M-Example Multilingual Natural Language Understanding Dataset "
                       "with 51 Typologically-Diverse Languages. 2022. Copyright Amazon.com, Inc. or its affiliates. "
                       "https://github.com/alexa/massive",
        "archive": "https://amazon-massive-nlu-dataset.s3.amazonaws.com/amazon-massive-dataset-1.1.tar.gz",
        "members": {"massive/en-US.jsonl": "1.1/data/en-US.jsonl", "massive/LICENSE": "1.1/LICENSE"},
    },
    "hwu64": {
        "licence": "CC BY 4.0",
        "licence_url": "https://github.com/xliuhw/NLU-Evaluation-Data#license",
        "attribution": "Liu, Eshghi, Swietojanski, Rieser. Benchmarking Natural Language Understanding Services for "
                       "building Conversational Agents. IWSDS 2019. https://github.com/xliuhw/NLU-Evaluation-Data",
        "files": {"hwu64/NLU-Data-Home-Domain-Annotated-All.csv":
                  f"{GH}/xliuhw/NLU-Evaluation-Data/master/AnnotatedData/NLU-Data-Home-Domain-Annotated-All.csv",
                  # the benchmark test split (KFold_1, as used by PolyAI / DialoGLUE): EVAL ONLY, never trained on
                  **{f"hwu64/kfold1_test/{i}.csv": HWU_KFOLD1_TEST.format(f=i) for i in HWU_INTENTS}},
    },
    "clinc150": {
        "licence": "CC BY 3.0",
        "licence_url": "https://github.com/clinc/oos-eval/blob/master/LICENSE",
        "attribution": "Larson et al. An Evaluation Dataset for Intent Classification and Out-of-Scope Prediction. "
                       "EMNLP-IJCNLP 2019. https://github.com/clinc/oos-eval",
        "files": {"clinc150/data_full.json": f"{GH}/clinc/oos-eval/master/data/data_full.json"},
    },
    "snips": {
        "licence": "CC0 1.0 (repository licence); citation requested by the authors",
        "licence_url": "https://github.com/sonos/nlu-benchmark/blob/master/LICENSE",
        "attribution": "Coucke et al. Snips Voice Platform: an embedded Spoken Language Understanding system for "
                       "private-by-design voice interfaces. 2018. https://github.com/sonos/nlu-benchmark",
        "files": {**{f"snips/train_{i}_full.json":
                     f"{GH}/sonos/nlu-benchmark/master/2017-06-custom-intent-engines/{i}/train_{i}_full.json"
                     for i in SNIPS_INTENTS},
                  **{f"snips/validate_{i}.json":
                     f"{GH}/sonos/nlu-benchmark/master/2017-06-custom-intent-engines/{i}/validate_{i}.json"
                     for i in SNIPS_INTENTS}},
    },
}


def get(url: str, tries: int = 3) -> bytes:
    for k in range(tries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "obuntu-dataset-fetch"})
            with urllib.request.urlopen(req, timeout=120) as r:
                return r.read()
        except OSError:
            if k == tries - 1:
                raise
            time.sleep(3 * (k + 1))
    raise RuntimeError("unreachable")


def sha256(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def fetch(out: pathlib.Path, only: list[str] | None = None) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    man_p = out / "manifest.json"
    manifest = json.loads(man_p.read_text()) if man_p.exists() else {}
    for name, src in SOURCES.items():
        if only and name not in only:
            continue
        entry = {k: v for k, v in src.items() if k not in ("files", "members")}
        entry["files"] = {}
        if "archive" in src:
            blob = get(src["archive"])
            entry["archive_sha256"], entry["archive_bytes"] = sha256(blob), len(blob)
            with tarfile.open(fileobj=io.BytesIO(blob), mode="r:gz") as tf:
                for rel, member in src["members"].items():
                    data = tf.extractfile(member).read()  # read one member; nothing else is unpacked
                    p = out / rel
                    p.parent.mkdir(parents=True, exist_ok=True)
                    p.write_bytes(data)
                    entry["files"][rel] = {"from": f"{src['archive']}#{member}", "bytes": len(data), "sha256": sha256(data)}
        for rel, url in (src.get("files") or {}).items():
            data = get(url)
            p = out / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(data)
            entry["files"][rel] = {"from": url, "bytes": len(data), "sha256": sha256(data)}
        for d in EVAL_ONLY_DIRS:
            if d.split("/")[0] == name and (out / d).is_dir():
                (out / d / "EVAL_ONLY").write_text("Benchmark test split: evaluation only, never train on it.\n")
        entry["fetched"] = time.strftime("%Y-%m-%d")
        manifest[name] = entry
        print(name, sum(f["bytes"] for f in entry["files"].values()), "bytes", file=sys.stderr)
    man_p.write_text(json.dumps(manifest, indent=1))
    return manifest


def verify(out: pathlib.Path) -> list[str]:
    """Files whose sha256 no longer matches the manifest."""
    bad = []
    for entry in json.loads((out / "manifest.json").read_text()).values():
        for rel, f in entry["files"].items():
            p = out / rel
            if not p.exists() or sha256(p.read_bytes()) != f["sha256"]:
                bad.append(rel)
    return bad


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=pathlib.Path, default=pathlib.Path("/root/obuntu-models/real-data"))
    ap.add_argument("--only", nargs="*", help="subset of: " + " ".join(SOURCES))
    ap.add_argument("--verify", action="store_true", help="only check sha256 against manifest.json")
    a = ap.parse_args(argv)
    if a.verify:
        bad = verify(a.out)
        print(json.dumps({"bad": bad}))
        return 1 if bad else 0
    fetch(a.out, a.only)
    return 0


if __name__ == "__main__":
    sys.exit(main())
