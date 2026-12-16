#!/usr/bin/env python3
"""voice_adapt: data side of "Train Obuntu on my voice" (opt-in, local only). No microphone access here.

    python3 tools/datasets/voice_adapt.py prompts --actions DIR [--vocab words.txt] [--minutes 10] --out prompts.jsonl
    python3 tools/datasets/voice_adapt.py check FILE.wav [...]          # level / clipping / silence report
    python3 tools/datasets/voice_adapt.py hotwords --actions DIR [--vocab words.txt] --out hotwords.txt

Enrolment prompt list ("obuntu-voice-prompts/1", JSONL; first line is a header):
  {"format": "obuntu-voice-prompts/1", "count": N, "est_minutes": M, "split_rule": "every 8th prompt is held out"}
  {"id": "p0001", "text": "open the network panel", "category": "command|app|phonetic|number|vocab",
   "action_id": "menu..."|null, "split": "train"|"heldout", "est_seconds": 3.1}

The enrolment UI (a Quickshell form) shows one prompt at a time, records it, runs check_wav() and offers
re-record / skip; progress is resumable from takes.jsonl. Held-out prompts are never trained on: they
measure word error rate before and after adaptation, and an adapter is adopted only if it wins.

On-disk layout (created 0700, files 0600, never uploaded):
  ~/.local/share/obuntu/voice-adapt/
     prompts.jsonl        the list above
     takes.jsonl          {"id","wav","sha256","seconds","quality":{...},"status":"ok|rerecord|skipped","ts"}
     recordings/<id>.wav  16 kHz mono 16-bit PCM
     corrections.jsonl    opt-in: {"wav","heard","corrected","app_kind","ts"} from edited dictation
     adapters/<ts>/       LoRA adapter + eval.json (WER before/after) ; "current" symlink = adopted one
`delete_all()` is what the "Delete my voice data" button calls.
"""
from __future__ import annotations

import argparse
import array
import hashlib
import json
import math
import os
import pathlib
import random
import re
import shutil
import sys
import wave
from typing import Any, Iterable

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

FORMAT = "obuntu-voice-prompts/1"
SECONDS_PER_WORD = 0.45
OVERHEAD_S = 2.5          # read, start, stop, check
ADAPT_DIR = pathlib.Path(os.environ.get("XDG_DATA_HOME", str(pathlib.Path.home() / ".local/share"))) / "obuntu/voice-adapt"

# Self-written, phonetically varied sentences (no third-party prompt corpus, so no licence question).
PHONETIC = (
    "the quick brown fox jumps over the lazy dog", "she sells sea shells by the sea shore",
    "a large fawn jumped quickly over white zinc boxes", "please check the third thick thread",
    "the judge's voice was rough and the choir sang through it", "my zoom call starts at quarter past nine",
    "measure the azure vision on the beige garage wall", "few yellow ukuleles were heard in june",
    "the weather this thursday will be wet and windy", "bring the orange juice and the cheese sandwich",
    "she should push the button to shut the shed", "light the ninth candle at noon",
    "the vet felt the vivid velvet vest", "how now brown cow said the playful owl",
    "jack quietly moved up front and seized the big ball of wax", "the photographer kept his eye on the azure sky",
)
NUMBERS = ("switch to workspace {n}", "set the volume to {p} percent", "move this window to workspace {n}",
           "brightness to {p} percent")
APP_FRAMES = ("open {app}", "close {app}", "switch to {app}", "launch {app} please")


def est_seconds(text: str) -> float:
    return round(OVERHEAD_S + SECONDS_PER_WORD * len(text.split()), 1)


def _commands_from_actions(actions_dir: pathlib.Path | None, rng: random.Random, n: int) -> list[dict[str, Any]]:
    if not actions_dir or not (actions_dir / "utterances.jsonl").is_file():
        return []
    rows = []
    with (actions_dir / "utterances.jsonl").open(encoding="utf-8") as f:
        for ln in f:
            u = json.loads(ln)
            # clean phrasing only (no ASR-noise rows); short enough to read aloud in one breath
            if not u.get("noise") and len(u["text"].split()) <= 9 and u.get("template", "").find("+") < 0:
                rows.append(u)
    by_action: dict[str, dict[str, Any]] = {}
    for u in rows:
        by_action.setdefault(u["action_id"], u)
    picked = rng.sample(list(by_action.values()), min(n, len(by_action)))
    return [{"text": u["text"].lower(), "category": "command", "action_id": u["action_id"]} for u in picked]


def build_prompts(actions_dir: pathlib.Path | None, *, vocab: Iterable[str] = (), minutes: float = 10.0,
                  seed: int = 7, apps: Iterable[str] | None = None) -> list[dict[str, Any]]:
    """A ~`minutes` read-aloud list: Obuntu commands, app names, numbers, phonetic cover, the person's words."""
    rng = random.Random(seed)
    if apps is None:
        try:
            import obuntu_schema as S
            apps = S.known_apps()
        except Exception:
            apps = ("firefox", "files", "terminal", "settings")
    apps = list(apps)
    budget = minutes * 60
    pool: list[dict[str, Any]] = []
    pool += [{"text": t, "category": "phonetic", "action_id": None} for t in PHONETIC]
    pool += [{"text": rng.choice(APP_FRAMES).format(app=a), "category": "app", "action_id": "os.open_app"}
             for a in rng.sample(apps, min(len(apps), 30))]
    pool += [{"text": f.format(n=rng.randint(1, 10), p=rng.choice((20, 35, 50, 75, 100))), "category": "number",
              "action_id": None} for f in NUMBERS for _ in range(2)]
    for w in vocab:  # the person's own words (opt-in): contacts, project names, jargon
        w = re.sub(r"\s+", " ", str(w)).strip()
        if w:
            pool.append({"text": f"please type {w}", "category": "vocab", "action_id": None})
            pool.append({"text": f"{w} is on my list today", "category": "vocab", "action_id": None})
    pool += _commands_from_actions(actions_dir, rng, 200)
    # interleave categories so a 5-minute stop still covers everything
    cats: dict[str, list[dict[str, Any]]] = {}
    for p in pool:
        cats.setdefault(p["category"], []).append(p)
    for v in cats.values():
        rng.shuffle(v)
    order = ["command", "app", "phonetic", "vocab", "command", "number"]
    out: list[dict[str, Any]] = []
    total = 0.0
    seen: set[str] = set()
    while total < budget and any(cats.values()):
        for c in order:
            if cats.get(c):
                p = cats[c].pop()
                if p["text"] in seen:
                    continue
                seen.add(p["text"])
                s = est_seconds(p["text"])
                if total + s > budget:
                    break
                total += s
                out.append(p)
        else:
            continue
        break
    for i, p in enumerate(out):
        p.update(id=f"p{i + 1:04d}", split="heldout" if (i + 1) % 8 == 0 else "train", est_seconds=est_seconds(p["text"]))
    return out


def write_prompts(prompts: list[dict[str, Any]], out: pathlib.Path) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        f.write(json.dumps({"format": FORMAT, "count": len(prompts),
                            "est_minutes": round(sum(p["est_seconds"] for p in prompts) / 60, 1),
                            "split_rule": "every 8th prompt is held out"}) + "\n")
        for p in prompts:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")


def read_prompts(path: pathlib.Path) -> list[dict[str, Any]]:
    lines = [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    if not lines or lines[0].get("format") != FORMAT:
        raise ValueError("not an obuntu-voice-prompts/1 file")
    return lines[1:]


# ------------------------------------------------------------------------------------------------ quality
def check_wav(path: str | pathlib.Path, *, min_s: float = 0.6, max_s: float = 20.0) -> dict[str, Any]:
    """Level, clipping and silence checks for one take (16-bit PCM WAV). Pure stdlib.

    Returns {"ok", "problems": [...], "seconds", "peak_dbfs", "rms_dbfs", "clip_ratio", "speech_ratio",
             "lead_silence_s", "trail_silence_s"}; problems are user-facing hints for the re-record button."""
    with wave.open(str(path), "rb") as w:
        rate, ch, width, n = w.getframerate(), w.getnchannels(), w.getsampwidth(), w.getnframes()
        raw = w.readframes(n)
    if width != 2:
        return {"ok": False, "problems": ["unsupported format: need 16-bit PCM"], "seconds": n / max(1, rate)}
    a = array.array("h")
    a.frombytes(raw)
    if sys.byteorder == "big":
        a.byteswap()
    if ch > 1:
        a = array.array("h", a[::ch])
    secs = len(a) / max(1, rate)
    if not a:
        return {"ok": False, "problems": ["empty recording"], "seconds": 0.0}
    peak = max(abs(min(a)), abs(max(a)))
    rms = math.sqrt(sum(x * x for x in a) / len(a))
    clip = sum(1 for x in a if x >= 32700 or x <= -32700) / len(a)
    win = max(1, rate // 50)  # 20 ms frames
    frames = [math.sqrt(sum(x * x for x in a[i:i + win]) / max(1, len(a[i:i + win]))) for i in range(0, len(a), win)]
    floor = sorted(frames)[max(0, len(frames) // 10)]
    gate = max(300.0, floor * 3.0)  # speech = clearly above the noise floor
    voiced = [f > gate for f in frames]
    speech_ratio = sum(voiced) / len(voiced)
    lead = next((i for i, v in enumerate(voiced) if v), len(voiced)) * win / rate
    trail = next((i for i, v in enumerate(reversed(voiced)) if v), len(voiced)) * win / rate

    def db(v: float) -> float:
        return round(20 * math.log10(max(v, 1.0) / 32768.0), 1)

    q = {"seconds": round(secs, 2), "rate": rate, "peak_dbfs": db(peak), "rms_dbfs": db(rms),
         "clip_ratio": round(clip, 5), "speech_ratio": round(speech_ratio, 3),
         "lead_silence_s": round(lead, 2), "trail_silence_s": round(trail, 2)}
    problems = []
    if rate < 16000:
        problems.append("sample rate below 16 kHz")
    if secs < min_s:
        problems.append("too short: read the whole sentence")
    if secs > max_s:
        problems.append("too long: stop after the sentence")
    if peak < 1000 or q["rms_dbfs"] < -45:
        problems.append("too quiet: move closer to the microphone or raise its level")
    if clip > 0.001:
        problems.append("too loud (clipping): move back a little or lower the microphone level")
    if speech_ratio < 0.15 and "too quiet: move closer to the microphone or raise its level" not in problems:
        problems.append("mostly silence: nothing was heard")
    q["problems"] = problems
    q["ok"] = not problems
    return q


# ------------------------------------------------------------------------------------------------ storage
def ensure_store(root: pathlib.Path = ADAPT_DIR) -> pathlib.Path:
    """Create the private store (0700 dirs). Refuses a symlinked root (no redirection into shared places)."""
    if root.is_symlink():
        raise PermissionError(f"{root} is a symlink")
    for d in (root, root / "recordings", root / "adapters"):
        d.mkdir(parents=True, exist_ok=True)
        os.chmod(d, 0o700)
    return root


def record_take(root: pathlib.Path, prompt_id: str, wav: pathlib.Path, *, status: str | None = None) -> dict[str, Any]:
    """Register a finished take (the recorder already wrote recordings/<id>.wav). Appends to takes.jsonl."""
    import time
    q = check_wav(wav)
    row = {"id": prompt_id, "wav": str(wav.relative_to(root)) if root in wav.parents else str(wav),
           "sha256": hashlib.sha256(wav.read_bytes()).hexdigest(), "seconds": q["seconds"], "quality": q,
           "status": status or ("ok" if q["ok"] else "rerecord"), "ts": time.time()}
    fd = os.open(root / "takes.jsonl", os.O_WRONLY | os.O_CREAT | os.O_APPEND | getattr(os, "O_NOFOLLOW", 0), 0o600)
    with os.fdopen(fd, "a", encoding="utf-8") as f:
        f.write(json.dumps(row) + "\n")
    os.chmod(wav, 0o600)
    return row


def progress(root: pathlib.Path) -> dict[str, Any]:
    """Resume point: the latest take per prompt wins."""
    prompts = read_prompts(root / "prompts.jsonl") if (root / "prompts.jsonl").is_file() else []
    latest: dict[str, dict[str, Any]] = {}
    if (root / "takes.jsonl").is_file():
        for ln in (root / "takes.jsonl").read_text().splitlines():
            if ln.strip():
                t = json.loads(ln)
                latest[t["id"]] = t
    done = [p["id"] for p in prompts if latest.get(p["id"], {}).get("status") in ("ok", "skipped")]
    nxt = next((p for p in prompts if p["id"] not in done), None)
    return {"total": len(prompts), "done": len(done), "next": nxt,
            "seconds_recorded": round(sum(t["seconds"] for t in latest.values() if t["status"] == "ok"), 1)}


def delete_all(root: pathlib.Path = ADAPT_DIR) -> bool:
    """'Delete my voice data': removes recordings, corrections, adapters and the prompt list."""
    if root.is_symlink():
        root.unlink()
        return True
    if root.exists():
        shutil.rmtree(root)
        return True
    return False


def hotwords(actions_dir: pathlib.Path | None, vocab: Iterable[str] = ()) -> list[str]:
    """Contextual-biasing list (instant, no training): the person's words first, then app and Obuntu names.
    Feeds Whisper's initial prompt / sherpa-onnx hotwords / the cleanup model's dictionary."""
    words: list[str] = [w.strip() for w in vocab if w.strip()]
    try:
        import obuntu_schema as S
        words += S.known_apps() + S.theme_names()
    except Exception:
        pass
    words += ["Obuntu", "Hyprland", "Quickshell", "Pilot", "Tailscale", "PipeWire", "Ghostty", "Zen"]
    seen, out = set(), []
    for w in words:
        k = w.lower()
        if k not in seen:
            seen.add(k)
            out.append(w)
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prompts")
    p.add_argument("--actions", type=pathlib.Path)
    p.add_argument("--vocab", type=pathlib.Path)
    p.add_argument("--minutes", type=float, default=10)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--out", type=pathlib.Path, required=True)
    c = sub.add_parser("check")
    c.add_argument("wav", nargs="+")
    h = sub.add_parser("hotwords")
    h.add_argument("--actions", type=pathlib.Path)
    h.add_argument("--vocab", type=pathlib.Path)
    h.add_argument("--out", type=pathlib.Path, required=True)
    a = ap.parse_args(argv)
    vocab = a.vocab.read_text().splitlines() if getattr(a, "vocab", None) else []
    if a.cmd == "prompts":
        pr = build_prompts(a.actions, vocab=vocab, minutes=a.minutes, seed=a.seed)
        write_prompts(pr, a.out)
        print(json.dumps({"count": len(pr), "est_minutes": round(sum(x["est_seconds"] for x in pr) / 60, 1),
                          "by_category": {k: sum(1 for x in pr if x["category"] == k)
                                          for k in ("command", "app", "phonetic", "number", "vocab")}}))
    elif a.cmd == "check":
        for w in a.wav:
            print(json.dumps({"wav": w, **check_wav(w)}))
    else:
        a.out.write_text("\n".join(hotwords(a.actions, vocab)) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
