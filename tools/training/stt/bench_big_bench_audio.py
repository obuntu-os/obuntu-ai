#!/usr/bin/env python3
"""Evaluate Obuntu Speech-to-Text + routed reasoning specialist on Artificial Analysis Big Bench Audio (EVAL_ONLY).

Strictly read-only: refuses to run unless `--bench-dir` carries an `.EVAL_ONLY` marker.
Supports two decoupled or combined stages:
  1. Local CPU transcription via CTranslate2 / `faster-whisper` (measures CPU latency & RTF).
  2. Deterministic grading on all 4 categories (`formal_fallacies`, `navigate`,
     `object_counting`, `web_of_lies`) via any local OpenAI-compatible `llama-server`.
"""
from __future__ import annotations

import argparse
import collections
import json
import pathlib
import re
import subprocess
import sys
import time
import urllib.request
from typing import Any

WORD_NUMS = {
    "zero": "0", "one": "1", "two": "2", "three": "3", "four": "4",
    "five": "5", "six": "6", "seven": "7", "eight": "8", "nine": "9",
    "ten": "10", "eleven": "11", "twelve": "12", "thirteen": "13",
    "fourteen": "14", "fifteen": "15", "sixteen": "16", "seventeen": "17",
    "eighteen": "18", "nineteen": "19", "twenty": "20",
}

SYSTEM_PROMPT = (
    "You are a precise logical reasoning assistant. Read the spoken question carefully, "
    "think through it step by step if needed, and end your response with a single final line "
    "in the exact format: FINAL: <answer>\n"
    "- For yes/no questions, <answer> must be Yes or No.\n"
    "- For validity questions, <answer> must be valid or invalid.\n"
    "- For counting questions, <answer> must be a single integer."
)


def strip_thinking(text: str) -> str:
    """Remove <think>...</think> blocks so answer extraction reads the final conclusion."""
    s = re.sub(r"<think>.*?</think>", " ", text or "", flags=re.S | re.I)
    if "</think>" in s.lower():
        s = re.split(r"</think>", s, flags=re.I)[-1]
    return s.strip()


def extract_answer(text: str, category: str) -> str | None:
    """Extract normalized canonical answer for a Big Bench Audio category."""
    clean = strip_thinking(text)
    if not clean:
        return None
    m_final = list(re.finditer(r"(?:FINAL|ANSWER)\s*:\s*([^\n]+)", clean, flags=re.I))
    tail = m_final[-1].group(1).strip() if m_final else clean.splitlines()[-1].strip()
    low = tail.lower()

    if category == "formal_fallacies":
        if re.search(r"\binvalid\b", low):
            return "invalid"
        if re.search(r"\bvalid\b", low):
            return "valid"
        # Fall back to scanning full cleaned text from the end
        hits = list(re.finditer(r"\b(invalid|valid)\b", clean.lower()))
        return hits[-1].group(1) if hits else None

    if category in ("navigate", "web_of_lies"):
        hits = list(re.finditer(r"\b(yes|no)\b", low))
        if hits:
            return hits[-1].group(1)
        hits = list(re.finditer(r"\b(yes|no)\b", clean.lower()))
        return hits[-1].group(1) if hits else None

    if category == "object_counting":
        nums = re.findall(r"\b\d+\b", tail)
        if nums:
            return str(int(nums[-1]))
        for tok in reversed(re.findall(r"[a-z]+", low)):
            if tok in WORD_NUMS:
                return WORD_NUMS[tok]
        nums = re.findall(r"\b\d+\b", clean)
        return str(int(nums[-1])) if nums else None

    return tail.strip().lower() or None


def normalize_gold(official: str, category: str) -> str:
    s = str(official).strip().lower()
    if category == "object_counting" and s in WORD_NUMS:
        return WORD_NUMS[s]
    return s


def load_metadata(bench_dir: pathlib.Path, limit_per_cat: int = 0) -> list[dict[str, Any]]:
    rows = [json.loads(l) for l in (bench_dir / "metadata.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    if limit_per_cat > 0:
        by_cat: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
        for r in rows:
            by_cat[r["category"]].append(r)
        selected: list[dict[str, Any]] = []
        for cat in sorted(by_cat):
            selected.extend(by_cat[cat][:limit_per_cat])
        return selected
    return rows


def decode_pcm16k(audio_path: pathlib.Path) -> tuple[Any, float]:
    """Decode any audio file (MP3/WAV/FLAC) to 16 kHz mono float32 via ffmpeg (avoids PyAV kwarg drift)."""
    import numpy as np

    pcm = subprocess.check_output([
        "ffmpeg", "-hide_banner", "-loglevel", "error",
        "-i", str(audio_path), "-ac", "1", "-ar", "16000", "-f", "f32le", "pipe:1",
    ])
    arr = np.frombuffer(pcm, dtype=np.float32)
    return arr, len(arr) / 16000.0


def transcribe_all(
    model_path: str,
    bench_dir: pathlib.Path,
    rows: list[dict[str, Any]],
    *,
    threads: int = 8,
    beam_size: int = 1,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    from faster_whisper import WhisperModel

    wm = WhisperModel(model_path, device="cpu", compute_type="int8", cpu_threads=threads)
    out: list[dict[str, Any]] = []
    lat_ms: list[float] = []
    tot_audio = tot_wall = 0.0
    for i, r in enumerate(rows, 1):
        audio_p = bench_dir / r["file_name"]
        arr, dur = decode_pcm16k(audio_p)
        t0 = time.monotonic()
        segs, _ = wm.transcribe(arr, language="en", beam_size=beam_size, vad_filter=False)
        text = " ".join(s.text.strip() for s in segs).strip()
        dt = time.monotonic() - t0
        tot_audio += dur
        tot_wall += dt
        lat_ms.append(dt * 1000.0)
        out.append({**r, "transcript": text, "audio_sec": round(dur, 2), "stt_ms": round(dt * 1000.0, 1)})
        if i % 50 == 0 or i == len(rows):
            rtf = tot_wall / max(0.01, tot_audio)
            print(f"[stt] {i}/{len(rows)} rtf={rtf:.4f} ({1.0/max(1e-6,rtf):.1f}x realtime)", flush=True)
    lat_ms.sort()
    stats = {
        "n": len(out),
        "audio_seconds": round(tot_audio, 1),
        "wall_seconds": round(tot_wall, 1),
        "rtf": round(tot_wall / max(0.01, tot_audio), 4),
        "realtime_x": round(tot_audio / max(0.01, tot_wall), 2),
        "p50_ms": round(lat_ms[len(lat_ms) // 2], 1) if lat_ms else 0.0,
        "p95_ms": round(lat_ms[int(len(lat_ms) * 0.95)], 1) if lat_ms else 0.0,
    }
    return out, stats


def eval_reasoning(
    items: list[dict[str, Any]],
    server_url: str,
    model: str,
    max_tokens: int = 512,
) -> dict[str, Any]:
    url = server_url.rstrip("/") + "/chat/completions"
    ok = unparsed = 0
    by_cat: dict[str, list[int]] = collections.defaultdict(list)
    t0 = time.monotonic()
    for i, r in enumerate(items, 1):
        body = json.dumps({
            "model": model,
            "temperature": 0.0,
            "max_tokens": max_tokens,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": r["transcript"]},
            ],
        }).encode()
        req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=180) as resp:
            data = json.loads(resp.read())
        reply = str((data["choices"][0].get("message") or {}).get("content") or "")
        pred = extract_answer(reply, r["category"])
        gold = normalize_gold(r["official_answer"], r["category"])
        if pred is None:
            unparsed += 1
        hit = int(pred == gold)
        ok += hit
        by_cat[r["category"]].append(hit)
        if i % 50 == 0 or i == len(items):
            print(f"[bba] {i}/{len(items)} acc={100*ok/i:.2f}% unparsed={unparsed}", flush=True)
    n = max(1, len(items))
    return {
        "benchmark": "big-bench-audio",
        "model": model,
        "n": len(items),
        "accuracy": round(ok / n, 4),
        "unparsed": unparsed,
        "seconds": round(time.monotonic() - t0, 1),
        "by_category": {k: [round(sum(v) / len(v), 4), len(v)] for k, v in sorted(by_cat.items())},
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bench-dir", type=pathlib.Path, required=True)
    ap.add_argument("--stt-model", default="", help="Path to CTranslate2 faster-whisper model dir")
    ap.add_argument("--transcripts", type=pathlib.Path, default=None, help="Existing transcripts.jsonl to reuse")
    ap.add_argument("--server", default="", help="OpenAI-compatible reasoning LLM endpoint (optional)")
    ap.add_argument("--model", default="default", help="Reasoning model alias on --server")
    ap.add_argument("--limit-per-cat", type=int, default=0, help="Cap items per category (0 = all 1,000)")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--max-tokens", type=int, default=512)
    ap.add_argument("--out", type=pathlib.Path, required=True)
    a = ap.parse_args(argv)

    if not ((a.bench_dir / ".EVAL_ONLY").exists() or (a.bench_dir.parent / ".EVAL_ONLY").exists()):
        raise SystemExit(f"Refusing to run: {a.bench_dir} is missing .EVAL_ONLY marker")

    a.out.mkdir(parents=True, exist_ok=True)
    summary: dict[str, Any] = {}

    if a.transcripts and a.transcripts.is_file():
        items = [json.loads(l) for l in a.transcripts.read_text(encoding="utf-8").splitlines() if l.strip()]
    else:
        if not a.stt_model:
            raise SystemExit("Provide either --stt-model or --transcripts")
        rows = load_metadata(a.bench_dir, limit_per_cat=a.limit_per_cat)
        items, stt_stats = transcribe_all(a.stt_model, a.bench_dir, rows, threads=a.threads)
        with (a.out / "transcripts.jsonl").open("w", encoding="utf-8") as fh:
            for r in items:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
        summary["stt"] = stt_stats

    if a.server:
        summary["reasoning"] = eval_reasoning(items, a.server, a.model, max_tokens=a.max_tokens)

    (a.out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("SUMMARY:", json.dumps(summary, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
