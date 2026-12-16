#!/usr/bin/env python3
"""Measure end-of-turn detection (voice/turn.py) on SYNTHETIC speech (Kokoro) and any test WAVs you give it.
Never records a microphone. Needs numpy + onnxruntime + sherpa_onnx (the dictation venv) and the turn models.

  python3 tools/bench/turn_bench.py synth --kokoro DIR --out WAVDIR     # makes complete_*.wav / incomplete_*.wav
  python3 tools/bench/turn_bench.py score --wavs WAVDIR [--real-wavs DIR]

Complete = a finished command or sentence; incomplete = the same kind of speech stopped mid-sentence on a
dangling word ("open the browser and", "i want to", "turn it down to"). A good detector says "done" for the
first (p >= 0.6) and "keep waiting" for the second (p < 0.6). Real WAVs (--real-wavs: any speech clips,
e.g. the test_wavs of a speech model) are scored as complete at their natural end and as incomplete when
cut at a random point in the middle of speech.
"""
from __future__ import annotations

import argparse
import pathlib
import statistics
import sys
import time
import wave

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import obuntu_paths as _paths  # noqa: E402

_paths.add_obuntu_lib()

COMPLETE = ["Turn the volume up a little.", "Open Firefox.", "What is the weather like tomorrow?", "Please lock the screen now.",
            "Switch to dark mode.", "Take a screenshot of this window.", "Play the next song.", "Can you dim the brightness a bit?",
            "Close the terminal.", "I am done, thank you.", "Show me my notifications.", "Mute the sound.",
            "Search the web for the best pasta recipe.", "Set a timer for ten minutes.", "Open the settings and turn on bluetooth.",
            "Make the text bigger.", "Go to the next workspace.", "Tell me a short joke.", "Turn off the wifi.", "That is all for now."]
INCOMPLETE = ["Open the browser and", "I want to", "Turn the volume down to", "Can you search for", "Send a message to",
              "Open the settings and then", "Set the brightness to", "I was thinking that we could", "Please close the window with",
              "Move this to the", "Remind me to", "Take a screenshot and", "Switch to the", "Could you tell me what",
              "Turn the lights on, and also", "Play some music by", "Write an email to my", "Open a new tab for", "When I get home I need to", "Add this to my"]


def write_wav(path, samples, sr):
    import numpy as np
    pcm = (np.clip(np.asarray(samples), -1, 1) * 32767).astype("<i2")
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(pcm.tobytes())


def read_wav(path):
    import numpy as np
    with wave.open(str(path), "rb") as w:
        sr, ch = w.getframerate(), w.getnchannels()
        x = np.frombuffer(w.readframes(w.getnframes()), dtype="<i2").astype(np.float32) / 32768.0
    x = x.reshape(-1, ch).mean(axis=1)
    if sr != 16000:
        x = np.interp(np.arange(0, len(x) * 16000 / sr) , np.arange(len(x)) * 16000 / sr, x).astype(np.float32)
    return x


def cmd_synth(a):
    import sherpa_onnx as so
    d = pathlib.Path(a.kokoro)
    k = so.OfflineTtsKokoroModelConfig(model=str(d / "model.int8.onnx"), voices=str(d / "voices.bin"), tokens=str(d / "tokens.txt"),
                                       data_dir=str(d / "espeak-ng-data"), dict_dir=str(d / "dict"), lexicon=str(d / "lexicon-us-en.txt"))
    tts = so.OfflineTts(so.OfflineTtsConfig(model=so.OfflineTtsModelConfig(kokoro=k, num_threads=4, provider="cpu")))
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for kind, sents in (("complete", COMPLETE), ("incomplete", INCOMPLETE)):
        for i, s in enumerate(sents):
            g = tts.generate(s.rstrip(".?!") if kind == "incomplete" else s, sid=[3, 5, 7, 10][i % 4], speed=1.0)
            write_wav(out / f"{kind}_{i:02d}.wav", g.samples, g.sample_rate)
    print("wrote", len(COMPLETE) + len(INCOMPLETE), "wavs to", out)


def p_for(eot, x):
    """feed audio then 0.4 s of quiet; return Smart Turn's p and the ms it took"""
    import numpy as np
    eot.reset()
    pcm = (np.clip(x, -1, 1) * 32767).astype("<i2").tobytes()
    quiet = np.zeros(int(0.4 * 16000), dtype="<i2").tobytes()
    for i in range(0, len(pcm), 3200):
        eot.feed(pcm[i:i + 3200])
    eot.feed(quiet)
    p = eot.p_done()
    return p, eot.ms_last


def cmd_score(a):
    import numpy as np
    from voice import turn
    eot = turn.EndOfTurn.load()
    if eot is None:
        print("turn models not installed (obuntu-model-fetch turn)")
        return 1
    rows = {"complete": [], "incomplete": []}
    ms = []
    for kind in rows:
        for f in sorted(pathlib.Path(a.wavs).glob(f"{kind}_*.wav")):
            p, t = p_for(eot, read_wav(f))
            rows[kind].append(p)
            ms.append(t)
    if a.real_wavs:
        rng = np.random.default_rng(3)
        for f in sorted(pathlib.Path(a.real_wavs).rglob("*.wav")):
            x = read_wav(f)
            rows["complete"].append(p_for(eot, x)[0])
            for _ in range(3):
                # cut inside speech: pick a point where the signal is clearly voiced
                env = np.convolve(np.abs(x), np.ones(1600) / 1600, mode="same")
                ok = np.where(env > env.max() * 0.3)[0]
                ok = ok[(ok > 16000 * 0.8) & (ok < len(x) - 16000 * 0.5)]
                if ok.size:
                    rows["incomplete"].append(p_for(eot, x[: int(rng.choice(ok))])[0])
    done = sum(p >= 0.6 for p in rows["complete"])
    wait = sum(p < 0.6 for p in rows["incomplete"])
    print(f"complete turns judged finished (p >= 0.6): {done}/{len(rows['complete'])}  mean p {statistics.mean(rows['complete']):.2f}")
    print(f"unfinished turns judged unfinished (p < 0.6): {wait}/{len(rows['incomplete'])}  mean p {statistics.mean(rows['incomplete']):.2f}")
    print(f"Smart Turn time per pause: median {statistics.median(ms):.0f} ms, max {max(ms):.0f} ms")
    # Silero cost
    v = eot.vad
    fr = np.zeros(512, dtype=np.float32)
    t0 = time.perf_counter()
    for _ in range(200):
        v.prob(fr)
    print(f"Silero VAD: {(time.perf_counter() - t0) / 200 * 1000:.2f} ms per 32 ms frame")
    return 0


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("synth")
    s.add_argument("--kokoro", required=True)
    s.add_argument("--out", required=True)
    c = sub.add_parser("score")
    c.add_argument("--wavs", required=True)
    c.add_argument("--real-wavs", default="")
    a = ap.parse_args()
    return cmd_synth(a) or 0 if a.cmd == "synth" else cmd_score(a)


if __name__ == "__main__":
    raise SystemExit(main())
