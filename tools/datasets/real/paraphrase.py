#!/usr/bin/env python3
"""Paraphrase augmentation for S1 act families with a LOCAL open model (no cloud APIs).

    nice -n 19 ionice -c3 /root/obuntu-models/venv/bin/python tools/datasets/real/paraphrase.py \
        --model /root/obuntu-models/base/Qwen3.5-2B --actions DIR/actions.jsonl --out paraphrases.jsonl \
        [--device cuda|cpu] [--batch 16] [--threads 6] [--per-seed 14]

Model: Qwen3.5-2B (Apache-2.0), run through transformers on this machine. GPU only when nothing else
is using it (the caller checks nvidia-smi; CUDA_VISIBLE_DEVICES=0), bf16, a batch of prompts per
generate() call. CPU (<= 6 threads) only as a fallback when no CUDA device exists.

For each family (an Obuntu action, with a concrete slot value) the model writes varied phrasings:
casual, polite, British, terse, ASR-like. Filters (a paraphrase is kept only if ALL hold):
  * s1_slots reproduces exactly the seed's argv from the paraphrase (so slots did not change),
  * it contains one of the family's meaning words (so it is still about the same thing),
  * it does not contain a word that flips the meaning (other direction, other device, "and then"),
  * 1..14 words, not a question, no digits/names the seed did not have, not already in the data.
Seeds are Obuntu's own template phrases; with --heldout, a family whose seed equals a held-out
utterance is skipped (paraphrasing evaluation data counts as leakage). build_v3.py re-checks this.
Output rows are gen_actions utterances (template "llm-para", split train).
"""
from __future__ import annotations

import argparse
import json
import pathlib
import re
import sys
from typing import Any

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "training"))
sys.path.insert(0, str(HERE.parent))
import gen_actions  # noqa: E402
import s1_slots  # noqa: E402

# (action id, slots, seed phrase, meaning words (any), forbidden words)
FAMILIES: list[tuple[str, dict[str, Any], str, str, str]] = [
    ("os.volume_step", {"dir": "up"}, "turn the volume up", r"volume|sound|up|loud", r"\bdown\b|quiet|lower|mute|bright"),
    ("os.volume_step", {"dir": "down"}, "turn the volume down", r"volume|sound|down|quiet", r"\bup\b|loud|mute|bright"),
    ("os.volume_set", {"pct": 30}, "set the volume to 30 percent", r"volume|sound", r"bright"),
    ("os.volume_set", {"pct": 75}, "set the volume to 75 percent", r"volume|sound", r"bright"),
    ("os.mute", {"state": "mute"}, "mute the sound", r"mute|sound|audio", r"unmute|bright|mic"),
    ("os.mute", {"state": "unmute"}, "unmute the sound", r"unmute|sound|audio", r"bright|mic"),
    ("os.brightness", {"dir": "up"}, "turn the screen brightness up", r"bright|screen", r"\bdown\b|volume|sound|light(s)?\b"),
    ("os.brightness", {"dir": "down"}, "turn the screen brightness down", r"bright|screen|dim", r"\bup\b|volume|sound|lights\b"),
    ("os.media", {"cmd": "play"}, "play the music", r"play|resume|music", r"pause|next|previous|skip|song by|playlist"),
    ("os.media", {"cmd": "pause"}, "pause the music", r"pause", r"play|next|previous|skip"),
    ("os.media", {"cmd": "next"}, "skip to the next song", r"next|skip", r"previous|pause|back"),
    ("os.media", {"cmd": "previous"}, "go to the previous track", r"previous", r"next|skip|pause"),
    ("os.radio", {"dev": "wifi", "state": "off"}, "turn the wifi off", r"wifi|wi-fi|wireless", r"\bon\b|bluetooth"),
    ("os.radio", {"dev": "wifi", "state": "on"}, "turn the wifi on", r"wifi|wi-fi|wireless", r"\boff\b|bluetooth"),
    ("os.radio", {"dev": "bluetooth", "state": "on"}, "turn bluetooth on", r"bluetooth", r"\boff\b|wifi"),
    ("os.radio", {"dev": "bluetooth", "state": "off"}, "turn bluetooth off", r"bluetooth", r"\bon\b|wifi"),
    ("os.theme_mode", {"mode": "dark"}, "switch to dark mode", r"dark", r"light|toggle"),
    ("os.theme_mode", {"mode": "light"}, "switch to light mode", r"light", r"dark|toggle"),
    ("os.open_app", {"app": "firefox"}, "open firefox", r"firefox", r"close|quit|install"),
    ("os.open_app", {"app": "spotify"}, "open spotify", r"spotify", r"close|quit|install|play"),
    ("os.close_app", {"app": "firefox"}, "close firefox", r"firefox", r"open|launch|install"),
    ("os.open_url", {"url": "bbc.co.uk"}, "go to bbc.co.uk", r"bbc", r"search"),
    ("os.web_search", {"query": "train times to york"}, "search the web for train times to york", r"search|look up|google", r"open"),
    ("os.panel", {"section": "bluetooth"}, "open the bluetooth panel", r"bluetooth", r"\boff\b|\bon\b"),
    ("os.panel", {"section": "calendar"}, "open the calendar panel", r"calendar", r"event|add|meeting"),
    ("bind.workspace", {"n": 3}, "switch to workspace 3", r"workspace|desktop", r"move|send|window"),
    ("bind.movetoworkspace", {"n": 5}, "move this window to workspace 5", r"move|send|put", r"switch to|go to"),
    ("menu.system.sys_lock", {}, "lock the screen", r"lock", r"unlock|caps"),
    ("menu.trigger.toggle.nightlight", {}, "toggle the night light", r"night ?light|blue light|warm", r"lights? (on|off) in|bedroom|kitchen|lamp"),
    ("menu.trigger.capture.shot_region", {}, "take a screenshot of a region", r"screen ?shot|screen grab|capture|snip", r"record|video|window|whole"),
    ("menu.trigger.capture.shot_mon", {}, "take a screenshot of the whole screen", r"screen ?shot|screen grab|capture", r"record|video|region|window|area"),
    ("menu.trigger.reminder.rem_show", {}, "show all my reminders", r"reminder", r"set|add|clear|delete|remind me"),
    ("bind.apps.launch-email-client", {}, "open my email", r"e-?mail|mail|inbox", r"send|write|reply|compose"),
    ("menu.system.sys_susp", {}, "suspend the computer", r"suspend|sleep", r"shut|restart|reboot|hibernate"),
    ("menu.system.sys_power", {}, "shut down the computer", r"shut ?down|power off|turn off", r"restart|reboot|suspend|sleep|screen|wifi|bluetooth|sound"),
    ("menu.update.upd_all", {}, "update the system", r"update|upgrade", r"firmware|remove|install \w"),
]

PROMPT = ("Write {n} different ways a person might say this command to their computer: \"{seed}\".\n"
          "Mix styles: casual, polite, very short, British English (e.g. 'cheers', 'a bit', 'pop', 'could you'), "
          "and speech-recognition style (lower case, no punctuation, maybe a filler like 'um').\n"
          "Keep exactly the same meaning{keep}. Do not add other tasks. One per line, no numbering, no quotes.")


def keep_note(slots: dict[str, Any]) -> str:
    words = [str(v) for v in slots.values()]
    return f", and keep the word(s) {', '.join(repr(w) for w in words)} exactly" if words else ""


def accept(text: str, aid: str, slots: dict[str, Any], argv: list[str], must: str, forbid: str,
           acts: dict[str, dict]) -> bool:
    t = text.strip()
    words = t.split()
    if not 1 <= len(words) <= 14 or t.endswith("?") or re.search(r"\b(and then|then|after that|also)\b", t, re.I):
        return False
    if not re.search(must, t, re.I) or re.search(forbid, t, re.I):
        return False
    digits = set(re.findall(r"\d+", t)) - {str(v) for v in slots.values()}
    if digits:
        return False
    got, _, complete = s1_slots.argv_for(acts[aid], t)
    return complete and got == argv


def clean(line: str) -> str:
    line = re.sub(r"^\s*(?:[-*•]|\d+[.)])\s*", "", line).strip().strip('"“”').strip()
    return re.sub(r"\s+", " ", line)


def generate(model_dir: str, acts: dict[str, dict], *, device: str, per_seed: int, rounds: int, existing: set[str],
             batch: int = 16) -> list[dict]:
    """All (family, round) prompts, batch prompts per generate() call (bf16 on CUDA, left padding)."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model_dir, padding_side="left")
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    model = AutoModelForCausalLM.from_pretrained(model_dir, dtype=dtype).to(device).eval()
    torch.manual_seed(11)
    jobs = [f for f in FAMILIES for _ in range(rounds)]
    texts = [tok.apply_chat_template([{"role": "user", "content": PROMPT.format(n=per_seed, seed=seed, keep=keep_note(slots))}],
                                     add_generation_prompt=True, enable_thinking=False, tokenize=False)
             for _, slots, seed, _, _ in jobs]
    outs: list[str] = []
    for i in range(0, len(texts), batch):
        enc = tok(texts[i:i + batch], return_tensors="pt", padding=True).to(device)
        with torch.no_grad():
            gen = model.generate(**enc, max_new_tokens=22 * per_seed, do_sample=True, temperature=0.9, top_p=0.95,
                                 pad_token_id=tok.pad_token_id or tok.eos_token_id)
        outs += tok.batch_decode(gen[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
        print(json.dumps({"generated": len(outs), "of": len(texts)}), flush=True)
    rows: list[dict] = []
    seen = set(existing)
    kept: dict[str, int] = {}
    for (aid, slots, seed, must, forbid), text in zip(jobs, outs):
        a = acts[aid]
        argv = gen_actions.resolve_argv(a, slots)
        for ln in text.splitlines():
            c = clean(ln)
            k = c.lower()
            if not c or k in seen:
                continue
            seen.add(k)
            if accept(c, aid, slots, argv, must, forbid, acts):
                kept[seed] = kept.get(seed, 0) + 1
                rows.append({"text": c, "action_id": aid, "slots": slots, "argv": argv, "safety": a.get("safety", "safe"),
                             "template": "llm-para", "split": "train", "noise": False, "source": "llm-para", "seed": seed})
    print(json.dumps({"kept_per_family": kept}), flush=True)
    return rows


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="/root/obuntu-models/base/Qwen3.5-2B")
    ap.add_argument("--actions", type=pathlib.Path, required=True)
    ap.add_argument("--utterances", type=pathlib.Path, help="existing utterances (skip duplicates)")
    ap.add_argument("--heldout", type=pathlib.Path, action="append", default=[],
                    help="eval jsonl/dir: families whose seed matches a held-out row are skipped (no leakage)")
    ap.add_argument("--out", type=pathlib.Path, required=True)
    ap.add_argument("--device", default=None, help="default: cuda when available, else cpu")
    ap.add_argument("--batch", type=int, default=16, help="prompts per generate() call")
    ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--per-seed", type=int, default=14)
    ap.add_argument("--rounds", type=int, default=2)
    a = ap.parse_args(argv)
    import torch
    if a.device is None:
        a.device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.set_num_threads(min(6, a.threads))
    acts = {x["id"]: x for x in (json.loads(ln) for ln in a.actions.read_text().splitlines() if ln.strip())}
    existing = set()
    if a.utterances and a.utterances.exists():
        existing = {json.loads(ln)["text"].lower() for ln in a.utterances.read_text().splitlines() if ln.strip()}
    if a.heldout:
        sys.path.insert(0, str(HERE.parent))
        import decontam  # noqa: PLC0415
        from map_intents import keys  # noqa: PLC0415
        dc = decontam.Decontaminator(a.heldout)
        held = {k for src in a.heldout for p in ([src] if src.is_file() else sorted(src.rglob("*.jsonl")))
                for ln in p.read_text().splitlines() if ln.strip() for k in keys(json.loads(ln).get("text", ""))}
        FAMILIES[:] = [f for f in FAMILIES if dc.keep({"text": f[2]}) and not any(k in held for k in keys(f[2]))]
    rows = generate(a.model, acts, device=a.device, per_seed=a.per_seed, rounds=a.rounds, existing=existing,
                    batch=a.batch)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with a.out.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(json.dumps({"paraphrases": len(rows), "families": len(FAMILIES)}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
