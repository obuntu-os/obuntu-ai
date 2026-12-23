"""OSWorld's evaluation model on the Claude subscription (EVAL_ONLY).

OSWorld's LLM checks and its simulated user all call `desktop_env.evaluators.model_client`, which picks a backend with
`create_backend(config)`. `install()` replaces that one function, so every such call goes to Claude Sonnet 5.6 through
`claude -p` (the owner's choice; no API key). OSWorld's prompts, system text, image order and answer parsing stay its own.

Differences from an API backend, to report with any score: images are read with the CLI's Read tool, and
`temperature` and `max_tokens` cannot be set. Each call is logged to $OBUNTU_JUDGE_LOG (JSONL) with its time and
list-price cost. tests: tools/bench/tests/test_osworld_claude_judge.py
"""
from __future__ import annotations

import json
import os
import pathlib
import shutil
import subprocess
import tempfile
import time

MODEL = "claude-sonnet-5-6"
SYSTEM = "You are an evaluation model. Answer exactly in the format the user's message asks for, with nothing added."


class JudgeError(RuntimeError):
    """The CLI gave no answer. The text says 'temporarily unavailable' so OSWorld's own retry logic applies."""


def ask(prompt: str, images: list[str], system: str | None = None, *, model: str = MODEL,
        claude: str | None = None, timeout: float = 600.0) -> str:
    claude = claude or os.environ.get("OBUNTU_JUDGE_CLAUDE") or "claude"
    row = {"ts": time.time(), "model": model, "images": len(images), "prompt_chars": len(prompt)}
    t0 = time.monotonic()
    try:
        with tempfile.TemporaryDirectory(prefix="obuntu-judge-") as tmp:   # the judge sees these copies and nothing else
            names = []
            for i, p in enumerate(images, 1):
                dst = pathlib.Path(tmp) / f"image{i:02d}{pathlib.Path(p).suffix or '.png'}"
                shutil.copyfile(p, dst)
                names.append(str(dst))
            text = prompt
            if names:
                text = ("The images for this request, in order. Read every one with the Read tool first:\n"
                        + "\n".join(names) + "\n\n" + prompt)
            cmd = [claude, "-p", "--model", model, "--output-format", "json", "--system-prompt", system or SYSTEM,
                   "--tools", "Read" if names else "", "--no-session-persistence"]
            if names:
                cmd += ["--allowedTools", "Read"]
            r = subprocess.run(cmd, cwd=tmp, input=text, capture_output=True, text=True, timeout=timeout)
        try:
            d = json.loads(r.stdout or "{}")
        except json.JSONDecodeError:
            d = {}
        out = str(d.get("result") or "").strip()
        row.update(cost_usd=d.get("total_cost_usd"), turns=d.get("num_turns"))
        if d.get("is_error") or r.returncode or not out:
            raise JudgeError(f"judge temporarily unavailable: {(out or r.stderr or 'empty answer')[:300]}")
        row["ok"] = True
        return out
    except subprocess.TimeoutExpired as e:
        raise JudgeError(f"judge temporarily unavailable: timeout after {timeout} s") from e
    finally:
        row["seconds"] = round(time.monotonic() - t0, 1)
        row.setdefault("ok", False)
        if log := os.environ.get("OBUNTU_JUDGE_LOG"):
            with open(log, "a", encoding="utf-8") as f:
                f.write(json.dumps(row) + "\n")


def install(model: str = MODEL) -> None:
    from desktop_env.evaluators import backends, model_client  # type: ignore

    class ClaudeSubscription(backends.ModelBackend):
        def _generate_once(self, prompt, images, *, system=None):
            return ask(prompt, list(images), system, model=model)

    def create_backend(config):
        config.provider, config.model = "claude-subscription", model   # what OSWorld's logs and raw records will show
        return ClaudeSubscription(config)

    backends.create_backend = model_client.create_backend = create_backend
    # _build_config refuses to run without a key; nothing reads this value.
    os.environ["OSWORLD_EVAL_MODEL_API_KEY"] = "claude-subscription"
