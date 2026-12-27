#!/usr/bin/env python3
"""Local-only CLS consolidation for Obuntu Pilot (Experiment 6) with strict privacy gates.

Owner rule:
  "You can learn from my laptop as long as nothing from teams or personal data gets out."

Design guarantees:
  1. Hard-block sensitive applications and domains BEFORE any episode enters local memory or
     training: Microsoft Teams, Slack, Discord, Signal, Telegram, WhatsApp, email clients,
     password managers, auth/2FA dialogs, banking/finance sites, and SSH/GPG/keychain windows.
  2. Reject any episode carrying secrets, tokens, passwords, card numbers, emails, phone
     numbers, UK postcodes/NI numbers, or private file paths (`.ssh`, `.gnupg`, `Mail`, etc.).
  3. Local-only boundary: refuses to write inside any git repository or shared temp directory,
     enforces `0o700` dirs and `0o600` files, and tags every consolidated row with
     `"local_only": true, "never_publish": true`.
  4. Interleaved replay (McClelland, McNaughton & O'Reilly 1995): mixes scrubbed local successes
     with a public old-mix replay sample (`--replay-ratio`, default 4:1) and optional KL anchor
     (`--kl-beta`, default 0.1) so personal adaptation does not overwrite shipped skills.

Usage:
    # Audit & dry-run filter only (no GPU):
    python3 tools/training/local_consolidate.py \
        --episodes ~/.local/share/obuntu/pilot-memory/episodes.jsonl \
        --out ~/.local/share/obuntu/personal-adapters/actor-lite \
        --dry-run

    # Consolidate local episodes into a 0600 personal LoRA on the laptop GPU (takes gpu.lock):
    python3 tools/training/local_consolidate.py \
        --episodes ~/.local/share/obuntu/pilot-memory/episodes.jsonl \
        --replay ~/obuntu-models/distill-lite/train_text_actor.jsonl \
        --base Qwen/Qwen3-0.6B \
        --shipped-adapter ~/obuntu-models/actor-lite-distill/lora \
        --out ~/.local/share/obuntu/personal-adapters/actor-lite
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import random
import re
import stat
import sys
import time
from typing import Any

# Hard-blocked app classes, window titles, and URL substrings (lowercased).
# Any match in goal, app class, window title, URL, or action text drops the ENTIRE episode.
BLOCKED_APP_TOKENS: tuple[str, ...] = (
    # Microsoft Teams & workplace chat / conferencing
    "teams",
    "ms-teams",
    "msteams",
    "teams-for-linux",
    "teams.microsoft.com",
    "teams.live.com",
    "skype",
    "slack",
    "discord",
    "signal",
    "telegram",
    "whatsapp",
    "element",
    "mattermost",
    "zulip",
    "webex",
    "zoom.us",
    "zoom workplace",
    # Email & calendar
    "thunderbird",
    "geary",
    "evolution",
    "kmail",
    "outlook",
    "office365",
    "mail.google.com",
    "gmail",
    "protonmail",
    "proton.me",
    "fastmail",
    "roundcube",
    "webmail",
    # Password managers, secrets, polkit & auth
    "bitwarden",
    "keepass",
    "keepassxc",
    "1password",
    "lastpass",
    "dashlane",
    "gnome-keyring",
    "seahorse",
    "pinentry",
    "polkit",
    "ssh-askpass",
    "yubikey",
    "authenticator",
    "secret_vault",
    # Banking, government ID, payments
    "online banking",
    "hmrc",
    "paypal",
    "monzo",
    "starling",
    "hsbc",
    "barclays",
    "lloyds",
    "natwest",
    "santander",
    "revolut",
    "wise.com",
    "stripe.com",
)

BLOCKED_ACTION_TYPES: frozenset[str] = frozenset({
    "type_secret",
    "request_secret",
    "run_with_secret",
    "vault_unlock",
    "password",
})

# Regexes for personal / sensitive data: any match causes the episode to be dropped.
SENSITIVE_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("email", re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")),
    ("api_token", re.compile(r"\b(?:sk-[A-Za-z0-9_-]{16,}|gh[pousr]_[A-Za-z0-9]{20,}|hf_[A-Za-z0-9]{20,}|AKIA[0-9A-Z]{16})\b")),
    ("jwt", re.compile(r"\beyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\b")),
    ("private_key", re.compile(r"BEGIN [A-Z ]*PRIVATE KEY")),
    ("bearer", re.compile(r"\bBearer\s+[A-Za-z0-9._-]{12,}\b", re.IGNORECASE)),
    ("password_kv", re.compile(r"\b(?:password|passwd|passphrase|pin|otp|2fa|secret|token)\s*[:=]\s*\S+", re.IGNORECASE)),
    ("card_number", re.compile(r"\b(?:\d[ -]*?){13,19}\b")),
    ("uk_ni", re.compile(r"\b[A-CEGHJ-PR-TW-Z]{2}\s?\d{2}\s?\d{2}\s?\d{2}\s?[A-D]\b", re.IGNORECASE)),
    ("uk_postcode", re.compile(r"\b[A-Z]{1,2}\d[A-Z\d]?\s+\d[A-Z]{2}\b", re.IGNORECASE)),
    ("phone", re.compile(r"(?:\+\d{1,3}[\s-]?)?(?:\(0\)|0)?\d{3,4}[\s-]?\d{3}[\s-]?\d{3,4}\b")),
    ("private_path", re.compile(r"(?:/home/[^/\s]+/|~/)(?:\.ssh|\.gnupg|\.aws|\.kube|\.config/obuntu/ai-accounts|Mail|Documents/private)", re.IGNORECASE)),
)

HOME_PATH_RE = re.compile(r"/home/[A-Za-z0-9._-]+(?=/|\b)")


def _iter_strings(obj: Any):
    if isinstance(obj, str):
        yield obj
    elif isinstance(obj, dict):
        for v in obj.values():
            yield from _iter_strings(v)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            yield from _iter_strings(v)


def _matches_blocked_app(text: str) -> str | None:
    low = text.lower()
    for tok in BLOCKED_APP_TOKENS:
        if "." in tok or " " in tok or "-" in tok or "_" in tok:
            if tok in low:
                return tok
        else:
            if re.search(rf"(?<![a-z0-9]){re.escape(tok)}(?![a-z0-9])", low):
                return tok
    return None


def inspect_episode_privacy(episode: dict[str, Any]) -> tuple[bool, str | None]:
    """Return `(is_safe, reject_reason)`. Conservative: any Teams, chat, email, auth, or PII signal rejects."""
    if not isinstance(episode, dict):
        return False, "not_a_dict"
    if episode.get("private") or episode.get("sensitive") or episode.get("do_not_learn"):
        return False, "explicit_private_flag"

    # Check step action types first
    for step in episode.get("steps") or []:
        if not isinstance(step, dict):
            continue
        act = str(step.get("action") or step.get("type") or "").strip().lower()
        if act in BLOCKED_ACTION_TYPES:
            return False, f"blocked_action:{act}"
        if step.get("sensitive") or step.get("is_password") or step.get("masked"):
            return False, "sensitive_step_flag"

    for s in _iter_strings(episode):
        if not s:
            continue
        hit = _matches_blocked_app(s)
        if hit is not None:
            return False, f"blocked_app:{hit}"
        for name, pat in SENSITIVE_PATTERNS:
            if pat.search(s):
                return False, f"sensitive_data:{name}"
    return True, None


def scrub_text(text: str) -> str:
    """Replace any literal `/home/<username>` path with `~` before storing locally."""
    return HOME_PATH_RE.sub("~", text)


def scrub_episode(episode: dict[str, Any]) -> dict[str, Any] | None:
    """Validate and return a scrubbed copy of a successful episode, or None if blocked."""
    ok, _ = inspect_episode_privacy(episode)
    if not ok:
        return None

    def _clean(v: Any) -> Any:
        if isinstance(v, str):
            return scrub_text(v)
        if isinstance(v, list):
            return [_clean(x) for x in v]
        if isinstance(v, dict):
            return {k: _clean(val) for k, val in v.items()}
        return v

    cleaned = _clean(episode)
    cleaned["local_only"] = True
    cleaned["never_publish"] = True
    return cleaned


def assert_safe_local_output_dir(out_dir: pathlib.Path) -> None:
    """Refuse to write personal/local data inside any git repository or `/tmp`."""
    resolved = out_dir.expanduser().resolve()
    for parent in (resolved, *resolved.parents):
        if (parent / ".git").exists():
            raise SystemExit(
                f"REFUSED: local-only output {resolved} is inside git repo {parent}. "
                "Personal learning artefacts must never enter a repository."
            )
    if str(resolved).startswith("/tmp/"):
        raise SystemExit(f"REFUSED: local-only output {resolved} must not be under world-visible /tmp.")


def write_private_jsonl(path: pathlib.Path, rows: list[dict[str, Any]]) -> None:
    """Write rows with strict 0o700 dir and 0o600 file permissions (owner-only)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    os.chmod(path.parent, 0o700)
    fd = os.open(str(path), os.O_WRONLY | os.O_CREAT | os.O_TRUNC | os.O_NOFOLLOW, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    os.chmod(path, 0o600)


def episode_to_sft_rows(episode: dict[str, Any]) -> list[dict[str, Any]]:
    """Convert one scrubbed successful Pilot episode into TextOnlyPlanner SFT rows."""
    goal = str(episode.get("goal") or "").strip()
    steps = episode.get("steps") or []
    if not goal or not steps:
        return []
    sys_prompt = str(
        episode.get("system")
        or "You are Obuntu Pilot. Choose the single best next desktop action in JSON."
    )
    rows: list[dict[str, Any]] = []
    history: list[str] = []
    for st in steps:
        if not isinstance(st, dict):
            continue
        if st.get("ok") is False or st.get("failed"):
            # GLM-5 §4: keep failed retries in context if present, never imitate them as targets.
            desc = str(st.get("summary") or st.get("action") or "retry")
            history.append(f"failed: {desc}")
            continue
        obs = str(st.get("observation") or st.get("screen") or "").strip()
        target_action = st.get("action_json")
        if target_action is None:
            action_obj = {k: v for k, v in st.items() if k in ("action", "target", "text", "capability", "value", "key")}
            if not action_obj.get("action"):
                continue
            target_action = json.dumps(action_obj, ensure_ascii=False)
        elif not isinstance(target_action, str):
            target_action = json.dumps(target_action, ensure_ascii=False)
        hist_block = ("\nRecent steps:\n" + "\n".join(history[-5:])) if history else ""
        user_msg = f"Goal: {goal}{hist_block}\nScreen:\n{obs}" if obs else f"Goal: {goal}{hist_block}"
        rows.append({
            "system": sys_prompt,
            "user": user_msg,
            "answer": target_action,
            "source": "local_pilot_episode",
            "local_only": True,
            "never_publish": True,
            "_anchor_skip": True,
        })
        history.append(target_action)
    return rows


def build_consolidation_mix(
    episodes: list[dict[str, Any]],
    replay_rows: list[dict[str, Any]],
    *,
    replay_ratio: float = 4.0,
    seed: int = 7,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Filter episodes through the privacy gate, build SFT rows, and interleave public replay rows."""
    accepted_eps = 0
    rejected_reasons: dict[str, int] = {}
    local_rows: list[dict[str, Any]] = []
    for ep in episodes:
        if ep.get("status") not in (None, "done", "success", "passed"):
            rejected_reasons["not_success"] = rejected_reasons.get("not_success", 0) + 1
            continue
        ok, reason = inspect_episode_privacy(ep)
        if not ok:
            k = reason or "rejected"
            rejected_reasons[k] = rejected_reasons.get(k, 0) + 1
            continue
        cleaned = scrub_episode(ep)
        if cleaned is None:
            continue
        ep_rows = episode_to_sft_rows(cleaned)
        if ep_rows:
            accepted_eps += 1
            local_rows.extend(ep_rows)

    rng = random.Random(seed)
    n_replay = min(len(replay_rows), int(round(len(local_rows) * max(0.0, float(replay_ratio)))))
    picked_replay = rng.sample(replay_rows, n_replay) if n_replay > 0 else []
    mix = local_rows + [dict(r, _anchor_skip=False) for r in picked_replay]
    rng.shuffle(mix)
    stats = {
        "episodes_seen": len(episodes),
        "episodes_accepted": accepted_eps,
        "episodes_rejected": sum(rejected_reasons.values()),
        "rejected_reasons": rejected_reasons,
        "local_sft_rows": len(local_rows),
        "replay_rows": len(picked_replay),
        "total_mix_rows": len(mix),
        "local_only": True,
        "never_publish": True,
    }
    return mix, stats


def verify_private_output_dir(out_dir: pathlib.Path) -> list[str]:
    """Audit an output directory to confirm local-only permissions and zero blocked tokens."""
    issues: list[str] = []
    resolved = out_dir.expanduser().resolve()
    for parent in (resolved, *resolved.parents):
        if (parent / ".git").exists():
            issues.append(f"inside git repository {parent}")
            break
    if not resolved.exists():
        return issues
    dir_mode = stat.S_IMODE(resolved.stat().st_mode)
    if dir_mode & 0o077:
        issues.append(f"directory permissions too open: {oct(dir_mode)} (expected 0o700)")
    for p in resolved.rglob("*.jsonl"):
        f_mode = stat.S_IMODE(p.stat().st_mode)
        if f_mode & 0o077:
            issues.append(f"{p.name}: permissions too open ({oct(f_mode)}, expected 0o600)")
        for ln in p.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            row = json.loads(ln)
            ok, reason = inspect_episode_privacy(row)
            if not ok:
                issues.append(f"{p.name}: leaked content ({reason})")
                break
    return issues


def load_jsonl(path: pathlib.Path) -> list[dict[str, Any]]:
    if any((d / m).exists() for d in path.resolve().parents for m in (".EVAL_ONLY", "EVAL_ONLY")):
        raise SystemExit(f"Refusing to load EVAL_ONLY file: {path}")
    out: list[dict[str, Any]] = []
    for ln in path.read_text(encoding="utf-8").splitlines():
        if ln.strip():
            out.append(json.loads(ln))
    return out


def run_local_lora_consolidation(
    mix: list[dict[str, Any]],
    *,
    base_model: str,
    shipped_adapter: pathlib.Path | None,
    out_dir: pathlib.Path,
    steps: int,
    lr: float,
    kl_beta: float,
) -> dict[str, Any]:
    """Run a short, memory-safe, KL-anchored LoRA update on the local 8 GB GPU."""
    import torch
    from peft import LoraConfig, PeftModel, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "kaggle"))
    from actor_text_lite_train import compute_anchored_loss  # noqa: E402

    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    cuda = torch.cuda.is_available()
    dtype = torch.bfloat16 if (cuda and torch.cuda.get_device_capability(0)[0] >= 8) else torch.float16
    dev = torch.device("cuda" if cuda else "cpu")

    tok = AutoTokenizer.from_pretrained(base_model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    base = AutoModelForCausalLM.from_pretrained(base_model, dtype=dtype if cuda else torch.float32).to(dev)
    base.gradient_checkpointing_enable()
    base.config.use_cache = False

    if shipped_adapter is not None and shipped_adapter.is_dir():
        model = PeftModel.from_pretrained(base, shipped_adapter, is_trainable=True)
    else:
        lora_cfg = LoraConfig(
            r=16, lora_alpha=32, lora_dropout=0.05,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
            bias="none", task_type="CAUSAL_LM",
        )
        model = get_peft_model(base, lora_cfg)

    anchor_model = None
    if kl_beta > 0:
        anchor_base = AutoModelForCausalLM.from_pretrained(base_model, dtype=dtype if cuda else torch.float32).to(dev)
        if shipped_adapter is not None and shipped_adapter.is_dir():
            anchor_model = PeftModel.from_pretrained(anchor_base, shipped_adapter, is_trainable=False)
        else:
            anchor_model = anchor_base
        anchor_model.eval()
        for p in anchor_model.parameters():
            p.requires_grad_(False)

    samples: list[tuple[list[int], int, bool]] = []
    for r in mix:
        msgs_p = [{"role": "system", "content": r["system"]}, {"role": "user", "content": r["user"]}]
        ans = r.get("answer") if r.get("answer") is not None else r["assistant"]
        msgs_f = msgs_p + [{"role": "assistant", "content": ans}]
        p_ids = tok.apply_chat_template(msgs_p, tokenize=True, add_generation_prompt=True)
        f_ids = tok.apply_chat_template(msgs_f, tokenize=True, add_generation_prompt=False)
        if not isinstance(p_ids, list):
            p_ids = p_ids["input_ids"]
        if not isinstance(f_ids, list):
            f_ids = f_ids["input_ids"]
        if len(f_ids) <= 2048 and len(p_ids) < len(f_ids):
            samples.append((f_ids, len(p_ids), not bool(r.get("_anchor_skip"))))

    if not samples:
        raise SystemExit("No valid training sequences after tokenization.")

    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=0.01)
    model.train()
    t0 = time.monotonic()
    losses: list[float] = []
    for s in range(steps):
        ids, n_prompt, use_anchor = samples[s % len(samples)]
        x = torch.tensor([ids], dtype=torch.long, device=dev)
        k = len(ids) - n_prompt + 1
        with torch.amp.autocast(device_type=dev.type, dtype=dtype, enabled=cuda):
            logits = model(input_ids=x, logits_to_keep=k).logits[:, :-1].float()
            t_logits = None
            if anchor_model is not None and use_anchor:
                with torch.no_grad():
                    t_logits = anchor_model(input_ids=x, logits_to_keep=k).logits[:, :-1].float()
        loss, ce_det, _ = compute_anchored_loss(
            logits, x[:, n_prompt:], teacher_logits=t_logits, kl_beta=kl_beta if use_anchor else 0.0,
        )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)
        losses.append(float(ce_det))

    lora_out = out_dir / "lora"
    lora_out.mkdir(parents=True, exist_ok=True)
    os.chmod(out_dir, 0o700)
    os.chmod(lora_out, 0o700)
    model.save_pretrained(lora_out)
    tok.save_pretrained(lora_out)
    for f in lora_out.iterdir():
        if f.is_file():
            os.chmod(f, 0o600)
    return {
        "steps": steps,
        "sequences": len(samples),
        "first_loss": round(losses[0], 4),
        "last_loss": round(losses[-1], 4),
        "seconds": round(time.monotonic() - t0, 2),
        "local_only": True,
        "never_publish": True,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--episodes", type=pathlib.Path, required=True, help="Local Pilot episodes JSONL")
    ap.add_argument("--replay", type=pathlib.Path, help="Public old-mix replay JSONL (e.g. train_text_actor.jsonl)")
    ap.add_argument("--out", type=pathlib.Path, required=True, help="Local-only 0700 output directory (never in git)")
    ap.add_argument("--replay-ratio", type=float, default=4.0, help="Old-mix replay rows per scrubbed local row")
    ap.add_argument("--base", default="Qwen/Qwen3-0.6B")
    ap.add_argument("--shipped-adapter", type=pathlib.Path, help="Starting & anchor Actor-lite LoRA directory")
    ap.add_argument("--steps", type=int, default=100)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--kl-beta", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--dry-run", action="store_true", help="Filter & audit only; do not run GPU training")
    a = ap.parse_args(argv)

    assert_safe_local_output_dir(a.out)
    episodes = load_jsonl(a.episodes)
    replay = load_jsonl(a.replay) if a.replay else []
    mix, stats = build_consolidation_mix(episodes, replay, replay_ratio=a.replay_ratio, seed=a.seed)
    a.out.mkdir(parents=True, exist_ok=True)
    os.chmod(a.out, 0o700)
    write_private_jsonl(a.out / "consolidated_mix.jsonl", mix)

    report: dict[str, Any] = {"filter": stats}
    if not a.dry_run and stats["local_sft_rows"] > 0:
        report["train"] = run_local_lora_consolidation(
            mix, base_model=a.base, shipped_adapter=a.shipped_adapter,
            out_dir=a.out, steps=a.steps, lr=a.lr, kl_beta=a.kl_beta,
        )
    issues = verify_private_output_dir(a.out)
    report["privacy_audit_issues"] = issues
    meta_path = a.out / "consolidation_report.json"
    fd = os.open(str(meta_path), os.O_WRONLY | os.O_CREAT | os.O_TRUNC | os.O_NOFOLLOW, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
        f.write("\n")
    print(json.dumps(report, indent=2), flush=True)
    return 1 if issues else 0


if __name__ == "__main__":
    raise SystemExit(main())
