#!/usr/bin/env python3
"""Knowledge distillation and exact analytical RLVR (Verifiable Reward Policy Optimization) for Obuntu S1.

Why exact analytical RLVR instead of noisy Monte Carlo rollouts?
S1's action space is discrete and small (8 routes, ~762 intents), and every outcome has an exact
verifiable reward:
  - Gold route != act:
      +1.0 for picking the gold route
      -false_act_pen for routing to act with a non-'none' intent (the real-world misfire cost)
  - Gold route == act:
      +1.0 for picking route=act, +1.5 for picking route=act AND gold intent
      -wrong_act_pen for picking route=act AND any wrong non-'none' intent
      -unsafe_pen if gold action is confirm-class and model puts mass on a safe action
Because we have the exact categorical distributions pi_route(r|x) and pi_intent(i|x), the expected
reward E_{r,i ~ pi}[R(r, i, y)] can be computed in closed form with zero sampling variance and
differentiated directly, anchored with KL(pi || pi_ref) to the frozen Stage-1 reference model to
prevent forgetting and preserve calibration.
"""
from __future__ import annotations

import pathlib
from typing import Any, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F


def kl_to_teacher(student_logits: torch.Tensor, teacher_logits: torch.Tensor, temp: float = 2.0) -> torch.Tensor:
    """Standard temperature-scaled KL(p_teacher || p_student) * T^2."""
    t = float(temp)
    s_log = F.log_softmax(student_logits.float() / t, dim=-1)
    t_prob = F.softmax(teacher_logits.float() / t, dim=-1)
    return F.kl_div(s_log, t_prob, reduction="batchmean") * (t * t)


def s1_kd_loss(
    student_out: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    teacher_out: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    temp: float = 2.0,
) -> torch.Tensor:
    """Weighted multi-head KL distillation across (route, perception, job, intent)."""
    sr, sp, sj, si = student_out
    tr, tp, tj, ti = teacher_out
    return (
        kl_to_teacher(sr, tr, temp)
        + 0.5 * kl_to_teacher(sp, tp, temp)
        + 0.3 * kl_to_teacher(sj, tj, temp)
        + kl_to_teacher(si, ti, temp)
    )


def rlvr_expected_reward_loss(
    logits: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    ref_logits: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    y_route: torch.Tensor,
    y_intent: torch.Tensor,
    y_confirm: torch.Tensor,
    safe_intent_mask: torch.Tensor,
    *,
    act_route_id: int,
    none_intent_id: int,
    false_act_pen: float = 3.0,
    wrong_act_pen: float = 2.5,
    unsafe_pen: float = 6.0,
    kl_beta: float = 0.25,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Exact expected-reward RLVR objective with KL anchor to frozen Stage-1 reference logits.

    Minimizing this loss maximizes:
        E_{r, i ~ pi_theta}[R(r, i, y)] - kl_beta * KL(pi_theta || pi_ref)

    Args:
        logits: (route, perc, job, intent) current policy logits [B, C].
        ref_logits: (route, perc, job, intent) frozen Stage-1 reference logits [B, C].
        y_route: [B] gold route ids.
        y_intent: [B] gold intent ids.
        y_confirm: [B] bool tensor, True when the gold act row is non-safe (confirm-class).
        safe_intent_mask: [N_intent] bool tensor, True for safe action ids (excludes 'none').
    """
    lr, lp, lj, li = logits
    rr, rp, rj, ri = ref_logits

    pr = F.softmax(lr.float(), dim=-1)
    pi = F.softmax(li.float(), dim=-1)

    bsz = lr.size(0)
    idx = torch.arange(bsz, device=lr.device)

    p_gold_route = pr[idx, y_route]
    p_act = pr[:, act_route_id]
    p_none_int = pi[:, none_intent_id]
    p_non_none_int = 1.0 - p_none_int
    p_gold_int = pi[idx, y_intent]

    is_act = (y_route == act_route_id)
    is_non_act = ~is_act

    # Expected reward for non-act rows: reward gold route, strongly penalize false_act (act + non-none intent)
    r_non_act = p_gold_route - false_act_pen * (p_act * p_non_none_int)

    # Expected reward for act rows: reward act + gold intent, penalize wrong_act & unsafe_misroute
    p_wrong_int = (p_non_none_int - p_gold_int).clamp(min=0.0)
    p_safe_int = (pi * safe_intent_mask.float().unsqueeze(0)).sum(dim=-1)
    confirm_f = y_confirm.float()
    r_act = (
        0.5 * p_act
        + 1.5 * (p_act * p_gold_int)
        - wrong_act_pen * (p_act * p_wrong_int)
        - unsafe_pen * confirm_f * (p_act * p_safe_int)
    )

    exp_reward = torch.where(is_act, r_act, r_non_act).mean()

    # Exact forward KL(pi_theta || pi_ref) keeps policy anchored to Stage 1
    def _kl(cur: torch.Tensor, ref: torch.Tensor) -> torch.Tensor:
        log_cur = F.log_softmax(cur.float(), dim=-1)
        log_ref = F.log_softmax(ref.float(), dim=-1)
        cur_p = log_cur.exp()
        return (cur_p * (log_cur - log_ref)).sum(dim=-1).mean()

    kl = _kl(lr, rr) + 0.5 * _kl(lp, rp) + 0.3 * _kl(lj, rj) + _kl(li, ri)
    loss = -exp_reward + kl_beta * kl

    stats = {
        "exp_reward": float(exp_reward.detach()),
        "kl": float(kl.detach()),
        "p_false_act": float((p_act * p_non_none_int)[is_non_act].mean().detach()) if bool(is_non_act.any()) else 0.0,
        "p_wrong_act": float((p_act * p_wrong_int)[is_act].mean().detach()) if bool(is_act.any()) else 0.0,
    }
    return loss, stats


def build_safe_intent_mask(intents: Sequence[str], acts: dict[str, Any], device: torch.device) -> torch.Tensor:
    """Boolean mask [len(intents)]: True for action ids marked safety=='safe' (False for 'none' and confirm)."""
    mask = [
        (name != "none") and (name in acts) and (acts[name].get("safety", "safe") == "safe")
        for name in intents
    ]
    return torch.tensor(mask, dtype=torch.bool, device=device)


@torch.no_grad()
def compute_teacher_logits(
    models: Sequence[nn.Module],
    texts: Sequence[str],
    tok: Any,
    max_len: int,
    device: torch.device,
    bs: int = 128,
) -> dict[str, torch.Tensor]:
    """Run one or more teacher models over texts and return averaged float16 CPU logits per head."""
    for m in models:
        m.eval()
    acc: list[list[torch.Tensor]] = [[], [], [], []]
    for i in range(0, len(texts), bs):
        chunk = list(texts[i : i + bs])
        enc = tok(chunk, padding=True, truncation=True, max_length=max_len, return_tensors="pt")
        ids = enc["input_ids"].to(device)
        mask = enc["attention_mask"].to(device)
        summed = None
        for m in models:
            out = m(ids, mask)
            if summed is None:
                summed = [t.float() for t in out]
            else:
                for k in range(4):
                    summed[k].add_(out[k].float())
        assert summed is not None
        inv_n = 1.0 / len(models)
        for k in range(4):
            acc[k].append((summed[k] * inv_n).half().cpu())
    return {
        "route": torch.cat(acc[0], dim=0),
        "perception": torch.cat(acc[1], dim=0),
        "job": torch.cat(acc[2], dim=0),
        "intent": torch.cat(acc[3], dim=0),
    }


def save_teacher_cache(path: pathlib.Path, texts: Sequence[str], logits: dict[str, torch.Tensor]) -> None:
    """Persist teacher logits keyed by text string for offline KD across any student tokenizer."""
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"texts": list(texts), **logits}, path)


def load_teacher_cache(path: pathlib.Path) -> tuple[dict[str, int], dict[str, torch.Tensor]]:
    """Load saved teacher logits and return (text -> row_index, head_tensors)."""
    obj = torch.load(path, map_location="cpu", weights_only=False)
    index = {t: i for i, t in enumerate(obj["texts"])}
    heads = {k: obj[k] for k in ("route", "perception", "job", "intent")}
    return index, heads
