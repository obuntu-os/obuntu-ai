#!/usr/bin/env python3
"""Unit tests for S1 exact analytical RLVR, soft-label KD, and synthetic trap decontamination."""
from __future__ import annotations

import pathlib
import sys

import torch

ROOT = pathlib.Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "tools" / "training"))
sys.path.insert(0, str(ROOT / "tools" / "datasets"))

import gen_s1_synth  # noqa: E402
import gen_voice_eval  # noqa: E402
import s1_rlvr  # noqa: E402


def test_rlvr_penalizes_false_act_and_unsafe_misroute():
    # 2 routes (0=act, 1=answer), 3 intents (0=none, 1=safe_act, 2=confirm_act)
    lr = torch.tensor([[2.0, -2.0], [2.0, -2.0]], requires_grad=True)   # high p(act) on both
    lp = torch.zeros(2, 3, requires_grad=True)
    lj = torch.zeros(2, 4, requires_grad=True)
    li = torch.tensor([[-2.0, 2.0, -2.0], [-2.0, 2.0, -2.0]], requires_grad=True)  # high p(safe_act) on both
    ref = (lr.detach().clone(), lp.detach().clone(), lj.detach().clone(), li.detach().clone())

    # Row 0: non-act (gold route=1, intent=0) -> severe false_act!
    # Row 1: confirm-class act (gold route=0, intent=2, confirm=True) -> severe unsafe_misroute!
    y_route = torch.tensor([1, 0])
    y_intent = torch.tensor([0, 2])
    y_confirm = torch.tensor([False, True])
    safe_mask = torch.tensor([False, True, False])

    loss, stats = s1_rlvr.rlvr_expected_reward_loss(
        (lr, lp, lj, li),
        ref,
        y_route,
        y_intent,
        y_confirm,
        safe_mask,
        act_route_id=0,
        none_intent_id=0,
        kl_beta=0.1,
    )
    assert stats["exp_reward"] < 0.0
    assert stats["kl"] < 1e-6
    loss.backward()
    # Gradient wrt lr[0, 0] (act on a non-act row) must be positive so descent lowers p(act)
    assert float(lr.grad[0, 0]) > 0.0
    # Gradient wrt lr[0, 1] (gold route) must be negative so descent raises p(answer)
    assert float(lr.grad[0, 1]) < 0.0
    # On confirm-class act row 1, gradient wrt safe intent li[1, 1] must be positive, gold confirm li[1, 2] negative
    assert float(li.grad[1, 1]) > 0.0
    assert float(li.grad[1, 2]) < 0.0


def test_kd_loss_zero_when_equal_and_positive_when_different():
    a = (torch.randn(4, 8), torch.randn(4, 3), torch.randn(4, 7), torch.randn(4, 10))
    assert float(s1_rlvr.s1_kd_loss(a, a, temp=2.0)) < 1e-6
    b = tuple(t + 1.5 * torch.randn_like(t) for t in a)
    assert float(s1_rlvr.s1_kd_loss(a, b, temp=2.0)) > 0.1


def test_synth_wrappers_disjoint_from_voice_eval():
    eval_wraps = set(
        gen_voice_eval.NEG_DEV + gen_voice_eval.NEG_TEST
        + gen_voice_eval.MENTION_DEV + gen_voice_eval.MENTION_TEST
        + gen_voice_eval.PAST_DEV + gen_voice_eval.PAST_TEST
        + gen_voice_eval.HYPO_DEV + gen_voice_eval.HYPO_TEST
    )
    train_wraps = {
        w for _, w in (
            gen_s1_synth.NEG_WRAPS + gen_s1_synth.MENTION_WRAPS
            + gen_s1_synth.PAST_WRAPS + gen_s1_synth.HYPO_WRAPS
            + gen_s1_synth.DICTATE_WRAPS
        )
    }
    assert not (eval_wraps & train_wraps), f"overlap: {eval_wraps & train_wraps}"


def test_strict_decontam_blocks_exact_and_near_duplicate(tmp_path: pathlib.Path):
    eval_dir = tmp_path / "heldout"
    eval_dir.mkdir()
    (eval_dir / "EVAL_ONLY").write_text("eval\n")
    (eval_dir / "test.jsonl").write_text(
        '{"text": "please turn the wifi off right now"}\n'
        '{"text": "don\'t lock the screen"}\n'
    )
    filt = gen_s1_synth.StrictDecontam([eval_dir], jaccard_thresh=0.72)
    assert filt.hit("Please turn the wifi off right now!") == "exact"
    assert filt.hit("please turn the wifi off right now please") is not None
    assert filt.hit("switch into dark mode") is None
