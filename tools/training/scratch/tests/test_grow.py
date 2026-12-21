#!/usr/bin/env python3
"""Tests for grow.py: layer plans, equal-FLOPs planning and the re-warm schedule (stdlib); growth operators,
optimizer-state carry and the grow-on-resume path of s2_sharded_pretrain.py (skip without torch/transformers)."""
from __future__ import annotations

import contextlib
import io
import json
import pathlib
import sys
import tempfile
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import grow as G  # noqa: E402
from wsd import WSD  # noqa: E402

try:
    import torch
    import model as M  # noqa: E402
    HAVE_TORCH = True
except Exception:  # noqa: BLE001
    HAVE_TORCH = False
try:
    import transformers  # noqa: F401
    HAVE_HF = HAVE_TORCH
except Exception:  # noqa: BLE001
    HAVE_HF = False


class LayerPlanTests(unittest.TestCase):
    def test_modes(self):
        self.assertEqual(G.layer_plan(6, 10, "stack"), ([0, 1, 2, 3, 4, 5, 0, 1, 2, 3], [False] * 6 + [True] * 4))
        self.assertEqual(G.layer_plan(3, 6, "stack")[0], [0, 1, 2, 0, 1, 2])
        src, added = G.layer_plan(6, 10, "interleave")
        self.assertEqual(src, [0, 0, 1, 1, 2, 3, 3, 4, 4, 5])
        self.assertEqual(added, [False, True, False, True, False, False, True, False, True, False])
        self.assertEqual(G.layer_plan(2, 4, "interleave"), ([0, 0, 1, 1], [False, True, False, True]))
        self.assertEqual(G.layer_plan(2, 3, "random"), ([0, 1, None], [False, False, True]))

    def test_every_old_layer_is_kept_once_as_the_original(self):
        for mode in G.MODES:
            for old, new in ((1, 2), (4, 7), (6, 9), (6, 12), (16, 26)):
                src, added = G.layer_plan(old, new, mode)
                self.assertEqual(len(src), new)
                self.assertEqual(sum(added), new - old, (mode, old, new))
                self.assertEqual([s for s, a in zip(src, added) if not a], list(range(old)), (mode, old, new))

    def test_rejects_bad_requests(self):
        for old, new in ((4, 4), (5, 3), (0, 2)):
            with self.assertRaises(ValueError):
                G.layer_plan(old, new)
        with self.assertRaises(ValueError):
            G.layer_plan(2, 4, "widen")


class FlopsPlanTests(unittest.TestCase):
    def test_three_arms_share_one_budget(self):
        p = G.equal_flops_plan(100, 150, small_tokens=6000, grow_frac=0.25)
        self.assertEqual((p.small_tokens, p.big_tokens, p.grow_at_tokens, p.grown_tokens), (6000, 4000, 1500, 3000))
        self.assertEqual(p.total_tokens, 4500)
        self.assertEqual(set(p.flops().values()), {G.train_flops(100, 6000)})
        self.assertEqual(G.equal_flops_plan(100, 150, budget_flops=p.budget_flops, grow_frac=0.25), p)

    def test_rounding_never_exceeds_the_budget(self):
        p = G.equal_flops_plan(5_770_000, 8_920_000, small_tokens=30_000_000, grow_frac=0.3, round_to=8192)
        for arm, tokens in (("small", p.small_tokens), ("big", p.big_tokens), ("grow", p.grown_tokens)):
            self.assertEqual(tokens % 8192, 0, arm)
        self.assertEqual(p.grow_at_tokens % 8192, 0)
        for arm, f in p.flops().items():
            self.assertLessEqual(f, p.budget_flops, arm)
            self.assertGreater(f, 0.995 * p.budget_flops, arm)
        self.assertGreater(p.total_tokens, p.big_tokens)       # growth sees more tokens than big-from-scratch
        self.assertLess(p.total_tokens, p.small_tokens)

    def test_validation(self):
        with self.assertRaises(ValueError):
            G.equal_flops_plan(100, 150, small_tokens=10, budget_flops=10)
        with self.assertRaises(ValueError):
            G.equal_flops_plan(150, 100, small_tokens=10)
        with self.assertRaises(ValueError):
            G.equal_flops_plan(100, 150, small_tokens=10, grow_frac=1.0)

    def test_cli(self):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            self.assertEqual(G.main(["plan", "--small-params", "100", "--big-params", "150", "--small-tokens", "6000"]), 0)
        self.assertEqual(json.loads(buf.getvalue())["grown_tokens"], 3000)
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            self.assertEqual(G.main(["layers", "2", "4", "--mode", "interleave"]), 0)
        self.assertEqual(json.loads(buf.getvalue())["source"], [0, 0, 1, 1])


class GrownScheduleTests(unittest.TestCase):
    def setUp(self):
        self.old = WSD(peak_lr=1e-3, total_tokens=1000, warmup_tokens=50, decay_frac=0.2, decay="sqrt")

    def test_rewarm_then_stable_then_decay(self):
        s = G.continue_schedule(self.old, grow_at=400, total_tokens=2000, rewarm_tokens=100)
        for t in (0, 25, 50, 200, 399):                       # before growth: exactly the old plan
            self.assertEqual(s.lr_at(t), self.old.lr_at(t))
        ramp = [s.lr_at(t) for t in range(400, 500)]
        self.assertAlmostEqual(ramp[0], 1e-3 * (0.1 + 0.9 / 101))
        self.assertTrue(all(b > a for a, b in zip(ramp, ramp[1:])))
        self.assertLess(ramp[-1], 1e-3)
        self.assertEqual({s.lr_at(t) for t in range(500, 1600)}, {1e-3})      # plateau; decay moved to the new end
        self.assertEqual(s.decay_start, 1600)
        self.assertAlmostEqual(s.lr_at(2000), 0.0, places=12)
        self.assertEqual([s.phase(t) for t in (10, 300, 400, 499, 500, 1700)],
                         ["warmup", "stable", "rewarm", "rewarm", "stable", "decay"])

    def test_defaults_and_no_rewarm(self):
        self.assertEqual(G.continue_schedule(self.old, 400, 2000).rewarm_tokens, 50)       # = the first warmup
        flat = G.continue_schedule(self.old, 400, 2000, rewarm_tokens=0)
        self.assertEqual(flat.lr_at(400), 1e-3)
        self.assertEqual(flat.phase(400), "stable")

    def test_growth_only_from_the_stable_phase(self):
        for bad in (10, 800, 950):                             # warmup, decay start, mid-decay
            with self.assertRaises(ValueError):
                G.continue_schedule(self.old, bad, 2000)
        with self.assertRaises(ValueError):
            G.continue_schedule(self.old, 400, 400)
        with self.assertRaises(ValueError):                    # the re-warm would run into the decay
            G.continue_schedule(self.old, 400, 600, rewarm_tokens=200)

    def test_checkpoint_roundtrip_and_wsd_compatibility(self):
        s = G.continue_schedule(self.old, 400, 2000, rewarm_tokens=100, rewarm_from=0.2)
        d = json.loads(json.dumps(s.to_dict()))
        self.assertEqual(G.GrownWSD.from_dict(d), s)
        plain = WSD.from_dict(d)                                # resume.py / s2_sharded_pretrain.py read it as WSD
        self.assertEqual(plain, self.old.extend(2000))
        self.assertEqual(self.old.problems_resuming(s, 400), [])
        self.assertTrue(self.old.problems_resuming(s, 900))     # the old plan was already decaying
        longer = s.extend(3000)                                 # a grown run can still be extended
        self.assertIsInstance(longer, G.GrownWSD)
        self.assertEqual((longer.grow_at, longer.decay_start), (400, 2400))
        self.assertEqual(s.problems_resuming(longer, 1500), [])


def tiny_llama(layers=2, hidden=32, heads=4, kv=2, inter=48, vocab=97, seed=0):
    from transformers import LlamaConfig, LlamaForCausalLM
    torch.manual_seed(seed)
    cfg = LlamaConfig(vocab_size=vocab, hidden_size=hidden, intermediate_size=inter, num_hidden_layers=layers,
                      num_attention_heads=heads, num_key_value_heads=kv, max_position_embeddings=64,
                      rms_norm_eps=1e-5, rope_theta=10000.0, tie_word_embeddings=True, bos_token_id=1,
                      eos_token_id=2, pad_token_id=0)
    return LlamaForCausalLM(cfg).eval()


def amax(t) -> float:
    return float(t.detach().abs().max())


def perturb(model, seed=1):
    """Stand-in for training: make every parameter (norm gains and biases too) non-trivial."""
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for p in model.parameters():
            p.add_(0.05 * torch.randn(p.shape, generator=g))
    return model


def adam_steps(model, loss_fn, n=3, lr=1e-3):
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    for _ in range(n):
        opt.zero_grad()
        loss_fn(model).backward()
        opt.step()
    return opt


@unittest.skipUnless(HAVE_HF, "torch/transformers not installed")
class LlamaDepthTests(unittest.TestCase):
    def setUp(self):
        self.small = perturb(tiny_llama(layers=2))
        self.ids = torch.randint(3, 97, (2, 12), generator=torch.Generator().manual_seed(3))

    def logits(self, m):
        with torch.no_grad():
            return m(input_ids=self.ids).logits

    def test_shapes_and_param_counts(self):
        per_layer = sum(p.numel() for p in self.small.model.layers[0].parameters())
        for mode in G.MODES:
            big, info = G.grow_llama_depth(self.small, 5, mode=mode)
            self.assertEqual(big.config.num_hidden_layers, 5)
            self.assertEqual(len(big.model.layers), 5)
            self.assertEqual(G.n_params(big), G.n_params(self.small) + 3 * per_layer)
            self.assertEqual((info.params_before, info.params_after), (G.n_params(self.small), G.n_params(big)))
            self.assertEqual(self.logits(big).shape, (2, 12, 97))
            self.assertIs(big.lm_head.weight, big.model.embed_tokens.weight)          # still tied
            self.assertEqual(self.small.config.num_hidden_layers, 2, "the input model is untouched")

    def test_stack_copies_the_trained_layers(self):
        big, info = G.grow_llama_depth(self.small, 4, mode="stack")
        self.assertEqual(info.layer_src, [0, 1, 0, 1])
        old, new = self.small.state_dict(), big.state_dict()
        for i, s in enumerate(info.layer_src):
            for k in ("self_attn.q_proj.weight", "self_attn.o_proj.weight", "mlp.down_proj.weight", "input_layernorm.weight"):
                torch.testing.assert_close(new[f"model.layers.{i}.{k}"], old[f"model.layers.{s}.{k}"], rtol=0, atol=0)
        torch.testing.assert_close(new["model.embed_tokens.weight"], old["model.embed_tokens.weight"], rtol=0, atol=0)
        self.assertFalse(info.exact)
        self.assertEqual(info.reinit, [])
        self.assertGreater(float((self.logits(big) - self.logits(self.small)).abs().max()), 1e-3)

    def test_function_preserving_growth_gives_identical_outputs(self):
        ref = self.logits(self.small)
        for mode in G.MODES:
            for layers in (3, 4, 5):
                big, info = G.grow_llama_depth(self.small, layers, mode=mode, new_block_scale=0.0)
                self.assertTrue(info.exact)
                torch.testing.assert_close(self.logits(big), ref, rtol=0, atol=1e-6, msg=f"{mode} -> {layers}")
                self.assertEqual(len(info.reinit), (2 if mode != "random" else 9) * (layers - 2))

    def test_function_preserving_blocks_still_train(self):
        big, info = G.grow_llama_depth(self.small, 4, mode="stack", new_block_scale=0.0)
        big.train()
        out = big(input_ids=self.ids, labels=self.ids)
        out.loss.backward()
        for i, added in enumerate(info.added):
            if added:
                for k in ("self_attn.o_proj", "mlp.down_proj"):
                    w = big.get_parameter(f"model.layers.{i}.{k}.weight")
                    self.assertEqual(amax(w), 0.0)
                    self.assertGreater(amax(w.grad), 0.0, f"layer {i} {k} gets a gradient")

    def test_state_dict_round_trip(self):
        big, _ = G.grow_llama_depth(self.small, 4, mode="interleave", new_block_scale=0.0)
        with tempfile.TemporaryDirectory() as td:
            torch.save({"model": big.state_dict()}, pathlib.Path(td) / "ckpt.pt")
            sd = torch.load(pathlib.Path(td) / "ckpt.pt", weights_only=False)["model"]
            self.assertEqual(G.count_layers(sd), 4)
            again = type(big)(big.config).eval()
            again.load_state_dict(sd)
            torch.testing.assert_close(self.logits(again), self.logits(big), rtol=0, atol=0)
            big.save_pretrained(td)                               # the HF export path used for GGUF conversion
            from transformers import LlamaForCausalLM
            hf = LlamaForCausalLM.from_pretrained(td).eval()
            self.assertEqual(hf.config.num_hidden_layers, 4)
            torch.testing.assert_close(self.logits(hf), self.logits(self.small), rtol=0, atol=1e-6)

    def test_optimizer_state_copy_and_reset(self):
        self.small.train()
        opt = adam_steps(self.small, lambda m: m(input_ids=self.ids, labels=self.ids).loss, n=3)
        names = dict(self.small.named_parameters())
        for scale, fresh_per_added in ((1.0, 0), (0.0, 2)):
            big, info = G.grow_llama_depth(self.small, 4, mode="stack", new_block_scale=scale)
            new_opt = torch.optim.AdamW(big.parameters(), lr=1e-3)
            self.assertEqual(G.carry_optimizer_state(opt, self.small, new_opt, big, info, "reset"), 0)
            self.assertEqual(len(new_opt.state), 0)
            carried = G.carry_optimizer_state(opt, self.small, new_opt, big, info, "copy")
            n_new = len(list(big.parameters()))
            self.assertEqual(carried, n_new - 2 * fresh_per_added)
            for name, p in big.named_parameters():
                if name in info.reinit:
                    self.assertNotIn(p, new_opt.state)
                    continue
                src = opt.state[names[info.param_src[name]]]
                self.assertEqual(int(new_opt.state[p]["step"]), 3)
                torch.testing.assert_close(new_opt.state[p]["exp_avg"], src["exp_avg"], rtol=0, atol=0)
                torch.testing.assert_close(new_opt.state[p]["exp_avg_sq"], src["exp_avg_sq"], rtol=0, atol=0)
                self.assertIsNot(new_opt.state[p]["exp_avg"], src["exp_avg"])
            loss = big(input_ids=self.ids, labels=self.ids).loss      # the grown model trains with the carried state
            loss.backward()
            new_opt.step()
            self.assertTrue(all(int(s["step"]) in (1, 4) for s in new_opt.state.values()))
        with self.assertRaises(ValueError):
            G.carry_optimizer_state(opt, self.small, new_opt, big, info, "keep")


@unittest.skipUnless(HAVE_HF, "torch/transformers not installed")
class LlamaWidthTests(unittest.TestCase):
    def setUp(self):
        self.small = perturb(tiny_llama(layers=2, hidden=32, heads=4, kv=2, inter=48))
        self.ids = torch.randint(3, 97, (2, 12), generator=torch.Generator().manual_seed(3))

    def test_wider_model_computes_the_same_function(self):
        with torch.no_grad():
            ref = self.small(input_ids=self.ids).logits
        for hidden, inter in ((48, None), (64, 128), (32, 96)):
            torch.manual_seed(5)
            big, info = G.grow_llama_width(self.small, hidden, intermediate_size=inter)
            c = big.config
            self.assertEqual((c.hidden_size, c.head_dim, c.num_attention_heads, c.num_key_value_heads),
                             (hidden, 8, hidden // 8, hidden // 16))
            self.assertEqual(c.intermediate_size, inter or 48 * hidden // 32)
            self.assertGreater(info.params_after, info.params_before)
            self.assertEqual(info.params_after, G.n_params(big))
            self.assertTrue(info.exact)
            with torch.no_grad():
                torch.testing.assert_close(big(input_ids=self.ids).logits, ref, rtol=0, atol=2e-5, msg=str((hidden, inter)))

    def test_new_parameters_get_gradients_and_adam_state_is_padded(self):
        self.small.train()
        opt = adam_steps(self.small, lambda m: m(input_ids=self.ids, labels=self.ids).loss, n=2)
        big, info = G.grow_llama_width(self.small, 48)
        new_opt = torch.optim.AdamW(big.parameters(), lr=1e-3)
        self.assertEqual(G.carry_optimizer_state(opt, self.small, new_opt, big, info, "copy"), len(list(big.parameters())))
        old_q = self.small.model.layers[0].self_attn.q_proj.weight
        new_q = big.model.layers[0].self_attn.q_proj.weight
        m = new_opt.state[new_q]["exp_avg_sq"]
        self.assertEqual(m.shape, new_q.shape)
        torch.testing.assert_close(m[:32, :32], opt.state[old_q]["exp_avg_sq"], rtol=0, atol=0)
        self.assertEqual(amax(m[32:]), 0.0)
        big(input_ids=self.ids, labels=self.ids).loss.backward()
        for name in ("model.embed_tokens.weight", "model.layers.0.self_attn.o_proj.weight", "model.layers.0.mlp.down_proj.weight"):
            w = big.get_parameter(name)
            self.assertEqual(amax(w[..., 32:]) if "embed" in name else amax(w[32:]), 0.0)
            g = w.grad[..., 32:] if "embed" in name else w.grad[32:]
            self.assertGreater(amax(g), 0.0, f"{name}: the zero-initialised entries can learn")
        new_opt.step()

    def test_rejects_sizes_that_break_the_head_layout(self):
        for hidden in (40, 30, 32):
            with self.assertRaises(ValueError):
                G.grow_llama_width(self.small, hidden)


@unittest.skipUnless(HAVE_TORCH, "torch not installed")
class EncoderDepthTests(unittest.TestCase):
    def build(self, arch, cls="MLM", layers=2):
        torch.manual_seed(0)
        cfg = M.EncConfig(vocab=128, d=32, layers=layers, heads=4, ffn=64, max_pos=16, dropout=0.0, arch=arch)
        return perturb((M.MLM if cls == "MLM" else M.Encoder)(cfg)).eval()

    def setUp(self):
        self.ids = torch.randint(5, 128, (2, 10), generator=torch.Generator().manual_seed(3))
        self.att = torch.ones((2, 10), dtype=torch.long)
        self.att[1, 7:] = 0

    def hidden(self, m):
        enc = m.enc if hasattr(m, "enc") else m
        with torch.no_grad():
            return enc(self.ids, self.att)

    def test_shapes_and_param_counts(self):
        for arch in ("v1", "v2"):
            for cls in ("MLM", "Encoder"):
                small = self.build(arch, cls)
                enc = small.enc if cls == "MLM" else small
                per_layer = sum(p.numel() for p in enc.blocks[0].parameters())
                per_layer += sum(p.numel() for p in enc.attn_res[0].parameters()) if enc.attn_res is not None else 0
                big, info = G.grow_encoder_depth(small, 5, mode="stack")
                big_enc = big.enc if cls == "MLM" else big
                self.assertIsInstance(big, type(small))
                self.assertEqual((big_enc.c.layers, len(big_enc.blocks)), (5, 5))
                self.assertEqual(G.n_params(big), G.n_params(small) + 3 * per_layer, (arch, cls))
                self.assertEqual(self.hidden(big).shape, (2, 10, 32))
                self.assertEqual(enc.c.layers, 2)

    def test_v1_function_preserving_growth_gives_identical_outputs(self):
        small = self.build("v1")
        for mode in G.MODES:
            big, info = G.grow_encoder_depth(small, 4, mode=mode, new_block_scale=0.0)
            self.assertTrue(info.exact)
            torch.testing.assert_close(self.hidden(big), self.hidden(small), rtol=0, atol=1e-6, msg=mode)
        plain, info = G.grow_encoder_depth(small, 4, mode="stack")
        self.assertFalse(info.exact)
        self.assertGreater(float((self.hidden(plain) - self.hidden(small)).abs().max()), 1e-3)

    def test_sandwich_norm_preserves_through_the_post_norm_gain(self):
        torch.manual_seed(0)
        cfg = M.EncConfig(vocab=128, d=32, layers=2, heads=4, ffn=64, max_pos=16, dropout=0.0, sandwich_norm=True,
                          qk_norm=True, swiglu=True)                         # v2 blocks without Attention Residuals
        small = perturb(M.MLM(cfg)).eval()
        big, info = G.grow_encoder_depth(small, 4, mode="interleave", new_block_scale=0.0)
        self.assertTrue(info.exact)
        torch.testing.assert_close(self.hidden(big), self.hidden(small), rtol=0, atol=1e-6)
        labels = torch.full_like(self.ids, -100)
        labels[0, 2], labels[1, 4] = self.ids[0, 2], self.ids[1, 4]
        big(self.ids, self.att, labels)[0].backward()
        for i, added in enumerate(info.added):
            if added:
                gain = big.enc.blocks[i].post_ln1.weight
                self.assertEqual(amax(gain), 0.0)
                self.assertGreater(amax(gain.grad), 0.0)
                self.assertGreater(amax(big.enc.blocks[i].proj.weight), 0.0, "inner weights are kept")

    def test_v2_attention_residuals_are_not_exactly_preserved(self):
        small = self.build("v2")
        big, info = G.grow_encoder_depth(small, 4, mode="stack", new_block_scale=0.0)
        self.assertFalse(info.exact, "an added block changes what later Attention Residuals read")
        self.assertTrue(torch.isfinite(self.hidden(big)).all())
        sd = big.state_dict()
        torch.testing.assert_close(sd["enc.attn_res.3.query"], small.state_dict()["enc.attn_res.1.query"], rtol=0, atol=0)

    def test_state_dict_round_trip_and_optimizer_copy(self):
        small = self.build("v1").train()
        labels = torch.full_like(self.ids, -100)
        labels[0, 2], labels[1, 4] = self.ids[0, 2], self.ids[1, 4]
        opt = adam_steps(small, lambda m: m(self.ids, self.att, labels)[0], n=2)
        big, info = G.grow_encoder_depth(small, 3, mode="stack", new_block_scale=0.0)
        new_opt = torch.optim.AdamW(big.parameters(), lr=1e-3)
        carried = G.carry_optimizer_state(opt, small, new_opt, big, info, "copy")
        self.assertEqual(carried, len(list(big.parameters())) - 4)              # proj/fc2 weight+bias of the added block
        big(self.ids, self.att, labels)[0].backward()
        new_opt.step()
        again = M.MLM(big.enc.c)
        again.load_state_dict({k: v.clone() for k, v in big.state_dict().items()})
        torch.testing.assert_close(self.hidden(again.eval()), self.hidden(big.eval()), rtol=0, atol=0)
        self.assertEqual(G.count_layers(big.state_dict(), "enc.blocks."), 3)


@unittest.skipUnless(HAVE_HF, "torch/transformers not installed")
class ContinuationTests(unittest.TestCase):
    """Train small under WSD, grow from a stable-phase step, continue under the re-warmed plan."""

    def run_tokens(self, model, opt, sched, data, start, stop, per_step):
        model.train()
        tokens, lrs, loss = start, [], None
        while tokens < stop:
            lr = sched.lr_at(tokens)
            for g in opt.param_groups:
                g["lr"] = lr
            x = data[(tokens // per_step) % len(data)]
            opt.zero_grad()
            loss = model(input_ids=x, labels=x).loss
            loss.backward()
            opt.step()
            lrs.append(lr)
            tokens += per_step
        return tokens, lrs, float(loss.detach())

    def test_grow_and_continue_with_the_wsd_schedule(self):
        g = torch.Generator().manual_seed(0)
        data = [torch.randint(3, 97, (4, 16), generator=g) for _ in range(4)]      # 4 batches, memorisable
        per_step = 64
        plan = G.equal_flops_plan(1, 2, small_tokens=40 * per_step, grow_frac=0.25, round_to=per_step)
        small = tiny_llama(layers=1)
        old = WSD(peak_lr=3e-3, total_tokens=plan.small_tokens, warmup_tokens=2 * per_step, decay_frac=0.2)
        opt = torch.optim.AdamW(small.parameters(), lr=old.peak_lr)
        tokens, _, loss_small = self.run_tokens(small, opt, old, data, 0, plan.grow_at_tokens, per_step)
        self.assertEqual(old.phase(tokens), "stable")

        big, info = G.grow_llama_depth(small, 2, mode="stack", new_block_scale=0.0)
        with torch.no_grad():
            small.eval(), big.eval()
            torch.testing.assert_close(big(input_ids=data[0]).logits, small(input_ids=data[0]).logits, rtol=0, atol=1e-6)
        new_opt = torch.optim.AdamW(big.parameters(), lr=old.peak_lr)
        G.carry_optimizer_state(opt, small, new_opt, big, info, "copy")
        sched = G.continue_schedule(old, tokens, plan.total_tokens, rewarm_tokens=3 * per_step)
        self.assertEqual(old.problems_resuming(sched, tokens), [])
        end, lrs, loss_big = self.run_tokens(big, new_opt, sched, data, tokens, sched.total_tokens, per_step)
        self.assertEqual(end, plan.total_tokens)
        self.assertLess(lrs[0], 0.5 * old.peak_lr)                      # re-warm
        self.assertEqual(lrs[:3], sorted(lrs[:3]))
        self.assertEqual(max(lrs), old.peak_lr)                         # back on the plateau
        self.assertLess(lrs[-1], 0.5 * old.peak_lr)                     # and decayed at the end
        self.assertLess(loss_big, loss_small)                           # training continued to make progress


@unittest.skipUnless(HAVE_HF, "torch/transformers not installed")
class TrainerGrowthSmoke(unittest.TestCase):
    """s2_sharded_pretrain.py: resuming with a larger OBUNTU_S2_LAYERS grows the checkpoint and carries on."""

    def test_resume_with_more_layers_grows_and_finishes(self):
        import s2_sharded_pretrain as P
        import shard_corpus as SC
        with tempfile.TemporaryDirectory() as td:
            tmp = pathlib.Path(td)
            docs = [("document number %d: " % i) + "lorem ipsum dolor sit amet " * (1 + i % 7) for i in range(240)]
            (tmp / "d.jsonl").write_text("\n".join(json.dumps({"text": d}) for d in docs) + "\n", encoding="utf-8")
            with contextlib.redirect_stdout(io.StringIO()):
                SC.main(["shard", "--out", str(tmp / "shards"), "--tokenizer", "byte", "--shard_tokens", "1000",
                         "--workers", "0", "--min_chars", "1", "--source", f"web=jsonl:{tmp / 'd.jsonl'}"])
            man, out, per_step = tmp / "shards" / "manifest.json", tmp / "run", 2 * 16
            env = {"OBUNTU_S2_TOTAL_TOKENS": str(8 * per_step), "OBUNTU_S2_BS": "2", "OBUNTU_S2_ACCUM": "1",
                   "OBUNTU_S2_SEQ_LEN": "16", "OBUNTU_S2_WARMUP_TOKENS": "32", "OBUNTU_S2_PEAK_LR": "3e-3",
                   "OBUNTU_S2_CKPT_MIN": "1000", "OBUNTU_S2_LAYERS": "2",
                   "OBUNTU_S2_PAUSE_AT_TOKENS": str(3 * per_step)}          # stop the small model at the growth point
            log = io.StringIO()
            with contextlib.redirect_stdout(log):
                self.assertEqual(P.run(man, out, env=env, small=True, device="cpu"), 0)
            self.assertIn("PAUSED at 96/256 tokens", log.getvalue())
            self.assertFalse((out / "pretrain_metrics.json").exists())
            small = torch.load(out / "ckpt.pt", weights_only=False)
            self.assertEqual((G.count_layers(small["model"]), small["tokens_seen"]), (2, 3 * per_step))
            n_small = small["extra"]["n_params"]
            self.assertEqual(small["extra"]["train_flops"], G.train_flops(n_small, 3 * per_step))

            grown_env = dict(env, OBUNTU_S2_LAYERS="4", OBUNTU_S2_TOTAL_TOKENS=str(12 * per_step),
                             OBUNTU_S2_GROW_NEW_SCALE="0", OBUNTU_S2_GROW_OPT="copy",
                             OBUNTU_S2_GROW_REWARM_TOKENS=str(2 * per_step))
            with contextlib.redirect_stdout(log):
                self.assertEqual(P.run(man, out, env=grown_env, small=True, device="cpu", max_steps=1), 0)
            self.assertIn("GREW 2 -> 4 layers at 96 tokens", log.getvalue())
            big = torch.load(out / "ckpt.pt", weights_only=False)
            self.assertEqual((G.count_layers(big["model"]), big["tokens_seen"], big["step"]), (4, 4 * per_step, 4))
            n_big = big["extra"]["n_params"]
            self.assertGreater(n_big, n_small)
            self.assertEqual(big["extra"]["train_flops"],
                             G.train_flops(n_small, 3 * per_step) + G.train_flops(n_big, per_step))
            sched = G.GrownWSD.from_dict(big["sched"])
            self.assertEqual((sched.grow_at, sched.rewarm_tokens, sched.total_tokens), (96, 64, 12 * per_step))
            self.assertEqual(sched.phase(big["tokens_seen"]), "rewarm")

            with contextlib.redirect_stdout(log):                 # a later session: same env, no second growth
                self.assertEqual(P.run(man, out, env=grown_env, small=True, device="cpu"), 0)
            self.assertEqual(log.getvalue().count("GREW"), 1)
            done = json.loads((out / "pretrain_metrics.json").read_text())
            self.assertEqual((done["layers"], done["steps"], done["params"]), (4, 12, n_big))
            self.assertEqual(done["train_flops"], G.train_flops(n_small, 3 * per_step) + G.train_flops(n_big, 9 * per_step))
            self.assertEqual((done["schedule"]["grow_at"], done["schedule"]["rewarm_tokens"]), (96, 64))
            cfg = json.loads((out / "hf-pretrained" / "config.json").read_text())
            self.assertEqual(cfg["num_hidden_layers"], 4)

            with contextlib.redirect_stdout(log):
                with self.assertRaises(SystemExit):              # never shrinks a checkpoint
                    P.run(man, out, env=dict(grown_env, OBUNTU_S2_LAYERS="2"), small=True, device="cpu")
                with self.assertRaises(SystemExit):              # no growth once the decay has started
                    P.run(man, out, env=dict(grown_env, OBUNTU_S2_LAYERS="6"), small=True, device="cpu")


@unittest.skipUnless(HAVE_HF, "torch/transformers not installed")
class ExperimentSmoke(unittest.TestCase):
    """growth_experiment.py end to end on CPU: three arms at one FLOPs budget, then the report."""

    def test_three_arms_spend_the_same_budget(self):
        import growth_experiment as E
        import shard_corpus as SC
        with tempfile.TemporaryDirectory() as td:
            tmp = pathlib.Path(td)
            docs = [("document number %d: " % i) + "lorem ipsum dolor sit amet " * (1 + i % 7) for i in range(400)]
            (tmp / "d.jsonl").write_text("\n".join(json.dumps({"text": d}) for d in docs) + "\n", encoding="utf-8")
            with contextlib.redirect_stdout(io.StringIO()):
                SC.main(["shard", "--out", str(tmp / "shards"), "--tokenizer", "byte", "--shard_tokens", "4000",
                         "--workers", "0", "--min_chars", "1", "--source", f"web=jsonl:{tmp / 'd.jsonl'}"])
            man, out = str(tmp / "shards" / "manifest.json"), str(tmp / "exp")
            cfg = ["--d", "32", "--heads", "4", "--kv-heads", "2", "--ffn", "48", "--small-layers", "1",
                   "--big-layers", "2", "--seq-len", "16", "--bs", "4", "--small-tokens", "1920", "--warmup-frac",
                   "0.1", "--grow-fracs", "0.4", "--evals", "4", "--val-batches", "1", "--final-val-batches", "2",
                   "--device", "cpu"]
            grow = ["--arm", "grow", "--grow-frac", "0.4", "--rewarm-frac", "0.05"]
            with contextlib.redirect_stdout(io.StringIO()):
                with self.assertRaises(SystemExit):                 # a grow arm needs the small arm's checkpoint
                    E.main(["run", man, out, *grow, *cfg])
                self.assertEqual(E.main(["run", man, out, "--arm", "small", *cfg]), 0)
                self.assertEqual(E.main(["run", man, out, "--arm", "big", *cfg]), 0)
                self.assertEqual(E.main(["run", man, out, *grow, "--new-block-scale", "0", "--opt", "copy", *cfg]), 0)
                self.assertEqual(E.main(["run", man, out, *grow, "--mode", "interleave", *cfg]), 0)
            res = {r["arm"]: r for r in E.load_results(out)}
            self.assertEqual(sorted(res), ["big", "grow-interleave-scale1-optreset-at0.4", "grow-stack-scale0-optcopy-at0.4", "small"])
            small, big, fp = res["small"], res["big"], res["grow-stack-scale0-optcopy-at0.4"]
            budget = small["budget_flops"]
            self.assertEqual(small["flops"], budget)
            self.assertEqual((small["layers"], big["layers"], fp["layers"]), (1, 2, 2))
            self.assertEqual((big["params"], fp["params"]), (small["params_big"], small["params_big"]))
            for r in res.values():                                  # no arm exceeds the budget; all use nearly all of it
                self.assertLessEqual(r["flops"], budget * (1 + 1e-9), r["arm"])
                self.assertGreater(r["flops"], 0.9 * budget, r["arm"])
                self.assertTrue(r["curve"][-1]["final"])
                self.assertEqual([round(c["budget_frac"], 2) for c in r["curve"]][-1] > 0.9, True)
            self.assertLess(big["tokens"], fp["tokens"])
            self.assertLess(fp["tokens"], small["tokens"])
            g = fp["growth"]
            self.assertTrue(g["exact"])
            self.assertAlmostEqual(g["val_loss_after"], g["val_loss_before"], places=5)      # function-preserving
            self.assertEqual(g["at_flops"], G.train_flops(small["params"], g["at_tokens"]))
            self.assertEqual(fp["schedule"]["grow_at"], g["at_tokens"])
            plain = res["grow-interleave-scale1-optreset-at0.4"]["growth"]
            self.assertFalse(plain["exact"])
            self.assertEqual(plain["optimizer_tensors_carried"], 0)
            self.assertEqual(fp["curve"][0], small["curve"][0], "the grow arm's first phase is the small arm's run")
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                self.assertEqual(E.main(["report", out]), 0)
            self.assertIn("| small | 1 |", buf.getvalue())
            self.assertIn("grow-stack-scale0-optcopy-at0.4", buf.getvalue())
            rep = json.loads((tmp / "exp" / "report.json").read_text())
            self.assertEqual([e["arm"] for e in rep["arms"]][:2], ["small", "big"])


if __name__ == "__main__":
    unittest.main()
