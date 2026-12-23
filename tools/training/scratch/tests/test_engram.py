#!/usr/bin/env python3
"""Tests for engram.py: token compression, hash constants, the n-gram hash (against an independent port of
llama.cpp's engram_hash) and the parameter/FLOP accounting (numpy only); the gate, the injection into an HF
Llama, sparse and host-RAM table training, state_dict round trips and the llama.cpp tensor layout (skip without
torch/transformers)."""
from __future__ import annotations

import contextlib
import io
import json
import math
import pathlib
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import engram as E  # noqa: E402

try:
    import torch
    HAVE_TORCH = True
except Exception:  # noqa: BLE001
    HAVE_TORCH = False
try:
    import transformers  # noqa: F401
    HAVE_HF = HAVE_TORCH
except Exception:  # noqa: BLE001
    HAVE_HF = False
try:
    import tokenizers  # noqa: F401
    HAVE_TOKENIZERS = True
except Exception:  # noqa: BLE001
    HAVE_TOKENIZERS = False

U64 = (1 << 64) - 1


def small_cfg(**kw) -> E.EngramConfig:
    base = dict(hidden_size=32, token_map=tuple(range(50)), layers=(1, 2), max_ngram=3, heads=4, head_dim=4,
                rows_per_head=97, pad_id=0, seed=3)
    base.update(kw)
    return E.EngramConfig(**base)


def llama_cpp_engram_hash(tokens, cfg: E.EngramConfig, layer: int) -> list[list[int]]:
    """Port of llama_model_deepseek41::engram_hash for one sequence fed from position 0: uint64 arithmetic, the
    pad token for every shift that reaches before the sequence start."""
    lay = cfg.layout
    mult, primes, offs = lay.multipliers[layer], lay.primes[layer], lay.offsets[layer]
    out = []
    for i, tok in enumerate(tokens):
        toks = [cfg.token_map[tok]] + [cfg.token_map[tokens[i - s]] if i - s >= 0 else lay.pad
                                       for s in range(1, cfg.max_ngram)]
        rolling = (toks[0] * mult[0]) & U64
        row = [0] * cfg.n_cols
        for o in range(1, cfg.max_ngram):
            rolling ^= (toks[o] * mult[o]) & U64
            for h in range(cfg.heads):
                col = (o - 1) * cfg.heads + h
                row[col] = rolling % primes[col] + offs[col]
        out.append(row)
    return out


class TokenMapTests(unittest.TestCase):
    def test_normaliser_follows_the_reference_pipeline(self):
        self.assertEqual(E.normalise_token_text(" The"), "the")
        self.assertEqual(E.normalise_token_text("Caf\u00e9"), "cafe")             # NFD + combining marks dropped
        self.assertEqual(E.normalise_token_text("\uff21\uff22"), "ab")             # NFKC folds full-width letters
        self.assertEqual(E.normalise_token_text("a \t\n b"), "a b")
        for ws in (" ", "\n", "  \n\t", "\r\n"):
            self.assertEqual(E.normalise_token_text(ws), " ", repr(ws))            # whitespace-only stays one space
        self.assertEqual(E.normalise_token_text("\u0301"), "")                     # a lone combining mark

    def test_tokens_that_normalise_alike_share_an_id(self):
        texts = ["the", " the", "The", " THE", "\n", " ", "x", "\u0301", "\ufffd", "\ufffd"]
        tmap, n = E.build_token_map(texts, raw=list("abcdefgh") + ["r1", "r2"])
        self.assertEqual(tmap[:4], [0, 0, 0, 0])
        self.assertEqual(tmap[4], tmap[5])                    # newline and space
        self.assertEqual(tmap[7], 3)                          # empty after normalising: keyed by its own text
        self.assertNotEqual(tmap[8], tmap[9])                 # partial UTF-8: keyed by the vocabulary string
        self.assertEqual(n, max(tmap) + 1)
        self.assertEqual(sorted(set(tmap)), list(range(n)))   # ids are dense, in order of first appearance
        loose, _ = E.build_token_map(["\ufffd", "\ufffd"])
        self.assertNotEqual(loose[0], loose[1])               # without raw strings they stay distinct

    @unittest.skipUnless(HAVE_TOKENIZERS, "tokenizers not installed")
    def test_normaliser_matches_the_tokenizers_pipeline_of_the_reference(self):
        from tokenizers import Regex, normalizers
        sentinel = "\ue000"
        ref = normalizers.Sequence([
            normalizers.NFKC(), normalizers.NFD(), normalizers.StripAccents(), normalizers.Lowercase(),
            normalizers.Replace(Regex(r"[ \t\r\n]+"), " "), normalizers.Replace(Regex(r"^ $"), sentinel),
            normalizers.Strip(), normalizers.Replace(sentinel, " ")])
        samples = [" The", "Caf\u00e9", "\uff21\uff22", "a \t\n b", " ", "\n\n", "\u0301", "\u00a0x\u00a0", "\u2028y",
                   "\x1cz\x1c", "\u03a3\u03a3", "\u0130", "\u00df", "na\u00efve r\u00e9sum\u00e9", "\u1e9e", "\u0915\u093e",
                   "x\u0085", "\t tab", "A\u030aB"]
        samples += [chr(c) for c in range(1, 0x250)] + [" " + chr(c) + "A" for c in range(0x370, 0x400)]
        for s in samples:
            self.assertEqual(E.normalise_token_text(s), ref.normalize_str(s), repr(s))


class LayoutTests(unittest.TestCase):
    def test_primes_are_distinct_primes_from_the_requested_size(self):
        primes = E.engram_primes(2, 3, 4, 100)
        flat = [p for layer in primes for p in layer]
        self.assertEqual((len(primes), len(primes[0])), (2, 8))
        self.assertEqual(len(set(flat)), len(flat))
        self.assertTrue(all(p >= 100 and all(p % d for d in range(2, math.isqrt(p) + 1)) for p in flat))
        self.assertEqual(primes[0][:4], [101, 103, 107, 109])
        self.assertEqual(primes[0][4:], [113, 127, 131, 137])     # the next order continues past the used primes
        self.assertEqual(E.engram_primes(1, 2, 2, 7), [[7, 11]])  # a prime size is taken as it is

    def test_multipliers_are_odd_bounded_and_reproducible(self):
        cvocab = 3000
        mult = E.engram_multipliers([1, 3], 3, cvocab, seed=5)
        self.assertEqual(mult, E.engram_multipliers([1, 3], 3, cvocab, seed=5))
        self.assertNotEqual(mult[0], mult[1])
        self.assertNotEqual(mult, E.engram_multipliers([1, 3], 3, cvocab, seed=6))
        for m in (m for row in mult for m in row):
            self.assertEqual(m % 2, 1)
            self.assertLess((cvocab - 1) * m, 2 ** 63)            # id * multiplier never leaves int64

    def test_layout_puts_every_head_back_to_back_in_one_table(self):
        cfg = small_cfg()
        lay = cfg.layout
        flat_p = [p for row in lay.primes for p in row]
        flat_o = [o for row in lay.offsets for o in row]
        self.assertEqual(flat_o[0], 0)
        self.assertEqual([o + p for o, p in zip(flat_o, flat_p)][:-1], flat_o[1:])
        self.assertEqual(lay.rows, sum(flat_p))
        self.assertEqual(cfg.table_params(), lay.rows * cfg.head_dim)
        self.assertEqual((cfg.n_cols, cfg.mem_dim), (8, 32))
        self.assertEqual(E.EngramConfig.from_dict(cfg.to_dict()), cfg)
        self.assertEqual(E.EngramConfig.from_dict(cfg.to_dict()).layout, lay)

    def test_rows_for_table_params(self):
        rows = E.rows_for_table_params(2e6, 2, 3, 8, 16)
        cfg = small_cfg(hidden_size=256, heads=8, head_dim=16, rows_per_head=rows)
        self.assertGreaterEqual(cfg.table_params(), 2e6)
        self.assertLess(cfg.table_params(), 1.05 * 2e6)          # 32 distinct primes just above the request

    def test_rejects_bad_configs(self):
        for kw in ({"layers": (2, 1)}, {"layers": (1, 1)}, {"layers": ()}, {"max_ngram": 1}, {"pad_id": 50},
                   {"heads": 0}, {"rows_per_head": 1}, {"conv_kernel": -1}):
            with self.assertRaises(ValueError, msg=str(kw)):
                small_cfg(**kw)


class HashTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(0)
        self.tmap = tuple(int(v) for v in rng.integers(0, 37, size=50))      # a real many-to-one compression
        self.cfg = small_cfg(token_map=self.tmap, pad_id=2)
        self.ids = rng.integers(0, 50, size=(3, 17))

    def test_deterministic_and_inside_each_heads_bucket_range(self):
        lay = self.cfg.layout
        for layer in range(2):
            rows = E.ngram_rows_np(self.ids, self.cfg, layer)
            self.assertEqual(rows.shape, (3, 17, 8))
            self.assertEqual(rows.dtype, np.int64)
            self.assertTrue(np.array_equal(rows, E.ngram_rows_np(self.ids.copy(), self.cfg, layer)))
            lo, hi = np.array(lay.offsets[layer]), np.array(lay.offsets[layer]) + np.array(lay.primes[layer])
            self.assertTrue(((rows >= lo) & (rows < hi)).all())
        self.assertTrue((E.ngram_rows_np(self.ids, self.cfg, 0) < E.ngram_rows_np(self.ids, self.cfg, 1).min()).all())
        self.assertLess(E.ngram_rows_np(self.ids, self.cfg, 1).max(), lay.rows)

    def test_equals_the_llama_cpp_hash(self):
        for layer in range(2):
            rows = E.ngram_rows_np(self.ids, self.cfg, layer)
            for b in range(self.ids.shape[0]):
                self.assertEqual(rows[b].tolist(), llama_cpp_engram_hash(self.ids[b].tolist(), self.cfg, layer))

    def test_equals_the_llama_cpp_hash_at_the_largest_ids(self):
        tmap = tuple(range(60000))
        cfg = small_cfg(token_map=tmap, rows_per_head=500000)
        ids = np.array([[59999, 59998, 59999, 0, 59999, 59999]])
        self.assertEqual(E.ngram_rows_np(ids, cfg, 1)[0].tolist(), llama_cpp_engram_hash(ids[0].tolist(), cfg, 1))

    def test_the_sequence_start_is_padded_with_the_pad_token(self):
        cfg, pad_tok = self.cfg, self.cfg.pad_id
        rows = E.ngram_rows_np(self.ids, cfg, 0)
        padded = np.concatenate([np.full((3, 2), pad_tok), self.ids], axis=1)
        self.assertTrue(np.array_equal(rows, E.ngram_rows_np(padded, cfg, 0)[:, 2:]))
        # position 0: both orders see only pads behind the token, so tokens with one compressed id collide
        same = [i for i in range(50) if self.tmap[i] == self.tmap[7]]
        self.assertGreater(len(same), 1)
        first = E.ngram_rows_np(np.array([[t] for t in same]), cfg, 0)
        self.assertTrue((first == first[0]).all())
        # the bigram columns of position 1 do not depend on what would be two positions back
        a = E.ngram_rows_np(np.array([[5, 9, 11]]), cfg, 0)
        b = E.ngram_rows_np(np.array([[5, 9, 12]]), cfg, 0)
        self.assertTrue(np.array_equal(a[:, :2], b[:, :2]))
        self.assertFalse(np.array_equal(a[:, 2], b[:, 2]))

    def test_feeding_in_pieces_with_prev_equals_one_pass(self):
        cfg = self.cfg
        full = E.ngram_rows_np(self.ids, cfg, 1)
        for cut in (1, 2, 5):
            prev = np.full((3, 2), -1)
            prev[:, max(0, 2 - cut):] = self.ids[:, max(0, cut - 2):cut]
            tail = E.ngram_rows_np(self.ids[:, cut:], cfg, 1, prev=prev)
            self.assertTrue(np.array_equal(tail, full[:, cut:]), cut)

    def test_compression_changes_which_ngrams_collide(self):
        ident = small_cfg(token_map=tuple(range(50)), pad_id=2)
        a, b = next((i, j) for i in range(50) for j in range(i + 1, 50) if self.tmap[i] == self.tmap[j])
        two = np.array([[4, a], [4, b]])
        merged = E.ngram_rows_np(two, self.cfg, 0)
        self.assertTrue(np.array_equal(merged[0], merged[1]))
        plain = E.ngram_rows_np(two, ident, 0)
        self.assertFalse(np.array_equal(plain[0, 1], plain[1, 1]))


class AccountingTests(unittest.TestCase):
    def test_table_parameters_cost_lookups_not_flops(self):
        cfg = small_cfg(hidden_size=256, heads=8, head_dim=16, rows_per_head=20000)
        acc = E.account_config(cfg, 5_000_000)
        dense = 2 * (256 * 512 + 2 * 256)
        self.assertEqual(acc["engram_dense_params"], dense)
        self.assertEqual(acc["flop_params"], 5_000_000 + dense)
        self.assertEqual(acc["table_params"], cfg.layout.rows * 16)
        self.assertEqual(acc["total_params"], acc["flop_params"] + acc["table_params"])
        self.assertEqual(acc["lookups_per_token"], 2 * 16)
        self.assertEqual(acc["table_values_per_token"], 2 * 256)
        self.assertEqual(acc["train_flops_per_token"], 6.0 * acc["flop_params"])
        self.assertEqual(acc["infer_flops_per_token"], 2.0 * acc["flop_params"])
        # a table twice the size changes neither FLOPs figure, and the lookup estimate stays far below 1% of them
        big = E.account_config(small_cfg(hidden_size=256, heads=8, head_dim=16, rows_per_head=40000), 5_000_000)
        self.assertGreater(big["table_params"], 1.9 * acc["table_params"])
        self.assertEqual(big["train_flops_per_token"], acc["train_flops_per_token"])
        self.assertEqual(big["table_train_flops_per_token_est"], 12.0 * 512)
        self.assertLess(big["table_train_flops_per_token_est"] / big["train_flops_per_token"], 1e-3)
        self.assertEqual(acc["table_bytes"]["bfloat16"] * 2, acc["table_bytes"]["float32"])

    def test_variants_change_the_dense_count(self):
        d = 64
        gated = small_cfg(hidden_size=d).dense_params_per_layer()
        self.assertEqual(gated, 32 * 2 * d + 2 * d)
        self.assertEqual(small_cfg(hidden_size=d, gate=False).dense_params_per_layer(), 32 * d)
        self.assertEqual(small_cfg(hidden_size=d, conv_kernel=4).dense_params_per_layer(), gated + 4 * d + d)


def tiny_llama(vocab=50, d=32, layers=3, ffn=64):
    from transformers import LlamaConfig, LlamaForCausalLM
    return LlamaForCausalLM(LlamaConfig(
        vocab_size=vocab, hidden_size=d, intermediate_size=ffn, num_hidden_layers=layers, num_attention_heads=4,
        num_key_value_heads=2, max_position_embeddings=64, rms_norm_eps=1e-5, tie_word_embeddings=True,
        bos_token_id=1, eos_token_id=2, pad_token_id=0))


@unittest.skipUnless(HAVE_TORCH, "torch not installed")
class TorchHashAndLayerTests(unittest.TestCase):
    def test_torch_hash_equals_numpy(self):
        rng = np.random.default_rng(1)
        cfg = small_cfg(token_map=tuple(int(v) for v in rng.integers(0, 40, size=50)), pad_id=3)
        lay = cfg.layout
        ids = rng.integers(0, 50, size=(4, 12))
        t = lambda v: torch.tensor(v, dtype=torch.long)  # noqa: E731
        rows = E.ngram_rows(t(ids), t(cfg.token_map), t(lay.multipliers), t(lay.primes), t(lay.offsets), lay.pad, cfg.heads)
        self.assertEqual(tuple(rows.shape), (2, 4, 12, 8))
        for layer in range(2):
            self.assertTrue(np.array_equal(rows[layer].numpy(), E.ngram_rows_np(ids, cfg, layer)))
        prev = np.array([[-1, 7], [3, 4], [-1, -1], [9, 9]])
        rows = E.ngram_rows(t(ids), t(cfg.token_map), t(lay.multipliers), t(lay.primes), t(lay.offsets), lay.pad, cfg.heads,
                            t(prev))
        self.assertTrue(np.array_equal(rows[1].numpy(), E.ngram_rows_np(ids, cfg, 1, prev=prev)))

    def test_gate_shape_range_and_formula(self):
        torch.manual_seed(0)
        cfg = small_cfg()
        layer = E.EngramLayer(cfg)
        h, e = torch.randn(2, 5, 32), torch.randn(2, 5, cfg.mem_dim)
        key, value = layer.kv(e).split(32, dim=-1)
        g = layer.gate(h, key)
        self.assertEqual(tuple(g.shape), (2, 5, 1))
        self.assertTrue(bool(((g > 0) & (g < 1)).all()))
        rms = lambda x: x / torch.sqrt((x * x).mean(-1, keepdim=True) + 1e-5)  # noqa: E731
        dot = (rms(h) * rms(key)).sum(-1, keepdim=True) / math.sqrt(32)
        want = torch.sigmoid(torch.sign(dot) * torch.sqrt(dot.abs().clamp_min(1e-6)))
        self.assertTrue(torch.allclose(g, want, atol=1e-6))
        out = layer(h, e)
        self.assertEqual(tuple(out.shape), (2, 5, 32))
        self.assertTrue(torch.allclose(out, h + g * value, atol=1e-6))
        # a hidden state that agrees with the key opens the gate, the opposite one closes it
        self.assertGreater(layer.gate(key, key).min().item(), 0.9)
        self.assertLess(layer.gate(-key, key).max().item(), 0.1)

    def test_ungated_and_conv_variants(self):
        torch.manual_seed(0)
        h, e = torch.randn(2, 9, 32), torch.randn(2, 9, 32)
        plain = E.EngramLayer(small_cfg(gate=False))
        self.assertEqual(tuple(plain.kv.weight.shape), (32, 32))
        self.assertTrue(torch.allclose(plain(h, e), h + plain.kv(e), atol=1e-6))
        conv = E.EngramLayer(small_cfg(conv_kernel=4))
        base = E.EngramLayer(small_cfg())
        base.load_state_dict({k: v for k, v in conv.state_dict().items() if not k.startswith("conv")})
        self.assertTrue(torch.equal(conv(h, e), base(h, e)))              # the conv starts as the identity
        torch.nn.init.normal_(conv.conv_weight, std=0.5)
        full = conv(h, e)
        self.assertFalse(torch.allclose(full, base(h, e), atol=1e-4))
        e2 = e.clone()
        e2[:, 6:] += 1.0                                                  # the conv is causal
        self.assertTrue(torch.allclose(conv(h, e2)[:, :6], full[:, :6], atol=1e-6))
        self.assertFalse(torch.allclose(conv(h, e2)[:, 6:], full[:, 6:], atol=1e-4))


@unittest.skipUnless(HAVE_HF, "torch/transformers not installed")
class EngramLlamaTests(unittest.TestCase):
    def build(self, host=False, seed=0, dtype=None, **kw):
        torch.manual_seed(seed)
        cfg = small_cfg(**kw)
        return E.EngramLlama(tiny_llama(), cfg, host_table=host, **({"table_dtype": dtype} if dtype else {})).eval()

    def ids(self, b=2, t=10, seed=0):
        return torch.randint(0, 50, (b, t), generator=torch.Generator().manual_seed(seed))

    def test_forward_shape_and_the_memory_changes_the_logits(self):
        m = self.build()
        x = self.ids()
        with torch.no_grad():
            out = m(x).logits
            self.assertEqual(tuple(out.shape), (2, 10, 50))
            for layer in m.engram:
                layer.kv.weight[32:].zero_()                    # value rows: no memory reaches the stream
            plain = m(x).logits
            m._mem = torch.zeros(2, 2, 10, 32)                  # what the hooks need to let a bare lm call through
            self.assertTrue(torch.allclose(plain, m.lm(input_ids=x).logits, atol=1e-6))
            m._mem = None
        self.assertFalse(torch.allclose(out, plain, atol=1e-4))
        with self.assertRaises(RuntimeError):
            m.lm(input_ids=x)                                   # the blocks refuse to run without the memory

    def test_injection_is_at_the_input_of_the_chosen_blocks(self):
        m = self.build(layers=(1,))
        x = self.ids()
        seen = {}
        m.lm.model.layers[1].register_forward_hook(lambda mod, args, out: seen.setdefault("in", args[0]))
        m.lm.model.layers[0].register_forward_hook(lambda mod, args, out: seen.setdefault("out0", out))
        with torch.no_grad():
            m(x)
            out0 = seen["out0"][0] if isinstance(seen["out0"], tuple) else seen["out0"]
            e = m.table(m.rows(x)).flatten(-2)[0]
            self.assertTrue(torch.allclose(seen["in"], m.engram[0](out0, e), atol=1e-6))

    def test_causal_and_prev_continues_a_sequence(self):
        m = self.build()
        x = self.ids(t=12)
        y = x.clone()
        y[:, 8] = (y[:, 8] + 1) % 50
        with torch.no_grad():
            a, b = m(x).logits, m(y).logits
            self.assertTrue(torch.allclose(a[:, :8], b[:, :8], atol=1e-5))
            self.assertFalse(torch.allclose(a[:, 8:], b[:, 8:], atol=1e-4))
            rows = m.rows(x)
            self.assertTrue(torch.equal(m.rows(x[:, 5:], prev=x[:, 3:5]), rows[:, :, 5:]))

    def test_sparse_training_moves_only_the_looked_up_rows(self):
        m = self.build().train()
        acc = E.account(m)
        self.assertEqual(acc["backbone_params"], sum(p.numel() for p in m.lm.parameters()))
        self.assertEqual(acc["flop_params"], sum(p.numel() for p in m.dense_parameters()))
        self.assertEqual(acc["table_params"], m.table.weight.numel())
        self.assertEqual(acc["total_params"], sum(p.numel() for p in m.parameters()))
        dense = torch.optim.AdamW(m.dense_parameters(), lr=1e-2)
        table = E.TableAdam(m)
        x = self.ids(b=2, t=6)
        before = m.table.weight.detach().clone()
        loss = torch.nn.functional.cross_entropy(m(x[:, :-1]).logits.reshape(-1, 50), x[:, 1:].reshape(-1))
        loss.backward()
        self.assertTrue(m.table.weight.grad.is_sparse)
        torch.nn.utils.clip_grad_norm_(m.dense_parameters(), 1.0)
        dense.step()
        table.step(5e-2)
        touched = torch.unique(m.rows(x[:, :-1]))
        moved = (m.table.weight.detach() != before).any(dim=1).nonzero().flatten()
        self.assertTrue(set(moved.tolist()) <= set(touched.tolist()))
        self.assertGreater(len(moved), 0.9 * len(touched))
        self.assertLess(len(touched), m.table.weight.shape[0] // 4)
        table.zero_grad()
        self.assertIsNone(m.table.weight.grad)

    def test_host_table_takes_the_same_steps_as_sparse_adam(self):
        dev, host = self.build(host=False).train(), self.build(host=True).train()
        self.assertTrue(torch.equal(dev.table.weight, host.table.weight))
        moved = self.build(host=True).half()                         # the host table ignores device and dtype moves
        self.assertEqual(moved.lm.model.embed_tokens.weight.dtype, torch.float16)
        self.assertEqual(moved.table.weight.dtype, torch.float32)
        self.assertTrue(torch.equal(moved.table.weight, host.table.weight))
        t_dev, t_host = E.TableAdam(dev), E.TableAdam(host)
        start = host.table.weight.clone()
        for step in range(4):
            x = self.ids(b=2, t=9, seed=step)
            for m, t in ((dev, t_dev), (host, t_host)):
                loss = torch.nn.functional.cross_entropy(m(x[:, :-1]).logits.reshape(-1, 50), x[:, 1:].reshape(-1))
                t.zero_grad()                                        # after the forward, as the training loops do
                m.zero_grad()
                loss.backward()
                t.step(1e-2)
            self.assertTrue(torch.allclose(dev.table.weight, host.table.weight, atol=1e-6), step)
            self.assertFalse(torch.equal(host.table.weight, start))
            start = host.table.weight.clone()
        self.assertFalse(host.table._pending)
        self.assertEqual(host.table.host_bytes(), 3 * 4 * host.table.weight.numel())
        st = t_host.state_dict()
        self.assertEqual(st["t"], 4)
        fresh = self.build(host=True)
        t2 = E.TableAdam(fresh)
        t2.load_state_dict(st)
        self.assertIs(fresh.table.m, st["m"])
        with torch.no_grad():
            host.eval()(self.ids())
        self.assertFalse(host.table._pending)                        # nothing is kept without a gradient

    def test_host_table_accumulates_scales_and_skips_bad_gradients(self):
        one, two = self.build(host=True).train(), self.build(host=True).train()
        xa, xb = self.ids(seed=1), self.ids(seed=2)
        def la(m, x):
            return torch.nn.functional.cross_entropy(m(x[:, :-1]).logits.reshape(-1, 50), x[:, 1:].reshape(-1))
        (la(one, torch.cat([xa, xb])) * 2).backward()                # one forward over both batches (mean of 2 -> x2)
        la(two, xa).backward()
        la(two, xb).backward()                                       # two forwards, one step
        self.assertTrue(one.table.step(1e-2))
        self.assertTrue(two.table.step(1e-2))
        self.assertTrue(torch.allclose(one.table.weight, two.table.weight, atol=1e-6))
        self.assertFalse(one.table.step(1e-2))                       # nothing pending
        la(one, xa).backward()
        one.table.zero_grad()                                        # a backpropagated gradient can be dropped
        self.assertFalse(one.table.step(1e-2))
        scaled, ref = self.build(host=True).train(), self.build(host=True).train()
        (la(scaled, xa) * 64).backward()
        la(ref, xa).backward()
        scaled.table.step(1e-2, grad_scale=64.0)
        ref.table.step(1e-2)
        self.assertTrue(torch.allclose(scaled.table.weight, ref.table.weight, atol=1e-6))
        before = ref.table.weight.clone()
        (la(ref, xa) * float("inf")).backward()
        self.assertFalse(ref.table.step(1e-2))
        self.assertTrue(torch.equal(ref.table.weight, before))

    def test_state_dict_round_trip_between_device_and_host_tables(self):
        src = self.build(seed=1)
        with torch.no_grad():
            src.table.weight.add_(torch.randn_like(src.table.weight) * 0.05)
        x = self.ids()
        sd = src.state_dict()
        for key in ("table.weight", "token_map", "multipliers", "primes", "offsets", "engram.0.kv.weight",
                    "engram.1.q_weight", "engram.1.k_weight", "lm.model.embed_tokens.weight"):
            self.assertIn(key, sd)
        with torch.no_grad():
            want = src(x).logits
            for host in (False, True):
                dst = self.build(host=host, seed=7)
                self.assertFalse(torch.allclose(dst(x).logits, want, atol=1e-4))
                dst.load_state_dict(sd)
                self.assertTrue(torch.allclose(dst(x).logits, want, atol=1e-6), host)
                back = self.build(seed=9)
                back.load_state_dict(dst.state_dict())
                self.assertTrue(torch.allclose(back(x).logits, want, atol=1e-6), host)
            half = self.build(host=True, seed=7, dtype=torch.bfloat16)
            half.load_state_dict(sd)
            self.assertEqual(half.table.weight.dtype, torch.bfloat16)
            self.assertEqual(half.table.host_bytes(), 2 * half.table.weight.numel())
            self.assertLess(float((half(x).logits - want).abs().max()), 0.05)
        with self.assertRaises(ValueError):
            E.EngramLlama(tiny_llama(), small_cfg(), table_dtype=torch.bfloat16)   # needs host_table=True
        with self.assertRaises(ValueError):
            E.EngramLlama(tiny_llama(), small_cfg(layers=(1, 3)))                 # block 3 does not exist
        with self.assertRaises(ValueError):
            E.EngramLlama(tiny_llama(), small_cfg(hidden_size=64))

    def test_a_reduced_precision_host_table_still_trains(self):
        m = self.build(host=True, dtype=torch.float16).train()
        x = self.ids()
        before = m.table.weight.clone()
        loss = torch.nn.functional.cross_entropy(m(x[:, :-1]).logits.reshape(-1, 50), x[:, 1:].reshape(-1))
        loss.backward()
        self.assertTrue(m.table.step(1e-2))
        self.assertEqual(m.table.weight.dtype, torch.float16)
        self.assertEqual(m.table.m.dtype, torch.float32)
        self.assertTrue(bool((m.table.weight != before).any()))

    def test_llama_cpp_layout_reproduces_the_module(self):
        """build_engram of llama.cpp's deepseek41 with hc_mult = 1, computed from the exported tensors and the
        ported engram_hash, gives the block input the module produces."""
        m = self.build(seed=2)
        cfg = m.cfg
        with torch.no_grad():
            for layer in m.engram:
                layer.q_weight.uniform_(0.5, 1.5)
                layer.k_weight.uniform_(0.5, 1.5)
        meta, tensors = E.llama_cpp_export(m, arch="llama")
        self.assertEqual(meta["llama.ple.layers"], [1, 2])
        self.assertEqual((meta["llama.ple.ngram_size"], meta["llama.ple.heads_per_ngram"]), (3, 4))
        self.assertEqual(meta["llama.embedding_length_per_layer_input"], 4)
        self.assertEqual(len(meta["llama.ple.layer_multipliers"]), 2 * 3)
        self.assertEqual(len(meta["llama.ple.head_offsets"]), 2 * 8)
        self.assertEqual(len(meta["llama.ple.head_vocab_sizes"]), 2 * 8)
        self.assertEqual(meta["llama.engram.token_map"], list(cfg.token_map))
        self.assertEqual(tuple(tensors["per_layer_token_embd.weight"].shape), (cfg.layout.rows, 4))
        self.assertEqual(tuple(tensors["blk.1.engram_kv.weight"].shape), (64, 32))
        self.assertEqual(tuple(tensors["blk.2.engram_gate.weight"].shape), (32,))
        x = self.ids(b=1, t=9)
        torch.manual_seed(5)
        h = torch.randn(1, 9, 32)
        table = tensors["per_layer_token_embd.weight"]
        n_cols = meta["llama.ple.heads_per_ngram"] * (meta["llama.ple.ngram_size"] - 1)
        for e, il in enumerate(meta["llama.ple.layers"]):
            ids = torch.tensor(llama_cpp_engram_hash(x[0].tolist(), cfg, e))            # [T, n_cols]
            self.assertEqual(ids.shape[1], n_cols)
            rows = table[ids].reshape(9, -1)                                            # get_rows + reshape
            kv = rows @ tensors[f"blk.{il}.engram_kv.weight"].T
            key, value = kv[:, :32], kv[:, 32:]
            rms = lambda v: v / torch.sqrt((v * v).mean(-1, keepdim=True) + cfg.norm_eps)  # noqa: E731
            dot = (rms(h[0]) * rms(key) * tensors[f"blk.{il}.engram_gate.weight"]).sum(-1, keepdim=True) / math.sqrt(32)
            mag = torch.sqrt(dot.abs().clamp(min=1e-6))
            sign = torch.where(dot < 0, -1.0, 1.0)
            want = h[0] + value * torch.sigmoid(mag * sign)
            with torch.no_grad():
                got = m.engram[e](h, m.table(m.rows(x)).flatten(-2)[e])[0]
            self.assertTrue(torch.allclose(got, want, atol=1e-5), il)
        with self.assertRaises(ValueError):
            E.llama_cpp_export(self.build(conv_kernel=4))
        with self.assertRaises(ValueError):
            E.llama_cpp_export(self.build(gate=False))
        with self.assertRaises(ValueError):
            E.llama_cpp_export(self.build(max_ngram=5))                # 2 layers x 5 multipliers > 8


@unittest.skipUnless(HAVE_HF, "torch/transformers not installed")
class ExperimentSmoke(unittest.TestCase):
    """engram_experiment.py end to end on CPU: every arm spends one FLOPs budget, then the report."""

    def test_arms_spend_the_same_budget(self):
        import engram_experiment as X
        import shard_corpus as SC
        with tempfile.TemporaryDirectory() as td:
            tmp = pathlib.Path(td)
            docs = [("document number %d: " % i) + "lorem ipsum dolor sit amet " * (1 + i % 7) for i in range(400)]
            (tmp / "d.jsonl").write_text("\n".join(json.dumps({"text": d}) for d in docs) + "\n", encoding="utf-8")
            with contextlib.redirect_stdout(io.StringIO()):
                SC.main(["shard", "--out", str(tmp / "shards"), "--tokenizer", "byte", "--shard_tokens", "4000",
                         "--workers", "0", "--min_chars", "1", "--source", f"web=jsonl:{tmp / 'd.jsonl'}"])
            man, out = str(tmp / "shards" / "manifest.json"), str(tmp / "exp")
            cfg = ["--d", "32", "--heads", "4", "--kv-heads", "2", "--ffn", "48", "--small-layers", "2", "--seq-len", "16",
                   "--bs", "4", "--small-tokens", "1920", "--warmup-frac", "0.1", "--evals", "4", "--val-batches", "1",
                   "--final-val-batches", "2", "--device", "cpu"]
            eng = ["--arm", "engram", "--engram-layers", "1", "--hash-heads", "2", "--head-dim", "4", "--table-mult", "1"]
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(X.main(["run", man, out, "--arm", "dense", *cfg]), 0)
                self.assertEqual(X.main(["run", man, out, "--arm", "dense", "--layers", "3", *cfg]), 0)
                self.assertEqual(X.main(["run", man, out, *eng, *cfg]), 0)
                self.assertEqual(X.main(["run", man, out, *eng, "--match-flops", "tokens", "--host-table",
                                         "--table-dtype", "bfloat16", "--conv-kernel", "4", *cfg]), 0)
                self.assertEqual(X.main(["run", man, out, *eng, "--no-gate", "--table-lr-mult", "1", *cfg]), 0)
                self.assertEqual(X.main(["run", man, out, *eng, "--ffn-multiple", "8", "--save", *cfg]), 0)
                self.assertEqual(X.main(["run", man, out, "--arm", "dense", "--seed", "1", "--save", *cfg]), 0)
            res = {r["arm"]: r for r in X.load_results(out)}
            saved = [r for r in X.load_results(out) if r["arm"] == "engram-x1-ffn8x-at1-h2x4n3"]
            self.assertEqual(saved[0]["ffn"], 40)                   # 42 rounded down to a multiple of 8
            run_dir = pathlib.Path(out) / "seed0" / "engram-x1-ffn8x-at1-h2x4n3"
            blob = torch.load(run_dir / "engram.pt", weights_only=False)
            self.assertEqual(blob["ffn"], 40)
            self.assertEqual(E.EngramConfig.from_dict(blob["config"]).head_dim, 4)
            self.assertTrue((run_dir / "hf-backbone" / "config.json").is_file())
            self.assertTrue((pathlib.Path(out) / "seed1" / "dense" / "hf-pretrained" / "config.json").is_file())
            res = {r["arm"]: r for r in X.load_results(out) if r["seed"] == 0 and r["arm"] != "engram-x1-ffn8x-at1-h2x4n3"}
            names = ["dense", "dense-L3", "engram-x1-at1-h2x4n3", "engram-x1-at1-nogate-lr1-h2x4n3",
                     "engram-x1-tokens-at1-conv4-h2x4n3-host-bfloat16"]
            self.assertEqual(sorted(res), names)
            dense, deep, eng_ffn, plain, eng_tok = (res[n] for n in names)
            budget = dense["budget_flops"]
            self.assertEqual(dense["flops"], budget)
            self.assertEqual(dense["flop_params"], E.llama_params(257, 32, 48, 2, 4, 2))
            for r in res.values():                                  # no arm exceeds the budget; all use nearly all of it
                self.assertLessEqual(r["flops"], budget * (1 + 1e-9), r["arm"])
                self.assertGreater(r["flops"], 0.9 * budget, r["arm"])
                self.assertTrue(r["curve"][-1]["final"])
                self.assertTrue(math.isfinite(r["val_loss"]))
            # ffn matching: a narrower FFN pays for the projections, so tokens and per-token FLOPs match the baseline
            self.assertEqual((eng_ffn["ffn"], eng_ffn["tokens"]), (42, dense["tokens"]))
            self.assertLessEqual(eng_ffn["flop_params"], dense["flop_params"])
            self.assertGreater(eng_ffn["flop_params"], 0.99 * dense["flop_params"])
            self.assertEqual(eng_ffn["account"]["engram_dense_params"], 16 * 64 + 64)
            self.assertAlmostEqual(eng_ffn["table_params"] / dense["flop_params"], 1.0, delta=0.05)
            self.assertEqual(eng_ffn["total_params"], eng_ffn["flop_params"] + eng_ffn["table_params"])
            self.assertEqual(eng_ffn["table_host_mb"], 0)
            # token matching: the same backbone, fewer tokens
            self.assertEqual(eng_tok["ffn"], 48)
            self.assertGreater(eng_tok["flop_params"], dense["flop_params"])
            self.assertLess(eng_tok["tokens"], dense["tokens"])
            self.assertGreater(eng_tok["table_host_mb"], 0)
            self.assertLess(plain["account"]["engram_dense_params"], eng_ffn["account"]["engram_dense_params"])
            self.assertEqual(deep["layers"], 3)
            self.assertLess(deep["tokens"], dense["tokens"])
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                self.assertEqual(X.main(["report", out]), 0)
            self.assertIn("| dense | 2 | 48 |", buf.getvalue())
            self.assertIn("| engram-x1-at1-h2x4n3 | 2 | 42 |", buf.getvalue())
            rep = json.loads((tmp / "exp" / "report.json").read_text())
            self.assertEqual([e["arm"] for e in rep["arms"]][:2], ["dense", "dense-L3"])
            self.assertIsNone(rep["arms"][0]["vs_dense"])
            self.assertEqual(len(rep["arms"][2]["vs_dense"]), 1)

    def test_param_formula_and_ffn_matching(self):
        lm = tiny_llama(vocab=50, d=32, layers=3, ffn=64)
        self.assertEqual(E.llama_params(50, 32, 64, 3, 4, 2), sum(p.numel() for p in lm.parameters()))
        self.assertEqual(E.ffn_for_equal_flops(704, 256, 6, 2 * (256 * 512 + 512)), 646)
        self.assertEqual(E.ffn_for_equal_flops(704, 256, 6, 0), 704)
        self.assertEqual(E.ffn_for_equal_flops(704, 256, 6, 2 * (256 * 512 + 512), multiple=32), 640)
        with self.assertRaises(ValueError):
            E.ffn_for_equal_flops(8, 256, 1, 10 ** 7)


@unittest.skipUnless(HAVE_HF, "torch/transformers not installed")
class TrainerEngram(unittest.TestCase):
    """s2_sharded_pretrain.py with OBUNTU_S2_ENGRAM_TABLE_MULT: sizing, pause/resume, outputs and refusals."""

    ENV = {"OBUNTU_S2_TOTAL_TOKENS": str(6 * 2 * 16), "OBUNTU_S2_BS": "2", "OBUNTU_S2_ACCUM": "1",
           "OBUNTU_S2_SEQ_LEN": "16", "OBUNTU_S2_WARMUP_TOKENS": "32", "OBUNTU_S2_PEAK_LR": "3e-3",
           "OBUNTU_S2_CKPT_MIN": "1000", "OBUNTU_S2_HOLDOUT_SHARDS": "1"}

    def corpus(self, tmp: pathlib.Path) -> pathlib.Path:
        import shard_corpus as SC
        docs = [("document number %d: " % i) + "lorem ipsum dolor sit amet " * (1 + i % 7) for i in range(120)]
        (tmp / "d.jsonl").write_text("\n".join(json.dumps({"text": d}) for d in docs) + "\n", encoding="utf-8")
        with contextlib.redirect_stdout(io.StringIO()):
            SC.main(["shard", "--out", str(tmp / "shards"), "--tokenizer", "byte", "--shard_tokens", "1000",
                     "--workers", "0", "--min_chars", "1", "--source", f"web=jsonl:{tmp / 'd.jsonl'}"])
        return tmp / "shards" / "manifest.json"

    def run_quiet(self, P, *a, **kw) -> int:
        with contextlib.redirect_stdout(io.StringIO()):
            return P.run(*a, **kw)

    def test_ffn_multiple_rounds_the_narrowed_ffn(self):
        import s2_sharded_pretrain as P
        for mult, want in (("0", 106), ("32", 96)):  # small model: no rounding by default
            hp = P.hyperparams(dict(self.ENV, OBUNTU_S2_ENGRAM_TABLE_MULT="0.5", OBUNTU_S2_FFN_MULTIPLE=mult))
            _, extra = P.build_engram_model(257, 0, True, 2, hp, None, None)
            self.assertEqual(extra["ffn"], want)

    def test_pause_and_resume_matches_uninterrupted_run(self):
        import s2_sharded_pretrain as P
        from transformers import LlamaForCausalLM
        plain = E.llama_params(257, 64, 128, 2, 4, 2)
        with tempfile.TemporaryDirectory() as td:
            tmp = pathlib.Path(td)
            man = self.corpus(tmp)
            for host, accum in (("0", "1"), ("1", "2")):
                env = dict(self.ENV, OBUNTU_S2_ENGRAM_TABLE_MULT="0.5", OBUNTU_S2_ENGRAM_HOST_TABLE=host,
                           OBUNTU_S2_ACCUM=accum, OBUNTU_S2_TOTAL_TOKENS=str(6 * 2 * 16 * int(accum)))
                full, split = tmp / f"full{host}", tmp / f"split{host}"
                self.assertEqual(self.run_quiet(P, man, full, env=env, small=True, device="cpu"), 0)
                self.assertEqual(self.run_quiet(P, man, split, env=env, small=True, device="cpu", max_steps=2), 0)
                self.assertFalse((split / "pretrain_metrics.json").exists(), "paused, not finished")
                # the resumed session takes the Engram settings from the checkpoint, not from the environment
                bare = dict(self.ENV, OBUNTU_S2_ACCUM=accum, OBUNTU_S2_TOTAL_TOKENS=env["OBUNTU_S2_TOTAL_TOKENS"])
                self.assertEqual(self.run_quiet(P, man, split, env=bare, small=True, device="cpu"), 0)
                a = torch.load(full / "ckpt.pt", weights_only=False)
                b = torch.load(split / "ckpt.pt", weights_only=False)
                self.assertEqual((a["tokens_seen"], a["step"]), (b["tokens_seen"], 6))
                self.assertIn("table.weight", a["model"])
                for k in a["model"]:
                    torch.testing.assert_close(a["model"][k], b["model"][k], rtol=0, atol=1e-6, msg=k)
                eng = a["extra"]["engram"]
                self.assertEqual((eng["ffn"], eng["host_table"], eng["lr_mult"]), (106, host == "1", 5.0))
                self.assertEqual(eng["config"]["layers"], [1])
                self.assertLessEqual(a["extra"]["n_params"], plain)                 # FLOPs per token are not higher
                self.assertGreater(a["extra"]["n_params"], 0.99 * plain)
                self.assertEqual(a["extra"]["train_flops"], 6.0 * a["extra"]["n_params"] * a["tokens_seen"])
                meta = json.loads((full / "pretrain_metrics.json").read_text())
                self.assertEqual(meta["params"], a["extra"]["n_params"])
                self.assertAlmostEqual(meta["engram"]["table_params"] / plain, 0.5, delta=0.06)   # 16 small primes
                self.assertEqual(meta["engram"]["host_table"], host == "1")
                self.assertTrue(math.isfinite(meta["val_loss"]))
                self.assertFalse((full / "hf-pretrained").exists())               # the backbone alone is not the model
                # hf-backbone/ + engram.pt rebuild the trained model
                saved = torch.load(full / "engram.pt", weights_only=False)
                model = E.EngramLlama(LlamaForCausalLM.from_pretrained(full / "hf-backbone"),
                                      E.EngramConfig.from_dict(saved["config"])).eval()
                missing, unexpected = model.load_state_dict(saved["state_dict"], strict=False)
                self.assertEqual(unexpected, [])
                self.assertTrue(all(k.startswith("lm.") for k in missing))
                for k, v in model.state_dict().items():
                    torch.testing.assert_close(v.float(), a["model"][k].float(), rtol=0, atol=1e-6, msg=k)
            # refusals: no growth with tables, and no tables added to a run that started without them
            grow = dict(self.ENV, OBUNTU_S2_LAYERS="3", OBUNTU_S2_TOTAL_TOKENS=str(12 * 2 * 16))
            with self.assertRaises(SystemExit):
                self.run_quiet(P, man, tmp / "split0", env=grow, small=True, device="cpu")
            self.assertEqual(self.run_quiet(P, man, tmp / "plain", env=self.ENV, small=True, device="cpu", max_steps=2), 0)
            self.assertEqual(torch.load(tmp / "plain" / "ckpt.pt", weights_only=False)["extra"]["n_params"], plain)
            with self.assertRaises(SystemExit):
                self.run_quiet(P, man, tmp / "plain", env=dict(self.ENV, OBUNTU_S2_ENGRAM_TABLE_MULT="1"), small=True,
                               device="cpu")
            self.assertEqual(self.run_quiet(P, man, tmp / "plain", env=self.ENV, small=True, device="cpu"), 0)
            self.assertTrue((tmp / "plain" / "hf-pretrained").exists())


if __name__ == "__main__":
    unittest.main()
