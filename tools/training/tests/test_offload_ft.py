"""offload_ft: block-coordinate full fine-tuning with layer weights streamed from host RAM.

The schedule / partition tests are plain Python. The engine tests need CUDA and compare a tiny random
Llama / Qwen2 against the same model held on the GPU with ordinary autograd (skipped without a GPU).
"""
from __future__ import annotations

import copy
import gc
import pathlib
import sys
import tempfile
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import offload_ft as O  # noqa: E402

try:
    import torch
    import torch.nn.functional as F
    from transformers import (LlamaConfig, LlamaForCausalLM, Qwen2Config, Qwen2ForCausalLM, Qwen3Config,
                              Qwen3ForCausalLM)
    CUDA = torch.cuda.is_available()
except Exception:  # noqa: BLE001 - CI has no torch
    torch = None
    CUDA = False

VOCAB, DIM, LAYERS = 320, 64, 4
LAYER_PARAMS = [("self_attn.q_proj.weight", 4096, 2), ("self_attn.q_proj.bias", 64, 1),
                ("self_attn.k_proj.weight", 2048, 2), ("self_attn.o_proj.weight", 4096, 2),
                ("mlp.gate_proj.weight", 8192, 2), ("mlp.down_proj.weight", 8192, 2),
                ("input_layernorm.weight", 64, 1), ("post_attention_layernorm.weight", 64, 1)]


class ScheduleTests(unittest.TestCase):
    def test_fixed_orders(self) -> None:
        s = O.BlockSchedule(4, "ascending")
        self.assertEqual([s.current] + [s.advance() for _ in range(5)], [0, 1, 2, 3, 0, 1])
        s = O.BlockSchedule(4, "descending")
        self.assertEqual([s.current] + [s.advance() for _ in range(5)], [3, 2, 1, 0, 3, 2])
        self.assertEqual(s.sweep, 1)

    def test_random_visits_every_block_once_per_sweep(self) -> None:
        s = O.BlockSchedule(7, "random", seed=3)
        seq = [s.current] + [s.advance() for _ in range(20)]
        for k in range(3):
            self.assertEqual(sorted(seq[7 * k:7 * k + 7]), list(range(7)))
        self.assertNotEqual(seq[:7], seq[7:14])
        self.assertEqual(seq, (lambda t: [t.current] + [t.advance() for _ in range(20)])(O.BlockSchedule(7, "random", seed=3)))

    def test_state_round_trip(self) -> None:
        a = O.BlockSchedule(6, "random", seed=1)
        for _ in range(8):
            a.advance()
        b = O.BlockSchedule(6, "random", seed=99)
        b.load_state_dict(copy.deepcopy(a.state_dict()))
        self.assertEqual([a.advance() for _ in range(15)], [b.advance() for _ in range(15)])
        with self.assertRaises(ValueError):
            O.BlockSchedule(5, "random").load_state_dict(a.state_dict())
        with self.assertRaises(ValueError):
            O.BlockSchedule(3, "sideways")


class PartitionTests(unittest.TestCase):
    def test_every_parameter_in_exactly_one_block(self) -> None:
        names = sorted(n for n, _, _ in LAYER_PARAMS)
        for g, n_blocks in (("layer", 1), ("sublayer", 2), ("matrix", 5)):
            parts = O.partition_layer(LAYER_PARAMS, g)
            self.assertEqual(len(parts), n_blocks, g)
            self.assertEqual(sorted(n for _, ns in parts for n in ns), names, g)
        attn, mlp = O.partition_layer(LAYER_PARAMS, "sublayer")
        self.assertIn("input_layernorm.weight", attn[1])
        self.assertIn("post_attention_layernorm.weight", mlp[1])
        q = O.partition_layer(LAYER_PARAMS, "matrix")[0]
        self.assertEqual(q[1], ["self_attn.q_proj.weight", "self_attn.q_proj.bias"])   # a bias joins its matrix

    def test_build_blocks_order_and_sizes(self) -> None:
        blocks = O.build_blocks([LAYER_PARAMS] * 3, "sublayer", norm_numel=64, embed=(1000, 64), head=(1000, 64))
        kinds = [b.kind for b in blocks]
        self.assertEqual(kinds, sorted(kinds, key=["embed", "layer", "head"].index))       # bottom to top
        self.assertEqual([b.layer for b in blocks], sorted(b.layer for b in blocks))
        self.assertEqual([b.with_norm for b in blocks if b.kind == "layer"], [False] * 5 + [True])
        total = 3 * sum(k for _, k, _ in LAYER_PARAMS) + 64 + 2 * 1000 * 64
        self.assertEqual(sum(b.numel for b in blocks), total)
        biggest = max(b.numel for b in blocks if b.kind == "layer")
        for kind in ("embed", "head"):
            rows = [b.rows for b in blocks if b.kind == kind]
            self.assertEqual(rows[0][0], 0)
            self.assertEqual(rows[-1][1], 1000)
            self.assertTrue(all(a[1] == b[0] for a, b in zip(rows, rows[1:])))        # contiguous, no overlap
            self.assertTrue(all((b - a) * 64 <= biggest for a, b in rows))            # none bigger than a layer block
        self.assertEqual(len(O.partition_rows(1000, 64, 1, chunks=3)), 3)
        self.assertEqual(O.partition_rows(10, 4, 10**9), [(0, 10)])

    def test_stripe_blocks_cover_every_row_once(self) -> None:
        params = [(n, k, d, k if d == 1 else {4096: 64, 2048: 32, 8192: 128}[k]) for n, k, d in LAYER_PARAMS]
        for d in (0, 3, 5, 64):
            blocks = O.build_blocks([params] * 4, "stripe", norm_numel=64, stripes=d)
            n = d or 4
            self.assertEqual([b.rows for b in blocks], [(s, n) for s in range(n)])
            self.assertTrue(all(b.kind == "stripe" and b.layer == 0 and b.with_norm for b in blocks))
            vec = 4 * sum(k for _, k, dim in LAYER_PARAMS if dim == 1) + 64      # 1-D tensors are in every stripe
            mat = 4 * sum(k for _, k, dim in LAYER_PARAMS if dim == 2)
            self.assertEqual(sum(b.numel - vec for b in blocks), mat)
            for rows in (32, 64, 128, 5):
                cover = [O.stripe_rows(rows, s, n) for s in range(n)]
                self.assertEqual(cover[0][0], 0)
                self.assertEqual(cover[-1][1], rows)
                self.assertTrue(all(a[1] == b[0] for a, b in zip(cover, cover[1:])))
        with self.assertRaises(ValueError):
            O.partition_layer(LAYER_PARAMS, "stripe")

    def test_config_validation(self) -> None:
        O.OffloadConfig().validate()
        for bad in ({"order": "x"}, {"granularity": "x"}, {"optimizer": "sgd"}, {"head": "x"}, {"stripes": -1},
                    {"writeback": "x"}, {"storage_dtype": "float16"}, {"block_steps": 0}, {"master_bits": 8}):
            with self.assertRaises(ValueError):
                O.OffloadConfig(**bad).validate()


def tiny(kind: str, **over):
    """A tiny random LM on the CPU: Llama (untied head, no biases), Qwen2 (tied head, q/k/v biases) or
    Qwen3 (tied head, q/k norms inside the attention)."""
    torch.manual_seed(0)
    kw = dict(vocab_size=VOCAB, hidden_size=DIM, intermediate_size=128, num_hidden_layers=LAYERS,
              num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=128)
    kw.update(over)
    if kind == "llama":
        m = LlamaForCausalLM(LlamaConfig(**kw, tie_word_embeddings=False))
    elif kind == "qwen3":
        m = Qwen3ForCausalLM(Qwen3Config(**kw, head_dim=kw["hidden_size"] // kw["num_attention_heads"],
                                         tie_word_embeddings=True))
    else:
        m = Qwen2ForCausalLM(Qwen2Config(**kw, tie_word_embeddings=True))
    with torch.no_grad():                      # larger weights than the 0.02 init, so gradients are not all tiny
        for n, p in m.named_parameters():
            if p.dim() >= 2:
                p.mul_(3.0)
            elif "bias" in n:
                p.normal_(0, 0.05)
            else:
                p.add_(torch.randn_like(p) * 0.1)
    return m.eval()


def batch(seed: int = 0, b: int = 3, t: int = 24, vocab: int = VOCAB):
    g = torch.Generator().manual_seed(seed)
    x = torch.randint(0, vocab, (b, t), generator=g)
    y = x.clone()
    y[:, :8] = -100                             # masked "prompt"
    att = torch.ones_like(x)
    att[1, t - 5:] = 0                          # one right-padded row
    y[1, t - 5:] = -100
    return x, y, att


def reference(base, blk, dtype, batches, steps: int = 0, lr: float = 1e-3, clip: float = 1.0):
    """The same model resident on the GPU, only `blk` trainable, HF forward + ordinary autograd.

    Returns (loss of the first batch, [gradients of the first batch], [weights after `steps` AdamW steps]).
    Row blocks: the whole matrix is the leaf and the gradient outside the block's rows is zeroed.
    """
    m = copy.deepcopy(base).to("cuda", dtype)
    m.requires_grad_(False)
    emb, head = m.get_input_embeddings(), m.get_output_embeddings()
    whole = (0, None)
    if blk.kind == "layer":
        named = dict(m.model.layers[blk.layer].named_parameters())
        spans = [(named[n], whole) for n in blk.params]
    elif blk.kind == "stripe":                 # rows of every matrix, every 1-D tensor, in module order
        spans = [(p, O.stripe_rows(p.shape[0], *blk.rows) if p.dim() >= 2 else whole)
                 for layer in m.model.layers for p in layer.parameters()]
        spans = [(p, r) for p, r in spans if r[1] is None or r[1] > r[0]]
    else:
        spans = [(emb.weight if blk.kind == "embed" else head.weight, blk.rows)]
    spans += [(p, whole) for p in m.model.norm.parameters()] if blk.with_norm else []
    params = [p for p, _ in spans]
    for p in params:
        p.data = p.data.float()
        p.requires_grad_(True)
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
    loss0 = grads0 = None
    for i in range(max(1, steps)):
        x, y, att = (t.cuda() for t in batches[i % len(batches)])
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dtype == torch.bfloat16):
            logits = m(inputs_embeds=emb(x).to(dtype), attention_mask=att).logits
        loss = F.cross_entropy(logits[:, :-1].float().reshape(-1, VOCAB), y[:, 1:].reshape(-1), ignore_index=-100)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        for p, (a, z) in spans:
            if z is not None:
                p.grad[:a] = 0
                p.grad[z:] = 0
        if i == 0:
            loss0, grads0 = loss.detach().clone(), [p.grad[a:z].clone() for p, (a, z) in spans]
        if steps:
            torch.nn.utils.clip_grad_norm_(params, clip)
            opt.step()
    return loss0, grads0, [p.data[a:z].clone() for p, (a, z) in spans]


def rel(a, b) -> float:
    return float((a.float() - b.float()).norm() / b.float().norm().clamp_min(1e-12))


def engine(base, **kw):
    kw.setdefault("ce_chunk", 7)                # several chunks and a ragged last one
    kw.setdefault("lr", 1e-3)
    return O.OffloadFT(copy.deepcopy(base), O.OffloadConfig(**kw))


def pick(blocks, n: int = 3):
    """Indexes of the bottom, a middle and the top decoder block, plus the first and last row block if any."""
    lay = [i for i, b in enumerate(blocks) if b.kind in ("layer", "stripe")]
    row = [i for i, b in enumerate(blocks) if b.kind in ("embed", "head")]
    return sorted({lay[0], lay[len(lay) // 2], lay[-1], *(row[:1] + row[-1:])})


@unittest.skipUnless(CUDA, "needs torch + transformers + CUDA")
class EngineTests(unittest.TestCase):
    def tearDown(self) -> None:
        gc.collect()
        torch.cuda.empty_cache()

    def check_grads(self, kind: str, dtype_name: str, tol_loss: float, tol_grad: float, **kw) -> None:
        base = tiny(kind)
        dtype = getattr(torch, dtype_name)
        eng = engine(base, storage_dtype=dtype_name, **kw)
        b = batch()
        for bi in pick(eng.blocks):
            blk = eng.switch_block(bi)
            loss, n = eng.forward_backward(*b)
            ref_loss, ref_grads, _ = reference(base, blk, dtype, [b])
            self.assertEqual(n, int((b[1][:, 1:] != -100).sum()))
            self.assertLess(abs(float(loss) - float(ref_loss)) / float(ref_loss), tol_loss, blk.name)
            self.assertEqual(len(eng._params), len(ref_grads), blk.name)
            for p, g in zip(eng._params, ref_grads):
                self.assertIsNotNone(p.grad, blk.name)
                self.assertEqual(p.grad.dtype, torch.float32)
                self.assertGreater(float(g.norm()), 0.0, blk.name)
                self.assertLess(rel(p.grad, g), tol_grad, f"{kind} {blk.name} {tuple(g.shape)}")
            eng._opt.zero_grad(set_to_none=True)
        eng.close()

    # (a) streamed + block-wise loss and gradients == resident model with only that block trainable
    def test_grads_match_resident_fp32_exact(self) -> None:
        for kind in ("llama", "qwen2", "qwen3"):
            for g in O.GRANULARITIES:
                self.check_grads(kind, "float32", 1e-5, 2e-4, granularity=g, train_embeddings=True,
                                 embed_chunks=3, head="streamed")

    def test_grads_match_resident_bf16(self) -> None:
        for kind in ("llama", "qwen2", "qwen3"):
            for g, head in (("layer", "streamed"), ("sublayer", "resident"), ("matrix", "streamed"),
                            ("stripe", "streamed")):
                self.check_grads(kind, "bfloat16", 5e-3, 5e-2, granularity=g, train_embeddings=True,
                                 embed_chunks=3, head=head)

    def test_streaming_equals_all_resident(self) -> None:
        base, b = tiny("qwen2"), batch()
        out = []
        for kw in ({"stream_buffers": 1}, {"stream_buffers": 2}, {"stream_buffers": 3, "resident_layers": 1},
                   {"resident_layers": LAYERS, "head": "resident"}):
            eng = engine(base, order="ascending", head=kw.pop("head", "streamed"), **kw)
            eng.switch_block(1)
            loss, _ = eng.forward_backward(*b)
            out.append((loss.clone(), [p.grad.clone() for p in eng._params], eng.stream_stats()["copies"]))
            eng.close()
        for loss, grads, _ in out[:-1]:
            self.assertLess(abs(float(loss) - float(out[-1][0])), 1e-5)
            for g, r in zip(grads, out[-1][1]):
                self.assertLess(rel(g, r), 1e-4)
        self.assertGreater(out[0][2], 0)
        self.assertEqual(out[-1][2], 0)             # every layer resident: nothing was streamed

    def test_stripe_blocks_train_every_layer_and_write_back(self) -> None:
        base = tiny("qwen3")
        b = batch()
        for kw in ({"stream_buffers": 2, "head": "streamed"}, {"resident_layers": 2}, {"master_bits": 16}):
            eng = engine(base, granularity="stripe", stripes=4, order="ascending", block_steps=3, lr=1e-2, **kw)
            self.assertEqual([blk.name for blk in eng.blocks], [f"stripe.{s}" for s in range(4)])
            first = float(eng.loss(*b)[0])
            steady = None
            for step in range(12):                  # one sweep: every row of every matrix was active once
                self.assertEqual(eng.active_block.name, f"stripe.{step // 3}")
                eng.forward_backward(*b)
                self.assertEqual(eng.stats["bwd_layers"], LAYERS * (step + 1))      # every layer, every step
                eng.step()
                torch.cuda.synchronize()
                # "<=": garbage of an earlier engine may be collected meanwhile, which only lowers the count
                if step % 3 == 0:                   # first step of a stripe: its AdamW state now exists
                    held = torch.cuda.memory_allocated()
                    steady = steady or held
                    self.assertLessEqual(held, steady + 4096)                       # no growth from stripe to stripe
                elif step % 3 == 1:
                    self.assertLessEqual(torch.cuda.memory_allocated(), held)       # nothing left by a step
            self.assertEqual(eng.schedule.sweep, 1)
            self.assertLess(float(eng.loss(*b)[0]), first - 0.5)
            model = eng.close()
            self.assertTrue(all(not hasattr(m, "_offload_rows") for m in model.modules()))
            trained = dict(model.named_parameters())
            for n, p in base.named_parameters():
                if n.startswith("model.layers.") and p.dim() >= 2:
                    moved = (p.to(torch.bfloat16) != trained[n]).any(dim=1)
                    self.assertTrue(bool(moved.all()), n)          # every output row of every matrix changed
            x, y, att = b
            with torch.no_grad():
                logits = model.float()(input_ids=x, attention_mask=att).logits
            after = F.cross_entropy(logits[:, :-1].reshape(-1, VOCAB), y[:, 1:].reshape(-1), ignore_index=-100)
            self.assertLess(float(after), first - 0.5)             # the plain HF model has the trained weights

    def test_streaming_is_lossless_at_a_size_where_copies_take_time(self) -> None:
        """~75M parameters, 2 x 512 tokens: layer copies no longer finish instantly, so a buffer that is read
        before its copy lands, or overwritten while still in use, shows up as a different loss / gradient."""
        base = tiny("qwen3", vocab_size=8192, hidden_size=768, intermediate_size=3072, num_hidden_layers=8,
                    num_attention_heads=12, num_key_value_heads=4, max_position_embeddings=1024)
        batches = [batch(s, b=2, t=512, vocab=8192) for s in range(3)]
        runs = []
        for kw in ({"resident_layers": 8, "head": "resident"}, {"stream_buffers": 2, "head": "streamed"},
                   {"stream_buffers": 1, "head": "streamed"}, {"stream_buffers": 3, "head": "resident"}):
            eng = O.OffloadFT(copy.deepcopy(base), O.OffloadConfig(order="ascending", block_steps=100, lr=1e-4, **kw))
            eng.switch_block(2)
            losses, evals = [], []
            for i in range(6):                       # several micro-batches back to back, nothing synchronised
                losses.append(eng.forward_backward(*batches[i % 3])[0])
                if i == 0:
                    grads = [p.grad.clone() for p in eng._params]
                eng.step()
                evals.append(eng.loss(*batches[(i + 1) % 3])[0])
            runs.append(([float(v) for v in losses], [float(v) for v in evals], grads))
            eng.close()
        ref_losses, ref_evals, ref_grads = runs[0]
        self.assertTrue(all(5.0 < v < 15.0 for v in ref_losses + ref_evals), ref_losses)   # ~ln(8192) = 9.0
        for losses, evals, grads in runs[1:]:
            for a, b in zip(losses + evals, ref_losses + ref_evals):
                self.assertAlmostEqual(a, b, delta=2e-3)
            for g, r in zip(grads, ref_grads):
                self.assertLess(rel(g, r), 1e-3)

    # (b) K steps on the active block == plain AdamW on that block
    def check_k_steps(self, dtype_name: str, tol: float, **kw) -> None:
        dtype = getattr(torch, dtype_name)
        batches = [batch(s) for s in range(4)]
        for kind in ("llama", "qwen2"):
            base = tiny(kind)
            cfg = dict(storage_dtype=dtype_name, block_steps=100, train_embeddings=True, embed_chunks=2, **kw)
            probe = engine(base, **cfg)
            todo = pick(probe.blocks)
            probe.close()
            for bi in todo:
                eng = engine(base, **cfg)
                blk = eng.switch_block(bi)
                names = eng.active_names
                self.assertEqual(len(names), len(eng._params))
                start = [p.detach().clone() for p in eng._params]
                for i in range(6):
                    eng.forward_backward(*batches[i % 4])
                    eng.step()
                _, _, ref = reference(base, blk, dtype, batches, steps=6)
                for name, p, s, r in zip(names, eng._params, start, ref):
                    if name.endswith("k_proj.bias"):
                        continue        # attention is invariant to a shift of all keys: this gradient is pure noise
                    moved = float((r.float() - s).norm())
                    self.assertGreater(moved, 0.0, blk.name)
                    self.assertLess(float((p.detach() - r.float()).norm()) / moved, tol, f"{kind} {blk.name} {name}")
                eng.close()

    def test_k_steps_match_adamw_fp32_exact(self) -> None:
        self.check_k_steps("float32", 2e-3)
        self.check_k_steps("float32", 2e-3, granularity="stripe", stripes=3)

    def test_k_steps_match_adamw_bf16(self) -> None:
        # Adam normalises every element, so bf16 noise on near-zero gradient elements shows up in the weights
        self.check_k_steps("bfloat16", 0.2, head="streamed")
        self.check_k_steps("bfloat16", 0.2, head="streamed", granularity="stripe", stripes=3)

    def test_update_rule_is_plain_adamw(self) -> None:
        """Given the engine's own gradients, torch.optim.AdamW on a copy of the block lands on the same weights."""
        base = tiny("qwen2")
        batches = [batch(s) for s in range(4)]
        eng = engine(base, block_steps=100, order="ascending", granularity="sublayer", weight_decay=0.1)
        eng.switch_block(3)
        mine = [p.detach().clone().requires_grad_(True) for p in eng._params]
        opt = torch.optim.AdamW([{"params": [p for p in mine if p.dim() >= 2], "weight_decay": 0.1},
                                 {"params": [p for p in mine if p.dim() < 2], "weight_decay": 0.0}], lr=1e-3)
        for i in range(8):
            eng.forward_backward(*batches[i % 4], scale=0.5)
            eng.forward_backward(*batches[(i + 1) % 4], scale=0.5)
            for q, p in zip(mine, eng._params):
                q.grad = p.grad.clone()
            torch.nn.utils.clip_grad_norm_(mine, 1.0)
            opt.step()
            eng.step()
        for q, p in zip(mine, eng._params):
            self.assertEqual(p.dtype, torch.float32)
            torch.testing.assert_close(p.detach(), q.detach(), rtol=1e-6, atol=1e-8)
        eng.close()

    def test_adamw8bit_trains(self) -> None:
        try:
            import bitsandbytes  # noqa: F401
        except Exception:  # noqa: BLE001
            self.skipTest("bitsandbytes not installed")
        base = tiny("llama")
        eng = engine(base, optimizer="adamw8bit", order="descending", block_steps=100)
        b = batch()
        first = float(eng.forward_backward(*b)[0])
        for _ in range(12):
            eng.step()
            last = float(eng.forward_backward(*b)[0])
        self.assertLess(last, first - 0.05)
        eng.close()

    # (c) nothing is left on the GPU by a step; close() frees everything
    def test_memory_returns_to_baseline(self) -> None:
        base = tiny("llama")
        gc.collect()
        torch.cuda.synchronize()
        before = torch.cuda.memory_allocated()
        eng = engine(base, head="streamed", block_steps=100, order="ascending")
        b = batch()
        eng.forward_backward(*b)
        eng.step()                                  # the first step allocates the AdamW state
        torch.cuda.synchronize()
        steady = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        for _ in range(3):
            eng.forward_backward(*b)
            eng.forward_backward(*batch(5))         # accumulation: a second micro-batch
            eng.step()
            torch.cuda.synchronize()
            self.assertEqual(torch.cuda.memory_allocated(), steady)     # nothing is left by a step
        self.assertGreater(torch.cuda.max_memory_allocated(), steady)
        self.assertEqual(eng._ckpt, {})
        self.assertIsNone(eng._head_buf)
        st = eng.streamer
        self.assertEqual(len(st.slots), 2)          # only two layers' worth of frozen weights is on the GPU
        layer_bytes = sum(p.numel() * 2 for p in eng.layers[0].parameters())
        self.assertLess(sum(s.numel() for s in st.slots), 2.2 * layer_bytes)
        self.assertEqual(eng.memory_report()["stream_slot_bytes"], sum(s.numel() for s in st.slots))
        stats = eng.stream_stats()
        self.assertGreater(stats["copies"], 0)
        self.assertGreater(stats["hits"], 0)        # the top layers are re-used at the forward/backward turn
        # host weights: page-locked buffers of the layer's size (no power-of-two rounding)
        self.assertTrue(all(h.is_pinned() for h in st.host) and eng._E_host.is_pinned())
        self.assertTrue(eng.memory_report()["host_pinned_exact"])
        self.assertLess(max(h.numel() for h in st.host), 1.2 * layer_bytes)
        model = eng.close()
        del eng
        gc.collect()
        torch.cuda.synchronize()
        self.assertEqual(torch.cuda.memory_allocated(), before)
        self.assertTrue(all(p.device.type == "cpu" and not p.is_pinned() for p in model.parameters()))

    # (d) stopping the backward at the lowest active block changes nothing
    def test_early_stop_identical_grads(self) -> None:
        base, b = tiny("qwen2"), batch()
        for g in ("layer", "matrix"):
            full = engine(base, granularity=g, early_stop=False)
            fast = engine(base, granularity=g, early_stop=True)
            for bi in pick(full.blocks):
                full.switch_block(bi)
                fast.switch_block(bi)
                l0, _ = full.forward_backward(*b)
                l1, _ = fast.forward_backward(*b)
                self.assertEqual(float(l0), float(l1))
                for p, q in zip(full._params, fast._params):
                    torch.testing.assert_close(q.grad, p.grad, rtol=1e-5, atol=1e-8)
                full._opt.zero_grad(set_to_none=True)
                fast._opt.zero_grad(set_to_none=True)
            self.assertEqual(full.stats["bwd_layers"], LAYERS * full.stats["micro_batches"])
            self.assertLess(fast.stats["bwd_layers"], full.stats["bwd_layers"])   # nothing below the active block ran
            self.assertEqual(fast.stats["fwd_layers"], full.stats["fwd_layers"])
            full.close()
            fast.close()

    def test_accumulation_sums_gradients(self) -> None:
        base = tiny("llama")
        eng = engine(base, order="ascending")
        eng.switch_block(2)
        b0, b1 = batch(0), batch(1)
        eng.forward_backward(*b0, scale=0.5)
        g0 = [p.grad.clone() for p in eng._params]
        eng._opt.zero_grad(set_to_none=True)
        eng.forward_backward(*b1, scale=0.5)
        g1 = [p.grad.clone() for p in eng._params]
        eng._opt.zero_grad(set_to_none=True)
        eng.forward_backward(*b0, scale=0.5)
        eng.forward_backward(*b1, scale=0.5)
        for p, a, c in zip(eng._params, g0, g1):
            torch.testing.assert_close(p.grad, a + c, rtol=1e-5, atol=1e-8)
        eng.close()

    def test_block_switch_writes_back_and_schedule(self) -> None:
        base = tiny("qwen2")
        eng = engine(base, order="ascending", block_steps=2, train_embeddings=True, embed_chunks=2, lr=1e-2)
        names, b = [], batch()
        frozen_before = eng.streamer.host[LAYERS - 1].clone()
        for _ in range(2 * len(eng.blocks)):
            blk = eng.active_block
            names.append(blk.name)
            masters = [p.detach().clone() for p in eng._params]
            eng.forward_backward(*b)
            eng.step()
            if eng.active_block is not blk:                         # switched: the old block is in the host weights
                self.assertEqual(eng._block_step, 0)
            elif blk.kind == "layer":
                self.assertTrue(any(not torch.equal(m, p) for m, p in zip(masters, eng._params)))
        self.assertEqual(names, [b.name for b in eng.blocks for _ in range(2)])
        self.assertEqual(eng.schedule.sweep, 1)
        self.assertEqual(eng.global_step, 2 * len(eng.blocks))
        self.assertFalse(torch.equal(eng.streamer.host[LAYERS - 1], frozen_before))   # trained and stored
        model = eng.close()
        trained = {n: p.detach().clone() for n, p in model.named_parameters()}
        changed = [n for n, p in base.named_parameters() if not torch.equal(p.to(torch.bfloat16), trained[n])]
        self.assertEqual(len(changed), len(trained))                 # full fine-tune: every tensor moved
        self.assertIs(model.get_output_embeddings().weight, model.get_input_embeddings().weight)
        x, y, att = b                                                # the returned model is a normal HF model
        with torch.no_grad():
            logits = model.float()(input_ids=x, attention_mask=att).logits
        after = F.cross_entropy(logits[:, :-1].reshape(-1, VOCAB), y[:, 1:].reshape(-1), ignore_index=-100)
        with torch.no_grad():
            logits = copy.deepcopy(base).float()(input_ids=x, attention_mask=att).logits
        start = F.cross_entropy(logits[:, :-1].reshape(-1, VOCAB), y[:, 1:].reshape(-1), ignore_index=-100)
        self.assertLess(float(after), float(start) - 0.1)

    def test_resume_is_exact(self) -> None:
        base = tiny("llama")
        batches = [batch(s) for s in range(5)]

        def run(eng, lo: int, hi: int):
            for i in range(lo, hi):
                eng.forward_backward(*batches[i % 5])
                eng.step()

        for extra in ({"master_bits": 32}, {"master_bits": 16, "writeback": "stochastic"},
                      {"master_bits": 32, "granularity": "stripe", "stripes": 3}):
            kw = dict(order="random", block_steps=3, seed=4, head="streamed", lr=1e-5,
                      **{"granularity": "sublayer", **extra})
            a = engine(base, **kw)
            run(a, 0, 7)                             # mid-block (7 = 2 * 3 + 1), two blocks already written back
            with tempfile.TemporaryDirectory() as d:
                a.save_pretrained(d)
                sd = copy.deepcopy(a.state_dict())
                self.assertEqual((pathlib.Path(d) / O.OffloadFT.RESIDUAL_FILE).exists(), extra["master_bits"] == 32)
                run(a, 7, 14)
                b = O.OffloadFT.from_pretrained(d, O.OffloadConfig(ce_chunk=7, **kw))
            b.load_state_dict(sd)
            self.assertEqual((b.global_step, b._block_step), (7, 1))
            run(b, 7, 14)
            self.assertEqual(a.active_block.name, b.active_block.name)
            for p, q in zip(a._params, b._params):
                torch.testing.assert_close(q, p, rtol=0, atol=1e-7)
            for l in range(LAYERS):                  # frozen weights and, in exact mode, their fp32 residuals
                for (n, _), va, vb in zip(a._lnamed[l], a._hv[l], b._hv[l]):
                    self.assertTrue(torch.equal(vb, va), (extra, l, n))
            self.assertEqual(sorted(map(str, a._lo)), sorted(map(str, b._lo)))
            self.assertEqual(bool(a._lo), extra["master_bits"] == 32)
            for k in a._lo:
                self.assertTrue(torch.equal(b._lo[k], a._lo[k]), (extra, k))
            a.close()
            b.close()

    def test_loss_only_matches_and_leaves_no_grad(self) -> None:
        base, b = tiny("qwen2"), batch()
        eng = engine(base, order="descending")
        ref, _, _ = reference(base, eng.active_block, torch.bfloat16, [b])
        loss, n = eng.loss(*b)
        self.assertLess(abs(float(loss) - float(ref)) / float(ref), 5e-3)
        self.assertTrue(all(p.grad is None for p in eng._params))
        eng.close()
        for kind in ("llama", "qwen2"):              # an active row block: the loss must use its master rows
            eng = engine(tiny(kind), train_embeddings=True, embed_chunks=1, block_steps=100, lr=1e-2)
            want = "head" if kind == "llama" else "embed"            # qwen2 is tied: its embedding is the head
            eng.switch_block(next(i for i, blk in enumerate(eng.blocks) if blk.kind == want))
            before = float(eng.loss(*b)[0])
            for _ in range(3):
                eng.forward_backward(*b)
                eng.step()
            after = float(eng.loss(*b)[0])
            self.assertLess(after, before - 0.05)
            self.assertAlmostEqual(after, float(eng.forward_backward(*b)[0]), places=4)
            eng.close()

    def test_fp32_masters_survive_block_switch(self) -> None:
        """Updates far below half a bf16 step: kept exactly with master_bits=32, rounded away with 16."""
        base, b = tiny("llama"), batch()
        for bits in (32, 16):
            eng = engine(base, order="ascending", block_steps=100, lr=1e-7, master_bits=bits)
            eng.switch_block(1)
            start = [p.detach().clone() for p in eng._params]
            for _ in range(3):
                eng.forward_backward(*b)
                eng.step()
            trained = [p.detach().clone() for p in eng._params]
            self.assertTrue(all(not torch.equal(s, t) for s, t in zip(start, trained)))
            eng.switch_block(2)
            w = eng.layers[1].mlp.gate_proj.weight
            self.assertEqual((w.dtype, w.requires_grad), (torch.bfloat16, False))        # frozen again, bf16
            eng.switch_block(1)
            for s, t, p in zip(start, trained, eng._params):
                if bits == 32:
                    self.assertTrue(torch.equal(p.detach(), t))
                else:                                   # rounded away, except on the few near-zero weights
                    self.assertLess(float((p.detach() != s).float().mean()), 0.02)
                    self.assertGreater(float((p.detach() != t).float().mean()), 0.9)
            self.assertEqual(eng.memory_report()["host_residual_bytes"] > 0, bits == 32)
            eng.close()

    def test_split_join_fp32_is_exact(self) -> None:
        torch.manual_seed(1)
        x = torch.cat([torch.randn(50000) * 0.02, -torch.rand(1000), torch.randn(1000) * 1e3,
                       torch.tensor([0.0, -0.0, 1.0, -1.0, 1e-38, -1e-40, 3e38, 1 + 2.0 ** -9, -(1 + 2.0 ** -9)])]).cuda()
        hi, lo = O.split_fp32(x)
        self.assertEqual((hi.dtype, lo.dtype), (torch.bfloat16, torch.int16))
        self.assertTrue(torch.equal(O.join_fp32(hi, lo).view(torch.int32), x.view(torch.int32)))
        near = x.to(torch.bfloat16).float()
        self.assertTrue(bool(((hi.float() - x).abs() <= (near - x).abs()).all()))      # as close as round-to-nearest
        self.assertTrue(bool((O.split_fp32(near)[1] == 0).all()))                      # bf16 values have no residual

    def test_stochastic_rounding_is_unbiased(self) -> None:
        g = torch.Generator(device="cuda").manual_seed(0)
        x = torch.tensor([1.0 + 2.0 ** -9, -(1.0 + 2.0 ** -10), 3.1415927, -1e-3, 0.0, 2.0], device="cuda")
        r = torch.stack([O.stochastic_round_to_bf16(x, g).float() for _ in range(4000)])
        self.assertEqual(r.dtype, torch.float32)
        ulp = torch.tensor([2.0 ** -7, 2.0 ** -7, 2.0 ** -6, 2.0 ** -17, 1.0, 1.0], device="cuda")
        self.assertTrue(bool(((r - x).abs() < ulp).all()))                  # always one of the two neighbours
        self.assertTrue(bool(((r.mean(0) - x).abs() < 0.05 * ulp).all()))   # and right on average
        self.assertTrue(bool((r[:, 4:] == x[4:]).all()))                    # representable values are untouched
        self.assertGreater(float((x[0].to(torch.bfloat16).float() - x[0]).abs()), 0.0)   # nearest would be biased


if __name__ == "__main__":
    unittest.main()
