#!/usr/bin/env python3
"""Tests for stream_offload.py: streamed vs resident (Q)LoRA give the same loss and LoRA gradients.

Tiny random Qwen2 (q/k/v bias) and Llama models on CUDA, bf16 and NF4 bases, with and without non-reentrant
gradient checkpointing. Memory is checked too: only the slot pool is resident, nothing leaks across steps,
and remove() gives it back. Everything skips without torch + CUDA + transformers + peft (CI has no GPU).
"""
from __future__ import annotations

import copy
import pathlib
import sys
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

try:
    import torch
    HAVE_CUDA = torch.cuda.is_available()
except Exception:  # noqa: BLE001 - CI has no torch
    HAVE_CUDA = False
try:
    import peft  # noqa: F401
    import transformers  # noqa: F401
    HAVE_HF = True
except Exception:  # noqa: BLE001
    HAVE_HF = False
try:
    import bitsandbytes  # noqa: F401
    HAVE_BNB = True
except Exception:  # noqa: BLE001
    HAVE_BNB = False

if HAVE_CUDA:
    import stream_offload as SO  # noqa: E402

DEV = "cuda:0"
LAYERS = 6


def tiny(arch: str, dtype):
    from transformers import LlamaConfig, LlamaForCausalLM, Qwen2Config, Qwen2ForCausalLM
    torch.manual_seed(0)
    kw = dict(vocab_size=320, hidden_size=128, intermediate_size=256, num_hidden_layers=LAYERS, num_attention_heads=4,
              num_key_value_heads=2, max_position_embeddings=128, tie_word_embeddings=(arch == "qwen2"))
    cfg = Qwen2Config(**kw) if arch == "qwen2" else LlamaConfig(**kw)
    cfg._attn_implementation = "sdpa"
    m = (Qwen2ForCausalLM if arch == "qwen2" else LlamaForCausalLM)(cfg).to(dtype)
    if arch == "qwen2":                      # random biases so the bias tensors are exercised
        with torch.no_grad():
            for layer in m.model.layers:
                for lin in (layer.self_attn.q_proj, layer.self_attn.k_proj, layer.self_attn.v_proj):
                    lin.bias.normal_(0, 0.02)
    m.config.use_cache = False
    return m


def add_lora(model, gc: bool | str):
    from peft import LoraConfig, get_peft_model
    if gc:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": gc == "reentrant"})
        model.enable_input_require_grads()
    torch.manual_seed(1)
    cfg = LoraConfig(r=8, lora_alpha=16, lora_dropout=0.0, target_modules="all-linear", init_lora_weights=False)
    pm = get_peft_model(model, cfg)
    pm.train()
    return pm


def lora_params(pm):
    return {n: p for n, p in pm.named_parameters() if p.requires_grad}


def batch(seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.randint(0, 320, (2, 48), generator=g).to(DEV)


def train_steps(pm, n=3, lr=0.05):
    """n SGD steps; returns per-step losses and the last step's LoRA grads (before the update)."""
    params = list(lora_params(pm).values())
    opt = torch.optim.SGD(params, lr=lr)
    losses, grads = [], {}
    for s in range(n):
        x = batch(s)
        loss = pm(input_ids=x, labels=x).loss
        loss.backward()
        losses.append(float(loss.detach()))
        grads = {k: p.grad.detach().float().clone() for k, p in lora_params(pm).items()}
        opt.step()
        opt.zero_grad(set_to_none=True)
    return losses, grads


def pair(arch: str, base: str, prefetch: int = 1, from_cpu: bool = False):
    """(resident model, streamed model, streamer) built from identical weights."""
    ref = tiny(arch, torch.bfloat16)
    st_src = copy.deepcopy(ref)
    ref = ref.to(DEV)
    if base == "nf4":
        SO.quantize_nf4_(ref.model.layers, DEV)
    prepare = (lambda layer: SO.quantize_nf4_(layer, DEV)) if base == "nf4" else None
    if not from_cpu:
        st_src = st_src.to(DEV)
    streamer = SO.stream_layers(st_src, SO.find_decoder_layers(st_src), prefetch=prefetch, device=DEV, prepare=prepare)
    return ref, st_src, streamer


@unittest.skipUnless(HAVE_CUDA and HAVE_HF, "needs CUDA + transformers + peft")
class StreamedMatchesResident(unittest.TestCase):
    def check(self, arch, base, gc, prefetch=1, from_cpu=False, rtol=0.0, atol=0.0):
        ref, st_model, streamer = pair(arch, base, prefetch, from_cpu)
        pr, ps = add_lora(ref, gc), add_lora(st_model, gc)
        from peft import get_peft_model_state_dict, set_peft_model_state_dict
        set_peft_model_state_dict(ps, get_peft_model_state_dict(pr))
        lr_, gr = train_steps(pr)
        ls, gs = train_steps(ps)
        self.assertGreater(streamer.stats["fetches"], 0)
        for a, b in zip(lr_, ls):
            self.assertAlmostEqual(a, b, delta=atol + rtol * abs(a), msg=f"{arch}/{base} gc={gc} losses {lr_} vs {ls}")
        self.assertEqual(gr.keys(), gs.keys())
        for k in gr:
            torch.testing.assert_close(gs[k], gr[k], rtol=rtol, atol=atol, msg=lambda m: f"{k}: {m}")
        return streamer

    def test_bf16_gc(self):
        self.check("qwen2", "bf16", gc=True)

    def test_bf16_no_gc(self):
        self.check("llama", "bf16", gc=False)

    def test_bf16_reentrant_gc(self):
        self.check("qwen2", "bf16", gc="reentrant")

    def test_prefetch_0_and_2(self):
        for pf in (0, 2):
            with self.subTest(prefetch=pf):
                self.check("llama", "bf16", gc=True, prefetch=pf)

    @unittest.skipUnless(HAVE_BNB, "needs bitsandbytes")
    def test_nf4_gc_from_cpu(self):
        s = self.check("qwen2", "nf4", gc=True, from_cpu=True)
        self.assertTrue(all(r.is_param or r.attr in ("absmax", "code", "offset") for refs in s.refs for r in refs))

    @unittest.skipUnless(HAVE_BNB, "needs bitsandbytes")
    def test_nf4_no_gc(self):
        self.check("llama", "nf4", gc=False, from_cpu=True)

    def test_eval_no_grad(self):
        ref, st_model, _ = pair("qwen2", "bf16")
        ref.eval(), st_model.eval()
        x = batch(7)
        with torch.no_grad():
            torch.testing.assert_close(st_model(input_ids=x).logits, ref(input_ids=x).logits, rtol=0, atol=0)


@unittest.skipUnless(HAVE_CUDA and HAVE_HF, "needs CUDA + transformers + peft")
class Memory(unittest.TestCase):
    def test_slots_only_no_leak_and_remove(self):
        torch.cuda.synchronize()
        m0 = torch.cuda.memory_allocated()
        ref = tiny("llama", torch.bfloat16).to(DEV)
        layer_bytes = sum(p.numel() * p.element_size() for p in ref.model.layers[0].parameters())
        resident = torch.cuda.memory_allocated() - m0
        del ref
        torch.cuda.empty_cache()
        m0 = torch.cuda.memory_allocated()
        model = tiny("llama", torch.bfloat16)                          # on the CPU
        streamer = SO.stream_layers(model, SO.find_decoder_layers(model), prefetch=1, device=DEV)
        streamed = torch.cuda.memory_allocated() - m0
        # 6 layers resident vs 2 slots: at least 4 layers' weights saved
        self.assertGreaterEqual(resident - streamed, 0.95 * (LAYERS - 2) * layer_bytes, (resident, streamed))
        pm = add_lora(model, gc=True)
        train_steps(pm, n=1)                 # warm-up: cuBLAS workspaces etc. are allocated on the first step
        torch.cuda.synchronize()
        after_setup = torch.cuda.memory_allocated()
        for _ in range(3):
            train_steps(pm, n=1)
            torch.cuda.synchronize()
            self.assertEqual(torch.cuda.memory_allocated(), after_setup)  # no per-step allocations kept
        slots = sum(s.numel() for s in streamer.slots)
        streamer.remove(device="cpu")
        torch.cuda.synchronize()
        self.assertEqual(after_setup - torch.cuda.memory_allocated(), slots)
        # the weights are intact after remove(): same logits as a fresh resident copy
        ref = tiny("llama", torch.bfloat16)
        x = batch(3).cpu()
        with torch.no_grad():
            pm.eval()
            pm.to("cpu")
            with pm.disable_adapter():
                torch.testing.assert_close(pm(input_ids=x).logits, ref(input_ids=x).logits, rtol=0, atol=0)

    def test_two_forwards_one_backward_raises(self):
        model = tiny("llama", torch.bfloat16)
        SO.stream_layers(model, SO.find_decoder_layers(model), prefetch=1, device=DEV)
        pm = add_lora(model, gc=True)
        a, b = batch(0), batch(1)
        loss = pm(input_ids=a, labels=a).loss + pm(input_ids=b, labels=b).loss
        with self.assertRaises(RuntimeError):
            loss.backward()


@unittest.skipUnless(HAVE_CUDA, "needs CUDA")
class Helpers(unittest.TestCase):
    def test_find_decoder_layers(self):
        if not HAVE_HF:
            self.skipTest("needs transformers")
        m = tiny("llama", torch.bfloat16)
        self.assertEqual(SO.find_decoder_layers(m), list(m.model.layers))

    def test_bandwidth_probe(self):
        r = SO.h2d_bandwidth(16 * 2**20, iters=3)
        self.assertGreater(r["h2d_pinned_gbs"], 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
