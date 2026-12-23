#!/usr/bin/env python3
"""Tests for the llama.cpp Engram tooling: apply.sh's version guard and idempotence, the shape of the patch, the
tokenizer.ggml.pre inference (stdlib only), and the converter's engram.pt checks (skip without torch/transformers).
The patched build itself is checked against PyTorch by parity.py, which needs a llama.cpp build and is not run here."""
from __future__ import annotations

import json
import pathlib
import re
import subprocess
import sys
import tempfile
import unittest

HERE = pathlib.Path(__file__).resolve().parent
ENGRAM = HERE.parent / "engram"
sys.path.insert(0, str(ENGRAM))
import convert_engram_gguf as C  # noqa: E402

try:
    import torch
    import transformers  # noqa: F401
    HAVE_HF = True
except Exception:  # noqa: BLE001
    HAVE_HF = False


class PatchTests(unittest.TestCase):
    def setUp(self):
        self.patch = (ENGRAM / "engram-llama.patch").read_text(encoding="utf-8")

    def test_touches_only_llama_arch_quant_and_loader_flag(self):
        files = re.findall(r"^diff --git a/(\S+) b/", self.patch, flags=re.M)
        self.assertEqual(files, ["ggml/src/ggml-vulkan/ggml-vulkan.cpp", "src/llama-model-loader.cpp",
                                 "src/llama-model-loader.h", "src/llama-quant.cpp", "src/models/llama.cpp"])

    def test_vulkan_change_is_only_the_split_k_threshold(self):
        vk = self.patch.split("diff --git a/src/llama-model-loader.cpp")[0]
        changed = [l for l in vk.splitlines() if l[:1] in "+-" and not l.startswith(("+++", "---"))]
        self.assertEqual([l for l in changed if l.startswith("-")], ["-        if (k >= 2048) {"])
        self.assertIn("+        if (k >= (ctx->device->vendor_id == VK_VENDOR_ID_NVIDIA ? 1024u : 2048u)) {", changed)

    def test_table_on_layer_device(self):
        loader = self.patch.split("diff --git a/src/llama-quant.cpp")[0]
        self.assertIn("TENSOR_LAYER_DEVICE    = 1 << 7", loader)
        # the flag only redirects input tensors that ask for it; every other tensor keeps its buffer list
        self.assertIn("on_layer_dev ? buft_list_layer : buft_list_input", loader)
        self.assertIn("TENSOR_READ_LAZY | llama_model_loader::TENSOR_LAYER_DEVICE", self.patch)

    def test_quant_default_is_llama_only(self):
        quant = self.patch.split("diff --git a/src/llama-quant.cpp")[1].split("diff --git a/src/models/llama.cpp")[0]
        self.assertIn("arch == LLM_ARCH_LLAMA", quant)
        self.assertIn("GGML_TYPE_Q4_0", quant)
        self.assertIn("< 6.0f", quant)

    def test_adds_tensors_and_input(self):
        for s in ("per_layer_tok_embd", "engram_kv", "engram_gate", "get_prev_tokens", "TENSOR_READ_LAZY",
                  "llm_graph_input_llama_engram", "LLM_KV_PLE_LAYERS"):
            self.assertIn(s, self.patch, s)
        # no line is removed from the stock graph: the plain-Llama path is unchanged
        removed = [l for l in self.patch.splitlines() if l.startswith("-") and not l.startswith("---")]
        self.assertLessEqual(len(removed), 4, removed)


class ApplyScriptTests(unittest.TestCase):
    def run_apply(self, root):
        return subprocess.run(["bash", str(ENGRAM / "apply.sh"), str(root)], capture_output=True, text=True)

    @staticmethod
    def tree(td, llama="// not b13018\n", quant="// not b13018\n"):
        root = pathlib.Path(td)
        (root / "src/models").mkdir(parents=True)
        (root / "src/models/llama.cpp").write_text(llama)
        (root / "src/llama-quant.cpp").write_text(quant)
        (root / "ggml/src/ggml-vulkan").mkdir(parents=True)
        for rel in ("src/llama-model-loader.h", "src/llama-model-loader.cpp", "ggml/src/ggml-vulkan/ggml-vulkan.cpp"):
            (root / rel).write_text("// not b13018\n")
        return root

    def test_refuses_other_versions(self):
        with tempfile.TemporaryDirectory() as td:
            root = self.tree(td)
            r = self.run_apply(td)
            self.assertEqual(r.returncode, 3, r.stderr)
            self.assertIn("not the b13018 version", r.stderr)
            self.assertEqual((root / "src/models/llama.cpp").read_text(), "// not b13018\n")
            self.assertEqual((root / "src/llama-quant.cpp").read_text(), "// not b13018\n")

    def test_missing_tree(self):
        with tempfile.TemporaryDirectory() as td:
            self.assertEqual(self.run_apply(td).returncode, 2)
            (pathlib.Path(td) / "src/models").mkdir(parents=True)
            (pathlib.Path(td) / "src/models/llama.cpp").write_text("//\n")     # llama-quant.cpp missing
            self.assertEqual(self.run_apply(td).returncode, 2)

    def test_other_patch_version_is_refused(self):
        # the Engram marker without this patch's lines: an older patch version, never reported as applied
        with tempfile.TemporaryDirectory() as td:
            self.tree(td, llama="struct llm_graph_input_llama_engram;\n")
            r = self.run_apply(td)
            self.assertEqual(r.returncode, 4, r.stderr)
            self.assertIn("older version", r.stderr)


class PreTokenizerTests(unittest.TestCase):
    def write(self, td, tok):
        (pathlib.Path(td) / "tokenizer.json").write_text(json.dumps(tok))
        return pathlib.Path(td)

    def test_bytelevel_is_gpt2(self):
        with tempfile.TemporaryDirectory() as td:
            d = self.write(td, {"normalizer": None, "pre_tokenizer": {"type": "ByteLevel", "use_regex": True}})
            self.assertEqual(C.pre_tokenizer_id(d, "auto"), "gpt-2")

    def test_unknown_split_needs_flag(self):
        for tok in ({"pre_tokenizer": {"type": "Metaspace"}},
                    {"pre_tokenizer": {"type": "ByteLevel", "use_regex": False}},
                    {"normalizer": {"type": "NFC"}, "pre_tokenizer": {"type": "ByteLevel"}}):
            with tempfile.TemporaryDirectory() as td, self.assertRaises(SystemExit):
                C.pre_tokenizer_id(self.write(td, tok), "auto")

    def test_explicit_wins(self):
        self.assertEqual(C.pre_tokenizer_id(pathlib.Path("/nonexistent"), "llama-bpe"), "llama-bpe")


class QuantizeArgvTests(unittest.TestCase):
    def test_table_override(self):
        argv = C.quantize_argv(pathlib.Path("/b/llama-quantize"), pathlib.Path("m-f16.gguf"), pathlib.Path("m-Q4_K_M.gguf"),
                               "Q4_K_M", "q4_0")
        self.assertEqual(argv, ["/b/llama-quantize", "--tensor-type", "per_layer_token_embd=q4_0", "m-f16.gguf",
                                "m-Q4_K_M.gguf", "Q4_K_M"])
        self.assertNotIn("--tensor-type", C.quantize_argv(pathlib.Path("q"), pathlib.Path("a"), pathlib.Path("b"),
                                                          "Q8_0", "auto"))

    def test_plain_honours_quantize(self):
        calls = []
        saved = C.convert_backbone, C.quantize, C.pre_tokenizer_id
        C.convert_backbone = lambda *a: calls.append(("convert", a[1]))
        C.quantize = lambda src, qtype, binary, table: calls.append(("quantize", src, qtype, table)) or src
        C.pre_tokenizer_id = lambda *a: "gpt-2"
        try:
            C.main(["--plain", "--backbone", "b", "--llama-src", "/l", "--out", "p.gguf", "--quantize", "Q4_K_M"])
        finally:
            C.convert_backbone, C.quantize, C.pre_tokenizer_id = saved
        self.assertEqual(calls, [("convert", pathlib.Path("p.gguf")), ("quantize", pathlib.Path("p.gguf"), "Q4_K_M", "auto")])


@unittest.skipUnless(HAVE_HF, "torch/transformers not installed")
class EngramPartTests(unittest.TestCase):
    def setUp(self):
        sys.path.insert(0, str(C.SCRATCH))
        import engram as E
        from transformers import LlamaConfig, LlamaForCausalLM
        self.E = E
        lm = LlamaForCausalLM(LlamaConfig(vocab_size=50, hidden_size=32, intermediate_size=64, num_hidden_layers=3,
                                          num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=64))
        self.cfg = E.EngramConfig(hidden_size=32, token_map=tuple(i % 40 for i in range(50)), layers=(1, 2),
                                  max_ngram=3, heads=4, head_dim=4, rows_per_head=97, pad_id=0, seed=3)
        self.model = E.EngramLlama(lm, self.cfg).eval()

    def save(self, td, mutate=None):
        sd = {k: v.clone() for k, v in self.model.state_dict().items() if not k.startswith("lm.")}
        if mutate:
            mutate(sd)
        p = pathlib.Path(td) / "engram.pt"
        torch.save({"config": self.cfg.to_dict(), "state_dict": sd}, p)
        return p

    def test_layout(self):
        with tempfile.TemporaryDirectory() as td:
            meta, t = C.engram_part(self.save(td))
        lay = self.cfg.layout
        self.assertEqual(meta["layers"], [1, 2])
        self.assertEqual(meta["multipliers"], [m for r in lay.multipliers for m in r])
        self.assertEqual(meta["token_map"], list(self.cfg.token_map))
        self.assertEqual(t["per_layer_token_embd.weight"].shape, (lay.rows, 4))
        self.assertEqual(sorted(t), ["blk.1.engram_gate.weight", "blk.1.engram_kv.weight", "blk.2.engram_gate.weight",
                                     "blk.2.engram_kv.weight", "per_layer_token_embd.weight"])
        self.assertEqual(t["blk.1.engram_gate.weight"].shape, (32,))
        self.assertEqual(t["blk.1.engram_kv.weight"].shape[0], 64)          # key rows then value rows

    def test_refuses_stale_hash_constants(self):
        def bump(sd):
            sd["multipliers"][0, 0] += 2
        with tempfile.TemporaryDirectory() as td, self.assertRaises(SystemExit):
            C.engram_part(self.save(td, bump))

    def test_refuses_stale_token_map(self):
        def swap(sd):
            sd["token_map"][1] = sd["token_map"][2] + 1
        with tempfile.TemporaryDirectory() as td, self.assertRaises(SystemExit):
            C.engram_part(self.save(td, swap))


if __name__ == "__main__":
    unittest.main()
