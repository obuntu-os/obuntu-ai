#!/usr/bin/env python3
"""fuse_int8_attention.py on a small hand-built encoder: same outputs from QAttention, and no fusion when the pattern differs."""
import pathlib
import sys
import tempfile
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import fuse_int8_attention as F  # noqa: E402

try:
    import numpy as np
    import onnx
    import onnxruntime  # noqa: F401
    from onnx import TensorProto as TP, helper as h, numpy_helper as nh
except ImportError:
    onnx = None

D, HEADS, VOCAB = 24, 3, 1000


def encoder(softmax_axis: int = -1, scale: float = (D // HEADS) ** -0.5):
    """tokens -> embedding -> one int8 self-attention (+ residual), laid out as torch export + quantize_dynamic does."""
    rng = np.random.default_rng(1)
    c = {"emb": rng.normal(size=(VOCAB, D)).astype("f4"), "w": rng.integers(-90, 90, (D, 3 * D)).astype("i1"),
         "ws": np.float32(0.01), "wz": np.int8(0), "bias": rng.normal(size=3 * D).astype("f4"), "one": np.float32(1), "fill": np.float32(-1e9),
         "scale": np.float32(scale), "i0": np.int64(0), "i1": np.int64(1), "a0": np.array([0]), "a1": np.array([1]), "three": np.array([3]),
         "heads": np.array([HEADS]), "head": np.array([D // HEADS]), "d": np.array([D]), "each": np.array([1, 1, 1])}
    n = lambda op, i, o, **k: h.make_node(op, i.split(), o.split(), name=f"{op}_{o.split()[0]}", **k)  # noqa: E731
    nodes = [n("Gather", "emb input_ids", "x"), n("Unsqueeze", "attention_mask a1", "m1"), n("Unsqueeze", "m1 a1", "m2"),
             n("Cast", "m2", "mf", to=TP.FLOAT), n("Sub", "one mf", "inv"), n("Mul", "inv fill", "mask"),
             n("Shape", "x", "sh"), n("Gather", "sh i0", "b"), n("Gather", "sh i1", "t"), n("Unsqueeze", "b a0", "bu"), n("Unsqueeze", "t a0", "tu"),
             n("DynamicQuantizeLinear", "x", "xq xs xz"), n("MatMulInteger", "xq w xz wz", "mm"), n("Cast", "mm", "mmf", to=TP.FLOAT),
             n("Mul", "xs ws", "s"), n("Mul", "mmf s", "p"), n("Add", "bias p", "qkv"),
             n("Concat", "bu tu three heads head", "shape", axis=0), n("Reshape", "qkv shape", "r"), n("Transpose", "r", "rt", perm=[2, 0, 3, 1, 4]),
             n("Split", "rt each", "q1 k1 v1", axis=0), n("Squeeze", "q1 a0", "q"), n("Squeeze", "k1 a0", "k"), n("Squeeze", "v1 a0", "v"),
             n("Transpose", "k", "kt", perm=[0, 1, 3, 2]), n("MatMul", "q kt", "qk"), n("Mul", "qk scale", "qks"), n("Add", "qks mask", "att"),
             n("Softmax", "att", "sm", axis=softmax_axis), n("MatMul", "sm v", "av"), n("Transpose", "av", "avt", perm=[0, 2, 1, 3]),
             n("Concat", "bu tu d", "oshape", axis=0), n("Reshape", "avt oshape", "ao"), n("Add", "ao x", "y")]
    ids = [h.make_tensor_value_info(x, TP.INT64, ["B", "T"]) for x in ("input_ids", "attention_mask")]
    g = h.make_graph(nodes, "g", ids, [h.make_tensor_value_info("y", TP.FLOAT, None)], [nh.from_array(np.asarray(v), k) for k, v in c.items()])
    return h.make_model(g, opset_imports=[h.make_opsetid("", 17)], ir_version=8)


def split_encoder(drop: float = -np.inf if onnx else 0.0, v_input: str = "xq", unsigned: bool = False):
    """The BERT export: separate Q, K and V layers with their own scales, a boolean mask and the IsNaN guard."""
    rng, kind = np.random.default_rng(2), "u1" if unsigned else "i1"
    c = {"emb": rng.normal(size=(VOCAB, D)).astype("f4"), "root": np.float32((D // HEADS) ** -0.25), "zero": np.float32(0),
         "drop": np.float32(drop), "i0": np.int64(0), "i1": np.int64(1), "a0": np.array([0]), "a1": np.array([1]),
         "heads": np.array([HEADS]), "head": np.array([D // HEADS]), "d": np.array([D])}
    n = lambda op, i, o, **k: h.make_node(op, i.split(), o.split(), name=f"{op}_{o.split()[0]}", **k)  # noqa: E731
    nodes = [n("Gather", "emb input_ids", "x"), n("Unsqueeze", "attention_mask a1", "m1"), n("Unsqueeze", "m1 a1", "m2"),
             n("Cast", "m2", "mb", to=TP.BOOL), n("Where", "mb zero drop", "mask"), n("Shape", "x", "sh"), n("Gather", "sh i0", "b"),
             n("Gather", "sh i1", "t"), n("Unsqueeze", "b a0", "bu"), n("Unsqueeze", "t a0", "tu"),
             n("Concat", "bu tu heads head", "shape", axis=0), n("DynamicQuantizeLinear", "x", "xq xs xz"),
             n("DynamicQuantizeLinear", "x", "zq zs zz")]
    for j, k in enumerate("qkv"):
        x = v_input[0] if k == "v" else "x"
        c |= {f"{k}w": rng.integers(*((40, 215) if unsigned else (-90, 90)), (D, D)).astype(kind), f"{k}ws": np.float32(0.01 * (j + 1)),
              f"{k}wz": np.array(120 + j if unsigned else 0, kind), f"{k}bias": rng.normal(size=D).astype("f4")}
        nodes += [n("MatMulInteger", f"{x}q {k}w {x}z {k}wz", f"{k}mm"), n("Cast", f"{k}mm", f"{k}f", to=TP.FLOAT), n("Mul", f"{x}s {k}ws", f"{k}s"),
                  n("Mul", f"{k}f {k}s", f"{k}p"), n("Add", f"{k}bias {k}p", f"{k}a"), n("Reshape", f"{k}a shape", f"{k}r"),
                  n("Transpose", f"{k}r", f"{k}t", perm=[0, 2, 3, 1] if k == "k" else [0, 2, 1, 3])]
    nodes += [n("Mul", "qt root", "q"), n("Mul", "kt root", "k"), n("MatMul", "q k", "qk"), n("Add", "qk mask", "att"),
              n("Softmax", "att", "sm", axis=-1), n("IsNaN", "sm", "nan"), n("Where", "nan zero sm", "ok"), n("MatMul", "ok vt", "av"),
              n("Transpose", "av", "avt", perm=[0, 2, 1, 3]), n("Concat", "bu tu d", "oshape", axis=0), n("Reshape", "avt oshape", "ao"), n("Add", "ao x", "y")]
    ids = [h.make_tensor_value_info(x, TP.INT64, ["B", "T"]) for x in ("input_ids", "attention_mask")]
    g = h.make_graph(nodes, "g", ids, [h.make_tensor_value_info("y", TP.FLOAT, None)], [nh.from_array(np.asarray(v), k) for k, v in c.items()])
    return h.make_model(g, opset_imports=[h.make_opsetid("", 17)], ir_version=8)


@unittest.skipIf(onnx is None, "needs onnx, onnxruntime and numpy")
class Fuse(unittest.TestCase):
    def run_tool(self, model):
        with tempfile.TemporaryDirectory() as td:
            a, b = f"{td}/a.onnx", f"{td}/b.onnx"
            onnx.save(model, a)
            F.main([a, b])
            return onnx.load(b), F.worst_difference(a, b)

    def test_same_outputs_with_padding_and_far_fewer_nodes(self):
        out, diff = self.run_tool(encoder())
        ops = [n.op_type for n in out.graph.node]
        self.assertEqual(ops.count("QAttention"), 1)
        self.assertNotIn("MatMulInteger", ops)
        self.assertLessEqual(len(ops), 6)
        self.assertLess(diff, 1e-4)

    def test_custom_scale_is_kept(self):
        self.assertLess(self.run_tool(encoder(scale=0.2))[1], 1e-4)

    def test_separate_q_k_v_with_different_scales(self):
        for unsigned in (False, True):                         # unsigned also has a different zero point per layer
            out, diff = self.run_tool(split_encoder(unsigned=unsigned))
            ops = [n.op_type for n in out.graph.node]
            self.assertEqual(ops.count("QAttention"), 1)
            self.assertNotIn("MatMulInteger", ops)
            self.assertLess(diff, 1e-4)

    def test_split_layout_needs_a_real_mask_and_one_input(self):
        for model in (split_encoder(drop=-1.0), split_encoder(v_input="zq")):
            with self.assertRaises(SystemExit):
                self.run_tool(model)

    def test_other_patterns_are_left_alone(self):
        with self.assertRaises(SystemExit):
            self.run_tool(encoder(softmax_axis=2))


if __name__ == "__main__":
    unittest.main()
