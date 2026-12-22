#!/usr/bin/env python3
"""Fuse self-attention in an int8 encoder ONNX (S1, actor-pointer) into ONNX Runtime's QAttention kernel.

    fuse_int8_attention.py IN.int8.onnx OUT.int8.onnx

quantize_dynamic leaves each attention as ~30 loose nodes: one int8 product for Q|K|V, then reshape, transpose, split,
squeeze, two matrix products, softmax, transpose, reshape and the shape arithmetic for them. com.microsoft.QAttention
(CPU kernel in ONNX Runtime, including Ubuntu's 1.23) does the same maths from the same weights in one node. Nothing is
retrained or requantised: weights, scales and zero points are reused as they are. The tool refuses to write a file whose
outputs differ from the original's by more than --tol on random padded batches.

Two exact patterns are fused, anything else is left alone: one joint Q|K|V product (our own encoder), and three separate
products (BERT / MiniLM exports), whose int8 weights are laid side by side with one scale per column.
"""
from __future__ import annotations

import argparse
import json
import pathlib
from typing import Any


class Graph:
    """Lookup by tensor name over an ONNX graph."""

    def __init__(self, g: Any):
        self.g = g
        self.by_out = {o: n for n in g.node for o in n.output}
        self.users: dict[str, list[Any]] = {}
        for n in g.node:
            for i in n.input:
                self.users.setdefault(i, []).append(n)
        self.init = {t.name: t for t in g.initializer}

    def const(self, name: str) -> Any:
        from onnx import numpy_helper as nh
        if name in self.init:
            return nh.to_array(self.init[name])
        n = self.by_out.get(name)
        if n is not None and n.op_type == "Constant":
            return nh.to_array(n.attribute[0].t)
        return None

    def next(self, name: str, op: str) -> Any:
        """The only consumer of a tensor, when it is an `op`."""
        u = self.users.get(name, [])
        return u[0] if len(u) == 1 and u[0].op_type == op else None

    def other(self, node: Any, name: str) -> str:
        return node.input[1] if node.input[0] == name else node.input[0]


def _attr(n: Any, name: str) -> Any:
    from onnx import helper
    return next((helper.get_attribute_value(a) for a in n.attribute if a.name == name), None)


def match(G: Graph, mm: Any) -> dict[str, Any] | None:
    """MatMulInteger -> everything QAttention needs, or None when this is not a self-attention of the known shape."""
    if mm.op_type != "MatMulInteger" or len(mm.input) != 4:
        return None
    dq = G.by_out.get(mm.input[0])
    if dq is None or dq.op_type != "DynamicQuantizeLinear":
        return None
    w = G.const(mm.input[1])
    cast = G.next(mm.output[0], "Cast")
    mul = cast is not None and G.next(cast.output[0], "Mul")
    add = mul and G.next(mul.output[0], "Add")
    rs = add and G.next(add.output[0], "Reshape")
    tr = rs and G.next(rs.output[0], "Transpose")
    sp = tr and G.next(tr.output[0], "Split")
    if not sp or w is None or w.shape[1] % 3 or _attr(tr, "perm") != [2, 0, 3, 1, 4] or _attr(sp, "axis") not in (0, None) \
            or len(sp.output) != 3:
        return None
    scales = G.by_out.get(G.other(mul, cast.output[0]))        # input_scale * weight_scale
    bias = G.const(G.other(add, mul.output[0]))
    if scales is None or scales.op_type != "Mul" or dq.output[1] not in scales.input or bias is None or bias.shape != (w.shape[1],):
        return None
    w_scale = G.other(scales, dq.output[1])
    shape = G.by_out.get(rs.input[1])                          # Concat(B, T, 3, heads, head size)
    dims = [G.const(i) for i in shape.input] if shape is not None and shape.op_type == "Concat" else []
    if len(dims) != 5 or any(d is None for d in dims[2:]) or int(dims[2].item()) != 3:
        return None
    heads, head = int(dims[3].item()), int(dims[4].item())
    if heads * head * 3 != w.shape[1]:
        return None
    q, k, v = (G.next(o, "Squeeze") for o in sp.output)
    kt = k is not None and G.next(k.output[0], "Transpose")
    if not (q and v and kt) or _attr(kt, "perm") != [0, 1, 3, 2]:
        return None
    qk = G.next(q.output[0], "MatMul")
    sc = qk and list(qk.input) == [q.output[0], kt.output[0]] and G.next(qk.output[0], "Mul")
    ma = sc and G.next(sc.output[0], "Add")
    sm = ma and G.next(ma.output[0], "Softmax")
    av = sm and G.next(sm.output[0], "MatMul")
    ot = av and list(av.input) == [sm.output[0], v.output[0]] and G.next(av.output[0], "Transpose")
    out = ot and G.next(ot.output[0], "Reshape")
    if not out or _attr(ot, "perm") != [0, 2, 1, 3] or _attr(sm, "axis") not in (-1, 3):
        return None
    scale = G.const(G.other(sc, qk.output[0]))
    mask = G.by_out.get(G.other(ma, sc.output[0]))             # Mul(1 - Cast(Unsqueeze(Unsqueeze(mask))), big negative)
    if scale is None or mask is None or mask.op_type != "Mul":
        return None
    fill = next((c for c in map(G.const, mask.input) if c is not None), None)
    sub = next((G.by_out[i] for i in mask.input if i in G.by_out and G.by_out[i].op_type == "Sub"), None)
    if fill is None or sub is None or G.const(sub.input[0]) is None or float(G.const(sub.input[0])) != 1.0:
        return None
    n = G.by_out.get(sub.input[1])
    while n is not None and n.op_type in ("Cast", "Unsqueeze"):
        src = n.input[0]
        n = G.by_out.get(src)
    if n is not None or src not in {i.name for i in G.g.input}:
        return None
    return {"inputs": [dq.output[0], mm.input[1], G.other(add, mul.output[0]), dq.output[1], w_scale, src, dq.output[2], mm.input[3]],
            "heads": heads, "scale": float(scale), "fill": float(fill), "output": out.output[0], "last": out, "name": mm.name}


def _int8_dense(G: Graph, add: Any) -> dict[str, Any] | None:
    """The int8 Linear layer that ends in this Add: input, weight, bias and their scales, or None."""
    if add is None or add.op_type != "Add":
        return None
    mul = next((G.by_out[i] for i in add.input if i in G.by_out and G.by_out[i].op_type == "Mul"), None)
    cast = mul is not None and next((G.by_out[i] for i in mul.input if i in G.by_out and G.by_out[i].op_type == "Cast"), None)
    mm = cast and G.by_out.get(cast.input[0])
    if not mm or mm.op_type != "MatMulInteger" or len(mm.input) != 4:
        return None
    dq, scales = G.by_out.get(mm.input[0]), G.by_out.get(G.other(mul, cast.output[0]))
    if dq is None or dq.op_type != "DynamicQuantizeLinear" or mm.input[2] != dq.output[2] \
            or scales is None or scales.op_type != "Mul" or dq.output[1] not in scales.input:
        return None
    c = {"w": G.const(mm.input[1]), "zp": G.const(mm.input[3]), "scale": G.const(G.other(scales, dq.output[1])),
         "bias": G.const(G.other(add, mul.output[0]))}
    if any(x is None for x in c.values()) or c["w"].ndim != 2 or c["bias"].shape != (c["w"].shape[1],):
        return None
    return {**c, "dq": dq, "name": mm.name}


def _mask_input(G: Graph, name: str) -> str | None:
    """The attention mask this boolean comes from: a graph input whose values (not only its shape) reach it."""
    inputs, seen, todo, found = {i.name for i in G.g.input}, set(), [name], set()
    while todo:
        t = todo.pop()
        if t in seen:
            continue
        seen.add(t)
        if t in inputs:
            found.add(t)
        elif t in G.by_out and G.by_out[t].op_type != "Shape":
            todo.extend(i for i in G.by_out[t].input if i)
    return found.pop() if len(found) == 1 else None


def match_split(G: Graph, sm: Any) -> dict[str, Any] | None:
    """Softmax of a self-attention with separate Q, K and V layers -> everything QAttention needs, or None."""
    import numpy as np
    from onnx import numpy_helper as nh
    if sm.op_type != "Softmax" or _attr(sm, "axis") not in (-1, 3):
        return None
    ma = G.by_out.get(sm.input[0])
    if ma is None or ma.op_type != "Add":
        return None
    qk = next((G.by_out[i] for i in ma.input if i in G.by_out and G.by_out[i].op_type == "MatMul"), None)
    where = next((G.by_out[i] for i in ma.input if i in G.by_out and G.by_out[i].op_type == "Where"), None)
    if qk is None or where is None:
        return None
    keep, drop = G.const(where.input[1]), G.const(where.input[2])
    if keep is None or drop is None or keep.size != 1 or drop.size != 1 or keep.item() != 0 or drop.item() > -1e30:
        return None
    src = _mask_input(G, where.input[0])
    # Softmax, then optionally Where(IsNaN(x), 0, x), then the product with V
    after, users = sm.output[0], G.users.get(sm.output[0], [])
    if {u.op_type for u in users} == {"IsNaN", "Where"} and len(users) == 2:
        after = next(u for u in users if u.op_type == "Where").output[0]
    av = G.next(after, "MatMul")
    if not src or av is None or av.input[0] != after:
        return None

    def branch(name: str, perm: list[int], scaled: bool) -> tuple[Any, Any, float] | None:
        """tensor <- (Mul const) <- Transpose <- Reshape <- int8 Linear"""
        n, f = G.by_out.get(name), 1.0
        if scaled:
            c = n is not None and n.op_type == "Mul" and next((x for x in map(G.const, n.input) if x is not None), None)
            if c is None or c is False or c.size != 1:
                return None
            f = float(c.item())
            n = next((G.by_out[i] for i in n.input if i in G.by_out and G.by_out[i].op_type == "Transpose"), None)
        if n is None or n.op_type != "Transpose" or _attr(n, "perm") != perm:
            return None
        rs = G.by_out.get(n.input[0])
        d = _int8_dense(G, G.by_out.get(rs.input[0])) if rs is not None and rs.op_type == "Reshape" else None
        return (rs, d, f) if d else None

    q, k, v = branch(qk.input[0], [0, 2, 1, 3], True), branch(qk.input[1], [0, 2, 3, 1], True), branch(av.input[1], [0, 2, 1, 3], False)
    if not (q and k and v) or len({b[1]["dq"].output[0] for b in (q, k, v)}) != 1:
        return None
    parts = [b[1] for b in (q, k, v)]
    if len({p["w"].shape for p in parts}) != 1 or len({p["w"].dtype for p in parts}) != 1:
        return None
    shape = G.by_out.get(q[0].input[1])                        # Concat(B, T, heads, head size)
    dims = [G.const(i) for i in shape.input] if shape is not None and shape.op_type == "Concat" else []
    width = parts[0]["w"].shape[1]
    if len(dims) != 4 or dims[3] is None or width % int(dims[3].item()):
        return None
    heads = width // int(dims[3].item())
    # Product with V, optional Reshape to the shape it already has, Transpose, Reshape
    ot = next((u for u in G.users.get(av.output[0], []) if u.op_type in ("Reshape", "Transpose")), None)
    if ot is not None and ot.op_type == "Reshape":
        ot = G.next(ot.output[0], "Transpose")
    out = ot is not None and G.next(ot.output[0], "Reshape")
    if not out or _attr(ot, "perm") != [0, 2, 1, 3]:
        return None
    name, dq = parts[0]["name"], parts[0]["dq"]
    column = lambda key: np.concatenate([np.broadcast_to(p[key].reshape(-1), (width,)) for p in parts])  # noqa: E731
    new = {"weight": np.concatenate([p["w"] for p in parts], 1), "bias": np.concatenate([p["bias"] for p in parts]),
           "scale": column("scale"), "zero_point": column("zp")}
    if len(set(new["zero_point"].tolist())) == 1:
        new["zero_point"] = new["zero_point"][:1].reshape(())
    names = {x: f"{name}_qkv_{x}" for x in new}
    return {"inputs": [dq.output[0], names["weight"], names["bias"], dq.output[1], names["scale"], src, dq.output[2], names["zero_point"]],
            "heads": heads, "scale": q[2] * k[2], "fill": float(np.finfo(np.float32).min), "output": out.output[0], "last": out,
            "name": name, "weights": [nh.from_array(np.ascontiguousarray(a), names[x]) for x, a in new.items()]}


def prune(g: Any) -> None:
    """Drop nodes and weights nothing uses any more."""
    need, keep = {o.name for o in g.output}, []
    for n in reversed(g.node):
        if any(o in need for o in n.output):
            keep.append(n)
            need.update(n.input)
    keep.reverse()
    inits = [t for t in g.initializer if t.name in need]
    del g.node[:], g.initializer[:]
    g.node.extend(keep)
    g.initializer.extend(inits)


def fuse(model: Any) -> int:
    from onnx import TensorProto, helper
    G = Graph(model.graph)
    found = [m for m in (match(G, n) or match_split(G, n) for n in model.graph.node) if m]
    if not found:
        return 0
    replace, masks = {id(m["last"]): m for m in found}, {}
    nodes = []
    for m in found:
        src = m["inputs"][5]
        if src not in masks:
            masks[src] = src + "_int32"
            nodes.append(helper.make_node("Cast", [src], [masks[src]], name=src + "_to_int32", to=TensorProto.INT32))
        m["inputs"][5] = masks[src]
        model.graph.initializer.extend(m.get("weights", []))
    for n in model.graph.node:
        m = replace.get(id(n))
        nodes.append(n if m is None else helper.make_node(
            "QAttention", m["inputs"], [m["output"]], name=m["name"] + "_QAttention", domain="com.microsoft",
            num_heads=m["heads"], scale=m["scale"], mask_filter_value=m["fill"]))
    nodes = [type(n).FromString(n.SerializeToString()) for n in nodes]
    del model.graph.node[:]
    model.graph.node.extend(nodes)
    prune(model.graph)
    if not any(o.domain == "com.microsoft" for o in model.opset_import):
        model.opset_import.append(helper.make_opsetid("com.microsoft", 1))
    return len(found)


def worst_difference(a: str, b: str, trials: int = 12) -> float:
    """Largest output difference over random batches with padding, on 1 and 4 threads."""
    import numpy as np
    import onnxruntime as ort
    rng, worst = np.random.default_rng(0), 0.0
    for threads in (1, 4):
        so = ort.SessionOptions()
        so.intra_op_num_threads = threads
        so.log_severity_level = 3
        A, B = (ort.InferenceSession(p, so, providers=["CPUExecutionProvider"]) for p in (a, b))
        for t in range(trials):
            n, T = (1, int(rng.integers(3, 40))) if t % 2 else (int(rng.integers(2, 12)), int(rng.integers(8, 48)))
            ids = rng.integers(5, 900, (n, T)).astype(np.int64)
            mask = (np.arange(T)[None] < rng.integers(2, T + 1, (n, 1))).astype(np.int64) if n > 1 else np.ones((n, T), np.int64)
            f = {"input_ids": ids, "attention_mask": mask}
            for x, y in zip(A.run(None, f), B.run(None, f)):
                worst = max(worst, float(np.abs(x.astype(np.float64) - y).max()))
    return worst


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("src")
    ap.add_argument("dst")
    ap.add_argument("--tol", type=float, default=1e-3)
    a = ap.parse_args(argv)
    import onnx
    m = onnx.load(a.src)
    before = len(m.graph.node)
    k = fuse(m)
    if not k:
        raise SystemExit("no attention block of the known shape found; nothing written")
    tmp = pathlib.Path(a.dst).with_suffix(".tmp.onnx")
    onnx.save(m, str(tmp))
    d = worst_difference(a.src, str(tmp))
    if d > a.tol:
        tmp.unlink()
        raise SystemExit(f"outputs differ by {d:.3g} (> {a.tol}); nothing written")
    tmp.replace(a.dst)
    print(json.dumps({"fused": k, "nodes_before": before, "nodes_after": len(m.graph.node), "max_output_difference": d,
                      "bytes": pathlib.Path(a.dst).stat().st_size}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
