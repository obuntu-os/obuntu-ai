"""Unit tests for tools/training/optimize_onnx_cpu.py."""
from __future__ import annotations

import pathlib
import sys
import types
import unittest

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
import optimize_onnx_cpu as OPT  # noqa: E402


class OptimizeOnnxCpuTests(unittest.TestCase):
    def test_pad_ocr_crop_shape_and_edge_padding(self):
        img = np.full((32, 40), 255, dtype=np.uint8)
        img[:, -1] = 0
        out = OPT.pad_ocr_crop(img, target_w=160, mean=0.5, std=0.25)
        self.assertEqual(out.shape, (1, 1, 32, 160))
        self.assertEqual(out.dtype, np.float32)
        self.assertAlmostEqual(float(out[0, 0, 0, 0]), 2.0, places=4)
        self.assertAlmostEqual(float(out[0, 0, 0, 39]), -2.0, places=4)
        # Edge-replicated padding preserves last column value
        self.assertAlmostEqual(float(out[0, 0, 0, 159]), -2.0, places=4)

    def test_select_head_nodes_to_exclude(self):
        nodes = [
            types.SimpleNamespace(name="conv0", output=["a"]),
            types.SimpleNamespace(name="conv1", output=["b"]),
            types.SimpleNamespace(name="head", output=["logits"]),
        ]
        outs = [types.SimpleNamespace(name="logits")]
        excl = OPT.select_head_nodes_to_exclude(nodes, outs, tail_count=1)
        self.assertEqual(excl, ["head"])


if __name__ == "__main__":
    unittest.main()
