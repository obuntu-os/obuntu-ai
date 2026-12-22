#!/usr/bin/env python3
"""The pure parts of onnx_cpu.py: MAC counting, profile parsing, interleaving. No ONNX Runtime needed."""
import pathlib
import sys
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import onnx_cpu as B  # noqa: E402


def node(name, op, ts, dur, ins, outs):
    return {"cat": "Node", "name": name + "_kernel_time", "ts": ts, "dur": dur,
            "args": {"op_name": op, "input_type_shape": [{"float": s} for s in ins],
                     "output_type_shape": [{"float": s} for s in outs]}}


class Macs(unittest.TestCase):
    def test_conv(self):
        self.assertEqual(B.macs("Conv", [[1, 96, 144, 256], [96, 96, 3, 3], [96]], [[1, 96, 144, 256]]), 144 * 256 * 96 * 96 * 9)
        self.assertEqual(B.macs("Conv", [[1, 32, 8, 8], [32, 1, 7, 7]], [[1, 32, 8, 8]]), 8 * 8 * 32 * 49)   # depthwise

    def test_packed_int8_weights_are_unknown_not_zero(self):
        self.assertIsNone(B.macs("QLinearConv", [[1, 8, 40, 128], [], []], [[1, 8, 40, 128]]))

    def test_matmul_and_others(self):
        self.assertEqual(B.macs("DynamicQuantizeMatMul", [[1, 12, 384], []], [[1, 12, 1536]]), 12 * 384 * 1536)
        self.assertEqual(B.macs("Relu", [[1, 4]], [[1, 4]]), 0)


class Profile(unittest.TestCase):
    def test_warm_up_is_dropped_and_times_are_per_run(self):
        ev = []
        for i, conv in enumerate((9000, 2000, 4000)):          # the first run is slow
            t = i * 100000
            ev += [{"cat": "Session", "name": "model_run", "ts": t, "dur": conv + 1000},
                   node("c", "Conv", t + 10, conv, [[1, 2, 4, 4], [2, 2, 3, 3]], [[1, 2, 4, 4]]),
                   node("r", "Relu", t + 20, 1000, [[1, 2, 4, 4]], [[1, 2, 4, 4]])]
        s = B.summarise(ev)
        self.assertEqual(s["runs"], 2)
        self.assertEqual(s["by_op"][0], {"op": "Conv", "ms": 3.0, "share": 0.75})
        self.assertEqual(s["run_ms"], 4.0)


class Interleave(unittest.TestCase):
    def test_order_rotates_and_every_arm_runs_equally(self):
        now, order = [0.0], []

        def arm(n, cost):
            def f():
                order.append(n)
                now[0] += cost
            return f
        t = B.interleave({"a": arm("a", 0.01), "b": arm("b", 0.02)}, seconds=0.1, clock=lambda: now[0])
        self.assertEqual(order[:4], ["a", "b", "b", "a"])
        self.assertEqual(len(t["a"]), len(t["b"]))
        self.assertAlmostEqual(B.stats(t)["b"]["ratio_to_first"], 2.0)

    def test_names_must_differ(self):
        with self.assertRaises(SystemExit):
            B.parse_named(["a=x.onnx", "a=y.onnx"])


if __name__ == "__main__":
    unittest.main()
