"""Unit tests for tools/router/obuntu_router.py."""
from __future__ import annotations

import pathlib
import sys
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import obuntu_router as R  # noqa: E402


class ObuntuRouterTests(unittest.TestCase):
    def setUp(self):
        self.gpu_hw = R.HardwareProfile(vram_mib=8188, ram_gib=64.0, cpu_cores=28, arch="x86_64", simd=("avx_vnni", "avx2"))
        self.cpu_hw = R.HardwareProfile(vram_mib=0, ram_gib=16.0, cpu_cores=8, arch="x86_64", simd=("avx2",))
        self.low_hw = R.HardwareProfile(vram_mib=0, ram_gib=4.0, cpu_cores=4, arch="aarch64", simd=("neon",))

    def test_tier_selection(self):
        self.assertEqual(R.select_tier(self.gpu_hw), "gpu_pro")
        self.assertEqual(R.select_tier(self.cpu_hw), "cpu_standard")
        self.assertEqual(R.select_tier(self.low_hw), "ultra_low")

    def test_structured_high_conf_routes_to_mit_pointer(self):
        dec = R.route_request(s1_route="act", hw=self.gpu_hw, has_structured_tree=True, pointer_conf=0.98)
        self.assertEqual(dec.specialist, "obuntu-actor-pointer")
        self.assertEqual(dec.engine, "onnxruntime-int8")

    def test_structured_low_conf_falls_back_to_actor_lite(self):
        dec = R.route_request(s1_route="act", hw=self.low_hw, has_structured_tree=True, pointer_conf=0.50)
        self.assertEqual(dec.specialist, "obuntu-actor-lite")
        self.assertIn("--n-gpu-layers", dec.engine_flags)

    def test_visual_routes_by_hardware_tier_with_ground_cascade(self):
        g = R.route_request(s1_route="act", hw=self.gpu_hw, needs_vision=True, screen_width=3840)
        self.assertEqual(g.specialist, "obuntu-actor-pro")
        self.assertEqual(g.cascade_stages, 3)
        self.assertIn("--image-min-tokens", g.engine_flags)
        self.assertIn("--flash-attn", g.engine_flags)

        c = R.route_request(s1_route="act", hw=self.cpu_hw, needs_vision=True, screen_width=1920)
        self.assertEqual(c.specialist, "obuntu-actor")
        self.assertEqual(c.cascade_stages, 3)

        l = R.route_request(s1_route="act", hw=self.low_hw, needs_vision=True, screen_width=1920)
        self.assertEqual(l.specialist, "obuntu-screen-det+obuntu-ocr+obuntu-actor-pointer")

    def test_audio_and_command_routes(self):
        a = R.route_request(s1_route="act", hw=self.low_hw, is_audio=True)
        self.assertEqual(a.specialist, "obuntu-stt-en")
        cmd = R.route_request(s1_route="command", hw=self.low_hw)
        self.assertEqual(cmd.specialist, "obuntu-s1")


if __name__ == "__main__":
    unittest.main()
