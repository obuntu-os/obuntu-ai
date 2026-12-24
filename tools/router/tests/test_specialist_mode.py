"""Unit tests for local Lite-first specialist mode."""
from __future__ import annotations

import pathlib
import sys
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import obuntu_router as R  # noqa: E402
import specialist_mode as SM  # noqa: E402
import talk as T  # noqa: E402


class SpecialistModeTests(unittest.TestCase):
    def setUp(self):
        self.gpu = R.HardwareProfile(vram_mib=8188, ram_gib=64.0, cpu_cores=28, arch="x86_64", simd=("avx_vnni", "avx2"))
        self.cpu = R.HardwareProfile(vram_mib=0, ram_gib=16.0, cpu_cores=8, arch="x86_64", simd=("avx2",))
        self.low = R.HardwareProfile(vram_mib=0, ram_gib=4.0, cpu_cores=4, arch="aarch64", simd=("neon",))

    def test_cpu_floor_is_the_resident_stack_on_every_tier(self):
        for hw in (self.gpu, self.cpu, self.low):
            dec = R.route_job("command", hw)
            self.assertEqual(dec.specialist, "obuntu-s1")
            self.assertEqual(dec.layer, "floor")
            self.assertTrue(dec.local)
            self.assertFalse(dec.token_cost)
            for name in SM.CPU_FLOOR:
                self.assertIn(name, dec.resident)
            self.assertNotIn("obuntu-actor-pro", dec.resident)
            self.assertNotIn("obuntu-s2", dec.resident)

    def test_confident_named_element_stays_on_the_pointer(self):
        dec = R.route_job("pick", self.gpu, has_structured_tree=True, pointer_conf=0.98)
        self.assertEqual(dec.specialist, "obuntu-actor-pointer")
        self.assertEqual(dec.engine, "onnxruntime-int8")

    def test_low_pointer_confidence_uses_actor_lite(self):
        dec = R.route_job("pick", self.low, has_structured_tree=True, pointer_conf=0.40)
        self.assertEqual(dec.specialist, "obuntu-actor-lite")
        self.assertEqual(dec.engine_flags[dec.engine_flags.index("--n-gpu-layers") + 1], "0")

    def test_default_vision_stays_on_the_cpu_floor(self):
        for hw in (self.gpu, self.cpu, self.low):
            dec = R.route_job("ground", hw, needs_vision=True)
            self.assertEqual(dec.specialist, "obuntu-screen-det+obuntu-ocr+obuntu-actor-pointer")
            self.assertEqual(dec.layer, "floor")
            self.assertFalse(dec.token_cost)

    def test_optional_local_vision_never_leaves_the_machine(self):
        gpu = R.route_job("ground", self.gpu, needs_vision=True, local_vision=True)
        cpu = R.route_job("ground", self.cpu, needs_vision=True, local_vision=True)
        self.assertEqual(gpu.specialist, "obuntu-actor-pro")
        self.assertEqual(cpu.specialist, "obuntu-actor")
        self.assertTrue(gpu.local)
        self.assertFalse(gpu.token_cost)

    def test_plan_talk_chat_and_code_use_lite_on_every_machine(self):
        for hw in (self.gpu, self.cpu, self.low):
            for job in ("plan", "talk", "chat", "code", "summarize"):
                dec = R.route_job(job, hw)
                self.assertEqual(dec.specialist, "obuntu-actor-lite", job)
                self.assertEqual(dec.layer, "floor")
                self.assertTrue(dec.local)
                self.assertFalse(dec.token_cost)

    def test_no_cloud_or_subscription_route(self):
        for job in SM.JOBS:
            dec = R.route_job(job, self.cpu, has_structured_tree=True, pointer_conf=0.99)
            self.assertTrue(dec.local)
            self.assertFalse(dec.token_cost)
            self.assertFalse(dec.specialist.startswith("ai-hub:"))
            self.assertNotIn("claude", dec.specialist)
            self.assertNotIn("openai", dec.specialist)

    def test_neon_is_off_until_opted_in_and_ready(self):
        off = R.route_job("chat", self.cpu, neon=False, neon_ready=False)
        missing = R.route_job("chat", self.cpu, neon=True, neon_ready=False)
        on = R.route_job("chat", self.cpu, neon=True, neon_ready=True)
        self.assertEqual(off.specialist, "obuntu-actor-lite")
        self.assertEqual(missing.specialist, "obuntu-actor-lite")
        self.assertEqual(on.specialist, "obuntu-neon")
        self.assertEqual(on.adapter, "neon-chat")
        self.assertTrue(on.local)

    def test_neon_does_not_take_over_cpu_floor_jobs(self):
        cmd = R.route_job("command", self.low, neon=True, neon_ready=True)
        pick = R.route_job("pick", self.low, has_structured_tree=True, pointer_conf=0.99,
                           neon=True, neon_ready=True)
        verify = R.route_job("verify", self.low, neon=True, neon_ready=True)
        self.assertEqual(cmd.specialist, "obuntu-s1")
        self.assertEqual(pick.specialist, "obuntu-actor-pointer")
        self.assertEqual(verify.specialist, "obuntu-verifier")

    def test_talk_and_computer_loop_order(self):
        self.assertEqual(SM.talk_jobs(spoken=True, one_step_command=True), ("speech", "command", "verify"))
        self.assertEqual(SM.talk_jobs(spoken=True), ("speech", "command", "talk"))
        self.assertEqual(
            SM.computer_loop_jobs(spoken=True, one_step_command=True),
            ("speech", "command", "verify"),
        )
        self.assertEqual(
            SM.computer_loop_jobs(structured=True),
            ("command", "plan", "pick", "verify"),
        )

    def test_talk_cli_stays_local(self):
        out = T.route_utterance("turn the volume down", spoken=True, hw=self.low)
        self.assertTrue(out["local_only"])
        self.assertFalse(out["token_cost"])
        self.assertEqual(out["jobs"], ["speech", "command", "verify"])
        self.assertEqual(out["decisions"][0]["specialist"], "obuntu-stt-en")
        self.assertEqual(out["os_help"]["kind"], "set")

    def test_file_request_uses_os_help_not_a_click_loop(self):
        out = T.route_utterance("create a folder called Work", hw=self.low)
        self.assertEqual(out["os_help"]["kind"], "files")
        self.assertEqual(out["jobs"], ["os", "verify"])
        self.assertEqual(out["decisions"][0]["specialist"], "obuntu-os-files")

    def test_chat_is_not_treated_as_an_os_command(self):
        out = T.route_utterance("tell me a short joke", hw=self.cpu)
        self.assertIsNone(out["os_help"])
        self.assertEqual(out["jobs"], ["command", "talk"])
        self.assertEqual(out["decisions"][-1]["specialist"], "obuntu-actor-lite")


if __name__ == "__main__":
    unittest.main()
