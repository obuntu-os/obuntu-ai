#!/usr/bin/env python3
"""Offline unit tests for ObuntuDualPilotAgent (zero VMs, zero GPU)."""
import io
import json
import pathlib
import sys
import unittest

from PIL import Image

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "bench/osworld"))

import dual_pilot as dp  # noqa: E402


def _png_bytes(color=(30, 30, 30), size=(1920, 1080)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", size, color).save(buf, format="PNG")
    return buf.getvalue()


SAMPLE_XML = """<desktop>
  <frame name="Files" screencoord="(0, 0)" size="(1920, 1080)" showing="true">
    <push-button name="Save" screencoord="(100, 200)" size="(80, 30)" showing="true"/>
    <entry name="Search" screencoord="(300, 100)" size="(200, 30)" showing="true" editable="true"/>
  </frame>
</desktop>"""


class DualPilotTests(unittest.TestCase):
    def test_exact_element_id_skips_grounder(self):
        calls = []

        def fake_http(url, payload, timeout=120.0):
            calls.append(url)
            return {"choices": [{"message": {"content": '{"action":"click","element_id":"e1","say":"Click Save","plan":"Save file"}'}}]}

        agent = dp.ObuntuDualPilotAgent(
            planner_url="http://planner/v1",
            grounder_url="http://grounder/v1",
            ground_mode="off",
            use_ocr_fallback=False,
            http_fn=fake_http,
        )
        say, actions = agent.predict("Save the document", {"screenshot": _png_bytes(), "accessibility_tree": SAMPLE_XML})
        self.assertEqual(calls, ["http://planner/v1/chat/completions"])
        self.assertEqual(len(actions), 1)
        self.assertIn("pyautogui.click(140, 215)", actions[0])
        self.assertNotIn("subprocess", actions[0])

    def test_visual_target_uses_cascade_grounder(self):
        calls = []

        def fake_http(url, payload, timeout=120.0):
            calls.append(url)
            if "planner" in url:
                return {"choices": [{"message": {"content": '<think>need gear icon</think>{"action":"click","target":"gear icon top right","say":"Click gear"}'}}]}
            return {"choices": [{"message": {"content": "(500, 500)"}}]}

        agent = dp.ObuntuDualPilotAgent(
            planner_url="http://planner/v1",
            grounder_url="http://grounder/v1",
            ground_mode="off",
            use_ocr_fallback=False,
            http_fn=fake_http,
        )
        _, actions = agent.predict("Open settings", {"screenshot": _png_bytes(), "accessibility_tree": ""})
        self.assertIn("http://planner/v1/chat/completions", calls)
        self.assertGreaterEqual(sum(1 for u in calls if "grounder" in u), 2)  # Stage 1 + Stage 2 crop zoom
        self.assertIn("pyautogui.click(", actions[0])

    def test_fuzzy_repeat_stops_jitter_loop(self):
        xs = [1416, 1417, 1415, 1418, 1416]
        idx = {"i": 0}

        def fake_http(url, payload, timeout=120.0):
            if "planner" in url:
                return {"choices": [{"message": {"content": '{"action":"click","target":"search icon","say":"Click search"}'}}]}
            x = xs[min(idx["i"], len(xs) - 1)]
            return {"choices": [{"message": {"content": f"({int(x/1920*1000)}, 200)"}}]}

        agent = dp.ObuntuDualPilotAgent(
            planner_url="http://planner/v1",
            grounder_url="http://grounder/v1",
            ground_mode="off",
            crop_zoom=0,
            use_ocr_fallback=False,
            http_fn=fake_http,
        )
        shot = _png_bytes()
        got_done = False
        for step in range(6):
            idx["i"] = step
            _, actions = agent.predict("Search", {"screenshot": shot, "accessibility_tree": ""})
            if actions == ["DONE"]:
                got_done = True
                break
        self.assertTrue(got_done, "24px fuzzy bucket must break 1-3px click jitter loops")

    def test_auto_double_click_retry_on_desktop_file_icon(self):
        def fake_http(url, payload, timeout=120.0):
            if "planner" in url:
                return {"choices": [{"message": {"content": '{"action":"click","target":"report.pdf icon","say":"Click report.pdf"}'}}]}
            return {"choices": [{"message": {"content": "(500, 500)"}}]}

        agent = dp.ObuntuDualPilotAgent(
            planner_url="http://planner/v1",
            grounder_url="http://grounder/v1",
            ground_mode="retry",
            crop_zoom=0,
            use_ocr_fallback=False,
            http_fn=fake_http,
        )
        shot = _png_bytes()
        _, a1 = agent.predict("Open report.pdf", {"screenshot": shot, "accessibility_tree": ""})
        self.assertIn("pyautogui.click(", a1[0])
        _, a2 = agent.predict("Open report.pdf", {"screenshot": shot, "accessibility_tree": ""})
        self.assertIn("pyautogui.doubleClick(", a2[0])

    def test_consecutive_wait_cap(self):
        calls = {"n": 0}

        def fake_http(url, payload, timeout=120.0):
            calls["n"] += 1
            if calls["n"] <= 2:
                return {"choices": [{"message": {"content": '{"action":"wait","say":"waiting"}'}}]}
            return {"choices": [{"message": {"content": '{"action":"key","keys":"ctrl+alt+t","say":"open terminal"}'}}]}

        agent = dp.ObuntuDualPilotAgent(
            planner_url="http://planner/v1",
            grounder_url="http://grounder/v1",
            ground_mode="off",
            use_ocr_fallback=False,
            http_fn=fake_http,
        )
        shot = _png_bytes()
        _, a1 = agent.predict("Run command", {"screenshot": shot, "accessibility_tree": ""})
        self.assertEqual(a1, ["WAIT"])
        _, a2 = agent.predict("Run command", {"screenshot": shot, "accessibility_tree": ""})
        self.assertIn('pyautogui.hotkey("ctrl", "alt", "t")', a2[0])

    def test_sequence_batch_and_visual_critic(self):
        calls = {"p": 0, "g": 0}

        def fake_http(url, payload, timeout=120.0):
            if "planner" in url:
                calls["p"] += 1
                if calls["p"] == 1:
                    return {"choices": [{"message": {"content": json.dumps({
                        "action": "sequence",
                        "steps": [
                            {"action": "key", "keys": "ctrl+l"},
                            {"action": "type", "text": "https://example.com", "submit": True},
                        ],
                        "say": "Navigate to URL",
                    })}}]}
                if calls["p"] == 2:
                    return {"choices": [{"message": {"content": '{"action":"done","say":"All done"}'}}]}
                return {"choices": [{"message": {"content": '{"action":"key","keys":"ctrl+s","say":"Save first"}'}}]}
            calls["g"] += 1
            txt = payload["messages"][0]["content"][1]["text"]
            if "strict visual verification critic" in txt:
                return {"choices": [{"message": {"content": "NO: File still shows unsaved asterisk, press Ctrl+S."}}]}
            return {"choices": [{"message": {"content": "Editor window open with unsaved file."}}]}

        agent = dp.ObuntuDualPilotAgent(
            planner_url="http://planner/v1",
            grounder_url="http://grounder/v1",
            ground_mode="off",
            use_ocr_fallback=True,
            http_fn=fake_http,
        )
        # Stub OCR fallback to keep unit test pure/fast
        orig_ocr = dp._ocr_fallback_elements
        dp._ocr_fallback_elements = lambda *a, **k: []
        try:
            shot = _png_bytes()
            _, a1 = agent.predict("Open example.com and save", {"screenshot": shot, "accessibility_tree": ""})
            self.assertIn('pyautogui.hotkey("ctrl", "l")', a1[0])
            self.assertIn('pyautogui.write("https://example.com"', a1[0])
            _, a2 = agent.predict("Open example.com and save", {"screenshot": shot, "accessibility_tree": ""})
            self.assertIn('pyautogui.hotkey("ctrl", "s")', a2[0])
        finally:
            dp._ocr_fallback_elements = orig_ocr

    def test_pure_pyautogui_terminal_base64_and_task_memory_gate(self):
        calls = {"p": 0}

        def fake_http(url, payload, timeout=120.0):
            calls["p"] += 1
            if calls["p"] == 1:
                return {"choices": [{"message": {"content": json.dumps({
                    "action": "run_in_terminal",
                    "open_new": True,
                    "cmd": "python3 -c \"print('hello world')\"",
                    "subgoals": ["[DONE] open terminal", "[TODO] verify output"],
                    "facts": {"script": "hello"},
                    "say": "Run python check in terminal",
                })}}]}
            if calls["p"] == 2:
                return {"choices": [{"message": {"content": json.dumps({
                    "action": "done",
                    "subgoals": ["[DONE] open terminal", "[TODO] verify output"],
                    "say": "Premature done",
                })}}]}
            return {"choices": [{"message": {"content": json.dumps({
                "action": "key",
                "keys": "ctrl+s",
                "subgoals": ["[DONE] open terminal", "[DONE] verify output"],
                "say": "Finish saving",
            })}}]}

        agent = dp.ObuntuDualPilotAgent(
            planner_url="http://planner/v1",
            grounder_url="http://grounder/v1",
            ground_mode="off",
            use_ocr_fallback=False,
            http_fn=fake_http,
        )
        shot = _png_bytes()
        _, a1 = agent.predict("Run python script", {"screenshot": shot, "accessibility_tree": ""})
        self.assertIn("pyautogui.hotkey('ctrl', 'alt', 't')", a1[0])
        self.assertIn("base64 -d | bash", a1[0])
        self.assertNotIn("subprocess", a1[0])
        # Second call returns done while [TODO] still exists -> checklist rejects & re-prompts
        _, a2 = agent.predict("Run python script", {"screenshot": shot, "accessibility_tree": ""})
        self.assertIn('pyautogui.hotkey("ctrl", "s")', a2[0])

    def test_crosshair_verification_and_fusion_snap(self):
        # Simulate Stage 1 -> Stage 2 -> Stage 3 disagreement (>40px) triggering crosshair verification, then fusion snap
        g_calls = []

        def fake_http(url, payload, timeout=120.0):
            if "planner" in url:
                return {"choices": [{"message": {"content": '{"action":"click","target":"Save button","say":"Click Save"}'}}]}
            txt = payload["messages"][0]["content"][1]["text"]
            g_calls.append(txt[:30])
            if "red crosshair" in txt:
                return {"choices": [{"message": {"content": "OK"}}]}
            if len(g_calls) == 1:
                return {"choices": [{"message": {"content": "(80, 200)"}}]}
            if len(g_calls) == 2:
                return {"choices": [{"message": {"content": "(120, 200)"}}]}
            return {"choices": [{"message": {"content": "(145, 215)"}}]}

        agent = dp.ObuntuDualPilotAgent(
            planner_url="http://planner/v1",
            grounder_url="http://grounder/v1",
            ground_mode="off",
            use_ocr_fallback=False,
            http_fn=fake_http,
        )
        _, actions = agent.predict("Save file", {"screenshot": _png_bytes(), "accessibility_tree": SAMPLE_XML})
        self.assertTrue(any("A red crosshair" in c for c in g_calls), f"Expected crosshair call, got {g_calls}")
        self.assertIn("pyautogui.click(", actions[0])

    def test_shard_tasks_disjoint_and_complete(self):
        import run_pilot as rp

        meta = {
            "chrome": ["c1", "c2", "c3"],
            "os": ["o1", "o2"],
            "gimp": ["g1", "g2", "g3", "g4"],
        }
        shards = [rp.shard_tasks(meta, i, 3) for i in range(3)]
        seen = []
        for s in shards:
            for dom, tids in s.items():
                for t in tids:
                    seen.append((dom, t))
        expected = [(d, t) for d in sorted(meta) for t in meta[d]]
        self.assertEqual(sorted(seen), sorted(expected))
        self.assertEqual(len(seen), len(set(seen)))
        # Balanced counts: 9 tasks / 3 shards -> 3 each
        self.assertEqual([sum(len(v) for v in s.values()) for s in shards], [3, 3, 3])
        self.assertEqual(rp.shard_tasks(meta, 0, 1), meta)
        with self.assertRaises(ValueError):
            rp.shard_tasks(meta, 3, 3)

    def test_json_repair_and_truncated_action_recovery(self):
        # Small-model typo: {"k=v"} inside facts
        bad_facts = '{"action":"click","element_id":"e61","say":"Open filter","facts":{"filters_button_clicked=True"}}'
        parsed = dp._parse_json_object(bad_facts)
        self.assertIsNotNone(parsed)
        self.assertEqual(parsed["action"], "click")
        self.assertEqual(parsed["element_id"], "e61")
        self.assertEqual(parsed["facts"], {"filters_button_clicked": "True"})

        # Truncated JSON tail still recovers action + element_id + say
        trunc = '{"action":"click","element_id":"e61","say":"Click dropdown","subgoals":["[ACTIVE] Open'
        rec = dp._parse_json_object(trunc)
        self.assertIsNotNone(rec)
        self.assertEqual(rec["action"], "click")
        self.assertEqual(rec["element_id"], "e61")

    def test_terminal_auto_open_and_cmd_repeat_dedup(self):
        calls = {"n": 0}

        def fake_http(url, payload, timeout=120.0):
            calls["n"] += 1
            if calls["n"] <= 3:
                return {"choices": [{"message": {"content": json.dumps({
                    "action": "run_in_terminal",
                    "open_new": False,
                    "cmd": "gsettings set org.gnome.Terminal.Legacy.Profile default-size-columns 132",
                    "say": f"Attempt {calls['n']}",
                })}}]}
            return {"choices": [{"message": {"content": '{"action":"done","say":"Verified done"}'}}]}

        agent = dp.ObuntuDualPilotAgent(
            planner_url="http://planner/v1",
            grounder_url="http://grounder/v1",
            ground_mode="off",
            use_ocr_fallback=False,
            http_fn=fake_http,
        )
        # First call has open_new=False on a non-terminal screen -> auto-upgrades to open_new=True (ctrl+alt+t)
        _, a1 = agent.predict("Resize terminal", {"screenshot": _png_bytes((20, 20, 20)), "accessibility_tree": SAMPLE_XML})
        self.assertIn("pyautogui.hotkey('ctrl', 'alt', 't')", a1[0])
        # Second call immediately follows run_in_terminal -> reuses focused terminal (no duplicate ctrl+alt+t)
        _, a2 = agent.predict("Resize terminal", {"screenshot": _png_bytes((30, 30, 30)), "accessibility_tree": SAMPLE_XML})
        self.assertIn("base64 -d | bash", a2[0])
        self.assertNotIn("pyautogui.hotkey('ctrl', 'alt', 't')", a2[0])
        # Third call repeats the exact same cmd -> dedup guard re-prompts and switches to done
        _, a3 = agent.predict("Resize terminal", {"screenshot": _png_bytes((40, 40, 40)), "accessibility_tree": SAMPLE_XML})
        self.assertEqual(a3, ["DONE"])

    def test_terminal_top_bar_prevents_duplicate_open_new(self):
        top_bar_term_xml = """<desktop>
          <frame name="gnome-shell" screencoord="(0, 0)" size="(1920, 1080)" showing="true">
            <label name="Terminal" screencoord="(80, 4)" size="(70, 22)" showing="true"/>
          </frame>
        </desktop>"""

        def fake_http(url, payload, timeout=120.0):
            return {"choices": [{"message": {"content": json.dumps({
                "action": "run_in_terminal",
                "open_new": True,
                "cmd": "ls -la",
                "say": "List files",
            })}}]}

        agent = dp.ObuntuDualPilotAgent(
            planner_url="http://vlm/v1",
            planner_vision=True,
            grounder_url="http://vlm/v1",
            ground_mode="off",
            use_ocr_fallback=False,
            http_fn=fake_http,
        )
        _, a1 = agent.predict("List files", {"screenshot": _png_bytes(), "accessibility_tree": top_bar_term_xml})
        self.assertIn("base64 -d | bash", a1[0])
        self.assertNotIn("pyautogui.hotkey('ctrl', 'alt', 't')", a1[0])

    def test_planner_vision_sends_image_and_handles_missing_screenshot(self):
        seen_payloads = []

        def fake_http(url, payload, timeout=120.0):
            seen_payloads.append((url, payload))
            return {"choices": [{"message": {"content": '{"action":"click","element_id":"e1","say":"Click Save"}'}}]}

        agent = dp.ObuntuDualPilotAgent(
            planner_url="http://vlm/v1",
            planner_model="obuntu-actor-pro",
            planner_vision=True,
            grounder_url="http://vlm/v1",
            grounder_model="obuntu-actor-pro",
            ground_mode="off",
            use_ocr_fallback=True,
            http_fn=fake_http,
        )
        orig_ocr = dp._ocr_fallback_elements
        dp._ocr_fallback_elements = lambda *a, **k: []
        try:
            # Missing screenshot (e.g. VM disconnect) returns WAIT safely without crashing
            _, a_none = agent.predict("Save file", {"screenshot": None, "accessibility_tree": ""})
            self.assertEqual(a_none, ["WAIT"])
            self.assertEqual(len(seen_payloads), 0)

            # Real screenshot: planner receives multimodal content and skips redundant grounder.describe()
            _, a_ok = agent.predict("Save file", {"screenshot": _png_bytes(), "accessibility_tree": SAMPLE_XML})
            self.assertEqual(len(seen_payloads), 1)
            user_content = seen_payloads[0][1]["messages"][1]["content"]
            self.assertIsInstance(user_content, list)
            self.assertEqual(user_content[0]["type"], "image_url")
            self.assertTrue(user_content[0]["image_url"]["url"].startswith("data:image/jpeg;base64,"))
            self.assertIn("pyautogui.click(140, 215)", a_ok[0])
        finally:
            dp._ocr_fallback_elements = orig_ocr

    def test_stuck_with_infeasible_reason_emits_fail(self):
        def fake_http(url, payload, timeout=120.0):
            return {"choices": [{"message": {"content": json.dumps({
                "action": "click",
                "element_id": "e1",
                "say": "Clicking Convert, though GIMP does not support CMYK mode natively",
            })}}]}

        agent = dp.ObuntuDualPilotAgent(
            planner_url="http://vlm/v1",
            planner_vision=True,
            grounder_url="http://vlm/v1",
            ground_mode="off",
            use_ocr_fallback=False,
            http_fn=fake_http,
        )
        shot = _png_bytes()
        last_act = None
        for _ in range(6):
            _, last_act = agent.predict("Convert image to CMYK in GIMP", {"screenshot": shot, "accessibility_tree": SAMPLE_XML})
            if last_act in (["DONE"], ["FAIL"]):
                break
        self.assertEqual(last_act, ["FAIL"])


class NativeOwlAndTimeoutsTests(unittest.TestCase):
    def test_native_owl_parse_actions_and_fail_terminate(self):
        import native_owl_agent as owl

        # Single-quoted text + relative coords + triple_click + terminate(failure)
        _, c_click = owl.parse_owl_response(
            'Action: Click menu\n<tool_call>\n{"name":"computer_use","arguments":{"action":"left_click","coordinate":[500,250]}}\n</tool_call>',
            1920,
            1080,
        )
        self.assertEqual(c_click, ["import pyautogui\npyautogui.click(960, 270)"])

        _, c_type = owl.parse_owl_response(
            'Action: Type text\n<tool_call>\n{"name":"computer_use","arguments":{"action":"type","text":"It\'s ok","enter":1}}\n</tool_call>',
            1920,
            1080,
        )
        self.assertEqual(len(c_type), 1)
        self.assertIn('pyautogui.write("It\'s ok"', c_type[0])
        self.assertIn("pyautogui.press('enter')", c_type[0])

        _, c_key = owl.parse_owl_response(
            '<tool_call>{"name":"computer_use","arguments":{"action":"key","keys":["Control_L","Return"]}}</tool_call>',
            1920,
            1080,
        )
        self.assertEqual(c_key, ['import pyautogui\npyautogui.hotkey("ctrl", "enter")'])

        _, c_fail = owl.parse_owl_response(
            'Action: Infeasible\n<tool_call>{"name":"computer_use","arguments":{"action":"terminate","status":"failure"}}</tool_call>',
            1920,
            1080,
        )
        self.assertEqual(c_fail, ["FAIL"])

        _, c_ok = owl.parse_owl_response(
            'Action: Finished\n<tool_call>{"name":"computer_use","arguments":{"action":"terminate","status":"success"}}</tool_call>',
            1920,
            1080,
        )
        self.assertEqual(c_ok, ["DONE"])

    def test_native_owl_agent_openai_tool_calls_and_history(self):
        import native_owl_agent as owl

        seen = []
        replies = [
            {
                "choices": [{
                    "message": {
                        "content": "Action: Double click icon",
                        "tool_calls": [{
                            "function": {
                                "name": "computer_use",
                                "arguments": '{"action":"double_click","coordinate":[100,200]}',
                            }
                        }],
                    }
                }]
            },
            {
                "choices": [{
                    "message": {
                        "content": 'Action: Done\n<tool_call>\n{"name":"computer_use","arguments":{"action":"terminate","status":"success"}}\n</tool_call>'
                    }
                }]
            },
        ]

        def fake_http(url, payload, timeout=180.0):
            seen.append(payload)
            return replies[len(seen) - 1]

        agent = owl.ObuntuNativeOwlAgent(
            base_url="http://local/v1",
            model="gui-owl-1.5-8b",
            history_n=2,
            http_fn=fake_http,
        )
        # Missing screenshot -> WAIT without calling model
        _, a0 = agent.predict("Open app", {"screenshot": None})
        self.assertEqual(a0, ["WAIT"])
        self.assertEqual(len(seen), 0)

        _, a1 = agent.predict("Open app", {"screenshot": _png_bytes()})
        self.assertEqual(a1, ["import pyautogui\npyautogui.doubleClick(192, 216)"])

        _, a2 = agent.predict("Open app", {"screenshot": _png_bytes((50, 50, 50))})
        self.assertEqual(a2, ["DONE"])
        # Second call includes prior screenshot + assistant turn + current screenshot
        self.assertEqual(len(seen[1]["messages"]), 4)
        self.assertIn("<tool_call>", seen[1]["messages"][2]["content"][0]["text"])

    def test_patch_controller_timeouts_adds_default_and_preserves_explicit(self):
        import types
        import run_pilot as rp

        calls = []

        class FakeRequests:
            class exceptions:
                ReadTimeout = TimeoutError

            @staticmethod
            def get(url, **kw):
                calls.append(("get", url, kw))
                return "ok"

            @staticmethod
            def post(url, **kw):
                calls.append(("post", url, kw))
                return "ok"

        fake_mod = types.SimpleNamespace(requests=FakeRequests)
        rp.patch_controller_timeouts(fake_mod, default_timeout=25.0)
        rp.patch_controller_timeouts(fake_mod, default_timeout=99.0)  # idempotent

        fake_mod.requests.get("http://localhost:5000/accessibility")
        fake_mod.requests.get("http://localhost:5000/screenshot", timeout=10)
        fake_mod.requests.post("http://localhost:5000/file", data={"file_path": "/tmp/a"})

        self.assertEqual(calls[0][2]["timeout"], 25.0)
        self.assertEqual(calls[1][2]["timeout"], 10)
        self.assertEqual(calls[2][2]["timeout"], 25.0)
        self.assertIs(fake_mod.requests.exceptions.ReadTimeout, TimeoutError)

    def test_keep_vm_local_raises_docker_client_timeout(self):
        import types
        import run_pilot as rp

        class FakeProvider:
            def __init__(self):
                self.client = types.SimpleNamespace(
                    api=types.SimpleNamespace(timeout=60),
                    containers=types.SimpleNamespace(run=lambda *a, **k: (a, k)),
                )

            def _get_available_port(self, start):
                return start

        rp.keep_vm_local(FakeProvider)
        prov = FakeProvider()
        self.assertEqual(prov.client.api.timeout, 300)


if __name__ == "__main__":
    unittest.main()
