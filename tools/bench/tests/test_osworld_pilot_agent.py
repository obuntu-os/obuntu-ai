#!/usr/bin/env python3
"""Offline tests for the OSWorld 2.1 adapter (tools/bench/osworld/pilot_agent.py). No VM, no model, no network.

    python3 tools/bench/tests/test_osworld_pilot_agent.py
"""
from __future__ import annotations

import sys

sys.dont_write_bytecode = True

import io  # noqa: E402
import json  # noqa: E402
import os  # noqa: E402
import pathlib  # noqa: E402
import tempfile  # noqa: E402
import unittest  # noqa: E402

_TMP = tempfile.mkdtemp(prefix="osworld-adapter-tests-")
os.environ.update(HOME=_TMP, XDG_STATE_HOME=f"{_TMP}/state", XDG_CACHE_HOME=f"{_TMP}/cache",
                  XDG_CONFIG_HOME=f"{_TMP}/config", XDG_RUNTIME_DIR=f"{_TMP}/run")
pathlib.Path(f"{_TMP}/run").mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "osworld"))
try:
    import pilot_agent as PA  # noqa: E402
except Exception as e:  # the Obuntu OS checkout (overlay/) is needed for Pilot's own modules
    PA = None
    _WHY = f"Pilot modules not importable ({e}); set OBUNTU_OS_DIR"
else:
    _WHY = ""

S = "https://accessibility.ubuntu.example.org/ns/state"
C = "https://accessibility.ubuntu.example.org/ns/component"
TREE = f"""<desktop-frame xmlns:st="{S}" xmlns:cp="{C}">
 <frame name="Text Editor" st:showing="true" st:visible="true" cp:screencoord="(0, 0)" cp:size="(1920, 1080)">
  <push-button name="Cancel" st:showing="true" st:visible="true" st:enabled="true" cp:screencoord="(1500, 900)" cp:size="(80, 30)"/>
  <push-button name="Save" st:showing="true" st:visible="true" st:enabled="true" cp:screencoord="(1600, 900)" cp:size="(80, 30)"/>
  <entry name="File name" st:showing="true" st:visible="true" st:editable="true" cp:screencoord="(400, 200)" cp:size="(600, 32)">notes.txt</entry>
  <push-button name="Hidden" st:showing="false" cp:screencoord="(10, 10)" cp:size="(30, 30)"/>
  <push-button name="Off screen" st:showing="true" st:visible="true" cp:screencoord="(4000, 10)" cp:size="(30, 30)"/>
 </frame>
</desktop-frame>"""


def png(color=(240, 240, 240)) -> bytes:
    from PIL import Image  # type: ignore
    buf = io.BytesIO()
    Image.new("RGB", (1920, 1080), color).save(buf, format="PNG")
    return buf.getvalue()


def reply(obj) -> dict:
    return {"choices": [{"message": {"role": "assistant", "content": json.dumps(obj)}}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 5}}


class FakeServer:
    """The actor's replies in order; GroundCascade zoom queries (no system message) answer the crop centre."""

    def __init__(self, *replies):
        self.replies, self.calls = list(replies), []

    def __call__(self, url, body, headers, timeout):
        self.calls.append(body)
        if not any(m.get("role") == "system" for m in body.get("messages", [])):
            return {"choices": [{"message": {"content": "(500, 500)"}}]}
        return reply(self.replies.pop(0)) if self.replies else reply({"action": "done", "text": "ok"})


@unittest.skipIf(PA is None, _WHY)
class AdapterTests(unittest.TestCase):
    def agent(self, server, mode="retry"):
        os.environ["OBUNTU_GROUND_CASCADE"] = "off"   # zoom stages tested in the OS repo; keep these deterministic
        a = PA.ObuntuPilotAgent(transport=server, probe=lambda *_a: ["obuntu-actor-vl"], ground_mode=mode)
        a.log_dir = pathlib.Path(tempfile.mkdtemp(prefix="osworld-task-"))
        return a

    def test_tree_becomes_elements_with_exact_boxes(self):
        els = PA.parse_a11y_tree(TREE, (1920, 1080))
        names = [(e.name, e.role) for e in els]
        self.assertIn(("Save", "button"), names)
        self.assertIn(("File name", "textbox"), names)
        self.assertNotIn("Hidden", [n for n, _ in names])
        self.assertNotIn("Off screen", [n for n, _ in names])
        save = next(e for e in els if e.name == "Save")
        self.assertEqual((save.rect.x, save.rect.y, save.rect.w, save.rect.h), (1600, 900, 80, 30))
        self.assertEqual(PA.parse_a11y_tree("<not xml", (10, 10)), [])

    def test_actions_become_pyautogui(self):
        A = PA.PilotAction
        self.assertEqual(PA.to_pyautogui(A(kind="click", x=10, y=20)), "import pyautogui\npyautogui.click(10, 20)")
        self.assertIn("pyautogui.hotkey(\"ctrl\", \"l\")", PA.to_pyautogui(A(kind="key", keys="Ctrl+L")))
        self.assertIn("pyautogui.press(\"enter\")", PA.to_pyautogui(A(kind="key", keys="Return")))
        t = PA.to_pyautogui(A(kind="type", text='say "hi"', submit=True))
        self.assertIn('pyautogui.write("say \\"hi\\"", interval=0.02)', t)
        self.assertIn("pyautogui.press('enter')", t)
        self.assertIn("pyautogui.scroll(-15, x=5, y=6)", PA.to_pyautogui(A(kind="scroll", x=5, y=6, direction="down", amount=5)))
        self.assertEqual(PA.to_pyautogui(A(kind="wait")), "WAIT")
        self.assertIn("['google-chrome']", PA.to_pyautogui(A(kind="open_app", target="Chrome")))
        self.assertIsNone(PA.to_pyautogui(A(kind="open_app", target="rm -rf /")))
        self.assertIsNone(PA.to_pyautogui(A(kind="set", target="audio.volume", text="40")))

    def test_obuntu_settings_are_not_offered_on_osworld(self):
        self.assertNotIn('"action":"set"', PA.jsonplan.PIXELS_SYSTEM)
        self.assertIn("Ubuntu GNOME desktop", PA.jsonplan.PIXELS_SYSTEM)

    @unittest.skipIf(PA is not None and PA.CG is None, "click grounding not in this OS checkout")
    def test_near_miss_snaps_onto_the_tree_box_and_is_logged(self):
        # Actor Pro answers on a 0..1000 grid: (853, 856) -> (1638, 925) px, 8 px below Save
        a = self.agent(FakeServer({"action": "click", "x": 853, "y": 864, "say": "Clicking Save"}), mode="snap")
        resp, acts = a.predict("save the file", {"screenshot": png(), "accessibility_tree": TREE})
        self.assertEqual(acts, ["import pyautogui\npyautogui.click(1640, 915)"])
        rows = [json.loads(x) for x in (a.log_dir / "clicks.jsonl").read_text().splitlines()]
        self.assertEqual((rows[0]["how"], rows[0]["to"]["name"]), ("snap", "Save"))

    @unittest.skipIf(PA is not None and PA.CG is None, "click grounding not in this OS checkout")
    def test_no_change_retries_once_on_the_named_control_without_asking_the_model(self):
        srv = FakeServer({"action": "click", "x": 800, "y": 847, "say": "Clicking Save"})   # lands inside Cancel
        a = self.agent(srv)
        obs = {"screenshot": png(), "accessibility_tree": TREE}
        _r, acts = a.predict("save the file", obs)
        self.assertEqual(acts, ["import pyautogui\npyautogui.click(1540, 915)"])
        calls = len(srv.calls)
        _r, acts = a.predict("save the file", obs)                    # same screen: nothing changed
        self.assertEqual(acts, ["import pyautogui\npyautogui.click(1640, 915)"])
        self.assertEqual(len(srv.calls), calls, "the retry needs no model call")
        _r, acts = a.predict("save the file", obs)                    # still nothing: back to the model, no 2nd retry
        self.assertEqual(acts, ["DONE"])
        rows = [json.loads(x) for x in (a.log_dir / "clicks.jsonl").read_text().splitlines()]
        self.assertEqual([r.get("check") for r in rows if "check" in r], ["no_effect", "no_effect"])
        self.assertTrue(any("changed nothing" in h for h in a.session.history))

    def test_done_and_questions(self):
        a = self.agent(FakeServer({"action": "ask_user", "text": "Which file?"}))
        resp, acts = a.predict("open the file", {"screenshot": png(), "accessibility_tree": None})
        self.assertEqual((resp, acts), ("Which file?", []))
        a.reset()
        self.assertIsNone(a.session)

    def test_repeating_gets_a_note_then_ends_as_pilot_would_hand_over(self):
        a = self.agent(FakeServer(*[{"action": "wait", "say": "Waiting"}] * 9), mode="off")
        obs = {"screenshot": png(), "accessibility_tree": TREE}
        acts = [a.predict("save the file", obs)[1] for _ in range(5)]
        self.assertEqual(acts, [["WAIT"]] * 4 + [["DONE"]])
        self.assertEqual(sum("times and the screen did not change" in h for h in a.session.history), 2)   # turns 3 and 4
        self.assertTrue(json.loads((a.log_dir / "clicks.jsonl").read_text().splitlines()[-1])["stuck"])
        a.reset()
        self.assertEqual(a.predict("save the file", obs)[1], ["WAIT"])   # the next task starts from zero


class KeepVmLocalTests(unittest.TestCase):
    def test_ports_bound_to_loopback_and_8080_left_free(self):
        import importlib.util
        spec = importlib.util.spec_from_file_location("run_pilot_t", pathlib.Path(__file__).resolve().parents[1] / "osworld" / "run_pilot.py")
        rp = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(rp)
        seen = {}

        class Containers:
            def run(self, image, **kw):
                seen.update(kw, image=image)
                return "c"

            def list(self):
                return ["x"]

        class Provider:
            def __init__(self, region):
                self.client = type("C", (), {"containers": Containers(), "ping": lambda s: True})()

            def _get_available_port(self, start):
                return start

        rp.keep_vm_local(Provider)
        p = Provider("")
        self.assertEqual((p._get_available_port(8080), p._get_available_port(5000)), (18080, 5000))
        self.assertEqual(p.client.containers.run("img", ports={5000: 5000, 8080: 18080}, environment={"RAM_SIZE": "4G"}), "c")
        self.assertEqual(seen["ports"], {5000: ("127.0.0.1", 5000), 8080: ("127.0.0.1", 18080)})
        self.assertEqual(seen["environment"], {"RAM_SIZE": "4G", "NETWORK": "user", "USER_PORTS": "5000,9222,8080"})
        self.assertEqual(p.client.containers.list(), ["x"])   # everything else is the real client
        self.assertTrue(p.client.ping())


if __name__ == "__main__":
    unittest.main(verbosity=1)
