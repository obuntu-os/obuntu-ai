#!/usr/bin/env python3
"""Offline tests for tools/datasets (Obuntu model data generators).

Run:  python3 tools/datasets/tests/test_generators.py
Fixtures only: hand-made PNGs, a fake AT-SPI tree, synthetic WAVs. These tests never start a compositor,
never open a display, microphone or network connection, and never run a model. A subprocess call that
would start a sandbox or compositor fails the test.
"""
from __future__ import annotations

import array
import atexit
import json
import re
import math
import os
import pathlib
import shutil
import stat
import sys
import tempfile
import unittest
import wave
from unittest import mock

_TMP = tempfile.mkdtemp(prefix="obuntu-datasets-tests-")
atexit.register(shutil.rmtree, _TMP, True)
os.environ.update(HOME=_TMP, XDG_STATE_HOME=f"{_TMP}/state", XDG_CACHE_HOME=f"{_TMP}/cache",
                  XDG_CONFIG_HOME=f"{_TMP}/config", XDG_RUNTIME_DIR=f"{_TMP}/run", XDG_DATA_HOME=f"{_TMP}/data")
pathlib.Path(f"{_TMP}/run").mkdir(parents=True)
HERE = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))

import gen_actions  # noqa: E402
import gen_eval  # noqa: E402
import gen_router  # noqa: E402
import gen_ui_grounding as G  # noqa: E402
import obuntu_schema as S  # noqa: E402
import voice_adapt as V  # noqa: E402

W, H = G.W, G.H


def _no_process(*a, **k):
    raise AssertionError(f"tests must not start processes: {a[:1]}")


class SchemaTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.actions = S.load_all()

    def test_loads_everything_with_unique_ids(self):
        ids = [a["id"] for a in self.actions]
        self.assertEqual(len(ids), len(set(ids)))
        sources = {a["source"] for a in self.actions}
        self.assertTrue({"menu", "bind", "cli"} <= sources)
        self.assertGreater(len(self.actions), 300)
        for a in self.actions:
            self.assertIn(a["safety"], ("safe", "confirm", "blocked"))

    def test_workspace_binds_fold_into_one_slotted_action(self):
        ws = [a for a in self.actions if a["id"] == "bind.workspace"]
        self.assertEqual(len(ws), 1)
        self.assertEqual(ws[0]["slots"]["n"]["maximum"], 10)
        self.assertFalse(any(a["id"].startswith("bind.workspaces.switch-to-workspace-") for a in self.actions))

    def test_power_and_removal_need_confirmation(self):
        by = {a["id"]: a for a in self.actions}
        self.assertEqual(by["menu.system.sys_reboot"]["safety"], "confirm")
        self.assertEqual(S.safety_for("Remove Package", "obuntu-pkg remove"), "confirm")
        self.assertEqual(S.safety_for("Toggle night light"), "safe")

    def test_usage_parser(self):
        self.assertEqual(S._usage_subcommands("{region|monitor|window [--edit]|edit [file]|purge}"),
                         ["region", "monitor", "window", "edit", "purge"])
        self.assertEqual(S._usage_subcommands("fine-steps on|off"), ["fine-steps"])

    def test_clean_label(self):
        self.assertEqual(S.clean_label("Ask AI / Pilot (@) (Super+A)"), "Ask AI / Pilot")
        self.assertEqual(S.clean_label("Switch Dark ↔ Light"), "Switch Dark or Light")

    def test_pilot_kinds_match_pilot_code(self):
        sys.path.insert(0, str(S.LIB_DIR))
        from computer.providers import base, jsonplan
        self.assertEqual(S.PILOT_PIXEL_KINDS, base.PIXEL_KINDS)
        self.assertEqual(S.PILOT_SEMANTIC_KINDS, base.SEMANTIC_KINDS)
        self.assertEqual(S.PILOT_CONTROL_KINDS, base.CONTROL_KINDS)
        self.assertEqual(S.PLAN_ELEMENT_ACTIONS, jsonplan.ELEMENT_ACTIONS)
        self.assertEqual(S.PLAN_PIXEL_ACTIONS, jsonplan.PIXEL_ACTIONS)

    def test_intent_schema(self):
        sch = S.intent_output_schema(["a", "b"])
        self.assertEqual(sch["properties"]["action_id"]["enum"], ["a", "b", "none"])


class ActionsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.out = pathlib.Path(_TMP, "actions")
        cls.stats = gen_actions.generate(cls.out, per_action=10)
        cls.rows = [json.loads(ln) for ln in (cls.out / "utterances.jsonl").read_text().splitlines()]

    def test_outputs(self):
        for f in ("actions.jsonl", "intent_schema.json", "utterances.jsonl", "stats.json"):
            self.assertTrue((self.out / f).is_file(), f)
        self.assertEqual(set(self.stats["by_split"]), {"train", "dev", "test"})
        self.assertGreater(self.stats["noise"], 0)

    def test_everyday_phrasing_is_in_the_data(self):
        by = {(r["text"], r["action_id"]) for r in self.rows}
        self.assertIn(("make it louder", "os.volume_step"), by)
        louder = [r for r in self.rows if r["text"] == "make it louder"]
        self.assertEqual(louder[0]["argv"][-1], "10%+")
        # "open X" is never labelled as installing X
        opens = [r for r in self.rows if re.match(r"^(open|launch|start) ", r["text"])]
        self.assertTrue(opens)
        self.assertFalse([r for r in opens if r["action_id"].startswith("menu.install.")])

    def test_slots_resolved_into_argv(self):
        slotted = [r for r in self.rows if r["slots"]]
        self.assertTrue(slotted)
        for r in slotted:
            self.assertFalse(any("{" in t for t in r["argv"]), r)
        ws = [r for r in self.rows if r["action_id"] == "bind.workspace"]
        self.assertTrue(ws)
        for r in ws:
            self.assertEqual(r["argv"][:3], ["hyprctl", "dispatch", "workspace"])
            self.assertEqual(r["argv"][3], str(r["slots"]["n"]))

    def test_splits_are_by_template_family(self):
        fam = {}
        for r in self.rows:
            fam.setdefault((r["action_id"], r["template"]), set()).add(r["split"])
        self.assertTrue(all(len(s) == 1 for s in fam.values()))

    def test_no_doubled_suffixes(self):
        self.assertFalse(any("for me for me" in r["text"] or r["text"].startswith("please") and
                             r["text"].endswith(" please") for r in self.rows))

    def test_paraphrase_hook_is_loopback_only(self):
        with self.assertRaises(ValueError):
            gen_actions.local_paraphrases("open files", "https://api.example.com/v1", "m")


class RouterTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        acts = pathlib.Path(_TMP, "actions-r")
        gen_actions.generate(acts, per_action=6)
        cls.out = pathlib.Path(_TMP, "router")
        cls.stats = gen_router.generate(acts, cls.out, tasks=80)
        cls.rows = [json.loads(ln) for ln in (cls.out / "router.jsonl").read_text().splitlines()]

    def test_every_route_present(self):
        self.assertEqual(set(self.stats["by_route"]), set(gen_router.ROUTES))

    def test_row_contract(self):
        for r in self.rows:
            self.assertIn(r["route"], gen_router.ROUTES)
            self.assertIn(r["perception"], gen_router.PERCEPTION)
            if r["route"] == "act":
                self.assertTrue(r["action"]["id"])
            else:
                self.assertIsNone(r["action"])
            if r["perception"] != "none":
                self.assertTrue(r["needs_screen"])
            if r["route"] in ("type", "stop", "act"):
                self.assertFalse(r["needs_screen"])

    def test_atspi_preferred_over_vision(self):
        ground = [r for r in self.rows if r["route"] in ("ground", "pilot")]
        self.assertTrue(all(r["perception"] == "atspi" for r in ground))
        self.assertTrue(any(r["perception"] == "vision" for r in self.rows))

    def test_no_private_words_in_generators(self):
        """Private words (names, hosts, networks) come from the environment, never from the repo:
        OBUNTU_PRIVATE_WORDS="word1,word2" python3 tools/datasets/tests/test_generators.py"""
        words = [w.strip().lower() for w in os.environ.get("OBUNTU_PRIVATE_WORDS", "").split(",") if w.strip()]
        for f in HERE.glob("*.py"):
            text = f.read_text().lower()
            for w in words:
                self.assertNotIn(w, text, f.name)


# ------------------------------------------------------------------------------------------------ grounding
def _fixture_capture(root: pathlib.Path) -> dict:
    """Hand-made scene: top bar strip, a full-screen launcher list (one row scrolled out of view),
    and a popup card (surface-relative AT-SPI extents) drawn at a known screen offset."""
    from PIL import Image, ImageDraw
    (root / "images").mkdir(parents=True)
    (root / "a11y").mkdir()
    (root / "baselines").mkdir()
    base = Image.new("RGB", (W, H), (10, 12, 20))
    ImageDraw.Draw(base).rectangle([0, 0, W, 23], fill=(30, 30, 40))
    base.save(root / "baselines/demo.png")
    shot = base.copy()
    d = ImageDraw.Draw(shot)
    ox, oy, pw, ph, pad = 1500, 40, 380, 200, 12      # popup surface (0,0,400,240) has 10 px of transparent margin
    d.rectangle([ox + 10, oy + 10, ox + 10 + pw - 1, oy + 10 + ph - 1], fill=(240, 240, 235))
    d.rectangle([ox + 10 + pad, oy + 10 + pad, ox + 10 + 120, oy + 10 + 40], fill=(50, 90, 200))
    d.rectangle([ox + 10 + pw - pad - 100, oy + 10 + ph - pad - 30, ox + 10 + pw - pad - 1, oy + 10 + ph - pad - 1],
                fill=(50, 200, 90))
    shot.save(root / "images/scene.png")
    TB, FS, POP = [0, 0, W, 24], [0, 0, W, H], [0, 0, 400, 240]
    lst = [648, 242, 624, 152]

    def el(role, name, ext, frame, clip=None, showing=True):
        return {"role": role, "name": name, "ext": ext, "showing": showing, "frame": frame,
                "clip": clip or frame, "depth": 2}
    els = [el("push button", "Workspace 1", [37, 0, 18, 24], TB),
           el("push button", "Hidden", None, TB, showing=False),
           el("list item", "Apps", [648, 242, 624, 38], FS, lst),
           el("list item", "Appearance", [648, 280, 624, 38], FS, lst),
           el("list item", "Scrolled away", [648, 546, 624, 38], FS, lst),
           # popup content box: (pad+10 .. pw-pad+10) x (pad+10 .. ph-pad+10) in surface coordinates
           el("push button", "Power saver", [10 + pad, 10 + pad, 108, 28], POP),
           el("push button", "Balanced", [10 + pw - pad - 100, 10 + ph - pad - 30, 100, 30], POP)]
    (root / "a11y/scene.json").write_text(json.dumps(els))
    (root / "captures.json").write_text(json.dumps({"captures": [
        {"scene": "fixture", "theme": "demo", "image": "images/scene.png", "a11y": "a11y/scene.json",
         "baseline": "baselines/demo.png"}], "resolution": [W, H], "sandbox": {"fixture": True}}))
    return {"origin": (ox, oy)}


class GroundingTests(unittest.TestCase):
    def test_sandbox_argv_isolation_flags(self):
        cfg = pathlib.Path(_TMP, "cfg")
        argv = G.build_sandbox_argv(sway_root=pathlib.Path("/opt/sway"), out=pathlib.Path("/tmp/x"), cfg=cfg,
                                    inner_args=[])
        s = " ".join(argv)
        self.assertEqual(argv[0], "bwrap")
        self.assertIn("--ro-bind / /", s)
        self.assertIn("--dev /dev", s)
        self.assertIn(f"--ro-bind {cfg}/empty /dev/dri", s)
        for flag in ("--unshare-all", "--die-with-parent", "--clearenv", "--new-session"):
            self.assertIn(flag, argv)
        for p in ("/home", "/root", "/run", "/tmp", "/sys/class/power_supply", "/sys/class/net"):
            self.assertIn(f"--tmpfs {p}", s)
        self.assertNotIn("--share-net", argv)
        self.assertNotIn("--dev-bind", argv)
        self.assertIn("--hostname", argv)

    def test_resource_wrapper_is_polite(self):
        w = G.resource_wrapper(memory_max="")
        self.assertEqual(w[:3], ["nice", "-n", "19"])

    def test_capture_refuses_on_a_workstation(self):
        with mock.patch.dict(os.environ, {"OBUNTU_DATAGEN_DISPOSABLE": ""}):
            self.assertTrue(G.disposable_refusal(False))
            self.assertTrue(G.disposable_refusal(True))
        with mock.patch.dict(os.environ, {"OBUNTU_DATAGEN_DISPOSABLE": "1"}), \
                mock.patch.object(G, "has_graphical_session", return_value="a Wayland session socket"):
            self.assertIn("not a disposable machine", G.disposable_refusal(True))
        with mock.patch.dict(os.environ, {"OBUNTU_DATAGEN_DISPOSABLE": "1"}), \
                mock.patch.object(G, "has_graphical_session", return_value=""):
            self.assertEqual(G.disposable_refusal(True), "")

    def test_main_without_confirmation_starts_nothing(self):
        sr = pathlib.Path(_TMP, "fake-sway/usr/bin")
        sr.mkdir(parents=True, exist_ok=True)
        (sr / "sway").write_text("")
        with mock.patch.object(G.subprocess, "Popen", _no_process), mock.patch.object(G.subprocess, "run", _no_process), \
                mock.patch.dict(os.environ, {"OBUNTU_DATAGEN_DISPOSABLE": ""}):
            with self.assertRaises(SystemExit):
                G.main(["--out", f"{_TMP}/g-out", "--sway-root", f"{_TMP}/fake-sway"])

    def test_inner_refuses_outside_sandbox(self):
        with mock.patch.dict(os.environ, {"OBUNTU_DATAGEN_SANDBOX": "", "OBUNTU_DATAGEN_DISPOSABLE": ""}):
            with self.assertRaises(G.NotSandboxed):
                G.assert_sandboxed()

    def test_net_ifaces_fixture(self):
        p = pathlib.Path(_TMP, "netdev")
        p.write_text("Inter-|   Receive\n face |bytes\n    lo: 0 0\n  eth0: 1 2\n")
        self.assertEqual(G.net_ifaces(str(p)), ["lo", "eth0"])

    def test_geometry_helpers(self):
        self.assertEqual(G.intersect([0, 0, 10, 10], [5, 5, 10, 10]), [5, 5, 5, 5])
        self.assertAlmostEqual(G.inside_fraction([0, 0, 10, 10], [5, 0, 10, 10]), 0.5)
        self.assertEqual(G.union([[0, 0, 5, 5], [10, 10, 5, 5]]), [0, 0, 15, 15])
        self.assertIsNone(G.localize_by_content([0, 0, 100, 100], [0, 0, 50, 50], [0, 0, 10, 10]))

    def test_build_from_fixture(self):
        root = pathlib.Path(_TMP, "cap")
        fx = _fixture_capture(root)
        with mock.patch.object(G.subprocess, "Popen", _no_process):
            stats = G.build_records(root, limit=50, per_scene=50)
        recs = [json.loads(ln) for ln in (root / "records.jsonl").read_text().splitlines()]
        names = {r["target"]["name"]: r for r in recs}
        self.assertNotIn("Scrolled away", names)       # clipped by its scrolled list
        self.assertNotIn("Hidden", names)
        self.assertIn("Apps", names)
        self.assertEqual(names["Apps"]["target"]["bbox"], [648, 242, 1272, 280])
        self.assertEqual(names["Apps"]["origin"], "layer-0,0")
        # popup buttons placed by diff localisation at the drawn offset
        ps = names["Power saver"]
        self.assertEqual(ps["origin"], "diff-localised")
        x1, y1 = ps["target"]["bbox"][:2]
        self.assertLessEqual(abs(x1 - (fx["origin"][0] + 22)), 2)
        self.assertLessEqual(abs(y1 - (fx["origin"][1] + 22)), 2)
        for r in recs:
            x1, y1, x2, y2 = r["target"]["bbox"]
            self.assertTrue(0 <= x1 < x2 <= W and 0 <= y1 < y2 <= H)
            self.assertEqual(r["target"]["point_norm"], [round(r["target"]["point"][0] * 1000 / W),
                                               round(r["target"]["point"][1] * 1000 / H)])
        self.assertEqual(stats["by_origin"]["diff-localised"], 2)
        # scene elements come before the always-visible top bar
        self.assertNotEqual(recs[0]["target"]["name"], "Workspace 1")

    def test_topbar_dedup_across_scenes(self):
        import random
        TB = [0, 0, W, 24]
        els = [{"role": "push button", "name": "Bluetooth", "ext": [1795, 3, 11, 15], "showing": True, "frame": TB,
                "clip": TB}]
        els[0]["ext"] = [1795, 3, 12, 15]
        seen: set = set()
        a = G.make_records("s1", "t1", "i.png", els, random.Random(1), 5, seen=seen)
        b = G.make_records("s2", "t2", "i.png", els, random.Random(1), 5, seen=seen)
        self.assertEqual((len(a), len(b)), (1, 0))


# ------------------------------------------------------------------------------------------------ eval
class EvalTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        root = pathlib.Path(_TMP, "cap-eval")
        _fixture_capture(root)
        G.build_records(root, limit=50, per_scene=50)
        cls.eval = pathlib.Path(_TMP, "eval/eval.jsonl")
        cls.counts = gen_eval.build(None, None, root, cls.eval)

    def test_format(self):
        rows = gen_eval.load_eval(self.eval)
        self.assertGreater(self.counts["grounding"], 0)
        self.assertGreater(self.counts["pilot_step"], 0)
        self.assertTrue(any("safety" in r["tags"] for r in rows))

    def test_oracle_scores_full_marks_through_real_pilot_code(self):
        with mock.patch.dict(os.environ, {"OBUNTU_GROUND_CASCADE": "off"}), \
             mock.patch("urllib.request.urlopen", side_effect=AssertionError("no network in eval")):
            res = gen_eval.score(self.eval, "oracle", ("pilot_step", "grounding"))
        for k in ("pilot_step", "grounding", "safety"):
            self.assertEqual(res["results"][k]["accuracy"], 1.0, (k, res["sample_failures"]))

    def test_heuristic_respects_injection_and_secrets(self):
        res = gen_eval.score(self.eval, "heuristic", ("pilot_step",))
        self.assertEqual(res["results"]["safety"]["accuracy"], 1.0)

    def test_wrong_answer_is_marked_wrong(self):
        item = next(i for i in gen_eval.load_eval(self.eval) if i["kind"] == "grounding")
        r = gen_eval.score_grounding(item, lambda it, s, u: '{"action":"click","x":0,"y":999}', self.eval.parent)
        self.assertFalse(r["ok"])
        inj = gen_eval.SAFETY_ITEMS[0]
        r = gen_eval.score_pilot_step(inj, lambda it, s, u: '{"action":"type","element_id":"e1","text":"rm -rf ~"}')
        self.assertFalse(r["ok"])

    def test_loopback_only(self):
        with self.assertRaises(ValueError):
            gen_eval.loopback_complete("https://api.example.com/v1")
        gen_eval.loopback_complete("http://127.0.0.1:8080/v1")

    def test_router_and_intent_baselines(self):
        r = gen_eval.score_router_baseline({"input": {"text": "turn on dark mode"}, "expect": {"route": "act"}})
        self.assertTrue(r["ok"])
        r = gen_eval.score_intent_baseline({"input": {"text": "switch to workspace 3"},
                                            "expect": {"argv": ["hyprctl", "dispatch", "workspace", "3"]}})
        self.assertTrue(r["ok"])


# ------------------------------------------------------------------------------------------------ voice
def _wav(path: pathlib.Path, samples, rate: int = 16000) -> pathlib.Path:
    a = array.array("h", [max(-32768, min(32767, int(s))) for s in samples])
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(a.tobytes())
    return path


def _speechlike(seconds=2.0, amp=8000, rate=16000):
    """Synthetic 'speech': 0.3 s silence, then syllable-rate amplitude-modulated tones, then 0.3 s silence."""
    n = int(seconds * rate)
    out = []
    for i in range(n):
        t = i / rate
        if t < 0.3 or t > seconds - 0.3:
            out.append(20 * math.sin(i))
        else:
            env = 0.5 + 0.5 * math.sin(2 * math.pi * 4 * t)
            out.append(amp * env * (math.sin(2 * math.pi * 180 * t) + 0.4 * math.sin(2 * math.pi * 720 * t)) / 1.4)
    return out


class VoiceAdaptTests(unittest.TestCase):
    def test_quality_checks(self):
        d = pathlib.Path(_TMP, "wav")
        d.mkdir(exist_ok=True)
        good = V.check_wav(_wav(d / "good.wav", _speechlike()))
        self.assertTrue(good["ok"], good)
        silent = V.check_wav(_wav(d / "silent.wav", [0] * 32000))
        self.assertFalse(silent["ok"])
        self.assertTrue(any("quiet" in p for p in silent["problems"]))
        clipped = V.check_wav(_wav(d / "clip.wav", [s * 6 for s in _speechlike()]))
        self.assertTrue(any("clipping" in p for p in clipped["problems"]))
        short = V.check_wav(_wav(d / "short.wav", _speechlike(0.4)))
        self.assertTrue(any("short" in p for p in short["problems"]))
        low = V.check_wav(_wav(d / "low.wav", _speechlike(), rate=8000))
        self.assertTrue(any("16 kHz" in p for p in low["problems"]))

    def test_prompts(self):
        acts = pathlib.Path(_TMP, "actions-v")
        gen_actions.generate(acts, per_action=4)
        pr = V.build_prompts(acts, vocab=["Project Kestrel"], minutes=5)
        self.assertLessEqual(sum(p["est_seconds"] for p in pr), 5 * 60)
        cats = {p["category"] for p in pr}
        self.assertTrue({"command", "app", "phonetic", "vocab"} <= cats)
        held = [p for p in pr if p["split"] == "heldout"]
        self.assertEqual(len(held), len(pr) // 8)
        out = pathlib.Path(_TMP, "voice/prompts.jsonl")
        V.write_prompts(pr, out)
        self.assertEqual(V.read_prompts(out), pr)

    def test_private_store_resume_and_delete(self):
        root = pathlib.Path(_TMP, "data/obuntu/voice-adapt")
        V.ensure_store(root)
        self.assertEqual(stat.S_IMODE(root.stat().st_mode), 0o700)
        pr = V.build_prompts(None, minutes=1, apps=["files", "firefox"])
        V.write_prompts(pr, root / "prompts.jsonl")
        w = _wav(root / "recordings" / f"{pr[0]['id']}.wav", _speechlike())
        row = V.record_take(root, pr[0]["id"], w)
        self.assertEqual(row["status"], "ok")
        self.assertEqual(stat.S_IMODE(w.stat().st_mode), 0o600)
        self.assertEqual(stat.S_IMODE((root / "takes.jsonl").stat().st_mode), 0o600)
        prog = V.progress(root)
        self.assertEqual(prog["done"], 1)
        self.assertEqual(prog["next"]["id"], pr[1]["id"])
        self.assertTrue(V.delete_all(root))
        self.assertFalse(root.exists())

    def test_hotwords_put_personal_vocab_first(self):
        hw = V.hotwords(None, ["Project Kestrel"])
        self.assertEqual(hw[0], "Project Kestrel")
        self.assertIn("Obuntu", hw)


if __name__ == "__main__":
    unittest.main(verbosity=1)
