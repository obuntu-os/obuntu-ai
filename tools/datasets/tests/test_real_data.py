#!/usr/bin/env python3
"""Offline tests for tools/datasets/real (S1 v3 real-data mapping, merge, paraphrase filter, eval helpers).

Run:  python3 tools/datasets/tests/test_real_data.py
No network, no model, no GPU: tiny hand-made fixtures in a temp dir. If the real mapped data exists on
this machine (/root/obuntu-models/s1v3-data/real), it is checked too; otherwise that test is skipped.
"""
from __future__ import annotations

import csv
import json
import pathlib
import sys
import tempfile
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "real"))
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT.parent / "training"))

import obuntu_schema as S  # noqa: E402
import gen_actions  # noqa: E402
import s1_slots  # noqa: E402
import map_intents as M  # noqa: E402
import build_v3  # noqa: E402
import paraphrase as P  # noqa: E402
import fetch  # noqa: E402

ACTS = {a["id"]: a for a in S.load_all()}
TABLE = json.loads(M.MAP_PATH.read_text())
ROUTES = {"act", "type", "answer", "describe", "ground", "pilot", "escalate", "stop", "drop"}
JOBS = {"none", "fast", "chat", "smart", "deep", "coding", "summarize"}
REAL = pathlib.Path("/root/obuntu-models/s1v3-data/real")

# Representative real phrasings for every act-capable mapping (from the datasets' own style).
ACT_EXAMPLES = {
    ("slurp_family", "audio_volume_up"): ["turn up the volume", "turn the volume up please", "volume up",
                                          "increase the volume to seventy percent"],
    ("slurp_family", "audio_volume_down"): ["please turn the volume down", "turn down the volume",
                                            "set the volume to 20 percent"],
    ("slurp_family", "audio_volume_mute"): ["mute the speakers", "please mute", "unmute the speakers"],
    ("slurp_family", "audio_volume_other"): ["change volume to thirty five percent"],
    ("slurp_family", "music_settings"): ["skip this song", "pause the music", "go to the previous song"],
    ("slurp_family", "play_music"): ["play music", "please play some music", "next song"],
    ("clinc150", "change_volume"): ["turn the volume up", "can you turn this down", "mute the volume"],
    ("clinc150", "next_song"): ["skip to the next song please", "next song"],
    ("clinc150", "play_music"): ["play music"],
    ("clinc150", "reminder"): ["what is on my reminder list"],
    ("snips", "PlayMusic"): ["play music"],
}


class TableTest(unittest.TestCase):
    def test_every_entry_valid_with_reason(self):
        for group in ("slurp_family", "clinc150", "snips"):
            for intent, e in TABLE[group].items():
                with self.subTest(f"{group}:{intent}"):
                    self.assertIn(e["route"], ROUTES)
                    self.assertGreater(len(e.get("reason", "")), 10)
                    self.assertIn(e.get("job", "none"), JOBS)
                    if e["route"] == "act":
                        self.assertIn(e["action"], ACTS)
                        fb = e.get("fallback", "drop")
                        self.assertTrue(fb == "drop" or fb["route"] in ROUTES - {"act", "drop"})

    def test_no_act_without_exact_obuntu_action(self):
        # smart-home / alarms / email / weather must never be act
        never = ["iot_hue_lightdim", "iot_hue_lightup", "iot_hue_lightoff", "iot_wemo_on", "iot_cleaning", "alarm_set",
                 "email_sendemail", "weather_query", "takeaway_order", "social_post", "calendar_set", "play_radio"]
        for i in never:
            self.assertNotEqual(TABLE["slurp_family"][i]["route"], "act", i)
        for i in ("smart_home", "timer", "alarm", "weather", "oos", "translate", "make_call"):
            self.assertNotEqual(TABLE["clinc150"][i]["route"], "act", i)

    def test_act_examples_resolve_via_s1_slots(self):
        m = M.Mapper(ACTS)
        for (group, intent), texts in ACT_EXAMPLES.items():
            self.assertEqual(TABLE[group][intent]["route"], "act")
            for t in texts:
                with self.subTest(f"{intent}: {t}"):
                    lab = m.label(group, intent, t, [])
                    self.assertIsNotNone(lab)
                    self.assertEqual(lab["route"], "act")
                    argv, _, complete = s1_slots.argv_for(ACTS[lab["intent"]], t)
                    self.assertTrue(complete)
                    self.assertEqual(argv, lab["argv"])
                    self.assertTrue(lab["verified"])


class RuleTest(unittest.TestCase):
    def setUp(self):
        self.m = M.Mapper(ACTS)

    def test_volume_rules(self):
        lab = self.m.label("slurp_family", "audio_volume_up", "increase the volume to seventy percent")
        self.assertEqual((lab["intent"], lab["slots"]), ("os.volume_set", {"pct": 70}))
        self.assertIsNone(self.m.label("slurp_family", "audio_volume_up", "turn it up by twenty percent"))
        self.assertIsNone(self.m.label("clinc150", "change_volume", "put the volume to 4"))  # 0-10 scale
        self.assertEqual(self.m.label("slurp_family", "audio_volume_down", "reduce volume")["verified"], False)

    def test_mute_vs_stop_talking(self):
        self.assertEqual(self.m.label("slurp_family", "audio_volume_mute", "please stop talking")["route"], "stop")
        lab = self.m.label("slurp_family", "audio_volume_mute", "unmute the speakers")
        self.assertEqual(lab["slots"], {"state": "unmute"})

    def test_music(self):
        self.assertEqual(self.m.label("slurp_family", "play_music", "play some jazz", ["music_genre"])["route"], "pilot")
        self.assertEqual(self.m.label("slurp_family", "play_music", "play music")["argv"], ["playerctl", "play"])
        self.assertEqual(self.m.label("clinc150", "next_song", "what is the next song to be played")["route"], "pilot")
        self.assertEqual(self.m.label("slurp_family", "music_settings", "shuffle my music")["route"], "pilot")
        self.assertEqual(self.m.label("slurp_family", "play_music", "add this song for the next playing song")["route"], "pilot")

    def test_non_act_labels(self):
        lab = self.m.label("slurp_family", "iot_hue_lightdim", "dim the lights in the kitchen", ["house_place"])
        self.assertEqual((lab["route"], lab["intent"], lab["argv"]), ("escalate", "none", None))
        self.assertEqual(self.m.label("slurp_family", "calendar_set", "add a meeting")["perception"], "atspi")
        self.assertEqual(self.m.label("slurp_family", "datetime_query", "what time is it")["job"], "none")
        self.assertEqual(self.m.label("slurp_family", "datetime_query", "time in london", ["place_name"])["job"], "fast")
        self.assertIsNone(self.m.label("slurp_family", "general_affirm", "yes"))

    def test_keys(self):
        self.assertEqual(M.norm("Turn  the Volume UP!"), "turn the volume up")
        self.assertEqual(M.keys("please turn the volume up")[1], M.keys("turn up volume")[1])


def write_fixture(raw: pathlib.Path) -> None:
    (raw / "slurp").mkdir(parents=True)
    def slurp(i, s, scen, act):
        return json.dumps({"slurp_id": i, "sentence": s, "scenario": scen, "action": act, "entities": [],
                           "recordings": [{"file": f"audio-{i}.flac"}]})
    (raw / "slurp/train.jsonl").write_text("\n".join([slurp(1, "turn the volume up", "audio", "volume_up"),
                                                      slurp(2, "what is the weather in leeds", "weather", "query"),
                                                      slurp(3, "dim the lights", "iot", "hue_lightdim")]) + "\n")
    (raw / "slurp/train_synthetic.jsonl").write_text(slurp(4, "mute the speakers", "audio", "volume_mute") + "\n")
    (raw / "slurp/devel.jsonl").write_text(slurp(5, "wake me up at seven", "alarm", "set") + "\n")
    (raw / "slurp/test.jsonl").write_text("\n".join([slurp(6, "Dim the lights!", "iot", "hue_lightdim"),
                                                     slurp(7, "yes", "general", "affirm")]) + "\n")
    (raw / "massive").mkdir()
    (raw / "massive/en-US.jsonl").write_text("\n".join(json.dumps(
        {"id": str(k), "partition": p, "intent": it, "utt": u, "annot_utt": u}) for k, p, it, u in
        [(1, "train", "news_query", "what's the news"), (2, "test", "news_query", "tell me the news")]) + "\n")
    (raw / "hwu64").mkdir()
    with (raw / "hwu64/NLU-Data-Home-Domain-Annotated-All.csv").open("w", newline="") as f:
        w = csv.writer(f, delimiter=";")
        w.writerow(["userid", "answerid", "scenario", "intent", "status", "answer_annotation", "notes",
                    "suggested_entities", "answer_normalised", "answer", "question"])
        w.writerow([1, 1, "audio", "volume_down", "null", "turn the volume down", "", "", "", "turn the volume down", "q"])
        w.writerow([1, 2, "audio", "volume_down", "IRR", "where is the car", "", "", "", "where is the car", "q"])
    (raw / "clinc150").mkdir()
    (raw / "clinc150/data_full.json").write_text(json.dumps({
        "train": [["next song", "next_song"]], "oos_train": [["how tall is a giraffe", "oos"]],
        "val": [["skip this song", "next_song"]], "oos_val": [], "test": [["what is the time", "time"]],
        "oos_test": [["who won the cup", "oos"]]}))
    (raw / "snips").mkdir()
    (raw / "snips/train_GetWeather_full.json").write_text(json.dumps(
        {"GetWeather": [{"data": [{"text": "will it rain in "}, {"text": "york", "entity": "city"}]}]}))


class BuildTest(unittest.TestCase):
    def test_map_and_merge_without_leaks(self):
        with tempfile.TemporaryDirectory() as td:
            td = pathlib.Path(td)
            raw = td / "raw"
            write_fixture(raw)
            gen = td / "gen"
            gen_actions.generate(gen / "actions", per_action=3, actions=[ACTS[k] for k in
                                 ("os.volume_step", "os.mute", "os.media", "os.brightness")])
            import gen_router
            gen_router.generate(gen / "actions", gen / "router", tasks=20)
            real = td / "real"
            st = M.build(raw, gen / "actions/actions.jsonl", real)
            train = [json.loads(x) for x in (real / "train.jsonl").read_text().splitlines()]
            texts = {r["text"] for r in train}
            self.assertNotIn("dim the lights", texts)          # leaked held-out (SLURP test, other casing)
            self.assertNotIn("where is the car", texts)        # HWU IRR row
            self.assertIn("turn the volume up", texts)
            self.assertEqual(st["eval"]["slurp_test"]["rows"], 1)  # "yes" dropped (dialogue act)
            ev = [json.loads(x) for x in (real / "eval/slurp_test.jsonl").read_text().splitlines()]
            self.assertEqual(ev[0]["route"], "escalate")
            self.assertEqual(ev[0]["audio"], ["audio-6.flac"])
            out = td / "v3"
            build_v3.build(gen, real, None, out)
            utts = [json.loads(x) for x in (out / "actions/utterances.jsonl").read_text().splitlines()]
            real_act = [u for u in utts if u["source"].startswith("real:")]
            self.assertTrue(real_act)
            for u in real_act:
                argv, _, ok = s1_slots.argv_for(ACTS[u["action_id"]], u["text"])
                self.assertTrue(ok and argv == u["argv"], u)
            router = [json.loads(x) for x in (out / "router/router.jsonl").read_text().splitlines()]
            self.assertFalse({r["split"] for r in router if r.get("origin", "").startswith("real:")} - {"train", "dev"})
            self.assertTrue((real / "eval/EVAL_ONLY").exists())
            # paraphrases of a held-out seed are leakage: the whole family is dropped
            para = td / "para.jsonl"
            base = {"action_id": "os.brightness", "slots": {"dir": "down"}, "argv": ["obuntu-osd", "brightness", "down"],
                    "safety": "safe", "template": "llm-para", "split": "train", "noise": False, "source": "llm-para"}
            para.write_text("\n".join(json.dumps({**base, "text": t, "seed": s}) for t, s in
                                      [("screen brightness down a bit", "dim the lights"),
                                       ("turn the screen brightness down please", "turn the screen brightness down")]))
            st = build_v3.build(gen, real, para, out)
            self.assertEqual((st["paraphrases"], st["paraphrase_seeds_dropped_as_heldout"]), (1, ["dim the lights"]))
            # eval folders are refused as training input
            (real / "EVAL_ONLY").write_text("x")
            with self.assertRaises(SystemExit):
                build_v3.build(gen, real, None, out)


class ParaphraseFilterTest(unittest.TestCase):
    def test_accept(self):
        fam = {f[2]: f for f in P.FAMILIES}
        aid, slots, seed, must, forbid = fam["turn the volume up"]
        argv = gen_actions.resolve_argv(ACTS[aid], slots)
        self.assertTrue(P.accept("bump the volume up a bit cheers", aid, slots, argv, must, forbid, ACTS))
        self.assertFalse(P.accept("turn the volume down", aid, slots, argv, must, forbid, ACTS))
        self.assertFalse(P.accept("louder please", aid, slots, argv, must, forbid, ACTS))      # s1_slots can't fill
        self.assertFalse(P.accept("turn the volume up and then open firefox", aid, slots, argv, must, forbid, ACTS))
        aid, slots, seed, must, forbid = fam["set the volume to 30 percent"]
        argv = gen_actions.resolve_argv(ACTS[aid], slots)
        self.assertFalse(P.accept("set the volume to 40 percent", aid, slots, argv, must, forbid, ACTS))

    def test_seeds_pass_own_filter(self):
        checked = 0
        for aid, slots, seed, must, forbid in P.FAMILIES:
            if aid not in ACTS:
                continue
            argv = gen_actions.resolve_argv(ACTS[aid], slots)
            self.assertTrue(P.accept(seed, aid, slots, argv, must, forbid, ACTS), seed)
            checked += 1
        self.assertGreaterEqual(checked, 20)

    def test_clean(self):
        self.assertEqual(P.clean('3. "Turn it up, cheers"'), "Turn it up, cheers")


def _has_file(p: pathlib.Path) -> bool:
    try:
        return p.is_file()
    except OSError:
        return False


class MiscTest(unittest.TestCase):
    @unittest.skipUnless(_has_file(ROOT / "real/eval/british_eval.jsonl"),
                         "british_eval.jsonl is excluded from git (*.jsonl)")
    def test_british_set(self):
        rows = [json.loads(x) for x in (ROOT / "real/eval/british_eval.jsonl").read_text().splitlines()]
        self.assertGreaterEqual(len(rows), 40)
        for r in rows:
            self.assertIn(r["route"], ROUTES - {"drop"})
            if r["route"] == "act":
                self.assertIn(r["action"], ACTS)
                gen_actions.resolve_argv(ACTS[r["action"]], r["slots"])

    def test_fetch_sources_are_commercial_ok(self):
        for name, src in fetch.SOURCES.items():
            self.assertNotIn("NC", src["licence"].split("Audio")[0], name)
            self.assertTrue(src["attribution"])
        self.assertNotIn("fluent", json.dumps(fetch.SOURCES).lower())

    def test_ece(self):
        import eval_real
        self.assertEqual(eval_real.ece([1.0, 1.0], [True, True]), 0.0)
        self.assertAlmostEqual(eval_real.ece([0.9, 0.9], [False, False]), 0.9)

    @unittest.skipUnless(_has_file(REAL / "train.jsonl"), "mapped real data not on this machine")
    def test_mapped_real_act_rows(self):
        for line in (REAL / "train.jsonl").read_text().splitlines():
            r = json.loads(line)
            if r["route"] == "act" and r["verified"]:
                argv, _, ok = s1_slots.argv_for(ACTS[r["intent"]], r["text"])
                self.assertTrue(ok and argv == r["argv"], r["text"])
            if r["route"] != "act":
                self.assertEqual(r["intent"], "none")


if __name__ == "__main__":
    unittest.main(verbosity=1)
