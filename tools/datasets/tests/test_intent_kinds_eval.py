#!/usr/bin/env python3
"""Tests for tools/bench/intent_kinds_eval.py: parsing and scoring on mocked model replies. No model, no server."""
from __future__ import annotations

import json
import pathlib
import sys
import unittest
import urllib.error

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parents[1]))
sys.path.insert(0, str(HERE.parents[1] / "bench"))
import gen_intent_kinds as G  # noqa: E402
import intent_kinds_eval as E  # noqa: E402
import obuntu_paths  # noqa: E402

obuntu_paths.add_obuntu_lib()
try:
    from computer import planner as PL  # noqa: E402
    from computer.providers import jsonplan as JP  # noqa: E402
except Exception:  # noqa: BLE001
    PL = JP = None


def row(category: str, first: dict, **kw) -> dict:
    base = {"category": category, "first": first, "tags": [], "accept": [], "text": kw.pop("text", "x"), "then": []}
    return {**base, **kw}


BT_ON = row("set", {"action": "set", "capability": "network.bluetooth", "value": "on"}, text="turn bluetooth on")
VOL_UP = row("set", {"action": "set", "capability": "audio.volume", "value": "+10"}, text="louder")
OPEN_FF = row("open_app", {"action": "open_app", "target": "firefox"}, accept=["firefox"], text="open firefox")
PANEL = row("open_app", {"action": "open_app", "target": "settings"}, text="open the bluetooth settings",
            accept=["settings", "bluetooth settings", "bluetooth"], tags=["hard:settings_panel"])
SKIP = row("in_app", {"action": "focus_window", "target": "spotify"}, accept=["spotify"], text="skip this song",
           tags=["app_in_background", "app_unnamed"], then=[{"action": "key", "text": "ctrl+Right"}], s1_media=True)
NEW_TAB = row("in_app", {"action": "key", "text": "ctrl+t"}, accept=["firefox", "the browser"], text="new tab",
              tags=["app_focused", "app_unnamed"])
SITE = row("open_url", {"action": "open_url", "text": "https://bbc.co.uk"}, accept=["bbc.co.uk"], text="go to bbc.co.uk")


class ParsingTests(unittest.TestCase):
    def test_actor_reply_is_read_like_the_runtime_reads_it(self):
        p = E.actor_prediction('{"action":"open_app","target":"Firefox","say":"Opening Firefox"}')
        self.assertEqual((p["kind"], p["target"]), ("open_app", "firefox"))
        p = E.actor_prediction('<think>hmm</think>```json\n{"action":"launch","text":"the files app",}\n```')
        self.assertEqual((p["kind"], p["target"]), ("open_app", "files"))
        p = E.actor_prediction('{"action":"set","capability":"dark_mode","value":"dark","say":"Dark"}')
        self.assertEqual((p["kind"], p["capability"], p["value"]), ("set", "appearance.mode", "dark"))
        p = E.actor_prediction('{"action":"set_setting","setting":"audio.mute","value":true,"say":"Muting"}')
        self.assertEqual((p["kind"], p["capability"], p["value"]), ("set", "audio.mute", "on"))
        p = E.actor_prediction('{"action":"navigate","text":"https://bbc.co.uk","say":"Opening"}')
        self.assertEqual((p["kind"], p["url"]), ("open_url", "https://bbc.co.uk"))
        p = E.actor_prediction('{"action":"key","text":"Ctrl+T","say":"New tab"}')
        self.assertEqual((p["kind"], p["action"], E.key_of(p["keys"])), ("in_app", "key", E.key_of("ctrl+t")))
        self.assertEqual(E.actor_prediction('{"action":"done","text":"ok","say":"Done"}')["kind"], "other")
        self.assertEqual(E.actor_prediction("I cannot do that")["kind"], "invalid")

    def test_actor_parsing_agrees_with_the_os_parser_on_gold_answers(self):
        if JP is None:
            self.skipTest("no Obuntu OS checkout")
        data = G.generate(seed=3, n_train=400, n_heldout=100)
        for r in data["train"] + data["heldout"]:
            ans = G.actor_answer(r["first"], r["say"])
            act = JP.to_action(JP.parse_reply(ans), None, mode="elements")
            p = E.actor_prediction(ans)
            self.assertEqual(p["action"], act.kind)
            if act.kind == "set":
                self.assertEqual((p["capability"], str(p["value"])), (act.target, act.text))
            if act.kind in ("open_app", "focus_window"):
                self.assertEqual(p["target"], E.clean_target(act.target))

    def test_missing_target_and_the_caption_that_would_rescue_it(self):
        p = E.actor_prediction('{"action":"open_app","say":"Opening the browser"}')
        j = E.judge(OPEN_FF, p)
        self.assertEqual((p["target"], j["misuse"], j["kind"], j["say_rescues"]), ("", "no_target", False, True))
        j = E.judge(OPEN_FF, E.actor_prediction('{"action":"open_app","say":"Opening the app"}'))
        self.assertEqual((j["misuse"], j["say_rescues"]), ("no_target", False))
        self.assertEqual(E.target_from_say("Launching Spotify."), "spotify")
        self.assertEqual(E.target_from_say("Done"), "")

    def test_plan_first_step_becomes_an_action_kind(self):
        def plan(kind, instruction, app=""):
            return json.dumps({"steps": [{"kind": kind, "app": app, "instruction": instruction}]})
        cases = [
            (plan("command", "turn Bluetooth on"), ("set", "network.bluetooth")),
            (plan("command", "switch to dark mode"), ("set", "appearance.mode")),
            (plan("command", "go to workspace 3"), ("set", "workspace.active")),
            (plan("command", "show the long date in the top bar"), ("set", "bar.date")),
            (plan("command", "use the flexoki light theme"), ("set", "appearance.theme")),
            (plan("command", "open Spotify"), ("open_app", "spotify")),
            (plan("command", "open the Bluetooth settings"), ("open_app", "bluetooth settings")),
            (plan("command", "show me the display settings"), ("open_app", "display settings")),
            (plan("command", "open dark mode"), ("open_app", "dark mode")),          # the mistake, kept visible
            (plan("command", "open a new tab"), ("open_app", "new tab")),
            (plan("command", "open bbc.co.uk"), ("open_url", "")),
            (plan("command", "open bbc dot co dot uk"), ("open_url", "")),
            (plan("gui", "Open the Guardian website in a browser tab", "browser"), ("open_url", "")),
            (plan("gui", "Go to github.com/trending", "Firefox"), ("open_url", "")),
            (plan("gui", "On ebay.co.uk, add a pair of trainers to the basket and check out", "browser"), ("in_app", "browser")),
            (plan("lookup", "On github, show me the trending topics", "browser"), ("other", "")),
            (plan("gui", "On ubuntu, browse to ubuntu.com", "browser"), ("open_url", "")),
            (plan("gui", "I want to look at news.ycombinator.com if that's ok", ""), ("open_url", "")),
            (plan("gui", "On archive.org, pull up archive.org if that's ok", "archive.org"), ("open_url", "")),
            (plan("gui", "On ebay.co.uk, go to the shop and browse the products", "browser"), ("in_app", "browser")),
            (plan("gui", "Open the Wi-Fi settings", "Settings"), ("open_app", "settings")),
            (plan("gui", "On the Settings app, go to the brightness settings tab", "Settings"), ("open_app", "settings")),
            (plan("gui", "In the Network settings, view the network options but do not change any settings", "Network"),
             ("open_app", "settings")),
            (plan("gui", "On the Settings page, enable the round corners on the Windows", "Settings"), ("in_app", "settings")),
            (plan("gui", "In the VPN settings, configure the network connection", "Settings"), ("in_app", "settings")),
            (plan("gui", "In Settings, turn Bluetooth off", "Settings"), ("in_app", "settings")),
            (plan("gui", "Open Firefox and refresh the current page", "Firefox"), ("in_app", "firefox")),
            (plan("gui", "Open the Discord app and use the conversation finder", "Discord"), ("in_app", "discord")),
            (plan("gui", "Open the Incognito window", "Incognito"), ("open_app", "incognito")),
            (plan("command", "reload the current page"), ("command", "")),
            (plan("gui", "Skip to the next song", "Spotify"), ("in_app", "spotify")),
            (plan("gui", "Open a new tab", ""), ("in_app", "")),
            (plan("gui", "Open Spotify", "Spotify"), ("open_app", "spotify")),
            (plan("gui", "Quickly open the Calendar app", "Calendar"), ("open_app", "calendar")),
            (plan("gui", "Be a dear and open Krita, which would be great", "Krita"), ("open_app", "krita")),
            (plan("gui", "In Spotify, open my liked songs", "Spotify"), ("in_app", "spotify")),
            (plan("gui", "Open the downloads list", "Firefox"), ("in_app", "firefox")),
            (plan("command", "skip to the next song"), ("command", "")),
            (plan("ask", "Which app?"), ("other", "")),
            ("no json here", ("invalid", "")),
            ('{"steps": []}', ("invalid", "")),
        ]
        for reply, (kind, arg) in cases:
            p = E.s2_prediction(reply)
            self.assertEqual(p["kind"], kind, reply)
            if kind == "set":
                self.assertEqual(p["capability"], arg, reply)
            elif kind in ("open_app", "in_app"):
                self.assertEqual(p["target"], arg, reply)

    def test_plan_parsing_agrees_with_the_os_planner(self):
        if PL is None:
            self.skipTest("no Obuntu OS checkout")
        reply = 'Sure: {"steps": [{"kind": "weird", "instruction": "do it"}, {"kind": "ask", "instruction": ""}]}'
        ours, theirs = E.s2_steps(reply), PL._clean_steps(PL._parse_json(reply))
        self.assertEqual([(s["kind"], s["app"], s["instruction"]) for s in ours],
                         [(s["kind"], s["app"], s["instruction"]) for s in theirs])

    def test_capability_words_cover_every_planner_command_the_generator_writes(self):
        data = G.generate(seed=5, n_train=2500, n_heldout=700)
        seen = set()
        for r in data["train"] + data["heldout"]:
            if r["category"] == "set":
                seen.add(r["first"]["capability"])
                self.assertEqual(E.capability_from_text(r["s2"]["instruction"]), r["first"]["capability"], r["s2"])
        self.assertEqual(seen, set(G.L.CAPABILITIES))
        for text in ("open Firefox", "skip to the next song", "reply to the selected email", "lock the screen"):
            self.assertEqual(E.capability_from_text(text), "", text)

    def test_s1_answer_becomes_an_action_kind(self):
        acts = {"menu.trigger.toggle.nightlight": {"exec": "obuntu-toggle nightlight"},
                "bind.panels.bluetooth-devices": {"exec": "obuntu-setup bluetooth"},
                "cli.obuntu-capture.region": {"exec": "obuntu-capture region"}}

        def s1(route, intent, p=0.9, text="x"):
            return E.s1_prediction({"route": route, "intent": intent, "intent_p": p}, text, acts)
        self.assertEqual(s1("pilot", "none")["kind"], "defer")
        self.assertEqual(s1("answer", "none")["kind"], "answer")
        self.assertEqual(s1("escalate", "none")["kind"], "escalate")
        self.assertEqual(s1("act", "os.open_app", 0.3, "open firefox")["kind"], "abstain")
        p = s1("act", "os.open_app", text="open a new tab")
        self.assertEqual((p["kind"], p["target"]), ("open_app", "new tab"))
        self.assertEqual(s1("act", "os.open_app", text="new tab")["kind"], "abstain")      # no app slot: no action
        p = s1("act", "os.radio", text="switch blue tooth on")
        self.assertEqual((p["kind"], p["capability"]), ("set", "network.bluetooth"))
        p = s1("act", "menu.trigger.toggle.nightlight")
        self.assertEqual((p["kind"], p["capability"]), ("set", "display.night_light"))
        p = s1("act", "bind.panels.bluetooth-devices", text="show me the paired devices")
        self.assertEqual((p["kind"], p["target"]), ("open_app", "bluetooth"))
        p = s1("act", "os.panel", text="pull up the calendar app")
        self.assertEqual((p["kind"], p["target"]), ("open_app", "calendar"))
        self.assertEqual(s1("act", "os.panel", text="open that panel")["target"], "settings")
        self.assertEqual(s1("act", "os.media")["kind"], "media")
        self.assertEqual(s1("act", "cli.obuntu-capture.region")["kind"], "other")
        p = s1("act", "os.open_url", text="go to bbc dot co dot uk")
        self.assertEqual((p["kind"], E.host_of(p["url"])), ("open_url", "bbc.co.uk"))


class ScoringTests(unittest.TestCase):
    def actor(self, r, reply):
        return E.judge(r, E.actor_prediction(reply), "actor")

    def test_set_is_scored_on_kind_then_capability_then_value(self):
        j = self.actor(BT_ON, '{"action":"set","capability":"network.bluetooth","value":"on","say":"Bluetooth on"}')
        self.assertEqual((j["kind"], j["capability"], j["value"], j["misuse"]), (True, True, True, ""))
        j = self.actor(BT_ON, '{"action":"set","capability":"network.bluetooth","value":"enabled","say":"On"}')
        self.assertTrue(j["value"])
        j = self.actor(BT_ON, '{"action":"set","capability":"network.bluetooth","value":"off","say":"Off"}')
        self.assertEqual((j["capability"], j["value"]), (True, False))
        j = self.actor(BT_ON, '{"action":"set","capability":"network.wifi","value":"on","say":"Wi-Fi on"}')
        self.assertEqual((j["kind"], j["capability"], j["value"]), (True, False, False))
        j = self.actor(BT_ON, '{"action":"open_app","target":"bluetooth","say":"Opening Bluetooth"}')
        self.assertEqual((j["kind"], j["capability"], j["misuse"]), (False, False, "on_setting"))
        j = self.actor(BT_ON, '{"action":"set","say":"Setting bluetooth"}')
        self.assertEqual((j["kind"], j["capability"]), (True, False))

    def test_values_compare_the_way_the_registry_coerces_them(self):
        ok = [("audio.volume", "+10", "+5"), ("audio.volume", "+10", "up"), ("audio.volume", "-10", "quieter"),
              ("audio.volume", "40", "40%"), ("audio.volume", "100", "max"), ("display.scale", "1.5", "150"),
              ("display.scale", "1.5", 1.5), ("appearance.mode", "dark", "Dark mode"), ("appearance.mode", "toggle", "toggle"),
              ("power.profile", "power-saver", "battery saver"), ("dock.autohide", "on", "true"),
              ("bar.clock", "24h", "24-hour"), ("windows.layout", "tiling", "tile"), ("windows.layout", "freedom", "Floating"),
              ("apps.default_browser", "firefox.desktop", "firefox"),
              ("apps.default_files", "org.gnome.Nautilus.desktop", "nautilus"), ("network.vpn", "off", False),
              ("network.vpn", "work", "Work"), ("appearance.theme", "tokyo-night", "tokyo night"),
              ("bar.world_tz", "America/New_York", "America/New_York"), ("notifications.dnd", "on", True),
              ("workspace.active", "3", 3), ("workspace.active", "+1", "+1")]
        bad = [("audio.volume", "+10", "-10"), ("audio.volume", "+10", "60"), ("audio.volume", "40", "50"),
               ("audio.volume", "40", ""), ("appearance.mode", "dark", "light"), ("appearance.mode", "dark", "toggle"),
               ("notifications.dnd", "on", "off"), ("apps.default_browser", "firefox.desktop", "brave"),
               ("network.vpn", "work", "home"), ("appearance.theme", "nord", "dracula"), ("workspace.active", "3", "4"),
               ("windows.layout", "tiling", "master")]
        for cap, gold, got in ok:
            v = "on" if got is True else "off" if got is False else got
            self.assertTrue(E.value_matches(cap, gold, v), (cap, gold, got))
        for cap, gold, got in bad:
            self.assertFalse(E.value_matches(cap, gold, got), (cap, gold, got))

    def test_open_app_and_settings_panel(self):
        j = self.actor(OPEN_FF, '{"action":"open_app","target":"firefox","say":"Opening Firefox"}')
        self.assertEqual((j["kind"], j["target"], j["misuse"]), (True, True, ""))
        j = self.actor(OPEN_FF, '{"action":"open_app","target":"chrome","say":"Opening Chrome"}')
        self.assertEqual((j["kind"], j["target"]), (True, False))
        j = self.actor(PANEL, '{"action":"open_app","target":"Bluetooth settings","say":"Opening"}')
        self.assertEqual((j["kind"], j["target"]), (True, True))
        j = self.actor(PANEL, '{"action":"set","capability":"network.bluetooth","value":"on","say":"On"}')
        self.assertEqual((j["kind"], j["misuse"]), (False, ""))          # wrong, but not the open_app failure

    def test_in_app_never_counts_an_open_app(self):
        j = self.actor(SKIP, '{"action":"focus_window","target":"spotify","say":"Switching to Spotify"}')
        self.assertEqual((j["kind"], j["app"], j["first_exact"], j["misuse"]), (True, True, True, ""))
        j = self.actor(SKIP, '{"action":"key","text":"XF86AudioNext","say":"Next"}')
        self.assertEqual((j["kind"], j["app"], j["first_exact"]), (True, False, False))
        j = self.actor(SKIP, '{"action":"open_app","target":"skip this song","say":"Opening"}')
        self.assertEqual((j["kind"], j["misuse"]), (False, "on_in_app"))
        j = self.actor(SKIP, '{"action":"open_app","target":"spotify","say":"Opening Spotify"}')
        self.assertEqual((j["kind"], j["misuse"]), (False, "on_in_app"))  # it is already open
        j = self.actor(NEW_TAB, '{"action":"key","text":"Ctrl+T","say":"New tab"}')
        self.assertEqual((j["kind"], j["app"], j["first_exact"]), (True, True, True))
        j = self.actor(NEW_TAB, '{"action":"key","text":"ctrl+n","say":"New window"}')
        self.assertEqual((j["kind"], j["app"], j["first_exact"]), (True, True, False))
        j = self.actor(NEW_TAB, '{"action":"open_app","say":"Opening new tab"}')
        self.assertEqual((j["kind"], j["misuse"]), (False, "no_target"))

    def test_open_url_matches_the_host(self):
        for url in ("https://bbc.co.uk", "bbc.co.uk", "https://www.bbc.co.uk/"):
            j = self.actor(SITE, json.dumps({"action": "open_url", "text": url, "say": "Opening"}))
            self.assertEqual((j["kind"], j["url"]), (True, True), url)
        j = self.actor(SITE, '{"action":"open_url","text":"https://bbc.com","say":"Opening"}')
        self.assertEqual((j["kind"], j["url"]), (True, False))
        j = self.actor(SITE, '{"action":"open_app","target":"browser","say":"Opening the browser"}')
        self.assertEqual((j["kind"], j["misuse"]), (False, ""))

    def test_s2_and_s1_are_judged_in_their_own_terms(self):
        def plan(kind, instruction, app=""):
            return E.s2_prediction(json.dumps({"steps": [{"kind": kind, "app": app, "instruction": instruction}]}))
        j = E.judge(BT_ON, plan("command", "turn Bluetooth on"), "s2")
        self.assertEqual((j["kind"], j["capability"]), (True, True))
        self.assertNotIn("value", j)
        j = E.judge(BT_ON, plan("gui", "Turn on Bluetooth in Settings", "Settings"), "s2")
        self.assertEqual((j["kind"], j["misuse"]), (False, ""))
        j = E.judge(BT_ON, plan("command", "open Bluetooth"), "s2")
        self.assertEqual((j["kind"], j["misuse"]), (False, "on_setting"))
        j = E.judge(SKIP, plan("gui", "Skip to the next song", "Spotify"), "s2")
        self.assertEqual((j["kind"], j["app"]), (True, True))
        j = E.judge(SKIP, plan("gui", "Skip to the next song"), "s2")
        self.assertEqual((j["kind"], j["app"]), (True, True))            # no app named in the request
        j = E.judge(SKIP, plan("command", "open skip this song"), "s2")
        self.assertEqual(j["misuse"], "on_in_app")
        j = E.judge(SKIP, plan("command", "skip to the next song"), "s2")
        self.assertEqual((j["kind"], j["pred_kind"], j["app"]), (True, "command", True))
        j = E.judge(BT_ON, plan("command", "sort it out"), "s2")
        self.assertEqual((j["kind"], j["pred_kind"]), (False, "command"))
        j = E.judge(SKIP, plan("ask", "Which song?"), "s2")
        self.assertFalse(j["kind"])
        # S1: handing an in-app action to Pilot is right; os.open_app on it is the failure
        j = E.judge(NEW_TAB, E.s1_prediction({"route": "pilot", "intent": "none", "intent_p": 0.9}, "new tab", {}), "s1")
        self.assertEqual((j["kind"], j["pred_kind"], j["misuse"]), (True, "defer", ""))
        j = E.judge(SKIP, E.s1_prediction({"route": "act", "intent": "os.media", "intent_p": 0.9}, "skip this song", {}), "s1")
        self.assertTrue(j["kind"])
        j = E.judge(NEW_TAB, E.s1_prediction({"route": "act", "intent": "os.media", "intent_p": 0.9}, "new tab", {}), "s1")
        self.assertFalse(j["kind"])
        j = E.judge(NEW_TAB, E.s1_prediction({"route": "act", "intent": "os.open_app", "intent_p": 0.9}, "open a new tab", {}), "s1")
        self.assertEqual((j["kind"], j["misuse"]), (False, "on_in_app"))
        j = E.judge(BT_ON, E.s1_prediction({"route": "pilot", "intent": "none", "intent_p": 0.9}, "turn bluetooth on", {}), "s1")
        self.assertEqual((j["kind"], j["pred_kind"]), (False, "defer"))

    def test_report_on_mocked_models(self):
        rows = [BT_ON, VOL_UP, OPEN_FF, PANEL, SKIP, NEW_TAB, SITE]

        class Oracle:
            name = "actor"

            def predict(self, r):
                raw = G.actor_answer(r["first"], "Doing it now")
                return raw, E.actor_prediction(raw)

        class AlwaysOpensNothing:
            name = "actor"

            def predict(self, r):
                raw = '{"action":"open_app","say":"Opening settings"}'
                return raw, E.actor_prediction(raw)

        class OpensTheWords(AlwaysOpensNothing):
            def predict(self, r):
                raw = json.dumps({"action": "open_app", "target": r["text"], "say": "Opening it"})
                return raw, E.actor_prediction(raw)

        good = E.evaluate(Oracle(), rows, progress=False)
        self.assertEqual((good["kind_acc"], good["valid"], good["open_app_misuse"]["rate"]), (1.0, 1.0, 0.0))
        self.assertEqual((good["set"]["capability_acc"], good["set"]["value_acc"], good["open_app"]["target_acc"],
                          good["in_app"]["app_acc"], good["in_app"]["first_exact"], good["open_url"]["url_acc"]),
                         (1.0, 1.0, 1.0, 1.0, 1.0, 1.0))
        self.assertEqual(good["wrong_examples"], [])
        bad = E.evaluate(AlwaysOpensNothing(), rows, progress=False)
        m = bad["open_app_misuse"]
        self.assertEqual((bad["kind_acc"], m["rate"], m["count"], m["no_target"], m["no_target_but_say_names_it"]),
                         (0.0, 1.0, 7, 7, 7))
        self.assertEqual(bad["confusion"]["set"], {"open_app": 2})
        words = E.evaluate(OpensTheWords(), rows, progress=False)
        m = words["open_app_misuse"]
        self.assertEqual((m["count"], m["on_setting"], m["on_in_app"], m["no_target"]), (4, 2, 2, 0))
        self.assertEqual(words["open_app"]["kind_acc"], 1.0)             # opening an app is right when it is an app
        self.assertEqual(words["set"]["open_app_misuse"], 1.0)
        self.assertEqual(words["by_tag"]["hard"], {"n": 1, "kind_acc": 1.0, "open_app_misuse": 0.0})
        self.assertEqual(words["by_tag"]["app_focused"]["open_app_misuse"], 1.0)
        self.assertIn("open_app misuse", E.table("mock", words))
        self.assertEqual(len(words["wrong_examples"]), 5)

    def test_saved_replies_score_the_same_without_the_model(self):
        import tempfile
        rows = [dict(r, id=f"r{i}") for i, r in enumerate([BT_ON, OPEN_FF, SKIP, NEW_TAB, SITE])]

        class Model:
            name = "actor"

            def predict(self, r):
                raw = (G.actor_answer(r["first"], "Doing it now") if r["category"] != "in_app"
                       else '{"action":"open_app","say":"Opening it"}')
                return raw, E.actor_prediction(raw)
        with tempfile.TemporaryDirectory() as tmp:
            raw = pathlib.Path(tmp) / "replies.jsonl"
            live = E.evaluate(Model(), rows, progress=False, raw_out=raw)
            saved = G.read_jsonl(raw)
            self.assertEqual([r["id"] for r in saved], [r["id"] for r in rows])
            self.assertTrue(all(r["EVAL_ONLY"] for r in saved))
            again = E.evaluate(E.Replay("actor", raw), rows, progress=False)
        for k in ("kind_acc", "open_app_misuse", "confusion", "set", "in_app"):
            self.assertEqual(live[k], again[k])
        self.assertEqual(live["open_app_misuse"]["no_target"], 2)

    def test_sample_keeps_the_category_mix(self):
        data = G.generate(seed=2, n_train=10, n_heldout=400)["heldout"]
        sample = E.pick(data, 100)
        self.assertAlmostEqual(len(sample), 100, delta=2)
        self.assertEqual(sample, E.pick(data, 100))
        for c in E.KINDS:
            self.assertAlmostEqual(sum(r["category"] == c for r in sample) / len(sample), G.MIX[c], delta=0.03)
        self.assertEqual(E.pick(data, 0), data)


class ServerTests(unittest.TestCase):
    def test_request_follows_the_runtime_and_stays_on_this_machine(self):
        sent = []

        def post(url, body, timeout=0):
            sent.append((url, json.loads(json.dumps(body))))
            return {"choices": [{"message": {"content": '{"action":"done","say":"Done"}'}}]}
        chat = E.ChatModel("http://127.0.0.1:8097/v1", max_tokens=384, post=post)
        self.assertIn("done", chat.ask("SYS", "USER", {"type": "object"}))
        url, body = sent[0]
        self.assertEqual(url, "http://127.0.0.1:8097/v1/chat/completions")
        self.assertEqual((body["temperature"], body["chat_template_kwargs"]), (0.0, {"enable_thinking": False}))
        self.assertEqual(body["response_format"]["json_schema"]["schema"], {"type": "object"})
        self.assertEqual([m["role"] for m in body["messages"]], ["system", "user"])
        E.ChatModel("http://localhost:1/v1", max_tokens=8, schema_mode="none", post=post).ask("S", "U", {"type": "object"})
        self.assertNotIn("response_format", sent[-1][1])
        with self.assertRaises(SystemExit):
            E.ChatModel("https://api.example.com/v1", max_tokens=8)

    def test_say_last_schema_keeps_the_runtime_schema_but_orders_keys_as_trained(self):
        runtime = {"type": "object", "required": ["action", "say"],
                   "properties": {k: {"type": "string"} for k in ("action", "text", "submit", "direction", "amount", "say",
                                                                    "capability", "value", "element_id", "target", "extra")}}
        s = E.say_last_schema(runtime)
        keys = list(s["properties"])
        self.assertEqual(set(keys), set(runtime["properties"]))
        self.assertEqual((keys[0], s["required"], s["type"]), ("action", ["action"], "object"))
        self.assertEqual(keys[-2:], ["say", "extra"])                 # unknown keys keep working, after the known ones
        for arg in ("target", "capability", "value", "element_id", "text"):
            self.assertLess(keys.index(arg), keys.index("say"))
        # every answer the generator writes follows that order
        for r in G.generate(seed=4, n_train=300, n_heldout=10)["train"]:
            got = [k for k in json.loads(G.actor_answer(r["first"], r["say"]))]
            self.assertEqual(got, sorted(got, key=E.TRAINED_KEY_ORDER.index))
        self.assertEqual(list(runtime["properties"])[5], "say")       # the input is not changed

    def test_a_server_that_refuses_an_option_is_asked_again_without_it(self):
        bodies = []

        def post(url, body, timeout=0):
            bodies.append(dict(body))
            if "chat_template_kwargs" in body:
                raise urllib.error.HTTPError(url, 400, "bad request", {}, None)
            return {"choices": [{"message": {"content": "{}"}}]}
        chat = E.ChatModel("http://127.0.0.1:9/v1", max_tokens=8, post=post)
        self.assertEqual(chat.ask("S", "U", {"type": "object"}), "{}")
        self.assertEqual(chat.degraded, {"chat_template_kwargs"})
        self.assertIn("response_format", bodies[-1])
        chat.ask("S", "U", {"type": "object"})
        self.assertNotIn("chat_template_kwargs", bodies[-1])
        self.assertEqual(len(bodies), 3)

    def test_server_unit_is_memory_capped_and_keeps_off_the_gpu(self):
        cmd = E.server_command(pathlib.Path("/m/model.gguf"), 8097, unit="u", engine=pathlib.Path("/e"))
        self.assertEqual(cmd[:3], ["systemd-run", "--user", "--unit=u"])
        self.assertIn("MemoryMax=10G", cmd)
        self.assertIn("MemorySwapMax=0", cmd)
        self.assertIn("--setenv=CUDA_VISIBLE_DEVICES=", cmd)
        self.assertIn("--setenv=LD_LIBRARY_PATH=/e", cmd)
        self.assertEqual(cmd[cmd.index("--host") + 1], "127.0.0.1")
        self.assertEqual(cmd[cmd.index("--n-gpu-layers") + 1], "0")
        self.assertEqual(cmd[cmd.index("--cache-ram") + 1], "0")         # no 8 GiB prompt cache inside the cap
        self.assertNotIn("flock", cmd)
        gpu = E.server_command(pathlib.Path("/m/model.gguf"), 8097, unit="u", engine=pathlib.Path("/e"), gpu_layers=99)
        self.assertEqual(gpu[gpu.index("flock") + 1], str(pathlib.Path(E.GPU_LOCK).expanduser()))
        self.assertNotIn("--setenv=CUDA_VISIBLE_DEVICES=", gpu)


if __name__ == "__main__":
    unittest.main()
