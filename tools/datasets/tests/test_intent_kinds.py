#!/usr/bin/env python3
"""Tests for gen_intent_kinds (setting / app / in-app action / website). CPU only, a few seconds.

Label validity is checked against a frozen copy of the Agent API's settable capabilities
(fixtures/agent_api_settable.json) and, when the OS checkout is present, against the live registry.
"""
from __future__ import annotations

import contextlib
import io
import json
import pathlib
import re
import sys
import tempfile
import types
import unittest

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parents[1]))
import decontam as D  # noqa: E402
import gen_intent_kinds as G  # noqa: E402
import intent_kinds_lexicon as L  # noqa: E402
import obuntu_paths  # noqa: E402

FIXTURE = json.loads((HERE / "fixtures/agent_api_settable.json").read_text())
FROZEN = {c["id"]: c for c in FIXTURE["capabilities"]}
obuntu_paths.add_obuntu_lib()
try:
    from system import agent_api as LIVE  # noqa: E402
except Exception:  # noqa: BLE001  (no OS checkout: the frozen copy is the reference)
    LIVE = None
try:
    from computer import planner as PL  # noqa: E402
    from computer.providers import jsonplan as JP  # noqa: E402
    from computer.providers.base import Observation  # noqa: E402
except Exception:  # noqa: BLE001
    PL = JP = Observation = None


def pairs(node, path=()):
    """Every {"t": [...], "h": [...]} pair in the lexicon (app names are fillers, not templates)."""
    if isinstance(node, dict):
        if isinstance(node.get("t"), list) and isinstance(node.get("h"), list) and (not path or path[-1] != "names"):
            yield path, node["t"], node["h"]
        for k, v in node.items():
            yield from pairs(v, path + (k,))
    elif isinstance(node, (list, tuple)):
        for i, v in enumerate(node):
            yield from pairs(v, path + (i,))


LEXICON = {k: getattr(L, k) for k in dir(L) if k.isupper()}


class IntentKindsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = G.generate(seed=7, n_train=3000, n_heldout=900)
        cls.train, cls.heldout = cls.data["train"], cls.data["heldout"]
        cls.rows = cls.train + cls.heldout

    # ------------------------------------------------------------------ determinism
    def test_same_seed_gives_the_same_rows(self):
        again = G.generate(seed=7, n_train=3000, n_heldout=900)
        self.assertEqual(json.dumps(again, sort_keys=True), json.dumps(self.data, sort_keys=True))
        other = G.generate(seed=8, n_train=300, n_heldout=100)
        same = G.generate(seed=7, n_train=300, n_heldout=100)
        self.assertNotEqual([r["text"] for r in other["train"]], [r["text"] for r in same["train"]])

    def test_sizes_and_category_mix(self):
        self.assertEqual(len(self.train), 3000)
        self.assertEqual(len(self.heldout), 900)
        for rows in (self.train, self.heldout):
            cats = {c: sum(r["category"] == c for r in rows) for c in G.CATEGORIES}
            for c in G.CATEGORIES:
                self.assertAlmostEqual(cats[c] / len(rows), G.MIX[c], delta=0.01, msg=c)
        self.assertEqual(len({r["id"] for r in self.rows}), len(self.rows))

    # ------------------------------------------------------------------ labels
    def test_registry_copy_is_the_frozen_fixture(self):
        self.assertEqual(set(L.CAPABILITIES), set(FROZEN))
        self.assertEqual(L.CAP_ALIASES, FIXTURE["aliases"])
        for cid, spec in L.CAPABILITIES.items():
            f = FROZEN[cid]
            if "enum" in f:
                self.assertEqual(spec.get("enum"), f["enum"], cid)
                if spec.get("toggle"):
                    self.assertIn("x-toggle", f, cid)
            elif f["type"] in ("boolean", "integer", "number"):
                self.assertEqual(spec["type"], f["type"], cid)
                for ours, theirs in (("min", "minimum"), ("max", "maximum"), ("step", "x-step")):
                    if theirs in f:
                        self.assertEqual(spec.get(ours), f[theirs], (cid, ours))
            else:
                self.assertEqual(spec["type"], "string", cid)

    def test_registry_copy_matches_the_live_registry(self):
        if LIVE is None:
            self.skipTest("no Obuntu OS checkout")
        live = {c["id"]: c for c in LIVE.list_capabilities() if c["settable"]}
        missing = sorted(set(L.CAPABILITIES) - set(live))
        self.assertFalse(missing, f"capabilities the generator labels but this OS checkout does not have (renamed, "
                                  f"or the checkout is older than the fixture): {missing}")
        new = sorted(set(live) - set(L.CAPABILITIES))
        if new:
            print(f"note: settable capabilities without intent-kinds phrases yet: {new}")
        for k, v in L.CAP_ALIASES.items():
            self.assertEqual(LIVE.resolve_id(k), v)

    def _check_value(self, cap: str, value: str, row_text: str) -> None:
        f = FROZEN[cap]
        self.assertIsInstance(value, str, row_text)
        self.assertTrue(value and "\n" not in value and len(value) <= 300, row_text)
        if "enum" in f:
            self.assertIn(value, f["enum"] + (["toggle"] if "x-toggle" in f else []), row_text)
        elif f["type"] == "boolean":
            self.assertIn(value, ("on", "off"), row_text)
        elif f["type"] in ("integer", "number"):
            self.assertRegex(value, r"^[+-]?\d+(\.\d+)?$", row_text)
            if value[0] not in "+-":
                self.assertGreaterEqual(float(value), f.get("minimum", float(value)), row_text)
                self.assertLessEqual(float(value), f.get("maximum", float(value)), row_text)
                if f["type"] == "integer":
                    self.assertTrue(float(value).is_integer(), row_text)
        elif cap.startswith("apps.default_"):
            self.assertRegex(value, r"^[A-Za-z0-9][A-Za-z0-9._+-]*\.desktop$", row_text)
        elif cap == "bar.world_tz":
            self.assertRegex(value, r"^(off|[A-Za-z0-9_+-]+(/[A-Za-z0-9_+-]+){1,2})$", row_text)
        elif cap == "appearance.wallpaper":
            self.assertIn(value, ("theme", "next", "previous"), row_text)

    def test_every_set_label_is_a_real_capability_with_a_valid_value(self):
        n = 0
        for r in self.rows:
            if r["category"] != "set":
                continue
            f = r["first"]
            self.assertEqual(f["action"], "set")
            self.assertIn(f["capability"], FROZEN, r["text"])
            self._check_value(f["capability"], f["value"], r["text"])
            n += 1
        self.assertGreater(n, 1500)

    def test_the_live_registry_accepts_every_plain_value(self):
        if LIVE is None:
            self.skipTest("no Obuntu OS checkout")
        seen = set()
        for r in self.rows:
            f = r["first"]
            if f["action"] != "set" or (f["capability"], f["value"]) in seen:
                continue
            seen.add((f["capability"], f["value"]))
            cap = LIVE.REGISTRY[f["capability"]]
            if cap.coerce is not None:
                continue                      # needs the machine (installed themes, saved VPNs, the keyboard)
            before = {"boolean": False, "integer": 50, "number": 1.0}.get(cap.schema.get("type"), (cap.schema.get("enum") or [""])[0])
            LIVE.coerce_value(cap, None, f["value"], before)        # raises InvalidValue on a bad label
        self.assertGreater(len(seen), 100)

    def test_theme_names_exist_in_the_os(self):
        themes = obuntu_paths.overlay_dir() / "usr/share/obuntu/themes"
        if not themes.is_dir():
            self.skipTest("no Obuntu OS checkout")
        have = {p.name for p in themes.iterdir()}
        spec = L.STRING_SETTINGS["appearance.theme"]
        for _said, value in spec["values"] + spec["novel"]:
            self.assertIn(value, have)
        for t in L.THEMES:
            self.assertIn(t, have)

    def test_every_capability_and_every_kind_is_in_both_splits(self):
        for rows in (self.train, self.heldout):
            caps = {r["first"]["capability"] for r in rows if r["category"] == "set"}
            self.assertEqual(caps, set(FROZEN))
            self.assertEqual({r["category"] for r in rows}, set(G.CATEGORIES))
            tags = {t for r in rows for t in r["tags"]}
            for t in ("voice", "typo", "question", "negation", "british", "american", "statement",
                      "hard:settings_panel", "hard:open_verb", "hard:negation", "hard:url_in_browser",
                      "app_focused", "app_in_background", "generic_app"):
                self.assertIn(t, tags)
            generic = {r["first"]["target"] for r in rows if "generic_app" in r["tags"]}
            self.assertTrue({"browser", "files", "terminal", "settings", "mail", "calendar", "music"} <= generic)

    def test_a_setting_or_an_in_app_action_is_never_an_open_app(self):
        for r in self.rows:
            f = r["first"]
            if r["category"] in ("set", "in_app"):
                self.assertNotEqual(f["action"], "open_app", r["text"])
            if f["action"] in ("open_app", "focus_window"):
                self.assertTrue(f["target"].strip(), r["text"])
            if r["category"] == "in_app":
                app = r["app"]["class"]
                wins = [w["class"] for w in r["scene"]["windows"]]
                self.assertIn(app, wins, r["text"])                 # the app is open: nothing to launch
                if f["action"] == "focus_window":
                    self.assertEqual(f["target"], app)
                    self.assertNotEqual(r["scene"]["active"], app)
                    self.assertEqual([s["action"] for s in r["then"]], ["key"])
                else:
                    self.assertEqual((f["action"], r["scene"]["active"], r["then"]), ("key", app, []))
            if r["category"] == "open_app" and "hard:settings_panel" not in r["tags"]:
                classes = next(a["classes"] for a in L.APPS if a["target"] == f["target"])
                self.assertFalse(set(classes) & {w["class"] for w in r["scene"]["windows"]}, r["text"])
            if r["category"] == "open_url":
                self.assertRegex(f["text"], r"^https://[a-z0-9.-]+\.[a-z]{2,}(/\S*)?$")

    def test_hard_negatives_come_in_pairs(self):
        for rows in (self.train, self.heldout):
            texts = {r["category"]: " | ".join(x["text"].lower() for x in rows if x["category"] == r["category"])
                     for r in rows}
            # the same word is a setting in one request and a settings panel in another
            for word in ("bluetooth", "wifi", "volume", "brightness", "wallpaper"):
                self.assertIn(word, texts["set"])
                self.assertTrue(any(word in r["text"].lower() and "hard:settings_panel" in r["tags"] for r in rows), word)
            # the same app is launched in one request and used in another
            self.assertTrue(any(r["first"] == {"action": "open_app", "target": "spotify"} for r in rows))
            self.assertTrue(any(r["category"] == "in_app" and r["app"]["class"] == "spotify" for r in rows))
            # "open ..." that is not an app launch
            self.assertTrue(any(r["category"] == "in_app" and "hard:open_verb" in r["tags"] for r in rows))
        self.assertTrue(any(r["category"] == "in_app" and re.search(r"\bopen a new tab\b", r["text"]) for r in self.train))

    def test_a_named_request_is_not_already_true_on_screen(self):
        for r in self.rows:
            f, st = r["first"], r["scene"]["state"]
            if f["action"] != "set":
                continue
            if f["capability"] == "appearance.mode" and f["value"] in ("dark", "light"):
                self.assertNotEqual(st["mode"], f["value"], r["text"])
            if f["capability"] == "audio.mute":
                self.assertEqual(st["muted"], f["value"] == "off", r["text"])
            if f["capability"] == "audio.volume" and f["value"].isdigit():
                self.assertNotEqual(st["volume"], int(f["value"]), r["text"])

    # ------------------------------------------------------------------ train / held-out separation
    def test_lexicon_train_and_heldout_templates_are_disjoint(self):
        all_t, all_h, n = set(), set(), 0
        for path, t, h in pairs(LEXICON):
            n += 1
            self.assertFalse((set(t) & set(h)) - {""}, path)        # "" = no opener / closer, in both
            bags_t = {G.template_bag(x) for x in t if G.template_bag(x)}
            for x in h:
                self.assertNotIn(G.template_bag(x), bags_t, (path, x))     # not a re-ordering of a train phrase
            all_t |= {x.lstrip("=") for x in t if x}
            all_h |= {x.lstrip("=") for x in h if x}
        self.assertGreater(n, 150)
        self.assertFalse(all_t & all_h, sorted(all_t & all_h)[:5])

    def test_rows_use_templates_of_their_own_split_only(self):
        tt, th = {r["template"] for r in self.train}, {r["template"] for r in self.heldout}
        self.assertFalse(tt & th, sorted(tt & th)[:5])
        self.assertGreater(len(tt), 500)
        self.assertGreater(len(th), 300)
        for key in ("opener", "closer"):
            a, b = {r[key] for r in self.train} - {""}, {r[key] for r in self.heldout} - {""}
            self.assertFalse(a & b, (key, sorted(a & b)))
        lex_t = {x.lstrip("=") for _p, t, _h in pairs(LEXICON) for x in t}
        lex_h = {x.lstrip("=") for _p, _t, h in pairs(LEXICON) for x in h}
        for rows, own, other in ((self.train, lex_t, lex_h), (self.heldout, lex_h, lex_t)):
            for r in rows:
                for part in r["template"].split(" | "):
                    self.assertIn(part.lstrip("="), own, r["template"])
                    self.assertNotIn(part.lstrip("="), other, r["template"])

    def test_no_heldout_text_leaks_into_train(self):
        held = {G.norm_text(r["text"]) for r in self.heldout}
        self.assertFalse(held & {G.norm_text(r["text"]) for r in self.train})
        index = G.NearIndex(r["text"] for r in self.heldout)
        self.assertEqual([r["text"] for r in self.train if index.hit(r["text"])], [])
        self.assertTrue(all(r.get("EVAL_ONLY") is True for r in self.heldout))
        self.assertFalse(any("EVAL_ONLY" in r for r in self.train))

    def test_near_index_catches_exact_and_reordered_text(self):
        idx = G.NearIndex(["turn the volume up please", "Open Firefox!"])
        self.assertEqual(idx.hit("turn the volume up, please"), "exact")
        self.assertEqual(idx.hit("please turn the volume up"), "near")
        self.assertEqual(idx.hit("open  firefox"), "exact")
        self.assertIsNone(idx.hit("turn the brightness down a little"))

    def test_heldout_has_apps_sites_and_values_train_never_mentions(self):
        novel = [r for r in self.heldout if r["novel"]]
        self.assertGreater(len(novel), 30)
        self.assertFalse(any(r["novel"] for r in self.train))
        train_text = " ".join(r["text"].lower() for r in self.train)
        for word in ("krita", "kdenlive", "arxiv", "vlc", "gimp", "toronto"):
            self.assertNotIn(word, train_text)
            self.assertTrue(any(word in r["text"].lower() for r in self.heldout), word)

    def test_train_never_names_the_actor_public_validation_apps(self):
        # tools/training/actor/actor_data.HELD_OUT_APPS: six apps the actor is never trained on
        for r in self.train:
            for app in ("anki", "blender", "gimp", "geany", "signal", "vlc"):
                self.assertNotRegex(r["text"].lower(), rf"\b{app}\b")

    def test_written_folder_follows_the_eval_only_conventions(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = pathlib.Path(tmp) / "ik"
            stats = G.write(out, self.data)
            held, train = out / G.HELDOUT_FILE, out / G.TRAIN_FILE
            self.assertTrue((held.parent / "EVAL_ONLY").is_file())       # tools/datasets/decontam.py
            self.assertTrue((held.parent / ".EVAL_ONLY").is_file())      # tools/training/make_imatrix.py
            self.assertTrue(D.is_eval_path(held))
            self.assertFalse(D.is_eval_path(train))
            with self.assertRaises(SystemExit):
                D.guard_paths([held])
            self.assertEqual(G.read_jsonl(held), self.heldout)
            self.assertEqual(G.load_train(out), self.train)
            self.assertEqual(len(G.load_train(out, n=200, seed=3)), 200)
            self.assertEqual(G.load_train(out, n=200, seed=3), G.load_train(out, n=200, seed=3))
            # the repo's own decontamination agrees: nothing in train is in the held-out folder
            dc = D.Decontaminator([G.heldout_dir(out)])
            self.assertGreater(len(dc.texts), 800)
            self.assertTrue(all(dc.keep(r) for r in self.train))
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(D.main(["check", "--train", str(train), "--eval", str(held.parent)]), 0)
            # ... and it does catch a planted copy
            leak = pathlib.Path(tmp) / "leak.jsonl"
            G.write_jsonl(leak, self.train[:5] + [{"text": self.heldout[0]["text"]}])
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(D.main(["check", "--train", str(leak), "--eval", str(held.parent)]), 1)
            self.assertEqual(stats["train"]["rows"], 3000)
            if PL is not None:
                self.assertEqual(stats["rendered"]["s2_rows"], 3000)
                for name in ("intent_kinds_actor.jsonl", "intent_kinds_s2.jsonl", "intent_kinds_s1.jsonl"):
                    self.assertFalse(D.is_eval_path(out / "train" / name))
                    self.assertTrue(G.read_jsonl(out / "train" / name))

    # ------------------------------------------------------------------ per-model formats
    def test_actor_rows_are_what_the_runtime_parses(self):
        if JP is None:
            self.skipTest("no Obuntu OS checkout")
        kinds = set()
        for r in self.rows[::7]:
            rows = G.actor_rows(r, JP.ELEMENTS_SYSTEM)
            self.assertEqual(len(rows), 1 + len(r["then"]))
            for i, a in enumerate(rows):
                self.assertEqual(a["system"], JP.ELEMENTS_SYSTEM)
                self.assertEqual((a["mode"], a["image"], a["text"]), ("elements", None, r["text"]))
                obj = json.loads(a["answer"])
                self.assertTrue(4 <= len(obj["say"]) <= 80, obj)
                self.assertEqual(list(obj)[0], "action")
                self.assertEqual(list(obj)[-1], "say")
                act = JP.to_action(JP.parse_reply(a["answer"]), None, mode="elements")
                gold = a["gold"]
                kinds.add(act.kind)
                self.assertEqual(act.kind, gold["action"])
                if act.kind == "set":
                    self.assertEqual((act.target, act.text), (gold["capability"], gold["value"]))
                elif act.kind in ("open_app", "focus_window"):
                    self.assertEqual(act.target, gold["target"])
                elif act.kind == "open_url":
                    self.assertEqual(act.text, gold["text"])
                self.assertIn(f"STEP: {i + 1}", a["user"])
            if r["then"]:
                self.assertIn(f"1. focus_window {r['app']['class']}", rows[1]["user"])
                self.assertIn(f"ACTIVE WINDOW: {r['app']['class']}", rows[1]["user"])
        self.assertEqual(kinds, {"set", "open_app", "focus_window", "key", "open_url"})

    def test_user_prompt_is_the_runtime_prompt(self):
        if JP is None:
            self.skipTest("no Obuntu OS checkout")
        r = self.heldout[0]
        block = G.scene_block(r["scene"], "runtime")
        obs = types.SimpleNamespace(a11y_text=block, active_window={}, has_image=False, memory_hint="")
        self.assertEqual(G.user_prompt(r["text"], block, []), JP.build_user_prompt(r["text"], obs, [], 0))
        self.assertEqual(G.user_prompt(r["text"], block, ["focus_window spotify"]),
                         JP.build_user_prompt(r["text"], obs, ["focus_window spotify"], 1))
        self.assertIn("SYSTEM STATE: theme=", block)
        self.assertIn("change settings with the set action", block)
        self.assertNotIn("SYSTEM STATE", G.scene_block(r["scene"], "compact"))

    def test_s2_rows_are_plans_the_runtime_accepts_unchanged(self):
        if PL is None:
            self.skipTest("no Obuntu OS checkout")
        for r in self.rows[::5]:
            row = G.s2_row(r, PL)
            self.assertEqual(row["messages"][0]["content"], PL.SYSTEM_PROMPT)
            self.assertEqual(row["messages"][1]["content"], PL.user_message(r["text"]))
            steps = json.loads(row["messages"][2]["content"])["steps"]
            self.assertEqual(PL._clean_steps({"steps": steps}), steps, r["text"])
            self.assertEqual(len(steps), 1)
            # a setting or a launch is one command step; an in-app action is one gui step in that app
            self.assertEqual(steps[0]["kind"], "gui" if r["category"] == "in_app" else "command", r["text"])
            self.assertEqual(bool(steps[0]["app"]), r["category"] == "in_app")
            self.assertFalse(steps[0]["sensitive"])
            if r["category"] == "set":
                self.assertNotRegex(steps[0]["instruction"].lower(), r"^(open|launch|start)\b", r["text"])

    def test_s2_setting_commands_hit_the_runtime_direct_path(self):
        if LIVE is None:
            self.skipTest("no Obuntu OS checkout")
        direct = 0
        for r in self.rows:
            f = r["first"]
            if f["action"] != "set":
                continue
            hit = LIVE.match_intent(r["s2"]["instruction"])
            if hit:                            # agent.py _direct_setting: changed without a Pilot run
                direct += 1
                self.assertEqual(hit[0], f["capability"], r["s2"])
                want = {"on": True, "off": False}.get(f["value"], f["value"])
                self.assertEqual(str(hit[1]), str(want), r["s2"])
        self.assertGreater(direct, 300)

    def test_s1_rows_only_use_labels_s1_has(self):
        import obuntu_schema as S
        ids = {a["id"] for a in S.slotted_actions()}
        got = [G.s1_row(r) for r in self.train]
        rows = [x for x in got if x]
        self.assertGreater(len(rows), 1000)
        for x in rows:
            self.assertIn(x["route"], ("act", "pilot"))
            self.assertIn(x["intent"], ids | {"none"})
            self.assertEqual(x["intent"] == "none", x["route"] == "pilot")
            self.assertEqual(x["perception"], "atspi" if x["route"] == "pilot" else "none")
        by_cat = {}
        for r, x in zip(self.train, got):
            if x:
                by_cat.setdefault(r["category"], set()).add(x["intent"])
        self.assertNotIn("os.open_app", by_cat["in_app"] | by_cat["set"])       # the mistake this data is about
        self.assertEqual(by_cat["in_app"], {"none", "os.media"})
        self.assertEqual(by_cat["open_app"], {"os.open_app"})
        self.assertEqual(by_cat["open_url"], {"os.open_url"})

    def test_s1_rows_keep_only_labels_the_s1_data_has(self):
        every = G.s1_rows(self.train)
        self.assertEqual(every, [x for x in (G.s1_row(r) for r in self.train) if x])
        some = G.s1_rows(self.train, ["none", "os.open_app", "os.media"])
        self.assertEqual({x["intent"] for x in some}, {"none", "os.open_app", "os.media"})
        self.assertLess(len(some), len(every))
        self.assertTrue(all(x["argv"] is None and x["safety"] == "safe" for x in every))

    def test_text_is_clean(self):
        for r in self.rows:
            t = r["text"]
            self.assertEqual(t, t.strip())
            self.assertNotIn("  ", t)
            self.assertNotRegex(t, r"[{}]")
            self.assertEqual(r["goal"], t)
            self.assertTrue(3 <= len(t) <= 160, t)


if __name__ == "__main__":
    unittest.main()
