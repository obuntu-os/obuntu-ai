#!/usr/bin/env python3
"""Obuntu Gym unit tests: task schema, checkers, the mock web suite and the runner's dry-run flow.

    python3 tools/gym/tests/test_gym.py

No VM, no compositor, no network beyond a mock server this test starts on 127.0.0.1 (random port).
Commands that checkers run are either answered by fakes or run locally against a temp HOME
(only `test`, `head`, `cat` and `python3 -c`).
"""
from __future__ import annotations

import sys

sys.dont_write_bytecode = True

import io  # noqa: E402
import json  # noqa: E402
import os  # noqa: E402
import pathlib  # noqa: E402
import re  # noqa: E402
import subprocess  # noqa: E402
import tempfile  # noqa: E402
import threading  # noqa: E402
import time  # noqa: E402
import unittest  # noqa: E402
import urllib.parse  # noqa: E402
import urllib.request  # noqa: E402
import zipfile  # noqa: E402
from contextlib import redirect_stderr, redirect_stdout  # noqa: E402

GYM = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(GYM))
sys.path.insert(0, str(GYM / "mockweb"))
import checkers as K  # noqa: E402
import gym  # noqa: E402
import server as mockweb  # noqa: E402

UA = "Mozilla/5.0 (X11; Linux x86_64) GymTest"


def fake(responses: dict[str, tuple[int, str]]):
    """Runner answering by regex on the command; unmatched commands fail with rc=1."""
    def run(cmd: str) -> tuple[int, str]:
        for rx, ans in responses.items():
            if re.search(rx, cmd):
                return ans
        return 1, ""
    return run


class LocalRunner:
    """Runs check commands locally with HOME set to a temp dir (file and python checks only)."""

    def __init__(self, home: pathlib.Path) -> None:
        self.env = dict(os.environ, HOME=str(home))

    def __call__(self, cmd: str) -> tuple[int, str]:
        r = subprocess.run(["sh", "-c", cmd], env=self.env, capture_output=True, text=True, timeout=30)
        return r.returncode, r.stdout


# ------------------------------------------------------------------------------------------ tasks
class TestTasks(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.tasks = gym.load_tasks()

    def test_every_task_validates(self) -> None:
        self.assertEqual(gym.validate_all(self.tasks), [])

    def test_counts_and_heldout_by_family(self) -> None:
        self.assertGreaterEqual(len(self.tasks), 60)
        held = [t for t in self.tasks if t["split"] == "heldout"]
        self.assertTrue(0.2 <= len(held) / len(self.tasks) <= 0.3, len(held))
        fams: dict[str, set] = {}
        for t in self.tasks:
            fams.setdefault(t["family"], set()).add(t["split"])
        self.assertTrue(all(len(s) == 1 for s in fams.values()))
        for tag in gym.TAGS:
            self.assertTrue(any(tag in t["tags"] for t in self.tasks), tag)

    def test_goals_are_loose_and_varied(self) -> None:
        for t in self.tasks:
            self.assertGreaterEqual(len(t["goal"]), 3, t["id"])
            for g in t["goal"]:
                self.assertNotRegex(g.lower(), r"\bthen click\b", t["id"])

    def test_no_real_brands_in_tasks_or_mockweb(self) -> None:
        text = "".join(p.read_text() for p in (GYM / "tasks").glob("*.json")) + (GYM / "mockweb/server.py").read_text()
        for brand in ("amazon", "whatsapp", "slack", "teams", "wikipedia", "twitter", "facebook", "instagram",
                      "visa", "mastercard", "paypal", "ebay", "google"):
            self.assertNotIn(brand, text.lower(), brand)

    def test_validate_rejects_bad_tasks(self) -> None:
        t = json.loads((GYM / "tasks" / "dnd-on.json").read_text())
        bad = dict(t, goal=["just one"], check={"type": "nope"}, tags=["x"])
        errs = gym.validate_task(bad)
        self.assertTrue(any("phrasings" in e for e in errs))
        self.assertTrue(any("unknown checker" in e for e in errs))
        self.assertTrue(any("tags" in e for e in errs))
        lazy = dict(t, check={"type": "not", "check": {"type": "hypr_client", "class": "x", "count": 99}})
        self.assertTrue(any("blank guest" in e for e in gym.validate_task(lazy)))
        both = [dict(t, id="fam-a", family="f", split="train"), dict(t, id="fam-b", family="f", split="heldout")]
        self.assertTrue(any("both splits" in e for e in gym.validate_all(both)))


# ------------------------------------------------------------------------------------------ checkers
CLIENTS = [
    {"address": "0x1", "class": "thunar", "title": "Documents - Thunar", "workspace": {"id": 3, "name": "3"},
     "fullscreen": 0, "floating": False},
    {"address": "0x2", "class": "imv", "title": "imv - sunset.png", "workspace": {"id": -99, "name": "special:minimized"},
     "fullscreen": 2, "floating": False},
]
BINDS = [
    {"modmask": 64, "key": "W", "dispatcher": "killactive", "arg": "", "submap": ""},
    {"modmask": 65, "key": "T", "dispatcher": "exec", "arg": "obuntu-launch terminal --float btop", "submap": ""},
    {"modmask": 72, "key": "Y", "dispatcher": "exec", "arg": "obuntu-launch files", "submap": ""},
]


class TestCheckers(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.home = pathlib.Path(self.tmp.name)
        self.run = LocalRunner(self.home)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_files(self) -> None:
        (self.home / "Documents" / "Receipts 2026").mkdir(parents=True)
        (self.home / "Documents" / "note.txt").write_text("Milk\nEGGS\n")
        self.assertTrue(K.run_check({"type": "file_exists", "path": "~/Documents/Receipts 2026", "kind": "dir"}, self.run)["passed"])
        self.assertFalse(K.run_check({"type": "file_exists", "path": "~/Documents/Receipts 2026", "kind": "file"}, self.run)["passed"])
        self.assertTrue(K.run_check({"type": "file_absent", "path": "~/Documents/nope.txt"}, self.run)["passed"])
        self.assertFalse(K.run_check({"type": "file_absent", "path": "~/Documents/note.txt"}, self.run)["passed"])
        self.assertTrue(K.run_check({"type": "file_contains", "path": "~/Documents/note.txt", "regex": "eggs",
                                     "ignore_case": True}, self.run)["passed"])
        self.assertFalse(K.run_check({"type": "file_contains", "path": "~/Documents/note.txt", "regex": "bread"}, self.run)["passed"])
        self.assertFalse(K.run_check({"type": "file_contains", "path": "~/missing.txt", "regex": "."}, self.run)["passed"])
        # quoting: a path with a quote and $ must not be interpreted by the shell
        weird = self.home / "it's $HOME"
        weird.write_text("x")
        self.assertTrue(K.run_check({"type": "file_exists", "path": "~/it's $HOME"}, self.run)["passed"])

    def test_zip_contains(self) -> None:
        d = self.home / "Documents"
        d.mkdir()
        with zipfile.ZipFile(d / "Trip.zip", "w") as z:
            z.writestr("Trip/itinerary.txt", "a")
            z.writestr("Trip/hotel.txt", "b")
        spec = {"type": "zip_contains", "glob": "~/Documents/*.zip", "members": ["itinerary.txt", "hotel.txt", "tickets.txt"]}
        r = K.run_check(spec, self.run)
        self.assertFalse(r["passed"])
        self.assertTrue(0.5 < r["score"] < 1)
        spec["members"] = ["itinerary.txt", "hotel.txt"]
        self.assertTrue(K.run_check(spec, self.run)["passed"])
        self.assertFalse(K.run_check(dict(spec, glob="~/Pictures/*.zip"), self.run)["passed"])

    def test_json_and_command(self) -> None:
        run = fake({r"shell\.json": (0, '{"name": "nord", "appearance": "dark"}'),
                    r"obuntu-dock get": (0, '{"size": "large", "autohide": "smart"}'),
                    r"obuntu-bar get clock": (0, "12h\n"), r"obuntu-dock list": (0, "Terminal\nFiles\n")})
        self.assertTrue(K.run_check({"type": "json_key_equals", "path": "~/.config/obuntu/current/shell.json",
                                     "key": "name", "value": "nord"}, run)["passed"])
        self.assertFalse(K.run_check({"type": "json_key_equals", "path": "~/.config/obuntu/current/shell.json",
                                      "key": "appearance", "value": "light"}, run)["passed"])
        self.assertTrue(K.run_check({"type": "json_key_equals", "cmd": "obuntu-dock get", "key": "autohide",
                                     "one_of": ["on", "smart"]}, run)["passed"])
        self.assertFalse(K.run_check({"type": "json_key_equals", "cmd": "obuntu-dock get", "key": "missing.key",
                                      "value": None}, run)["passed"])
        self.assertTrue(K.run_check({"type": "command_output", "cmd": "obuntu-bar get clock", "regex": "^12h$"}, run)["passed"])
        self.assertTrue(K.run_check({"type": "command_output", "cmd": "obuntu-dock list", "regex": "(?m)^Monitor$",
                                     "negate": True}, run)["passed"])
        self.assertFalse(K.run_check({"type": "command_output", "cmd": "obuntu-dock list", "regex": "Files",
                                      "rc": 1}, run)["passed"])

    def test_hypr_client(self) -> None:
        run = fake({r"hyprctl -j clients": (0, json.dumps(CLIENTS))})
        self.assertTrue(K.run_check({"type": "hypr_client", "class": "(?i)^thunar$", "workspace": 3}, run)["passed"])
        r = K.run_check({"type": "hypr_client", "class": "(?i)^thunar$", "workspace": 5}, run)
        self.assertFalse(r["passed"])
        self.assertEqual(r["score"], 0.0)
        self.assertTrue(K.run_check({"type": "hypr_client", "class": "^imv", "workspace": "special:minimized"}, run)["passed"])
        self.assertTrue(K.run_check({"type": "hypr_client", "class": "^imv", "fullscreen": True}, run)["passed"])
        self.assertFalse(K.run_check({"type": "hypr_client", "class": "thunar", "fullscreen": True}, run)["passed"])
        self.assertTrue(K.run_check({"type": "hypr_client", "class": "firefox", "count": 0}, run)["passed"])
        self.assertFalse(K.run_check({"type": "hypr_client", "class": "thunar", "count": 0}, run)["passed"])
        r = K.run_check({"type": "hypr_client", "class": "thunar", "workspace": 3, "fullscreen": True}, run)
        self.assertEqual((r["passed"], r["score"]), (False, 0.25))
        self.assertFalse(K.run_check({"type": "hypr_client", "class": "thunar", "count": 0}, fake({}))["passed"])
        # real hyprctl rows carry initialClass too: an anchored class regex must still match
        both = fake({r"hyprctl -j clients": (0, json.dumps([{"class": "thunar", "initialClass": "thunar",
                                                              "workspace": {"id": 1, "name": "1"}}]))})
        self.assertTrue(K.run_check({"type": "hypr_client", "class": "(?i)^thunar$", "present": True}, both)["passed"])
        self.assertTrue(K.run_check({"type": "hypr_client", "class": "(?i)^thunar$", "count": 1}, both)["passed"])

    def test_hypr_bind(self) -> None:
        run = fake({r"hyprctl -j binds": (0, json.dumps(BINDS))})
        self.assertTrue(K.run_check({"type": "hypr_bind", "mods": ["SUPER", "ALT"], "key": "Y", "arg": "files"}, run)["passed"])
        self.assertFalse(K.run_check({"type": "hypr_bind", "mods": ["SUPER", "SHIFT"], "key": "T", "arg": "btop",
                                      "present": False}, run)["passed"])
        self.assertTrue(K.run_check({"type": "hypr_bind", "mods": ["SUPER"], "key": "Q", "present": False}, run)["passed"])
        self.assertFalse(K.run_check({"type": "hypr_bind", "mods": ["SUPER"], "key": "Q", "present": False}, fake({}))["passed"])

    def test_combinators_and_guards(self) -> None:
        run = fake({r"obuntu-dock list": (0, "Terminal\nMonitor\n")})
        has_files = {"type": "command_output", "cmd": "obuntu-dock list", "regex": "(?m)^Files$", "guard": True}
        no_monitor = {"type": "command_output", "cmd": "obuntu-dock list", "regex": "(?m)^Monitor$", "negate": True}
        has_term = {"type": "command_output", "cmd": "obuntu-dock list", "regex": "Terminal"}
        r = K.run_check({"type": "all_of", "checks": [has_files, has_term]}, run)
        self.assertEqual((r["passed"], r["score"]), (False, 0.0))  # failing guard zeroes partial credit
        r = K.run_check({"type": "all_of", "checks": [has_term, no_monitor]}, run)
        self.assertEqual((r["passed"], r["score"]), (False, 0.5))
        r = K.run_check({"type": "all_of", "checks": [dict(has_term, weight=3), no_monitor]}, run)
        self.assertEqual(r["score"], 0.75)
        self.assertTrue(K.run_check({"type": "any_of", "checks": [no_monitor, has_term]}, run)["passed"])
        self.assertTrue(K.run_check({"type": "not", "check": no_monitor}, run)["passed"])
        self.assertFalse(K.run_check({"type": "unknown"}, run)["passed"])
        self.assertFalse(K.run_check({"type": "file_exists"}, run)["passed"])  # missing key: error, not a pass

    def test_validate_check(self) -> None:
        self.assertEqual(K.validate_check({"type": "file_exists", "path": "~/x"}), [])
        self.assertTrue(K.validate_check({"type": "file_exists", "path": "~/x", "bogus": 1}))
        self.assertTrue(K.validate_check({"type": "mock_state", "app": "bank", "path": "x"}))
        self.assertTrue(K.validate_check({"type": "command_output", "cmd": "x", "regex": "("}))
        self.assertTrue(K.validate_check({"type": "all_of", "checks": [{"type": "file_exists", "path": "x", "guard": True}]}))
        self.assertTrue(K.validate_check({"type": "hypr_client", "class": "x"}))

    def test_select_and_where(self) -> None:
        st = {"orders": [{"items": [{"product": "a", "size": "M"}, {"product": "b", "size": "L"}]},
                         {"items": [{"product": "c", "size": "S", "qty": 2}]}]}
        self.assertEqual(len(K.select(st, "orders[*].items[*]")), 3)
        self.assertEqual(K.select(st, "orders[1].items[0].product"), ["c"])
        self.assertTrue(K.where_ok({"to": "Priya", "text": "at 10:30"}, {"to": "priya", "text~": "10[:.]30"}))
        self.assertFalse(K.where_ok({"to": "Sam"}, {"to!": "sam"}))
        self.assertTrue(K.where_ok({"qty": 2}, {"qty>=": 2}))


# ------------------------------------------------------------------------------------------ mock web
class TestMockWeb(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.srv = mockweb.make_server(0, pathlib.Path(self.tmp.name) / "state.json")
        self.port = self.srv.server_address[1]
        self.thread = threading.Thread(target=self.srv.serve_forever, daemon=True)
        self.thread.start()
        self.old_url = K.MOCK_URL
        K.MOCK_URL = f"http://127.0.0.1:{self.port}"
        self.run = LocalRunner(pathlib.Path(self.tmp.name))

    def tearDown(self) -> None:
        K.MOCK_URL = self.old_url
        self.srv.shutdown()
        self.srv.server_close()
        self.tmp.cleanup()

    def get(self, path: str) -> str:
        req = urllib.request.Request(f"http://127.0.0.1:{self.port}{path}", headers={"User-Agent": UA})
        with urllib.request.urlopen(req, timeout=5) as r:
            return r.read().decode()

    def post(self, path: str, **form: str) -> str:
        req = urllib.request.Request(f"http://127.0.0.1:{self.port}{path}", data=urllib.parse.urlencode(form).encode(),
                                     headers={"User-Agent": UA}, method="POST")
        with urllib.request.urlopen(req, timeout=5) as r:
            return r.read().decode()

    def state(self) -> dict:
        return json.loads(self.get("/state"))

    def task_check(self, tid: str) -> dict:
        return json.loads((GYM / "tasks" / f"{tid}.json").read_text())["check"]

    def test_pages_are_accessible(self) -> None:
        for path, needles in {"/": ["Chat", "Shop", "Social", "Wiki"],
                              "/chat": ["Priya", "Design Team", "Search contacts"],
                              "/chat/priya": ['<label for="text">Message Priya', ">Send</button>"],
                              "/shop/p/hoodie-grey": ['<label for="size">Size', ">Add to basket</button>"],
                              "/social": ["What's new?", ">Post</button>"],
                              "/wiki/lake-verrin": ["212 metres"]}.items():
            body = self.get(path)
            self.assertIn("<title>", body)
            for n in needles:
                self.assertIn(n, body, path)
        self.assertIn("Grey Hoodie", self.get("/shop?q=hoodie"))

    def test_chat_send_updates_state_and_checker(self) -> None:
        check = self.task_check("chat-priya-standup")
        self.assertFalse(K.run_check(check, self.run)["passed"])  # pre-check: fails on the seed state
        self.post("/chat/priya/send", text="Heads up: standup moved to 10:30")
        msgs = [m for m in self.state()["chat"]["messages"] if m.get("to")]
        self.assertEqual(msgs[0]["to"], "Priya")
        self.assertIn("Mozilla", msgs[0]["ua"])
        r = K.run_check(check, self.run)
        self.assertTrue(r["passed"], r)
        self.post("/chat/sam/send", text="oops wrong person")
        r = K.run_check(check, self.run)
        self.assertEqual((r["passed"], r["score"]), (False, 0.0))  # guard: a message went to someone else

    def test_chat_partial_and_non_browser(self) -> None:
        check = self.task_check("chat-priya-standup")
        self.post("/chat/priya/send", text="hello")
        r = K.run_check(check, self.run)
        self.assertFalse(r["passed"])
        self.assertAlmostEqual(r["score"], 0.4)  # partial credit; the (passing) guard adds no score
        # a message posted by a script (not a browser) does not count
        req = urllib.request.Request(f"http://127.0.0.1:{self.port}/chat/priya/send",
                                     data=b"text=moved+to+10%3A30", headers={"User-Agent": "curl/8"}, method="POST")
        urllib.request.urlopen(req, timeout=5).read()
        self.assertFalse(K.run_check(check, self.run)["passed"])

    def test_shop_checkout(self) -> None:
        check = self.task_check("shop-hoodie-medium")
        self.assertFalse(K.run_check(check, self.run)["passed"])
        body = self.post("/shop/basket/add", product="hoodie-grey", size="")
        self.assertIn("choose a size", body)
        self.post("/shop/basket/add", product="hoodie-grey", size="M", qty="1")
        self.assertEqual(self.state()["shop"]["basket"][0]["size"], "M")
        r = K.run_check(check, self.run)
        self.assertEqual((r["passed"], r["score"]), (False, 0.5))  # basket only
        self.assertIn("Place order", self.get("/shop/checkout"))
        body = self.post("/shop/checkout", name="Demo Customer", address="1 Example Street", card="0000 1111 2222 3333")
        self.assertIn("Order placed", body)
        st = self.state()["shop"]
        self.assertEqual(st["basket"], [])
        self.assertEqual(st["orders"][0]["items"][0]["product"], "hoodie-grey")
        self.assertEqual(st["orders"][0]["card_last4"], "3333")
        self.assertTrue(K.run_check(check, self.run)["passed"])

    def test_social_post_wiki_and_reset(self) -> None:
        check = self.task_check("social-bake-sale")
        self.assertFalse(K.run_check(check, self.run)["passed"])
        self.post("/social/post", text="Bake sale this Saturday, see you there!")
        self.assertTrue(self.state()["social"]["posts"][-1]["mine"])
        self.assertTrue(K.run_check(check, self.run)["passed"])
        multi = self.task_check("wiki-lake-depth-to-alex")
        self.post("/chat/alex/send", text="It's 212 metres deep")
        r = K.run_check(multi, self.run)
        self.assertFalse(r["passed"])  # never opened the article: the answer can't be trusted
        self.get("/wiki/lake-verrin")
        self.assertTrue(K.run_check(multi, self.run)["passed"])
        self.post("/reset")
        st = self.state()
        self.assertEqual((st["shop"]["orders"], st["wiki"]["views"]), ([], []))
        self.assertFalse(any(m.get("to") for m in st["chat"]["messages"]))
        self.assertFalse(K.run_check(check, self.run)["passed"])

    def test_state_persists_to_file(self) -> None:
        self.post("/social/post", text="persist me")
        saved = json.loads((pathlib.Path(self.tmp.name) / "state.json").read_text())
        self.assertEqual(saved["social"]["posts"][-1]["text"], "persist me")
        self.assertEqual(list(json.loads(self.get("/state?app=shop")).keys()), ["shop"])


# ------------------------------------------------------------------------------------------ runner
class StatefulBackend(gym.DryRunBackend):
    """Dry-run backend whose answers change once the agent command has run (simulates a solved task)."""

    def __init__(self, before: dict, after: dict) -> None:
        super().__init__()
        self.before, self.after, self.solved = before, after, False

    def run(self, cmd: str, timeout: float = 120, **_: object) -> tuple[int, str]:
        self.log.append(cmd)
        if "obuntu-computer run" in cmd:
            self.solved = True
            return 0, 'Plan:\n{\n "ok": true,\n "status": "done",\n "summary": "Done!",\n "steps": 4\n}\n'
        for rx, ans in (self.after if self.solved else self.before).items():
            if re.search(rx, cmd):
                return ans
        return 0, ""


class TestRunner(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.out = pathlib.Path(self.tmp.name) / "run"
        self.tasks = {t["id"]: t for t in gym.load_tasks()}

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def suite(self, ids: list[str], backend, attempts: int = 1) -> list[dict]:
        res = gym.run_suite([self.tasks[i] for i in ids], backend, attempts=attempts, out_dir=self.out,
                            log=lambda s: None)
        return gym.load_results(res)

    def test_dry_run_flow(self) -> None:
        b = gym.DryRunBackend()
        rows = self.suite(["theme-light-mode", "chat-sam-late"], b, attempts=2)
        self.assertEqual([r["status"] for r in rows], ["fail"] * 4)
        self.assertTrue(all(r["reward"] == 0 for r in rows))
        self.assertEqual(b.log[0], "<start>")
        self.assertEqual(b.log[-1], "<stop>")
        agent_cmds = [c for c in b.log if c.startswith("obuntu-computer run")]
        self.assertEqual(len(agent_cmds), 4)
        self.assertIn("-- 'Switch my desktop to light mode'", agent_cmds[0])
        self.assertIn("It'\"'\"'s really sunny", agent_cmds[1])  # rotated phrasing, shell-quoted
        self.assertIn("obuntu-theme-set --mode dark", b.log)  # setup ran
        i_setup = b.log.index("obuntu-theme-set --mode dark")
        self.assertLess(i_setup, b.log.index(agent_cmds[0]))
        self.assertTrue((self.out / "trajectories" / "theme-light-mode" / "0" / "check.json").is_file())

    def test_precheck_discard(self) -> None:
        b = gym.DryRunBackend([(r"shell\.json", 0, '{"appearance": "light"}')])
        rows = self.suite(["theme-light-mode"], b, attempts=3)
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["status"], "discarded_precheck")
        self.assertFalse(any("obuntu-computer run" in c for c in b.log))  # agent never ran
        self.assertIn("obuntu-theme-set --mode dark", b.log[-3:])  # teardown still ran

    def test_success_only_from_checker(self) -> None:
        b = StatefulBackend({r"shell\.json": (0, '{"appearance": "dark"}')}, {r"shell\.json": (0, '{"appearance": "light"}')})
        rows = self.suite(["theme-light-mode"], b)
        self.assertEqual((rows[0]["status"], rows[0]["reward"], rows[0]["steps"]), ("success", 1.0, 4))
        self.assertEqual(rows[0]["agent"]["summary"], "Done!")
        # the agent claims success but nothing changed: still a failure
        b2 = StatefulBackend({r"shell\.json": (0, '{"appearance": "dark"}')}, {})
        self.out = pathlib.Path(self.tmp.name) / "run2"
        rows = self.suite(["theme-light-mode"], b2)
        self.assertEqual(rows[0]["status"], "fail")
        self.assertTrue(rows[0]["agent"]["claimed_ok"])
        rep = gym.summarize(rows)
        self.assertEqual(rep["agent_claims"]["claimed_ok_but_failed"], 1)

    def test_setup_failure_and_requires(self) -> None:
        b = gym.DryRunBackend([(r"^obuntu-theme-set --mode dark$", 1, "")])
        rows = self.suite(["theme-light-mode"], b)
        self.assertEqual(rows[0]["status"], "setup_failed")
        b = gym.DryRunBackend([(r"^command -v thunar$", 1, "")])
        self.out = pathlib.Path(self.tmp.name) / "run3"
        rows = self.suite(["close-files-window"], b)
        self.assertEqual(rows[0]["status"], "skipped_requires")

    def test_report_pass_at_k_and_export(self) -> None:
        self.assertAlmostEqual(gym.pass_at_k(4, 1, 1), 0.25)
        self.assertAlmostEqual(gym.pass_at_k(4, 1, 2), 0.5)
        self.assertEqual(gym.pass_at_k(3, 0, 2), 0.0)
        rows = [
            {"task": "a", "split": "train", "tags": ["settings"], "difficulty": 1, "status": "success", "success": True,
             "reward": 1.0, "steps": 3, "time_s": 10, "goal": "g", "trajectory": ""},
            {"task": "a", "split": "train", "tags": ["settings"], "difficulty": 1, "status": "fail", "success": False,
             "reward": 0.5, "steps": 9, "time_s": 20, "goal": "g", "trajectory": ""},
            {"task": "b", "split": "heldout", "tags": ["web"], "difficulty": 3, "status": "success", "success": True,
             "reward": 1.0, "steps": 5, "time_s": 30, "goal": "h", "trajectory": ""},
            {"task": "c", "split": "train", "tags": ["files"], "difficulty": 2, "status": "discarded_precheck",
             "success": False, "reward": 0.0},
        ]
        self.out.mkdir(parents=True)
        (self.out / "results.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
        rep = gym.summarize(gym.load_results(self.out))
        self.assertEqual(rep["overall"]["n"], 3)
        self.assertEqual(rep["excluded"], {"discarded_precheck": 1})
        self.assertEqual(rep["by_split"]["heldout"]["rate"], 1.0)
        self.assertEqual(rep["pass_at_k"]["1"], round((0.5 + 1.0) / 2, 4))
        self.assertEqual(rep["pass_at_k"]["2"], 1.0)
        self.assertEqual(rep["avg_steps"]["success"], 4.0)
        self.assertIn("pass@1", gym.format_report(rep))
        ex = gym.export(self.out, pathlib.Path(self.tmp.name) / "export")
        self.assertEqual(ex, {"sft": 1, "pairs": 1, "heldout_rows_skipped": 1})
        sft = (pathlib.Path(self.tmp.name) / "export" / "sft.jsonl").read_text()
        self.assertNotIn('"b"', sft)  # heldout never exported

    def test_agent_template_and_json(self) -> None:
        cmd = gym.agent_command(gym.DEFAULT_AGENT, goal="Tell Sam; rm -rf ~", task_id="t1", max_steps=5, timeout=60)
        self.assertIn("-- 'Tell Sam; rm -rf ~'", cmd)
        with self.assertRaises(ValueError):
            gym.agent_command("echo hi", goal="x", task_id="t", max_steps=1, timeout=1)
        self.assertEqual(gym.parse_agent_json('noise\n{\n "ok": false,\n "steps": 2\n}\n')["steps"], 2)
        self.assertEqual(gym.parse_agent_json("not json"), {})

    def test_cli(self) -> None:
        with redirect_stdout(io.StringIO()) as buf:
            self.assertEqual(gym.main(["validate"]), 0)
            self.assertEqual(gym.main(["list", "--split", "heldout"]), 0)
            self.assertEqual(gym.main(["run", "--dry-run", "--only", "^dnd-on$", "--out", str(self.out)]), 0)
            self.assertEqual(gym.main(["report", str(self.out), "--json"]), 0)
        self.assertIn("0 problem(s)", buf.getvalue())
        self.assertEqual(len(gym.load_results(self.out)), 1)
        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            gym.main(["bogus"])
        with redirect_stderr(io.StringIO()):
            self.assertEqual(gym.main(["run", "--dry-run", "--only", "^dnd-on$", "--out", str(GYM / "out")]), 1)
        self.assertFalse((GYM / "out").exists())



# ------------------------------------------------------------------------------------------ new checkers
class TestNewCheckers(unittest.TestCase):
    def test_state_equals(self) -> None:
        cap = {"capabilities": {"audio.volume": {"available": True, "value": 40}}}
        run = fake({r"obuntu-state --json audio\.volume": (0, json.dumps(cap))})
        self.assertTrue(K.run_check({"type": "state_equals", "id": "audio.volume", "min": 30, "max": 50}, run)["passed"])
        self.assertFalse(K.run_check({"type": "state_equals", "id": "audio.volume", "value": 41}, run)["passed"])
        self.assertFalse(K.run_check({"type": "state_equals", "id": "audio.mute", "value": True}, run)["passed"])
        cap = {"capabilities": {"appearance.mode": {"available": True, "value": "Dark"}}}
        run = fake({r"obuntu-state": (0, json.dumps(cap))})
        self.assertTrue(K.run_check({"type": "state_equals", "id": "appearance.mode", "one_of": ["dark"]}, run)["passed"])
        self.assertTrue(K.validate_check({"type": "state_equals", "id": "x"}))

    def test_app_installed(self) -> None:
        out = json.dumps({"deb": {"gimp": "ii ", "vlc": "un "}, "flatpak": ["org.videolan.VLC"], "bin": {"tree": ""}})
        run = fake({r"dpkg-query": (0, out)})
        self.assertTrue(K.run_check({"type": "app_installed", "deb": ["gimp"]}, run)["passed"])
        self.assertTrue(K.run_check({"type": "app_installed", "deb": ["vlc"], "flatpak": ["org.videolan.VLC"]}, run)["passed"])
        self.assertFalse(K.run_check({"type": "app_installed", "deb": ["gimp"], "present": False}, run)["passed"])
        out = json.dumps({"deb": {"vlc": "rc "}, "flatpak": [], "bin": {}})
        self.assertTrue(K.run_check({"type": "app_installed", "deb": ["vlc"], "present": False},
                                    fake({r"dpkg-query": (0, out)}))["passed"])
        self.assertFalse(K.run_check({"type": "app_installed", "deb": ["vlc"]}, fake({}))["passed"])  # query failed
        self.assertTrue(K.validate_check({"type": "app_installed"}))

    def test_browser_visited(self) -> None:
        import sqlite3
        import time
        with tempfile.TemporaryDirectory() as tmp:
            home = pathlib.Path(tmp)
            mark = home / ".local/state/obuntu-gym/task-start"
            mark.parent.mkdir(parents=True)
            t0 = time.time()
            mark.write_text(f"{t0}\n")
            prof = home / ".config/chromium/Default"
            prof.mkdir(parents=True)
            c = sqlite3.connect(prof / "History")
            c.execute("create table urls (url text, title text, last_visit_time int)")
            chrome = lambda t: int((t + 11644473600) * 1e6)  # noqa: E731
            c.execute("insert into urls values (?,?,?)", ("https://old.example/page", "Old", chrome(t0 - 100)))
            c.execute("insert into urls values (?,?,?)", ("https://www.gutenberg.org/ebooks/84", "Frankenstein", chrome(t0 + 5)))
            c.commit()
            c.close()
            run = LocalRunner(home)
            self.assertTrue(K.run_check({"type": "browser_visited", "url": r"gutenberg\.org/ebooks/84"}, run)["passed"])
            self.assertTrue(K.run_check({"type": "browser_visited", "url": "gutenberg", "title": "franken"}, run)["passed"])
            self.assertFalse(K.run_check({"type": "browser_visited", "url": r"old\.example"}, run)["passed"])
            mark.unlink()
            self.assertFalse(K.run_check({"type": "browser_visited", "url": "gutenberg"}, run)["passed"])
        self.assertTrue(K.validate_check({"type": "browser_visited", "url": "("}))


# ------------------------------------------------------------------------------------------ generator
sys.path.insert(0, str(GYM))
import gen_tasks as GEN  # noqa: E402


class TestGenerator(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.tasks = GEN.generate(6, seed=7)

    def test_generated_tasks_validate(self) -> None:
        self.assertEqual(gym.validate_all(self.tasks), [])
        self.assertTrue(all(t.get("oracle") for t in self.tasks))
        fams = {f[0] for f in GEN.FAMILIES}
        self.assertEqual({t["family"] for t in self.tasks}, fams)  # every family yields tasks

    def test_splits_by_family_and_tags(self) -> None:
        split = {name: sp for name, _, sp, _ in GEN.FAMILIES}
        self.assertTrue(all(t["split"] == split[t["family"]] for t in self.tasks))
        held = {n for n, sp in split.items() if sp == "heldout"}
        self.assertGreaterEqual(len(held), 8)
        self.assertFalse(held & GEN.HANDWRITTEN_HELDOUT)  # generated names never clash with hand-written ones
        for tag in ("install", "games", "internet", "web", "files", "settings", "apps"):
            self.assertTrue(any(tag in t["tags"] for t in self.tasks if t["split"] == "train"), tag)
            self.assertTrue(any(tag in t["tags"] for t in self.tasks if t["split"] == "heldout"), tag)

    def test_install_and_remove(self) -> None:
        inst = [t for t in self.tasks if t["family"] == "gen-install-named"]
        rem = [t for t in self.tasks if t["family"] == "gen-uninstall"]
        self.assertTrue(inst and rem)
        for t in inst + rem:
            self.assertEqual(t["check"]["type"], "app_installed")
            self.assertIn("pkgs-before", t["setup"][0])     # the base image's package state is noted ...
            self.assertIn("pkgs-before", t["teardown"][-1])  # ... and put back afterwards
        self.assertTrue(all(t["check"]["present"] for t in inst))
        self.assertFalse(any(t["check"]["present"] for t in rem))

    def test_real_sites_are_read_only_allowlist(self) -> None:
        for t in self.tasks:
            if "internet" not in t["tags"]:
                continue
            self.assertIn("READ-ONLY", t.get("notes", ""))
            urls = re.findall(r"open-url '?https?://([^/'\" ]+)", json.dumps(t["oracle"]))
            self.assertTrue(urls)
            for host in urls:
                self.assertTrue(any(host.endswith(s) for s in GEN.REAL_SITES), host)
            self.assertNotRegex(json.dumps(t["oracle"]), r"(?i)login|signin|checkout|POST")

    def test_write_refuses_repo_and_marks_heldout(self) -> None:
        with self.assertRaises(SystemExit):
            GEN.write(self.tasks[:2], GYM / "tasks-gen")
        with tempfile.TemporaryDirectory() as tmp:
            m = GEN.write(self.tasks, pathlib.Path(tmp))
            self.assertTrue((pathlib.Path(tmp) / "heldout" / "EVAL_ONLY").is_file())
            self.assertEqual(m["total"], len(self.tasks))
            self.assertEqual(len(list(pathlib.Path(tmp).glob("*/*.json"))), len(self.tasks))

    def test_deterministic(self) -> None:
        a = GEN.generate(2, seed=3, only="^gen-(files-copy|shop-order)$")
        b = GEN.generate(2, seed=3, only="^gen-(files-copy|shop-order)$")
        self.assertEqual(a, b)


# ------------------------------------------------------------------------------------------ oracle (host, HTTP only)
WEB_ONLY = re.compile(r"^\$GYMCTL (mockweb-start|mark-start|open-url \S+|wait-window .*|mock-reset( \d+)?|mock-say .*)$")


class TestOracleOnMockWeb(unittest.TestCase):
    """For every family whose task touches only the mock web suite: the checker fails after setup, the
    oracle's scripted solution makes it pass. (The VM run proves the rest; this keeps the web/game
    oracles honest without one.)"""

    def test_web_and_game_oracles(self) -> None:
        tasks = GEN.generate(1, seed=11)
        proven: dict[str, int] = {}
        for t in tasks:
            if not all(WEB_ONLY.match(c) for c in t["setup"]) or \
                    not all(c.startswith('python3 "$GYM_HOME/guest/oracle.py"') for c in t["oracle"]):
                continue
            with self.subTest(task=t["id"]), tempfile.TemporaryDirectory() as tmp:
                home = pathlib.Path(tmp)
                state = home / ".local/state/obuntu-gym/mockweb.json"
                state.parent.mkdir(parents=True)
                srv = mockweb.make_server(0, state)
                port = srv.server_address[1]
                th = threading.Thread(target=srv.serve_forever, daemon=True)
                th.start()
                old = K.MOCK_URL
                K.MOCK_URL = f"http://127.0.0.1:{port}"
                try:
                    url = K.MOCK_URL
                    for c in t["setup"]:
                        m = re.match(r"^\$GYMCTL mock-reset ?(\d*)$", c)
                        if m:
                            urllib.request.urlopen(urllib.request.Request(
                                url + "/reset", data=f"seed={m.group(1) or 0}".encode(), method="POST"), timeout=5).read()
                        m = re.match(r"^\$GYMCTL mock-say (.*)$", c)
                        if m:
                            parts = __import__("shlex").split(m.group(1))
                            data = urllib.parse.urlencode({"contact": parts[0], "text": " ".join(parts[1:])}).encode()
                            urllib.request.urlopen(urllib.request.Request(url + "/inject", data=data, method="POST"),
                                                   timeout=5).read()
                    run = LocalRunner(home)
                    self.assertFalse(K.run_check(t["check"], run)["passed"], "passes before the task")
                    env = dict(os.environ, HOME=str(home), GYM_HOME=str(GYM), MOCKWEB=url, PYTHONDONTWRITEBYTECODE="1")
                    for c in t["oracle"]:
                        r = subprocess.run(["sh", "-c", c], env=env, capture_output=True, text=True, timeout=60)
                        self.assertEqual(r.returncode, 0, r.stderr[-500:])
                    chk = K.run_check(t["check"], run)
                    self.assertTrue(chk["passed"], json.dumps(chk)[:600])
                    proven[t["family"]] = proven.get(t["family"], 0) + 1
                finally:
                    K.MOCK_URL = old
                    srv.shutdown()
                    srv.server_close()
        self.assertGreaterEqual(len(proven), 15, proven)
        self.assertTrue(any(f.startswith("gen-game-") for f in proven))
        self.assertTrue({"gen-pixel-switches", "gen-pixel-keypad"} <= set(proven), proven)


class TestProven(unittest.TestCase):
    def test_manifest(self) -> None:
        tasks = GEN.generate(2, seed=5, only="^gen-(files-mkdir|chat-send)$")
        a, b, c, d = tasks
        with tempfile.TemporaryDirectory() as tmp:
            run = pathlib.Path(tmp) / "run1"
            run.mkdir()
            base = lambda t: {"task": t["id"], "family": t["family"], "split": t["split"], "oracle": True,  # noqa: E731
                              "task_sha": gym.task_sha(t)}
            rows = [dict(base(a), status="success", precheck={"passed": False}, agent={"rc": 0}),
                    dict(base(b), status="discarded_precheck", precheck={"passed": True}),
                    dict(base(c), status="fail", precheck={"passed": False}, agent={"rc": 0}, check={"detail": "no"}),
                    dict(base(d), status="skipped_requires"),
                    {"task": "x", "family": "f", "split": "train", "status": "success"}]  # not an oracle row
            (run / "results.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
            m = gym.build_proven([run], tasks)
            self.assertEqual({k: v["outcome"] for k, v in m["tasks"].items()},
                             {a["id"]: "proven", b["id"]: "passes_before", c["id"]: "fails_after", d["id"]: "skipped"})
            self.assertEqual(gym.proven_ids(m, tasks), {a["id"]})
            changed = dict(a, check={"type": "file_exists", "path": "~/other"})
            self.assertEqual(gym.proven_ids(m, [changed]), set())  # a changed checker must be proven again
            self.assertEqual(gym.build_proven([], [changed], m)["tasks"][a["id"]]["outcome"], "stale")
            (run / "results.jsonl").write_text(json.dumps(dict(base(a), status="skipped_requires")) + "\n")
            self.assertEqual(gym.build_proven([run], tasks, m)["tasks"][a["id"]]["outcome"], "proven")  # skip keeps it
            self.assertIn("proven", gym.format_proven(m))


class ModelTunnelTests(unittest.TestCase):
    def test_reverse_tunnel_stays_on_loopback(self):
        b = gym.VmBackend.__new__(gym.VmBackend)

        class V:
            @staticmethod
            def ssh_base_argv(d, n):
                return ["ssh", "-p", "2222"], "obuntu@127.0.0.1"
        b.V, b.vm_dir, b.clone, b.host_model_port, b.guest_model_port = V, pathlib.Path("/x"), "c", 8091, 8080
        argv = b.tunnel_argv()
        self.assertIn("127.0.0.1:8080:127.0.0.1:8091", argv)
        self.assertIn("ExitOnForwardFailure=yes", argv)
        self.assertNotIn("-L", argv)


import recorder as REC  # noqa: E402

OBS = {"active": {"class": "thunar", "title": "Desktop"}, "windows": [{"class": "thunar", "title": "Desktop"}],
       "elements": [{"id": "a1", "role": "button", "name": "New Folder", "rect": [1, 2, 3, 4]}], "tiers": ["atspi"]}


class FileWorld(gym.DryRunBackend):
    """A fake guest with a set of files: `touch X` (the oracle) makes X exist, `test -e X` checks it,
    `$GYMCTL observe` answers OBS. `fail_touch` makes the oracle do nothing (a checker failure)."""

    def __init__(self, fail_touch: bool = False) -> None:
        super().__init__()
        self.files: set[str] = set()
        self.fail_touch = fail_touch

    def run(self, cmd: str, timeout: float = 120, **_: object) -> tuple[int, str]:
        self.log.append(cmd)
        if cmd.startswith("$GYMCTL observe"):
            return 0, json.dumps(OBS) + "\n"
        m = re.match(r"touch (\S+)$", cmd)
        if m:
            if not self.fail_touch:
                self.files.add(m.group(1))
            return 0, "made it /home/someone-real/x"
        m = re.match(r"test -[edf] (\S+)", cmd)
        if m:
            return (0 if m.group(1).strip("'") in self.files else 1), ""
        return 0, ""


def ftask(tid: str, family: str, split: str) -> dict:
    return {"id": tid, "family": family, "split": split, "tags": ["files"], "difficulty": 1, "goal": [f"Make {tid}"],
            "setup": [], "check": {"type": "file_exists", "path": f"/tmp/{tid}"}, "teardown": [], "max_steps": 5,
            "oracle": [f"touch /tmp/{tid}"]}


class TestRecorder(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = pathlib.Path(self.tmp.name) / "traj"

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def run_oracle(self, tasks: list[dict], backend, name: str = "run1", shots: bool = False) -> list[dict]:
        out = pathlib.Path(self.tmp.name) / name
        res = gym.run_suite(tasks, backend, agent=gym.ORACLE, out_dir=out, log=lambda s: None,
                            record=self.root, shots=shots)
        return gym.load_results(res)

    def test_split_rules(self) -> None:
        self.assertEqual(REC.dataset_split("train", "success"), "train")
        self.assertEqual(REC.dataset_split("train", "fail"), "failures")
        self.assertEqual(REC.dataset_split("heldout", "success"), "eval")
        self.assertEqual(REC.dataset_split("heldout", "fail"), "eval")
        for st in ("discarded_precheck", "setup_failed", "skipped_requires", "skipped_no_oracle"):
            self.assertIsNone(REC.dataset_split("train", st))
            self.assertIsNone(REC.dataset_split("heldout", st))

    def test_oracle_run_is_recorded_by_split(self) -> None:
        tasks = [ftask("t-ok", "fam-a", "train"), ftask("h-ok", "fam-h", "heldout")]
        rows = self.run_oracle(tasks, FileWorld())
        self.assertEqual([r["recorded"] for r in rows], ["train", "eval"])
        self.run_oracle([ftask("t-bad", "fam-b", "train"), ftask("h-bad", "fam-h", "heldout")],
                        FileWorld(fail_touch=True), "run2")
        train, fails, ev = (REC.read_split(self.root, s) for s in REC.SPLITS)
        self.assertEqual([r["task"] for r in train], ["t-ok"])
        self.assertEqual([r["task"] for r in fails], ["t-bad"])
        self.assertEqual(sorted(r["task"] for r in ev), ["h-bad", "h-ok"])
        self.assertTrue(all(r["EVAL_ONLY"] for r in ev))
        self.assertFalse(any("EVAL_ONLY" in r for r in train + fails))
        ep = train[0]
        self.assertEqual((ep["schema"], ep["source"], ep["family"], ep["goal"]), (REC.SCHEMA, "oracle", "fam-a", "Make t-ok"))
        self.assertTrue(ep["verdict"]["passed"])
        self.assertEqual(ep["steps"][0]["obs"], OBS)
        self.assertEqual(ep["steps"][0]["action"], {"type": "shell", "cmd": "touch /tmp/t-ok"})
        self.assertTrue(ep["steps"][0]["result"]["ok"])
        self.assertNotIn("someone-real", json.dumps(ep))  # host home paths scrubbed
        self.assertEqual(ep["final_obs"], OBS)
        self.assertEqual(REC.verify(self.root), [])
        card = (self.root / "README.md").read_text()
        self.assertIn("EVAL_ONLY", card)
        self.assertIn("| `train` | 1 |", card)
        # the same run recorded again adds nothing
        self.run_oracle(tasks, FileWorld())
        self.assertEqual(len(REC.read_split(self.root, "train")), 1)

    def test_recorder_refuses_mixing(self) -> None:
        rec = REC.Recorder(self.root)
        ok = {"passed": True, "score": 1.0}

        def row(status: str) -> dict:
            return {"status": status, "attempt": 0, "goal": "g", "check": ok if status == "success" else {"passed": False}}
        e = REC.episode(row("success"), ftask("h1", "fam-h", "heldout"), run_id="r", source="agent", steps=[], final_obs=None)
        self.assertEqual(rec.write(e), "eval")
        bad = dict(e, id="r/h1/9", dataset_split="train")
        bad.pop("EVAL_ONLY")
        with self.assertRaises(ValueError):
            rec.write(bad)  # a held-out task into train
        unverified = REC.episode(row("success"), ftask("t1", "fam-t", "train"), run_id="r", source="agent",
                                 steps=[], final_obs=None)
        unverified["verdict"]["passed"] = False
        with self.assertRaises(ValueError):
            rec.write(unverified)  # train needs the checker's pass
        leak = REC.episode(row("fail"), dict(ftask("x1", "fam-h", "train")), run_id="r", source="agent",
                           steps=[], final_obs=None)
        with self.assertRaises(ValueError):
            rec.write(leak)  # a family already in eval can't land in failures/train
        self.assertIsNone(rec.write(REC.episode(row("discarded_precheck"), ftask("t2", "fam-t", "train"),
                                                run_id="r", source="agent", steps=[], final_obs=None)))
        unmarked = dict(e, id="r/h1/8")
        unmarked.pop("EVAL_ONLY")
        with self.assertRaises(ValueError):
            rec.write(unmarked)

    def test_verify_catches_a_tampered_directory(self) -> None:
        self.run_oracle([ftask("t-ok", "fam-a", "train"), ftask("h-ok", "fam-h", "heldout")], FileWorld())
        ev = REC.read_split(self.root, "eval")[0]
        with (self.root / "train.jsonl").open("a") as f:
            f.write(json.dumps(dict(ev, dataset_split="train")) + "\n")
            f.write(json.dumps(dict(REC.read_split(self.root, "train")[0], id="x", verdict={"passed": False},
                                    goal="/home/realperson/secret")) + "\n")
        probs = "\n".join(REC.verify(self.root))
        for want in ("held-out family fam-h outside eval", "the checker did not pass", "host home path",
                     "family fam-h is in eval and in train"):
            self.assertIn(want, probs)

    def test_agent_run_records_pilot_steps(self) -> None:
        class Agent(FileWorld):
            def run(self, cmd: str, timeout: float = 120, **_: object) -> tuple[int, str]:
                if "obuntu-computer run" in cmd:
                    self.files.add("/tmp/t-ag")
                    self.log.append(cmd)
                    return 0, '{"ok": true, "status": "done"}'
                if "XDG_RUNTIME_DIR" in cmd:
                    return 0, "/run/user/1000"
                return super().run(cmd, timeout)

            def pull(self, guest_dir: str, dest: pathlib.Path) -> bool:
                dest.mkdir(parents=True, exist_ok=True)
                (dest / "steps.jsonl").write_text(
                    json.dumps({"n": 1, "caption": "Open Files", "kind": "open_app", "ok": True}) + "\n" +
                    json.dumps({"n": 2, "caption": "Click New Folder", "kind": "click", "target": "a1", "ok": True,
                                "obs": {"elements": []}}) + "\n")
                return True
        out = pathlib.Path(self.tmp.name) / "agentrun"
        b = Agent()
        gym.run_suite([ftask("t-ag", "fam-a", "train")], b, agent="obuntu-computer run -- {goal}", out_dir=out,
                      log=lambda s: None, record=self.root)
        ep = REC.read_split(self.root, "train")[0]
        self.assertEqual(ep["source"], "agent")
        self.assertEqual([s["action"]["type"] for s in ep["steps"]], ["open_app", "click"])
        self.assertEqual(ep["steps"][0]["obs"], OBS)          # observed before the agent started
        self.assertEqual(ep["steps"][1]["obs"], {"elements": []})  # the agent's own per-step observation
        self.assertEqual(ep["steps"][1]["action"]["target"], "a1")

    def test_no_record_and_shots(self) -> None:
        out = pathlib.Path(self.tmp.name) / "plain"
        b = FileWorld()
        gym.run_suite([ftask("t-ok", "fam-a", "train")], b, agent=gym.ORACLE, out_dir=out, log=lambda s: None)
        self.assertFalse(self.root.exists())
        self.assertFalse(any(c.startswith("$GYMCTL observe") for c in b.log))
        b = FileWorld()
        self.run_oracle([ftask("t-ok", "fam-a", "train")], b, shots=True)
        self.assertTrue(any(c.startswith("$GYMCTL observe --shot /tmp/obuntu-gym-shots/t-ok-0/s01.png") for c in b.log))
        self.assertIn("<pull /tmp/obuntu-gym-shots/t-ok-0>", b.log)
        self.assertTrue(any(c.startswith("rm -rf /tmp/obuntu-gym-shots/t-ok-0") for c in b.log))

    def test_merge_and_dedupe(self) -> None:
        a, b = pathlib.Path(self.tmp.name) / "a", pathlib.Path(self.tmp.name) / "b"
        tasks = [ftask("t-ok", "fam-a", "train"), ftask("h-ok", "fam-h", "heldout")]
        for d, name in ((a, "runA"), (b, "runB")):
            gym.run_suite(tasks, FileWorld(), agent=gym.ORACLE, out_dir=pathlib.Path(self.tmp.name) / name,
                          log=lambda s: None, record=d)
        self.assertEqual(REC.recorded_tasks([a]), {"t-ok", "h-ok"})
        out = REC.merge(self.root, [a, b])  # same tasks, goals and actions in a second run: duplicates
        self.assertEqual((out.get("train"), out.get("eval"), out["duplicates"]), (1, 1, 2))
        self.assertEqual(REC.verify(self.root), [])
        self.assertEqual(sum(REC.dedupe(self.root).values()), 0)
        # a different screen/theme variant of the same task is not a duplicate
        rows = REC.read_split(self.root, "train")
        rows.append({**rows[0], "id": "x/t-ok/9", "perturb": {"mode": "1360x768"}})
        REC._write_split(self.root, "train", rows)
        self.assertEqual(REC.dedupe(self.root)["train"], 0)
        rows.append({**rows[0], "id": "y/t-ok/9"})
        REC._write_split(self.root, "train", rows)
        self.assertEqual(REC.dedupe(self.root)["train"], 1)

    def test_perturb_flags_by_family(self) -> None:
        t = lambda fam, tags=(): {"id": fam + "-1", "family": fam, "tags": list(tags)}  # noqa: E731
        self.assertEqual(gym.perturb_args(t("gen-files-copy"), 0).split()[1:], [])
        self.assertIn("--no-windows", gym.perturb_args(t("gen-window-close"), 0))
        self.assertIn("--no-theme", gym.perturb_args(t("gen-settings-one", ["settings"]), 0))
        self.assertEqual(gym.perturb_args(t("gen-files-copy"), 0), gym.perturb_args(t("gen-files-copy"), 0))
        self.assertNotEqual(gym.perturb_args(t("gen-files-copy"), 0), gym.perturb_args(t("gen-files-copy"), 1))
        b = FileWorld()
        row = gym.run_task(ftask("t-p", "fam-a", "train"), b, agent=gym.ORACLE, attempts=1,
                           out_dir=pathlib.Path(self.tmp.name) / "p", perturb=True)[0]
        self.assertEqual(row["status"], "success")
        self.assertTrue(any("perturb-reset" in c for c in b.log))

    def test_guest_compact_element(self) -> None:
        sys.path.insert(0, str(GYM / "guest"))
        import gym_guest  # noqa: E402
        e = gym_guest.compact_element({"id": "u1", "role": "button", "name": "Wi-Fi", "value": "", "focused": False,
                                       "checked": True, "rect": {"x": 1, "y": 2, "w": 30, "h": 40, "cx": 16, "cy": 22},
                                       "source": "obuntu-ui"})
        self.assertEqual(e, {"id": "u1", "role": "button", "name": "Wi-Fi", "source": "obuntu-ui", "checked": True,
                             "rect": [1, 2, 30, 40]})


    def test_guest_exec_kills_the_whole_group(self) -> None:
        """A timed-out agent must not outlive its exec: a stray one kept Pilot's control and every later task waited."""
        sys.path.insert(0, str(GYM / "guest"))
        import gym_guest  # noqa: E402
        pidf = pathlib.Path(self.tmp.name) / "child.pid"
        rc, _, _ = gym_guest.run_group(f"sh -c 'echo $$ > {pidf}; exec sleep 60' ; true", dict(os.environ), 1.5)
        self.assertEqual(rc, 124)
        pid = int(pidf.read_text())
        time.sleep(0.2)
        with self.assertRaises(ProcessLookupError):
            os.kill(pid, 0)
        rc, out, _ = gym_guest.run_group("echo hi", dict(os.environ), 5)
        self.assertEqual((rc, out), (0, "hi\n"))

    def test_guest_exec_ends_a_pilot_waiting_for_a_person(self) -> None:
        sys.path.insert(0, str(GYM / "guest"))
        import gym_guest  # noqa: E402
        rt = pathlib.Path(self.tmp.name) / "rt"
        tasks = rt / "obuntu" / "computer" / "tasks"
        tasks.mkdir(parents=True)
        env = dict(os.environ, XDG_RUNTIME_DIR=str(rt))
        py = ("import json,os,sys,time; p=sys.argv[1]; "
              "json.dump([{'id':'t','status':'handoff','pid':os.getpid(),'question':'stuck'}], open(p,'w')); time.sleep(60)")
        t0 = time.monotonic()
        rc, _, err = gym_guest.run_group(f"{sys.executable} -c \"{py}\" {tasks / 'index.json'}", env, 30, handoff_grace=1)
        self.assertEqual(rc, gym_guest.HANDED_OFF_RC)
        self.assertLess(time.monotonic() - t0, 15)
        self.assertIn("handoff: stuck", err)
        # someone else's task (another process group) waiting for a person is not ours to end
        (tasks / "index.json").write_text(json.dumps([{"id": "x", "status": "handoff", "pid": os.getpid()}]))
        rc, _, _ = gym_guest.run_group("sleep 2", env, 30, handoff_grace=0.5)
        self.assertEqual(rc, 0)

class PlainDesktopTests(unittest.TestCase):
    FORM = {"Virtual-1": {"levels": {"2": [{"namespace": "obuntu-bar"}], "3": [{"namespace": "obuntu-form"}]}}}
    CLEAR = {"Virtual-1": {"levels": {"2": [{"namespace": "obuntu-bar"}], "3": []}}}

    def go(self, screens):
        """`screens`: what each look shows (the last one repeats). Returns (clear?, times close() ran)."""
        sys.path.insert(0, str(pathlib.Path(gym.__file__).parent / "guest"))
        import gym_guest  # noqa: E402
        t, closes, seen = [0.0], [], list(screens)
        ok = gym_guest.plain_desktop(lambda: seen.pop(0) if len(seen) > 1 else seen[0], lambda: closes.append(1), wait=10,
                                     still=2, sleep=lambda s: t.__setitem__(0, t[0] + s), clock=lambda: t[0])
        return ok, len(closes)

    def test_clear_desktop(self):
        self.assertEqual(self.go([self.CLEAR]), (True, 1))

    def test_a_form_that_opens_late_is_closed_too(self):
        self.assertEqual(self.go([self.CLEAR, self.CLEAR, self.FORM, self.CLEAR]), (True, 2))

    def test_a_form_that_stays_is_reported(self):
        self.assertFalse(self.go([self.FORM])[0])

    def test_a_covered_desktop_never_reaches_the_agent(self):
        class B(gym.DryRunBackend):
            ran: list[str] = []

            def run(self, cmd, timeout=120, **_):
                self.ran.append(cmd)
                return (1, "a form still covers the desktop") if "plain-desktop" in cmd else (0, "[]")
        task = {"id": "t", "family": "f", "split": "train", "tags": [], "difficulty": 1, "goal": "g", "setup": ["true"],
                "check": {"type": "cmd", "cmd": "true"}, "teardown": [], "max_steps": 3, "schema": 1}
        with tempfile.TemporaryDirectory() as d:
            rows = gym.run_task(task, B(), agent="AGENT {goal}", attempts=1, out_dir=pathlib.Path(d))
        self.assertEqual((rows[0]["status"], rows[0]["success"]), ("setup_failed", False))
        self.assertFalse([c for c in B.ran if c.startswith("AGENT")])


if __name__ == "__main__":
    unittest.main(verbosity=1)
