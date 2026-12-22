#!/usr/bin/env python3
"""Scripted "oracle" solutions for Obuntu Gym tasks on the mock web suite (runs IN THE GUEST).

`gym.py run --oracle` runs a task's "oracle" commands instead of an agent, to prove its checker FAILS
before the task is done and PASSES after. The web/game oracles here talk HTTP to the mock suite with a
browser-like User-Agent (the checkers credit browser writes only); the game oracles read the suite's own
state file for the hidden boards. That is fine for testing a checker and worthless as a way to "win":
oracle rows are never exported as training data.

  oracle.py chat CONTACT TEXT
  oracle.py post TEXT
  oracle.py like POST_TEXT_REGEX            like the first post whose text matches
  oracle.py comment POST_TEXT_REGEX TEXT
  oracle.py delete-post POST_TEXT_REGEX
  oracle.py profile [--name N] [--bio B] [--private] [--messages-from X]
  oracle.py order PRODUCT SIZE [QTY] [--delivery K] [--gift] [--coupon CODE|--coupon-from-chat]
  oracle.py basket PRODUCT SIZE [QTY]
  oracle.py wishlist PRODUCT
  oracle.py wiki SLUG                       open an article (records the view)
  oracle.py event TITLE DATE TIME [LOCATION]
  oracle.py delete-event TITLE_REGEX
  oracle.py todo TEXT [PRIORITY]
  oracle.py todo-done TEXT_REGEX
  oracle.py todo-delete TEXT_REGEX
  oracle.py play GAME [--target N] [--level L] [--wins N] [--max-guesses N]
  oracle.py pixel-switch NAME               toggle one device on the canvas Home Panel
  oracle.py pixel-code CODE                 enter a code on the canvas Door Keypad
  oracle.py world SEED KEY...               print a value from the seeded world (e.g. codes coupon)
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import re
import sys
import urllib.parse
import urllib.request

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "mockweb"))
import games as G  # noqa: E402
import world as W  # noqa: E402

URL = os.environ.get("MOCKWEB", "http://127.0.0.1:8765")
UA = "Mozilla/5.0 (X11; Linux x86_64) GymOracle/1"
STATE = pathlib.Path.home() / ".local/state/obuntu-gym/mockweb.json"


def get(path: str) -> str:
    req = urllib.request.Request(URL + path, headers={"User-Agent": UA})
    with urllib.request.urlopen(req, timeout=10) as r:
        return r.read().decode()


def post(path: str, **form: object) -> str:
    data = urllib.parse.urlencode({k: str(v) for k, v in form.items()}).encode()
    req = urllib.request.Request(URL + path, data=data, headers={"User-Agent": UA}, method="POST")
    with urllib.request.urlopen(req, timeout=10) as r:
        return r.read().decode()


def state(app: str) -> dict:
    return json.loads(get(f"/state?app={app}"))[app]


def secret() -> dict:
    return json.loads(STATE.read_text())


def find(items: list[dict], key: str, rx: str) -> dict:
    for it in items:
        if re.search(rx, str(it.get(key, "")), re.I) and not it.get("deleted"):
            return it
    raise SystemExit(f"nothing matches /{rx}/")


# ------------------------------------------------------------------------------------------ games
def current(game: str) -> tuple[dict, dict]:
    d = secret()
    pubs = [p for p in d["games"]["played"] if p["game"] == game]
    return pubs[-1], d["_games"][str(pubs[-1]["id"])]


def doubles_score(grid: list[list[int]]) -> float:
    empty = sum(v == 0 for r in grid for v in r)
    mono = 0
    for r in grid:
        mono += sum(1 for a, b in zip(r, r[1:]) if a >= b)
    for c in zip(*grid):
        mono += sum(1 for a, b in zip(c, c[1:]) if a >= b)
    corner = grid[0][0] == max(max(r) for r in grid)
    return empty * 10 + mono * 2 + (50 if corner else 0)


def play_doubles(target: int) -> None:
    post("/games/doubles/new")
    for _ in range(4000):
        pub, sec = current("doubles")
        if pub["max_tile"] >= target:
            return
        if pub["status"] != "playing":
            post("/games/doubles/new")
            continue
        best, best_d = None, None
        for d in ("up", "left", "right", "down"):
            g, pts = G.doubles_slide(sec["grid"], d)
            if g == sec["grid"]:
                continue
            s = doubles_score(g) + pts / 4
            if best is None or s > best:
                best, best_d = s, d
        post("/games/doubles/move", dir=best_d)
    raise SystemExit("doubles: target not reached")


def play_minefield(level: str) -> None:
    post("/games/minefield/new", level=level)
    rows, cols, _ = G.MINEFIELD_SIZES[level]
    post("/games/minefield/move", r=rows // 2, c=cols // 2)
    _, sec = current("minefield")
    mines = {tuple(m) for m in sec["mine_at"]}
    for r in range(rows):
        for c in range(cols):
            pub, sec = current("minefield")
            if pub["status"] != "playing":
                break
            if (r, c) not in mines and [r, c] not in sec["open"]:
                post("/games/minefield/move", r=r, c=c)


def play_noughts(wins: int) -> None:
    got = 0
    for _ in range(40):
        post("/games/noughts/new")
        while True:
            pub, sec = current("noughts")
            if pub["status"] != "playing":
                break
            b = sec["board"]
            free = [i for i in range(9) if not b[i]]
            win = [i for i in free if G.noughts_winner(b[:i] + ["X"] + b[i + 1:]) == "X"]
            block = [i for i in free if G.noughts_winner(b[:i] + ["O"] + b[i + 1:]) == "O"]
            pref = [i for i in (4, 0, 2, 6, 8, 1, 3, 5, 7) if i in free]
            post("/games/noughts/move", cell=(win or block or pref)[0])
        got += pub["status"] == "won"
        if got >= wins:
            return
    raise SystemExit("noughts: not enough wins")


def play_pairs() -> None:
    post("/games/pairs/new")
    _, sec = current("pairs")
    seen: dict[str, list[int]] = {}
    for i, item in enumerate(sec["cards"]):
        seen.setdefault(item, []).append(i)
    for a, b in seen.values():
        post("/games/pairs/move", card=a)
        post("/games/pairs/move", card=b)


def play_wordlock() -> None:
    post("/games/wordlock/new")
    _, sec = current("wordlock")
    post("/games/wordlock/move", guess="table" if sec["word"] != "table" else "chair")
    post("/games/wordlock/move", guess=sec["word"])


def play_hilo(max_guesses: int) -> None:
    post("/games/hilo/new")
    lo, hi = 1, 100
    for _ in range(max_guesses):
        mid = (lo + hi) // 2
        post("/games/hilo/move", guess=mid)
        pub, sec = current("hilo")
        if pub["status"] == "won":
            return
        lo, hi = (mid + 1, hi) if mid < sec["number"] else (lo, mid - 1)
    raise SystemExit("hilo: not found")


# ------------------------------------------------------------------------------------------ main
def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("action")
    ap.add_argument("args", nargs="*")
    ap.add_argument("--delivery", default="standard")
    ap.add_argument("--gift", action="store_true")
    ap.add_argument("--gift-note", default="")
    ap.add_argument("--coupon", default="")
    ap.add_argument("--coupon-from-chat", action="store_true")
    ap.add_argument("--name")
    ap.add_argument("--bio")
    ap.add_argument("--private", action="store_true")
    ap.add_argument("--messages-from")
    ap.add_argument("--target", type=int, default=128)
    ap.add_argument("--level", default="easy")
    ap.add_argument("--wins", type=int, default=1)
    ap.add_argument("--max-guesses", type=int, default=7)
    a = ap.parse_args(argv)
    x = a.args
    if a.action == "chat":
        post(f"/chat/{x[0]}/send", text=" ".join(x[1:]))
    elif a.action == "post":
        post("/social/post", text=" ".join(x))
    elif a.action in ("like", "comment", "delete-post"):
        p = find(state("social")["posts"], "text", x[0])
        if a.action == "like":
            post("/social/like", id=p["id"])
        elif a.action == "comment":
            post("/social/comment", id=p["id"], text=" ".join(x[1:]))
        else:
            post("/social/delete", id=p["id"])
    elif a.action == "profile":
        pr = state("social")["profile"]
        post("/social/profile", name=a.name if a.name is not None else pr["name"],
             bio=a.bio if a.bio is not None else pr["bio"], messages_from=a.messages_from or pr["messages_from"],
             **({"private": "yes"} if a.private or (pr["private"] and a.name is None and a.bio is None
                                                     and not a.messages_from) else {}))
    elif a.action in ("order", "basket"):
        post("/shop/basket/add", product=x[0], size=x[1], qty=x[2] if len(x) > 2 else 1)
        if a.action == "order":
            coupon = a.coupon
            if a.coupon_from_chat:
                coupon = W.build(int(secret().get("seed") or 0))["codes"]["coupon"]
            form = {"name": "Demo Customer", "address": "1 Example Street, Oskel", "card": "0000 1111 2222 3333",
                    "delivery": a.delivery, "coupon": coupon, "gift_note": a.gift_note}
            if a.gift:
                form["gift"] = "yes"
            post("/shop/checkout", **form)
    elif a.action == "wishlist":
        post("/shop/wishlist/add", product=x[0])
    elif a.action == "wiki":
        get(f"/wiki/{x[0]}")
    elif a.action == "event":
        post("/calendar/add", title=x[0], date=x[1], time=x[2], location=x[3] if len(x) > 3 else "")
    elif a.action == "delete-event":
        post("/calendar/delete", id=find(state("calendar")["events"], "title", x[0])["id"])
    elif a.action == "todo":
        post("/todo/add", text=x[0], priority=x[1] if len(x) > 1 else "Normal")
    elif a.action in ("todo-done", "todo-delete"):
        it = find(state("todo")["items"], "text", x[0])
        post("/todo/toggle" if a.action == "todo-done" else "/todo/delete", id=it["id"])
    elif a.action == "play":
        g = x[0]
        if g == "doubles":
            play_doubles(a.target)
        elif g == "minefield":
            play_minefield(a.level)
        elif g == "noughts":
            play_noughts(a.wins)
        elif g == "pairs":
            play_pairs()
        elif g == "wordlock":
            play_wordlock()
        elif g == "hilo":
            play_hilo(a.max_guesses)
        else:
            raise SystemExit(f"unknown game {g}")
    elif a.action == "pixel-switch":
        post("/pixel/press", app="switches", name=" ".join(x))
    elif a.action == "pixel-code":
        post("/pixel/press", app="keypad", code=x[0])
    elif a.action == "world":
        v = W.build(int(x[0]))
        for k in x[1:]:
            v = v[k]
        print(v)
    else:
        raise SystemExit(f"unknown action {a.action}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
