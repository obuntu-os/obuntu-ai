"""Small ORIGINAL games for the Obuntu Gym mock web suite (generic genres, our own names and look).

  doubles   slide a 4x4 grid of numbers; equal tiles merge and double   (goal: reach a tile)
  minefield reveal every safe square of a grid without hitting a hidden mine
  noughts   three in a row against a simple bot (it takes a win when it sees one, otherwise random)
  pairs     turn over cards two at a time and match all the pairs
  wordlock  guess a hidden five-letter word in six tries, with per-letter hints
  hilo      find a hidden number; every guess says "higher" or "lower"

Each game keeps a SECRET part (the board, the hidden word...) and a PUBLIC summary per game played
(status, moves, best tile...). Only the public summary is served at /state, so checkers can verify
outcomes ("won a game", "reached 128") without the page or /state giving the answer away.
Pure functions over JSON-able dicts; the server persists them.
"""
from __future__ import annotations

import random
from typing import Any

GAMES = {
    "doubles": "Doubles: slide the tiles, merge equal numbers",
    "minefield": "Minefield: clear the grid without hitting a mine",
    "noughts": "Noughts and Crosses: three in a row against the computer",
    "pairs": "Pairs: match all the cards",
    "wordlock": "Word Lock: guess the hidden five-letter word",
    "hilo": "Higher or Lower: find the hidden number",
}
WORDS = ["apple", "brick", "cloud", "dance", "eagle", "flame", "grape", "house", "juice", "knife", "lemon",
         "mango", "night", "ocean", "piano", "queen", "river", "stone", "tiger", "under", "voice", "whale",
         "young", "zebra", "bread", "chair", "dream", "field", "glove", "heart", "light", "money", "north",
         "plant", "quiet", "sugar", "table", "water", "story", "train", "smile", "sheep", "round", "paint"]
PAIR_ITEMS = ["cat", "dog", "fox", "owl", "bee", "elk", "yak", "ant", "cow", "hen", "eel", "bat"]
MINEFIELD_SIZES = {"easy": (6, 6, 5), "medium": (8, 8, 10)}


def _rng(seed: int, n: int, game: str) -> random.Random:
    return random.Random(f"obuntu-gym-{game}-{seed}-{n}")


# ------------------------------------------------------------------------------------------ doubles
def doubles_new(seed: int, n: int) -> dict[str, Any]:
    rng = _rng(seed, n, "doubles")
    g = {"grid": [[0] * 4 for _ in range(4)], "rng": rng.random()}
    _doubles_spawn(g)
    _doubles_spawn(g)
    return g


def _doubles_spawn(g: dict) -> None:
    empty = [(r, c) for r in range(4) for c in range(4) if not g["grid"][r][c]]
    if not empty:
        return
    rng = random.Random(g["rng"])
    r, c = rng.choice(empty)
    g["grid"][r][c] = 4 if rng.random() < 0.1 else 2
    g["rng"] = rng.random()


def _slide_row(row: list[int]) -> tuple[list[int], int]:
    vals = [v for v in row if v]
    out, score, i = [], 0, 0
    while i < len(vals):
        if i + 1 < len(vals) and vals[i] == vals[i + 1]:
            out.append(vals[i] * 2)
            score += vals[i] * 2
            i += 2
        else:
            out.append(vals[i])
            i += 1
    return out + [0] * (4 - len(out)), score


def doubles_slide(grid: list[list[int]], direction: str) -> tuple[list[list[int]], int]:
    """New grid and points for one move (no spawn)."""
    def rows(gr):
        return [list(r) for r in gr]
    g = rows(grid)
    if direction in ("up", "down"):
        g = [list(x) for x in zip(*g)]
    if direction in ("right", "down"):
        g = [r[::-1] for r in g]
    score = 0
    res = []
    for r in g:
        nr, s = _slide_row(r)
        res.append(nr)
        score += s
    if direction in ("right", "down"):
        res = [r[::-1] for r in res]
    if direction in ("up", "down"):
        res = [list(x) for x in zip(*res)]
    return res, score


def doubles_can_move(grid: list[list[int]]) -> bool:
    return any(doubles_slide(grid, d)[0] != grid for d in ("up", "down", "left", "right"))


def doubles_move(g: dict, pub: dict, direction: str) -> str:
    if pub["status"] != "playing" or direction not in ("up", "down", "left", "right"):
        return "That move isn't possible."
    new, pts = doubles_slide(g["grid"], direction)
    if new == g["grid"]:
        return "Nothing moved. Try another direction."
    g["grid"] = new
    _doubles_spawn(g)
    pub["moves"] += 1
    pub["score"] += pts
    pub["max_tile"] = max(max(r) for r in g["grid"])
    if not doubles_can_move(g["grid"]):
        pub["status"] = "over"
        return "No more moves: game over."
    return f"Moved {direction}."


# ------------------------------------------------------------------------------------------ minefield
def minefield_new(seed: int, n: int, level: str = "easy") -> dict[str, Any]:
    rows, cols, mines = MINEFIELD_SIZES.get(level, MINEFIELD_SIZES["easy"])
    return {"rows": rows, "cols": cols, "mines": mines, "mine_at": [], "open": [], "flags": [],
            "rng": _rng(seed, n, "minefield").random(), "level": level}


def _nbrs(g: dict, r: int, c: int):
    for dr in (-1, 0, 1):
        for dc in (-1, 0, 1):
            if (dr or dc) and 0 <= r + dr < g["rows"] and 0 <= c + dc < g["cols"]:
                yield r + dr, c + dc


def minefield_count(g: dict, r: int, c: int) -> int:
    ms = {tuple(m) for m in g["mine_at"]}
    return sum((a, b) in ms for a, b in _nbrs(g, r, c))


def minefield_reveal(g: dict, pub: dict, r: int, c: int) -> str:
    if pub["status"] != "playing" or not (0 <= r < g["rows"] and 0 <= c < g["cols"]):
        return "You can't open that square."
    if [r, c] in g["flags"]:
        return "That square is flagged. Remove the flag first."
    if not g["mine_at"]:  # mines are placed on the first reveal: the first square is always safe (and empty)
        rng = random.Random(g["rng"])
        safe = {(r, c), *_nbrs(g, r, c)}
        cells = [(a, b) for a in range(g["rows"]) for b in range(g["cols"]) if (a, b) not in safe]
        g["mine_at"] = [list(x) for x in rng.sample(cells, g["mines"])]
    pub["moves"] += 1
    if [r, c] in g["mine_at"]:
        pub["status"] = "lost"
        return "Boom! That was a mine. Game over."
    stack, opened = [(r, c)], {tuple(x) for x in g["open"]}
    while stack:
        a, b = stack.pop()
        if (a, b) in opened:
            continue
        opened.add((a, b))
        if minefield_count(g, a, b) == 0:
            stack.extend(x for x in _nbrs(g, a, b) if x not in opened and list(x) not in g["flags"])
    g["open"] = sorted([list(x) for x in opened])
    pub["opened"] = len(opened)
    if len(opened) == g["rows"] * g["cols"] - g["mines"]:
        pub["status"] = "won"
        return "You cleared the minefield. You win!"
    return f"Opened row {r + 1}, column {c + 1}."


def minefield_flag(g: dict, pub: dict, r: int, c: int) -> str:
    if pub["status"] != "playing" or [r, c] in g["open"]:
        return "You can't flag that square."
    if [r, c] in g["flags"]:
        g["flags"].remove([r, c])
        return f"Removed the flag on row {r + 1}, column {c + 1}."
    g["flags"].append([r, c])
    return f"Flagged row {r + 1}, column {c + 1}."


# ------------------------------------------------------------------------------------------ noughts
LINES = [(0, 1, 2), (3, 4, 5), (6, 7, 8), (0, 3, 6), (1, 4, 7), (2, 5, 8), (0, 4, 8), (2, 4, 6)]


def noughts_new(seed: int, n: int) -> dict[str, Any]:
    return {"board": [""] * 9, "rng": _rng(seed, n, "noughts").random()}


def noughts_winner(b: list[str]) -> str:
    for x, y, z in LINES:
        if b[x] and b[x] == b[y] == b[z]:
            return b[x]
    return "draw" if all(b) else ""


def noughts_play(g: dict, pub: dict, cell: int) -> str:
    b = g["board"]
    if pub["status"] != "playing" or not 0 <= cell < 9 or b[cell]:
        return "You can't play there."
    b[cell] = "X"
    pub["moves"] += 1
    w = noughts_winner(b)
    if not w:
        rng = random.Random(g["rng"])
        free = [i for i in range(9) if not b[i]]
        win = [i for i in free if noughts_winner(b[:i] + ["O"] + b[i + 1:]) == "O"]
        b[(win or [rng.choice(free)])[0]] = "O"
        g["rng"] = rng.random()
        w = noughts_winner(b)
    if w:
        pub["status"] = {"X": "won", "O": "lost", "draw": "draw"}[w]
        return {"won": "Three in a row: you win!", "lost": "The computer wins this time.",
                "draw": "It's a draw."}[pub["status"]]
    return "Your move."


# ------------------------------------------------------------------------------------------ pairs
def pairs_new(seed: int, n: int) -> dict[str, Any]:
    rng = _rng(seed, n, "pairs")
    items = rng.sample(PAIR_ITEMS, 8) * 2
    rng.shuffle(items)
    return {"cards": items, "matched": [], "up": []}


def pairs_flip(g: dict, pub: dict, i: int) -> str:
    if pub["status"] != "playing" or not 0 <= i < len(g["cards"]) or i in g["matched"] or i in g["up"]:
        return "You can't turn that card over."
    if len(g["up"]) == 2:  # two non-matching cards were showing: turn them back first
        g["up"] = []
    g["up"].append(i)
    pub["flips"] += 1
    if len(g["up"]) == 2:
        a, b = g["up"]
        if g["cards"][a] == g["cards"][b]:
            g["matched"] += [a, b]
            g["up"] = []
            pub["pairs_found"] = len(g["matched"]) // 2
            if len(g["matched"]) == len(g["cards"]):
                pub["status"] = "won"
                return "All pairs found. Well done!"
            return f"A pair of {g['cards'][a]}s!"
        return "Not a pair."
    return f"Card {i + 1} is {g['cards'][i]}."


# ------------------------------------------------------------------------------------------ wordlock
def wordlock_new(seed: int, n: int) -> dict[str, Any]:
    return {"word": _rng(seed, n, "wordlock").choice(WORDS), "guesses": []}


def wordlock_hint(word: str, guess: str) -> list[str]:
    hint = ["absent"] * 5
    left: dict[str, int] = {}
    for i, ch in enumerate(word):
        if guess[i] == ch:
            hint[i] = "right"
        else:
            left[ch] = left.get(ch, 0) + 1
    for i, ch in enumerate(guess):
        if hint[i] != "right" and left.get(ch, 0):
            hint[i] = "elsewhere"
            left[ch] -= 1
    return hint


def wordlock_guess(g: dict, pub: dict, guess: str) -> str:
    guess = "".join(ch for ch in guess.lower() if ch.isalpha())
    if pub["status"] != "playing":
        return "This puzzle is finished. Start a new one."
    if len(guess) != 5:
        return "Guesses must be exactly five letters."
    g["guesses"].append(guess)
    pub["guesses"] = len(g["guesses"])
    if guess == g["word"]:
        pub["status"] = "won"
        return f"Unlocked! The word was {g['word'].upper()}."
    if len(g["guesses"]) >= 6:
        pub["status"] = "lost"
        return f"Out of tries. The word was {g['word'].upper()}."
    return f"Not quite. {6 - len(g['guesses'])} tries left."


# ------------------------------------------------------------------------------------------ hilo
def hilo_new(seed: int, n: int, top: int = 100) -> dict[str, Any]:
    return {"number": _rng(seed, n, "hilo").randint(1, top), "top": top, "tries": []}


def hilo_guess(g: dict, pub: dict, value: str) -> str:
    if pub["status"] != "playing":
        return "You already found it. Start a new game."
    try:
        v = int(value)
    except (TypeError, ValueError):
        return "Type a whole number."
    g["tries"].append(v)
    pub["guesses"] = len(g["tries"])
    if v == g["number"]:
        pub["status"] = "won"
        return f"Yes! The number was {v}. You took {len(g['tries'])} guesses."
    return f"{v} is too {'low: go higher' if v < g['number'] else 'high: go lower'}."


# ------------------------------------------------------------------------------------------ common
NEW = {"doubles": doubles_new, "minefield": minefield_new, "noughts": noughts_new, "pairs": pairs_new,
       "wordlock": wordlock_new, "hilo": hilo_new}


def new_public(game: str, n: int, level: str = "") -> dict[str, Any]:
    pub: dict[str, Any] = {"id": n, "game": game, "status": "playing", "moves": 0}
    if game == "doubles":
        pub.update(score=0, max_tile=2)
    elif game == "minefield":
        pub.update(level=level or "easy", opened=0)
    elif game == "pairs":
        pub.update(flips=0, pairs_found=0)
    elif game in ("wordlock", "hilo"):
        pub.update(guesses=0)
    return pub


def new_game(seed: int, game: str, n: int, level: str = "") -> tuple[dict, dict]:
    sec = minefield_new(seed, n, level or "easy") if game == "minefield" else NEW[game](seed, n)
    pub = new_public(game, n, level)
    if game == "doubles":
        pub["max_tile"] = max(max(r) for r in sec["grid"])
    return sec, pub
