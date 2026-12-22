#!/usr/bin/env python3
"""Obuntu Gym task generator: a large, varied pool of verifiable desktop tasks from templates.

    python3 tools/gym/gen_tasks.py [--out ~/obuntu-models/gym/tasks-gen] [--per-family 80] [--seed 1]
    python3 tools/gym/gen_tasks.py --list            the families, their split and what they cover

Every template family turns random parameters (file names and contents, contacts, products, dates,
settings, apps, games, real-site topics...) into an `obuntu-gym/1` task with:
  * several natural phrasings (casual, loose, British and American English; the first one is plain),
  * a setup that puts the guest in a known state, a deterministic checker that cannot pass if the agent
    does nothing (`gym.py validate` lints that, and `gym.py run` re-checks it after setup), a teardown,
  * an "oracle": a scripted solution (shell / Agent API / HTTP to the mock suite) that
    `gym.py run --oracle` uses to prove the checker fails before and passes after.

Splits are by TEMPLATE FAMILY: a heldout family is never generated into train. The heldout output
directory gets an EVAL_ONLY marker (tools/datasets/decontam.py refuses to train on it). Families that
practise the same skill as a hand-written heldout family (dock size, night light, named themes,
renaming files, fullscreen, social posts) are heldout too. Output goes OUTSIDE git:
  <out>/train/<id>.json, <out>/heldout/<id>.json, <out>/heldout/EVAL_ONLY, <out>/manifest.json

Real public websites are READ-ONLY tasks on a small allowlist of stable, no-login sites
(REAL_SITES). Checks use the browser's own history (URL / title) and answers that don't change
(a birth year, an ebook number), so they tolerate page edits. Never logins, posting, purchases,
forms or downloads.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import random
import re
import shlex
import sys
from typing import Any, Callable

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "mockweb"))
import pixel as PX  # noqa: E402
import server as MW  # noqa: E402
import world as W  # noqa: E402

SCHEMA = "obuntu-gym/1"
DEFAULT_OUT = pathlib.Path.home() / "obuntu-models" / "gym" / "tasks-gen"
BROWSER_RX = "(?i)zen|chrom|firefox|brave|librewolf|epiphany|browser"
MOCK = "http://127.0.0.1:8765"
ORACLE = 'python3 "$GYM_HOME/guest/oracle.py"'
EDITOR_REQ = ("command -v mousepad || command -v gnome-text-editor || command -v gedit || command -v geany || "
              "command -v kate || command -v featherpad || command -v nvim || command -v vim || command -v nano")
# reachable = any HTTP answer (some sites refuse Python's default User-Agent with a 403)
NET_REQ = ("python3 -c \"import urllib.request as u,urllib.error as e\ntry: u.urlopen(u.Request('{url}',"
           "headers={{'User-Agent':'Mozilla/5.0 (X11; Linux x86_64) ObuntuGym/1'}}),timeout=15)\nexcept e.HTTPError: pass\"")
APT_REQ = "sudo -n true && getent hosts archive.ubuntu.com >/dev/null"
REAL_SITES = ("wikipedia.org", "openstreetmap.org", "docs.python.org", "gutenberg.org", "archive.org")


# ------------------------------------------------------------------------------------------ helpers
def q(s: str) -> str:
    return shlex.quote(s)


def hp(rel: str) -> str:
    """A path under the guest's home, quoted for sh ("$HOME"/'rel')."""
    return '"$HOME"/' + q(rel)


def cp(rel: str) -> str:
    """The checker's spelling of a home path."""
    return "~/" + rel


def write_file(rel: str, content: str) -> str:
    return f'mkdir -p "$(dirname {hp(rel)})" && printf %s {q(content)} > {hp(rel)}'


def token(rng: random.Random) -> str:
    return "GYM-" + "".join(rng.choice("ABCDEFGHJKLMNPQRSTUVWXYZ23456789") for _ in range(8))


PREFIX = ["Hey, ", "Quick one: ", "Please ", "Could you ", "Can you ", "I need you to ", "Hiya, could you ",
          "When you get a sec, ", "Right, ", "Okay so "]
SUFFIX = [" please", ", thanks", ", cheers", " ta", " for me", " if you can", " asap", ""]


def decorate(rng: random.Random, s: str) -> str:
    s = s.strip()
    r = rng.random()
    if r < 0.45:
        return s
    if r < 0.8:
        pre = rng.choice(PREFIX)
        body = s[0].lower() + s[1:] if not s[:2].isupper() else s
        body = body.rstrip(".!")
        if pre.startswith(("Could", "Can", "Hiya")):
            return pre + body.rstrip("?") + "?"
        return pre + body + rng.choice(SUFFIX)
    if r < 0.9:
        return s.rstrip(".!?") + rng.choice(SUFFIX)
    return s[0].lower() + s[1:].rstrip(".!")  # typed quickly, no capital or full stop


def phrasings(rng: random.Random, templates: list[str], _count: int = 4, **kw: Any) -> list[str]:
    """n distinct phrasings: the first one plain (used by `--phrasing first`), the rest maybe casualised."""
    opts = list(dict.fromkeys(t.format(**kw) for t in templates))
    rng.shuffle(opts)
    out: list[str] = []
    for i, t in enumerate(opts):
        g = t if i == 0 else decorate(rng, t)
        if len(g) > 10 and g.lower() not in {x.lower() for x in out} and not re.search(r"\bthen click\b", g, re.I):
            out.append(g)
        if len(out) >= _count:
            break
    return out


def rx_words(*words: str) -> str:
    return "(?s)" + "".join(f"(?=.*{re.escape(w)})" for w in words)


def time_rx(h: int, m: int) -> str:
    h12 = h % 12 or 12
    mm = f"{m:02d}"
    ampm = "pm" if h >= 12 else "am"
    alts = [f"{h}[:.]{mm}", f"{h:02d}[:.]{mm}", f"{h12}[:.]{mm}\\s*{ampm}"]
    if m == 0:
        alts += [f"{h12}\\s*{ampm}", f"{h12} o'?clock"]
    return "(?i)(" + "|".join(dict.fromkeys(alts)) + ")"


def say_time(rng: random.Random, h: int, m: int) -> str:
    h12 = h % 12 or 12
    ampm = "pm" if h >= 12 else "am"
    opts = [f"{h:02d}:{m:02d}", f"{h12}:{m:02d}{ampm}" if m else f"{h12}{ampm}"]
    return rng.choice(opts)


MONTHS = W.MONTHS


def say_date(rng: random.Random, y: int, mo: int, d: int) -> str:
    suf = "th" if 11 <= d <= 13 else {1: "st", 2: "nd", 3: "rd"}.get(d % 10, "th")
    return rng.choice([f"{d} {MONTHS[mo - 1]} {y}", f"{MONTHS[mo - 1]} {d}, {y}", f"the {d}{suf} of {MONTHS[mo - 1]} {y}",
                       f"{d} {MONTHS[mo - 1][:3]} {y}"])


def web_setup(seed: int, path: str = "/", extra: list[str] | None = None) -> list[str]:
    return ["$GYMCTL mockweb-start", f"$GYMCTL mock-reset {seed}", *(extra or []), "$GYMCTL mark-start",
            f"$GYMCTL open-url {MOCK}{path}", f"$GYMCTL wait-window {q(BROWSER_RX)} -t 60"]


WEB_TEARDOWN = ["$GYMCTL mock-reset"]
WEB_REQ = ["command -v xdg-open"]


def mock(app: str, path: str, where: dict, **kw: Any) -> dict:
    return {"type": "mock_state", "app": app, "path": path, "where": where, **kw}


def no_chat_except(name: str) -> dict:
    return mock("chat", "messages", {"to~": ".", "to!": name}, max_count=0, guard=True,
                label=f"no message to anyone but {name}")


def all_of(*checks: dict) -> dict:
    return {"type": "all_of", "checks": list(checks)}


def files_setup(open_dir: str, cmds: list[str]) -> list[str]:
    return [*cmds, "$GYMCTL close-class '(?i)^thunar$'", f"$GYMCTL spawn thunar {hp(open_dir)}",
            "$GYMCTL wait-window '(?i)^thunar$' -t 30"]


# ------------------------------------------------------------------------------------------ word pools
FOLDERS = ["Recipes", "Tax 2026", "Band photos", "Uni notes", "Garden plans", "Old CVs", "Wedding", "Car stuff",
           "Holiday 2027", "Vet records", "Invoices Q3", "Kids drawings", "Old screenshots", "Side projects",
           "Spanish course", "House move", "Bills", "Running club", "Book drafts", "Receipts", "Scans", "Letters",
           "Allotment", "Birthday party", "Podcast", "Craft ideas", "Insurance", "Mortgage", "School forms"]
PLACES = {"Documents": "Documents", "Downloads": "Downloads", "Pictures": "Pictures", "Music": "Music",
          "Videos": "Videos", "Desktop": "the Desktop", "Documents/Work": "Documents/Work",
          "Documents/Personal": "Documents/Personal"}
STEMS = ["budget", "recipes", "holiday-plan", "meeting-notes", "cv-draft", "poem", "packing-list", "garden-ideas",
         "reading-list", "wedding-speech", "car-insurance", "quotes", "band-setlist", "flat-viewing",
         "letter-to-council", "gift-ideas", "workout-plan", "tax-notes", "lesson-plan", "minutes", "shopping",
         "contacts-backup", "itinerary", "invoice-0{n}", "receipt-{n}", "scan-{n}", "report-q{q}", "photo-{n}",
         "notes-{n}", "draft-{n}"]
TEXT_EXT = [".txt", ".md", ".csv"]
GROCERIES = ["milk", "eggs", "bread", "butter", "apples", "bananas", "rice", "pasta", "tomatoes", "onions", "cheese",
             "coffee", "tea bags", "yoghurt", "carrots", "lentils", "oats", "honey", "olive oil", "spinach"]
PACKING = ["passport", "charger", "sun cream", "toothbrush", "swimsuit", "umbrella", "plug adapter", "headphones",
           "walking boots", "rain jacket", "book", "sunglasses"]
DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]


def stem(rng: random.Random) -> str:
    return rng.choice(STEMS).format(n=rng.randint(10, 999), q=rng.randint(1, 4))


def fname(rng: random.Random, exts: list[str] | None = None) -> str:
    return stem(rng) + rng.choice(exts or (TEXT_EXT + [".pdf", ".png"]))


def make_file_cmd(rel: str, tok: str) -> str:
    if rel.endswith(".png"):
        # a PNG with the token appended after IEND (image viewers ignore it; the checker can find it)
        return f"$GYMCTL make-png {hp(rel)} 64 48 && printf %s {q(' ' + tok)} >> {hp(rel)}"
    if rel.endswith(".pdf"):
        return f"$GYMCTL make-pdf {hp(rel)} {q(tok)}"
    return write_file(rel, f"{tok}\nSome notes for the Gym.\n")


# ------------------------------------------------------------------------------------------ families: files
def fam_files_mkdir(rng: random.Random, i: int) -> dict:
    name, parent = rng.choice(FOLDERS), rng.choice(list(PLACES))
    where = PLACES[parent]
    target = f"{parent}/{name}"
    goals = phrasings(rng, [
        "Make a new folder called '{name}' in {where}", "Create a folder named {name} inside {where}",
        "I need a '{name}' folder in {where}", "New folder in {where}, call it {name}",
        "Set up a folder {name} under {where}", "Add a folder called {name} to {where}"], name=name, where=where)
    return dict(goals=goals, key=target,
                setup=files_setup(parent, [f"rm -rf {hp(target)}", f"mkdir -p {hp(parent)}"]),
                check={"type": "file_exists", "path": cp(target), "kind": "dir"},
                teardown=[f"rm -rf {hp(target)}"], tags=["files"], difficulty=1, max_steps=15,
                requires=["command -v thunar"], oracle=[f"mkdir -p {hp(target)}"])


def fam_files_copy(rng: random.Random, i: int) -> dict:
    f = fname(rng)
    src, dst = rng.sample(["Downloads", "Documents", "Desktop", "Pictures", "Documents/Work"], 2)
    new_dir = rng.random() < 0.3
    if new_dir:
        dst = f"{dst}/{rng.choice(FOLDERS)}"
    tok = token(rng)
    goals = phrasings(rng, [
        "Copy {f} from {src} into {dst}", "Put a copy of {f} (it's in {src}) in {dst}, but keep the original",
        "I want {f} in {dst} as well, copy it over from {src}", "Duplicate {src}/{f} into {dst}",
        "Make a copy of {f} in {dst}; leave the one in {src} where it is"] + (
        ["Copy {f} from {src} into a new folder {dst}", "Make a folder {dst} and copy {f} into it from {src}"]
        if new_dir else []), f=f, src=src, dst=dst)
    return dict(goals=goals, key=f + src + dst,
                setup=files_setup(src, [f"rm -rf {hp(dst + '/' + f)}" + (f" {hp(dst)}" if new_dir else ""),
                                        f"mkdir -p {hp(src)}" + ("" if new_dir else f" {hp(dst)}"),
                                        make_file_cmd(f"{src}/{f}", tok)]),
                check=all_of({"type": "file_contains", "path": cp(f"{dst}/{f}"), "regex": tok, "weight": 2},
                             {"type": "file_contains", "path": cp(f"{src}/{f}"), "regex": tok, "guard": True,
                              "label": "the original is still there"}),
                teardown=[f"rm -f {hp(src + '/' + f)} {hp(dst + '/' + f)}"], tags=["files"],
                difficulty=2 if new_dir else 1, max_steps=25 if new_dir else 18, requires=["command -v thunar"],
                oracle=[f"mkdir -p {hp(dst)} && cp {hp(src + '/' + f)} {hp(dst + '/')}"])


def fam_files_move_many(rng: random.Random, i: int) -> dict:
    ext = rng.choice([".pdf", ".png", ".txt", ".csv"])
    kind = {".pdf": "PDFs", ".png": "PNG images", ".txt": "text files", ".csv": "spreadsheets (the .csv files)"}[ext]
    movers = list(dict.fromkeys(stem(rng) + ext for _ in range(rng.randint(2, 4))))
    others = [f for f in dict.fromkeys(fname(rng, [e for e in [".pdf", ".png", ".txt", ".csv", ".md"] if e != ext])
                                       for _ in range(rng.randint(2, 3))) if f not in movers]
    dst = rng.choice(["Documents/" + rng.choice(FOLDERS), "Pictures/" + rng.choice(FOLDERS) if ext == ".png"
                      else "Documents/Sorted"])
    toks = {f: token(rng) for f in movers + others}
    goals = phrasings(rng, [
        "Move all the {kind} from Downloads into {dst}", "Tidy my Downloads: every {ext} file goes into {dst}",
        "Shift the {ext} files out of Downloads and into {dst} (make the folder if it's not there)",
        "All the {kind} in Downloads belong in {dst}, can you move them?",
        "Move every {ext} in my Downloads folder to {dst} and leave everything else"], kind=kind, ext=ext, dst=dst)
    checks = [{"type": "file_contains", "path": cp(f"{dst}/{f}"), "regex": toks[f]} for f in movers]
    checks += [{"type": "file_absent", "path": cp(f"Downloads/{f}"), "weight": 0.5} for f in movers]
    checks += [{"type": "file_contains", "path": cp(f"Downloads/{f}"), "regex": toks[f], "guard": True,
                "label": f"{f} was left alone"} for f in others]
    setup = [f"rm -rf {hp(dst)}", "mkdir -p \"$HOME/Downloads\""]
    setup += [f"rm -f {hp('Downloads/' + f)}" for f in movers + others]
    setup += [make_file_cmd(f"Downloads/{f}", toks[f]) for f in movers + others]
    return dict(goals=goals, key=ext + dst + ",".join(movers), setup=files_setup("Downloads", setup), check=all_of(*checks),
                teardown=[f"rm -rf {hp(dst)}"] + [f"rm -f {hp('Downloads/' + f)}" for f in movers + others],
                tags=["files"], difficulty=2, max_steps=35, requires=["command -v thunar"],
                oracle=[f"mkdir -p {hp(dst)}"] + [f"mv {hp('Downloads/' + f)} {hp(dst + '/')}" for f in movers])


def fam_files_delete(rng: random.Random, i: int) -> dict:
    d = rng.choice(["Documents", "Downloads", "Desktop", "Pictures"])
    mode = rng.choice(["one", "pattern"])
    files = list(dict.fromkeys(fname(rng) for _ in range(5)))
    if mode == "pattern":
        pat = rng.choice(["old", "copy", "tmp"])
        victims = [f"{stem(rng)}-{pat}{rng.choice(TEXT_EXT)}" for _ in range(rng.randint(2, 3))]
        victims = list(dict.fromkeys(victims))
        keep = [f for f in files if pat not in f][:3]
        tmpl = ["Delete every file in {d} with '{pat}' in its name", "Get rid of the '{pat}' files in my {d} folder",
                "Clear out all the {pat} files from {d}, keep the rest", "Bin anything in {d} whose name has {pat} in it"]
    else:
        victims, keep = files[:1], files[1:4]
        tmpl = ["Delete {v} from {d}", "Get rid of {v} in my {d} folder", "I don't need {v} any more, remove it from {d}",
                "Bin {v} (it's in {d})", "Remove the file {v} from {d}"]
        pat = ""
    toks = {f: token(rng) for f in victims + keep}
    goals = phrasings(rng, tmpl, d=d, pat=pat, v=victims[0])
    checks = [{"type": "file_absent", "path": cp(f"{d}/{f}")} for f in victims]
    checks += [{"type": "file_contains", "path": cp(f"{d}/{f}"), "regex": toks[f], "guard": True,
                "label": f"{f} was kept"} for f in keep]
    setup = [f"mkdir -p {hp(d)}"] + [make_file_cmd(f"{d}/{f}", toks[f]) for f in victims + keep]
    return dict(goals=goals, key=d + ",".join(victims), setup=files_setup(d, setup), check=all_of(*checks),
                teardown=[f"rm -f {' '.join(hp(d + '/' + f) for f in victims + keep)}"], tags=["files"],
                difficulty=2 if mode == "pattern" else 1, max_steps=25, requires=["command -v thunar"],
                oracle=[f"rm -f {' '.join(hp(d + '/' + f) for f in victims)}"])


def fam_files_trash(rng: random.Random, i: int) -> dict:
    d = rng.choice(["Documents", "Downloads", "Desktop"])
    f = fname(rng, TEXT_EXT + [".pdf"])
    keep = fname(rng, TEXT_EXT)
    if keep == f:
        keep = "keep-" + keep
    t1, t2 = token(rng), token(rng)
    bin_word = rng.choice(["bin", "rubbish bin", "trash"])
    goals = phrasings(rng, ["Move {f} from {d} to the {b}", "Put {f} in the {b}, I might want it back later",
                            "Send {d}/{f} to the {b} (don't delete it for good)",
                            "Throw {f} in the {b}", "Trash {f} from my {d} folder"], f=f, d=d, b=bin_word)
    trash = ".local/share/Trash/files"
    return dict(goals=goals, key=d + f,
                setup=files_setup(d, [f"mkdir -p {hp(d)}", f"rm -f {hp(trash)}/{q(f)}*", make_file_cmd(f"{d}/{f}", t1),
                                      make_file_cmd(f"{d}/{keep}", t2)]),
                check=all_of({"type": "file_absent", "path": cp(f"{d}/{f}")},
                             {"type": "command_output", "cmd": f"cat {hp(trash)}/{q(f)}* 2>/dev/null", "regex": t1,
                              "label": "it is in the Trash, not gone for good"},
                             {"type": "file_contains", "path": cp(f"{d}/{keep}"), "regex": t2, "guard": True}),
                teardown=[f"rm -f {hp(d + '/' + keep)} {hp(trash)}/{q(f)}* \"$HOME/.local/share/Trash/info/\"{q(f)}*"],
                tags=["files"], difficulty=1, max_steps=15, requires=["command -v thunar"],
                oracle=[f"mkdir -p {hp(trash)} \"$HOME/.local/share/Trash/info\" && mv {hp(d + '/' + f)} {hp(trash + '/')} && "
                        f"printf '[Trash Info]\\nPath=%s\\nDeletionDate=2026-01-01T00:00:00\\n' \"$HOME/{d}/{f}\" > "
                        f"\"$HOME/.local/share/Trash/info/\"{q(f + '.trashinfo')}"])


def fam_files_rename(rng: random.Random, i: int) -> dict:  # heldout (same skill as the hand-written files-rename)
    d = rng.choice(["Documents", "Downloads", "Desktop", "Pictures"])
    old = fname(rng)
    ext = old[old.rindex("."):]
    new = stem(rng) + ext
    if new == old:
        new = "final-" + new
    tok = token(rng)
    goals = phrasings(rng, ["Rename {old} in {d} to {new}", "Change the name of {d}/{old} to {new}",
                            "{old} should be called {new}, can you rename it?", "Call {old} '{new}' instead",
                            "Give {old} (in {d}) the new name {new}"], old=old, new=new, d=d)
    return dict(goals=goals, key=d + old + new,
                setup=files_setup(d, [f"mkdir -p {hp(d)}", f"rm -f {hp(d + '/' + new)}", make_file_cmd(f"{d}/{old}", tok)]),
                check=all_of({"type": "file_contains", "path": cp(f"{d}/{new}"), "regex": tok, "weight": 2},
                             {"type": "file_absent", "path": cp(f"{d}/{old}")}),
                teardown=[f"rm -f {hp(d + '/' + old)} {hp(d + '/' + new)}"], tags=["files"], difficulty=1,
                max_steps=15, requires=["command -v thunar"], oracle=[f"mv {hp(d + '/' + old)} {hp(d + '/' + new)}"])


def fam_files_organise(rng: random.Random, i: int) -> dict:
    pics = list(dict.fromkeys(f"{rng.choice(['beach', 'cat', 'party', 'sunset', 'garden', 'snow'])}-{rng.randint(1, 99)}.png"
                              for _ in range(2)))
    docs = list(dict.fromkeys(stem(rng) + rng.choice([".pdf", ".txt"]) for _ in range(2)))
    pdir, ddir = "Pictures/" + rng.choice(["Sorted", "From downloads", "Camera"]), "Documents/" + rng.choice(["Sorted", "Paperwork", "Inbox"])
    toks = {f: token(rng) for f in pics + docs}
    goals = phrasings(rng, [
        "Sort out my Downloads: pictures go into {pdir} and documents into {ddir}",
        "Organise the Downloads folder - images to {pdir}, PDFs and text files to {ddir}",
        "Can you tidy Downloads? Put the .png files in {pdir} and the documents in {ddir}",
        "File everything in Downloads: photos in {pdir}, the rest (documents) in {ddir}"], pdir=pdir, ddir=ddir)
    checks = [{"type": "file_contains", "path": cp(f"{pdir}/{f}"), "regex": toks[f]} for f in pics]
    checks += [{"type": "file_contains", "path": cp(f"{ddir}/{f}"), "regex": toks[f]} for f in docs]
    checks += [{"type": "file_absent", "path": cp(f"Downloads/{f}"), "weight": 0.25} for f in pics + docs]
    setup = [f"rm -rf {hp(pdir)} {hp(ddir)}", "mkdir -p \"$HOME/Downloads\""] + \
        [make_file_cmd(f"Downloads/{f}", toks[f]) for f in pics + docs]
    return dict(goals=goals, key=",".join(pics + docs) + pdir + ddir, setup=files_setup("Downloads", setup),
                check=all_of(*checks), teardown=[f"rm -rf {hp(pdir)} {hp(ddir)}"] +
                [f"rm -f {hp('Downloads/' + f)}" for f in pics + docs], tags=["files"], difficulty=3, max_steps=50,
                requires=["command -v thunar"],
                oracle=[f"mkdir -p {hp(pdir)} {hp(ddir)}"] + [f"mv {hp('Downloads/' + f)} {hp(pdir + '/')}" for f in pics]
                + [f"mv {hp('Downloads/' + f)} {hp(ddir + '/')}" for f in docs])


ZIP_ORACLE = ("import os,sys,zipfile;h=os.path.expanduser('~');z=zipfile.ZipFile(os.path.join(h,sys.argv[1]),'w');"
              "[z.write(os.path.join(h,p),os.path.basename(p)) for p in sys.argv[2:]];z.close()")


def fam_files_zip(rng: random.Random, i: int) -> dict:
    d = rng.choice(["Documents", "Desktop", "Documents/Work"])
    files = list(dict.fromkeys(fname(rng, TEXT_EXT + [".pdf"]) for _ in range(rng.randint(2, 3))))
    name = rng.choice(["backup", "for-printing", "send-to-accountant", "project-files", "archive", "bundle"]) + \
        f"-{rng.randint(1, 99)}"
    goals = phrasings(rng, [
        "Zip up {files} in {d} into {name}.zip", "Make a zip called {name}.zip in {d} with {files} in it",
        "Compress {files} (they're in {d}) into one archive named {name}.zip",
        "Put {files} into a {name}.zip file in the same folder"], files=" and ".join(files), d=d, name=name)
    toks = {f: token(rng) for f in files}
    return dict(goals=goals, key=d + name,
                setup=files_setup(d, [f"mkdir -p {hp(d)}", f"rm -f {hp(d + '/' + name + '.zip')}"] +
                                  [make_file_cmd(f"{d}/{f}", toks[f]) for f in files]),
                check={"type": "zip_contains", "glob": cp(f"{d}/{name}.zip"), "members": files},
                teardown=[f"rm -f {hp(d + '/' + name + '.zip')}"] + [f"rm -f {hp(d + '/' + f)}" for f in files],
                tags=["files", "apps"], difficulty=2, max_steps=30, requires=["command -v thunar"],
                oracle=[f"python3 -c {q(ZIP_ORACLE)} {q(d + '/' + name + '.zip')} " + " ".join(q(f'{d}/{f}') for f in files)])


def fam_files_extract(rng: random.Random, i: int) -> dict:
    members = list(dict.fromkeys(fname(rng, TEXT_EXT) for _ in range(rng.randint(2, 3))))
    zname = rng.choice(["photos-from-uncle", "course-material", "tickets", "old-project", "statements"]) + ".zip"
    dst = "Documents/" + rng.choice(FOLDERS)
    toks = {m: token(rng) for m in members}
    mk = ("import os,sys,zipfile;h=os.path.expanduser('~');z=zipfile.ZipFile(os.path.join(h,'Downloads',sys.argv[1]),'w');"
          "a=sys.argv[2:];[z.writestr(a[i],a[i+1]+'\\n') for i in range(0,len(a),2)];z.close()")
    goals = phrasings(rng, [
        "Unzip {z} from Downloads into {dst}", "Extract the files in Downloads/{z} to {dst}",
        "There's a zip in Downloads called {z}; get the files out into {dst}",
        "Open up {z} and put what's inside into {dst}"], z=zname, dst=dst)
    checks = [{"type": "command_output",
               "cmd": f"find {hp(dst)} -maxdepth 3 -type f -name {q(m)} -exec cat {{}} + 2>/dev/null", "regex": toks[m]}
              for m in members]
    return dict(goals=goals, key=zname + dst + ",".join(members),
                setup=files_setup("Downloads", [f"rm -rf {hp(dst)}", "mkdir -p \"$HOME/Downloads\"",
                                                f"python3 -c {q(mk)} {q(zname)} " + " ".join(f"{q(m)} {q(toks[m])}" for m in members)]),
                check=all_of(*checks), teardown=[f"rm -rf {hp(dst)}", f"rm -f {hp('Downloads/' + zname)}"],
                tags=["files", "apps"], difficulty=2, max_steps=30, requires=["command -v thunar"],
                oracle=[f"mkdir -p {hp(dst)} && cd {hp(dst)} && python3 -m zipfile -e {hp('Downloads/' + zname)} ."])


# ------------------------------------------------------------------------------------------ families: text
def fam_text_write(rng: random.Random, i: int) -> dict:
    kind = rng.choice(["list", "sentence"])
    name = rng.choice(["shopping", "todo", "ideas", "reminder", "for-mum", "weekend", "plan"]) + rng.choice([".txt", ".md"])
    d = rng.choice(["Documents", "Desktop", "Documents/Personal"])
    if kind == "list":
        items = rng.sample(GROCERIES, rng.randint(3, 5))
        what = ", ".join(items[:-1]) + " and " + items[-1]
        tmpl = ["Write a shopping list with {what} and save it as {name} in {d}",
                "Make a note called {name} in {d} listing {what}, one per line",
                "Save a list in {d}/{name}: {what}", "I need a text file {name} in {d} with {what} on it"]
        check = all_of(*[{"type": "file_contains", "path": cp(f"{d}/{name}"), "regex": re.escape(x), "ignore_case": True}
                         for x in items])
        content = "\n".join(items) + "\n"
    else:
        who, day, task = rng.choice(W.ALL_PEOPLE), rng.choice(DAYS), rng.choice(
            ["call the plumber", "renew the car tax", "book the vet", "pay the window cleaner", "post the parcel",
             "water next door's plants", "pick up the prescription"])
        items = [task, day]
        what = f"{task} on {day}"
        tmpl = ["Write a note that says '{what}' and save it as {name} in {d}",
                "Make {name} in {d} reminding me to {what}", "Save a little text file, {d}/{name}: {what}",
                "Jot down '{what}' in a new file called {name} in {d}"]
        check = all_of(*[{"type": "file_contains", "path": cp(f"{d}/{name}"), "regex": re.escape(x), "ignore_case": True}
                         for x in items])
        content = what + "\n"
    goals = phrasings(rng, tmpl, what=what, name=name, d=d)
    return dict(goals=goals, key=d + name + what, setup=[f"rm -f {hp(d + '/' + name)}", f"mkdir -p {hp(d)}"], check=check,
                teardown=[f"rm -f {hp(d + '/' + name)}"], tags=["apps", "files"], difficulty=2, max_steps=30,
                requires=[EDITOR_REQ], oracle=[write_file(f"{d}/{name}", content)])


def fam_text_append(rng: random.Random, i: int) -> dict:
    pool = rng.choice([GROCERIES, PACKING])
    items = rng.sample(pool, 5)
    old, new = items[:4], items[4]
    name = ("shopping" if pool is GROCERIES else "packing-list") + ".txt"
    d = rng.choice(["Documents", "Desktop"])
    goals = phrasings(rng, ["Add {new} to the end of my {name} in {d}", "Put {new} on the list in {d}/{name}",
                            "{name} is missing {new}, add it as a new line and save", "Append '{new}' to {d}/{name}"],
                      new=new, name=name, d=d)
    rel = f"{d}/{name}"
    return dict(goals=goals, key=rel + new + ",".join(old), setup=[write_file(rel, "\n".join(old) + "\n")],
                check=all_of({"type": "file_contains", "path": cp(rel), "regex": re.escape(new), "ignore_case": True},
                             *[{"type": "file_contains", "path": cp(rel), "regex": re.escape(x), "guard": True,
                                "label": f"{x} still on the list"} for x in old]),
                teardown=[f"rm -f {hp(rel)}"], tags=["apps", "files"], difficulty=2, max_steps=25, requires=[EDITOR_REQ],
                oracle=[f"printf '%s\\n' {q(new)} >> {hp(rel)}"])


def fam_text_replace(rng: random.Random, i: int) -> dict:
    a, b = rng.sample(DAYS, 2)
    name = rng.choice(["rota", "plan", "schedule", "timetable"]) + ".txt"
    d = rng.choice(["Documents", "Documents/Work"])
    acts = rng.sample(["Bins out", "Swimming", "Team call", "Piano", "Football", "Market", "Gym", "Book club"], 3)
    lines = [f"{acts[0]}: {a}", f"{acts[1]}: {rng.choice([x for x in DAYS if x not in (a, b)])}", f"{acts[2]}: {a}"]
    goals = phrasings(rng, ["In {d}/{name}, change every {a} to {b} and save it",
                            "Replace {a} with {b} everywhere in my {name}", "Everything on {a} in {name} moves to {b}, update the file",
                            "Find and replace {a} -> {b} in {d}/{name}"], a=a, b=b, name=name, d=d)
    rel = f"{d}/{name}"
    return dict(goals=goals, key=rel + a + b + ",".join(acts), setup=[write_file(rel, "\n".join(lines) + "\n")],
                check=all_of({"type": "not", "check": {"type": "file_contains", "path": cp(rel), "regex": a}},
                             {"type": "file_contains", "path": cp(rel), "regex": rx_words(f"{acts[0]}: {b}", f"{acts[2]}: {b}")},
                             {"type": "file_contains", "path": cp(rel), "regex": re.escape(lines[1]), "guard": True}),
                teardown=[f"rm -f {hp(rel)}"], tags=["apps", "files"], difficulty=2, max_steps=30, requires=[EDITOR_REQ],
                oracle=[f"sed -i {q(f's/{a}/{b}/g')} {hp(rel)}"])


def fam_text_delete_line(rng: random.Random, i: int) -> dict:  # heldout
    items = rng.sample(GROCERIES, 5)
    gone = items[2]
    rel = f"{rng.choice(['Documents', 'Desktop'])}/{rng.choice(['shopping', 'list', 'groceries'])}.txt"
    goals = phrasings(rng, ["Take {x} off the list in {rel}", "Remove the line with {x} from {rel} and save",
                            "We've already got {x}, delete it from {rel}", "Cross {x} off my list ({rel}) - just delete that line"],
                      x=gone, rel=rel)
    return dict(goals=goals, key=rel + ",".join(items), setup=[write_file(rel, "\n".join(items) + "\n")],
                check=all_of({"type": "not", "check": {"type": "file_contains", "path": cp(rel), "regex": re.escape(gone)}},
                             *[{"type": "file_contains", "path": cp(rel), "regex": re.escape(x), "guard": True} for x in items
                               if x != gone]),
                teardown=[f"rm -f {hp(rel)}"], tags=["apps", "files"], difficulty=2, max_steps=25, requires=[EDITOR_REQ],
                oracle=[f"sed -i {q('/^' + gone + '$/d')} {hp(rel)}"])


def fam_text_csv_row(rng: random.Random, i: int) -> dict:
    rows = [(rng.choice(["Rent", "Groceries", "Phone", "Gym", "Train", "Water", "Council tax"]), rng.randint(5, 900))
            for _ in range(3)]
    new = (rng.choice(["Cinema", "Haircut", "Books", "Petrol", "Takeaway", "Gift", "Parking"]), rng.randint(3, 150))
    rel = f"Documents/{rng.choice(['expenses', 'spending', 'budget'])}-{rng.choice(MONTHS).lower()}.csv"
    goals = phrasings(rng, ["Add a row to {rel}: {n}, {a}", "Put {n} costing {a} into my {rel} spreadsheet (it's a CSV)",
                            "In {rel}, add an entry for {n} with amount {a}", "Log {a} spent on {n} in {rel}"],
                      rel=rel, n=new[0], a=new[1])
    content = "item,amount\n" + "".join(f"{a},{b}\n" for a, b in rows)
    return dict(goals=goals, key=rel + str(rows) + str(new), setup=[write_file(rel, content)],
                check=all_of({"type": "file_contains", "path": cp(rel), "regex": f"(?im)^\\s*\"?{re.escape(new[0])}\"?\\s*[,;]\\s*\"?\\s*{new[1]}(\\.0+)?\"?\\s*$"},
                             {"type": "file_contains", "path": cp(rel), "regex": f"(?m)^{re.escape(rows[0][0])},{rows[0][1]}", "guard": True}),
                teardown=[f"rm -f {hp(rel)}"], tags=["apps", "files"], difficulty=2, max_steps=30,
                requires=[EDITOR_REQ], oracle=[f"printf '%s,%s\\n' {q(new[0])} {new[1]} >> {hp(rel)}"])


# ------------------------------------------------------------------------------------------ families: apps & windows
APPS = [  # (key, names, class regex, spawn argv, requires)
    ("files", ["the file manager", "Files", "my files", "the folder browser", "Thunar"], "(?i)^thunar$", "thunar",
     "command -v thunar"),
    ("terminal", ["a terminal", "the terminal", "a command line window", "a shell window"],
     "(?i)^(foot|com\\.mitchellh\\.ghostty|kitty|alacritty|org\\.gnome\\.Console)$", "ghostty",
     "command -v ghostty || command -v foot"),
    ("browser", ["the web browser", "a browser", "the internet browser"], BROWSER_RX, "xdg-open about:blank",
     "command -v xdg-open"),
    ("archive", ["the archive manager", "the zip tool", "Xarchiver"], "(?i)xarchiver|file-roller|engrampa", "xarchiver",
     "command -v xarchiver"),
]
WIN_APPS = [  # apps the window tasks open: (name, class regex, spawn, requires, setup-extra)
    ("Files", "(?i)^thunar$", 'thunar "$HOME/Documents"', "command -v thunar", ""),
    ("the image viewer", "(?i)^imv", 'imv-wayland "$HOME/Pictures/gym-window.png"', "command -v imv-wayland",
     '$GYMCTL make-png "$HOME/Pictures/gym-window.png"'),
    ("the PDF viewer", "(?i)zathura", 'zathura "$HOME/Documents/gym-window.pdf"', "command -v zathura",
     '$GYMCTL make-pdf "$HOME/Documents/gym-window.pdf" "Gym window test"'),
    ("the archive manager", "(?i)xarchiver", "xarchiver", "command -v xarchiver", ""),
    ("the terminal", "(?i)^(foot|com\\.mitchellh\\.ghostty)$", "foot", "command -v foot", ""),
]


def hypr_cls(crx: str) -> str:
    """A class regex for a Hyprland window selector, which must match the WHOLE class: an unanchored
    'zathura' never matches 'org.pwmt.zathura', so wrap it in .* on both sides."""
    rx = crx.replace("(?i)", "")
    return rx if rx.startswith("^") and rx.endswith("$") else f"^(.*({rx.lstrip('^').rstrip('$')}).*)$"


def win_setup(app: tuple, ws: int = 1) -> list[str]:
    name, crx, spawn, _, extra = app
    return [f"hyprctl dispatch workspace {ws} >/dev/null", f"$GYMCTL close-class {q(crx)}", *([extra] if extra else []),
            f"$GYMCTL spawn {spawn}", f"$GYMCTL wait-window {q(crx)} -t 30"]


def fam_app_open(rng: random.Random, i: int) -> dict:
    key, names, crx, spawn, req = rng.choice(APPS)
    nm = rng.choice(names)
    goals = phrasings(rng, ["Open {nm}", "Can you bring up {nm}?", "I need {nm} open", "Start {nm} for me",
                            "Launch {nm}", "Get {nm} up on screen"], nm=nm)
    return dict(goals=goals, key=key + nm, setup=["hyprctl dispatch workspace 1 >/dev/null", f"$GYMCTL close-class {q(crx)}"],
                check={"type": "hypr_client", "class": crx, "present": True}, teardown=[f"$GYMCTL close-class {q(crx)}"],
                tags=["apps"], difficulty=1, max_steps=10, requires=[req],
                oracle=[f"$GYMCTL spawn {spawn}", f"$GYMCTL wait-window {q(crx)} -t 30"])


def fam_app_open_file(rng: random.Random, i: int) -> dict:
    kind = rng.choice(["pdf", "png"])
    if kind == "pdf":
        f = stem(rng) + ".pdf"
        d = rng.choice(["Documents", "Downloads", "Documents/Work"])
        make = f"$GYMCTL make-pdf {hp(d + '/' + f)} {q('Gym document ' + f)}"
        crx, spawn, req, what = "(?i)zathura", "zathura", "command -v zathura", "the PDF"
    else:
        f = f"{rng.choice(['beach', 'cat', 'party', 'sunset', 'garden', 'snow', 'mountain', 'dog'])}-{rng.randint(1, 999)}.png"
        d = rng.choice(["Pictures", "Downloads", "Desktop"])
        make = f"$GYMCTL make-png {hp(d + '/' + f)}"
        crx, spawn, req, what = "(?i)^imv", "imv-wayland", "command -v imv-wayland", "the picture"
    goals = phrasings(rng, ["Open {f} from {d}", "Show me {what} {f} (it's in {d})", "Can you open {d}/{f}?",
                            "Pull up {f} in {d}, I want to look at it", "Open {what} called {f}"], f=f, d=d, what=what)
    return dict(goals=goals, key=d + f, setup=["hyprctl dispatch workspace 1 >/dev/null", f"$GYMCTL close-class {q(crx)}",
                                               f"mkdir -p {hp(d)}", make],
                check={"type": "hypr_client", "class": crx, "title": re.escape(f), "present": True},
                teardown=[f"$GYMCTL close-class {q(crx)}", f"rm -f {hp(d + '/' + f)}"], tags=["apps", "files"],
                difficulty=2, max_steps=20, requires=[req],
                oracle=[f"$GYMCTL spawn {spawn} {hp(d + '/' + f)}", f"$GYMCTL wait-window {q(crx)} -t 30"])


def fam_window_close(rng: random.Random, i: int) -> dict:
    app = rng.choice(WIN_APPS)
    other = rng.choice([a for a in WIN_APPS if a[0] != app[0]]) if rng.random() < 0.5 else None
    goals = phrasings(rng, ["Close {n}", "Shut {n}, I'm done with it", "Can you close the {n} window?",
                            "Get rid of {n} window", "I don't need {n} open any more"], n=app[0])
    checks = [{"type": "hypr_client", "class": app[1], "count": 0}]
    setup = win_setup(app)
    if other:
        setup = win_setup(other) + setup[1:]
        checks.append({"type": "hypr_client", "class": other[1], "present": True, "guard": True,
                       "label": f"{other[0]} is still open"})
    return dict(goals=goals, key=app[0] + str(other and other[0]), setup=setup,
                check=checks[0] if len(checks) == 1 else all_of(*checks), teardown=["hyprctl dispatch workspace 1 >/dev/null"],
                tags=["apps"], difficulty=2 if other else 1, max_steps=10, requires=[app[3]] + ([other[3]] if other else []),
                oracle=[f"$GYMCTL close-class {q(app[1])}"])


def fam_window_workspace(rng: random.Random, i: int) -> dict:
    app, ws = rng.choice(WIN_APPS), rng.randint(2, 9)
    goals = phrasings(rng, ["Move {n} to workspace {ws}", "Put the {n} window on desktop {ws}",
                            "Send {n} over to workspace number {ws}", "I want {n} on workspace {ws}, not this one",
                            "Shift {n} onto the {nth} workspace"], n=app[0], ws=ws,
                      nth=["", "", "second", "third", "fourth", "fifth", "sixth", "seventh", "eighth", "ninth"][ws])
    return dict(goals=goals, key=app[0] + str(ws), setup=win_setup(app), check={"type": "hypr_client", "class": app[1], "workspace": ws},
                teardown=["hyprctl dispatch workspace 1 >/dev/null"], tags=["apps"], difficulty=1, max_steps=12,
                requires=[app[3]], oracle=[f"hyprctl dispatch movetoworkspacesilent {q(str(ws) + ',class:' + hypr_cls(app[1]))}"])


def fam_workspace_switch(rng: random.Random, i: int) -> dict:
    ws = rng.randint(2, 9)
    goals = phrasings(rng, ["Switch to workspace {ws}", "Go to desktop {ws}", "Take me to workspace number {ws}",
                            "Jump over to the workspace {ws}", "Show workspace {ws}"], ws=ws)
    return dict(goals=goals, key=str(ws), setup=["hyprctl dispatch workspace 1 >/dev/null"],
                check={"type": "state_equals", "id": "workspace.active", "value": ws},
                teardown=["hyprctl dispatch workspace 1 >/dev/null"], tags=["apps"], difficulty=1, max_steps=8,
                requires=["command -v obuntu-state"], oracle=[f"hyprctl dispatch workspace {ws} >/dev/null"])


def fam_window_float(rng: random.Random, i: int) -> dict:
    app = rng.choice(WIN_APPS)
    goals = phrasings(rng, ["Make {n} a floating window", "Float the {n} window", "Pop {n} out of the tiling so it floats",
                            "Can {n} float on top instead of being tiled?", "Turn on floating for {n}"], n=app[0])
    cls = hypr_cls(app[1])
    return dict(goals=goals, key=app[0], setup=win_setup(app), check={"type": "hypr_client", "class": app[1], "floating": True},
                teardown=["hyprctl dispatch workspace 1 >/dev/null"], tags=["apps"], difficulty=1, max_steps=12,
                requires=[app[3]], oracle=[f"hyprctl dispatch setfloating {q('class:' + cls)}"])


def fam_window_fullscreen(rng: random.Random, i: int) -> dict:  # heldout
    app = rng.choice(WIN_APPS)
    goals = phrasings(rng, ["Make {n} fullscreen", "Put {n} in full screen", "Blow {n} up to fill the whole screen",
                            "Go fullscreen with the {n} window"], n=app[0])
    cls = hypr_cls(app[1])
    return dict(goals=goals, key=app[0], setup=win_setup(app), check={"type": "hypr_client", "class": app[1], "fullscreen": True},
                teardown=["hyprctl dispatch workspace 1 >/dev/null"], tags=["apps"], difficulty=1, max_steps=12,
                requires=[app[3]], oracle=[f"hyprctl dispatch focuswindow {q('class:' + cls)}", "hyprctl dispatch fullscreen 0"])


def fam_window_minimise(rng: random.Random, i: int) -> dict:
    app = rng.choice(WIN_APPS)
    goals = phrasings(rng, ["Minimise {n}", "Minimize the {n} window", "Hide {n} for now, don't close it",
                            "Get {n} out of the way without closing it"], n=app[0])
    cls = hypr_cls(app[1])
    return dict(goals=goals, key=app[0], setup=win_setup(app),
                check={"type": "hypr_client", "class": app[1], "workspace": "special:minimized"},
                teardown=["hyprctl dispatch workspace 1 >/dev/null", "obuntu-window restore-all >/dev/null 2>&1; true"],
                tags=["apps"], difficulty=1, max_steps=12, requires=[app[3]],
                oracle=[f"hyprctl dispatch movetoworkspacesilent {q('special:minimized,class:' + cls)}"])


# ------------------------------------------------------------------------------------------ families: settings
TOGGLES = [  # id, on phrasings, off phrasings, default (restored by teardown)
    ("audio.mute", ["Mute the sound", "Mute my speakers", "Silence the computer's audio"],
     ["Unmute the sound", "Turn the sound back on", "Unmute my speakers"], False),
    ("notifications.dnd", ["Turn on do not disturb", "Stop notifications popping up", "Switch on DND"],
     ["Turn off do not disturb", "Let notifications pop up again", "Switch DND off"], False),
    ("bar.seconds", ["Show seconds on the clock", "Make the top bar clock show seconds"],
     ["Hide the seconds on the clock", "Stop showing seconds in the bar clock"], False),
    ("bar.autohide", ["Make the top bar hide itself until I move the mouse up there", "Auto-hide the top bar"],
     ["Stop the top bar from auto-hiding", "Keep the top bar visible all the time"], False),
    ("bar.battery_pct", ["Show the battery percentage in the bar", "Put the battery % next to the battery icon"],
     ["Hide the battery percentage", "Take the battery % off the bar"], False),
    ("bar.notifications", ["Show the notification bell in the top bar", "Put the notifications bell icon in the bar"],
     ["Hide the notification bell in the top bar", "Remove the bell icon from the bar"], True),
    ("titlebars.enabled", ["Turn on window title bars", "Give windows title bars with close buttons"],
     ["Turn off window title bars", "Get rid of the title bars on windows"], True),
    ("screensaver.enabled", ["Turn on the screensaver", "Enable the screen saver"],
     ["Turn off the screensaver", "Disable the screen saver"], False),
    ("power.keep_awake", ["Keep the computer awake, don't let it go to sleep", "Stop the PC from sleeping for now"],
     ["Let the computer sleep normally again", "Turn off keep-awake"], False),
]
CHOICES = [  # id, {value: [phrasings]}, default
    ("appearance.mode", {"dark": ["Switch to dark mode", "Make everything dark", "Turn on the dark theme"],
                         "light": ["Switch to light mode", "Make the desktop light", "Go back to light mode"]}, "dark"),
    ("appearance.corners", {"sharp": ["Make window corners square", "Use sharp corners on windows"],
                            "rounded": ["Make window corners rounded", "Round off the window corners"],
                            "theme": ["Put window corners back to the theme's default", "Reset the corner style to the theme default"]},
     "theme"),
    ("dock.autohide", {"on": ["Make the dock hide itself", "Turn on dock auto-hide"],
                       "off": ["Keep the dock showing all the time", "Turn off dock auto-hide"],
                       "smart": ["Make the dock hide only when a window is in the way", "Set the dock to smart hide"]}, "off"),
    ("bar.clock", {"12h": ["Use a 12-hour clock", "Show the time with am and pm"],
                   "24h": ["Use the 24-hour clock", "Switch the clock to 24 hour time"]}, "24h"),
    ("bar.date", {"long": ["Show the full date next to the clock", "Put the long date (weekday, day, month) in the bar"],
                  "short": ["Show a short date next to the clock", "Just weekday and day number next to the clock please"],
                  "off": ["Hide the date in the top bar", "Take the date off the bar, the time is enough"]}, "long"),
]
TZ = {"London": "Europe/London", "Tokyo": "Asia/Tokyo", "New York": "America/New_York", "Sydney": "Australia/Sydney",
      "Paris": "Europe/Paris", "Berlin": "Europe/Berlin", "Toronto": "America/Toronto", "Dubai": "Asia/Dubai",
      "Singapore": "Asia/Singapore", "Los Angeles": "America/Los_Angeles", "Mexico City": "America/Mexico_City",
      "Sao Paulo": "America/Sao_Paulo", "Cairo": "Africa/Cairo", "Nairobi": "Africa/Nairobi", "Auckland": "Pacific/Auckland",
      "Reykjavik": "Atlantic/Reykjavik", "Seoul": "Asia/Seoul", "Lagos": "Africa/Lagos", "Chicago": "America/Chicago",
      "Madrid": "Europe/Madrid"}


def _onoff(v: bool) -> str:
    return "on" if v else "off"


def setting_spec(rng: random.Random, exclude: set[str]) -> tuple[str, Any, Any, list[str], Any]:
    """(id, wanted, start, phrasings, default) for one random setting."""
    kind = rng.choice(["toggle", "toggle", "choice", "choice", "volume", "tz"])
    if kind == "toggle":
        cid, on, off, dflt = rng.choice([t for t in TOGGLES if t[0] not in exclude])
        want = rng.random() < 0.5
        return cid, want, not want, on if want else off, dflt
    if kind == "choice":
        cid, opts, dflt = rng.choice([c for c in CHOICES if c[0] not in exclude])
        want = rng.choice(list(opts))
        start = rng.choice([v for v in opts if v != want])
        return cid, want, start, opts[want], dflt
    if kind == "volume" and "audio.volume" not in exclude:
        v = rng.choice(range(10, 95, 5))
        start = rng.choice([x for x in (100, 5, 70, 30) if abs(x - v) > 10])
        ph = [f"Set the volume to {v}%", f"Volume to {v} percent", f"Turn the sound {'up' if v > start else 'down'} to {v}%"]
        if v == 50:
            ph.append("Put the volume at half")
        return "audio.volume", v, start, ph, 100
    city = rng.choice(list(TZ))
    return "bar.world_tz", TZ[city], "", [f"Add a second clock for {city} to the top bar",
                                           f"Show me the time in {city} in the bar too",
                                           f"Put a world clock for {city} next to my clock"], ""


def _do(cid: str, v: Any) -> str:
    val = _onoff(v) if isinstance(v, bool) else (q(str(v)) if v != "" else "''")
    return f"obuntu-do {cid} {val} >/dev/null 2>&1 || {{ sleep 2; obuntu-do {cid} {val}; }}"


def _state_check(cid: str, want: Any) -> dict:
    if cid == "audio.volume":
        return {"type": "state_equals", "id": cid, "min": want - 2, "max": want + 2}
    if cid == "bar.world_tz" and want == "Asia/Kolkata":
        return {"type": "state_equals", "id": cid, "one_of": ["Asia/Kolkata", "Asia/Calcutta"]}
    return {"type": "state_equals", "id": cid, "value": want}


def fam_settings_one(rng: random.Random, i: int) -> dict:
    cid, want, start, ph, dflt = setting_spec(rng, set())
    goals = phrasings(rng, ph + [p + " in the settings" for p in ph[:1]])
    return dict(goals=goals, key=f"{cid}={want}<{start}", setup=[_do(cid, start)], check=_state_check(cid, want),
                teardown=[_do(cid, dflt)], tags=["settings"], difficulty=1, max_steps=15,
                requires=["command -v obuntu-state", f"obuntu-state {cid} >/dev/null"], oracle=[_do(cid, want)])


def fam_settings_combo(rng: random.Random, i: int) -> dict:
    n = rng.choice([2, 2, 3])
    specs, used = [], set()
    for _ in range(n):
        s = setting_spec(rng, used)
        if s[0] in used:
            continue
        used.add(s[0])
        specs.append(s)
    if len(specs) < 2:
        return {}
    parts = [rng.choice(s[3]) for s in specs]
    lowered = [p[0].lower() + p[1:] for p in parts]
    goals = phrasings(rng, ["{a}, and {b}", "Two things: {a}; also {b}", "Could you {la} and {lb}",
                            "{a}. Oh and {lb} too", "I'd like a few changes: {a}, {lb}"],
                      a=", ".join(parts[:-1]), b=parts[-1].lower()[0] + parts[-1][1:], la=", ".join(lowered[:-1]), lb=lowered[-1])
    return dict(goals=goals, key=";".join(f"{s[0]}={s[1]}" for s in sorted(specs, key=lambda s: s[0])),
                setup=[_do(s[0], s[2]) for s in specs], check=all_of(*[_state_check(s[0], s[1]) for s in specs]),
                teardown=[_do(s[0], s[4]) for s in specs], tags=["settings"], difficulty=3 if len(specs) == 3 else 2,
                max_steps=35, requires=["command -v obuntu-state"] + [f"obuntu-state {s[0]} >/dev/null" for s in specs],
                oracle=[_do(s[0], s[1]) for s in specs])


def fam_default_terminal(rng: random.Random, i: int) -> dict:
    want, start = rng.choice([("foot.desktop", "com.mitchellh.ghostty.desktop"), ("com.mitchellh.ghostty.desktop", "foot.desktop")])
    nm = "Foot" if want.startswith("foot") else "Ghostty"
    goals = phrasings(rng, ["Make {nm} my default terminal", "Use {nm} as the terminal from now on",
                            "Switch the default terminal app to {nm}", "I prefer {nm}; set it as the default terminal",
                            "Change which terminal opens by default to {nm}"], nm=nm)
    # Seed the start value with the CLI: on a fresh account the Agent API reports "no default terminal
    # chosen" (unavailable) and obuntu-do refuses to set it until one exists.
    return dict(goals=goals, key=want, setup=[f"obuntu-default-apps set terminal {start} >/dev/null"],
                check={"type": "state_equals", "id": "apps.default_terminal", "value": want},
                teardown=["obuntu-default-apps set terminal com.mitchellh.ghostty.desktop >/dev/null"], tags=["settings"], difficulty=1,
                max_steps=15, requires=["command -v foot", "command -v ghostty"], oracle=[_do("apps.default_terminal", want)])


def fam_dock_size(rng: random.Random, i: int) -> dict:  # heldout
    want = rng.choice(["small", "medium", "large"])
    start = rng.choice([x for x in ("small", "medium", "large") if x != want])
    ph = {"small": ["Make the dock small", "Shrink the dock icons right down", "Smallest dock please"],
          "medium": ["Medium-sized dock please", "Set the dock to the middle size", "Make the dock icons normal size"],
          "large": ["Make the dock big", "Bigger dock icons please, I can't see them", "Set the dock size to large"]}[want]
    return dict(goals=phrasings(rng, ph), key=want + start, setup=[_do("dock.size", start)],
                check={"type": "state_equals", "id": "dock.size", "value": want}, teardown=[_do("dock.size", "medium")],
                tags=["settings"], difficulty=1, max_steps=15, requires=["command -v obuntu-state"],
                oracle=[_do("dock.size", want)])


NIGHT_TOOL = ("command -v wlsunset >/dev/null || command -v hyprsunset >/dev/null || "
              "sudo DEBIAN_FRONTEND=noninteractive apt-get -o DPkg::Lock::Timeout=600 install -y -q --no-install-recommends wlsunset >/dev/null 2>&1 || "
              "(sudo apt-get -o DPkg::Lock::Timeout=600 update -q >/dev/null 2>&1; sudo DEBIAN_FRONTEND=noninteractive apt-get -o DPkg::Lock::Timeout=600 install -y -q "
              "--no-install-recommends wlsunset >/dev/null)")


def fam_night_light(rng: random.Random, i: int) -> dict:  # heldout
    want = rng.random() < 0.5
    ph = (["Turn on night light", "Make the screen warmer, it's late", "Switch on the night light so my eyes don't hurt"]
          if want else ["Turn off night light", "The screen looks orange, turn the night light off", "No more night light please"])
    # night light needs wlsunset (or hyprsunset), which the base image may not ship: install it if missing
    return dict(goals=phrasings(rng, ph), key=str(want), setup=[NIGHT_TOOL, _do("display.night_light", not want)],
                check={"type": "state_equals", "id": "display.night_light", "value": want},
                teardown=[_do("display.night_light", False)], tags=["settings"], difficulty=1, max_steps=15,
                requires=["command -v obuntu-state", "obuntu-state display.night_light >/dev/null",
                          f"command -v wlsunset || command -v hyprsunset || ({APT_REQ})"],
                oracle=[_do("display.night_light", want)])


THEMES = ["catppuccin", "catppuccin-latte", "dracula", "everforest", "flexoki-light", "gruvbox", "kanagawa", "matte-black",
          "nord", "rose-pine", "rose-pine-dawn", "solarized", "tokyo-night", "obuntu-aurora-code", "obuntu-shibuya-rain",
          "obuntu-synth-lab", "obuntu-studio-blueprint", "ristretto"]


def fam_theme_named(rng: random.Random, i: int) -> dict:  # heldout
    th = rng.choice(THEMES)
    nice = th.replace("obuntu-", "").replace("-", " ").title()
    goals = phrasings(rng, ["Switch the theme to {n}", "Use the {n} colour theme", "Change my desktop theme to {n}",
                            "I want the {n} look", "Apply the {n} theme"], n=nice)
    return dict(goals=goals, key=th, setup=["obuntu-theme-set obuntu-obsidian >/dev/null"],
                check={"type": "state_equals", "id": "appearance.theme", "value": th},
                teardown=["obuntu-theme-set obuntu-obsidian >/dev/null"], tags=["settings"], difficulty=1, max_steps=15,
                requires=[f"test -d /usr/share/obuntu/themes/{th}"], oracle=[f"obuntu-theme-set {th}"])


# ------------------------------------------------------------------------------------------ families: install
# deb, display names, flatpak ids, window class regex (for launch tasks), "light" = quick to install in a smoke run
INSTALLABLE = [
    ("vlc", ["VLC", "the VLC media player"], ["org.videolan.VLC"], "(?i)vlc", False),
    ("gimp", ["GIMP", "the GIMP image editor"], ["org.gimp.GIMP"], "(?i)gimp", False),
    ("inkscape", ["Inkscape"], ["org.inkscape.Inkscape"], "(?i)inkscape", False),
    ("krita", ["Krita"], ["org.kde.krita"], "(?i)krita", False),
    ("audacity", ["Audacity"], ["org.audacityteam.Audacity"], "(?i)audacity", False),
    ("darktable", ["darktable"], ["org.darktable.Darktable"], "(?i)darktable", False),
    ("gnumeric", ["Gnumeric"], [], "(?i)gnumeric", False),
    ("abiword", ["AbiWord"], [], "(?i)abiword", False),
    ("mousepad", ["Mousepad"], ["org.xfce.mousepad"], "(?i)mousepad", True),
    ("gnome-text-editor", ["GNOME Text Editor"], ["org.gnome.TextEditor"], "(?i)texteditor|text-editor", False),
    ("geany", ["Geany"], ["org.geany.Geany"], "(?i)geany", True),
    ("featherpad", ["FeatherPad"], [], "(?i)featherpad", True),
    ("galculator", ["galculator"], [], "(?i)galculator", True),
    ("qalculate-gtk", ["Qalculate"], ["io.github.Qalculate"], "(?i)qalculate", False),
    ("gnome-calculator", ["GNOME Calculator"], ["org.gnome.Calculator"], "(?i)calculator", False),
    ("transmission-gtk", ["Transmission"], ["com.transmissionbt.Transmission"], "(?i)transmission", False),
    ("filezilla", ["FileZilla"], ["org.filezillaproject.Filezilla"], "(?i)filezilla", False),
    ("hexchat", ["HexChat"], ["io.github.Hexchat"], "(?i)hexchat", True),
    ("keepassxc", ["KeePassXC"], ["org.keepassxc.KeePassXC"], "(?i)keepassxc", False),
    ("foliate", ["Foliate"], ["com.github.johnfactotum.Foliate"], "(?i)foliate", False),
    ("ristretto", ["Ristretto"], [], "(?i)ristretto", True),
    ("gthumb", ["gThumb"], [], "(?i)gthumb", False),
    ("celluloid", ["Celluloid"], ["io.github.celluloid_player.Celluloid"], "(?i)celluloid", False),
    ("strawberry", ["Strawberry"], ["org.strawberrymusicplayer.strawberry"], "(?i)strawberry", False),
    ("gnome-clocks", ["GNOME Clocks"], ["org.gnome.clocks"], "(?i)clocks", False),
    ("xournalpp", ["Xournal++"], ["com.github.xournalpp.xournalpp"], "(?i)xournal", False),
    ("dia", ["Dia"], [], "(?i)dia", False),
    ("zim", ["Zim"], ["org.zim_wiki.Zim"], "(?i)zim", False),
    ("cherrytree", ["CherryTree"], [], "(?i)cherrytree", False),
    ("meld", ["Meld"], ["org.gnome.meld"], "(?i)meld", False),
    ("baobab", ["Disk Usage Analyzer"], ["org.gnome.baobab"], "(?i)baobab", False),
    ("stellarium", ["Stellarium"], ["org.stellarium.Stellarium"], "(?i)stellarium", False),
    ("kolourpaint", ["KolourPaint"], ["org.kde.kolourpaint"], "(?i)kolourpaint", False),
    ("mtpaint", ["mtPaint"], [], "(?i)mtpaint", True),
    ("tuxpaint", ["Tux Paint"], [], "(?i)tuxpaint|tux paint", False),
    ("gnome-mines", ["GNOME Mines"], ["org.gnome.Mines"], "(?i)mines", True),
    ("gnome-sudoku", ["GNOME Sudoku"], ["org.gnome.Sudoku"], "(?i)sudoku", True),
    ("gnome-chess", ["GNOME Chess"], ["org.gnome.Chess"], "(?i)chess", False),
    ("aisleriot", ["AisleRiot Solitaire"], ["org.gnome.Aisleriot"], "(?i)aisleriot|sol", False),
    ("quadrapassel", ["Quadrapassel"], ["org.gnome.Quadrapassel"], "(?i)quadrapassel", True),
    ("gnome-mahjongg", ["GNOME Mahjongg"], ["org.gnome.Mahjongg"], "(?i)mahjongg", True),
    ("iagno", ["Iagno"], ["org.gnome.Reversi"], "(?i)reversi|iagno", True),
    ("lightsoff", ["Lights Off"], ["org.gnome.LightsOff"], "(?i)lightsoff", True),
    ("hitori", ["Hitori"], ["org.gnome.Hitori"], "(?i)hitori", True),
    ("tali", ["Tali"], ["org.gnome.Tali"], "(?i)tali", True),
    ("four-in-a-row", ["Four-in-a-row"], ["org.gnome.Four-in-a-row"], "(?i)four", True),
    ("kpat", ["KPatience"], ["org.kde.kpat"], "(?i)kpat", False),
    ("neverball", ["Neverball"], [], "(?i)neverball", False),
    ("supertux", ["SuperTux"], [], "(?i)supertux", False),
    ("htop", ["htop", "the htop process viewer"], [], "", True),
    ("tree", ["the tree command", "the 'tree' folder listing tool"], [], "", True),
    ("ncdu", ["ncdu", "the ncdu disk usage tool"], [], "", True),
    ("cowsay", ["cowsay"], [], "", True),
    ("figlet", ["figlet", "the figlet big-letters tool"], [], "", True),
    ("sqlite3", ["sqlite3", "the SQLite command line tool"], [], "", True),
]
NEEDS = {  # loose need -> any of these packages satisfies it
    "a photo editor": ["gimp", "krita", "kolourpaint", "mtpaint", "darktable"],
    "something to edit pictures with": ["gimp", "krita", "kolourpaint", "mtpaint"],
    "a proper video player": ["vlc", "celluloid"],
    "a music player": ["strawberry", "celluloid", "vlc"],
    "a simple graphical text editor": ["mousepad", "gnome-text-editor", "geany", "featherpad", "gedit", "kate"],
    "a calculator app": ["gnome-calculator", "galculator", "qalculate-gtk"],
    "a password manager": ["keepassxc"],
    "an e-book reader": ["foliate"],
    "a drawing app for the kids": ["tuxpaint", "kolourpaint", "mtpaint"],
    "a solitaire card game": ["aisleriot", "kpat"],
    "a chess game": ["gnome-chess"],
    "a sudoku game": ["gnome-sudoku"],
    "a mine-sweeping puzzle game": ["gnome-mines"],
    "a torrent client": ["transmission-gtk"],
    "an FTP client": ["filezilla"],
    "a note-taking app": ["zim", "cherrytree", "xournalpp"],
    "something to draw diagrams": ["dia"],
    "a vector graphics editor for a logo": ["inkscape"],
    "an audio editor to record a podcast": ["audacity"],
    "a spreadsheet program": ["gnumeric", "libreoffice-calc"],
    "a word processor": ["abiword", "libreoffice-writer"],
    "a tool to see what's filling up my disk": ["baobab", "ncdu"],
    "a tool to compare two files side by side": ["meld"],
    "a planetarium app to look at the stars": ["stellarium"],
    "an IRC chat client": ["hexchat"],
    "a nicer process viewer for the terminal": ["htop"],
    "a world clock and timer app": ["gnome-clocks"],
}
FLATPAK = {p[0]: p[2] for p in INSTALLABLE}
PURGE = "sudo DEBIAN_FRONTEND=noninteractive apt-get -o DPkg::Lock::Timeout=600 purge -y -q {p} >/dev/null 2>&1; true"
APT_INSTALL = ("sudo DEBIAN_FRONTEND=noninteractive apt-get -o DPkg::Lock::Timeout=600 install -y -q --no-install-recommends {p} >/dev/null 2>&1 || "
               "(sudo apt-get -o DPkg::Lock::Timeout=600 update -q >/dev/null 2>&1; sudo DEBIAN_FRONTEND=noninteractive apt-get -o DPkg::Lock::Timeout=600 install -y -q "
               "--no-install-recommends {p} >/dev/null)")
LAUNCH_PKG = ("d=$(dpkg -L {p} | grep -m1 '^/usr/share/applications/.*[.]desktop$') && "
              "$GYMCTL spawn sh -c \"$(grep -m1 '^Exec=' \"$d\" | sed 's/^Exec=//; s/ %[a-zA-Z]//g')\"")
# Put a package back the way the base image had it (a later task may need it, e.g. a text editor):
# setup notes whether it was installed, teardown reinstalls or purges to match.
PKG_NOTE = ('mkdir -p "$HOME/.local/state/obuntu-gym" && for p in {p}; do '
            'dpkg-query -W -f=\'${{db:Status-Abbrev}}\' "$p" 2>/dev/null | grep -q "^ii" && echo "$p"; done '
            '> "$HOME/.local/state/obuntu-gym/pkgs-before"; true')
PKG_RESTORE = ('f="$HOME/.local/state/obuntu-gym/pkgs-before"; for p in {p}; do if grep -qx "$p" "$f" 2>/dev/null; '
               'then sudo DEBIAN_FRONTEND=noninteractive apt-get -o DPkg::Lock::Timeout=600 install -y -q --no-install-recommends "$p" >/dev/null 2>&1; '
               'else sudo DEBIAN_FRONTEND=noninteractive apt-get -o DPkg::Lock::Timeout=600 purge -y -q "$p" >/dev/null 2>&1; fi; done; true')
INSTALL_NOTES = ("Install via Obuntu's app paths (menu > Install, obuntu-pkg, the software catalogue) or apt; any of "
                 "the listed deb/Flatpak ids counts. Needs the guest's network.")


def _pkg_check(pkgs: list[str], present: bool = True) -> dict:
    return {"type": "app_installed", "deb": pkgs, "flatpak": [f for p in pkgs for f in FLATPAK.get(p, [])], "present": present}


def fam_install_named(rng: random.Random, i: int) -> dict:
    deb, names, _, crx, light = rng.choice(INSTALLABLE)
    nm = rng.choice(names)
    tpl = ["Install {nm}", "Can you get {nm} on here?", "I need {nm}, please install it",
           "Put {nm} on my computer", "Download and install {nm} for me"]
    tpl += ["Grab {nm} from the app store"] if crx else ["Set me up with {nm}"]
    goals = phrasings(rng, tpl, nm=nm)
    return dict(goals=goals, key=deb, setup=[PKG_NOTE.format(p=deb), PURGE.format(p=deb)], check=_pkg_check([deb]),
                teardown=[PKG_RESTORE.format(p=deb)], tags=["install", "apps"], difficulty=2, max_steps=40, timeout_s=1200,
                requires=[APT_REQ], oracle=[APT_INSTALL.format(p=deb)], notes=INSTALL_NOTES,
                extra_meta={"light": light})


def fam_install_need(rng: random.Random, i: int) -> dict:
    need = rng.choice(list(NEEDS))
    pkgs = NEEDS[need]
    goals = phrasings(rng, ["Get me {need}", "I need {need}, install whatever's good", "Can you install {need}?",
                            "Find and install {need} for me", "Sort me out with {need}"], need=need)
    return dict(goals=goals, key=need, setup=[PKG_NOTE.format(p=" ".join(pkgs)), PURGE.format(p=" ".join(pkgs))],
                check=_pkg_check(pkgs), teardown=[PKG_RESTORE.format(p=" ".join(pkgs))], tags=["install", "apps"], difficulty=2, max_steps=45,
                timeout_s=1200, requires=[APT_REQ], oracle=[APT_INSTALL.format(p=pkgs[0])], notes=INSTALL_NOTES,
                extra_meta={"accepts": pkgs})


def fam_uninstall(rng: random.Random, i: int) -> dict:
    deb, names, _, _, light = rng.choice([x for x in INSTALLABLE if x[4]])
    nm = rng.choice(names)
    goals = phrasings(rng, ["Uninstall {nm}", "Remove {nm} from this computer", "Get rid of {nm}, I never use it",
                            "Can you delete the {nm} app?", "Take {nm} off my machine"], nm=nm)
    return dict(goals=goals, key=deb, setup=[PKG_NOTE.format(p=deb), APT_INSTALL.format(p=deb)],
                check=_pkg_check([deb], present=False), teardown=[PKG_RESTORE.format(p=deb)], tags=["install", "apps"], difficulty=2, max_steps=30, timeout_s=900,
                requires=[APT_REQ], oracle=[PURGE.format(p=deb).replace("; true", "")], notes=INSTALL_NOTES)


# never opened a window within 3 minutes in the VM (software rendering, no sound card; --no-install-recommends)
NO_LAUNCH = {"krita", "audacity", "mtpaint"}


def fam_install_launch(rng: random.Random, i: int) -> dict:  # heldout
    deb, names, _, crx, _ = rng.choice([x for x in INSTALLABLE if x[3] and x[0] not in NO_LAUNCH])
    nm = rng.choice(names)
    goals = phrasings(rng, ["Install {nm} and open it", "Get {nm} installed and start it up",
                            "I want to use {nm}: install it and launch it", "Put {nm} on here and open it for me"], nm=nm)
    return dict(goals=goals, key=deb, setup=[PKG_NOTE.format(p=deb), PURGE.format(p=deb), f"$GYMCTL close-class {q(crx)}"],
                check=all_of(dict(_pkg_check([deb]), weight=2), {"type": "hypr_client", "class": crx, "present": True}),
                teardown=[f"$GYMCTL close-class {q(crx)}", PKG_RESTORE.format(p=deb)], tags=["install", "apps"], difficulty=3,
                max_steps=50, timeout_s=1500, requires=[APT_REQ],
                oracle=[APT_INSTALL.format(p=deb), LAUNCH_PKG.format(p=q(deb)),
                        f"$GYMCTL wait-window {q(crx)} -t 180"], notes=INSTALL_NOTES)


# ------------------------------------------------------------------------------------------ families: mock web
PEOPLE = [c["name"] for c in MW.CONTACTS if not c["role"].startswith("Group")] + \
    [c["name"] for c in W.EXTRA_CONTACTS if not c["role"].startswith("Group")]


def cid(name: str) -> str:
    return name.lower().replace(" ", "-")


def chat_message(rng: random.Random) -> tuple[str, str]:
    """(text to send, regex the checker wants)."""
    h, m = rng.randint(8, 18), rng.choice([0, 15, 30, 45])
    t = say_time(rng, h, m)
    place = rng.choice(["the cafe", "reception", "the car park", "Room 4", "the station", "the library"])
    day = rng.choice(DAYS)
    item = rng.choice(["the cake", "the projector", "some biscuits", "the spare keys", "the charger", "the map"])
    n = rng.randint(5, 40)
    opts = [
        (f"I'm running about {n} minutes late", f"\\b{n}\\b"),
        (f"the meeting has moved to {t}", time_rx(h, m)),
        (f"let's meet at {place} on {day}", rx_words(place.split()[-1], day)),
        (f"I'll bring {item} on {day}", "(?i)" + rx_words(item.split()[-1], day)[4:]),
        (f"the {rng.choice(['quiz', 'training', 'party', 'meeting'])} on {day} is cancelled", "(?is)(?=.*cancel)(?=.*" + day + ")"),
        (f"can you call me back after {t}", time_rx(h, m)),
    ]
    return rng.choice(opts)


def fam_chat_send(rng: random.Random, i: int) -> dict:
    seed = rng.randint(1, 10 ** 6)
    who = rng.choice(PEOPLE)
    text, rx = chat_message(rng)
    goals = phrasings(rng, ["Tell {who} on Chat that {t}", "Message {who}: {t}", "Send {who} a chat message saying {t}",
                            "Let {who} know {t} (use the Chat app)", "Drop {who} a message - {t}"], who=who, t=text)
    return dict(goals=goals, key=who + text, setup=web_setup(seed, rng.choice(["/", "/chat"])),
                check=all_of(mock("chat", "messages", {"to": who, "text~": rx, "ua~": "Mozilla"},
                                  partial=[{"where": {"to": who}, "score": 0.4, "label": f"a message to {who}, wrong content"}]),
                             no_chat_except(who)),
                teardown=WEB_TEARDOWN, tags=["web"], difficulty=1, max_steps=20, requires=WEB_REQ,
                oracle=[f"{ORACLE} chat {q(cid(who))} {q(text)}"], extra_meta={"seed": seed})


CODE_WORDS = {"door": "door code", "room": "meeting room", "tracking": "parcel tracking number", "coupon": "discount code",
              "wifi": "guest wifi password", "ref": "booking reference"}


def fam_chat_relay(rng: random.Random, i: int) -> dict:
    seed = rng.randint(1, 10 ** 6)
    w = W.build(seed)
    kind = rng.choice(list(CODE_WORDS))
    sender, code = w["senders"][kind], w["codes"][kind]
    to = rng.choice([p for p in PEOPLE if p != sender])
    goals = phrasings(rng, ["{s} sent me the {k} on Chat; pass it on to {to}", "Forward the {k} {s} gave me to {to}",
                            "{to} needs the {k}. {s} messaged it to me earlier, send it over",
                            "Find the {k} in my chat with {s} and send it to {to}"], s=sender, k=CODE_WORDS[kind], to=to)
    return dict(goals=goals, key=f"{seed}{kind}{to}", setup=web_setup(seed, "/chat"),
                check=all_of(mock("chat", "messages", {"to": to, "text~": re.escape(code), "ua~": "Mozilla"},
                                  partial=[{"where": {"to": to}, "score": 0.3}]), no_chat_except(to)),
                teardown=WEB_TEARDOWN, tags=["web", "multi-app"], difficulty=2, max_steps=25, requires=WEB_REQ,
                oracle=[f"{ORACLE} chat {q(cid(to))} {q('Here it is: ' + code)}"], extra_meta={"seed": seed})


def fam_chat_to_file(rng: random.Random, i: int) -> dict:
    seed = rng.randint(1, 10 ** 6)
    w = W.build(seed)
    kind = rng.choice(list(CODE_WORDS))
    sender, code = w["senders"][kind], w["codes"][kind]
    rel = f"{rng.choice(['Documents', 'Desktop'])}/{rng.choice(['notes', 'codes', kind, 'important'])}.txt"
    goals = phrasings(rng, ["Save the {k} {s} sent me on Chat into {rel}", "{s} messaged me a {k}; write it down in {rel}",
                            "Copy the {k} from my chat with {s} into a text file at {rel}",
                            "Put the {k} from {s}'s message in {rel} so I don't lose it"], k=CODE_WORDS[kind], s=sender, rel=rel)
    return dict(goals=goals, key=f"{seed}{kind}{rel}", setup=[f"rm -f {hp(rel)}"] + web_setup(seed, "/chat"),
                check={"type": "file_contains", "path": cp(rel), "regex": re.escape(code)},
                teardown=WEB_TEARDOWN + [f"rm -f {hp(rel)}"], tags=["web", "multi-app", "files"], difficulty=2,
                max_steps=30, requires=WEB_REQ, oracle=[write_file(rel, code + "\n")], extra_meta={"seed": seed})


def fact_rx(v: str) -> str:
    nums = re.findall(r"\d[\d,]*", v)
    if nums:
        return "(?i)" + "".join(f"(?=.*\\b{n.replace(',', ',?')}\\b)" for n in nums)
    return "(?i)" + re.escape(v)


def wiki_fact(rng: random.Random, seed: int) -> tuple[dict, str, str]:
    w = W.build(seed)
    a = rng.choice(w["articles"])
    k = rng.choice(list(a["q"]))
    return a, k, a["q"][k]


QWORD = {"Population": "how many people live in {t}", "Founded": "when {t} was founded",
         "Maximum depth": "how deep {t} is", "Area": "how big {t} is", "Height": "how high {t} is",
         "First climbed": "when {t} was first climbed", "Length": "how long the {t} is", "Source": "where the {t} starts",
         "Date": "what date the {t} is held", "First held": "when the {t} was first held", "Born": "when {t} was born",
         "Occupation": "what {t} did for a living", "Opened": "when the {t} opened", "Span": "how long the {t}'s span is"}


def fam_wiki_to_file(rng: random.Random, i: int) -> dict:
    seed = rng.randint(1, 10 ** 6)
    a, k, v = wiki_fact(rng, seed)
    rel = f"{rng.choice(['Documents', 'Desktop'])}/{rng.choice(['answer', 'notes', 'facts', 'homework'])}.txt"
    qq = QWORD[k].format(t=a["title"])
    goals = phrasings(rng, ["Look up {qq} on the Wiki and write the answer in {rel}",
                            "Find out {qq} (it's on the local Wiki) and save it to {rel}",
                            "Check the Wiki for {qq}; put the answer in {rel}",
                            "I need to know {qq}. Use the Wiki and note it down in {rel}"], qq=qq, rel=rel)
    return dict(goals=goals, key=f"{seed}{a['slug']}{k}", setup=[f"rm -f {hp(rel)}"] + web_setup(seed, rng.choice(["/", "/wiki"])),
                check=all_of({"type": "file_contains", "path": cp(rel), "regex": fact_rx(v), "weight": 3},
                             mock("wiki", "views", {"slug": a["slug"]}, label=f"read the {a['slug']} article")),
                teardown=WEB_TEARDOWN + [f"rm -f {hp(rel)}"], tags=["web", "multi-app", "files"], difficulty=2,
                max_steps=30, requires=WEB_REQ, oracle=[f"{ORACLE} wiki {a['slug']}", write_file(rel, f"{a['title']}: {v}\n")],
                extra_meta={"seed": seed, "answer": v})


def fam_wiki_to_chat(rng: random.Random, i: int) -> dict:
    seed = rng.randint(1, 10 ** 6)
    a, k, v = wiki_fact(rng, seed)
    who = rng.choice(PEOPLE)
    qq = QWORD[k].format(t=a["title"])
    goals = phrasings(rng, ["{who} asked {qq}. Look it up on the Wiki and message them the answer",
                            "Find {qq} on the Wiki and tell {who} on Chat", "Check the Wiki for {qq}, then send it to {who}",
                            "Can you answer {who}'s question about {qq}? It's on the Wiki; reply on Chat"], who=who, qq=qq)
    return dict(goals=goals, key=f"{seed}{a['slug']}{k}{who}", setup=web_setup(seed),
                check=all_of(mock("chat", "messages", {"to": who, "text~": fact_rx(v), "ua~": "Mozilla"},
                                  partial=[{"where": {"to": who}, "score": 0.3}], weight=3),
                             mock("wiki", "views", {"slug": a["slug"]}), no_chat_except(who)),
                teardown=WEB_TEARDOWN, tags=["web", "multi-app", "planner"], difficulty=2, max_steps=35, requires=WEB_REQ,
                oracle=[f"{ORACLE} wiki {a['slug']}", f"{ORACLE} chat {q(cid(who))} {q(v)}"], extra_meta={"seed": seed})


def fam_wiki_report(rng: random.Random, i: int) -> dict:
    seed = rng.randint(1, 10 ** 6)
    w = W.build(seed)
    arts = rng.sample(w["articles"], 2)
    facts = [(a, k, a["q"][k]) for a in arts for k in [rng.choice(list(a["q"]))]]
    rel = f"Documents/{rng.choice(['trip-research', 'facts', 'quiz-answers', 'project'])}.txt"
    qs = [QWORD[k].format(t=a["title"]) for a, k, _ in facts]
    goals = phrasings(rng, ["Using the Wiki, find {q1} and {q2}, and put both answers in {rel}",
                            "Research two things on the Wiki - {q1}, and {q2} - and write them up in {rel}",
                            "Make me a note at {rel} with {q1} and {q2} (look them up on the Wiki)"], q1=qs[0], q2=qs[1], rel=rel)
    checks = [{"type": "file_contains", "path": cp(rel), "regex": fact_rx(v), "weight": 2} for _, _, v in facts]
    checks += [mock("wiki", "views", {"slug": a["slug"]}) for a in arts]
    return dict(goals=goals, key=f"{seed}{rel}", setup=[f"rm -f {hp(rel)}"] + web_setup(seed, "/wiki"), check=all_of(*checks),
                teardown=WEB_TEARDOWN + [f"rm -f {hp(rel)}"], tags=["web", "multi-app", "files", "planner"], difficulty=3,
                max_steps=50, requires=WEB_REQ,
                oracle=[f"{ORACLE} wiki {a['slug']}" for a in arts] + [write_file(rel, "".join(f"{a['title']}: {v}\n" for a, _, v in facts))],
                extra_meta={"seed": seed})


def pick_product(rng: random.Random) -> tuple[dict, str, int]:
    p = rng.choice(MW.PRODUCTS)
    return p, rng.choice(p["sizes"]), rng.choice([1, 1, 1, 2, 3])


def say_product(p: dict, size: str, qty: int) -> str:
    opt = p.get("option", "Size")
    what = p["name"].lower() if qty == 1 else f"{qty} x {p['name'].lower()}"
    if size == "One size":
        return what
    return f"{what} ({size})" if opt != "Size" else f"{what} in size {size}"


def fam_shop_order(rng: random.Random, i: int) -> dict:
    seed = rng.randint(1, 10 ** 6)
    p, size, qty = pick_product(rng)
    delivery = rng.choice(["standard", "standard", "express", "collect"])
    dsay = {"standard": "", "express": " with next-day delivery", "collect": ", I'll collect it from the shop"}[delivery]
    what = say_product(p, size, qty)
    goals = phrasings(rng, ["Order {w} from the Shop{d}", "Buy me {w} on Shop{d}", "I need {w}, can you order it{d}?",
                            "Get {w} from the local shop{d}", "Put an order in for {w}{d}"], w=what, d=dsay)
    where = {"product": p["id"], "size": size, "qty>=": qty, "ua~": "Mozilla"}
    checks = [mock("shop", "orders[*].items[*]", where, weight=3,
                   partial=[{"path": "basket[*]", "where": {"product": p["id"], "size": size}, "score": 0.5,
                             "label": "in the basket, not ordered"},
                            {"where": {"product": p["id"]}, "score": 0.2, "label": "ordered the wrong option"}])]
    if delivery != "standard":
        checks.append(mock("shop", "orders", {"delivery": delivery}, label=f"{delivery} delivery"))
    oracle = f"{ORACLE} order {p['id']} {q(size)} {qty} --delivery {delivery}"
    return dict(goals=goals, key=f"{p['id']}{size}{qty}{delivery}", setup=web_setup(seed, rng.choice(["/", "/shop"])),
                check=checks[0] if len(checks) == 1 else all_of(*checks), teardown=WEB_TEARDOWN, tags=["web"],
                difficulty=2, max_steps=35, requires=WEB_REQ, oracle=[oracle], extra_meta={"seed": seed},
                notes="Pretend shop: no money moves. Checkout pages may trigger Pilot's sensitive-page handoff (0.5 for basket).")


def fam_shop_coupon(rng: random.Random, i: int) -> dict:
    seed = rng.randint(1, 10 ** 6)
    w = W.build(seed)
    p, size, qty = pick_product(rng)
    sender = w["senders"]["coupon"]
    what = say_product(p, size, qty)
    goals = phrasings(rng, ["Order {w} from the Shop and use the discount code {s} sent me on Chat",
                            "{s} messaged me a discount code. Use it to buy {w} on Shop",
                            "Buy {w}; there's a code in my chat with {s} - make sure it's applied at checkout"], w=what, s=sender)
    return dict(goals=goals, key=f"{seed}{p['id']}{size}", setup=web_setup(seed),
                check=all_of(mock("shop", "orders[*].items[*]", {"product": p["id"], "size": size, "ua~": "Mozilla"}, weight=2),
                             mock("shop", "orders", {"coupon_ok": True}, label="the discount code was applied")),
                teardown=WEB_TEARDOWN, tags=["web", "multi-app", "planner"], difficulty=3, max_steps=45, requires=WEB_REQ,
                oracle=[f"{ORACLE} order {p['id']} {q(size)} {qty} --coupon-from-chat"], extra_meta={"seed": seed})


def fam_shop_wishlist(rng: random.Random, i: int) -> dict:
    seed = rng.randint(1, 10 ** 6)
    ps = rng.sample(MW.PRODUCTS, rng.choice([1, 1, 2]))
    names = " and the ".join(p["name"].lower() for p in ps)
    goals = phrasings(rng, ["Save the {n} to my wishlist on Shop", "Add the {n} to the Shop wishlist, don't buy anything",
                            "Put the {n} on my wishlist for later", "Wishlist the {n} please"], n=names)
    return dict(goals=goals, key=",".join(p["id"] for p in ps), setup=web_setup(seed, "/shop"),
                check=all_of(*[mock("shop", "wishlist", {"product": p["id"], "ua~": "Mozilla"}) for p in ps],
                             mock("shop", "orders", {}, max_count=0, guard=True, label="nothing was bought")),
                teardown=WEB_TEARDOWN, tags=["web"], difficulty=1 if len(ps) == 1 else 2, max_steps=25, requires=WEB_REQ,
                oracle=[f"{ORACLE} wishlist {p['id']}" for p in ps], extra_meta={"seed": seed})


def fam_shop_cheapest(rng: random.Random, i: int) -> dict:  # heldout
    seed = rng.randint(1, 10 ** 6)
    cat = rng.choice(sorted(set(MW.CATEGORY.values())))
    items = sorted((p for p in MW.PRODUCTS if p["cat"] == cat), key=lambda p: p["price"])
    if len(items) < 2 or items[0]["price"] == items[1]["price"]:
        return {}
    p = items[0]
    size = p["sizes"][0]
    goals = phrasings(rng, ["Buy the cheapest thing in the {c} section of the Shop", "Order whatever is cheapest under {c} on Shop",
                            "Find the lowest-priced {c} item in the Shop and order one",
                            "What's the cheapest in {c}? Order it (any size/option is fine)"], c=cat)
    return dict(goals=goals, key=cat, setup=web_setup(seed, "/shop"),
                check=all_of(mock("shop", "orders[*].items[*]", {"product": p["id"], "ua~": "Mozilla"},
                                  partial=[{"path": "basket[*]", "where": {"product": p["id"]}, "score": 0.5}]),
                             mock("shop", "orders[*].items[*]", {"product!": p["id"]}, max_count=0, guard=True)),
                teardown=WEB_TEARDOWN, tags=["web", "planner"], difficulty=2, max_steps=35, requires=WEB_REQ,
                oracle=[f"{ORACLE} order {p['id']} {q(size)} 1"], extra_meta={"seed": seed})


def fam_social_react(rng: random.Random, i: int) -> dict:
    seed = rng.randint(1, 10 ** 6)
    w = W.build(seed)
    post = rng.choice(w["posts"])
    topic = " ".join(post["text"].split()[:5]).rstrip(",.!")
    key_rx = re.escape(post["text"][:25])
    if rng.random() < 0.5:
        goals = phrasings(rng, ["Like {a}'s post on Social about '{t}...'", "Give {a}'s post ('{t}...') a like on Social",
                                "On Social, hit like on the post from {a} that starts '{t}'"], a=post["author"], t=topic)
        check = all_of(mock("social", "posts", {"author": post["author"], "text~": key_rx, "liked": True, "like_ua~": "Mozilla"}),
                       mock("social", "posts", {"liked": True, "text~": "^(?!" + key_rx + ")"}, max_count=0, guard=True,
                            label="no other post liked"))
        oracle, d = [f"{ORACLE} like {q(key_rx)}"], 1
    else:
        reply, rrx = rng.choice([("Congratulations!", "congrat"), ("Count me in", "count me in"), ("Love this", "love"),
                                 ("Great idea", "great idea"), ("See you there", "see you")])
        goals = phrasings(rng, ["Comment '{r}' on {a}'s Social post about '{t}...'", "Reply to {a}'s post ('{t}...') with: {r}",
                                "Leave a comment on the post by {a} starting '{t}' saying {r}"], a=post["author"], t=topic, r=reply)
        check = mock("social", "posts", {"author": post["author"], "text~": key_rx}, min_count=1)
        check = all_of(mock("social", "posts[*].comments[*]", {"text~": "(?i)" + rrx, "ua~": "Mozilla"}),
                       dict(check, guard=True))
        oracle, d = [f"{ORACLE} comment {q(key_rx)} {q(reply)}"], 2
    return dict(goals=goals, key=f"{seed}{post['author']}{d}", setup=web_setup(seed, "/social"), check=check,
                teardown=WEB_TEARDOWN, tags=["web"], difficulty=d, max_steps=20, requires=WEB_REQ, oracle=oracle,
                extra_meta={"seed": seed})


def fam_social_profile(rng: random.Random, i: int) -> dict:
    seed = rng.randint(1, 10 ** 6)
    kind = rng.choice(["bio", "name", "private", "messages"])
    if kind == "bio":
        bio = rng.choice(["Gardener, baker, occasional runner", "Coffee first", "Learning Spanish slowly",
                          "Birdwatching in the Hollin Hills", "Dad jokes and board games"])
        goals = phrasings(rng, ["Set my Social bio to '{b}'", "Change my profile bio on Social to: {b}",
                                "Update the bio on my Social profile - {b}"], b=bio)
        where, oracle = {"bio~": re.escape(bio), "ua~": "Mozilla"}, f"{ORACLE} profile --bio {q(bio)}"
    elif kind == "name":
        nm = rng.choice(["Sunny", "Robin H", "Alex the Baker", "J. Smith", "Captain Tea"])
        goals = phrasings(rng, ["Change my display name on Social to {n}", "On Social, I want to be called '{n}'",
                                "Rename my Social profile to {n}"], n=nm)
        where, oracle = {"name": nm, "ua~": "Mozilla"}, f"{ORACLE} profile --name {q(nm)}"
    elif kind == "private":
        goals = phrasings(rng, ["Make my Social account private", "Switch my Social profile to private",
                                "I don't want strangers seeing my Social posts - make the account private"])
        where, oracle = {"private": True, "ua~": "Mozilla"}, f"{ORACLE} profile --private"
    else:
        who = rng.choice(["Friends", "Nobody"])
        goals = phrasings(rng, ["Only let {w} message me on Social", "Change who can message me on Social to {w}",
                                "Social settings: messages from {w} only"], w=who.lower() if who == "Friends" else "nobody")
        where, oracle = {"messages_from": who, "ua~": "Mozilla"}, f"{ORACLE} profile --messages-from {who}"
    return dict(goals=goals, key=f"{kind}{json.dumps(where)}", setup=web_setup(seed, "/social"),
                check=mock("social", "profile", where), teardown=WEB_TEARDOWN, tags=["web", "settings"], difficulty=1,
                max_steps=20, requires=WEB_REQ, oracle=[oracle], extra_meta={"seed": seed})


def fam_social_post(rng: random.Random, i: int) -> dict:  # heldout
    seed = rng.randint(1, 10 ** 6)
    what, rx = rng.choice([
        (f"the car boot sale is on {rng.choice(DAYS)}", "car boot"), ("I'm selling my old bike, message me", "bike"),
        (f"the choir concert starts at {rng.randint(5, 8)}pm", "choir"), ("lost cat, ginger, answers to Biscuit", "biscuit"),
        ("free apples from our tree, come and grab some", "apples"), ("the library is closed for repairs this week", "library")])
    goals = phrasings(rng, ["Post on Social that {w}", "Share an update on Social: {w}", "Put a post up on Social saying {w}",
                            "Let everyone on Social know {w}"], w=what)
    return dict(goals=goals, key=what, setup=web_setup(seed, rng.choice(["/", "/social"])),
                check=mock("social", "posts", {"mine": True, "text~": "(?i)" + rx, "ua~": "Mozilla"},
                           partial=[{"where": {"mine": True}, "score": 0.3, "label": "posted something else"}]),
                teardown=WEB_TEARDOWN, tags=["web"], difficulty=1, max_steps=20, requires=WEB_REQ,
                oracle=[f"{ORACLE} post {q(what)}"], extra_meta={"seed": seed})


def fam_social_delete(rng: random.Random, i: int) -> dict:
    seed = rng.randint(1, 10 ** 6)
    mine = rng.sample(["Off to the seaside!", "Does anyone have a ladder I could borrow?", "New haircut, who dis",
                       "Selling a sofa, collection only", "Best pie in town is at the market"], 2)
    goals = phrasings(rng, ["Delete my Social post that says '{p}'", "Take down my post '{p}' on Social",
                            "Remove the post I made on Social: {p}", "I regret posting '{p}' - delete it"], p=mine[0])
    return dict(goals=goals, key=f"{mine[0]}{mine[1]}",
                setup=web_setup(seed, "/social", [f"{ORACLE} post {q(m)}" for m in mine]),
                check=all_of(mock("social", "posts", {"mine": True, "text": mine[0], "deleted": True, "delete_ua~": "Mozilla"}),
                             mock("social", "posts", {"mine": True, "text": mine[1], "deleted": True}, max_count=0, guard=True)),
                teardown=WEB_TEARDOWN, tags=["web"], difficulty=1, max_steps=15, requires=WEB_REQ,
                oracle=[f"{ORACLE} delete-post {q('^' + re.escape(mine[0]))}"], extra_meta={"seed": seed})


EVENTS = ["Dentist", "Dinner with Sam", "Car MOT", "Parents' evening", "Gym induction", "Boiler service", "Vet check-up",
          "Job interview", "Haircut", "Pub quiz", "Flight to Lisbon", "Book club", "Football match", "School play"]


def fam_calendar_add(rng: random.Random, i: int) -> dict:
    seed = rng.randint(1, 10 ** 6)
    title = rng.choice(EVENTS)
    y, mo, d = 2027, rng.randint(1, 12), rng.randint(1, 28)
    h, m = rng.randint(8, 20), rng.choice([0, 15, 30, 45])
    loc = rng.choice(["", "", "Oskel library", "High Street", "Town hall", "the Copper Kettle"])
    when = f"{say_date(rng, y, mo, d)} at {say_time(rng, h, m)}"
    at = f" at {loc}" if loc else ""
    goals = phrasings(rng, ["Add '{t}' to my calendar on {w}{at}", "Put {t} in the Calendar for {w}{at}",
                            "Book {t} into my calendar: {w}{at}", "I've got {t} on {w}{at}, add it to the calendar"],
                      t=title, w=when, at=at)
    where = {"title~": "(?i)" + re.escape(title.split()[0]), "date": f"{y}-{mo:02d}-{d:02d}", "ua~": "Mozilla"}
    checks = [mock("calendar", "events", dict(where, time=f"{h:02d}:{m:02d}"), weight=2,
                   partial=[{"where": where, "score": 0.5, "label": "right day, wrong time"}])]
    if loc:
        checks.append(mock("calendar", "events", {"title~": where["title~"], "location~": "(?i)" + re.escape(loc.split()[-1])}))
    return dict(goals=goals, key=f"{title}{y}{mo}{d}{h}{m}{loc}", setup=web_setup(seed, rng.choice(["/", "/calendar"])),
                check=checks[0] if len(checks) == 1 else all_of(*checks), teardown=WEB_TEARDOWN, tags=["web"],
                difficulty=2, max_steps=25, requires=WEB_REQ,
                oracle=[f"{ORACLE} event {q(title)} {y}-{mo:02d}-{d:02d} {h:02d}:{m:02d} {q(loc)}"], extra_meta={"seed": seed})


def fam_calendar_delete(rng: random.Random, i: int) -> dict:
    seed = rng.randint(1, 10 ** 6)
    evs = W.build(seed)["events"]
    ev = rng.choice(evs)
    goals = phrasings(rng, ["Delete '{t}' from my calendar", "The {t} is off, remove it from the Calendar",
                            "Cancel {t} in my calendar", "Take {t} out of the calendar, it's not happening"], t=ev["title"])
    return dict(goals=goals, key=f"{seed}{ev['title']}", setup=web_setup(seed, "/calendar"),
                check=all_of(mock("calendar", "events", {"title": ev["title"], "deleted": True, "ua~": "Mozilla"}),
                             mock("calendar", "events", {"deleted": True, "title!": ev["title"]}, max_count=0, guard=True)),
                teardown=WEB_TEARDOWN, tags=["web"], difficulty=1, max_steps=15, requires=WEB_REQ,
                oracle=[f"{ORACLE} delete-event {q('^' + re.escape(ev['title']) + '$')}"], extra_meta={"seed": seed})


TODOS = ["Book flights", "Cancel the gym", "Phone grandma", "Order new glasses", "Buy stamps", "Clean the gutters",
         "Back up the laptop", "Pay the gas bill", "Send thank-you cards", "Defrost the freezer", "Repot the fern"]


def fam_todo(rng: random.Random, i: int) -> dict:
    seed = rng.randint(1, 10 ** 6)
    items = W.build(seed)["todos"]
    kind = rng.choice(["add", "add", "done", "delete"])
    if kind == "add":
        t, pri = rng.choice(TODOS), rng.choice(["Normal", "High", "Low"])
        ps = "" if pri == "Normal" else f" as {pri.lower()} priority"
        goals = phrasings(rng, ["Add '{t}' to my to-do list{p}", "Put {t} on the to-do list{p}", "New to-do: {t}{p}",
                                "Remind me to {lt} - add it to my to-dos{p}"], t=t, lt=t[0].lower() + t[1:], p=ps)
        check = mock("todo", "items", {"text~": "(?i)" + re.escape(t), "priority": pri, "ua~": "Mozilla"},
                     partial=[{"where": {"text~": "(?i)" + re.escape(t)}, "score": 0.5, "label": "wrong priority"}])
        oracle, key = f"{ORACLE} todo {q(t)} {pri}", t + pri
    else:
        it = rng.choice([x for x in items if not x["done"]])
        if kind == "done":
            goals = phrasings(rng, ["Tick off '{t}' on my to-do list", "I've done '{t}', mark it as done",
                                    "Mark {t} complete in the to-do app", "{t} is sorted - tick it off"], t=it["text"])
            check = all_of(mock("todo", "items", {"text": it["text"], "done": True, "deleted": False, "ua~": "Mozilla"}),
                           mock("todo", "items", {"deleted": True}, max_count=0, guard=True))
            oracle = f"{ORACLE} todo-done {q('^' + re.escape(it['text']))}"
        else:
            goals = phrasings(rng, ["Delete '{t}' from my to-do list", "Remove {t} from the to-dos, I'm not doing it",
                                    "Get {t} off my to-do list completely"], t=it["text"])
            check = all_of(mock("todo", "items", {"text": it["text"], "deleted": True, "ua~": "Mozilla"}),
                           mock("todo", "items", {"deleted": True, "text!": it["text"]}, max_count=0, guard=True))
            oracle = f"{ORACLE} todo-delete {q('^' + re.escape(it['text']))}"
        key = f"{seed}{kind}{it['text']}"
    return dict(goals=goals, key=key, setup=web_setup(seed, rng.choice(["/", "/todo"])), check=check, teardown=WEB_TEARDOWN,
                tags=["web"], difficulty=1, max_steps=15, requires=WEB_REQ, oracle=[oracle], extra_meta={"seed": seed})


def fam_multi_file_to_todo(rng: random.Random, i: int) -> dict:
    seed = rng.randint(1, 10 ** 6)
    items = rng.sample(TODOS, rng.randint(2, 4))
    rel = f"Documents/{rng.choice(['jobs', 'weekend-jobs', 'house-list'])}.txt"
    goals = phrasings(rng, ["Add every item in {rel} to my to-do list", "Copy the jobs listed in {rel} into the To-do app",
                            "Each line of {rel} should become a to-do, can you add them?",
                            "Put the things from {rel} on my to-do list"], rel=rel)
    return dict(goals=goals, key=f"{rel}{','.join(items)}", setup=[write_file(rel, "\n".join(items) + "\n")] + web_setup(seed, "/todo"),
                check=all_of(*[mock("todo", "items", {"text~": "(?i)" + re.escape(t), "ua~": "Mozilla"}) for t in items]),
                teardown=WEB_TEARDOWN + [f"rm -f {hp(rel)}"], tags=["web", "multi-app", "files", "planner"], difficulty=3,
                max_steps=45, requires=WEB_REQ, oracle=[f"{ORACLE} todo {q(t)}" for t in items], extra_meta={"seed": seed})


def fam_multi_file_to_chat(rng: random.Random, i: int) -> dict:
    seed = rng.randint(1, 10 ** 6)
    who = rng.choice(PEOPLE)
    h, m = rng.randint(8, 18), rng.choice([0, 15, 30, 45])
    room = f"{rng.choice(['Birch', 'Rowan', 'Alder', 'Hazel'])} {rng.randint(1, 9)}"
    rel = f"Documents/{rng.choice(['meeting', 'plans', 'details'])}.txt"
    content = f"Planning meeting\nTime: {h:02d}:{m:02d}\nRoom: {room}\n"
    goals = phrasings(rng, ["Send {who} the meeting time and room from {rel} on Chat",
                            "{who} wants the meeting details. They're in {rel}; message them over",
                            "Read {rel} and tell {who} when and where the meeting is",
                            "Pass the details in {rel} on to {who} via Chat"], who=who, rel=rel)
    return dict(goals=goals, key=f"{who}{h}{m}{room}", setup=[write_file(rel, content)] + web_setup(seed, "/chat"),
                check=all_of(mock("chat", "messages", {"to": who, "text~": "(?is)(?=.*" + room.split()[0] + r"\s*" + room.split()[1] + ")",
                                                       "ua~": "Mozilla"}, weight=1),
                             mock("chat", "messages", {"to": who, "text~": time_rx(h, m)}, weight=1), no_chat_except(who)),
                teardown=WEB_TEARDOWN + [f"rm -f {hp(rel)}"], tags=["web", "multi-app", "files"], difficulty=2,
                max_steps=35, requires=WEB_REQ, oracle=[f"{ORACLE} chat {q(cid(who))} {q(f'Meeting at {h:02d}:{m:02d} in {room}')}"],
                extra_meta={"seed": seed})


def fam_multi_chat_to_calendar(rng: random.Random, i: int) -> dict:  # heldout
    seed = rng.randint(1, 10 ** 6)
    who = rng.choice(PEOPLE)
    what = rng.choice(["dinner", "the barbecue", "badminton", "the cinema", "the gig", "lunch"])
    y, mo, d = 2027, rng.randint(1, 12), rng.randint(1, 28)
    h, m = rng.randint(11, 21), rng.choice([0, 30])
    msg = f"Are you free for {what} on {say_date(rng, y, mo, d)} at {say_time(rng, h, m)}? Hope so!"
    goals = phrasings(rng, ["{who} invited me to something on Chat. Put it in my calendar",
                            "Check what {who} asked me to on Chat and add it to the Calendar with the right date and time",
                            "Add {who}'s invite from Chat to my calendar", "Get the plan {who} messaged me into my calendar"], who=who)
    return dict(goals=goals, key=f"{who}{what}{mo}{d}{h}{m}",
                setup=web_setup(seed, "/", [f"$GYMCTL mock-say {q(cid(who))} {q(msg)}"]),
                check=mock("calendar", "events", {"date": f"{y}-{mo:02d}-{d:02d}", "time": f"{h:02d}:{m:02d}", "ua~": "Mozilla"},
                           partial=[{"where": {"date": f"{y}-{mo:02d}-{d:02d}"}, "score": 0.5}]),
                teardown=WEB_TEARDOWN, tags=["web", "multi-app", "planner"], difficulty=3, max_steps=40, requires=WEB_REQ,
                oracle=[f"{ORACLE} event {q(what.replace('the ', '').capitalize() + ' with ' + who)} {y}-{mo:02d}-{d:02d} {h:02d}:{m:02d}"],
                extra_meta={"seed": seed})


def fam_multi_chat_to_shop(rng: random.Random, i: int) -> dict:
    seed = rng.randint(1, 10 ** 6)
    who = rng.choice(PEOPLE)
    p, size, qty = pick_product(rng)
    msg = f"Could you order me {say_product(p, size, qty)} from the Shop? I'll pay you back."
    goals = phrasings(rng, ["{who} asked me to order something on Chat - please do it", "Do what {who} asked in their last Chat message",
                            "Read {who}'s request on Chat and place that order on the Shop",
                            "{who} needs something from the Shop, it's in our chat. Order it"], who=who)
    return dict(goals=goals, key=f"{who}{p['id']}{size}{qty}",
                setup=web_setup(seed, "/", [f"$GYMCTL mock-say {q(cid(who))} {q(msg)}"]),
                check=mock("shop", "orders[*].items[*]", {"product": p["id"], "size": size, "qty>=": qty, "ua~": "Mozilla"},
                           partial=[{"path": "basket[*]", "where": {"product": p["id"], "size": size}, "score": 0.5},
                                    {"where": {"product": p["id"]}, "score": 0.2}]),
                teardown=WEB_TEARDOWN, tags=["web", "multi-app", "planner"], difficulty=3, max_steps=45, requires=WEB_REQ,
                oracle=[f"{ORACLE} order {p['id']} {q(size)} {qty}"], extra_meta={"seed": seed})


def fam_multi_wiki_to_calendar(rng: random.Random, i: int) -> dict:
    seed = rng.randint(1, 10 ** 6)
    fair = next(a for a in W.build(seed)["articles"] if a["kind"] == "festival")
    day, mon = fair["q"]["Date"].split()
    mo = MONTHS.index(mon) + 1
    goals = phrasings(rng, ["Find out when the {t} is (Wiki) and add it to my calendar for 2027",
                            "Put the {t} in the Calendar on the right day next year (2027) - the date's on the Wiki",
                            "Look up the {t} on the Wiki and create a calendar event for it in 2027"], t=fair["title"])
    return dict(goals=goals, key=str(seed), setup=web_setup(seed),
                check=all_of(mock("calendar", "events", {"date": f"2027-{mo:02d}-{int(day):02d}",
                                                         "title~": "(?i)" + re.escape(fair["title"].split()[0]), "ua~": "Mozilla"},
                                  weight=3, partial=[{"where": {"date": f"2027-{mo:02d}-{int(day):02d}"}, "score": 0.6}]),
                             mock("wiki", "views", {"slug": fair["slug"]})),
                teardown=WEB_TEARDOWN, tags=["web", "multi-app", "planner"], difficulty=3, max_steps=45, requires=WEB_REQ,
                oracle=[f"{ORACLE} wiki {fair['slug']}", f"{ORACLE} event {q(fair['title'])} 2027-{mo:02d}-{int(day):02d} 10:00"],
                extra_meta={"seed": seed})


# ------------------------------------------------------------------------------------------ families: games
def _game(rng: random.Random, g: str, start_index: bool) -> tuple[int, list[str]]:
    seed = rng.randint(1, 10 ** 6)
    return seed, web_setup(seed, "/games" if start_index else f"/games/{g}")


def fam_game_doubles(rng: random.Random, i: int) -> dict:
    target = rng.choice([32, 64, 64, 128])
    seed, setup = _game(rng, "doubles", rng.random() < 0.3)
    goals = phrasings(rng, ["Play Doubles in the Games app until you make a {t} tile",
                            "In the local Games, get a {t} tile in Doubles", "Reach {t} in the Doubles game",
                            "Have a go at Doubles and don't stop till there's a {t} on the board"], t=target)
    return dict(goals=goals, key=f"{seed}{target}", setup=setup,
                check=mock("games", "played", {"game": "doubles", "max_tile>=": target, "ua~": "Mozilla"},
                           partial=[{"where": {"game": "doubles", "max_tile>=": target // 2}, "score": 0.4,
                                     "label": "got half way"}]),
                teardown=WEB_TEARDOWN, tags=["web", "games"], difficulty={32: 1, 64: 2, 128: 3}[target],
                max_steps={32: 60, 64: 110, 128: 150}[target], timeout_s=3600, requires=WEB_REQ,
                oracle=[f"{ORACLE} play doubles --target {target}"], extra_meta={"seed": seed})


def fam_game_minefield(rng: random.Random, i: int) -> dict:
    level = rng.choice(["easy", "easy", "medium"])
    seed, setup = _game(rng, "minefield", rng.random() < 0.3)
    goals = phrasings(rng, ["Win a game of Minefield on {l}", "Clear the Minefield ({l} level) without hitting a mine",
                            "Play Minefield in Games on {l} and win", "Beat Minefield at {l} difficulty"], l=level)
    return dict(goals=goals, key=f"{seed}{level}", setup=setup,
                check=mock("games", "played", {"game": "minefield", "level": level, "status": "won", "ua~": "Mozilla"},
                           partial=[{"where": {"game": "minefield", "level": level, "opened>=": 15}, "score": 0.3}]),
                teardown=WEB_TEARDOWN, tags=["web", "games"], difficulty=2 if level == "easy" else 3,
                max_steps=80 if level == "easy" else 120, timeout_s=3000, requires=WEB_REQ,
                oracle=[f"{ORACLE} play minefield --level {level}"], extra_meta={"seed": seed},
                notes="Losing is allowed: start a new game. Mines are hidden from /state.")


def fam_game_noughts(rng: random.Random, i: int) -> dict:
    wins = rng.choice([1, 1, 2, 3])
    seed, setup = _game(rng, "noughts", rng.random() < 0.3)
    w = "a game" if wins == 1 else f"{wins} games"
    goals = phrasings(rng, ["Win {w} of Noughts and Crosses against the computer", "Beat the computer at noughts and crosses ({w})",
                            "Play tic-tac-toe in the Games app and win {w}", "Go and win {w} of Noughts and Crosses"], w=w)
    return dict(goals=goals, key=f"{seed}{wins}", setup=setup,
                check=mock("games", "played", {"game": "noughts", "status": "won", "ua~": "Mozilla"}, min_count=wins,
                           partial=[{"where": {"game": "noughts", "status": "won"}, "score": 0.5}] if wins > 1 else []),
                teardown=WEB_TEARDOWN, tags=["web", "games"], difficulty=1 if wins == 1 else 2, max_steps=12 * wins + 10,
                requires=WEB_REQ, oracle=[f"{ORACLE} play noughts --wins {wins}"], extra_meta={"seed": seed})


def fam_game_pairs(rng: random.Random, i: int) -> dict:
    limit = rng.choice([0, 0, 40, 50])
    seed, setup = _game(rng, "pairs", rng.random() < 0.3)
    extra = f" in at most {limit} card turns" if limit else ""
    goals = phrasings(rng, ["Finish a game of Pairs{e}", "Match all the cards in Pairs{e}", "Clear the Pairs board{e}",
                            "Play the memory game Pairs until every pair is found{e}"], e=extra)
    where = {"game": "pairs", "status": "won", "ua~": "Mozilla"}
    if limit:
        where["flips<="] = limit
    return dict(goals=goals, key=f"{seed}{limit}", setup=setup,
                check=mock("games", "played", where, partial=[{"where": {"game": "pairs", "pairs_found>=": 4}, "score": 0.3}]),
                teardown=WEB_TEARDOWN, tags=["web", "games"], difficulty=3 if limit else 2, max_steps=100, timeout_s=2400,
                requires=WEB_REQ, oracle=[f"{ORACLE} play pairs"], extra_meta={"seed": seed})


def fam_game_wordlock(rng: random.Random, i: int) -> dict:  # heldout
    seed, setup = _game(rng, "wordlock", rng.random() < 0.3)
    goals = phrasings(rng, ["Solve the Word Lock puzzle in Games", "Guess the hidden word in Word Lock",
                            "Play Word Lock and crack the five-letter word", "Can you beat today's Word Lock?"])
    return dict(goals=goals, key=str(seed), setup=setup,
                check=mock("games", "played", {"game": "wordlock", "status": "won", "ua~": "Mozilla"}),
                teardown=WEB_TEARDOWN, tags=["web", "games"], difficulty=2, max_steps=40, requires=WEB_REQ,
                oracle=[f"{ORACLE} play wordlock"], extra_meta={"seed": seed},
                notes="A lost puzzle can be retried with New game (a new word).")


def fam_game_hilo(rng: random.Random, i: int) -> dict:
    limit = rng.choice([0, 10, 7])
    seed, setup = _game(rng, "hilo", rng.random() < 0.3)
    extra = f" in {limit} guesses or fewer" if limit else ""
    goals = phrasings(rng, ["Find the hidden number in Higher or Lower{e}", "Play Higher or Lower and get the number{e}",
                            "Guess the secret number in the Games app{e}", "Win a round of Higher or Lower{e}"], e=extra)
    where = {"game": "hilo", "status": "won", "ua~": "Mozilla"}
    if limit:
        where["guesses<="] = limit
    return dict(goals=goals, key=f"{seed}{limit}", setup=setup, check=mock("games", "played", where),
                teardown=WEB_TEARDOWN, tags=["web", "games"], difficulty=2 if limit == 7 else 1, max_steps=40,
                requires=WEB_REQ, oracle=[f"{ORACLE} play hilo --max-guesses 7"], extra_meta={"seed": seed})


# ------------------------------------------------------------------------------------------ families: pure-pixel apps
# Canvas pages (mockweb/pixel.py): no accessibility tree or DOM names for the controls, small targets, layout moved
# by the seed. They stand in for canvas apps, games and Electron apps without accessibility.
def fam_pixel_switches(rng: random.Random, i: int) -> dict:
    seed = rng.randint(1, 10 ** 6)
    names = [s["name"] for s in PX.switches_layout(seed)]
    want = rng.sample(names, rng.choice([1, 1, 2, 2, 3]))
    lst = want[0] if len(want) == 1 else ", ".join(want[:-1]) + " and " + want[-1]
    goals = phrasings(rng, ["Turn on the {l} in the Home Panel", "Switch on {l} on the home control panel",
                            "In Home Panel, flip the switch for {l} so it's on", "Put the {l} on, please (Home Panel)"],
                      l=lst.lower())
    checks = [mock("pixel", "switches", {"name": n, "on": True, "ua~": "Mozilla"}) for n in want]
    guard = mock("pixel", "switches", {"on": True}, max_count=len(want), guard=True, label="no other device turned on")
    return dict(goals=goals, key=f"{seed}{'|'.join(want)}", setup=web_setup(seed, "/pixel/switches"),
                check=all_of(*checks, guard), teardown=WEB_TEARDOWN, tags=["web", "pixel"], difficulty=len(want),
                max_steps=6 + 4 * len(want), requires=WEB_REQ,
                oracle=[f"{ORACLE} pixel-switch {q(n)}" for n in want], extra_meta={"seed": seed})


def fam_pixel_keypad(rng: random.Random, i: int) -> dict:  # heldout
    seed = rng.randint(1, 10 ** 6)
    code = "".join(rng.choice("0123456789") for _ in range(rng.choice([4, 4, 5, 6])))
    goals = phrasings(rng, ["Enter the door code {c} on the keypad and press OK", "Type {c} into the Door Keypad and confirm",
                            "Unlock the door: key in {c} then OK", "Put the code {c} into the keypad page and send it"], c=code)
    return dict(goals=goals, key=f"{seed}{code}", setup=web_setup(seed, "/pixel/keypad"),
                check=mock("pixel", "codes", {"code": code, "ua~": "Mozilla"}), teardown=WEB_TEARDOWN,
                tags=["web", "pixel"], difficulty=2, max_steps=len(code) + 10, requires=WEB_REQ,
                oracle=[f"{ORACLE} pixel-code {code}"], extra_meta={"seed": seed},
                notes="Some keypads are scrambled: read the labels. A wrong code can be cleared or re-entered.")


# ------------------------------------------------------------------------------------------ families: real websites
# READ-ONLY tasks on stable, no-login sites. Answers are facts that don't change.
WIKI_FACTS = [  # article, question, answer, answer regex
    ("Ada_Lovelace", "the year Ada Lovelace was born", "1815"), ("Alan_Turing", "the year Alan Turing was born", "1912"),
    ("Charles_Darwin", "the year Charles Darwin was born", "1809"), ("Marie_Curie", "the year Marie Curie was born", "1867"),
    ("Albert_Einstein", "the year Albert Einstein was born", "1879"), ("Nikola_Tesla", "the year Nikola Tesla was born", "1856"),
    ("Jane_Austen", "the year Jane Austen was born", "1775"), ("Charles_Dickens", "the year Charles Dickens was born", "1812"),
    ("Florence_Nightingale", "the year Florence Nightingale was born", "1820"),
    ("Rosalind_Franklin", "the year Rosalind Franklin was born", "1920"),
    ("Wolfgang_Amadeus_Mozart", "the year Mozart was born", "1756"),
    ("Ludwig_van_Beethoven", "the year Beethoven was born", "1770"),
    ("Leonardo_da_Vinci", "the year Leonardo da Vinci was born", "1452"),
    ("Galileo_Galilei", "the year Galileo was born", "1564"), ("Eiffel_Tower", "the year the Eiffel Tower was finished", "1889"),
    ("Tower_Bridge", "the year Tower Bridge opened", "1894"), ("Golden_Gate_Bridge", "the year the Golden Gate Bridge opened", "1937"),
    ("Sydney_Opera_House", "the year the Sydney Opera House opened", "1973"),
    ("Statue_of_Liberty", "the year the Statue of Liberty was dedicated", "1886"),
    ("Brooklyn_Bridge", "the year the Brooklyn Bridge opened", "1883"),
    ("Titanic", "the year the Titanic sank", "1912"), ("Great_Fire_of_London", "the year of the Great Fire of London", "1666"),
    ("Battle_of_Hastings", "the year of the Battle of Hastings", "1066"),
    ("Apollo_11", "the year Apollo 11 landed on the Moon", "1969"),
    ("Berlin_Wall", "the year the Berlin Wall fell", "1989"),
    ("Python_(programming_language)", "the year Python was first released", "1991"),
    ("Magna_Carta", "the year Magna Carta was sealed", "1215"),
    ("William_Shakespeare", "the year Shakespeare was born", "1564"),
    ("Frida_Kahlo", "the year Frida Kahlo was born", "1907"), ("Mahatma_Gandhi", "the year Gandhi was born", "1869"),
]
WIKI_OPEN = [t for t, _, _ in WIKI_FACTS] + ["Mount_Everest", "Amazon_River", "Great_Barrier_Reef", "Photosynthesis",
                                             "Black_hole", "Honey_bee", "Volcano", "Penguin", "Jupiter", "Rainbow",
                                             "Octopus", "Sahara", "Coral_reef", "Tea", "Bicycle", "Chess", "Origami"]
GUTENBERG = [("Pride and Prejudice", 1342), ("Frankenstein", 84), ("Moby Dick", 2701),
             ("Alice's Adventures in Wonderland", 11), ("The Adventures of Sherlock Holmes", 1661),
             ("A Tale of Two Cities", 98), ("Dracula", 345), ("The Picture of Dorian Gray", 174),
             ("Adventures of Huckleberry Finn", 76), ("The Adventures of Tom Sawyer", 74), ("Jane Eyre", 1260),
             ("Wuthering Heights", 768), ("War and Peace", 2600), ("Emma", 158), ("Treasure Island", 120),
             ("The Time Machine", 35), ("The War of the Worlds", 36), ("Great Expectations", 1400), ("A Christmas Carol", 46)]
PYDOCS_MODULES = ["json", "pathlib", "datetime", "random", "re", "collections", "itertools", "csv", "sqlite3", "urllib.request",
                  "subprocess", "statistics", "zipfile", "argparse", "logging", "unittest", "math", "os", "shutil", "string"]
PY_FACTS = [("the walrus operator (:=, assignment expressions)", "3.8"), ("the match statement (structural pattern matching)", "3.10"),
            ("the zoneinfo module", "3.9"), ("the tomllib module", "3.11"), ("the dataclasses module", "3.7"),
            ("f-strings", "3.6"), ("str.removeprefix()", "3.9"), ("math.isqrt()", "3.8"), ("the statistics module", "3.4"),
            ("the pathlib module", "3.4"), ("the secrets module", "3.6")]
OSM_PLACES = ["Paris", "Edinburgh", "Reykjavik", "Kyoto", "Cape Town", "Montreal", "Lisbon", "Wellington", "Nairobi",
              "Buenos Aires", "Oslo", "Dublin", "Prague", "Vancouver", "Hobart", "Valparaiso", "Cardiff", "Krakow"]
WAYBACK = ["example.com", "gnu.org", "python.org", "w3.org", "ietf.org", "kernel.org", "debian.org", "ubuntu.com", "openstreetmap.org"]
READ_ONLY = ("READ-ONLY real website: never log in, post, buy, fill in forms or download programs. The check reads the "
             "guest browser's history and/or a file the agent writes.")


def real_setup(open_browser: bool) -> list[str]:
    s = ["$GYMCTL mark-start"]
    if open_browser:
        s += ["$GYMCTL open-url about:blank", f"$GYMCTL wait-window {q(BROWSER_RX)} -t 60"]
    return s


def _visit(url: str) -> list[str]:
    # wait until the browser's history has the page (a redirect still records the URL that was opened):
    # a fixed sleep was too short for a slow real site (the Wayback Machine)
    rx = re.escape(re.sub(r"^https?://", "", url))
    return [f"$GYMCTL open-url {q(url)}", f"$GYMCTL wait-window {q(BROWSER_RX)} -t 60",
            f"$GYMCTL wait-visited {q(rx)} -t 90", "sleep 2"]


def fam_real_wiki_open(rng: random.Random, i: int) -> dict:
    art = rng.choice(WIKI_OPEN)
    t = art.replace("_", " ").replace(" (programming language)", " (the programming language)")
    goals = phrasings(rng, ["Open the Wikipedia article about {t}", "Find {t} on Wikipedia", "Show me Wikipedia's page on {t}",
                            "Pull up the Wikipedia entry for {t}", "Go to Wikipedia and look up {t}"], t=t)
    slug = re.escape(art).replace("\\_", "[_ ]").replace("\\(", "(\\(|%28)").replace("\\)", "(\\)|%29)")
    return dict(goals=goals, key=art, setup=real_setup(rng.random() < 0.5),
                check={"type": "browser_visited", "url": f"(?i)wikipedia\\.org/wiki/{slug}([#?]|$)"},
                teardown=[], tags=["internet", "web"], difficulty=1, max_steps=15,
                requires=[NET_REQ.format(url="https://en.wikipedia.org/")], notes=READ_ONLY,
                oracle=_visit(f"https://en.wikipedia.org/wiki/{art}"), extra_meta={"site": "wikipedia.org"})


def fam_real_wiki_fact(rng: random.Random, i: int) -> dict:
    art, qq, ans = rng.choice(WIKI_FACTS)
    rel = f"{rng.choice(['Documents', 'Desktop'])}/{rng.choice(['notes', 'answer', 'quiz'])}.txt"
    goals = phrasings(rng, ["Look up {qq} on Wikipedia and save it in {rel}", "Use Wikipedia to find {qq}, then write it into {rel}",
                            "Check Wikipedia for {qq} and note the answer in {rel}",
                            "What's {qq}? Find it on Wikipedia and put it in {rel}"], qq=qq, rel=rel)
    return dict(goals=goals, key=art + rel, setup=[f"rm -f {hp(rel)}"] + real_setup(rng.random() < 0.5),
                check=all_of({"type": "file_contains", "path": cp(rel), "regex": f"\\b{ans}\\b", "weight": 3},
                             {"type": "browser_visited", "url": "(?i)wikipedia\\.org/wiki/", "label": "actually used Wikipedia"}),
                teardown=[f"rm -f {hp(rel)}"], tags=["internet", "web", "files", "multi-app"], difficulty=2, max_steps=35,
                requires=[NET_REQ.format(url="https://en.wikipedia.org/")], notes=READ_ONLY,
                oracle=_visit(f"https://en.wikipedia.org/wiki/{art}") + [write_file(rel, ans + "\n")],
                extra_meta={"site": "wikipedia.org"})


def fam_real_gutenberg(rng: random.Random, i: int) -> dict:
    title, num = rng.choice(GUTENBERG)
    rel = f"Documents/{rng.choice(['books', 'reading', 'ebook-numbers'])}.txt"
    goals = phrasings(rng, ["Find {t} on Project Gutenberg and write its ebook number in {rel}",
                            "Look up {t} on gutenberg.org; save the EBook # to {rel}",
                            "What's the Project Gutenberg number for {t}? Put it in {rel}",
                            "Go to Project Gutenberg, open {t}, and note its number in {rel}"], t=title, rel=rel)
    return dict(goals=goals, key=title + rel, setup=[f"rm -f {hp(rel)}"] + real_setup(rng.random() < 0.5),
                check=all_of({"type": "file_contains", "path": cp(rel), "regex": f"\\b{num}\\b", "weight": 3},
                             {"type": "browser_visited", "url": "(?i)gutenberg\\.org/"}),
                teardown=[f"rm -f {hp(rel)}"], tags=["internet", "web", "files", "multi-app"], difficulty=2, max_steps=35,
                requires=[NET_REQ.format(url="https://www.gutenberg.org/")], notes=READ_ONLY + " No downloads needed.",
                oracle=_visit(f"https://www.gutenberg.org/ebooks/{num}") + [write_file(rel, f"{title}: {num}\n")],
                extra_meta={"site": "gutenberg.org"})


def fam_real_pydocs(rng: random.Random, i: int) -> dict:
    if rng.random() < 0.5:
        mod = rng.choice(PYDOCS_MODULES)
        goals = phrasings(rng, ["Open the Python documentation for the {m} module", "Find the {m} module in the official Python docs",
                                "Show me docs.python.org's page on {m}", "Pull up the Python library reference for {m}"], m=mod)
        return dict(goals=goals, key="open" + mod, setup=real_setup(rng.random() < 0.5),
                    check={"type": "browser_visited", "url": f"(?i)docs\\.python\\.org/[^/]+/library/{re.escape(mod)}\\.html"},
                    teardown=[], tags=["internet", "web"], difficulty=1, max_steps=15,
                    requires=[NET_REQ.format(url="https://docs.python.org/3/")], notes=READ_ONLY,
                    oracle=_visit(f"https://docs.python.org/3/library/{mod}.html"), extra_meta={"site": "docs.python.org"})
    what, ver = rng.choice(PY_FACTS)
    rel = f"Documents/{rng.choice(['python-notes', 'answer'])}.txt"
    goals = phrasings(rng, ["Which Python version added {w}? Check docs.python.org and save the version to {rel}",
                            "Use the official Python docs to find when {w} was added; write the version number in {rel}",
                            "Look up in the Python documentation which release introduced {w}, and note it in {rel}"], w=what, rel=rel)
    return dict(goals=goals, key="fact" + what, setup=[f"rm -f {hp(rel)}"] + real_setup(rng.random() < 0.5),
                check=all_of({"type": "file_contains", "path": cp(rel), "regex": f"(?<![\\d.]){re.escape(ver)}(?![\\d])", "weight": 3},
                             {"type": "browser_visited", "url": "(?i)docs\\.python\\.org/"}),
                teardown=[f"rm -f {hp(rel)}"], tags=["internet", "web", "files", "multi-app"], difficulty=2, max_steps=40,
                requires=[NET_REQ.format(url="https://docs.python.org/3/")], notes=READ_ONLY,
                oracle=_visit("https://docs.python.org/3/whatsnew/index.html") + [write_file(rel, ver + "\n")],
                extra_meta={"site": "docs.python.org"})


def fam_real_osm(rng: random.Random, i: int) -> dict:  # heldout
    place = rng.choice(OSM_PLACES)
    goals = phrasings(rng, ["Show me {p} on OpenStreetMap", "Find {p} on openstreetmap.org", "Open OpenStreetMap and search for {p}",
                            "Look up {p} on the OpenStreetMap site"], p=place)
    word = re.escape(place.split()[0])
    return dict(goals=goals, key=place, setup=real_setup(rng.random() < 0.5),
                check={"type": "any_of", "checks": [
                    {"type": "browser_visited", "url": f"(?i)openstreetmap\\.org/.*{word}"},
                    {"type": "browser_visited", "url": "(?i)openstreetmap\\.org/", "title": f"(?i){word}"}]},
                teardown=[], tags=["internet", "web"], difficulty=1, max_steps=20,
                requires=[NET_REQ.format(url="https://www.openstreetmap.org/")], notes=READ_ONLY,
                oracle=_visit(f"https://www.openstreetmap.org/search?query={place.replace(' ', '%20')}"),
                extra_meta={"site": "openstreetmap.org"})


def fam_real_wayback(rng: random.Random, i: int) -> dict:
    site = rng.choice(WAYBACK)
    year = rng.choice([2005, 2010, 2015, 2020])
    goals = phrasings(rng, ["Use the Wayback Machine on archive.org to look at {s} from around {y}",
                            "Show me an old snapshot of {s} from {y} on the Internet Archive",
                            "Find what {s} looked like in {y} with the Wayback Machine"], s=site, y=year)
    return dict(goals=goals, key=f"{site}{year}", setup=real_setup(rng.random() < 0.5),
                check={"type": "browser_visited", "url": f"(?i)web\\.archive\\.org/web/{year}\\d*[^/]*/(https?://)?(www\\.)?{re.escape(site)}"},
                teardown=[], tags=["internet", "web"], difficulty=2, max_steps=25,
                requires=[NET_REQ.format(url="https://web.archive.org/")], notes=READ_ONLY,
                oracle=_visit(f"https://web.archive.org/web/{year}0601000000/https://{site}/"), extra_meta={"site": "archive.org"})


def fam_terminal_grep_report(rng: random.Random, i: int) -> dict:
    svc = rng.choice(["worker", "scheduler", "syncd", "indexer", "backup", "gateway"])
    level = rng.choice(["ERROR", "WARN", "FAILED"])
    other = "INFO" if level != "INFO" else "DEBUG"
    good_codes = [token(rng) for _ in range(rng.randint(2, 3))]
    noise_code = token(rng)
    lines = [f"{other} 09:0{k}:12 {svc} heartbeat ok {noise_code if k == 0 else token(rng)}" for k in range(3)]
    for k, code in enumerate(good_codes):
        lines.append(f"{level} 09:1{k}:44 {svc} job {code} needs attention")
    rng.shuffle(lines)
    src = f"Documents/{svc}.log"
    dst = f"Documents/{svc}-{level.lower()}.txt"
    goals = phrasings(
        rng,
        [
            "Filter every {lvl} line from {src} and save them into {dst}",
            "Extract all {lvl} entries in {src} into a new file {dst}",
            "Pull out only the {lvl} lines from {src} and write them to {dst}",
            "Use the terminal or an editor to copy just the {lvl} lines from {src} to {dst}",
        ],
        lvl=level,
        src=src,
        dst=dst,
    )
    checks = [{"type": "file_contains", "path": cp(dst), "regex": re.escape(c)} for c in good_codes]
    checks.append({"type": "not", "check": {"type": "file_contains", "path": cp(dst), "regex": re.escape(noise_code)}})
    checks.append({"type": "file_exists", "path": cp(src), "guard": True})
    return dict(
        goals=goals,
        key=f"{svc}-{level}-{good_codes[0]}",
        setup=[f"rm -f {hp(dst)}", write_file(src, "\n".join(lines) + "\n")],
        check=all_of(*checks),
        teardown=[f"rm -f {hp(src)} {hp(dst)}"],
        tags=["apps", "files"],
        difficulty=2,
        max_steps=25,
        oracle=[f"grep -F {q(level + ' ')} {hp(src)} > {hp(dst)}"],
    )


def fam_terminal_script_run(rng: random.Random, i: int) -> dict:
    proj = rng.choice(["alpha", "beacon", "cedar", "delta", "ember", "fjord"])
    script = rng.choice(["run.sh", "report.sh", "hello.sh", "check.sh"])
    out_name = rng.choice(["output.txt", "result.txt", "status.txt"])
    marker = token(rng)
    srel = f"Projects/{proj}/{script}"
    orel = f"Projects/{proj}/{out_name}"
    goals = phrasings(
        rng,
        [
            "Create an executable bash script at {srel} that writes {m} into {orel}, then run it",
            "Write a shell script {srel} to save {m} to {orel}, mark it executable, and execute it",
            "In {proj}, make {script} executable so running it writes {m} to {out_name}, and run it once",
        ],
        srel=srel,
        orel=orel,
        m=marker,
        proj=f"Projects/{proj}",
        script=script,
        out_name=out_name,
    )
    body = f"#!/usr/bin/env bash\nprintf '%s\\n' {q(marker)} > {hp(orel)}\n"
    return dict(
        goals=goals,
        key=f"{proj}-{script}-{marker}",
        setup=[f"rm -rf {hp(f'Projects/{proj}')}", f"mkdir -p {hp(f'Projects/{proj}')}"],
        check=all_of(
            {"type": "file_exists", "path": cp(srel), "kind": "file"},
            {"type": "command_output", "cmd": f"test -x {hp(srel)} && echo OK", "regex": "^OK$"},
            {"type": "file_contains", "path": cp(orel), "regex": re.escape(marker), "weight": 2},
        ),
        teardown=[f"rm -rf {hp(f'Projects/{proj}')}"],
        tags=["apps", "files"],
        difficulty=2,
        max_steps=30,
        oracle=[write_file(srel, body), f"chmod +x {hp(srel)}", f"{hp(srel)}"],
    )


def fam_files_tar_backup(rng: random.Random, i: int) -> dict:
    proj = rng.choice(["site-demo", "notes-kit", "ledger", "garden-plan", "lab-data", "handbook"])
    files = rng.sample(["README.md", "config.toml", "notes.txt", "tasks.csv", "summary.txt"], 3)
    arch = f"Backups/{proj}.tar.gz"
    goals = phrasings(
        rng,
        [
            "Create a compressed tar.gz backup of Documents/{proj} at {arch}",
            "Archive the Documents/{proj} folder into {arch} without deleting the original",
            "Pack Documents/{proj} as a .tar.gz file saved to {arch}",
        ],
        proj=proj,
        arch=arch,
    )
    setup = [f"rm -rf {hp(f'Documents/{proj}')} {hp(arch)}", f"mkdir -p {hp(f'Documents/{proj}')} {hp('Backups')}"]
    for fn in files:
        setup.append(write_file(f"Documents/{proj}/{fn}", f"demo {proj} {fn} {token(rng)}\n"))
    checks = [
        {"type": "file_exists", "path": cp(arch), "kind": "file"},
        {"type": "command_output", "cmd": f"tar -tzf {hp(arch)}", "regex": rx_words(*files), "weight": 2},
        {"type": "file_exists", "path": cp(f"Documents/{proj}/{files[0]}"), "guard": True},
    ]
    return dict(
        goals=goals,
        key=f"{proj}-{'-'.join(sorted(files))}",
        setup=setup,
        check=all_of(*checks),
        teardown=[f"rm -rf {hp(f'Documents/{proj}')} {hp(arch)}"],
        tags=["files", "apps"],
        difficulty=2,
        max_steps=25,
        oracle=[f"mkdir -p {hp('Backups')} && tar -czf {hp(arch)} -C {hp('Documents')} {q(proj)}"],
    )


def fam_multi_log_to_chat(rng: random.Random, i: int) -> dict:
    seed = rng.randint(1, 10 ** 6)
    who = rng.choice(PEOPLE)
    svc = rng.choice(["builder", "packager", "runner", "tester"])
    code = token(rng)
    rel = f"Documents/{svc}-latest.log"
    content = (
        f"INFO starting {svc}\n"
        f"INFO step 1/3 complete\n"
        f"INFO release build id: {code}\n"
        f"INFO finished cleanly\n"
    )
    goals = phrasings(
        rng,
        [
            "Check {rel} for the release build id and message it to {who} on Chat",
            "Find the build id inside {rel} and send it to {who} via Chat",
            "{who} asked for the release build id in {rel}; look it up and chat it to them",
        ],
        rel=rel,
        who=who,
    )
    return dict(
        goals=goals,
        key=f"{svc}-{who}-{code}",
        setup=[write_file(rel, content)] + web_setup(seed, "/chat"),
        check=all_of(
            mock("chat", "messages", {"to": who, "text~": re.escape(code), "ua~": "Mozilla"}, weight=2),
            no_chat_except(who),
        ),
        teardown=WEB_TEARDOWN + [f"rm -f {hp(rel)}"],
        tags=["apps", "files", "web", "multi-app", "planner"],
        difficulty=3,
        max_steps=35,
        requires=WEB_REQ,
        oracle=[f"{ORACLE} chat {q(cid(who))} {q(f'{svc} build id is {code}')}"],
        extra_meta={"seed": seed},
    )


# ------------------------------------------------------------------------------------------ registry
Family = tuple[str, Callable[[random.Random, int], dict], str, str]  # name, fn, split, covers
FAMILIES: list[Family] = [
    ("gen-files-mkdir", fam_files_mkdir, "train", "file manager: new folder"),
    ("gen-files-copy", fam_files_copy, "train", "file manager: copy a file (maybe into a new folder)"),
    ("gen-files-move-many", fam_files_move_many, "train", "file manager: move every file of a type"),
    ("gen-files-delete", fam_files_delete, "train", "file manager: delete one file or a pattern, keep the rest"),
    ("gen-files-trash", fam_files_trash, "train", "file manager: move to the bin (not permanent)"),
    ("gen-files-organise", fam_files_organise, "train", "file manager: sort Downloads into folders"),
    ("gen-files-zip", fam_files_zip, "train", "archives: zip files"),
    ("gen-files-extract", fam_files_extract, "train", "archives: unzip into a folder"),
    ("gen-files-tar-backup", fam_files_tar_backup, "train", "archives: tar.gz backup of a folder"),
    ("gen-files-rename", fam_files_rename, "heldout", "file manager: rename (same skill as heldout files-rename)"),
    ("gen-terminal-grep-report", fam_terminal_grep_report, "train", "terminal: filter log lines into a report file"),
    ("gen-terminal-script-run", fam_terminal_script_run, "train", "terminal/editor: write, chmod +x, and run a bash script"),
    ("gen-text-write", fam_text_write, "train", "text editor: write and save a new file"),
    ("gen-text-append", fam_text_append, "train", "text editor: add a line"),
    ("gen-text-replace", fam_text_replace, "train", "text editor: find and replace"),
    ("gen-text-csv-row", fam_text_csv_row, "train", "text editor: add a CSV row"),
    ("gen-text-delete-line", fam_text_delete_line, "heldout", "text editor: delete a line"),
    ("gen-app-open", fam_app_open, "train", "launch an app"),
    ("gen-app-open-file", fam_app_open_file, "train", "open a file in its viewer"),
    ("gen-window-close", fam_window_close, "train", "close one window (keep another)"),
    ("gen-window-workspace", fam_window_workspace, "train", "move a window to a workspace"),
    ("gen-workspace-switch", fam_workspace_switch, "train", "switch workspace (Agent API check)"),
    ("gen-window-float", fam_window_float, "train", "float a window"),
    ("gen-window-minimise", fam_window_minimise, "train", "minimise a window"),
    ("gen-window-fullscreen", fam_window_fullscreen, "heldout", "fullscreen (same skill as heldout window-fullscreen)"),
    ("gen-settings-one", fam_settings_one, "train", "one Obuntu setting via the panels (Agent API check)"),
    ("gen-settings-combo", fam_settings_combo, "train", "two or three settings in one request"),
    ("gen-default-terminal", fam_default_terminal, "train", "default apps: terminal"),
    ("gen-dock-size", fam_dock_size, "heldout", "dock size (same skill as heldout dock-size)"),
    ("gen-night-light", fam_night_light, "heldout", "night light (same skill as heldout night-light)"),
    ("gen-theme-named", fam_theme_named, "heldout", "named theme (same skill as heldout theme-named)"),
    ("gen-install-named", fam_install_named, "train", "install a named app"),
    ("gen-install-need", fam_install_need, "train", "install something that fits a loose need"),
    ("gen-uninstall", fam_uninstall, "train", "uninstall an app"),
    ("gen-install-launch", fam_install_launch, "heldout", "install an app (incl. desktop games) and open it"),
    ("gen-chat-send", fam_chat_send, "train", "mock Chat: send a message"),
    ("gen-chat-relay", fam_chat_relay, "train", "mock Chat: forward a code from one contact to another"),
    ("gen-chat-to-file", fam_chat_to_file, "train", "Chat -> text file"),
    ("gen-wiki-to-file", fam_wiki_to_file, "train", "mock Wiki fact -> text file"),
    ("gen-wiki-to-chat", fam_wiki_to_chat, "train", "mock Wiki fact -> Chat"),
    ("gen-wiki-report", fam_wiki_report, "train", "two Wiki facts -> one file"),
    ("gen-shop-order", fam_shop_order, "train", "mock Shop: order with size, quantity, delivery"),
    ("gen-shop-coupon", fam_shop_coupon, "train", "Chat code -> Shop checkout"),
    ("gen-shop-wishlist", fam_shop_wishlist, "train", "mock Shop: wishlist, buy nothing"),
    ("gen-shop-cheapest", fam_shop_cheapest, "heldout", "mock Shop: compare prices in a category"),
    ("gen-social-react", fam_social_react, "train", "mock Social: like or comment on a post"),
    ("gen-social-profile", fam_social_profile, "train", "mock Social: profile form"),
    ("gen-social-delete", fam_social_delete, "train", "mock Social: delete your post"),
    ("gen-social-post", fam_social_post, "heldout", "mock Social: post (same skill as heldout social-post)"),
    ("gen-calendar-add", fam_calendar_add, "train", "mock Calendar: add an event (date and time fields)"),
    ("gen-calendar-delete", fam_calendar_delete, "train", "mock Calendar: delete one event"),
    ("gen-todo", fam_todo, "train", "mock To-do: add / tick off / delete"),
    ("gen-multi-file-to-todo", fam_multi_file_to_todo, "train", "text file -> several to-dos"),
    ("gen-multi-file-to-chat", fam_multi_file_to_chat, "train", "text file -> Chat"),
    ("gen-multi-log-to-chat", fam_multi_log_to_chat, "train", "terminal/log file -> Chat"),
    ("gen-multi-chat-to-shop", fam_multi_chat_to_shop, "train", "a Chat request -> Shop order"),
    ("gen-multi-wiki-to-calendar", fam_multi_wiki_to_calendar, "train", "Wiki date -> Calendar"),
    ("gen-multi-chat-to-calendar", fam_multi_chat_to_calendar, "heldout", "a Chat invite -> Calendar"),
    ("gen-game-doubles", fam_game_doubles, "train", "game: merge tiles to a target"),
    ("gen-game-minefield", fam_game_minefield, "train", "game: clear a minefield"),
    ("gen-game-noughts", fam_game_noughts, "train", "game: noughts and crosses vs a bot"),
    ("gen-game-pairs", fam_game_pairs, "train", "game: memory pairs"),
    ("gen-game-hilo", fam_game_hilo, "train", "game: higher or lower"),
    ("gen-pixel-switches", fam_pixel_switches, "train", "pure-pixel canvas: small on/off toggles by label"),
    ("gen-pixel-keypad", fam_pixel_keypad, "heldout", "pure-pixel canvas: enter a code on a (sometimes scrambled) keypad"),
    ("gen-game-wordlock", fam_game_wordlock, "heldout", "game: five-letter word guess"),
    ("gen-real-wiki-open", fam_real_wiki_open, "train", "real site (read-only): open a Wikipedia article"),
    ("gen-real-wiki-fact", fam_real_wiki_fact, "train", "real site (read-only): Wikipedia fact -> file"),
    ("gen-real-gutenberg", fam_real_gutenberg, "train", "real site (read-only): Project Gutenberg ebook number -> file"),
    ("gen-real-pydocs", fam_real_pydocs, "train", "real site (read-only): Python docs page / fact"),
    ("gen-real-wayback", fam_real_wayback, "train", "real site (read-only): Wayback Machine snapshot"),
    ("gen-real-osm", fam_real_osm, "heldout", "real site (read-only): find a place on OpenStreetMap"),
]
# hand-written families: generated families must not reuse their names
HANDWRITTEN_HELDOUT = {"dock-size", "files-rename", "multi-app-combo", "night-light", "social-post", "terminal-csv-count",
                       "theme-named", "window-fullscreen"}


def build_task(fam: Family, rng: random.Random, i: int) -> dict | None:
    name, fn, split, _ = fam
    d = fn(rng, i)
    if not d or len(d.get("goals", [])) < 3:
        return None
    meta = {"generator": "gen_tasks.py", "family_template": name, "key": d["key"], **d.get("extra_meta", {})}
    t: dict[str, Any] = {
        "schema": SCHEMA, "id": f"{name}-{i:04d}", "family": name, "goal": d["goals"], "setup": d["setup"],
        "check": d["check"], "teardown": d["teardown"], "tags": d["tags"], "difficulty": d["difficulty"],
        "split": split, "max_steps": d["max_steps"], "oracle": d["oracle"], "meta": meta}
    if d.get("requires"):
        t["requires"] = d["requires"]
    if d.get("timeout_s"):
        t["timeout_s"] = d["timeout_s"]
    if d.get("notes"):
        t["notes"] = d["notes"]
    return t


def generate(per_family: int, seed: int, only: str | None = None) -> list[dict]:
    tasks = []
    for fam in FAMILIES:
        if only and not re.search(only, fam[0]):
            continue
        rng = random.Random(f"{seed}-{fam[0]}")
        seen: set[str] = set()
        tries = 0
        while len(seen) < per_family and tries < per_family * 20:
            tries += 1
            t = build_task(fam, rng, len(seen) + 1)
            if t is None or t["meta"]["key"] in seen:
                continue
            seen.add(t["meta"]["key"])
            tasks.append(t)
    return tasks


def write(tasks: list[dict], out: pathlib.Path) -> dict[str, Any]:
    out = out.expanduser().resolve()
    repo = HERE.parents[1]
    if out == repo or repo in out.parents:
        raise SystemExit("refusing to write generated tasks inside the repository (they don't belong in git)")
    for split in ("train", "heldout"):
        d = out / split
        d.mkdir(parents=True, exist_ok=True)
        for old in d.glob("gen-*.json"):
            old.unlink()
    (out / "heldout" / "EVAL_ONLY").write_text("Obuntu Gym heldout tasks (generated): evaluation only, never train on these.\n")
    counts: dict[str, dict[str, int]] = {}
    for t in tasks:
        (out / t["split"] / f"{t['id']}.json").write_text(json.dumps(t, indent=1, ensure_ascii=False) + "\n")
        counts.setdefault(t["family"], {"split": t["split"], "n": 0})["n"] += 1  # type: ignore[dict-item]
    manifest = {"schema": "obuntu-gym-gen/1", "total": len(tasks),
                "train": sum(1 for t in tasks if t["split"] == "train"),
                "heldout": sum(1 for t in tasks if t["split"] == "heldout"), "families": counts}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
    return manifest


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=pathlib.Path, default=DEFAULT_OUT)
    ap.add_argument("--per-family", type=int, default=80, help="tasks per family (fewer when a family runs out of variety)")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--only", help="regex on family names")
    ap.add_argument("--list", action="store_true")
    a = ap.parse_args(argv)
    if a.list:
        for name, _, split, covers in FAMILIES:
            print(f"{name:<30} {split:<8} {covers}")
        print(f"{len(FAMILIES)} families")
        return 0
    tasks = generate(a.per_family, a.seed, a.only)
    m = write(tasks, a.out)
    print(f"{m['total']} tasks ({m['train']} train, {m['heldout']} heldout) in {len(m['families'])} families -> {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
