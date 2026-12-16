"""Seeded, made-up content for the mock web suite, so generated Gym tasks don't all look the same.

`build(seed)` returns the same world for the same seed, both in the server (which renders it) and in
tools/gym/gen_tasks.py (which writes tasks whose answers come from it). Seed 0 is the original,
hand-written world: no extras, so the hand-written tasks (and the heldout benchmark) never change.

Everything here is FICTIONAL: places in the made-up Hollin Hills region, generic first names, made-up
codes. Nothing is a real brand, person or place.
"""
from __future__ import annotations

import functools
import random
from typing import Any

SYL_A = ["ar", "bel", "cal", "dor", "el", "fen", "gar", "hal", "is", "kel", "lor", "mar", "nor", "or", "pel",
         "quen", "ros", "sel", "tor", "ul", "ven", "wil", "yar", "zen", "bram", "cor", "dun", "esk", "hollo", "lin"]
SYL_B = ["by", "ford", "mere", "ton", "wick", "dale", "holm", "stead", "ley", "moor", "brook", "thwaite", "well",
         "combe", "field", "gate", "haven", "ridge", "shaw", "worth"]
FIRST = ["Aled", "Bryn", "Cora", "Delia", "Edwin", "Freya", "Gideon", "Hester", "Ivo", "Juno", "Kit", "Linnea",
         "Mabel", "Nils", "Orla", "Percy", "Rosalind", "Silas", "Tamsin", "Ulric", "Vera", "Wynn"]
LAST = ["Ashdown", "Brackley", "Corran", "Dunmore", "Elsworth", "Fairley", "Greaves", "Holloway", "Ingram",
        "Kettering", "Lowther", "Marsh", "Northcott", "Pember", "Quarry", "Rendell", "Stannard", "Thorne"]
JOBS = ["painter", "engineer", "botanist", "poet", "mapmaker", "clockmaker", "astronomer", "composer"]
MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October",
          "November", "December"]
FISH = ["silverback perch", "bluegill char", "stonefin minnow", "amber pike", "reedling carp"]
BANNED = ("visa", "ebay", "goog", "amaz", "slack", "teams", "meta", "apple")

# Extra people for chat (all generic first names). The first nine are the original contacts.
EXTRA_CONTACTS = [
    {"id": "hana", "name": "Hana", "role": "Research"},
    {"id": "jonas", "name": "Jonas", "role": "Legal"},
    {"id": "lucia", "name": "Lucia", "role": "Support"},
    {"id": "tom", "name": "Tom", "role": "Facilities"},
    {"id": "zara", "name": "Zara", "role": "Engineering"},
    {"id": "ben", "name": "Ben", "role": "Sales"},
    {"id": "ines", "name": "Ines", "role": "Product"},
    {"id": "kofi", "name": "Kofi", "role": "Finance"},
    {"id": "mei", "name": "Mei", "role": "Design"},
    {"id": "pavel", "name": "Pavel", "role": "Operations"},
    {"id": "book-club", "name": "Book Club", "role": "Group, 7 people"},
]
ALL_PEOPLE = ["Priya", "Sam", "Alex", "Ravi", "Maya", "Leo", "Nina", "Omar"] + [c["name"] for c in EXTRA_CONTACTS
                                                                                if not c["role"].startswith("Group")]

SOCIAL_TOPICS = [
    "Finally finished the jigsaw puzzle, only took three weeks.", "Who else is going to the farmers' market on Sunday?",
    "The new bakery on the high street does brilliant scones.", "Rain again. Perfect excuse to stay in and read.",
    "Spotted a heron by the river this morning!", "Our allotment has more courgettes than we can eat.",
    "Anyone know a good bike repair place near Oskel?", "Saw the heritage steam train today, so many photos.",
    "Trying a new bread recipe this weekend, wish me luck.", "The library has extended its opening hours.",
    "Lost a blue umbrella near the station, shout if you find it.", "Choir practice moved to Thursday evenings.",
]
TODO_SEED = ["Return library books", "Book a dentist appointment", "Water the plants", "Renew bus pass",
             "Call the bank", "Buy birthday card", "Fix the bike light", "Sort out the recycling",
             "Email the landlord", "Pick up dry cleaning", "Order printer ink", "Clean the oven"]
EVENT_SEED = ["Team lunch", "Yoga class", "Parents' evening", "Car service", "Haircut", "Quiz night",
              "Book club meeting", "Piano lesson"]
PLACES = ["Room 2", "Oskel library", "The Copper Kettle cafe", "Town hall", "Community centre", "Online"]


def _clean(name: str) -> bool:
    return not any(b in name.lower() for b in BANNED)


def _place(rng: random.Random, used: set[str]) -> str:
    while True:
        n = (rng.choice(SYL_A) + rng.choice(SYL_B)).capitalize()
        if n not in used and _clean(n):
            used.add(n)
            return n


def _slug(title: str) -> str:
    return "-".join("".join(ch if ch.isalnum() else " " for ch in title.lower()).split())


def _articles(rng: random.Random) -> list[dict[str, Any]]:
    used: set[str] = {"Oskel", "Verrin", "Calder", "Kestrel"}
    out = []
    for kind in ["town", "town", "lake", "lake", "peak", "peak", "river", "river", "festival", "person", "person",
                 "bridge"]:
        n = _place(rng, used)
        if kind == "town":
            pop, year = rng.randrange(800, 60000, 10), rng.randint(1150, 1890)
            river = _place(rng, used)
            title = n
            facts = {"Population": f"{pop:,}", "Founded": str(year), "River": f"River {river}"}
            body = (f"{n} is a town in the Hollin Hills with a population of about {pop:,}. It was founded in "
                    f"{year} on the banks of the River {river}.")
            q = {"Population": f"{pop:,}", "Founded": str(year)}
        elif kind == "lake":
            depth, area = rng.randint(9, 340), rng.randint(2, 90)
            fish = rng.choice(FISH)
            title = f"Lake {n}"
            facts = {"Maximum depth": f"{depth} metres", "Area": f"{area} square kilometres", "Known for": fish}
            body = (f"Lake {n} is a lake in the Hollin Hills. Its maximum depth is {depth} metres and it covers "
                    f"{area} square kilometres. It is known for the {fish}.")
            q = {"Maximum depth": f"{depth} metres", "Area": f"{area} square kilometres"}
        elif kind == "peak":
            h, y = rng.randint(610, 2990), rng.randint(1790, 1960)
            title = f"Mount {n}"
            facts = {"Height": f"{h:,} metres", "First climbed": str(y), "Range": "Hollin Hills"}
            body = f"Mount {n} rises to {h:,} metres in the Hollin Hills. It was first climbed in {y}."
            q = {"Height": f"{h:,} metres", "First climbed": str(y)}
        elif kind == "river":
            ln = rng.randint(12, 260)
            src = _place(rng, used)
            title = f"River {n}"
            facts = {"Length": f"{ln} kilometres", "Source": f"{src} Moss", "Mouth": "The Hollin estuary"}
            body = f"The River {n} flows {ln} kilometres from {src} Moss to the Hollin estuary."
            q = {"Length": f"{ln} kilometres", "Source": f"{src} Moss"}
        elif kind == "festival":
            day, mon, first = rng.randint(1, 28), rng.choice(MONTHS), rng.randint(1880, 1990)
            title = f"{n} Fair"
            facts = {"Date": f"{day} {mon} every year", "First held": str(first), "Visitors": f"About {rng.randint(2, 80)},000"}
            body = f"The {n} Fair is held on {day} {mon} every year. It was first held in {first}."
            q = {"Date": f"{day} {mon}", "First held": str(first)}
        elif kind == "person":
            first, last = rng.choice(FIRST), rng.choice(LAST)
            born, job = rng.randint(1790, 1950), rng.choice(JOBS)
            title = f"{first} {last}"
            if any(a["title"] == title for a in out):
                title = f"{first} {last} ({job})"
            facts = {"Born": str(born), "Occupation": job.capitalize(), "Home town": n}
            body = f"{first} {last} (born {born}) was a {job} from {n} in the Hollin Hills."
            q = {"Born": str(born), "Occupation": job.capitalize()}
        else:
            y, span = rng.randint(1820, 1975), rng.randint(40, 900)
            title = f"{n} Bridge"
            facts = {"Opened": str(y), "Span": f"{span} metres", "Crosses": "The Hollin estuary"}
            body = f"The {n} Bridge opened in {y}. Its main span is {span} metres long."
            q = {"Opened": str(y), "Span": f"{span} metres"}
        out.append({"slug": _slug(title), "title": title, "kind": kind, "facts": facts, "body": body, "q": q})
    return out


def _codes(rng: random.Random) -> dict[str, str]:
    L = "ABCDEFGHJKLMNPQRSTUVWXYZ"
    return {
        "door": f"{rng.randint(1000, 9999)}",
        "room": f"{rng.choice(['Birch', 'Rowan', 'Alder', 'Hazel', 'Willow'])} {rng.randint(1, 9)}",
        "tracking": f"{rng.choice(L)}{rng.choice(L)}-{rng.randint(10000, 99999)}",
        "coupon": f"{rng.choice(['SAVE', 'HELLO', 'WINTER', 'SPRING', 'TREAT'])}{rng.randint(10, 40)}",
        "wifi": f"{rng.choice(['meadow', 'harbour', 'lantern', 'thistle'])}-{rng.randint(100, 999)}",
        "ref": f"REF{rng.randint(100000, 999999)}",
    }


@functools.lru_cache(maxsize=64)
def build(seed: int) -> dict[str, Any]:
    """The seeded world. Seed 0: empty extras (the original, hand-written world)."""
    if not seed:
        return {"seed": 0, "articles": [], "chat": [], "posts": [], "todos": [], "events": [], "codes": {},
                "senders": {}}
    rng = random.Random(f"obuntu-gym-world-{seed}")
    codes = _codes(rng)
    people = rng.sample(ALL_PEOPLE, 6)
    senders = dict(zip(["door", "room", "tracking", "coupon", "wifi", "ref"], people))
    templates = {
        "door": "The code for the side door is {v}, don't share it around.",
        "room": "We're in meeting room {v} today.",
        "tracking": "Your parcel is on its way, tracking number {v}.",
        "coupon": "Shop has a discount on: use code {v} at checkout.",
        "wifi": "The guest network password is {v}.",
        "ref": "Your booking reference is {v}, keep it handy.",
    }
    t0 = 1765800600.0
    chat = []
    for i, (k, person) in enumerate(senders.items()):
        cid = person.lower().replace(" ", "-")
        chat.append({"contact": cid, "from": person, "text": templates[k].format(v=codes[k]), "ts": t0 + 60 * i,
                     "kind": k})
    posts = [{"author": a, "text": t, "ts": t0 + 30 * i, "mine": False}
             for i, (a, t) in enumerate(zip(rng.sample(ALL_PEOPLE, 4), rng.sample(SOCIAL_TOPICS, 4)))]
    todos = [{"text": t, "done": i == 0, "priority": rng.choice(["Low", "Normal", "High"])}
             for i, t in enumerate(rng.sample(TODO_SEED, 4))]
    events = []
    for t in rng.sample(EVENT_SEED, 3):
        events.append({"title": t, "date": f"2027-{rng.randint(1, 12):02d}-{rng.randint(1, 28):02d}",
                       "time": f"{rng.randint(8, 19):02d}:{rng.choice(['00', '15', '30', '45'])}",
                       "location": rng.choice(PLACES)})
    return {"seed": seed, "articles": _articles(rng), "chat": chat, "posts": posts, "todos": todos,
            "events": events, "codes": codes, "senders": senders}
