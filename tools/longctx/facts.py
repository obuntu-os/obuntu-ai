"""Planted facts and questions for long-context recall tests. Pure Python, seeded.

Five kinds, easy to hard:
  unique      one distinctive sentence, asked in its own words (the usual "needle" test)
  update      the same fact changes three times; only the last value is right
  paraphrase  the question shares no content word with the fact
  twohop      the answer needs two sentences planted far apart
  count       how many times something happened; every mention is needed
"""
import random
import re

KINDS = ("unique", "update", "paraphrase", "twohop", "count")
CAPITALS = [("Oslo", "Norway"), ("Lima", "Peru"), ("Cairo", "Egypt"), ("Vienna", "Austria"), ("Hanoi", "Vietnam"),
            ("Nairobi", "Kenya"), ("Lisbon", "Portugal"), ("Ankara", "Turkey"), ("Warsaw", "Poland"), ("Dublin", "Ireland")]
JOBS = [("physician", "doctor"), ("attorney", "lawyer"), ("schoolmaster", "teacher"), ("aviator", "pilot"), ("cobbler", "shoemaker")]
ADJ = "amber brisk copper dusky eager frosty gilded hollow ivory jagged".split()
NOUN = "anvil beacon cistern dynamo easel furnace gantry hopper incubator jigsaw".split()


def word(rng, used):
    """A made-up capitalised word, so the model cannot know or guess it."""
    while True:
        w = "".join(rng.choice("bdfgklmnprstvz") + rng.choice("aeiou") for _ in range(3)).capitalize()
        if w not in used:
            used.add(w)
            return w


def make(n, seed=0):
    """n questions of each kind: {kind, facts (in the order they must appear), question, answer}."""
    if n > 50:
        raise ValueError("n is at most 50: the paraphrase pairs run out")
    rng, used, out = random.Random(seed), set(), []
    code = lambda: str(rng.randrange(10000, 99999))
    things = [f"{a} {b}" for a in ADJ for b in NOUN]
    people = [(c, j) for c in CAPITALS for j in JOBS]
    rng.shuffle(things)
    rng.shuffle(people)
    for i in range(n):
        t, a = things[i], code()
        out.append(dict(kind="unique", facts=[f"The access code for the {t} is {a}."],
                        question=f"What is the access code for the {t}?", answer=a))
        t, v = things[50 + i], [code() for _ in range(3)]
        out.append(dict(kind="update", facts=[f"The access code for the {t} was changed to {x}." for x in v],
                        question=f"What is the current access code for the {t}?", answer=v[-1]))
        ((city, country), (j1, j2)), a = people[i], word(rng, used)
        out.append(dict(kind="paraphrase", facts=[f"A {j1} living in {city} named the parrot {a}."],
                        question=f"What is the pet bird of the {j2} from {country}'s capital called?", answer=a))
        room, key, a = word(rng, used), word(rng, used), word(rng, used)
        out.append(dict(kind="twohop", facts=[f"The {room} vault opens only with the key called {key}.",
                                              f"The key called {key} is kept by {a}."],
                        question=f"Who keeps the key that opens the {room} vault?", answer=a))
        who, k = word(rng, used), rng.randrange(3, 10)
        out.append(dict(kind="count", facts=[f"Courier {who} delivered a parcel to {word(rng, used)}." for _ in range(k)],
                        question=f"How many parcels did courier {who} deliver? Answer with a number.", answer=str(k)))
    return out


def plant(sentences, items, rng):
    """Insert every fact at a random place, keeping each item's own facts in order."""
    spots = [[] for _ in range(len(sentences) + 1)]
    for it in items:
        for pos, f in zip(sorted(rng.randrange(len(spots)) for _ in it["facts"]), it["facts"]):
            spots[pos].append(f)
    out = []
    for i, extra in enumerate(spots):
        out += extra
        if i < len(sentences):
            out.append(sentences[i])
    return out


NUMBERS = {w: str(i) for i, w in enumerate("zero one two three four five six seven eight nine ten eleven twelve".split())}


def correct(item, reply):
    """Counts: the first number must match. Others: the answer must be there and, for updates, no old value."""
    if item["kind"] == "count":
        m = re.search(r"\d+|\b(?:" + "|".join(NUMBERS) + r")\b", reply.lower())
        return bool(m) and NUMBERS.get(m[0], m[0]) == item["answer"]
    if item["kind"] == "update" and len(set(re.findall(r"\d{5}", reply))) > 1:
        return False
    return re.search(r"\b" + item["answer"].lower() + r"\b", reply.lower()) is not None
