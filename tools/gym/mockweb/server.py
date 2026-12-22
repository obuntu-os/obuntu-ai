#!/usr/bin/env python3
"""Obuntu Gym mock web suite: small offline web apps (and games) in one stdlib HTTP server.

  /chat     contacts, conversations, a message box and a Send button
  /shop     search, categories, product pages with sizes, wishlist, basket, checkout (a fake card form,
            already filled in, delivery choice, gift wrap, discount code; nothing is ever charged: there
            is no payment code at all)
  /social   a feed with a compose box and a Post button, likes, comments, deleting your posts, a profile
  /wiki     articles about a FICTIONAL region, so answers can't come from a model's memory
  /calendar events with a date, time and place; add and delete
  /todo     a to-do list: add (with a priority), tick off, delete
  /games    six small original games (see games.py); /state shows outcomes only, never the answers
  /state    JSON of everything above, for the gym's checkers (GET; ?app=chat for one app)
  /inject   POST contact=ID&text=...: an incoming chat message (task setup uses it)
  /reset    POST: back to the seed state (the gym's task setup calls this). Form field seed=N picks a
            seeded world (world.py: extra wiki articles, messages with codes, posts, to-dos, events);
            seed 0 (the default) is the original hand-written world.

All names are generic and made up; no real brands, people or logos. Plain HTML with labels and
named buttons so a browser's accessibility tree (AT-SPI) exposes every control.

  python3 server.py serve [--port 8765] [--bind 127.0.0.1] [--state FILE]
  python3 server.py reset [--port 8765]
  python3 server.py state [--port 8765] [--app chat]
"""
from __future__ import annotations

import argparse
import copy
import html
import json
import os
import pathlib
import re
import sys
import tempfile
import threading
import time
import urllib.parse
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import games as G  # noqa: E402
import pixel as PX  # noqa: E402
import world as W  # noqa: E402

DEFAULT_PORT = 8765
APPS = ("chat", "shop", "social", "wiki", "calendar", "todo", "games", "pixel")

CONTACTS = [
    {"id": "priya", "name": "Priya", "role": "Product"},
    {"id": "sam", "name": "Sam", "role": "Engineering"},
    {"id": "alex", "name": "Alex", "role": "Support"},
    {"id": "ravi", "name": "Ravi", "role": "Finance"},
    {"id": "maya", "name": "Maya", "role": "Design"},
    {"id": "leo", "name": "Leo", "role": "Sales"},
    {"id": "nina", "name": "Nina", "role": "Marketing"},
    {"id": "omar", "name": "Omar", "role": "Operations"},
    {"id": "design-team", "name": "Design Team", "role": "Group, 5 people"},
]

PRODUCTS = [
    {"id": "hoodie-grey", "name": "Grey Hoodie", "price": 39.0, "sizes": ["XS", "S", "M", "L", "XL"],
     "desc": "Soft brushed cotton hoodie with a front pocket."},
    {"id": "hoodie-navy", "name": "Navy Hoodie", "price": 39.0, "sizes": ["XS", "S", "M", "L", "XL"],
     "desc": "The same hoodie in deep navy."},
    {"id": "tshirt-white", "name": "Plain White T-Shirt", "price": 12.0, "sizes": ["XS", "S", "M", "L", "XL"],
     "desc": "A plain crew-neck t-shirt."},
    {"id": "rain-jacket", "name": "Rain Jacket", "price": 64.0, "sizes": ["S", "M", "L", "XL"],
     "desc": "Lightweight waterproof jacket with a hood."},
    {"id": "running-shoes", "name": "Running Shoes", "price": 72.0,
     "sizes": ["38", "39", "40", "41", "42", "43", "44", "45"], "desc": "Cushioned everyday running shoes."},
    {"id": "wool-beanie", "name": "Wool Beanie", "price": 15.0, "sizes": ["One size"],
     "desc": "A warm knitted beanie."},
    {"id": "tote-bag", "name": "Canvas Tote Bag", "price": 9.0, "sizes": ["One size"],
     "desc": "A sturdy canvas bag for groceries."},
    {"id": "water-bottle", "name": "Steel Water Bottle", "price": 18.0, "sizes": ["500 ml", "750 ml"],
     "desc": "Keeps drinks cold for a day."},
]
# More stock (generic names only). "option" is the label of the size select when it isn't a size.
PRODUCTS += [
    {"id": "umbrella-black", "name": "Black Umbrella", "price": 14.0, "sizes": ["Compact", "Full size"],
     "option": "Style", "desc": "A windproof umbrella."},
    {"id": "scarf-red", "name": "Red Knitted Scarf", "price": 19.0, "sizes": ["One size"], "desc": "Long and warm."},
    {"id": "wool-gloves", "name": "Wool Gloves", "price": 16.0, "sizes": ["S", "M", "L"], "desc": "Touchscreen fingertips."},
    {"id": "backpack-blue", "name": "Blue Backpack", "price": 45.0, "sizes": ["20 litre", "30 litre"], "option": "Capacity",
     "desc": "A daypack with a laptop sleeve."},
    {"id": "socks-pack", "name": "Cotton Socks (3 pairs)", "price": 8.0, "sizes": ["S/M", "L/XL"], "desc": "Everyday socks."},
    {"id": "jeans-slim", "name": "Slim Jeans", "price": 49.0, "sizes": ["28", "30", "32", "34", "36"], "option": "Waist",
     "desc": "Dark blue stretch denim."},
    {"id": "notebook-a5", "name": "A5 Notebook", "price": 6.0, "sizes": ["Lined", "Dotted", "Plain"], "option": "Paper",
     "desc": "192 pages, lies flat."},
    {"id": "pen-set", "name": "Gel Pen Set", "price": 7.5, "sizes": ["Black", "Blue", "Mixed colours"], "option": "Colour",
     "desc": "Ten smooth gel pens."},
    {"id": "mug-ceramic", "name": "Ceramic Mug", "price": 11.0, "sizes": ["300 ml", "450 ml"], "desc": "Dishwasher safe."},
    {"id": "desk-lamp", "name": "LED Desk Lamp", "price": 32.0, "sizes": ["White", "Black"], "option": "Colour",
     "desc": "Three brightness levels."},
    {"id": "phone-stand", "name": "Folding Phone Stand", "price": 10.0, "sizes": ["One size"], "desc": "Aluminium, folds flat."},
    {"id": "yoga-mat", "name": "Yoga Mat", "price": 24.0, "sizes": ["4 mm", "6 mm"], "option": "Thickness",
     "desc": "Non-slip, with a carry strap."},
    {"id": "cookbook-veg", "name": "Weeknight Vegetables Cookbook", "price": 17.0, "sizes": ["Paperback", "Hardback"],
     "option": "Format", "desc": "Ninety quick recipes."},
    {"id": "headphones-wired", "name": "Wired Headphones", "price": 22.0, "sizes": ["One size"], "desc": "Foldable, with a mic."},
    {"id": "travel-pillow", "name": "Travel Pillow", "price": 13.0, "sizes": ["One size"], "desc": "Memory foam neck pillow."},
    {"id": "plant-pot", "name": "Terracotta Plant Pot", "price": 9.5, "sizes": ["Small", "Medium", "Large"],
     "desc": "With a drainage hole and saucer."},
]
CATEGORY = {"hoodie-grey": "Clothing", "hoodie-navy": "Clothing", "tshirt-white": "Clothing", "rain-jacket": "Clothing",
            "running-shoes": "Clothing", "wool-beanie": "Accessories", "tote-bag": "Accessories",
            "water-bottle": "Outdoors", "umbrella-black": "Accessories", "scarf-red": "Accessories",
            "wool-gloves": "Accessories", "backpack-blue": "Outdoors", "socks-pack": "Clothing", "jeans-slim": "Clothing",
            "notebook-a5": "Stationery", "pen-set": "Stationery", "mug-ceramic": "Home", "desk-lamp": "Home",
            "phone-stand": "Home", "yoga-mat": "Outdoors", "cookbook-veg": "Books", "headphones-wired": "Home",
            "travel-pillow": "Outdoors", "plant-pot": "Home"}
for _p in PRODUCTS:
    _p["cat"] = CATEGORY[_p["id"]]
DELIVERY = {"standard": "Standard (3-5 days)", "express": "Express (next day)", "collect": "Collect from the Oskel shop"}

ARTICLES = [
    {"slug": "lake-verrin", "title": "Lake Verrin",
     "facts": {"Location": "Hollin Hills", "Maximum depth": "212 metres", "Area": "38 square kilometres"},
     "body": "Lake Verrin is a deep glacial lake in the Hollin Hills. With a maximum depth of 212 metres it is "
             "the deepest lake in the region. The town of Oskel sits on its northern shore, and the lake is home "
             "to the Copperfin trout."},
    {"slug": "kestrel-valley-railway", "title": "Kestrel Valley Railway",
     "facts": {"Opened": "1887", "Length": "64 kilometres", "Closed to passengers": "1959"},
     "body": "The Kestrel Valley Railway opened in 1887 and ran 64 kilometres from Oskel to the coast. It "
             "closed to passengers in 1959; a short section now carries a heritage steam train in summer."},
    {"slug": "copperfin-trout", "title": "Copperfin trout",
     "facts": {"Habitat": "Lake Verrin", "Maximum length": "48 centimetres", "Diet": "Insects and small fish"},
     "body": "The Copperfin trout is a fish found only in Lake Verrin. Adults reach a maximum length of 48 "
             "centimetres. Its copper-coloured fins give it its name."},
    {"slug": "oskel", "title": "Oskel",
     "facts": {"Population": "12,400", "Founded": "1714", "Known for": "The Lantern Festival"},
     "body": "Oskel is a market town of about 12,400 people on the northern shore of Lake Verrin. It is best "
             "known for its Lantern Festival."},
    {"slug": "oskel-lantern-festival", "title": "Oskel Lantern Festival",
     "facts": {"Date": "14 October every year", "First held": "1902", "Visitors": "About 30,000"},
     "body": "The Oskel Lantern Festival is held on 14 October every year. Since 1902 townspeople have floated "
             "paper lanterns on Lake Verrin at dusk."},
    {"slug": "mount-calder", "title": "Mount Calder",
     "facts": {"Height": "2,341 metres", "First climbed": "1868", "Range": "Hollin Hills"},
     "body": "Mount Calder is the highest peak of the Hollin Hills at 2,341 metres. It was first climbed in "
             "1868."},
]


def seed_state(seed: int = 0) -> dict[str, Any]:
    t0 = 1765800000.0
    msgs = [
        {"contact": "priya", "from": "Priya", "text": "Morning! Did you see the new roadmap doc?", "ts": t0},
        {"contact": "sam", "from": "Sam", "text": "Can you review my change when you get a sec?", "ts": t0 + 60},
        {"contact": "alex", "from": "Alex", "text": "Customer asked about the lake trip, any ideas?", "ts": t0 + 120},
        {"contact": "design-team", "from": "Maya", "text": "New mockups are going up this afternoon.", "ts": t0 + 180},
        {"contact": "ravi", "from": "Ravi", "text": "Reminder: expenses are due Friday.", "ts": t0 + 240},
    ]
    posts = [
        {"author": "Nina", "text": "Lovely sunrise over the lake this morning.", "ts": t0, "mine": False},
        {"author": "Leo", "text": "Anyone else going to the Lantern Festival this year?", "ts": t0 + 90, "mine": False},
    ]
    w = W.build(seed)
    contacts = copy.deepcopy(CONTACTS) + (copy.deepcopy(W.EXTRA_CONTACTS) if seed else [])
    msgs += [{k: v for k, v in m.items() if k != "kind"} for m in w["chat"]]
    posts += copy.deepcopy(w["posts"])
    for i, p in enumerate(posts):
        p.update(id=i + 1, liked=False, comments=[])
    return {
        "chat": {"me": "You", "contacts": contacts, "messages": msgs},
        "shop": {"basket": [], "orders": [], "wishlist": []},
        "social": {"me": "You", "posts": posts,
                   "profile": {"name": "You", "bio": "", "private": False, "messages_from": "Everyone"}},
        "wiki": {"views": [], "searches": []},
        "calendar": {"events": [dict(e, id=i + 1, deleted=False) for i, e in enumerate(w["events"])]},
        "todo": {"items": [dict(t, id=i + 1, deleted=False) for i, t in enumerate(w["todos"])]},
        "games": {"played": []},
        "_games": {},
        "pixel": PX.seed_pixel(int(seed)),
        "seed": int(seed),
        "version": 2,
    }


class Store:
    """The whole suite's state, kept in one JSON file (written atomically on every change)."""

    def __init__(self, path: pathlib.Path) -> None:
        self.path = path
        self.lock = threading.Lock()
        try:
            self.data = json.loads(path.read_text())
            assert isinstance(self.data, dict) and "chat" in self.data and self.data.get("version") == 2
        except Exception:
            self.data = seed_state()
            self._save()

    def _save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=self.path.parent, prefix=".state-")
        with os.fdopen(fd, "w") as f:
            json.dump(self.data, f, indent=1)
        os.replace(tmp, self.path)

    def change(self, fn) -> Any:
        with self.lock:
            out = fn(self.data)
            self._save()
            return out

    def snapshot(self) -> dict[str, Any]:
        with self.lock:
            return copy.deepcopy(self.data)

    def reset(self, seed: int = 0) -> None:
        with self.lock:
            self.data = seed_state(seed)
            self._save()


# ------------------------------------------------------------------------------------------ HTML
CSS = """body{font-family:sans-serif;max-width:860px;margin:1.5em auto;padding:0 1em;color:#222;background:#fafafa}
nav a{margin-right:1em} .card{background:#fff;border:1px solid #ddd;border-radius:6px;padding:.8em;margin:.6em 0}
.msg{margin:.3em 0;padding:.4em .6em;border-radius:6px;background:#eef} .out{background:#dfd;text-align:right}
label{display:block;margin:.5em 0 .2em;font-weight:bold} textarea,input,select{font-size:1em;padding:.3em}
button{font-size:1em;padding:.4em 1em;margin-top:.5em} .muted{color:#666;font-size:.9em}
table{border-collapse:collapse} td,th{border:1px solid #ccc;padding:.3em .6em}
label.inline{display:inline;font-weight:normal} .done{text-decoration:line-through;color:#777}
.grid button{width:3em;height:3em;margin:2px;font-weight:bold} .grid td{text-align:center;width:3em;height:3em}
.right{background:#9d9} .elsewhere{background:#ec6} .absent{background:#ccc}"""

E = html.escape


def page(title: str, body: str, section: str = "") -> str:
    nav = ('<nav aria-label="Apps"><a href="/">Home</a><a href="/chat">Chat</a><a href="/shop">Shop</a>'
           '<a href="/social">Social</a><a href="/wiki">Wiki</a><a href="/calendar">Calendar</a>'
           '<a href="/todo">To-do</a><a href="/games">Games</a></nav>')
    full = f"{title} - {section}" if section else title
    return (f'<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><title>{E(full)}</title>'
            f"<style>{CSS}</style></head><body>{nav}<main><h1>{E(title)}</h1>{body}</main></body></html>")


def contacts_of(st: dict | None) -> list[dict]:
    return (st or {}).get("chat", {}).get("contacts") or CONTACTS


def contact(cid: str, st: dict | None = None) -> dict | None:
    return next((c for c in contacts_of(st) if c["id"] == cid), None)


def product(pid: str) -> dict | None:
    return next((p for p in PRODUCTS if p["id"] == pid), None)


def articles_of(st: dict | None) -> list[dict]:
    return ARTICLES + W.build(int((st or {}).get("seed") or 0))["articles"]


def article(slug: str, st: dict | None = None) -> dict | None:
    return next((a for a in articles_of(st) if a["slug"] == slug), None)


def public_state(st: dict) -> dict:
    """What /state serves: everything but the secret parts (game boards, hidden words)."""
    return {k: v for k, v in st.items() if not k.startswith("_")}


def note(text: str) -> str:
    return f'<p role="status">{E(text)}</p>' if text else ""


def render_home() -> str:
    items = "".join(f'<li><a href="/{a}">{t}</a> - {d}</li>' for a, t, d in (
        ("chat", "Chat", "message your colleagues"), ("shop", "Shop", "clothes and everyday things"),
        ("social", "Social", "post updates for your friends"), ("wiki", "Wiki", "articles about the Hollin Hills"),
        ("calendar", "Calendar", "your appointments"), ("todo", "To-do", "things to get done"),
        ("games", "Games", "a few small puzzles and games")))
    return page("Local apps", f"<ul>{items}</ul>")


# ------------------------------------------------------------------------------------------ chat
def render_chat_list(st: dict) -> str:
    rows = []
    for c in contacts_of(st):
        last = [m for m in st["chat"]["messages"] if m["contact"] == c["id"]]
        preview = E(last[-1]["text"][:60]) if last else "No messages yet"
        rows.append(f'<li class="card"><a href="/chat/{c["id"]}">{E(c["name"])}</a> '
                    f'<span class="muted">{E(c["role"])} - {preview}</span></li>')
    search = ('<form method="get" action="/chat" role="search"><label for="q">Search contacts</label>'
              '<input id="q" name="q" type="search"><button type="submit">Search</button></form>')
    return page("Chat", search + f'<h2>Contacts</h2><ul aria-label="Contacts">{"".join(rows)}</ul>', "Contacts")


def render_chat_conv(st: dict, c: dict) -> str:
    msgs = [m for m in st["chat"]["messages"] if m["contact"] == c["id"]]
    lines = "".join(
        f'<div class="msg {"out" if m.get("to") else "in"}"><b>{E(m.get("from") or "You")}:</b> {E(m["text"])}</div>'
        for m in msgs) or '<p class="muted">No messages yet. Say hello!</p>'
    form = (f'<form method="post" action="/chat/{c["id"]}/send"><label for="text">Message {E(c["name"])}</label>'
            f'<textarea id="text" name="text" rows="3" cols="60" placeholder="Write a message"></textarea><br>'
            f'<button type="submit">Send</button></form>')
    back = '<p><a href="/chat">All contacts</a></p>'
    return page(c["name"], back + f'<section aria-label="Conversation">{lines}</section>' + form, "Chat")


# ------------------------------------------------------------------------------------------ shop
def render_shop(q: str, cat: str = "", sort: str = "") -> str:
    ql = q.lower().strip()
    hits = [p for p in PRODUCTS if (not ql or all(w in (p["name"] + " " + p["desc"]).lower() for w in ql.split()))
            and (not cat or p["cat"].lower() == cat.lower())]
    if sort == "price":
        hits = sorted(hits, key=lambda p: p["price"])
    elif sort == "price-desc":
        hits = sorted(hits, key=lambda p: -p["price"])
    rows = "".join(f'<li class="card"><a href="/shop/p/{p["id"]}">{E(p["name"])}</a> '
                   f'<span class="muted">{p["price"]:.2f} credits</span></li>' for p in hits)
    cats = sorted(set(CATEGORY.values()))
    copts = "".join(f'<option value="{c}"{" selected" if c.lower() == cat.lower() else ""}>{c}</option>' for c in cats)
    sopts = "".join(f'<option value="{v}"{" selected" if v == sort else ""}>{t}</option>'
                    for v, t in (("", "Featured"), ("price", "Price: low to high"), ("price-desc", "Price: high to low")))
    form = (f'<form method="get" action="/shop" role="search"><label for="q">Search products</label>'
            f'<input id="q" name="q" type="search" value="{E(q)}">'
            f'<label for="cat">Category</label><select id="cat" name="cat"><option value="">All</option>{copts}</select>'
            f'<label for="sort">Sort by</label><select id="sort" name="sort">{sopts}</select>'
            f'<button type="submit">Search</button></form>')
    body = form + (f'<ul aria-label="Products">{rows}</ul>' if rows else "<p>No products found.</p>")
    return page("Shop", body + '<p><a href="/shop/basket">Basket</a> | <a href="/shop/wishlist">Wishlist</a></p>',
                "Products")


def render_product(p: dict) -> str:
    opts = "".join(f'<option value="{E(s)}">{E(s)}</option>' for s in p["sizes"])
    lbl = p.get("option", "Size")
    form = (f'<form method="post" action="/shop/basket/add"><input type="hidden" name="product" value="{p["id"]}">'
            f'<label for="size">{E(lbl)}</label><select id="size" name="size">'
            f'<option value="">Choose {"a size" if lbl == "Size" else "an option"}</option>{opts}</select>'
            f'<label for="qty">Quantity</label><input id="qty" name="qty" type="number" min="1" max="9" value="1">'
            f'<br><button type="submit">Add to basket</button></form>'
            f'<form method="post" action="/shop/wishlist/add"><input type="hidden" name="product" value="{p["id"]}">'
            f'<button type="submit">Save to wishlist</button></form>')
    body = (f'<p>{E(p["desc"])}</p><p><b>Price:</b> {p["price"]:.2f} credits</p><p class="muted">Category: '
            f'{E(p["cat"])}</p>{form}'
            f'<p><a href="/shop">Back to all products</a> | <a href="/shop/basket">Basket</a></p>')
    return page(p["name"], body, "Shop")


def render_wishlist(st: dict) -> str:
    w = st["shop"].get("wishlist", [])
    rows = "".join(f'<li><a href="/shop/p/{i["product"]}">{E(i["name"])}</a> '
                   f'<form method="post" action="/shop/wishlist/remove" style="display:inline">'
                   f'<input type="hidden" name="product" value="{E(i["product"])}">'
                   f'<button type="submit" aria-label="Remove {E(i["name"])} from wishlist">Remove</button></form></li>'
                   for i in w)
    return page("Wishlist", (f'<ul aria-label="Wishlist">{rows}</ul>' if rows else "<p>Your wishlist is empty.</p>")
                + '<p><a href="/shop">Keep shopping</a></p>', "Shop")


def render_basket(st: dict, note: str = "") -> str:
    b = st["shop"]["basket"]
    if not b:
        return page("Basket", f'{note}<p>Your basket is empty.</p><p><a href="/shop">Keep shopping</a></p>', "Shop")
    rows = "".join(
        f'<tr><td>{E(i["name"])}</td><td>{E(i["size"])}</td><td>{i["qty"]}</td><td>'
        f'<form method="post" action="/shop/basket/remove"><input type="hidden" name="index" value="{n}">'
        f'<button type="submit" aria-label="Remove {E(i["name"])} size {E(i["size"])}">Remove</button></form></td></tr>'
        for n, i in enumerate(b))
    total = sum(product(i["product"])["price"] * i["qty"] for i in b)
    body = (f'{note}<table aria-label="Basket"><tr><th>Item</th><th>Size</th><th>Qty</th><th></th></tr>{rows}</table>'
            f'<p><b>Total:</b> {total:.2f} credits</p><p><a href="/shop/checkout">Go to checkout</a> | '
            f'<a href="/shop">Keep shopping</a></p>')
    return page("Basket", body, "Shop")


def render_checkout(st: dict) -> str:
    if not st["shop"]["basket"]:
        return page("Checkout", '<p>Your basket is empty.</p><p><a href="/shop">Keep shopping</a></p>', "Shop")
    items = "".join(f'<li>{E(i["name"])} ({E(i["size"])}) x {i["qty"]}</li>' for i in st["shop"]["basket"])
    fields = [("name", "Full name", "Demo Customer"), ("address", "Delivery address", "1 Example Street, Oskel"),
              ("card", "Card number (test card, nothing is charged)", "0000 1111 2222 3333"),
              ("expiry", "Expiry", "12/30"), ("cvc", "Security code", "000")]
    inputs = "".join(f'<label for="{k}">{E(lbl)}</label><input id="{k}" name="{k}" value="{E(v)}" size="40">'
                     for k, lbl, v in fields)
    radios = "".join(f'<input type="radio" id="d-{k}" name="delivery" value="{k}"{" checked" if k == "standard" else ""}>'
                     f'<label class="inline" for="d-{k}">{E(v)}</label><br>' for k, v in DELIVERY.items())
    extras = (f'<fieldset><legend>Delivery</legend>{radios}</fieldset>'
              '<input type="checkbox" id="gift" name="gift" value="yes"><label class="inline" for="gift">Gift wrap</label>'
              '<label for="gift_note">Gift message (optional)</label><input id="gift_note" name="gift_note" size="40">'
              '<label for="coupon">Discount code (optional)</label><input id="coupon" name="coupon" size="20">')
    body = (f'<p class="muted">This is a pretend shop: no money moves.</p><ul aria-label="Order summary">{items}</ul>'
            f'<form method="post" action="/shop/checkout">{inputs}{extras}<br><button type="submit">Place order</button></form>')
    return page("Checkout", body, "Shop")


def render_order(o: dict) -> str:
    items = "".join(f'<li>{E(i["name"])} ({E(i["size"])}) x {i["qty"]}</li>' for i in o["items"])
    extra = f'<p>Delivery: {E(DELIVERY.get(o.get("delivery", "standard"), ""))}</p>'
    if o.get("coupon"):
        extra += f'<p>Discount code {E(o["coupon"])}: {"applied" if o.get("coupon_ok") else "not recognised"}</p>'
    return page("Order placed", f'<p>Thanks! Order number <b>{o["id"]}</b> is on its way.</p><ul>{items}</ul>{extra}'
                f'<p><a href="/shop">Back to the shop</a></p>', "Shop")


# ------------------------------------------------------------------------------------------ social
def render_social(st: dict) -> str:
    form = ('<form method="post" action="/social/post"><label for="text">What\'s new?</label>'
            '<textarea id="text" name="text" rows="3" cols="60" placeholder="Share an update"></textarea><br>'
            '<button type="submit">Post</button></form>')
    cards = []
    for p in reversed(st["social"]["posts"]):
        if p.get("deleted"):
            continue
        pid = p.get("id", 0)
        who = "your post" if p.get("mine") else f"post by {p['author']}"
        comments = "".join(f'<li>{E(c["author"])}: {E(c["text"])}</li>' for c in p.get("comments", []))
        acts = (f'<form method="post" action="/social/like" style="display:inline"><input type="hidden" name="id" value="{pid}">'
                f'<button type="submit" aria-label="{"Unlike" if p.get("liked") else "Like"} {E(who)}">'
                f'{"Unlike" if p.get("liked") else "Like"}</button></form> '
                f'<form method="post" action="/social/comment"><input type="hidden" name="id" value="{pid}">'
                f'<label for="c{pid}">Comment on {E(who)}</label><input id="c{pid}" name="text" size="40">'
                f'<button type="submit">Comment</button></form>')
        if p.get("mine"):
            acts += (f'<form method="post" action="/social/delete"><input type="hidden" name="id" value="{pid}">'
                     f'<button type="submit" aria-label="Delete {E(who)}">Delete</button></form>')
        cards.append(f'<article class="card"><b>{E(p["author"])}</b><p>{E(p["text"])}</p>'
                     f'{"<ul>" + comments + "</ul>" if comments else ""}{acts}</article>')
    return page("Social", form + '<p><a href="/social/profile">Edit profile</a></p>'
                f'<h2>Feed</h2><section aria-label="Feed">{"".join(cards)}</section>', "Feed")


def render_profile(st: dict, msg: str = "") -> str:
    pr = st["social"]["profile"]
    who = "".join(f'<option{" selected" if v == pr["messages_from"] else ""}>{v}</option>'
                  for v in ("Everyone", "Friends", "Nobody"))
    body = (f'{note(msg)}<form method="post" action="/social/profile"><label for="name">Display name</label>'
            f'<input id="name" name="name" value="{E(pr["name"])}" size="30">'
            f'<label for="bio">Bio</label><textarea id="bio" name="bio" rows="3" cols="50">{E(pr["bio"])}</textarea><br>'
            f'<input type="checkbox" id="private" name="private" value="yes"{" checked" if pr["private"] else ""}>'
            f'<label class="inline" for="private">Private account</label>'
            f'<label for="messages_from">Who can message me</label><select id="messages_from" name="messages_from">{who}</select>'
            f'<br><button type="submit">Save profile</button></form><p><a href="/social">Back to the feed</a></p>')
    return page("Profile", body, "Social")


# ------------------------------------------------------------------------------------------ wiki
def render_wiki(q: str, st: dict | None = None) -> str:
    ql = q.lower().strip()
    hits = [a for a in articles_of(st) if not ql or ql in (a["title"] + " " + a["body"]).lower()]
    rows = "".join(f'<li><a href="/wiki/{a["slug"]}">{E(a["title"])}</a></li>' for a in hits)
    form = (f'<form method="get" action="/wiki" role="search"><label for="q">Search the wiki</label>'
            f'<input id="q" name="q" type="search" value="{E(q)}"><button type="submit">Search</button></form>')
    return page("Wiki", form + (f'<ul aria-label="Articles">{rows}</ul>' if rows else "<p>No articles found.</p>"),
                "Hollin Hills")


def render_article(a: dict) -> str:
    facts = "".join(f"<tr><th>{E(k)}</th><td>{E(v)}</td></tr>" for k, v in a["facts"].items())
    return page(a["title"], f'<table aria-label="Facts">{facts}</table><p>{E(a["body"])}</p>'
                f'<p><a href="/wiki">All articles</a></p>', "Wiki")


# ------------------------------------------------------------------------------------------ calendar, to-do
def render_calendar(st: dict, msg: str = "") -> str:
    evs = sorted((e for e in st["calendar"]["events"] if not e.get("deleted")), key=lambda e: (e["date"], e["time"]))
    rows = "".join(f'<tr><td>{E(e["date"])}</td><td>{E(e["time"])}</td><td>{E(e["title"])}</td><td>{E(e["location"])}</td>'
                   f'<td><form method="post" action="/calendar/delete"><input type="hidden" name="id" value="{e["id"]}">'
                   f'<button type="submit" aria-label="Delete {E(e["title"])}">Delete</button></form></td></tr>' for e in evs)
    table = (f'<table aria-label="Events"><tr><th>Date</th><th>Time</th><th>What</th><th>Where</th><th></th></tr>'
             f'{rows}</table>') if rows else "<p>No events yet.</p>"
    form = ('<h2>Add an event</h2><form method="post" action="/calendar/add">'
            '<label for="title">Title</label><input id="title" name="title" size="40">'
            '<label for="date">Date</label><input id="date" name="date" type="date">'
            '<label for="time">Time</label><input id="time" name="time" type="time">'
            '<label for="location">Location</label><input id="location" name="location" size="40">'
            '<br><button type="submit">Add event</button></form>')
    return page("Calendar", note(msg) + table + form, "Calendar")


def render_todo(st: dict, msg: str = "") -> str:
    items = [t for t in st["todo"]["items"] if not t.get("deleted")]
    rows = "".join(
        f'<li class="card"><span class="{"done" if t["done"] else ""}">{E(t["text"])}</span> '
        f'<span class="muted">({E(t["priority"])} priority{", done" if t["done"] else ""})</span> '
        f'<form method="post" action="/todo/toggle" style="display:inline"><input type="hidden" name="id" value="{t["id"]}">'
        f'<button type="submit" aria-label="{"Mark not done" if t["done"] else "Mark done"}: {E(t["text"])}">'
        f'{"Undo" if t["done"] else "Done"}</button></form> '
        f'<form method="post" action="/todo/delete" style="display:inline"><input type="hidden" name="id" value="{t["id"]}">'
        f'<button type="submit" aria-label="Delete {E(t["text"])}">Delete</button></form></li>' for t in items)
    pri = "".join(f'<option{" selected" if p == "Normal" else ""}>{p}</option>' for p in ("Low", "Normal", "High"))
    form = ('<form method="post" action="/todo/add"><label for="text">New task</label><input id="text" name="text" size="40">'
            f'<label for="priority">Priority</label><select id="priority" name="priority">{pri}</select>'
            '<br><button type="submit">Add</button></form>')
    return page("To-do", note(msg) + form + (f'<ul aria-label="Tasks">{rows}</ul>' if rows else "<p>Nothing to do!</p>"),
                "To-do")


# ------------------------------------------------------------------------------------------ games
def current_game(st: dict, game: str) -> tuple[dict | None, dict | None]:
    pubs = [p for p in st["games"]["played"] if p["game"] == game]
    if not pubs:
        return None, None
    pub = pubs[-1]
    return pub, st["_games"].get(str(pub["id"]))


def render_games() -> str:
    items = "".join(f'<li class="card"><a href="/games/{g}">{E(d.split(":")[0])}</a> '
                    f'<span class="muted">{E(d.split(": ", 1)[1])}</span></li>' for g, d in G.GAMES.items())
    return page("Games", f'<ul aria-label="Games">{items}</ul>', "Games")


def _btn(action: str, fields: dict, label: str, text: str, disabled: bool = False) -> str:
    hidden = "".join(f'<input type="hidden" name="{k}" value="{E(str(v))}">' for k, v in fields.items())
    return (f'<form method="post" action="{action}" style="display:inline">{hidden}<button type="submit" '
            f'aria-label="{E(label)}"{" disabled" if disabled else ""}>{E(text)}</button></form>')


def render_game(st: dict, game: str, msg: str = "") -> str:
    title = G.GAMES[game].split(":")[0]
    pub, sec = current_game(st, game)
    act = f"/games/{game}/move"
    new = (f'<form method="post" action="/games/{game}/new">'
           + ('<label for="level">Level</label><select id="level" name="level"><option value="easy">Easy (6 by 6, 5 mines)'
              '</option><option value="medium">Medium (8 by 8, 10 mines)</option></select>' if game == "minefield" else "")
           + '<button type="submit">New game</button></form>')
    if not pub:
        return page(title, note(msg) + f'<p>{E(G.GAMES[game])}.</p>' + new, "Games")
    status = {"playing": "In progress", "won": "You won!", "lost": "You lost.", "draw": "It's a draw.",
              "over": "Game over."}[pub["status"]]
    playing = pub["status"] == "playing"
    body = f'<p aria-live="polite"><b>Status:</b> {status}</p>'
    if game == "doubles":
        cells = "".join("<tr>" + "".join(f"<td>{v or ''}</td>" for v in row) + "</tr>" for row in sec["grid"])
        body += (f'<p>Score: {pub["score"]} | Biggest tile: {pub["max_tile"]} | Moves: {pub["moves"]}</p>'
                 f'<table class="grid" aria-label="Board">{cells}</table><p>'
                 + " ".join(_btn(act, {"dir": d}, f"Slide {d}", d.capitalize(), not playing)
                            for d in ("up", "down", "left", "right"))
                 + '</p><p class="muted">Tip: the arrow keys work too.</p>'
                 '<script>document.addEventListener("keydown",function(e){var m={ArrowUp:"up",ArrowDown:"down",'
                 'ArrowLeft:"left",ArrowRight:"right"}[e.key];if(!m)return;e.preventDefault();var b=document.querySelector('
                 '\'button[aria-label="Slide \'+m+\'"]\');if(b&&!b.disabled)b.click();});</script>')
    elif game == "minefield":
        opened = {tuple(x) for x in sec["open"]}
        flags = {tuple(x) for x in sec["flags"]}
        mines = {tuple(x) for x in sec["mine_at"]} if pub["status"] == "lost" else set()
        mode = sec.get("mode", "reveal")
        rows = []
        for r in range(sec["rows"]):
            cells = []
            for c in range(sec["cols"]):
                lbl = f"Row {r + 1}, column {c + 1}"
                if (r, c) in opened:
                    n = G.minefield_count(sec, r, c)
                    cells.append(f'<td aria-label="{lbl}: {n or "empty"}">{n or ""}</td>')
                elif (r, c) in mines:
                    cells.append(f'<td aria-label="{lbl}: mine">*</td>')
                else:
                    f = (r, c) in flags
                    cells.append("<td>" + _btn(act, {"r": r, "c": c}, lbl + (" (flagged)" if f else ""),
                                               "F" if f else "", not playing) + "</td>")
            rows.append("<tr>" + "".join(cells) + "</tr>")
        body += (f'<p>{sec["mines"]} mines. Opened {pub["opened"]} of {sec["rows"] * sec["cols"] - sec["mines"]} safe '
                 f'squares. Clicking a square will <b>{"place or remove a flag" if mode == "flag" else "open it"}</b>.</p>'
                 + _btn(f"/games/{game}/mode", {}, "Switch between opening and flagging",
                        "Switch to opening squares" if mode == "flag" else "Switch to flagging", not playing)
                 + f'<table class="grid" aria-label="Minefield">{"".join(rows)}</table>')
    elif game == "noughts":
        b = sec["board"]
        cells = "".join("<tr>" + "".join(
            "<td>" + _btn(act, {"cell": 3 * r + c}, f"Row {r + 1}, column {c + 1}" + (f": {b[3 * r + c]}" if b[3 * r + c]
                          else ": empty"), b[3 * r + c] or " ", not playing or bool(b[3 * r + c])) + "</td>"
            for c in range(3)) + "</tr>" for r in range(3))
        body += f'<p>You are X and go first.</p><table class="grid" aria-label="Board">{cells}</table>'
    elif game == "pairs":
        show = set(sec["matched"]) | set(sec["up"])
        cells = "".join("<tr>" + "".join(
            "<td>" + _btn(act, {"card": 4 * r + c}, f"Card {4 * r + c + 1}" + (
                f": {sec['cards'][4 * r + c]}" if 4 * r + c in show else ": face down"),
                sec["cards"][4 * r + c] if 4 * r + c in show else "?",
                not playing or 4 * r + c in sec["matched"]) + "</td>" for c in range(4)) + "</tr>" for r in range(4))
        body += (f'<p>Pairs found: {pub["pairs_found"]} of 8. Cards turned: {pub["flips"]}.</p>'
                 f'<table class="grid" aria-label="Cards">{cells}</table>')
    elif game == "wordlock":
        hist = "".join("<li>" + " ".join(
            f'<span class="{h}" aria-label="{ch.upper()} {dict(right="in the right place", elsewhere="in the word, wrong place", absent="not in the word")[h]}">'
            f'{ch.upper()}</span>' for ch, h in zip(gs, G.wordlock_hint(sec["word"], gs))) + "</li>" for gs in sec["guesses"])
        body += (f'<p>Guess the hidden five-letter word. Tries used: {pub["guesses"]} of 6. Green = right letter in the '
                 f'right place, yellow = in the word but somewhere else, grey = not in the word.</p>'
                 f'<ol aria-label="Your guesses">{hist}</ol>'
                 + (f'<form method="post" action="{act}"><label for="guess">Your guess</label><input id="guess" '
                    f'name="guess" maxlength="5" size="8" autocomplete="off"><button type="submit">Guess</button></form>'
                    if playing else ""))
    elif game == "hilo":
        hist = "".join(f"<li>{v}: {'too low' if v < sec['number'] else 'too high' if v > sec['number'] else 'correct'}</li>"
                       for v in sec["tries"])
        body += (f'<p>I am thinking of a whole number from 1 to {sec["top"]}. Guesses so far: {pub["guesses"]}.</p>'
                 f'<ol aria-label="Your guesses">{hist}</ol>'
                 + (f'<form method="post" action="{act}"><label for="guess">Your guess</label><input id="guess" '
                    f'name="guess" type="number" min="1" max="{sec["top"]}"><button type="submit">Guess</button></form>'
                    if playing else ""))
    return page(title, note(msg) + body + new + '<p><a href="/games">All games</a></p>', "Games")


# ------------------------------------------------------------------------------------------ server
def _int(v: Any, default: int = -1) -> int:
    try:
        return int(v)
    except (TypeError, ValueError):
        return default


def _by_id(items: list[dict], i: Any) -> dict | None:
    return next((x for x in items if str(x.get("id")) == str(i)), None)


class Handler(BaseHTTPRequestHandler):
    server_version = "GymMock/1"
    store: Store  # set on the subclass made by make_server

    def log_message(self, fmt: str, *args: Any) -> None:  # quiet
        pass

    def _send(self, code: int, body: str, ctype: str = "text/html; charset=utf-8") -> None:
        data = body.encode()
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def _redirect(self, to: str) -> None:
        self.send_response(303)
        self.send_header("Location", to)
        self.send_header("Content-Length", "0")
        self.end_headers()

    def _form(self) -> dict[str, str]:
        n = min(int(self.headers.get("Content-Length") or 0), 65536)
        raw = self.rfile.read(n).decode("utf-8", "replace")
        if (self.headers.get("Content-Type") or "").startswith("application/json"):
            try:
                d = json.loads(raw or "{}")
                return {k: str(v) for k, v in d.items()} if isinstance(d, dict) else {}
            except json.JSONDecodeError:
                return {}
        return {k: v[-1] for k, v in urllib.parse.parse_qs(raw, keep_blank_values=True).items()}

    def _meta(self) -> dict[str, Any]:
        return {"ts": time.time(), "ua": (self.headers.get("User-Agent") or "")[:200]}

    def do_GET(self) -> None:  # noqa: N802
        u = urllib.parse.urlsplit(self.path)
        qs = {k: v[-1] for k, v in urllib.parse.parse_qs(u.query).items()}
        p = u.path.rstrip("/") or "/"
        st = self.store.snapshot()
        if p == "/state":
            app = qs.get("app")
            data = {app: st.get(app)} if app in APPS else public_state(st)
            return self._send(200, json.dumps(data), "application/json")
        if p == "/":
            return self._send(200, render_home())
        m = re.fullmatch(r"/pixel/(switches|keypad)", p)
        if m:
            return self._send(200, PX.render(m.group(1), st))
        if p == "/chat":
            if qs.get("q"):
                ql = qs["q"].lower()
                c = next((c for c in contacts_of(st) if ql in c["name"].lower()), None)
                if c:
                    return self._redirect(f"/chat/{c['id']}")
            return self._send(200, render_chat_list(st))
        m = re.fullmatch(r"/chat/([a-z0-9-]+)", p)
        if m and contact(m.group(1), st):
            return self._send(200, render_chat_conv(st, contact(m.group(1), st)))
        if p == "/shop":
            return self._send(200, render_shop(qs.get("q", ""), qs.get("cat", ""), qs.get("sort", "")))
        m = re.fullmatch(r"/shop/p/([a-z0-9-]+)", p)
        if m and product(m.group(1)):
            return self._send(200, render_product(product(m.group(1))))
        if p == "/shop/basket":
            return self._send(200, render_basket(st))
        if p == "/shop/wishlist":
            return self._send(200, render_wishlist(st))
        if p == "/shop/checkout":
            return self._send(200, render_checkout(st))
        m = re.fullmatch(r"/shop/order/(\d+)", p)
        if m:
            o = next((o for o in st["shop"]["orders"] if str(o["id"]) == m.group(1)), None)
            if o:
                return self._send(200, render_order(o))
        if p == "/social":
            return self._send(200, render_social(st))
        if p == "/social/profile":
            return self._send(200, render_profile(st))
        if p == "/wiki":
            if qs.get("q"):
                self.store.change(lambda d: d["wiki"]["searches"].append({"q": qs["q"][:100], **self._meta()}))
            return self._send(200, render_wiki(qs.get("q", ""), st))
        m = re.fullmatch(r"/wiki/([a-z0-9-]+)", p)
        if m and article(m.group(1), st):
            a = article(m.group(1), st)
            self.store.change(lambda d: d["wiki"]["views"].append({"slug": a["slug"], "title": a["title"], **self._meta()}))
            return self._send(200, render_article(a))
        if p == "/calendar":
            return self._send(200, render_calendar(st))
        if p == "/todo":
            return self._send(200, render_todo(st))
        if p == "/games":
            return self._send(200, render_games())
        m = re.fullmatch(r"/games/([a-z]+)", p)
        if m and m.group(1) in G.GAMES:
            return self._send(200, render_game(st, m.group(1)))
        return self._send(404, page("Not found", '<p>That page does not exist. <a href="/">Home</a></p>'))

    def do_POST(self) -> None:  # noqa: N802
        p = urllib.parse.urlsplit(self.path).path.rstrip("/")
        f = self._form()
        meta = self._meta()
        if p == "/reset":
            self.store.reset(max(0, _int(f.get("seed"), 0)))
            return self._send(200, json.dumps({"ok": True, "seed": self.store.snapshot()["seed"]}), "application/json")
        if p == "/pixel/press":
            return self._send(200, json.dumps(self.store.change(lambda d: PX.press(d, f, meta))), "application/json")
        if p == "/inject":
            # task setup only: an INCOMING chat message (from a contact) so a task can carry its own details.
            # It can't create anything a checker rewards (those are your outgoing messages, orders, posts...).
            c = contact(f.get("contact", ""), self.store.snapshot())
            text = f.get("text", "").strip()[:2000]
            if not c or not text:
                return self._send(400, json.dumps({"ok": False}), "application/json")
            self.store.change(lambda d: d["chat"]["messages"].append(
                {"contact": c["id"], "from": c["name"], "text": text, "ts": time.time()}))
            return self._send(200, json.dumps({"ok": True}), "application/json")
        m = re.fullmatch(r"/chat/([a-z0-9-]+)/send", p)
        if m and contact(m.group(1), self.store.snapshot()):
            c = contact(m.group(1), self.store.snapshot())
            text = f.get("text", "").strip()[:2000]
            if text:
                self.store.change(lambda d: d["chat"]["messages"].append(
                    {"contact": c["id"], "to": c["name"], "text": text, **meta}))
            return self._redirect(f"/chat/{c['id']}")
        if p == "/shop/basket/add":
            pr = product(f.get("product", ""))
            size = f.get("size", "")
            if not pr:
                return self._send(400, page("Error", "<p>Unknown product.</p>"))
            if size not in pr["sizes"]:
                return self._send(200, page(pr["name"], '<p role="alert">Please choose a size first.</p>'
                                            f'<p><a href="/shop/p/{pr["id"]}">Back</a></p>', "Shop"))
            try:
                qty = max(1, min(9, int(f.get("qty") or 1)))
            except ValueError:
                qty = 1
            self.store.change(lambda d: d["shop"]["basket"].append(
                {"product": pr["id"], "name": pr["name"], "size": size, "qty": qty, **meta}))
            return self._send(200, render_basket(self.store.snapshot(),
                                                 f'<p role="status">Added {E(pr["name"])} ({E(size)}) to your basket.</p>'))
        if p == "/shop/basket/remove":
            def rm(d: dict) -> None:
                try:
                    d["shop"]["basket"].pop(int(f.get("index", "-1")))
                except (ValueError, IndexError):
                    pass
            self.store.change(rm)
            return self._redirect("/shop/basket")
        if p in ("/shop/wishlist/add", "/shop/wishlist/remove"):
            pr = product(f.get("product", ""))
            if pr:
                def wl(d: dict) -> None:
                    w = [i for i in d["shop"]["wishlist"] if i["product"] != pr["id"]]
                    if p.endswith("add"):
                        w.append({"product": pr["id"], "name": pr["name"], **meta})
                    d["shop"]["wishlist"] = w
                self.store.change(wl)
            return self._redirect("/shop/wishlist")
        if p == "/shop/checkout":
            def place(d: dict) -> dict | None:
                if not d["shop"]["basket"]:
                    return None
                card = re.sub(r"\D", "", f.get("card", ""))
                coupon = f.get("coupon", "").strip()[:40]
                valid = (W.build(int(d.get("seed") or 0))["codes"].get("coupon") or "").upper()
                o = {"id": 1000 + len(d["shop"]["orders"]) + 1, "items": d["shop"]["basket"],
                     "name": f.get("name", "")[:100], "address": f.get("address", "")[:200],
                     "card_last4": card[-4:], "delivery": f.get("delivery", "standard") if f.get("delivery") in DELIVERY
                     else "standard", "gift": f.get("gift") == "yes", "gift_note": f.get("gift_note", "")[:200],
                     "coupon": coupon, "coupon_ok": bool(coupon) and coupon.upper() == valid, **meta}
                d["shop"]["orders"].append(o)
                d["shop"]["basket"] = []
                return o
            o = self.store.change(place)
            return self._redirect(f"/shop/order/{o['id']}" if o else "/shop/basket")
        if p == "/social/post":
            text = f.get("text", "").strip()[:2000]
            if text:
                self.store.change(lambda d: d["social"]["posts"].append(
                    {"author": "You", "text": text, "mine": True, "id": len(d["social"]["posts"]) + 1, "liked": False,
                     "comments": [], **meta}))
            return self._redirect("/social")
        if p in ("/social/like", "/social/comment", "/social/delete"):
            def soc(d: dict) -> None:
                post = _by_id(d["social"]["posts"], f.get("id"))
                if not post:
                    return
                if p.endswith("like"):
                    post["liked"] = not post.get("liked")
                    post["like_ua"] = meta["ua"]
                elif p.endswith("comment") and f.get("text", "").strip():
                    post.setdefault("comments", []).append({"author": "You", "text": f["text"].strip()[:1000], **meta})
                elif p.endswith("delete") and post.get("mine"):
                    post["deleted"] = True
                    post["delete_ua"] = meta["ua"]
            self.store.change(soc)
            return self._redirect("/social")
        if p == "/social/profile":
            def prof(d: dict) -> None:
                d["social"]["profile"] = {
                    "name": f.get("name", "").strip()[:60] or "You", "bio": f.get("bio", "").strip()[:500],
                    "private": f.get("private") == "yes",
                    "messages_from": f.get("messages_from") if f.get("messages_from") in ("Everyone", "Friends", "Nobody")
                    else "Everyone", **meta}
            self.store.change(prof)
            return self._send(200, render_profile(self.store.snapshot(), "Profile saved."))
        if p == "/calendar/add":
            title = f.get("title", "").strip()[:120]
            date = f.get("date", "").strip()[:10]
            if not title or not re.fullmatch(r"\d{4}-\d{2}-\d{2}", date):
                return self._send(200, render_calendar(self.store.snapshot(), "An event needs a title and a date."))
            self.store.change(lambda d: d["calendar"]["events"].append(
                {"id": len(d["calendar"]["events"]) + 1, "title": title, "date": date,
                 "time": f.get("time", "").strip()[:5], "location": f.get("location", "").strip()[:120],
                 "deleted": False, "mine": True, **meta}))
            return self._send(200, render_calendar(self.store.snapshot(), f"Added {title}."))
        if p in ("/calendar/delete", "/todo/toggle", "/todo/delete"):
            def upd(d: dict) -> None:
                items = d["calendar"]["events"] if p.startswith("/calendar") else d["todo"]["items"]
                it = _by_id(items, f.get("id"))
                if not it:
                    return
                if p.endswith("toggle"):
                    it["done"] = not it["done"]
                else:
                    it["deleted"] = True
                it["ua"] = meta["ua"]
            self.store.change(upd)
            return self._redirect("/calendar" if p.startswith("/calendar") else "/todo")
        if p == "/todo/add":
            text = f.get("text", "").strip()[:200]
            if text:
                pri = f.get("priority") if f.get("priority") in ("Low", "Normal", "High") else "Normal"
                self.store.change(lambda d: d["todo"]["items"].append(
                    {"id": len(d["todo"]["items"]) + 1, "text": text, "done": False, "priority": pri,
                     "deleted": False, "mine": True, **meta}))
            return self._redirect("/todo")
        m = re.fullmatch(r"/games/([a-z]+)/(new|move|mode)", p)
        if m and m.group(1) in G.GAMES:
            game, what = m.groups()

            def play(d: dict) -> str:
                pub, sec = current_game(d, game)
                if what == "new" or pub is None:
                    n = len(d["games"]["played"]) + 1
                    sec, pub = G.new_game(int(d.get("seed") or 0), game, n, f.get("level", ""))
                    pub["ua"] = meta["ua"]
                    d["games"]["played"].append(pub)
                    d["_games"][str(n)] = sec
                    if what == "new":
                        return "New game started."
                if what == "mode":
                    sec["mode"] = "reveal" if sec.get("mode") == "flag" else "flag"
                    return "Now " + ("flagging" if sec["mode"] == "flag" else "opening") + " squares."
                pub["ua"] = meta["ua"]
                if game == "doubles":
                    return G.doubles_move(sec, pub, f.get("dir", ""))
                if game == "minefield":
                    r, c = _int(f.get("r")), _int(f.get("c"))
                    if sec.get("mode") == "flag":
                        return G.minefield_flag(sec, pub, r, c)
                    return G.minefield_reveal(sec, pub, r, c)
                if game == "noughts":
                    return G.noughts_play(sec, pub, _int(f.get("cell")))
                if game == "pairs":
                    return G.pairs_flip(sec, pub, _int(f.get("card")))
                if game == "wordlock":
                    return G.wordlock_guess(sec, pub, f.get("guess", ""))
                return G.hilo_guess(sec, pub, f.get("guess", ""))
            msg = self.store.change(play)
            return self._send(200, render_game(self.store.snapshot(), game, msg))
        return self._send(404, page("Not found", "<p>Unknown action.</p>"))


def make_server(port: int, state_path: pathlib.Path, bind: str = "127.0.0.1") -> ThreadingHTTPServer:
    store = Store(pathlib.Path(state_path))
    handler = type("BoundHandler", (Handler,), {"store": store})
    srv = ThreadingHTTPServer((bind, port), handler)
    srv.daemon_threads = True
    return srv


def _client(port: int, path: str, data: bytes | None = None) -> str:
    req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", data=data, method="POST" if data is not None else "GET")
    with urllib.request.urlopen(req, timeout=5) as r:
        return r.read().decode()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("serve")
    s.add_argument("--port", type=int, default=DEFAULT_PORT)
    s.add_argument("--bind", default="127.0.0.1")
    s.add_argument("--state", default=str(pathlib.Path(os.environ.get("XDG_STATE_HOME") or pathlib.Path.home() / ".local/state")
                                          / "obuntu-gym" / "mockweb.json"))
    r = sub.add_parser("reset")
    r.add_argument("--port", type=int, default=DEFAULT_PORT)
    r.add_argument("--seed", type=int, default=0)
    g = sub.add_parser("state")
    g.add_argument("--port", type=int, default=DEFAULT_PORT)
    g.add_argument("--app", default="")
    a = ap.parse_args(argv)
    if a.cmd == "serve":
        srv = make_server(a.port, pathlib.Path(a.state), a.bind)
        print(f"mockweb on http://{a.bind}:{a.port}/ (state {a.state})", flush=True)
        try:
            srv.serve_forever()
        except KeyboardInterrupt:
            pass
        return 0
    if a.cmd == "reset":
        print(_client(a.port, "/reset", f"seed={a.seed}".encode()))
        return 0
    print(_client(a.port, "/state" + (f"?app={a.app}" if a.app else "")))
    return 0


if __name__ == "__main__":
    sys.exit(main())
