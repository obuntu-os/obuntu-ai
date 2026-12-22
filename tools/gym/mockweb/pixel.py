"""Pure-pixel mock apps: everything is drawn on one <canvas>, so no accessibility tree or DOM names the controls.

They stand in for canvas apps, games and Electron apps without accessibility, where an agent has only the picture:
  /pixel/switches   Home Panel: a dozen labelled devices, each with a small on/off toggle (32x16 px)
  /pixel/keypad     Door Keypad: 30 px keys (sometimes scrambled), Clear and OK; OK records the code entered
Layout (order, positions, scrambling) comes from the world seed, so it moves between tasks. The page talks to
the server with fetch() from the browser (its User-Agent is recorded like every other mock write).
State (`GET /state?app=pixel`): {"switches": [{"name", "on", "ua", "ts"}], "codes": [{"code", "ua", "ts"}]}.
"""
from __future__ import annotations

import html
import json
import random
from typing import Any

DEVICES = ["Porch light", "Hall lamp", "Kitchen fan", "Garden pump", "Desk lamp", "Heater", "Bedroom light",
           "Garage door", "Coffee maker", "Fish tank", "Hot water", "Printer", "Patio heater", "Bath fan",
           "Loft light", "Doorbell chime"]
CANVAS_W, CANVAS_H = 900, 560


def _rng(seed: int, what: str) -> random.Random:
    return random.Random(f"pixel:{what}:{seed}")


def switches_layout(seed: int) -> list[dict[str, Any]]:
    """12 devices in 2-3 columns; each a label and a 32x16 toggle to its right (offset varies)."""
    r = _rng(seed, "switches")
    names = r.sample(DEVICES, 12)
    cols = r.choice([2, 3])
    col_w = (CANVAS_W - 60) // cols
    rows = (len(names) + cols - 1) // cols
    row_h = min(64, (CANVAS_H - 110) // rows)
    out = []
    for i, n in enumerate(names):
        c, row = i % cols, i // cols
        x = 30 + c * col_w + r.randint(0, 20)
        y = 90 + row * row_h + r.randint(0, 8)
        out.append({"name": n, "lx": x, "ly": y + 12, "tx": x + r.randint(150, min(200, col_w - 50)), "ty": y, "tw": 32, "th": 16})
    return out


KEYS = ["1", "2", "3", "4", "5", "6", "7", "8", "9", "Clear", "0", "OK"]


def keypad_layout(seed: int) -> dict[str, Any]:
    r = _rng(seed, "keypad")
    digits = [str(d) for d in range(10)]
    scrambled = r.random() < 0.4
    if scrambled:
        r.shuffle(digits)
    labels = digits[1:10] + ["Clear", digits[0], "OK"] if not scrambled else digits[:9] + ["Clear", digits[9], "OK"]
    ox, oy = r.randint(80, 560), r.randint(150, 300)
    gap = r.choice([6, 8, 10])
    keys = []
    for i, lab in enumerate(labels):
        c, row = i % 3, i // 3
        w = 30 if lab not in ("Clear", "OK") else 44
        keys.append({"label": lab, "x": ox + c * (44 + gap) + (44 - w) // 2, "y": oy + row * (30 + gap), "w": w, "h": 30})
    return {"keys": keys, "scrambled": scrambled, "display": [ox, oy - 52, 3 * 44 + 2 * gap, 36]}


def seed_pixel(seed: int) -> dict[str, Any]:
    return {"switches": [{"name": s["name"], "on": False, "ua": "", "ts": 0.0} for s in switches_layout(seed)],
            "codes": []}


def press(st: dict[str, Any], form: dict[str, str], meta: dict[str, Any]) -> dict[str, Any]:
    """One click from the page. switches: {"app": "switches", "name": N}; keypad: {"app": "keypad", "code": "1234"}."""
    px = st.setdefault("pixel", seed_pixel(int(st.get("seed") or 0)))
    if form.get("app") == "switches":
        sw = next((s for s in px["switches"] if s["name"] == form.get("name")), None)
        if sw is not None:
            sw.update(on=not sw["on"], ua=meta["ua"], ts=meta["ts"])
    elif form.get("app") == "keypad":
        code = "".join(ch for ch in str(form.get("code", "")) if ch.isdigit())[:12]
        px["codes"].append({"code": code, "ua": meta["ua"], "ts": meta["ts"]})
    return public(px)


def public(px: dict[str, Any]) -> dict[str, Any]:
    return {"switches": [{"name": s["name"], "on": s["on"]} for s in px["switches"]], "codes": len(px["codes"])}


_PAGE = """<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><title>{title}</title>
<style>html,body{{margin:0;background:#20232a}} canvas{{display:block;margin:24px auto;background:#f4f1ea;
border-radius:8px;cursor:default}}</style></head><body>
<canvas id="c" width="{w}" height="{h}" aria-hidden="true"></canvas>
<script>
const APP = {app}, L = {layout};
let S = {state}, typed = "", msg = "";
const cv = document.getElementById("c"), g = cv.getContext("2d");
function send(body) {{
  return fetch("/pixel/press", {{method: "POST", headers: {{"Content-Type": "application/json"}},
                                body: JSON.stringify(body)}}).then(r => r.json()).then(s => {{ S = s; draw(); }});
}}
function txt(t, x, y, size, col, align) {{
  g.fillStyle = col || "#222"; g.font = (size || 14) + "px sans-serif"; g.textAlign = align || "left";
  g.textBaseline = "middle"; g.fillText(t, x, y);
}}
function draw() {{
  g.clearRect(0, 0, cv.width, cv.height);
  if (APP === "switches") {{
    txt("Home Panel", 30, 40, 24, "#333");
    txt("Tap a switch to turn a device on or off.", 30, 66, 13, "#666");
    for (const s of L) {{
      const on = (S.switches.find(v => v.name === s.name) || {{}}).on;
      txt(s.name, s.lx, s.ly, 14);
      g.fillStyle = on ? "#3a8f4b" : "#b9b4a8";
      g.beginPath(); g.roundRect(s.tx, s.ty + 4, s.tw, s.th, 8); g.fill();
      g.fillStyle = "#fff"; g.beginPath();
      g.arc(on ? s.tx + s.tw - 8 : s.tx + 8, s.ty + 4 + s.th / 2, 6, 0, 7); g.fill();
      txt(on ? "on" : "off", s.tx + s.tw + 8, s.ty + 4 + s.th / 2, 11, "#777");
    }}
  }} else {{
    txt("Door Keypad", 30, 40, 24, "#333");
    txt("Enter the code, then press OK.", 30, 66, 13, "#666");
    const d = L.display;
    g.fillStyle = "#fff"; g.fillRect(d[0], d[1], d[2], d[3]); g.strokeStyle = "#999"; g.strokeRect(d[0], d[1], d[2], d[3]);
    txt(typed || "-", d[0] + d[2] / 2, d[1] + d[3] / 2, 20, "#111", "center");
    if (msg) txt(msg, d[0] + d[2] + 16, d[1] + d[3] / 2, 13, "#2a6");
    for (const k of L.keys) {{
      g.fillStyle = k.label === "OK" ? "#3a6fb0" : "#d8d3c8";
      g.beginPath(); g.roundRect(k.x, k.y, k.w, k.h, 5); g.fill();
      txt(k.label, k.x + k.w / 2, k.y + k.h / 2, k.w > 30 ? 12 : 15, k.label === "OK" ? "#fff" : "#222", "center");
    }}
  }}
}}
cv.addEventListener("click", ev => {{
  const b = cv.getBoundingClientRect(), x = (ev.clientX - b.left) * cv.width / b.width,
        y = (ev.clientY - b.top) * cv.height / b.height;
  const inside = (rx, ry, rw, rh) => x >= rx && x < rx + rw && y >= ry && y < ry + rh;
  if (APP === "switches") {{
    for (const s of L) if (inside(s.tx, s.ty + 4, s.tw, s.th)) return send({{app: "switches", name: s.name}});
  }} else {{
    for (const k of L.keys) if (inside(k.x, k.y, k.w, k.h)) {{
      msg = "";
      if (k.label === "Clear") typed = "";
      else if (k.label === "OK") {{ const c = typed; typed = ""; msg = "Code sent"; return send({{app: "keypad", code: c}}); }}
      else if (typed.length < 8) typed += k.label;
      return draw();
    }}
  }}
}});
draw();
</script></body></html>"""


def render(app: str, st: dict[str, Any]) -> str:
    seed = int(st.get("seed") or 0)
    px = st.get("pixel") or seed_pixel(seed)
    layout: Any = switches_layout(seed) if app == "switches" else keypad_layout(seed)
    title = "Home Panel" if app == "switches" else "Door Keypad"
    return _PAGE.format(title=html.escape(title), w=CANVAS_W, h=CANVAS_H, app=json.dumps(app), layout=json.dumps(layout),
                        state=json.dumps(public(px)))
