"""Obuntu Pilot v2 — Cortex + Specialist Mesh Agent for OSWorld-Verified & OSWorld 2.1 (EVAL_ONLY).

100% local, 0 cloud APIs, strictly pure `pyautogui` action space (zero `subprocess` cheats):

  1. Structured TaskMemory (Executive Working-Memory Graph):
     - Tracks `subgoals` ([DONE] / [ACTIVE] / [TODO]), discovered `facts` (paths, outputs, values),
       and a `failed_attempts` blacklist so long 50–500 step tasks never lose track or loop.
  2. Tri-Modal Perceptual Fusion (AT-SPI2 ∪ deduplicated Obuntu Screen Vision v2 OCR + Spatial Grouping):
     - Deduplicates OCR boxes overlapping named AT-SPI2 controls (IoU > 0.45) and groups controls
       by screen region (TOP BAR, LEFT SIDEBAR, MAIN, DIALOG, BOTTOM) for cleaner planning.
  3. Obuntu Actor Pro 4B Grounder with 3-Stage Crop-Zoom (1024 -> 512) + Crosshair Verification Rescue:
     - When Stage 2 and Stage 3 disagree (>40 px), draws a red crosshair on a 512 px crop and
       asks Actor Pro 4B to verify/correct the point, then snaps to matching AT-SPI2/OCR controls.
  4. Pure-`pyautogui` `run_in_terminal` Linux Hybrid Macro (CoAct-1 / Agent S3 paradigm, 100% GUI-legal):
     - Focuses/opens GNOME Terminal via `Ctrl+Alt+T` (pure keyboard shortcut) and types a single
       base64-encoded ASCII command line (`echo <b64> | base64 -d | bash ...; echo EXIT=$?`),
       eliminating quote/newline/Unicode typing failures on bash & Python scripts.
  5. Verifier v2 + Pixel-Diff + Hierarchical Recovery + Dual Pre-DONE Gate:
     - Detects 28 px fuzzy repeat loops, caps consecutive `wait` at 1, auto-escalates single-click
       no-effect on desktop/file icons to `double_click`, and runs both a `TaskMemory` checklist
       check and an `Actor Pro 4B` Visual Critic before accepting `DONE`.
"""
from __future__ import annotations

import base64
import io
import json
import logging
import os
import pathlib
import re
import sys
import time
import urllib.request
from typing import Any

from PIL import Image, ImageDraw

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
import obuntu_paths as _paths  # noqa: E402

_paths.add_obuntu_lib()

from computer import Rect, ScreenState, UIElement  # noqa: E402
from computer import verifier as V  # noqa: E402
from computer.perception import select_model_elements  # noqa: E402

try:
    from computer import click_ground as CG  # noqa: E402
except ImportError:  # pragma: no cover
    CG = None  # type: ignore[assignment]

try:
    from computer import screen_det as SD  # noqa: E402
    from computer import screen_ocr as SO  # noqa: E402
except ImportError:  # pragma: no cover
    SD = None  # type: ignore[assignment]
    SO = None  # type: ignore[assignment]

from pilot_agent import parse_a11y_tree, pyautogui_combo, screen_state  # noqa: E402

log = logging.getLogger("desktopenv.obuntu_dual_pilot")

GROUND_PROMPT_TMPL = (
    "You are a GUI agent. Locate the screen element for this instruction and answer only "
    "with its normalised coordinates (x, y) on a 0..1000 scale.\nInstruction: {target}"
)
CROSSHAIR_PROMPT_TMPL = (
    "A red crosshair (+) is drawn on this zoomed UI crop for target: {target}\n"
    "If the crosshair center is already accurately on the target, reply ONLY 'OK'.\n"
    "Otherwise reply ONLY with the corrected normalised coordinates (x, y) on a 0..1000 scale inside this crop."
)
DESCRIBE_PROMPT = (
    "Inspect this Ubuntu desktop screenshot for a desktop agent working on GOAL: {goal}\n"
    "In 3 concise sentences report: (1) active app & window title, (2) any open dialog, unsaved marker (*), "
    "or error, and (3) if a terminal, editor, spreadsheet, or form is visible, transcribe the key visible text "
    "(especially the last lines of terminal output, EXIT code, or cell values) verbatim."
)
CRITIC_PROMPT = (
    "You are a strict visual verification critic checking whether a desktop task is actually finished.\n"
    "GOAL: {goal}\n"
    "Look closely at the screenshot. Is EVERY requirement visibly satisfied and saved (no unsaved '*', no blocking "
    "confirmation dialog still open, right values/settings/files visible)?\n"
    "Reply starting with either 'YES:' (if clearly done) or 'NO:' followed by the exact missing step in one sentence."
)

PLANNER_SYSTEM = """You are Obuntu Cortex, an expert local Linux desktop executive agent operating an Ubuntu GNOME computer via mouse and keyboard.

You receive:
- GOAL: the user's exact task.
- TASK MEMORY: your own structured checklist (`subgoals`), discovered `facts` (paths/outputs/values), and `failed_attempts` blacklist.
- VISUAL SUMMARY: a concise visual read of the current screen (active app, dialogs, unsaved `*`, terminal stdout/EXIT code).
- ELEMENTS: spatially grouped interactive UI controls from AT-SPI2 (`e1..`) and local CPU OCR (`o1..`).

Return ONLY ONE valid JSON object for the single next action (always keep `subgoals` and `facts` updated when they change):
- {"action":"click","element_id":"e4","say":"...","subgoals":["[DONE] ...","[ACTIVE] ..."],"facts":{...}}
- {"action":"click","target":"precise visual description of UI control","say":"..."}
- {"action":"double_click","element_id":"e4"|"target":"...","say":"..."}
- {"action":"right_click","element_id":"e4"|"target":"...","say":"..."}
- {"action":"type","text":"exact text","element_id":"e4"|"target":"..." (optional),"clear":false,"submit":true,"say":"..."}
- {"action":"key","keys":"ctrl+s","repeat":1,"say":"..."}
- {"action":"scroll","direction":"down"|"up"|"left"|"right","amount":5,"target":"optional","say":"..."}
- {"action":"drag","from":"visual start","to":"visual end","say":"..."}
- {"action":"sequence","steps":[<2 to 3 simple actions: key/type/click/double_click/wait>],"say":"..."}
- {"action":"run_in_terminal","cmd":"bash or python3 command","open_new":false,"say":"..."}
  (Runs cleanly via GNOME Terminal keystrokes — set "open_new":true if no terminal is focused yet! Ideal for OS/gsettings/dconf, file ops, CSV/XLSX/DOCX/PPTX/JSON/code edits, git, or verifying files exist before `done`. Output & EXIT code appear on screen next turn.)
- {"action":"wait","say":"waiting for load"}  (NEVER twice in a row)
- {"action":"done","say":"verified summary","subgoals":["[DONE] ..."]}
- {"action":"fail","say":"strictly impossible reason"}

High-scoring Ubuntu GNOME strategy:
1. Choose the cleanest modality: use `run_in_terminal` (`open_new:true` first time) for OS configs, file search/edits, VSCode settings/code, spreadsheet/document scripting (or inspecting files before/after GUI edits); use `element_id` / visual `target` / `sequence` for browser, GIMP, VLC, Thunderbird, or GUI-only state.
2. DISCOVERY FIRST — NEVER guess file paths, config files, or `gsettings` schemas! Before editing a file or setting via terminal, inspect what actually exists (`find ~ -maxdepth 3 -not -path '*/.*'`, `ls ~/.config/`, `dconf dump /org/gnome/terminal/`, `gsettings list-schemas | grep -i ...`).
3. OFFLINE SAFE — NEVER run `pip install` or invent fake CLI flags (e.g. `libreoffice --macro=` does NOT exist). Check available Python libs first or use stdlib (`zipfile`, `xml.etree.ElementTree`, `csv`, `json`, `configparser`, `sqlite3`). For open LibreOffice Calc/Writer/Impress sheets, either use real GUI shortcuts (`Ctrl+D` Fill Down in Calc, `Ctrl+S` Save) OR close the app (`Ctrl+Q`) before editing the file on disk.
4. Desktop and file-manager icons require `double_click`, never single `click`.
5. NEVER repeat anything listed in FAILED ATTEMPTS. Switch strategy immediately.
6. Before returning `done`, verify every requirement is actually saved on disk (`ctrl+s` or terminal check) and mark all `subgoals` as `[DONE]`.
7. INFEASIBLE TASKS: If the requested operation is genuinely impossible or natively unsupported in the installed software/environment (e.g. GIMP native CMYK color mode, missing irreplaceable files/accounts), IMMEDIATELY return {"action":"fail","say":"exact reason"} — NEVER keep clicking dialogs or return "done"."""


def _http_json(url: str, payload: dict[str, Any], timeout: float = 120.0) -> dict[str, Any]:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json", "Authorization": "Bearer local"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _parse_json_object(text: str) -> dict[str, Any] | None:
    s = re.sub(r"<think>.*?</think>", "", (text or "").strip(), flags=re.S).strip()
    if s.startswith("```"):
        s = re.sub(r"^```[a-zA-Z0-9_-]*\s*", "", s)
        s = re.sub(r"\s*```$", "", s).strip()

    def _try_loads(raw: str) -> dict[str, Any] | None:
        try:
            obj = json.loads(raw)
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            pass
        # Repair a common small-LLM typo: `"facts":{"k=v"}` -> `"facts":{"k":"v"}`
        fixed = re.sub(r'"([A-Za-z0-9_.-]+)=([^"{}\[\]]+)"', r'"\1":"\2"', raw)
        if fixed != raw:
            try:
                obj = json.loads(fixed)
                if isinstance(obj, dict):
                    return obj
            except json.JSONDecodeError:
                pass
        return None

    direct = _try_loads(s)
    if direct is not None:
        return direct
    best: dict[str, Any] | None = None
    depth = 0
    start = -1
    for i, ch in enumerate(s):
        if ch == "{":
            if depth == 0:
                start = i
            depth += 1
        elif ch == "}":
            if depth > 0:
                depth -= 1
                if depth == 0 and start >= 0:
                    cand = _try_loads(s[start : i + 1])
                    if isinstance(cand, dict) and "action" in cand:
                        best = cand
                    start = -1
    if best is not None:
        return best
    # Last-resort recovery for truncated JSON that still contains a valid action + target/element_id/keys/cmd
    m_act = re.search(r'"action"\s*:\s*"([a-z_]+)"', s)
    if m_act:
        act_name = m_act.group(1)
        rec: dict[str, Any] = {"action": act_name}
        for field in ("element_id", "target", "keys", "text", "cmd", "direction", "say"):
            mf = re.search(rf'"{field}"\s*:\s*"((?:[^"\\]|\\.)*)"', s)
            if mf:
                try:
                    rec[field] = json.loads(f'"{mf.group(1)}"')
                except json.JSONDecodeError:
                    rec[field] = mf.group(1)
        for bfield in ("open_new", "clear", "submit"):
            mb = re.search(rf'"{bfield}"\s*:\s*(true|false)', s)
            if mb:
                rec[bfield] = mb.group(1) == "true"
        if act_name in ("done", "fail", "wait") or any(k in rec for k in ("element_id", "target", "keys", "text", "cmd", "direction")):
            return rec
    return None


def _parse_xy_1000(text: str) -> tuple[float, float] | None:
    s = re.sub(r"<think>.*?</think>", "", text or "", flags=re.S)
    m = re.search(r"[\(\[]\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*[\)\]]", s)
    if not m:
        m = re.search(r'"x"\s*:\s*(-?\d+(?:\.\d+)?)\s*,\s*"y"\s*:\s*(-?\d+(?:\.\d+)?)', s)
    if not m:
        nums = re.findall(r"\b(\d{1,4}(?:\.\d+)?)\b", s)
        if len(nums) >= 2:
            x, y = float(nums[0]), float(nums[1])
        else:
            return None
    else:
        x, y = float(m.group(1)), float(m.group(2))
    if x <= 1.0 and y <= 1.0 and (x > 0 or y > 0):
        x *= 1000.0
        y *= 1000.0
    if 0.0 <= x <= 1000.0 and 0.0 <= y <= 1000.0:
        return (x / 1000.0, y / 1000.0)
    return None


def _encode_img_b64(im: Image.Image, max_edge: int = 1600) -> str:
    rgb = im.convert("RGB")
    w, h = rgb.size
    if max(w, h) > max_edge:
        scale = max_edge / float(max(w, h))
        rgb = rgb.resize((max(16, int(round(w * scale))), max(16, int(round(h * scale)))), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    rgb.save(buf, format="JPEG", quality=85)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _rect_iou(a: Rect, b: Rect) -> float:
    x0, y0 = max(a.x, b.x), max(a.y, b.y)
    x1, y1 = min(a.x + a.w, b.x + b.w), min(a.y + a.h, b.y + b.h)
    inter = max(0, x1 - x0) * max(0, y1 - y0)
    if inter <= 0:
        return 0.0
    ua = max(1, a.w * a.h) + max(1, b.w * b.h) - inter
    return inter / float(max(1, ua))


def _screen_diff_ratio(prev_bytes: bytes | None, curr_bytes: bytes | None) -> float:
    if not prev_bytes or not curr_bytes:
        return 1.0
    try:
        a = Image.open(io.BytesIO(prev_bytes)).convert("L").resize((240, 135), Image.Resampling.BILINEAR)
        b = Image.open(io.BytesIO(curr_bytes)).convert("L").resize((240, 135), Image.Resampling.BILINEAR)
        pa, pb = a.tobytes(), b.tobytes()
        changed = sum(1 for x, y in zip(pa, pb) if abs(x - y) > 12)
        return changed / float(max(1, len(pa)))
    except Exception:
        return 1.0


def _ocr_fallback_elements(
    im: Image.Image,
    existing: list[UIElement] | None = None,
    start_idx: int = 1,
    max_items: int = 35,
) -> list[UIElement]:
    """Run local CPU Obuntu Screen Vision v2 (detector + OCR) and deduplicate against AT-SPI2."""
    if SD is None or SO is None:
        return []
    det = SD.shared()
    ocr = SO.shared()
    if det is None or ocr is None:
        return []
    try:
        boxes = det.detect(im)
    except Exception:
        return []
    existing = existing or []
    out: list[UIElement] = []
    for b in boxes:
        x0, y0, x1, y1 = float(b.x), float(b.y), float(b.x + b.w), float(b.y + b.h)
        if not SO.one_line(b.w, b.h):
            continue
        r = Rect(int(round(b.x)), int(round(b.y)), max(4, int(round(b.w))), max(4, int(round(b.h))))
        if any(_rect_iou(r, e.rect) > 0.45 and e.name for e in existing):
            continue
        txt, conf = ocr.read_box(im, (x0, y0, x1, y1))
        txt = (txt or "").strip()
        if not txt or conf < 0.35:
            continue
        out.append(
            UIElement(
                id=f"o{start_idx + len(out)}",
                role=getattr(b, "cls", "text") or "text",
                name=txt[:80],
                rect=r,
                source="ocr",
                clickable=True,
                score=1.2,
            )
        )
        if len(out) >= max_items:
            break
    return out


def _format_spatial_elements(els: list[UIElement], w: int, h: int) -> str:
    """Group fused AT-SPI2 + OCR elements spatially so the Executive reads layout effortlessly."""
    if not els:
        return "(no accessibility or OCR elements visible; describe visual targets clearly)"
    buckets: dict[str, list[str]] = {
        "TOP BAR / TOOLBAR": [],
        "LEFT SIDEBAR / DOCK": [],
        "MAIN AREA": [],
        "BOTTOM BAR": [],
    }
    for e in els:
        cx = e.rect.x + e.rect.w / 2.0
        cy = e.rect.y + e.rect.h / 2.0
        flags = []
        if e.focused:
            flags.append("focused")
        if e.editable:
            flags.append("editable")
        if e.checked is True:
            flags.append("checked")
        val = f' val="{e.value[:35]}"' if e.value else ""
        fl = f" [{','.join(flags)}]" if flags else ""
        line = f"  [{e.id}] {e.role} \"{e.name[:55]}\" @({int(cx)},{int(cy)}){val}{fl}"
        if cy <= h * 0.12:
            buckets["TOP BAR / TOOLBAR"].append(line)
        elif cy >= h * 0.90:
            buckets["BOTTOM BAR"].append(line)
        elif cx <= w * 0.16:
            buckets["LEFT SIDEBAR / DOCK"].append(line)
        else:
            buckets["MAIN AREA"].append(line)
    parts = []
    for k, lines in buckets.items():
        if lines:
            parts.append(f"{k}:\n" + "\n".join(lines[:35]))
    return "\n".join(parts)


class TaskMemory:
    """Structured Executive working memory across 50–500 step desktop tasks."""

    def __init__(self) -> None:
        self.subgoals: list[str] = []
        self.facts: dict[str, str] = {}
        self.failed_attempts: list[str] = []

    def update(self, act: dict[str, Any]) -> None:
        sg = act.get("subgoals")
        if isinstance(sg, list) and sg:
            self.subgoals = [str(x)[:120] for x in sg[:12]]
        elif act.get("plan"):
            self.subgoals = [str(act["plan"])[:220]]
        f = act.get("facts")
        if isinstance(f, dict):
            for k, v in list(f.items())[:12]:
                self.facts[str(k)[:40]] = str(v)[:140]
            # Keep compact
            if len(self.facts) > 16:
                for old_k in list(self.facts.keys())[:-16]:
                    del self.facts[old_k]

    def record_failure(self, desc: str) -> None:
        d = desc[:140]
        if d not in self.failed_attempts:
            self.failed_attempts.append(d)
            if len(self.failed_attempts) > 12:
                self.failed_attempts = self.failed_attempts[-12:]

    def has_incomplete_subgoals(self) -> list[str]:
        return [s for s in self.subgoals if "[TODO]" in s.upper() or "[ACTIVE]" in s.upper()]

    def format(self) -> str:
        sg = "\n".join(f"  - {s}" for s in self.subgoals) if self.subgoals else "  (create concise [ACTIVE]/[TODO] subgoals)"
        fc = json.dumps(self.facts, ensure_ascii=False) if self.facts else "{}"
        fa = "\n".join(f"  - {x}" for x in self.failed_attempts[-8:]) if self.failed_attempts else "  (none)"
        return f"SUBGOALS:\n{sg}\nFACTS (JSON object): {fc}\nFAILED ATTEMPTS (DO NOT REPEAT):\n{fa}"


class CascadeGrounder:
    """Obuntu Actor Pro 4B Grounder: 3-Stage Crop-Zoom (1024 -> 512) + Crosshair Verification Rescue."""

    def __init__(
        self,
        base_url: str,
        model: str = "obuntu-actor-pro",
        crop_zoom: int = 1024,
        cascade_tight: int = 512,
        agree_thresh: float = 0.03,
        verify_crosshair: bool = True,
        http_fn: Any = None,
    ) -> None:
        self.url = base_url.rstrip("/") + "/chat/completions"
        self.model = model
        self.crop_zoom = crop_zoom
        self.cascade_tight = cascade_tight
        self.agree_thresh = agree_thresh
        self.verify_crosshair = verify_crosshair
        self._http = http_fn or _http_json

    def _query(self, im: Image.Image, target: str) -> tuple[float, float] | None:
        b64 = _encode_img_b64(im, max_edge=1600)
        payload = {
            "model": self.model,
            "temperature": 0.0,
            "max_tokens": 48,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
                        {"type": "text", "text": GROUND_PROMPT_TMPL.format(target=target)},
                    ],
                }
            ],
        }
        resp = self._http(self.url, payload, timeout=120.0)
        content = resp["choices"][0]["message"].get("content") or ""
        return _parse_xy_1000(content)

    def _crop_box(self, im: Image.Image, nx: float, ny: float, box_px: int) -> tuple[Image.Image, int, int, int, int]:
        w, h = im.size
        bw = min(w, box_px)
        bh = min(h, int(round(box_px * h / max(1, w))))
        x0 = max(0, min(w - bw, int(round(nx * w - bw / 2))))
        y0 = max(0, min(h - bh, int(round(ny * h - bh / 2))))
        return im.crop((x0, y0, x0 + bw, y0 + bh)), x0, y0, bw, bh

    def _crop_refine(self, im: Image.Image, nx: float, ny: float, box_px: int, target: str) -> tuple[float, float] | None:
        w, h = im.size
        crop, x0, y0, bw, bh = self._crop_box(im, nx, ny, box_px)
        res = self._query(crop, target)
        if res is None:
            return None
        rx, ry = res
        return ((x0 + rx * bw) / float(w), (y0 + ry * bh) / float(h))

    def _crosshair_verify(self, im: Image.Image, nx: float, ny: float, target: str) -> tuple[float, float]:
        w, h = im.size
        crop, x0, y0, bw, bh = self._crop_box(im, nx, ny, self.cascade_tight or 512)
        marked = crop.copy()
        draw = ImageDraw.Draw(marked)
        lx, ly = int(round(nx * w - x0)), int(round(ny * h - y0))
        r = 14
        draw.line([(lx - r, ly), (lx + r, ly)], fill=(255, 40, 40), width=2)
        draw.line([(lx, ly - r), (lx, ly + r)], fill=(255, 40, 40), width=2)
        draw.ellipse([(lx - 4, ly - 4), (lx + 4, ly + 4)], outline=(255, 40, 40), width=2)
        b64 = _encode_img_b64(marked, max_edge=768)
        payload = {
            "model": self.model,
            "temperature": 0.0,
            "max_tokens": 48,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
                        {"type": "text", "text": CROSSHAIR_PROMPT_TMPL.format(target=target)},
                    ],
                }
            ],
        }
        try:
            resp = self._http(self.url, payload, timeout=120.0)
            txt = re.sub(r"<think>.*?</think>", "", resp["choices"][0]["message"].get("content") or "", flags=re.S).strip()
            if txt.upper().startswith("OK"):
                return (nx, ny)
            corr = _parse_xy_1000(txt)
            if corr is not None:
                return ((x0 + corr[0] * bw) / float(w), (y0 + corr[1] * bh) / float(h))
        except Exception:
            pass
        return (nx, ny)

    def describe(self, im: Image.Image, goal: str) -> str:
        b64 = _encode_img_b64(im, max_edge=1440)
        payload = {
            "model": self.model,
            "temperature": 0.0,
            "max_tokens": 180,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
                        {"type": "text", "text": DESCRIBE_PROMPT.format(goal=goal[:260])},
                    ],
                }
            ],
        }
        try:
            resp = self._http(self.url, payload, timeout=120.0)
            txt = resp["choices"][0]["message"].get("content") or ""
            txt = re.sub(r"<think>.*?</think>", "", txt, flags=re.S).strip()
            return " ".join(txt.split())[:520]
        except Exception:
            return ""

    def verify_done(self, im: Image.Image, goal: str) -> tuple[bool, str]:
        b64 = _encode_img_b64(im, max_edge=1440)
        payload = {
            "model": self.model,
            "temperature": 0.0,
            "max_tokens": 100,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
                        {"type": "text", "text": CRITIC_PROMPT.format(goal=goal[:300])},
                    ],
                }
            ],
        }
        try:
            resp = self._http(self.url, payload, timeout=120.0)
            txt = resp["choices"][0]["message"].get("content") or ""
            txt = re.sub(r"<think>.*?</think>", "", txt, flags=re.S).strip()
            txt = " ".join(txt.split())[:300]
            return (not txt.upper().startswith("NO")), txt
        except Exception:
            return True, ""

    def locate(self, im: Image.Image, target: str) -> tuple[int, int] | None:
        w, h = im.size
        p1 = self._query(im, target)
        if p1 is None:
            return None
        nx, ny = p1
        if self.crop_zoom > 0 and max(w, h) > self.crop_zoom:
            p2 = self._crop_refine(im, nx, ny, self.crop_zoom, target)
            if p2 is not None:
                dist = ((p2[0] - nx) ** 2 + (p2[1] - ny) ** 2) ** 0.5
                nx, ny = p2
                if self.cascade_tight > 0 and dist > self.agree_thresh:
                    p3 = self._crop_refine(im, nx, ny, self.cascade_tight, target)
                    if p3 is not None:
                        d23 = ((p3[0] - nx) ** 2 + (p3[1] - ny) ** 2) ** 0.5
                        nx, ny = p3
                        if self.verify_crosshair and d23 * max(w, h) > 40.0:
                            nx, ny = self._crosshair_verify(im, nx, ny, target)
        return (max(0, min(w - 1, int(round(nx * w)))), max(0, min(h - 1, int(round(ny * h)))))


def _snap_to_fused_element(xy: tuple[int, int], target_desc: str, els: list[UIElement], radius: float = 36.0) -> tuple[tuple[int, int], str | None]:
    """Perceptual Fusion: snap VLM point to a nearby matching AT-SPI2 / OCR element center."""
    words = {w for w in re.findall(r"[a-z0-9]{3,}", (target_desc or "").lower())}
    best_pt = xy
    best_id: str | None = None
    best_score = -1.0
    for e in els:
        if not e.clickable:
            continue
        cx = e.rect.x + e.rect.w / 2.0
        cy = e.rect.y + e.rect.h / 2.0
        dist = ((cx - xy[0]) ** 2 + (cy - xy[1]) ** 2) ** 0.5
        if dist > radius:
            continue
        ewords = {w for w in re.findall(r"[a-z0-9]{3,}", (e.name or "").lower())}
        overlap = len(words & ewords)
        if overlap == 0:
            continue
        sc = overlap * 10.0 - dist * 0.1
        if sc > best_score:
            best_score = sc
            best_pt = (int(round(cx)), int(round(cy)))
            best_id = e.id
    return best_pt, best_id


def _terminal_pyautogui(cmd: str, open_new: bool = False) -> str | None:
    """Compile a terminal command STRICTLY into pure `pyautogui` keystrokes (zero `subprocess` cheats).

    Base64-encodes the command into pure ASCII so quotes, newlines, Python scripts, and special
    characters never get corrupted by X11/pyautogui key mapping. Output is kept compact (`tail -n 20`)
    with a clear `EXIT=<code>` trailer so both VLM visual summaries and local OCR read it reliably.
    """
    cmd = (cmd or "").strip()
    if not cmd:
        return None
    b64 = base64.b64encode(cmd.encode("utf-8")).decode("ascii")
    runner = (
        f"echo {b64} | base64 -d | bash > /tmp/_obuntu_cmd.out 2>&1; "
        f"RC=$?; tail -n 18 /tmp/_obuntu_cmd.out; echo EXIT=$RC"
    )
    lines = ["import pyautogui, time"]
    if open_new:
        lines.append("pyautogui.hotkey('ctrl', 'alt', 't')")
        lines.append("time.sleep(2.0)")
    lines.append(f"pyautogui.write({json.dumps(runner)}, interval=0.005)")
    lines.append("pyautogui.press('enter')")
    lines.append("time.sleep(1.5)")
    return "\n".join(lines)


def _terminal_looks_focused(
    all_els: list[UIElement],
    visual_summary: str,
    last_action: str | None = None,
) -> bool:
    if last_action == "run_in_terminal":
        return True
    if re.search(r"\b(gnome[- ]?terminal|terminal\b.*\b(focused|active|open|showing)|user@|exit=\d+)", visual_summary or "", re.I):
        return True
    for e in all_els:
        name = e.name or ""
        # Ubuntu GNOME top bar displays the active focused app name (y < 45, e.g. "Terminal")
        if e.rect.y < 45 and name.strip().lower() in ("terminal", "gnome-terminal", "foot"):
            return True
        if e.focused and re.search(r"terminal|bash|user@", name, re.I):
            return True
        if re.search(r"user@[\w.-]+:", name):
            return True
    return False


def _pure_pyautogui(act_dict: dict[str, Any], xy: tuple[int, int] | None, xy2: tuple[int, int] | None = None) -> str | None:
    """Translate structured action strictly to pure `pyautogui` code (100% OSWorld-compliant)."""
    k = str(act_dict.get("action") or "").lower().strip()
    if k == "run_in_terminal":
        return _terminal_pyautogui(str(act_dict.get("cmd") or ""), open_new=bool(act_dict.get("open_new")))
    if k in ("click", "double_click", "triple_click", "right_click", "middle_click"):
        if xy is None:
            return None
        fn = {
            "double_click": "doubleClick",
            "triple_click": "tripleClick",
            "right_click": "rightClick",
            "middle_click": "middleClick",
        }.get(k, "click")
        return f"import pyautogui\npyautogui.{fn}({xy[0]}, {xy[1]})"
    if k == "drag":
        if xy is None or xy2 is None:
            return None
        return (
            f"import pyautogui\npyautogui.moveTo({xy[0]}, {xy[1]})\n"
            f"pyautogui.dragTo({xy2[0]}, {xy2[1]}, duration=0.6, button='left')"
        )
    if k == "scroll":
        n = max(1, min(15, int(act_dict.get("amount") or 5))) * 3
        d = str(act_dict.get("direction") or "down").lower()
        at = f", x={xy[0]}, y={xy[1]}" if xy is not None else ""
        if d in ("left", "right"):
            return f"import pyautogui\npyautogui.hscroll({-n if d == 'left' else n}{at})"
        return f"import pyautogui\npyautogui.scroll({n if d == 'up' else -n}{at})"
    if k == "type":
        text = str(act_dict.get("text") or "")
        lines = ["import pyautogui, time"]
        if xy is not None:
            lines.append(f"pyautogui.click({xy[0]}, {xy[1]})")
            lines.append("time.sleep(0.15)")
        if act_dict.get("clear"):
            lines.append("pyautogui.hotkey('ctrl', 'a')")
            lines.append("pyautogui.press('backspace')")
        if text:
            for li, chunk in enumerate(text.split("\n")):
                if chunk:
                    lines.append(f"pyautogui.write({json.dumps(chunk)}, interval=0.015)")
                if li < text.count("\n"):
                    lines.append("pyautogui.press('enter')")
        if act_dict.get("submit"):
            lines.append("pyautogui.press('enter')")
        return "\n".join(lines)
    if k == "key":
        keys = str(act_dict.get("keys") or act_dict.get("text") or "")
        repeat = max(1, min(15, int(act_dict.get("repeat") or 1)))
        code = pyautogui_combo(keys)
        return "import pyautogui\n" + "\n".join([code] * repeat) if code else None
    if k == "wait":
        return "WAIT"
    if k == "done":
        return "DONE"
    if k == "fail":
        return "FAIL"
    return None


class ObuntuDualPilotAgent:
    """Obuntu Pilot v2: Cortex Executive + Tri-Modal Perceptual Fusion + Actor Pro 4B Cascade + Verifier v2."""

    action_space = "pyautogui"

    def __init__(
        self,
        *,
        planner_url: str,
        planner_model: str = "qwen3.5-4b",
        planner_vision: bool = False,
        planner_max_edge: int = 1280,
        grounder_url: str = "http://127.0.0.1:8080/v1",
        grounder_model: str = "obuntu-actor-pro",
        ground_mode: str = "retry",
        observation_type: str = "screenshot_a11y_tree",
        crop_zoom: int = 1024,
        cascade_tight: int = 512,
        use_ocr_fallback: bool = True,
        http_fn: Any = None,
    ) -> None:
        self.planner_url = planner_url.rstrip("/") + "/chat/completions"
        self.planner_model = planner_model
        self.planner_vision = planner_vision
        self.planner_max_edge = planner_max_edge
        self.grounder = CascadeGrounder(
            grounder_url,
            model=grounder_model,
            crop_zoom=crop_zoom,
            cascade_tight=cascade_tight,
            verify_crosshair=True,
            http_fn=http_fn,
        )
        self.ground_mode = ground_mode
        self.cg_enabled = CG is not None and ground_mode != "off"
        self.use_tree = observation_type in ("screenshot_a11y_tree", "a11y_tree", "som")
        self.use_ocr_fallback = use_ocr_fallback
        self._http = http_fn or _http_json
        self.log_dir: pathlib.Path | None = None
        self.reset()

    def reset(self, logger: logging.Logger | None = None, *_a: Any, **_kw: Any) -> None:
        self.step_num = 0
        self.memory = TaskMemory()
        self.history: list[str] = []
        self.prev_shot: bytes | None = None
        self.prev_view: dict[str, Any] | None = None
        self.first_view: dict[str, Any] | None = None
        self.last_action_info: dict[str, Any] | None = None
        self.last_sig: tuple[Any, ...] | None = None
        self.last_xy: tuple[int, int] | None = None
        self.repeats = 0
        self.consec_waits = 0
        self.critic_rejects = 0
        self.recent_cmds: dict[str, int] = {}
        self.point_failures: dict[tuple[str, int, int], int] = {}
        self.recent_sigs: list[tuple[Any, ...]] = []
        self.t_planner = 0.0
        self.t_grounder = 0.0

    def _log(self, row: dict[str, Any]) -> None:
        if self.log_dir is None:
            return
        try:
            self.log_dir.mkdir(parents=True, exist_ok=True)
            with open(self.log_dir / "clicks.jsonl", "a", encoding="utf-8") as f:
                f.write(json.dumps(row) + "\n")
        except OSError:
            pass

    def _call_planner(
        self,
        prompt: str,
        force_no_wait: bool = False,
        extra_hint: str = "",
        image: Image.Image | None = None,
    ) -> dict[str, Any] | None:
        sys_msg = PLANNER_SYSTEM
        if force_no_wait:
            sys_msg += "\nIMPORTANT: You waited on the previous step. Do NOT return `wait` again; take a concrete action now."
        if extra_hint:
            sys_msg += f"\nIMPORTANT: {extra_hint}"
        if self.planner_vision and image is not None:
            b64 = _encode_img_b64(image, max_edge=self.planner_max_edge)
            user_content: Any = [
                {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
                {"type": "text", "text": prompt},
            ]
        else:
            user_content = prompt
        payload = {
            "model": self.planner_model,
            "temperature": 0.0,
            "max_tokens": 768,
            "messages": [
                {"role": "system", "content": sys_msg},
                {"role": "user", "content": user_content},
            ],
        }
        t0 = time.monotonic()
        try:
            resp = self._http(self.planner_url, payload, timeout=180.0)
            msg = resp["choices"][0]["message"]
            content = msg.get("content") or ""
            parsed = _parse_json_object(content)
            if parsed is None and msg.get("reasoning_content"):
                parsed = _parse_json_object(msg.get("reasoning_content") or "")
            if parsed is None:
                self._log({"step": self.step_num + 1, "planner_parse_error": content[:260]})
            return parsed
        except Exception as e:
            log.warning("Planner error: %s", e)
            return None
        finally:
            self.t_planner += time.monotonic() - t0

    def _format_planner_prompt(
        self, instruction: str, all_els: list[UIElement], w: int, h: int, visual_summary: str = ""
    ) -> str:
        spatial = _format_spatial_elements(all_els, w, h)
        hist = "\n".join(self.history[-12:]) if self.history else "(none yet)"
        vsum = f"VISUAL SUMMARY: {visual_summary}\n" if visual_summary else ""
        return (
            f"GOAL: {instruction}\n\n"
            f"STEP: {self.step_num + 1}\n"
            f"{self.memory.format()}\n"
            f"{vsum}\n"
            f"HISTORY:\n{hist}\n\n"
            f"<screen untrusted>\n{spatial}\n</screen>\n\n"
            "Return ONE JSON object for the single next action."
        )

    def _is_same_action(self, act: dict[str, Any], xy: tuple[int, int] | None) -> tuple[bool, tuple[Any, ...]]:
        k = str(act.get("action") or "").lower().strip()
        sig = (k, str(act.get("element_id") or ""), str(act.get("keys") or ""), str(act.get("text") or act.get("cmd") or "")[:40])
        if self.last_sig is None:
            return False, sig
        if xy is not None and self.last_xy is not None:
            same_pt = ((xy[0] - self.last_xy[0]) ** 2 + (xy[1] - self.last_xy[1]) ** 2) ** 0.5 <= 28.0
            return (k == self.last_sig[0] and same_pt and sig[3] == self.last_sig[3]), sig
        full_sig = (*sig, str(act.get("target") or "")[:40])
        return full_sig == self.last_sig, full_sig

    def predict(self, instruction: str, obs: dict[str, Any]) -> tuple[str, list[Any]]:
        shot = obs.get("screenshot")
        if not isinstance(shot, (bytes, bytearray)) or not shot:
            self.history.append("Missing screenshot from VM; waiting one step.")
            return "missing screenshot", ["WAIT"]
        im = Image.open(io.BytesIO(shot)).convert("RGB")
        w, h = im.size

        # 1. Tri-Modal Perceptual Fusion (AT-SPI2 ∪ deduplicated Screen Vision v2 OCR)
        els = parse_a11y_tree(obs.get("accessibility_tree"), (w, h)) if self.use_tree else []
        selected = select_model_elements(screen_state(els, w, h), compact=True, goal_hint=instruction) if els else []
        ocr_els: list[UIElement] = []
        if self.use_ocr_fallback:
            ocr_els = _ocr_fallback_elements(im, existing=selected, max_items=25 if len(selected) >= 12 else 40)
        all_els = selected + ocr_els
        state = screen_state(all_els, w, h)
        el_map = {e.id: e for e in all_els}

        if obs.get("user_response"):
            self.history.append(f"User replied: {str(obs['user_response'])[:300]}")

        # 2. Post-action Verifier v2 + Pixel-Diff + Hierarchical Recovery
        curr_view = V.view(state)
        if self.first_view is None:
            self.first_view = curr_view
        screen_changed = True
        if self.last_action_info is not None and self.prev_view is not None:
            diff_ratio = _screen_diff_ratio(self.prev_shot, shot)
            vd = V.verdict(
                self.prev_view,
                curr_view,
                {"type": self.last_action_info["action"]},
                True,
                instruction,
                start=self.first_view,
                learned=True,
            )
            no_change = diff_ratio < 0.002 and vd.get("effect") != "worked"
            screen_changed = not no_change
            if no_change:
                prev_k = self.last_action_info["action"]
                prev_xy = self.last_action_info.get("xy")
                prev_say = self.last_action_info.get("say", prev_k)
                if (
                    self.ground_mode == "retry"
                    and prev_k == "click"
                    and prev_xy is not None
                    and not self.last_action_info.get("retried")
                    and re.search(r"\.(pdf|txt|csv|xlsx|docx|png|jpg|py|sh|md|zip)|folder|file|icon|desktop", prev_say, re.I)
                ):
                    self.step_num += 1
                    code = f"import pyautogui\npyautogui.doubleClick({prev_xy[0]}, {prev_xy[1]})"
                    self.last_action_info = {"action": "double_click", "xy": prev_xy, "say": f"auto double_click retry: {prev_say}", "retried": True}
                    self.prev_shot = shot
                    self.prev_view = curr_view
                    self.history.append(f"Step {self.step_num}: Auto-retried single click as double_click at {prev_xy} (no screen change).")
                    self._log({"step": self.step_num, "auto_retry": "double_click", "xy": prev_xy})
                    return f"auto double_click: {prev_say}", [code]
                self.memory.record_failure(f"{prev_k} '{prev_say}' @ {prev_xy or 'n/a'} -> NO EFFECT")
                if prev_xy is not None:
                    bkey = (prev_k, prev_xy[0] // 32, prev_xy[1] // 32)
                    self.point_failures[bkey] = self.point_failures.get(bkey, 0) + 1
                hint = (
                    " (Hint: desktop/file icons need `double_click`, or use `run_in_terminal` / another control.)"
                    if prev_k == "click"
                    else " (Switch strategy immediately.)"
                )
                self.history.append(f"Verify: last action '{prev_say}' had NO EFFECT (screen unchanged).{hint}")
            else:
                self.history.append(f"Verify: screen changed ({diff_ratio*100:.1f}% pixels).")

        # 3. Concise visual summary from Actor Pro 4B only when the planner is text-only
        visual_summary = ""
        if not self.planner_vision and self.use_ocr_fallback and (self.step_num == 0 or screen_changed or len(selected) < 10):
            t0 = time.monotonic()
            visual_summary = self.grounder.describe(im, instruction)
            self.t_grounder += time.monotonic() - t0

        # 4. Ask Obuntu Cortex Executive for the next structured action (with real screenshot if planner_vision=True)
        prompt = self._format_planner_prompt(instruction, all_els, w, h, visual_summary=visual_summary)
        act = self._call_planner(prompt, force_no_wait=self.consec_waits >= 1, image=im)
        if act is None:
            act = self._call_planner(
                prompt,
                force_no_wait=self.consec_waits >= 1,
                extra_hint="Your previous reply was not valid JSON. Return ONLY a single valid JSON object with keys action and say; `facts` must be a JSON dict {\"k\":\"v\"}.",
                image=im,
            )
        if act is None:
            self.history.append("Planner returned invalid JSON; retrying.")
            return "planner parse error", ["WAIT"]

        if str(act.get("action") or "").lower().strip() == "wait" and self.consec_waits >= 1:
            act = self._call_planner(prompt, force_no_wait=True, image=im) or act

        self.memory.update(act)
        kind = str(act.get("action") or "").lower().strip()
        say = str(act.get("say") or kind)

        # 5. Dual Pre-DONE Gate (TaskMemory checklist + Actor Pro 4B Visual Critic)
        if kind == "done":
            incomplete = self.memory.has_incomplete_subgoals()
            if incomplete and self.critic_rejects < 2 and self.step_num >= 1:
                self.critic_rejects += 1
                self.history.append(f"Checklist REJECTED done: unfinished subgoals remain: {incomplete[:2]}. Complete them first.")
                act2 = self._call_planner(
                    self._format_planner_prompt(instruction, all_els, w, h, visual_summary=visual_summary),
                    force_no_wait=True,
                    image=im,
                )
                if act2 and str(act2.get("action") or "").lower().strip() != "done":
                    act = act2
                    self.memory.update(act)
                    kind = str(act.get("action") or "").lower().strip()
                    say = str(act.get("say") or kind)
            if kind == "done" and self.use_ocr_fallback and self.critic_rejects < 2 and self.step_num >= 1:
                ok_done, critique = self.grounder.verify_done(im, instruction)
                if not ok_done and critique:
                    self.critic_rejects += 1
                    self.history.append(f"Visual Critic REJECTED done: {critique} Fix this before finishing.")
                    self._log({"step": self.step_num + 1, "critic_rejected_done": critique})
                    act2 = self._call_planner(
                        self._format_planner_prompt(instruction, all_els, w, h, visual_summary=visual_summary),
                        force_no_wait=True,
                        image=im,
                    )
                    if act2 and str(act2.get("action") or "").lower().strip() != "done":
                        act = act2
                        self.memory.update(act)
                        kind = str(act.get("action") or "").lower().strip()
                        say = str(act.get("say") or kind)
            if kind == "done":
                return say, ["DONE"]

        if kind == "fail":
            return say, ["FAIL"]
        if kind == "wait":
            self.consec_waits += 1
            self.step_num += 1
            self.last_action_info = {"action": "wait", "say": say}
            self.prev_shot = shot
            self.prev_view = curr_view
            self.history.append(f"Step {self.step_num}: wait ({say})")
            return say, ["WAIT"]

        self.consec_waits = 0

        # 6. Coordinate resolution: exact AT-SPI2/OCR ID first -> else Actor Pro 4B 3-Stage Cascade + Perceptual Fusion snap
        xy: tuple[int, int] | None = None
        xy2: tuple[int, int] | None = None
        ground_src = "none"

        def resolve_point(el_id: str | None, target_desc: str | None) -> tuple[tuple[int, int] | None, str]:
            if el_id and el_id in el_map:
                r = el_map[el_id].rect
                return (int(r.x + r.w // 2), int(r.y + r.h // 2)), f"el:{el_id}"
            if target_desc:
                t0 = time.monotonic()
                pt = self.grounder.locate(im, target_desc)
                self.t_grounder += time.monotonic() - t0
                if pt is not None:
                    snapped, sid = _snap_to_fused_element(pt, target_desc, all_els)
                    if sid is not None:
                        return snapped, f"vlm+fusion:{sid}"
                    if self.cg_enabled:
                        g = CG.ground(state, pt[0], pt[1], mode_=self.ground_mode, editable=kind == "type")
                        if g.el is not None:
                            return (int(g.x), int(g.y)), f"vlm+cg:{g.el.id}"
                return pt, "vlm_cascade"
            return None, "none"

        if kind == "sequence":
            sub_steps = act.get("steps") if isinstance(act.get("steps"), list) else []
            chunks: list[str] = ["import pyautogui, time"]
            for sub in sub_steps[:3]:
                if not isinstance(sub, dict):
                    continue
                s_xy, _ = resolve_point(
                    str(sub.get("element_id") or "").strip() or None,
                    str(sub.get("target") or "").strip() or None,
                )
                sub_code = _pure_pyautogui(sub, s_xy, None)
                if sub_code and sub_code not in ("WAIT", "DONE", "FAIL"):
                    body = "\n".join(l for l in sub_code.splitlines() if not l.startswith("import "))
                    chunks.append(body)
                    chunks.append("time.sleep(0.3)")
                elif sub_code == "WAIT":
                    chunks.append("time.sleep(1.0)")
            code = "\n".join(chunks) if len(chunks) > 1 else None
            ground_src = "sequence"
        else:
            if kind == "drag":
                xy, s1 = resolve_point(None, str(act.get("from") or ""))
                xy2, s2 = resolve_point(None, str(act.get("to") or ""))
                ground_src = f"{s1}->{s2}"
            elif kind in ("click", "double_click", "triple_click", "right_click", "middle_click", "type", "scroll"):
                el_id = str(act.get("element_id") or "").strip() or None
                target_desc = str(act.get("target") or "").strip() or None
                if el_id or target_desc:
                    xy, ground_src = resolve_point(el_id, target_desc)

            # 7. Anti-loop & terminal focus hygiene:
            # (a) If a point already had >=2 NO-EFFECT failures (even across non-consecutive A->B->A cycles),
            #     re-prompt once forbidding that control so the planner switches strategy instead of cycling.
            if xy is not None and kind in ("click", "double_click", "right_click"):
                bkey = (kind, xy[0] // 32, xy[1] // 32)
                if self.point_failures.get(bkey, 0) >= 2:
                    self.memory.record_failure(f"{kind} @ {xy} repeatedly had NO EFFECT; forbidden")
                    act_alt = self._call_planner(
                        self._format_planner_prompt(instruction, all_els, w, h, visual_summary=visual_summary),
                        force_no_wait=True,
                        extra_hint=f"Clicking near {xy} already failed {self.point_failures[bkey]} times with NO EFFECT. Do NOT click it again — use a keyboard shortcut, another control, or run_in_terminal.",
                        image=im,
                    )
                    if act_alt and str(act_alt.get("action") or "").lower().strip() not in ("", "wait"):
                        act = act_alt
                        self.memory.update(act)
                        kind = str(act.get("action") or "").lower().strip()
                        say = str(act.get("say") or kind)
                        xy = xy2 = None
                        ground_src = "none"
                        if kind in ("click", "double_click", "triple_click", "right_click", "middle_click", "type", "scroll"):
                            el_id = str(act.get("element_id") or "").strip() or None
                            target_desc = str(act.get("target") or "").strip() or None
                            if el_id or target_desc:
                                xy, ground_src = resolve_point(el_id, target_desc)

            # (b) Command-level dedup for run_in_terminal + ensure terminal is actually open/focused
            if kind == "run_in_terminal":
                norm_cmd = " ".join(str(act.get("cmd") or "").split())
                if norm_cmd and self.recent_cmds.get(norm_cmd, 0) >= 2:
                    self.memory.record_failure(f"run_in_terminal '{norm_cmd[:60]}' already ran {self.recent_cmds[norm_cmd]}x")
                    act_alt = self._call_planner(
                        self._format_planner_prompt(instruction, all_els, w, h, visual_summary=visual_summary),
                        force_no_wait=True,
                        extra_hint="You already ran that exact terminal command multiple times. Inspect its output, try a DIFFERENT command/approach, or return `done` if already complete.",
                        image=im,
                    )
                    if act_alt and str(act_alt.get("action") or "").lower().strip() not in ("", "wait"):
                        act = act_alt
                        self.memory.update(act)
                        kind = str(act.get("action") or "").lower().strip()
                        say = str(act.get("say") or kind)
                        if kind == "done":
                            return say, ["DONE"]
                        if kind == "fail":
                            return say, ["FAIL"]
                if kind == "run_in_terminal":
                    norm_cmd = " ".join(str(act.get("cmd") or "").split())
                    if norm_cmd:
                        self.recent_cmds[norm_cmd] = self.recent_cmds.get(norm_cmd, 0) + 1
                    prev_act = self.last_action_info.get("action") if self.last_action_info else None
                    term_focused = _terminal_looks_focused(all_els, visual_summary, last_action=prev_act)
                    # Reuse the already-focused terminal so we never stack overlapping terminals over prior stdout;
                    # auto-open one only when no terminal is focused yet.
                    if term_focused and act.get("open_new"):
                        act = dict(act, open_new=False)
                    elif not term_focused and not act.get("open_new"):
                        act = dict(act, open_new=True)

            # 8. Fuzzy repeat guard (28 px Euclidean radius + 2-cycle detection)
            same, sig = self._is_same_action(act, xy)
            cycle2 = len(self.recent_sigs) >= 4 and self.recent_sigs[-2] == sig and self.recent_sigs[-4] == sig
            self.repeats = self.repeats + 1 if (same or cycle2) else 1
            self.last_sig = sig
            self.last_xy = xy
            self.recent_sigs.append(sig)
            if len(self.recent_sigs) > 8:
                self.recent_sigs = self.recent_sigs[-8:]
            if self.repeats >= 5:
                infeasible_hint = bool(
                    re.search(
                        r"\b(?:does\s+not\s+support|doesn'?t\s+support|not\s+supported|unsupported|"
                        r"impossible|infeasible|not\s+possible|cannot\s+be\s+(?:done|completed))\b",
                        say,
                        re.I,
                    )
                )
                term = "FAIL" if infeasible_hint else "DONE"
                self._log({"step": self.step_num + 1, "stuck": True, "repeats": self.repeats, "say": say, "term": term})
                return f"stuck after {self.repeats} repeats: {say}", [term]
            if self.repeats >= 2:
                self.memory.record_failure(f"repeated {kind} '{say}' ({self.repeats}x)")
                self.history.append(
                    f"WARNING: you have repeated '{say}' ({self.repeats}x). Change approach immediately!"
                )

            code = _pure_pyautogui(act, xy, xy2)
            if kind == "run_in_terminal":
                ground_src = "terminal_b64"

        self.step_num += 1
        self.prev_shot = shot
        self.prev_view = curr_view
        if code is None:
            self.history.append(f"Step {self.step_num}: could not locate/execute '{say}' (ground={ground_src}). Try element_id or shortcut.")
            return f"unresolved: {say}", ["WAIT"]

        self.last_action_info = {"action": kind, "xy": xy, "say": say, "retried": False}
        self.history.append(f"Step {self.step_num}: {kind} {xy or ''} ({say}) [{ground_src}]")
        self._log({
            "step": self.step_num,
            "action": kind,
            "xy": xy,
            "ground_src": ground_src,
            "say": say,
            "repeats": self.repeats,
        })
        return say, [code]
