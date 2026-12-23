"""Obuntu Pilot as an OSWorld 2.1 agent (EVAL_ONLY: never train or tune on OSWorld).

OSWorld runs its own Ubuntu (GNOME) VM and executes `pyautogui` code; Pilot itself drives Hyprland. This adapter
keeps everything that decides *what* Pilot does and runs it against OSWorld's observations:

  * the model call is Pilot's own provider (`computer.providers.local_vlm.LocalVisionPilot`: the same prompt,
    the same JSON action format, the same GroundCascade zoom) against a loopback OpenAI-compatible server
    (`obuntu-pilot-actor`, Actor Pro, by default);
  * OSWorld's accessibility tree (observation type `screenshot_a11y_tree`) becomes Pilot `UIElement`s with exact
    boxes, shown to the model in Pilot's element format (`perception.format_for_model`);
  * every pointer click goes through `computer.click_ground` (off / a11y / snap / retry), and the next screen
    is checked the way Pilot checks it (`computer.verifier` plus a local pixel diff), with one retry on
    "nothing changed", never for a step the safety classifier gates;
  * Pilot actions become `pyautogui` code. OSWorld has no AT-SPI action channel, so a tree hit is a mouse
    click at the element's box centre.

Usage: see README.md here (`run_pilot.py` wires this into OSWorld's own runner).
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
import tempfile
import time
import xml.etree.ElementTree as ET
from typing import Any

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
import obuntu_paths as _paths  # noqa: E402

_paths.add_obuntu_lib()

from computer import Rect, ScreenState, UIElement  # noqa: E402
from computer import verifier as V  # noqa: E402
from computer.perception import format_for_model, select_model_elements  # noqa: E402
from computer.pilot_loop import REPEAT_HANDOFF, REPEAT_NUDGE  # noqa: E402
from computer.providers import jsonplan  # noqa: E402
from computer.providers.base import ActionOutcome, Geometry, Observation, PilotAction, ProviderError  # noqa: E402
from computer.providers.local_vlm import LocalVisionPilot  # noqa: E402
from computer.safety import classify_action_safety  # noqa: E402

try:  # click grounding ships with obuntu-os/obuntu#246; without it the adapter clicks raw points
    from computer import click_ground as CG  # noqa: E402
except ImportError:  # pragma: no cover - older OS checkout
    CG = None  # type: ignore[assignment]

log = logging.getLogger("desktopenv.obuntu_pilot")

# OSWorld (Ubuntu / GNOME) roles that Pilot treats as controls; names match Pilot's AT-SPI short roles.
_ROLE = {"push-button": "button", "toggle-button": "toggle", "radio-button": "radio", "check-box": "checkbox",
         "menu-item": "menuitem", "check-menu-item": "menuitem", "radio-menu-item": "menuitem", "entry": "textbox",
         "password-text": "password", "spin-button": "number", "combo-box": "dropdown", "page-tab": "tab",
         "list-item": "listitem", "tree-item": "treeitem", "table-cell": "cell", "link": "link", "slider": "slider",
         "menu": "menu", "icon": "icon", "text": "textbox", "heading": "heading", "label": "label",
         "paragraph": "text", "static": "text", "document-web": "document web", "frame": "frame",
         "panel": "panel", "filler": "filler", "scroll-pane": "scroll pane", "table": "table", "list": "list",
         "searchbox": "textbox", "textfield": "textbox", "textarea": "textbox", "tabelement": "tab",
         "terminal": "terminal", "canvas": "canvas", "image": "image", "section": "section"}
_INTERACTIVE = {"button", "toggle", "radio", "checkbox", "menuitem", "textbox", "password", "number", "dropdown",
                "tab", "listitem", "treeitem", "cell", "link", "slider", "menu", "icon"}
_EDITABLE = {"textbox", "password", "number"}
_LAUNCH = {"chrome": "google-chrome", "browser": "google-chrome", "google chrome": "google-chrome",
           "files": "nautilus", "file manager": "nautilus", "terminal": "gnome-terminal", "writer": "libreoffice --writer",
           "calc": "libreoffice --calc", "impress": "libreoffice --impress", "libreoffice": "libreoffice",
           "gimp": "gimp", "vlc": "vlc", "thunderbird": "thunderbird", "code": "code", "vs code": "code",
           "vscode": "code", "text editor": "gedit", "settings": "gnome-control-center"}
_PYKEY = {"ctrl": "ctrl", "control": "ctrl", "alt": "alt", "shift": "shift", "super": "win", "meta": "win", "win": "win",
          "return": "enter", "enter": "enter", "escape": "esc", "esc": "esc", "backspace": "backspace", "tab": "tab",
          "delete": "delete", "del": "delete", "space": "space", "home": "home", "end": "end", "pageup": "pageup",
          "page_up": "pageup", "pagedown": "pagedown", "page_down": "pagedown", "up": "up", "down": "down",
          "left": "left", "right": "right", "insert": "insert", "plus": "+", "minus": "-"}

OSWORLD_RULE = ("\nThis computer is an Ubuntu GNOME desktop (not Obuntu): the set action is not available here; "
                "change settings in the apps themselves.")


# ------------------------------------------------------------------------------------------ observation

def _attr(node: ET.Element, suffix: str) -> str:
    for k, v in node.attrib.items():
        if k == suffix or k.endswith("}" + suffix):
            return v
    return ""


def _pair(text: str) -> tuple[int, int] | None:
    nums = re.findall(r"-?\d+", text or "")
    return (int(nums[0]), int(nums[1])) if len(nums) >= 2 else None


def parse_a11y_tree(xml: str | None, screen: tuple[int, int], limit: int = 400) -> list[UIElement]:
    """OSWorld's Ubuntu accessibility tree (XML) -> Pilot UIElements with exact boxes (visible, on screen)."""
    if not xml:
        return []
    try:
        root = ET.fromstring(xml)
    except ET.ParseError:
        return []
    sw, sh = screen
    out: list[UIElement] = []
    for node in root.iter():
        tag = node.tag.split("}")[-1].lower()
        role = _ROLE.get(tag, tag.replace("-", " "))
        name = (node.get("name") or "").strip()
        text = (node.text or "").strip()
        pos, size = _pair(_attr(node, "screencoord")), _pair(_attr(node, "size"))
        if not pos or not size or size[0] <= 3 or size[1] <= 3:
            continue
        x, y = pos
        w, h = size
        if x >= sw or y >= sh or x + w <= 0 or y + h <= 0:
            continue
        states = " ".join(k.split("}")[-1] for k, v in node.attrib.items() if str(v).lower() == "true")
        if "showing" not in states and "visible" not in states:
            continue
        interactive = role in _INTERACTIVE
        label = name or (text if len(text) <= 90 else "")
        if not (interactive or (label and role in ("heading", "label", "text"))):
            continue
        if not label and role not in _EDITABLE:
            continue
        out.append(UIElement(
            id=f"e{len(out) + 1}", role=role, name=(label or role)[:90],
            rect=Rect(max(0, x), max(0, y), min(w, sw - max(0, x)), min(h, sh - max(0, y))),
            source="atspi", value=text[:90] if role in _EDITABLE else "", focused="focused" in states,
            checked=("checked" in states) if "checkable" in states else None, sensitive=role == "password",
            editable=role in _EDITABLE or "editable" in states, clickable=interactive or "focusable" in states,
            score=2.0 if interactive else 0.7))
        if len(out) >= limit:
            break
    return out


def screen_state(elements: list[UIElement], w: int, h: int, title: str = "") -> ScreenState:
    win = {"address": "osworld", "class": "osworld", "title": title, "x": 0, "y": 0, "w": w, "h": h}
    return ScreenState(timestamp=time.time(),
                       monitors=[{"name": "osworld", "x": 0, "y": 0, "w": w, "h": h, "scale": 1.0, "focused": True}],
                       windows=[dict(win, focused=True)], active_window=win, cursor=(0, 0), elements=elements,
                       tiers_used=["osworld", "atspi"] if elements else ["osworld"])


# ------------------------------------------------------------------------------------------ actions

def _py(s: str) -> str:
    return json.dumps(s)


def pyautogui_combo(keys: str) -> str:
    parts = [p for p in re.split(r"\s*\+\s*", keys or "") if p]
    mapped = [_PYKEY.get(p.lower(), p.lower() if len(p) > 1 else p.lower()) for p in parts]
    if not mapped:
        return ""
    if len(mapped) == 1:
        return f"pyautogui.press({_py(mapped[0])})"
    return "pyautogui.hotkey(" + ", ".join(_py(k) for k in mapped) + ")"


def to_pyautogui(act: PilotAction) -> str | None:
    """One Pilot action -> pyautogui code (or WAIT / DONE / FAIL); None when OSWorld has no way to do it."""
    k = act.kind
    if k in ("click", "double_click", "triple_click", "right_click", "middle_click"):
        if act.x is None:
            return None
        fn = {"double_click": "doubleClick", "triple_click": "tripleClick", "right_click": "rightClick",
              "middle_click": "middleClick"}.get(k, "click")
        return f"import pyautogui\npyautogui.{fn}({act.x}, {act.y})"
    if k in ("move", "hover"):
        return None if act.x is None else f"import pyautogui\npyautogui.moveTo({act.x}, {act.y}, duration=0.2)"
    if k == "drag":
        if None in (act.x, act.y, act.x2, act.y2):
            return None
        return (f"import pyautogui\npyautogui.moveTo({act.x}, {act.y})\n"
                f"pyautogui.dragTo({act.x2}, {act.y2}, duration=0.6, button='left')")
    if k == "scroll":
        n = max(1, min(15, act.amount or 3)) * 3
        d = (act.direction or "down").lower()
        at = f", x={act.x}, y={act.y}" if act.x is not None else ""
        if d in ("left", "right"):
            return f"import pyautogui\npyautogui.hscroll({-n if d == 'left' else n}{at})"
        return f"import pyautogui\npyautogui.scroll({n if d == 'up' else -n}{at})"
    if k == "type":
        lines = ["import pyautogui"]
        if act.x is not None:
            lines.append(f"pyautogui.click({act.x}, {act.y})")
        lines.append(f"pyautogui.write({_py(act.text)}, interval=0.02)")
        if act.submit:
            lines.append("pyautogui.press('enter')")
        return "\n".join(lines)
    if k == "key":
        code = pyautogui_combo(act.keys)
        return f"import pyautogui\n" + "\n".join([code] * max(1, min(20, act.repeat))) if code else None
    if k == "wait":
        return "WAIT"
    if k == "open_url":
        url = (act.text or act.target).strip()
        return (f"import pyautogui, time\npyautogui.hotkey('ctrl', 'l')\ntime.sleep(0.3)\n"
                f"pyautogui.write({_py(url)}, interval=0.01)\npyautogui.press('enter')")
    if k == "open_app":
        q = (act.target or "").strip().lower()
        cmd = _LAUNCH.get(q) or (q if re.fullmatch(r"[a-z0-9][a-z0-9._-]{0,40}", q) else "")
        if not cmd:
            return None
        return ("import subprocess\nsubprocess.Popen(" + repr(cmd.split()) +
                ", stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)")
    return None


# ------------------------------------------------------------------------------------------ the agent

class ObuntuPilotAgent:
    """OSWorld agent interface: reset(logger=None); predict(instruction, obs) -> (response, [action, ...])."""

    action_space = "pyautogui"

    def __init__(self, *, base_url: str = "http://127.0.0.1:8080/v1", model: str = "obuntu-actor-vl",
                 ground_mode: str = "retry", use_tree: bool = True, observation_type: str = "screenshot_a11y_tree",
                 transport: Any = None, probe: Any = None, policy: dict[str, Any] | None = None) -> None:
        self.be = LocalVisionPilot(protocol="openai", base_url=base_url, model=model, transport=transport,
                                   probe=probe, timeout=180)
        self.ground_mode = ground_mode if CG is not None else "off"
        self.use_tree = use_tree and observation_type in ("screenshot_a11y_tree", "a11y_tree", "som")
        self.observation_type = observation_type
        self.policy = policy or {"ai": {"mode": "local", "redact_pii": False}, "computer": {}}
        self.log_dir: pathlib.Path | None = None
        self.reset()

    # OSWorld calls reset(runtime_logger) before every task
    def reset(self, logger: logging.Logger | None = None, *_a: Any, **_kw: Any) -> None:
        self.session = None
        self.last: dict[str, Any] | None = None     # the last pointer click, judged on the next screen
        self.first_view: dict[str, Any] | None = None
        self.n = 0
        self.t_model = 0.0
        self.model_calls = 0
        self.last_sig: tuple[str, ...] | None = None
        self.repeats = 0

    def _log(self, row: dict[str, Any]) -> None:
        if self.log_dir is None:
            return
        try:
            self.log_dir.mkdir(parents=True, exist_ok=True)
            with open(self.log_dir / "clicks.jsonl", "a", encoding="utf-8") as f:
                f.write(json.dumps(row) + "\n")
        except OSError:
            pass

    def predict(self, instruction: str, obs: dict[str, Any]) -> tuple[str, list[Any]]:
        from PIL import Image  # type: ignore
        shot = obs.get("screenshot") or b""
        with Image.open(io.BytesIO(shot)) as im:
            w, h = im.size
        els = parse_a11y_tree(obs.get("accessibility_tree"), (w, h)) if self.use_tree else []
        state = screen_state(els, w, h)
        fd, path = tempfile.mkstemp(prefix="osworld-pilot-", suffix=".png")
        with os.fdopen(fd, "wb") as f:
            f.write(shot)
        try:
            if self.session is None:
                self.session = self.be.start(instruction)
            if self.first_view is None:
                self.first_view = V.view(state)
            retry = self._check_last(state, path, instruction)
            if retry is not None:
                return retry
            return self._model_step(instruction, state, path, obs)
        finally:
            pathlib.Path(path).unlink(missing_ok=True)

    # -- the click check and the one retry (pilot_loop._check_click, for OSWorld) ----------------------
    def _check_last(self, state: ScreenState, path: str, instruction: str) -> tuple[str, list[Any]] | None:
        last, self.last = self.last, None
        if last is None or CG is None:
            return None
        g = last["g"]
        vd = V.verdict(last["before"], V.view(state), {"type": last["act"].kind}, True, instruction,
                       start=self.first_view, learned=True)
        geo = Rect(0, 0, state.active_window["w"], state.active_window["h"])
        local = CG.region_changed(last["region"], CG.region_signature(path, g.x, g.y, geo))
        effect, cause = CG.outcome(vd, local, None)
        if effect == "no_effect" and g.hit is None and g.el is None:
            cause = "off_element"
        self._log({"n": last["n"], "check": effect, "cause": cause, "local_change": local, "verify": vd.get("effect"),
                   "verify_conf": vd.get("confidence"), "not_progress": vd.get("not_progress"),
                   "retry_of": last.get("retry_of")})
        if not (self.ground_mode == "retry" and effect == "no_effect" and not last.get("retried")
                and not last["gated"] and last["act"].kind in ("click", "double_click", "right_click")):
            if effect == "no_effect":
                self.session.history.append(f"Check: the last action ('{last['act'].caption()}') changed nothing on "
                                            "the screen. Try something different.")
            return None
        # OSWorld has no accessibility action channel, so "pointer" (same element by mouse) means nothing new here
        pick = CG.retry_target(g, last["act"].say, "")
        if pick is None:
            self.session.history.append(f"Check: the last action ('{last['act'].caption()}') changed nothing on "
                                        "the screen. Try something different.")
            return None
        alt, (rx, ry), _how = pick
        ract = PilotAction(kind=last["act"].kind, x=rx, y=ry, say=f"Retrying on {alt.name[:40]}")
        pa = ract.to_agent_action()
        gated, _ = classify_action_safety(pa["action"], pa, active_window=state.active_window, target_element=alt,
                                          dest_element=None)
        if gated:
            return None
        code = to_pyautogui(ract)
        self.n += 1
        g2 = CG.ground(state, rx, ry, mode_="a11y")
        self._log(dict(CG.log_row(g2, n=self.n, kind=ract.kind, say=ract.say, ok=True, detail="retry", ms=0.0),
                       gated=False, retry_of=last["n"]))
        self.last = {"g": g2, "n": self.n, "act": ract, "gated": False, "retried": True, "retry_of": last["n"],
                     "before": V.view(state), "region": CG.region_signature(path, g2.x, g2.y,
                                                                            Rect(0, 0, state.active_window["w"],
                                                                                 state.active_window["h"]))}
        self.session.history.append(f"Pilot: the click for '{last['act'].caption()}' changed nothing, so Pilot "
                                    f"clicked “{alt.name[:40]}” nearby instead. Check the screen before going on.")
        return f"retry: {alt.name[:40]}", [code]

    # -- one model step -----------------------------------------------------------------------------
    def _model_step(self, instruction: str, state: ScreenState, path: str, raw_obs: dict[str, Any]
                    ) -> tuple[str, list[Any]]:
        from PIL import Image  # type: ignore
        els = select_model_elements(state, compact=True, goal_hint=instruction)
        a11y = format_for_model(state, compact=True, goal_hint=instruction, elements=els, redact=False,
                                system_state="") if els else ""
        if raw_obs.get("user_response"):
            self.session.history.append(f"The user said: {str(raw_obs['user_response'])[:300]}")
        with Image.open(path) as raw:
            im = raw.convert("RGB")
            iw, ih = Geometry.fit(im.width, im.height, self.be.max_image_edge, getattr(self.be, "max_visual_tokens", 0))
            if (iw, ih) != im.size:
                im = im.resize((iw, ih), Image.Resampling.LANCZOS)
            buf = io.BytesIO()
            im.save(buf, format="JPEG", quality=82)
        obs = Observation(a11y_text=a11y, element_ids=[e.id for e in els], active_window=state.active_window,
                          url="", cursor=state.cursor)
        obs.screenshot_b64, obs.screenshot_mime = base64.b64encode(buf.getvalue()).decode("ascii"), "image/jpeg"
        obs.screenshot_path = path
        obs.geometry = Geometry(0, 0, state.active_window["w"], state.active_window["h"], iw, ih)
        t0 = time.monotonic()
        try:
            res = self.be.step(self.session, obs, self.policy)
        except ProviderError as e:
            self.session.history.append(f"Previous reply was unusable: {str(e)[:160]}")
            return f"unusable model reply: {e}", ["WAIT"]
        finally:
            self.t_model += time.monotonic() - t0
            self.model_calls += 1
        if res.done:
            return res.message or "done", ["DONE"]
        if res.question:
            return res.question, []          # OSWorld's user simulator answers; Pilot reads it next step
        if not res.actions:
            return "no action", ["WAIT"]
        # Pilot's own repeat rule (pilot_loop): a note to the model after REPEAT_NUDGE identical turns, and after
        # REPEAT_HANDOFF it hands over to a person. Nobody answers here, so the run ends and OSWorld checks the screen
        # as it is. That is DONE, not FAIL: FAIL would claim the task cannot be done, and zero any partial score.
        sig = tuple(f"{a.kind}|{a.target}|{a.text}|{a.x}|{a.y}" for a in res.actions)
        self.repeats = self.repeats + 1 if sig == self.last_sig else 1
        self.last_sig = sig
        if self.repeats >= REPEAT_HANDOFF:
            self._log({"stuck": True, "repeats": self.repeats, "say": res.actions[0].caption()})
            return "stuck: Pilot would hand over to a person here", ["DONE"]
        if self.repeats >= REPEAT_NUDGE:
            nudge = (f"Note: you have done '{res.actions[0].caption()}' {self.repeats} times "
                     "and the screen did not change. Do something different, or ask_user.")
        else:
            nudge = ""
        act = res.actions[0]
        g = None
        gated = False
        if CG is not None and act.kind in ("click", "double_click", "triple_click", "right_click", "type") \
                and act.x is not None:
            g = CG.ground(state, act.x, act.y, mode_=self.ground_mode, editable=act.kind == "type")
            if g.el is not None:
                act.x, act.y = g.x, g.y
            pa = act.to_agent_action()
            gated, _ = classify_action_safety(pa["action"], pa, active_window=state.active_window,
                                              target_element=g.el or g.hit, dest_element=None)
        code = to_pyautogui(act)
        ok = code is not None
        self.session.record([ActionOutcome(act.call_id, ok=ok, detail="OK" if ok else
                                           f"'{act.kind}' is not available on this computer; use the mouse and keyboard")]
                            + [ActionOutcome(a.call_id, ok=False, skipped=True, detail="Not executed: one action per step.")
                               for a in res.actions[1:]])
        if nudge:
            self.session.history.append(nudge)
        if g is not None:
            self.n += 1
            self._log(dict(CG.log_row(g, n=self.n, kind=act.kind, say=act.say, ok=ok, detail="", ms=0.0), gated=gated))
            self.last = {"g": g, "n": self.n, "act": act, "gated": gated, "before": V.view(state),
                         "region": CG.region_signature(path, g.x, g.y, Rect(0, 0, state.active_window["w"],
                                                                           state.active_window["h"]))}
        return act.say or act.kind, [code if ok else "WAIT"]


def system_prompt_note() -> str:
    """The one line added to Pilot's own system prompt for OSWorld (no Obuntu `set` capability there)."""
    return OSWORLD_RULE


# Pilot's pixel prompt names Obuntu's settings catalog; on OSWorld's GNOME there is no `set`, so drop that part.
jsonplan.PIXELS_SYSTEM = jsonplan.PIXELS_SYSTEM.replace(jsonplan._SETTINGS_RULE, "") + OSWORLD_RULE \
    if jsonplan._SETTINGS_RULE else jsonplan.PIXELS_SYSTEM + OSWORLD_RULE
