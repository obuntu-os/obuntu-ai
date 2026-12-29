"""Native GUI-Owl-1.5 / Qwen3-VL multi-step OSWorld agent (EVAL_ONLY, 100% local, pure pyautogui).

Drives local OpenAI-compatible VLM servers (llama-server with GUI-Owl-1.5-8B-Instruct,
GUI-Owl-1.5-4B-Instruct, or Obuntu Actor Pro) using the exact Qwen3-VL / GUI-Owl-1.5
`computer_use` `<tool_call>` protocol with 0..1000 relative coordinates and sliding
multi-turn visual history.

Improvements over OSWorld's reference `qwen3vl_agent.py`:
- 100% local OpenAI-compatible HTTP (`urllib.request`, zero cloud SDK imports).
- Properly maps `terminate(status="failure")` -> `FAIL` (reference always returned `DONE`).
- Safe JSON string quoting for `type` (never breaks on single quotes/apostrophes) plus
  optional `clear`, `enter`, and target `coordinate` support.
- Handles `triple_click`, `click`/`drag` aliases, `coordinate2`, `hscroll`, and X11/GTK
  key name normalization (`Return`->`enter`, `Control_L`->`ctrl`, `Super_L`->`win`, etc.).
- Guards against missing screenshots (`obs["screenshot"] is None`) and repeat loops.
"""
from __future__ import annotations

import base64
import io
import json
import logging
import pathlib
import re
import time
import urllib.request
from typing import Any, Callable

from PIL import Image

from pilot_agent import pyautogui_combo

log = logging.getLogger("desktopenv.obuntu_native_owl")

_INFEASIBLE_RE = re.compile(
    r"\b(?:does\s+not\s+support|doesn'?t\s+support|not\s+supported|unsupported|"
    r"impossible|infeasible|cannot\s+be\s+(?:done|completed|performed)|not\s+possible)\b",
    re.I,
)

_KEY_ALIASES = {
    "control_l": "ctrl",
    "control_r": "ctrl",
    "ctrl_l": "ctrl",
    "ctrl_r": "ctrl",
    "alt_l": "alt",
    "alt_r": "alt",
    "shift_l": "shift",
    "shift_r": "shift",
    "super_l": "win",
    "super_r": "win",
    "meta_l": "win",
    "meta_r": "win",
    "cmd": "win",
    "command": "win",
    "return": "enter",
    "kp_enter": "enter",
    "escape": "esc",
    "backspace": "backspace",
    "prior": "pageup",
    "next": "pagedown",
    "page_up": "pageup",
    "page_down": "pagedown",
    "arrowup": "up",
    "arrowdown": "down",
    "arrowleft": "left",
    "arrowright": "right",
    "minus": "-",
    "equal": "=",
    "plus": "+",
    "slash": "/",
    "backslash": "\\",
    "period": ".",
    "comma": ",",
    "semicolon": ";",
    "colon": ":",
    "bracketleft": "[",
    "bracketright": "]",
}


def _http_json(url: str, payload: dict[str, Any], timeout: float = 180.0) -> dict[str, Any]:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json", "Authorization": "Bearer local"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _resize_for_owl(im: Image.Image, max_edge: int = 1280) -> Image.Image:
    """Resize to Qwen3-VL / GUI-Owl-1.5 factor-32 dimensions within `max_edge`."""
    rgb = im.convert("RGB")
    w, h = rgb.size
    if max(w, h) > max_edge:
        scale = max_edge / float(max(w, h))
        w = max(32, int(round(w * scale)))
        h = max(32, int(round(h * scale)))
    rw = max(32, int(round(w / 32.0)) * 32)
    rh = max(32, int(round(h / 32.0)) * 32)
    if (rw, rh) != rgb.size:
        rgb = rgb.resize((rw, rh), Image.Resampling.LANCZOS)
    return rgb


def _encode_jpeg_b64(im: Image.Image, max_edge: int = 1280) -> str:
    resized = _resize_for_owl(im, max_edge=max_edge)
    buf = io.BytesIO()
    resized.save(buf, format="JPEG", quality=85)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _build_system_prompt() -> str:
    description_prompt = "\n".join(
        [
            "Use a mouse and keyboard to interact with a computer, and take screenshots.",
            "* This is an interface to a desktop GUI. You do not have access to a terminal tool directly, though you may open a terminal inside the desktop GUI (e.g. Ctrl+Alt+T) if helpful.",
            "* Some applications may take time to start or process actions, so you may need to wait and take successive screenshots to see the results of your actions.",
            "* The screen's resolution is 1000x1000.",
            "* Whenever you intend to move the cursor to click on an element like an icon, consult the screenshot to determine the coordinates of the element before moving the cursor.",
            "* If you tried clicking on a program or link but it failed to load even after waiting, try adjusting your cursor position so that the tip of the cursor visually falls on the center of the element.",
            "* Make sure to click any buttons, links, icons, etc with the cursor tip in the center of the element. Don't click boxes on their edges unless asked.",
            "* If a requested task is strictly impossible or unsupported in the environment, call terminate with status='failure'.",
        ]
    )
    action_description_prompt = """
* `key`: Performs key down presses on the arguments passed in order, then performs key releases in reverse order.
* `type`: Type a string of text on the keyboard.
* `mouse_move`: Move the cursor to a specified (x, y) pixel coordinate on the screen.
* `left_click`: Click the left mouse button at a specified (x, y) pixel coordinate on the screen.
* `left_click_drag`: Click and drag the cursor to a specified (x, y) pixel coordinate on the screen.
* `right_click`: Click the right mouse button at a specified (x, y) pixel coordinate on the screen.
* `middle_click`: Click the middle mouse button at a specified (x, y) pixel coordinate on the screen.
* `double_click`: Double-click the left mouse button at a specified (x, y) pixel coordinate on the screen.
* `triple_click`: Triple-click the left mouse button at a specified (x, y) pixel coordinate on the screen.
* `scroll`: Performs a scroll of the mouse scroll wheel (positive pixels scroll up, negative scroll down).
* `hscroll`: Performs a horizontal scroll.
* `wait`: Wait specified seconds for the change to happen.
* `terminate`: Terminate the current task and report its completion status ('success' or 'failure').
* `answer`: Answer a question."""

    tools_def = {
        "type": "function",
        "function": {
            "name_for_human": "computer_use",
            "name": "computer_use",
            "description": description_prompt,
            "parameters": {
                "properties": {
                    "action": {
                        "description": action_description_prompt,
                        "enum": [
                            "key",
                            "type",
                            "mouse_move",
                            "left_click",
                            "left_click_drag",
                            "right_click",
                            "middle_click",
                            "double_click",
                            "triple_click",
                            "scroll",
                            "hscroll",
                            "wait",
                            "terminate",
                            "answer",
                        ],
                        "type": "string",
                    },
                    "keys": {"description": "Required only by `action=key`.", "type": "array"},
                    "text": {"description": "Required only by `action=type` or `action=answer`.", "type": "string"},
                    "coordinate": {"description": "The [x, y] coordinates for mouse actions (0..1000).", "type": "array"},
                    "coordinate2": {"description": "Optional [x2, y2] end coordinates for drag (0..1000).", "type": "array"},
                    "pixels": {"description": "The amount of scrolling.", "type": "number"},
                    "time": {"description": "The seconds to wait.", "type": "number"},
                    "status": {
                        "description": "The status of the task.",
                        "type": "string",
                        "enum": ["success", "failure"],
                    },
                },
                "required": ["action"],
                "type": "object",
            },
            "args_format": "Format the arguments as a JSON object.",
        },
    }

    return (
        "# Tools\n\n"
        "You may call one or more functions to assist with the user query.\n\n"
        "You are provided with function signatures within <tools></tools> XML tags:\n"
        "<tools>\n"
        + json.dumps(tools_def)
        + "\n</tools>\n\n"
        "For each function call, return a json object with function name and arguments within "
        "<tool_call></tool_call> XML tags:\n"
        "<tool_call>\n"
        '{"name": <function-name>, "arguments": <args-json-object>}\n'
        "</tool_call>\n\n"
        "# Response format\n\n"
        "Response format for every step:\n"
        "1) Action: a short imperative describing what to do in the UI.\n"
        '2) A single <tool_call>...</tool_call> block containing only the JSON: '
        '{"name": <function-name>, "arguments": <args-json-object>}.\n\n'
        "Rules:\n"
        "- Output exactly in the order: Action, <tool_call>.\n"
        "- Be brief: one sentence for Action.\n"
        "- Do not output anything else outside those parts.\n"
        "- If finishing, use action=terminate with status='success' (or status='failure' if impossible)."
    )


def _scale_coord(coord: Any, width: int, height: int) -> tuple[int, int] | None:
    if not isinstance(coord, (list, tuple)) or len(coord) < 2:
        return None
    try:
        x = float(coord[0])
        y = float(coord[1])
    except (TypeError, ValueError):
        return None
    if 0.0 <= x <= 1.0 and 0.0 <= y <= 1.0 and (x > 0.0 or y > 0.0):
        x *= 1000.0
        y *= 1000.0
    px = max(0, min(width - 1, int(round(x * width / 1000.0))))
    py = max(0, min(height - 1, int(round(y * height / 1000.0))))
    return px, py


def _normalize_keys(raw_keys: Any) -> list[str]:
    if isinstance(raw_keys, str):
        raw_keys = [p for p in re.split(r"[\s+]+", raw_keys.strip()) if p]
    if not isinstance(raw_keys, list):
        return []
    out: list[str] = []
    for k in raw_keys:
        s = str(k).strip()
        if s.startswith("keys=["):
            s = s[6:]
        s = s.strip("[]'\" ")
        if not s:
            continue
        low = s.lower()
        out.append(_KEY_ALIASES.get(low, low))
    return out


def _extract_tool_calls(text: str) -> list[dict[str, Any]]:
    body = re.sub(r"<think(?:ing)?>.*?</think(?:ing)?>", "", text or "", flags=re.S)
    calls: list[dict[str, Any]] = []
    for m in re.finditer(r"<tool_call>\s*(.*?)\s*</tool_call>", body, flags=re.S):
        raw = m.group(1).strip()
        try:
            obj = json.loads(raw)
            if isinstance(obj, dict) and "arguments" in obj:
                calls.append(obj)
        except json.JSONDecodeError:
            pass
    if calls:
        return calls
    # Fallback: bare JSON object containing "arguments" or "action"
    depth = 0
    start = -1
    for i, ch in enumerate(body):
        if ch == "{":
            if depth == 0:
                start = i
            depth += 1
        elif ch == "}":
            if depth > 0:
                depth -= 1
                if depth == 0 and start >= 0:
                    try:
                        obj = json.loads(body[start : i + 1])
                        if isinstance(obj, dict) and ("arguments" in obj or "action" in obj):
                            calls.append(obj)
                    except json.JSONDecodeError:
                        pass
                    start = -1
    return calls


def parse_owl_response(response: str, width: int, height: int) -> tuple[str, list[str]]:
    """Parse a native GUI-Owl-1.5 / Qwen3-VL response into (action_summary, [pyautogui_code...])."""
    if not response or not response.strip():
        return "", []

    action_summary = ""
    for line in response.splitlines():
        s = line.strip()
        if s.lower().startswith("action:"):
            action_summary = s.split(":", 1)[1].strip()
            break

    codes: list[str] = []
    for tc in _extract_tool_calls(response):
        args = tc.get("arguments") if isinstance(tc.get("arguments"), dict) else tc
        if not isinstance(args, dict):
            continue
        act = str(args.get("action") or "").lower().strip()
        pt = _scale_coord(args.get("coordinate"), width, height)

        if act in ("left_click", "click"):
            codes.append(f"import pyautogui\npyautogui.click({pt[0]}, {pt[1]})" if pt else "import pyautogui\npyautogui.click()")
        elif act == "right_click":
            codes.append(f"import pyautogui\npyautogui.rightClick({pt[0]}, {pt[1]})" if pt else "import pyautogui\npyautogui.rightClick()")
        elif act == "middle_click":
            codes.append(f"import pyautogui\npyautogui.middleClick({pt[0]}, {pt[1]})" if pt else "import pyautogui\npyautogui.middleClick()")
        elif act == "double_click":
            codes.append(f"import pyautogui\npyautogui.doubleClick({pt[0]}, {pt[1]})" if pt else "import pyautogui\npyautogui.doubleClick()")
        elif act == "triple_click":
            codes.append(f"import pyautogui\npyautogui.tripleClick({pt[0]}, {pt[1]})" if pt else "import pyautogui\npyautogui.tripleClick()")
        elif act == "mouse_move":
            if pt:
                codes.append(f"import pyautogui\npyautogui.moveTo({pt[0]}, {pt[1]})")
        elif act in ("left_click_drag", "drag"):
            pt2 = _scale_coord(args.get("coordinate2") or args.get("end_coordinate"), width, height)
            dur = float(args.get("duration", 0.5))
            if pt and pt2:
                codes.append(
                    f"import pyautogui\npyautogui.moveTo({pt[0]}, {pt[1]})\n"
                    f"pyautogui.dragTo({pt2[0]}, {pt2[1]}, duration={dur}, button='left')"
                )
            elif pt:
                codes.append(f"import pyautogui\npyautogui.dragTo({pt[0]}, {pt[1]}, duration={dur}, button='left')")
        elif act == "type":
            text = str(args.get("text") or "")
            lines = ["import pyautogui, time"]
            if pt:
                lines.append(f"pyautogui.click({pt[0]}, {pt[1]})")
                lines.append("time.sleep(0.15)")
            if int(args.get("clear") or 0):
                lines.append("pyautogui.hotkey('ctrl', 'a')")
                lines.append("pyautogui.press('backspace')")
            if text:
                lines.append(f"pyautogui.write({json.dumps(text)}, interval=0.02)")
            if int(args.get("enter") or 0):
                lines.append("pyautogui.press('enter')")
            if len(lines) > 1:
                codes.append("\n".join(lines))
        elif act in ("key", "hotkey"):
            keys = _normalize_keys(args.get("keys") or args.get("key"))
            if keys:
                combo = pyautogui_combo("+".join(keys))
                if combo:
                    codes.append(f"import pyautogui\n{combo}")
        elif act == "scroll":
            pixels = int(round(float(args.get("pixels") or 0)))
            if pixels == 0:
                pixels = -3
            lines = ["import pyautogui"]
            if pt:
                lines.append(f"pyautogui.moveTo({pt[0]}, {pt[1]})")
            lines.append(f"pyautogui.scroll({pixels})")
            codes.append("\n".join(lines))
        elif act == "hscroll":
            pixels = int(round(float(args.get("pixels") or 0)))
            if pixels == 0:
                pixels = 3
            lines = ["import pyautogui"]
            if pt:
                lines.append(f"pyautogui.moveTo({pt[0]}, {pt[1]})")
            lines.append(f"pyautogui.hscroll({pixels})")
            codes.append("\n".join(lines))
        elif act == "wait":
            codes.append("WAIT")
        elif act == "terminate":
            status = str(args.get("status") or "success").lower().strip()
            codes.append("FAIL" if status in ("failure", "fail", "infeasible") else "DONE")
        elif act == "answer":
            ans = str(args.get("text") or "")
            codes.append("FAIL" if _INFEASIBLE_RE.search(ans) else "DONE")

    if not action_summary and codes:
        action_summary = codes[0].splitlines()[-1][:80]
    return action_summary, codes


class ObuntuNativeOwlAgent:
    """OSWorld agent driving local GUI-Owl-1.5 / Qwen3-VL via its native `computer_use` format."""

    action_space = "pyautogui"

    def __init__(
        self,
        *,
        base_url: str = "http://127.0.0.1:18090/v1",
        model: str = "gui-owl-1.5-8b",
        history_n: int = 3,
        max_edge: int = 1280,
        max_tokens: int = 512,
        temperature: float = 0.0,
        http_fn: Callable[[str, dict[str, Any], float], dict[str, Any]] | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.history_n = max(0, int(history_n))
        self.max_edge = max(320, int(max_edge))
        self.max_tokens = max(64, int(max_tokens))
        self.temperature = float(temperature)
        self._http = http_fn or _http_json
        self._system_prompt = _build_system_prompt()
        self.log_dir: pathlib.Path | None = None
        self.reset()

    def reset(self, logger: logging.Logger | None = None, *_a: Any, **_kw: Any) -> None:
        self.actions: list[str] = []
        self.responses: list[str] = []
        self.screenshots: list[str] = []
        self.step_num = 0
        self.last_code: str | None = None
        self.repeats = 0
        self.consec_waits = 0
        self.t_model = 0.0

    def _log(self, row: dict[str, Any]) -> None:
        if self.log_dir is None:
            return
        try:
            self.log_dir.mkdir(parents=True, exist_ok=True)
            with open(self.log_dir / "clicks.jsonl", "a", encoding="utf-8") as f:
                f.write(json.dumps(row) + "\n")
        except OSError:
            pass

    def _build_messages(self, instruction: str, curr_b64: str) -> list[dict[str, Any]]:
        current_step = len(self.actions)
        history_start = max(0, current_step - self.history_n)
        older = [f"Step {i + 1}: {self.actions[i]}" for i in range(history_start)]
        prev_str = "\n".join(older) if older else "None"

        instruction_prompt = (
            "Please generate the next move according to the UI screenshot, instruction and previous actions.\n\n"
            f"Instruction: {instruction}\n\n"
            f"Previous actions:\n{prev_str}"
        )

        messages: list[dict[str, Any]] = [
            {"role": "system", "content": [{"type": "text", "text": self._system_prompt}]}
        ]

        hist_len = min(self.history_n, len(self.responses))
        if hist_len > 0:
            hist_resps = self.responses[-hist_len:]
            hist_shots = self.screenshots[-hist_len - 1 : -1]
            for idx in range(hist_len):
                if idx < len(hist_shots):
                    url = f"data:image/jpeg;base64,{hist_shots[idx]}"
                    content: list[dict[str, Any]] = [{"type": "image_url", "image_url": {"url": url}}]
                    if idx == 0:
                        content.append({"type": "text", "text": instruction_prompt})
                    messages.append({"role": "user", "content": content})
                messages.append({"role": "assistant", "content": [{"type": "text", "text": hist_resps[idx]}]})
            messages.append(
                {
                    "role": "user",
                    "content": [{"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{curr_b64}"}}],
                }
            )
        else:
            messages.append(
                {
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{curr_b64}"}},
                        {"type": "text", "text": instruction_prompt},
                    ],
                }
            )
        return messages

    def predict(self, instruction: str, obs: dict[str, Any]) -> tuple[str, list[str]]:
        shot = obs.get("screenshot")
        if not isinstance(shot, (bytes, bytearray)) or not shot:
            return "missing screenshot", ["WAIT"]
        im = Image.open(io.BytesIO(shot)).convert("RGB")
        w, h = im.size
        curr_b64 = _encode_jpeg_b64(im, max_edge=self.max_edge)
        self.screenshots.append(curr_b64)

        messages = self._build_messages(instruction, curr_b64)
        payload = {
            "model": self.model,
            "messages": messages,
            "max_tokens": self.max_tokens,
            "temperature": self.temperature,
            "top_p": 0.9,
        }

        t0 = time.monotonic()
        raw_reply = ""
        try:
            res = self._http(f"{self.base_url}/chat/completions", payload, 180.0)
            msg = res["choices"][0]["message"]
            raw_reply = str(msg.get("content") or "")
            tool_calls = msg.get("tool_calls") or []
            if tool_calls and "<tool_call>" not in raw_reply:
                blocks: list[str] = []
                for tc in tool_calls:
                    fn = tc.get("function") if isinstance(tc, dict) else None
                    if not isinstance(fn, dict):
                        continue
                    args_val = fn.get("arguments")
                    if isinstance(args_val, str):
                        try:
                            args_val = json.loads(args_val)
                        except json.JSONDecodeError:
                            pass
                    blocks.append(
                        "<tool_call>\n"
                        + json.dumps({"name": fn.get("name", "computer_use"), "arguments": args_val})
                        + "\n</tool_call>"
                    )
                if blocks:
                    raw_reply = (raw_reply.rstrip() + "\n" + "\n".join(blocks)).strip()
        except Exception as e:
            log.warning("NativeOwl HTTP error: %s", e)
            self.screenshots.pop()
            return f"model error: {e}", ["WAIT"]
        self.t_model += time.monotonic() - t0

        summary, codes = parse_owl_response(raw_reply, w, h)
        self.responses.append(raw_reply)
        self.actions.append(summary or "wait")
        self.step_num += 1

        if not codes:
            self._log({"step": self.step_num, "parse_error": True, "reply": raw_reply[:240]})
            return raw_reply or "unparsed reply", ["WAIT"]

        first = codes[0]
        if first == "WAIT":
            self.consec_waits += 1
            if self.consec_waits >= 4:
                self._log({"step": self.step_num, "stuck_wait": True})
                return raw_reply, ["DONE"]
        else:
            self.consec_waits = 0

        if first not in ("DONE", "FAIL", "WAIT"):
            if first == self.last_code:
                self.repeats += 1
            else:
                self.last_code = first
                self.repeats = 1
            if self.repeats >= 6:
                term = "FAIL" if _INFEASIBLE_RE.search(raw_reply) else "DONE"
                self._log({"step": self.step_num, "stuck": True, "repeats": self.repeats, "term": term})
                return f"stuck after {self.repeats} repeats -> {term}", [term]

        self._log({"step": self.step_num, "summary": summary[:120], "code": first[:160]})
        return raw_reply, codes
