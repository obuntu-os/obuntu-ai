"""obuntu-inferd's OpenAI-compatible endpoint: template, refusals and repeat guesses (no model needed)."""
from __future__ import annotations

import base64
import json
import os
import pathlib
import random
import shutil
import subprocess
import tempfile
import unittest

HERE = pathlib.Path(__file__).resolve().parent
CXX = shutil.which("g++") or shutil.which("clang++")
INCLUDE = next((d for d in (pathlib.Path(os.environ.get("LLAMA_CPP_DIR", "/nonexistent")) / "vendor", pathlib.Path("/usr/include"))
                if (d / "nlohmann/json.hpp").is_file()), None)


def user(content: object, **kw: object) -> dict:
    return {"messages": [{"role": "user", "content": content}], **kw}


def picture(url: str) -> dict:
    return {"type": "image_url", "image_url": {"url": url}}


@unittest.skipUnless(CXX and INCLUDE, "needs a C++ compiler and nlohmann/json (set LLAMA_CPP_DIR)")
class ChatApiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.td = tempfile.TemporaryDirectory()
        cls.exe = str(pathlib.Path(cls.td.name) / "chat")
        subprocess.run([CXX, "-std=c++20", "-O1", "-Wall", "-Wextra", "-Werror", "-isystem", str(INCLUDE), str(HERE / "chat_cli.cpp"),
                        "-o", cls.exe], check=True)

    @classmethod
    def tearDownClass(cls) -> None:
        cls.td.cleanup()

    def run_cli(self, op: str, items: list) -> list:
        return json.loads(subprocess.run([self.exe, op], input=json.dumps(items).encode(), check=True, capture_output=True).stdout)

    def test_template_and_image(self) -> None:
        raw = [random.Random(n).randbytes(n) for n in (1, 2, 3, 257)]
        for data in raw:
            url = "data:image/png;base64," + base64.b64encode(data).decode()
            r, = self.run_cli("parse", [{"messages": [{"role": "system", "content": "S"},
                                                      {"role": "user", "content": [{"type": "text", "text": "A"}, picture(url), {"type": "text", "text": "B"}]}],
                                         "max_tokens": 9, "logprobs": True, "temperature": 0.0, "model": "x"}])
            self.assertEqual(r["before"], "<|im_start|>system\nS<|im_end|>\n<|im_start|>user\nA")
            self.assertEqual(r["after"], "B<|im_end|>\n<|im_start|>assistant\n")
            self.assertEqual(bytes(r["image"]), data)
            self.assertEqual((r["max_tokens"], r["logprobs"], r["stream"]), (9, True, False))
        r, = self.run_cli("parse", [user("hi")])
        self.assertEqual((r["before"], r["after"], r["has_image"]), ("<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n", "", False))

    def test_refuses_what_it_cannot_do(self) -> None:
        png = picture("data:image/png;base64,AAAA")
        bad = [{}, {"messages": []}, [], {"messages": [{"content": "x"}]}, {"messages": [{"role": "tool", "content": "x"}]},
               user("x", tools=[{"type": "function"}]), user("x", response_format={"type": "json_object"}), user("x", stop=["a"]),
               user("x", chat_template_kwargs={"enable_thinking": False}), user("x", n=2), user("x", max_tokens="many"),
               user([picture("file:///etc/passwd")]), user([picture("http://127.0.0.1/a.png")]), user([picture("data:image/png;base64,**")]),
               user([png, png]), user([{"type": "input_audio"}])]
        for item, r in zip(bad, self.run_cli("parse", bad), strict=True):
            self.assertIn("error", r, item)
        ok = [user("x", tools=[], stop=None, response_format={"type": "text"}, n=1)]
        self.assertNotIn("error", self.run_cli("parse", ok)[0])

    def test_guesses_continue_earlier_answers(self) -> None:
        old = [1, 2, 3, 4, 5, 6, 7]
        cases = [([old], [1], 3, [2, 3, 4]), ([old], [9, 2, 3, 4], 10, [5, 6, 7]), ([old], [2], 3, []), ([old], [5, 6, 7], 3, []),
                 ([[1, 8, 9], old], [1], 2, [8, 9]), ([], [1], 4, []), ([old], [1, 2, 3], 0, [])]
        got = self.run_cli("guess", [{"past": p, "out": o, "most": m} for p, o, m, _ in cases])
        self.assertEqual(got, [w for *_, w in cases])


if __name__ == "__main__":
    unittest.main()
