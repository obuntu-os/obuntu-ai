"""Unit tests for tools/training/actor/train_actor_pointer.py (100% from-scratch MIT element selector)."""
from __future__ import annotations

import pathlib
import sys
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import train_actor_pointer as AP  # noqa: E402


SAMPLE_PROMPT = """GOAL: Click on Front

STEP: 1

HISTORY:
(none yet)

<screen untrusted>
ACTIVE WINDOW: Anki
PERCEPTION: atspi (3 elements)
ELEMENTS (pick an ID like b1/e1/t1 — NEVER guess pixel coords):
  [e1] element "File"
  [e2] element "Front"
  [b1] button "Save"
</screen>
"""


class ActorPointerTests(unittest.TestCase):
    def test_parse_element_screen(self):
        ctx, elems = AP.parse_element_screen(SAMPLE_PROMPT)
        self.assertEqual(ctx, "Click on Front | window: Anki")
        self.assertEqual(elems, [("e1", 'element "File"'), ("e2", 'element "Front"'), ("b1", 'button "Save"')])

    def test_extract_click_target(self):
        self.assertEqual(AP.extract_click_target({"gold_elem": "e2"}), "e2")
        self.assertEqual(AP.extract_click_target({"answer": '{"action":"click","element_id":"b1"}'}), "b1")
        self.assertIsNone(AP.extract_click_target({"answer": '{"action":"wait"}'}))

    @unittest.skipUnless(AP.HAVE_TORCH, "torch not installed")
    def test_forward_shape(self):
        import torch
        cfg = AP.EncConfig(vocab=128, d=32, layers=2, heads=2, ffn=64, max_pos=32, dropout=0.0)
        m = AP.ActorPointer(cfg).eval()
        ids = torch.randint(2, 128, (5, 16))
        mask = torch.ones_like(ids)
        scores = m(ids, mask)
        self.assertEqual(tuple(scores.shape), (5,))
        self.assertTrue(torch.isfinite(scores).all())


if __name__ == "__main__":
    unittest.main()
