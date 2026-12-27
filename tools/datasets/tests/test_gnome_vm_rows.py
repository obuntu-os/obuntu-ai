"""gnome_vm/build_rows.py and collect.py: which AT-SPI elements become targets, and which the walk may click."""
from __future__ import annotations

import pathlib
import random
import sys
import unittest

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "gnome_vm"))
import build_rows as BR  # noqa: E402
import collect as C  # noqa: E402


_n = iter(range(10**6))


def el(name: str, role: str, box: list[int], app: str = "soffice", uid: str | None = None) -> dict:
    """An element; without a uid it is a separate leaf of the app's tree."""
    return {"app": app, "name": name, "role": role, "desc": "", "bbox": box, "depth": 3, "parent": "",
            "uid": uid or f"0.9.{next(_n)}"}


SNAP_W, SNAP_H = 1920, 1080


class CandidateTests(unittest.TestCase):
    def snap(self, *els: dict) -> dict:
        return {"w": SNAP_W, "h": SNAP_H, "active_app": "soffice", "elements": list(els)}

    def names(self, snap: dict) -> list[str]:
        return sorted(c["name"] for c in BR.candidates(snap))

    def test_clickable_named_unique_only(self) -> None:
        s = self.snap(el("Bold", "push button", [10, 10, 40, 40]),
                      el("Save", "push button", [50, 10, 80, 40]), el("save", "menu item", [0, 100, 90, 120]),
                      el("Document body", "paragraph", [0, 200, 900, 400]),
                      el("  ", "push button", [100, 10, 130, 40]), el("/", "label", [140, 10, 150, 40]))
        self.assertEqual(self.names(s), ["Bold"])  # "Save" is ambiguous, a paragraph is not clickable

    def test_held_out_apps_never_targets(self) -> None:
        s = self.snap(el("Filters", "menu", [10, 10, 60, 30], app="GNU Image Manipulation Program (GIMP)"),
                      el("Playback", "menu", [70, 10, 130, 30], app="VLC media player"),
                      el("Format", "menu", [140, 10, 200, 30]))
        self.assertEqual(self.names(s), ["Format"])

    def test_open_dialog_hides_what_is_under_it(self) -> None:
        s = self.snap(el("Bold", "push button", [10, 10, 40, 40], uid="0.1.4"),
                      el("", "dialog", [500, 300, 1400, 800], uid="0.3"),  # popups are often unnamed
                      el("Cancel", "push button", [1200, 740, 1300, 780], uid="0.3.2.1"),
                      el("Copies", "spin button", [600, 400, 700, 430], uid="0.3.0"),
                      el("Grid", "push button", [600, 440, 640, 470], uid="0.30.1"))  # "0.30" is not under "0.3"
        self.assertEqual(self.names(s), ["Cancel", "Copies"])

    def test_menu_bar_title_is_not_an_overlay_but_an_open_menu_is(self) -> None:
        bar = self.snap(el("File", "menu", [0, 0, 40, 24], uid="0.0.0"), el("Bold", "push button", [10, 40, 40, 70]))
        self.assertEqual(self.names(bar), ["Bold", "File"])  # closed: its items are hidden, so not in the snapshot
        # open: the toolbar button lies inside the menu's box but is under it, so only the menu's items count
        opened = self.snap(el("File", "menu", [0, 0, 40, 24], uid="0.0.0"),
                           el("Bold", "push button", [10, 40, 40, 70], uid="0.1.0"),
                           el("Open…", "menu item", [0, 30, 300, 54], uid="0.0.0.0"),
                           el("Recent Documents", "menu", [0, 54, 300, 78], uid="0.0.0.1"))
        self.assertEqual(self.names(opened), ["Open…", "Recent Documents"])

    def test_windows_of_other_apps_above_cover_targets(self) -> None:
        writer = {"pid": 10, "bbox": [0, 0, 1000, 800]}
        chrome = {"pid": 20, "bbox": [500, 0, 1500, 800]}
        bold, save = [10, 10, 40, 40], [600, 10, 640, 40]
        self.assertFalse(BR.covered(bold, 10, [writer, chrome]))
        self.assertTrue(BR.covered(save, 10, [writer, chrome]))     # under Chrome's window
        self.assertFalse(BR.covered(save, 10, [chrome, writer]))    # Writer raised above Chrome
        self.assertTrue(BR.covered(bold, 10, [chrome]))             # no window of its own: stale tree
        popup = {"pid": 10, "bbox": [580, 0, 700, 300]}             # the app's own popup above another app
        self.assertFalse(BR.covered(save, 10, [writer, chrome, popup]))
        self.assertFalse(BR.covered(save, 10, []))                  # no stack recorded: nothing to judge by
        s = {"w": SNAP_W, "h": SNAP_H, "active_app": "soffice", "windows": [writer, chrome],
             "elements": [dict(el("Bold", "push button", bold), pid=10), dict(el("Save", "push button", save), pid=10)]}
        self.assertEqual([c["name"] for c in BR.candidates(s)], ["Bold"])

    def test_only_the_collected_apps_elements_are_targets(self) -> None:
        nautilus = {"pid": 1, "bbox": [100, 80, 1000, 630]}
        firefox = {"pid": 2, "bbox": [1100, 30, 1900, 900]}  # a leftover link-opened browser, beside it
        s = {"w": SNAP_W, "h": SNAP_H, "active_app": "Firefox", "windows": [nautilus, firefox],
             "elements": [dict(el("Documents", "list item", [110, 200, 300, 230], app="org.gnome.Nautilus"), pid=1),
                          dict(el("Donate", "link", [1200, 100, 1300, 130], app="Firefox"), pid=2),
                          dict(el("Home", "list item", [110, 240, 300, 270], app="org.gnome.Nautilus"), pid=1),
                          dict(el("Home", "link", [1200, 200, 1300, 230], app="Firefox"), pid=2)]}
        apps = BR.SCREEN_APPS[BR.screen_label("files-0024")]
        # Firefox is never a target on a Files screen, and its "Home" still makes Nautilus's "Home" ambiguous
        self.assertEqual([c["name"] for c in BR.candidates(s, apps)], ["Documents"])
        self.assertEqual(sorted(c["name"] for c in BR.candidates(s)), ["Documents", "Donate"])
        self.assertEqual(BR.screen_label("text-editor-0007"), "text-editor")
        for label in C.APPS:
            self.assertIn(label, BR.SCREEN_APPS)

    def test_tiny_and_huge_boxes_dropped(self) -> None:
        s = self.snap(el("Dot", "push button", [10, 10, 12, 30]),
                      el("Canvas", "push button", [0, 0, 1900, 1000]), el("OK", "push button", [10, 50, 60, 80]))
        self.assertEqual(self.names(s), ["OK"])

    def test_visible_rejects_flat_boxes(self) -> None:
        px = np.zeros((100, 100), dtype=np.float32)
        px[10:20, 10:20] = 255
        self.assertFalse(BR.visible(px, [50, 50, 90, 90]))
        self.assertTrue(BR.visible(px, [5, 5, 25, 25]))
        self.assertFalse(BR.visible(px, [200, 200, 210, 210]))  # outside the image

    def test_every_kind_has_a_template(self) -> None:
        rng = random.Random(0)
        for kind in set(BR.CLICKABLE.values()):
            self.assertIn("Zoom", BR.instruction({"kind": kind, "name": "Zoom"}, rng))

    def test_gtk4_button_and_child_label_are_not_ambiguous(self) -> None:
        s = self.snap(
            el("Network", "push button", [10, 50, 200, 80], app="gnome-control-center", uid="1.0.1"),
            el("Network", "label", [40, 55, 150, 75], app="gnome-control-center", uid="1.0.1.0"),
            el("Sound", "push button", [10, 90, 200, 120], app="gnome-control-center", uid="1.0.2"),
            el("Sound", "label", [40, 95, 150, 115], app="gnome-control-center", uid="1.0.2.0"),
        )
        got = BR.candidates(s, ("gnome-control-center",), include_labels=False)
        self.assertEqual(sorted(c["name"] for c in got), ["Network", "Sound"])

    def test_recovery_screen_and_gnome_shell_and_spatial_neighbor(self) -> None:
        rec = self.snap(el("Recover Selected", "push button", [100, 100, 220, 130]))
        self.assertTrue(BR.is_recovery_screen(rec["elements"]))
        self.assertEqual(BR.candidates(rec, skip_recovery=True), [])

        app_win = {"pid": 50, "bbox": [66, 32, 1920, 1080]}
        s = {
            "w": SNAP_W, "h": SNAP_H, "active_app": "soffice", "windows": [{"pid": 0, "bbox": [0, 0, 1920, 1080]}, app_win],
            "elements": [
                dict(el("Firefox", "push button", [0, 38, 60, 98], app="gnome-shell", uid="0.1"), pid=10),
                dict(el("Files", "push button", [0, 102, 60, 162], app="gnome-shell", uid="0.2"), pid=10),
                dict(el("Align Left", "push button", [100, 80, 132, 112], app="soffice", uid="1.1"), pid=50),
                dict(el("Align Center", "push button", [136, 80, 168, 112], app="soffice", uid="1.2"), pid=50),
                dict(el("Align Right", "push button", [172, 80, 204, 112], app="soffice", uid="1.3"), pid=50),
            ],
        }
        cands = BR.candidates(s, ("soffice",), include_labels=False, include_shell=True)
        names = {c["name"]: c for c in cands}
        self.assertIn("Firefox", names)
        self.assertIn("Files", names)
        sp_center = BR.spatial_neighbor(names["Align Center"], cands)
        self.assertIsNotNone(sp_center)
        assert sp_center is not None
        self.assertIn(sp_center["landmark"], ("Align Left", "Align Right"))
        sp_files = BR.spatial_neighbor(names["Files"], cands)
        self.assertIsNotNone(sp_files)
        assert sp_files is not None
        self.assertEqual(sp_files["relation"], "directly below")
        self.assertEqual(sp_files["landmark"], "Firefox")


class RewriteTests(unittest.TestCase):
    def test_parse_llm_json_and_spatial_template(self) -> None:
        import rewrite_rows as RW

        parsed = RW.parse_llm_json('<think>hmm</think>{"functional": "Center text horizontally in the cell", '
                                   '"intent": "Align cell contents to the middle", "skip": false}')
        self.assertIsNotNone(parsed)
        assert parsed is not None
        self.assertFalse(parsed["skip"])
        self.assertEqual(parsed["functional"], "Center text horizontally in the cell")

        self.assertIsNone(RW.parse_llm_json('{"functional": "Click (500, 300)", "skip": false}'))
        skipped = RW.parse_llm_json('{"skip": true}')
        self.assertEqual(skipped, {"skip": True, "functional": None, "intent": None})

        sp = RW.make_spatial_instruction(
            {"in_toolbar": True, "is_icon": True, "kind": "button",
             "spatial": {"relation": "immediately to the right of", "landmark": "Align Left", "landmark_kind": "button"}},
            random.Random(0),
        )
        self.assertIsNotNone(sp)
        assert sp is not None
        self.assertIn("Align Left", sp)
        self.assertIn("immediately to the right of", sp)

        det_cell = RW.deterministic_rewrite({"app": "calc", "meta": {"role": "table cell", "name": "H1"}})
        self.assertIsNotNone(det_cell)
        assert det_cell is not None
        self.assertIn("H1", det_cell["functional"])
        self.assertFalse(RW.passes_specificity("Toggle the primary mouse button setting", "Left"))
        self.assertTrue(RW.passes_specificity("Set the left mouse button as primary", "Left"))


class WalkTests(unittest.TestCase):
    def test_walk_never_clicks_unsafe_or_held_out(self) -> None:
        snap = {"elements": [el("Quit", "menu item", [0, 0, 9, 9]), el("Close document", "push button", [0, 0, 9, 9]),
                             el("Move to Trash", "menu item", [0, 0, 9, 9]), el("Power Off…", "push button", [0, 0, 9, 9]),
                             el("Filters", "menu", [0, 0, 9, 9], app="GIMP"),
                             el("Activities", "push button", [0, 0, 9, 9], app="gnome-shell"),
                             el("Insert", "menu", [0, 0, 9, 9])]}
        picks = {(C.choose_action(snap, random.Random(i)) or {}).get("name") for i in range(200)}
        self.assertEqual(picks, {"Insert", None})
        # a Thunderbird walk never clicks the Firefox window that Thunderbird opened
        tb = {"elements": [el("Sign in", "push button", [0, 0, 9, 9], app="Thunderbird"),
                           el("Donate", "link", [0, 0, 9, 9], app="Firefox")]}
        picks = {(C.choose_action(tb, random.Random(i), BR.SCREEN_APPS["thunderbird"]) or {}).get("name")
                 for i in range(200)}
        self.assertEqual(picks, {"Sign in", None})

    def test_settings_panels_and_apps_skip_held_out(self) -> None:
        self.assertFalse(any(BR.held_out(a) for a in C.APPS))
        for app in ("vlc", "VLC media player", "gimp-2.10", "GNU Image Manipulation Program (GIMP)", "Blender"):
            self.assertTrue(BR.held_out(app), app)
        for app in ("soffice", "Google Chrome", "Thunderbird", "gnome-control-center", "Code"):
            self.assertFalse(BR.held_out(app), app)


if __name__ == "__main__":
    unittest.main()
