"""Synthetic UI-text crops: fills the gaps real screen datasets leave (Obuntu's themes/fonts, British English,
dark and light panels, small hinted text). Renders with common open-licensed Linux UI fonts at screen sizes, then
resizes to the recogniser height exactly the way crops.crop_array does for real crops."""
from __future__ import annotations

import glob
import random
import sys
import os

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from crops import CHARSET  # noqa: E402

H = 32
MAXW = 320
_OK = set(CHARSET)
FONT_GLOBS = [
    "/usr/share/fonts/truetype/ubuntu/Ubuntu*.ttf", "/usr/share/fonts/truetype/ubuntu/UbuntuSans*.ttf",
    "/usr/share/fonts/truetype/ubuntu/UbuntuMono*.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans*.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSansMono*.ttf", "/usr/share/fonts/truetype/liberation/Liberation*.ttf",
    "/usr/share/fonts/truetype/noto/NotoSans-*.ttf", "/usr/share/fonts/truetype/noto/NotoSansMono-*.ttf",
    "/usr/share/fonts/opentype/inter/Inter-[RMSB]*.otf", "/usr/share/fonts/truetype/inter/Inter-*.ttf",
    "/usr/share/fonts/truetype/jetbrains-mono/JetBrainsMono-[RMSB]*.ttf",
    "/usr/share/fonts/truetype/firacode/FiraCode-[RMSB]*.ttf", "/usr/share/fonts/truetype/cantarell/*.ttf",
    "/usr/share/fonts/opentype/cantarell/*.otf", "/usr/share/fonts/truetype/roboto/**/*.ttf", "/usr/share/fonts/truetype/lato/*.ttf",
]

# British English + common UI vocabulary (seed list; extended at train time with words from labels/docs)
UI_WORDS = """File Edit View Insert Format Tools Help Window Settings Preferences Options Colour Colours Organise Licence Programme
Behaviour Centre Catalogue Favourites Customise Analyse Realise Recognise Cancel OK Apply Close Open Save Save As Print Undo Redo Cut Copy
Paste Delete Rename Select All Find Replace Search Home Back Forward Refresh Reload New Folder Document Image Video Audio Network Wi-Fi
Bluetooth Display Keyboard Mouse Sound Power Battery Update Updates Install Uninstall Remove Add Create Export Import Browse Download
Downloads Desktop Documents Pictures Music Trash Recent Starred Bookmarks History Extensions Privacy Security Accessibility Language
Region Date Time Users Accounts Sharing About Version Default Custom Advanced General Appearance Theme Dark Light Font Size Zoom Fit
Width Height Layer Layers Brush Pencil Eraser Fill Text Shape Filter Effects Canvas Preview Properties Name Type Modified Created
Owner Permissions Size Location Status Enabled Disabled On Off Yes No Continue Next Previous Finish Skip Retry Ignore Details Summary
Notifications Terminal Editor Browser Calculator Calendar Mail Contacts Files Software Store System Monitor Disk Memory Processor
Graphics Storage Printers Scanners Firewall Backup Restore Snapshot Session Logout Shutdown Restart Suspend Lock Screen Brightness
Volume Mute Microphone Camera Location Services Sign in Sign out Password Username Email Address Phone Cancel Confirm Warning Error
Information Question Success Failed Loading Please wait Not responding Untitled Draft Sent Inbox Spam Archive Compose Reply Forward
Table Row Column Cell Sheet Chart Slide Page Paragraph Heading Bold Italic Underline Align Left Right Centre Justify Indent Spacing
""".split()
PHRASES = ["Open with", "Save a copy", "Page {n} of {m}", "{n} items", "{n} of {m} selected", "Last modified {n} days ago",
           "Are you sure?", "No results found", "Search or type a URL", "Type here to search", "Show hidden files",
           "Check for updates", "Restart now", "Name (required)", "Take a screenshot", "Add to favourites", "Colour scheme",
           "Organise by date", "Enable notifications", "Press {k} to continue", "What's new", "Don't save",
           "Search Ctrl+K", "Open file Ctrl+O", "Line {n}, Col {m}", "{n} object(s) selected",
           "Remaining time: {n:02d}:{m:02d}:{s:02d}", "Elapsed time: {n:02d}:{m:02d}.{s:02d}",
           "Default: {n}", "Zoom {n}%", "UTF-8", "Read only", "Save as…"]
KEYS = ["Ctrl", "Alt", "Shift", "Super", "Tab", "Enter", "Esc", "F{n}", "Del", "Space"]
PATH_BITS = ["home", "usr", "etc", "var", "opt", "tmp", "Documents", "Downloads", "Pictures", "src", "share", "local"]
FILE_EXTS = [".txt", ".png", ".conf", ".pdf", ".py", ".md", ".json", ".odt", ".ods", ".deb", ".gz", ".7z"]


def extra_words(paths: list[str], limit: int = 6000) -> list[str]:
    import collections
    import re
    c: collections.Counter = collections.Counter()
    for p in paths:
        try:
            for w in re.findall(r"[A-Za-z]{2,14}", open(p, encoding="utf8", errors="ignore").read()):
                c[w] += 1
        except OSError:
            pass
    return [w for w, n in c.most_common(limit) if n >= 2]


class Synth:
    def __init__(self, vocab: list[str] | None = None, labels: list[str] | None = None, seed: int = 0):
        self.rng = random.Random(seed)
        self.fonts = sorted({f for g in FONT_GLOBS for f in glob.glob(g, recursive=True) if "Italic" not in f and "Display" not in f})
        if not self.fonts:
            raise RuntimeError("no fonts found for synthetic text")
        self.vocab = list(UI_WORDS) + (vocab or [])
        self.labels = labels or []
        self._cache: dict = {}

    def font(self, path: str, size: int):
        from PIL import ImageFont
        k = (path, size)
        if k not in self._cache:
            if len(self._cache) > 400:
                self._cache.clear()
            f = ImageFont.truetype(path, size)
            try:
                if "[" in path:      # variable font: pick a weight
                    f.set_variation_by_axes([self.rng.choice((400, 500, 700))] if "wdth" not in path else [100, self.rng.choice((400, 500, 700))])
            except Exception:  # noqa: BLE001
                pass
            self._cache[k] = f
        return self._cache[k]

    def text(self) -> str:
        r, rng = self.rng.random(), self.rng
        if r < 0.22 and self.labels:
            return rng.choice(self.labels)
        if r < 0.48:
            n = rng.choice((1, 2, 2, 3, 3, 4, 5, 6))
            w = [rng.choice(self.vocab) for _ in range(n)]
            s = " ".join(w)
            if rng.random() < 0.5:
                s = s.title() if rng.random() < 0.5 else s.capitalize()
            elif rng.random() < 0.15:
                s = s.upper()
            elif rng.random() < 0.2:
                s = s.lower()
            if rng.random() < 0.18:
                s = s + rng.choice((".", ":", "…", "?", "!"))
            return s
        if r < 0.58:
            return rng.choice(PHRASES).format(n=rng.randint(0, 59), m=rng.randint(0, 59), s=rng.randint(0, 59),
                                              k=rng.choice(KEYS).format(n=rng.randint(1, 12)))
        if r < 0.68:
            k = rng.choice(KEYS).format(n=rng.randint(1, 12))
            if rng.random() < 0.45:
                return "+".join(rng.choice(KEYS).format(n=rng.randint(1, 12)) for _ in range(rng.randint(2, 3)))
            if rng.random() < 0.5:
                return rng.choice(self.vocab) + " " + k
            return k
        if r < 0.76:
            return rng.choice((f"{rng.randint(0, 99)}:{rng.randint(0, 59):02d}", f"{rng.randint(0, 100)}%", f"{rng.uniform(0, 999):.1f} MB",
                               f"v{rng.randint(0, 9)}.{rng.randint(0, 30)}.{rng.randint(0, 20)}", f"{rng.randint(1, 31)}/{rng.randint(1, 12)}/20{rng.randint(10, 26)}",
                               str(rng.randint(0, 99999)), f"£{rng.uniform(0, 500):.2f}", f"{rng.randint(10, 3999)}x{rng.randint(10, 2999)}",
                               f"{rng.randint(0, 23):02d}:{rng.randint(0, 59):02d}:{rng.randint(0, 59):02d}",
                               f"{rng.randint(1, 28)}/{rng.randint(1, 12)}/{rng.randint(2018, 2026)}",
                               f"{rng.randint(100, 999)} {rng.randint(100, 999)}"))
        if r < 0.88:
            root = rng.choice(("~/", "/home/", "/usr/", "/etc/", "/var/", "~/Documents/", ""))
            body = "/".join(rng.choice(PATH_BITS + [w.lower() for w in self.vocab[:80]]) for _ in range(rng.randint(1, 4)))
            name = rng.choice(self.vocab).lower().replace(" ", "-")
            return root + body + "/" + name + rng.choice(FILE_EXTS + [""])
        host = rng.choice(self.vocab).lower().replace(" ", "")
        tld = rng.choice((".com", ".org", ".co.uk", ".dev", ".io"))
        if rng.random() < 0.45:
            return rng.choice(("https://", "http://", "www.")) + host + tld + rng.choice(("", "/", "/docs", "/settings"))
        return rng.choice(self.vocab).lower() + rng.choice(("@", "_", "-", ".", "://")) + rng.choice(self.vocab).lower() + rng.choice((tld, "", "()"))

    def sample(self) -> tuple[np.ndarray, str]:
        from PIL import Image, ImageDraw, ImageFilter
        rng = self.rng
        for _ in range(20):
            t = self.text().strip()[:48]
            if not t or any(c not in _OK for c in t):
                continue
            size = rng.choice((9, 10, 11, 12, 12, 13, 13, 14, 14, 15, 16, 18, 20, 24))
            f = self.font(rng.choice(self.fonts), size)
            dark = rng.random() < 0.50
            bg = rng.randint(0, 70) if dark else rng.randint(185, 255)
            gap = rng.randint(40, 190)
            fg = min(255, bg + gap) if dark else max(0, bg - gap)
            tint = [rng.randint(-18, 18) for _ in range(3)]
            # tight detector crops and looser ones with extra chrome around the glyphs
            if rng.random() < 0.35:
                padx, pady = rng.randint(0, 2), rng.randint(0, 2)
            else:
                padx, pady = rng.randint(1, 10), rng.randint(1, 7)
            try:
                l, tp, r, b = f.getbbox(t)
            except Exception:  # noqa: BLE001
                continue
            w, h = r - l + 2 * padx, b - tp + 2 * pady
            if w < 6 or h < 6 or h > 80:
                continue
            im = Image.new("RGB", (w, h), tuple(max(0, min(255, bg + d)) for d in tint))
            d = ImageDraw.Draw(im)
            d.fontmode = "1" if rng.random() < 0.12 else "L"
            d.text((padx - l, pady - tp), t, font=f, fill=tuple(max(0, min(255, fg + d_)) for d_ in tint))
            if rng.random() < 0.2:    # underline / link
                d.line((padx, h - pady, w - padx, h - pady), fill=(fg, fg, fg))
            if rng.random() < 0.1:    # selection / highlight band
                im = Image.eval(im, lambda v: 255 - v)
            if rng.random() < 0.45:    # LCD subpixel antialiasing: shift R/B by one pixel, then grayscale
                arr = np.asarray(im, dtype=np.uint8)
                rgb = arr.copy()
                rgb[:, 1:, 0] = arr[:, :-1, 0]
                rgb[:, :-1, 2] = arr[:, 1:, 2]
                im = Image.fromarray(rgb, "RGB")
            g = im.convert("L")
            if rng.random() < 0.40:    # screens are often scaled: soften or sharpen
                g = g.filter(ImageFilter.GaussianBlur(rng.uniform(0.25, 1.05)))
            nw = max(4, round(g.width * H / g.height))
            a = np.asarray(g.resize((min(nw, MAXW), H), Image.BICUBIC), dtype=np.float32)
            if rng.random() < 0.45:
                a = a + np.random.default_rng(rng.randint(0, 2**31)).normal(0, rng.uniform(1, 7), a.shape)
            a = np.clip(a, 0, 255).astype(np.uint8)
            if rng.random() < 0.35 and padx >= 1 and a.shape[1] > 12:    # detector crop jitter without clipping glyphs
                max_cut = min(2, max(1, round(padx * H / max(1, g.height))))
                cut_l = rng.randint(0, max_cut)
                cut_r = rng.randint(0, max_cut)
                if cut_l + cut_r < a.shape[1] - 8:
                    a = a[:, cut_l: a.shape[1] - cut_r]
            return a, t
        return np.full((H, 40), 255, np.uint8), " "
