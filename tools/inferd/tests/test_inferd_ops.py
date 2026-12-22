"""obuntu-inferd's own image maths and cascade logic must match Pillow and bench_industry.py exactly."""
from __future__ import annotations

import pathlib
import random
import shutil
import subprocess
import sys
import tempfile
import unittest

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "training/actor"))
try:
    from PIL import Image
    import bench_industry as BI
except ImportError:  # pragma: no cover
    Image = None

CXX = shutil.which("g++") or shutil.which("clang++")


@unittest.skipUnless(Image and CXX, "needs Pillow and a C++ compiler")
class InferdOpsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.td = tempfile.TemporaryDirectory()
        cls.exe = str(pathlib.Path(cls.td.name) / "ops")
        subprocess.run([CXX, "-std=c++20", "-O2", "-Wall", "-Wextra", "-Werror", str(HERE / "ops_cli.cpp"), "-o", cls.exe], check=True)

    @classmethod
    def tearDownClass(cls) -> None:
        cls.td.cleanup()

    def run_ops(self, *args: object, data: bytes = b"") -> bytes:
        return subprocess.run([self.exe, *map(str, args)], input=data, check=True, capture_output=True).stdout

    def test_resize_is_bit_identical_to_pillow(self) -> None:
        rng = random.Random(7)
        # (source, target): screen -> 1536 thumbnail, native crops -> model size, odd and tiny sizes, extremes.
        # No "wider and shorter" case: Pillow 13 runs the vertical pass first there, Pillow 12 and libmtmd do not.
        cases = [((1920, 1080), (1536, 864)), ((1024, 665), (1280, 832)), ((512, 332), (1280, 832)),
                 ((1366, 720), (1376, 736)), ((641, 7), (333, 5)), ((5, 5), (64, 9)), ((33, 40), (33, 21)), ((50, 31), (17, 31))]
        for (w, h), size in cases:
            # noise (every value, overshoot and clipping) plus hard edges, the worst case for bicubic
            raw = bytearray(rng.randbytes(w * h * 3))
            raw[: len(raw) // 3] = bytes((255 if (i // 21) % 2 else 0) for i in range(len(raw) // 3))
            want = Image.frombytes("RGB", (w, h), bytes(raw)).resize(size, Image.Resampling.BICUBIC).tobytes()
            for simd in (0, 1):
                with self.subTest(src=(w, h), dst=size, simd=simd):
                    self.assertTrue(self.run_ops("resize", w, h, *size, simd, data=bytes(raw)) == want)

    def test_thumbnail_size_matches_pillow(self) -> None:
        rng = random.Random(3)
        sizes = [(1920, 1080), (1366, 768), (2560, 1600), (3840, 2160), (1080, 1920), (1920, 1018), (800, 600)]
        rows = [(w, h, 1536) for w, h in sizes] + [(rng.randint(5, 400), rng.randint(5, 400), 96) for _ in range(150)]
        want = []
        for w, h, edge in rows:
            im = Image.new("L", (w, h))
            im.thumbnail((edge, edge), Image.Resampling.NEAREST)  # the size does not depend on the filter
            want.append("%d %d" % im.size)
        got = self.run_ops("thumb", data="\n".join("%d %d %d" % r for r in rows).encode()).decode().split("\n")[:-1]
        self.assertEqual(got, want)

    def test_crop_boxes_match_bench_industry(self) -> None:
        rng = random.Random(5)
        rows = [(rng.randint(0, 1000) / 1000 * w, rng.randint(0, 1000) / 1000 * h, w, h, cw, int(cw * 0.65))
                for w, h in ((1920, 1080), (1366, 720), (3840, 2160)) for cw in (1024, 512) for _ in range(300)]
        rows += [(700.5, 400.5, 1920, 1080, 1024, 665), (701.5, 400.5, 1920, 1080, 1024, 665)]  # Python rounds half to even
        got = self.run_ops("crop", data="\n".join(" ".join(map(repr, r)) for r in rows).encode()).decode().split("\n")[:-1]
        want = [" ".join(map(str, BI.crop_box_around((r[0], r[1]), *r[2:]))) for r in rows]
        self.assertEqual(got, want)

    def test_grammar_accepts_every_coordinate_and_forces_the_rest(self) -> None:
        for x, y in [(0, 0), (1000, 1000), (7, 93), (100, 101), (512, 384), (999, 1)]:
            out = self.run_ops("grammar", f"({x}, {y})").decode()
            self.assertTrue(out.endswith("done=1\n"), out)
        free = [a for a in self.run_ops("grammar", "(512, 384)").decode().split("\n")[:-3] if len(a) > 1]
        self.assertEqual(len(free), 6)  # six digits to choose; the other four characters are forced
        # first two digits of each number count, the noisy last one does not
        for text, conf in (("(512, 384)", 0.25), ("(5, 384)", 0.25), ("(5, 7)", 0.5)):
            self.assertIn(f"confidence={conf}\n", self.run_ops("grammar", text).decode())
        for bad in ("(1001", "(01", "(12,3", "[1", "(1, 2]"):
            self.assertNotEqual(subprocess.run([self.exe, "grammar", bad], capture_output=True).returncode, 0, bad)

    def test_parse_matches_bench_industry(self) -> None:
        for text in ("(512, 384)", "x: 100, y: 200", "{'x': 0.5, 'y': 0.25}", "(0.5, 0.5)", "( 1000 , 0 )", "none", "x=3\ny=4"):
            ok, x, y = self.run_ops("parse", text, 1920, 1080).decode().split()
            want = BI.parse_point_1000(text, 1920, 1080)
            self.assertEqual(ok == "1", want is not None, text)
            if want:
                self.assertAlmostEqual(float(x), want[0], places=4)
                self.assertAlmostEqual(float(y), want[1], places=4)


if __name__ == "__main__":
    unittest.main()
