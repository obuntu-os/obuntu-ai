"""compare_runs: paired McNemar comparison of two per-item benchmark runs."""
import json
import pathlib
import sys
import tempfile
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "bench"))
import compare_runs as C  # noqa: E402


class CompareRunsTests(unittest.TestCase):
    def test_mcnemar_exact(self) -> None:
        self.assertEqual(C.mcnemar_exact(0, 0), 1.0)
        self.assertAlmostEqual(C.mcnemar_exact(10, 0), 2 / 1024, places=6)
        self.assertEqual(C.mcnemar_exact(5, 5), 1.0)
        self.assertGreater(C.mcnemar_exact(12, 8), 0.05)   # +4 net of 20 disagreements: noise
        self.assertLess(C.mcnemar_exact(30, 10), 0.05)

    def test_paired_counts_only_disagreements(self) -> None:
        base = [{"i": i, "key": f"k{i}", "hit": int(i < 60)} for i in range(100)]
        cand = [{"i": i, "key": f"k{i}", "hit": int(i < 60 or 90 <= i)} for i in range(100)]
        cand[0]["hit"] = 0
        r = C.paired(base, cand)
        self.assertEqual((r["wins"], r["losses"], r["n"]), (10, 1, 100))
        self.assertAlmostEqual(r["delta_pts"], 9.0)
        self.assertLess(r["p_value"], 0.05)

    def test_mismatched_runs_refused(self) -> None:
        with self.assertRaises(ValueError):
            C.paired([{"i": 0, "key": "a", "hit": 1}], [{"i": 0, "key": "b", "hit": 1}])
        with tempfile.TemporaryDirectory() as td:
            p = pathlib.Path(td) / "old.json"
            p.write_text(json.dumps({"accuracy": 0.5}))
            with self.assertRaises(SystemExit):
                C.load_items(p)


if __name__ == "__main__":
    unittest.main()
