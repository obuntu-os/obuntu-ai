"""promotion_gate: promote only on a significant target gain with no guard regression."""
import pathlib
import sys
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "bench"))
import promotion_gate as G  # noqa: E402


def r(wins: int, losses: int, delta: float, p: float) -> dict:
    return {"wins": wins, "losses": losses, "delta_pts": delta, "p_value": p}


class PromotionGateTests(unittest.TestCase):
    def test_noise_keeps_the_shipped_model(self) -> None:
        # today's Actor Pro candidates: +1.37 pts at p=0.38 is not a reason to swap
        rep = G.decide([("osworld-g", r(27, 20, 1.37, 0.38))], [])
        self.assertFalse(rep["promote"])

    def test_significant_gain_promotes(self) -> None:
        self.assertTrue(G.decide([("osworld-g", r(40, 15, 4.9, 0.001))], [])["promote"])

    def test_guard_regression_blocks(self) -> None:
        gain = [("osworld-g", r(40, 15, 4.9, 0.001))]
        self.assertFalse(G.decide(gain, [("ui-vision", r(10, 30, -2.2, 0.002))])["promote"])
        self.assertFalse(G.decide(gain, [("ui-vision", r(12, 20, -1.5, 0.21))])["promote"])   # over max_drop
        self.assertTrue(G.decide(gain, [("ui-vision", r(14, 18, -0.4, 0.6))])["promote"])     # small, noise

    def test_no_target_never_promotes(self) -> None:
        self.assertFalse(G.decide([], [("ui-vision", r(5, 0, 1.0, 0.06))])["promote"])


if __name__ == "__main__":
    unittest.main()
