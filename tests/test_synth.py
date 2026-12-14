"""Fast checks that require no source recording or FFmpeg."""

from pathlib import Path
import sys
import unittest
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "levels"), str(ROOT / "full")]
import Levels
import kit


class SynthTests(unittest.TestCase):
    def test_grid(self):
        self.assertEqual(Levels.LENGTH, 4 * kit.BAR)
        self.assertEqual(Levels.RATE, kit.R)
        self.assertEqual(len(Levels.LEAD), 32)
        self.assertAlmostEqual(Levels.hz(69), 440)

    def test_gain_layout(self):
        events = list(Levels.score())
        self.assertEqual(len(events), len(Levels.GAINS))
        self.assertEqual(sum(map(len, Levels.GAINS)), 1989)
        with np.load(ROOT / "reel/fit-trace.npz") as data:
            self.assertEqual(data["gains"].shape, (len(data["iterations"]), 1989))
            self.assertLess(data["loss"][-1], data["loss"][0])

    def test_oscillators(self):
        for event in [
            (0, "lead", 66),
            (11, "lead", 64),
            (0, "air", 0),
            (0, "keys", 49),
            (0, "echo", 85),
        ]:
            waves = list(Levels.components(*event))
            self.assertEqual(
                len(waves), len(Levels.GAINS[list(Levels.score()).index(event)])
            )
            self.assertEqual(waves[0].shape, (2 * Levels.STEP, 2))
            self.assertTrue(np.isfinite(waves).all())
            np.testing.assert_array_equal(waves[0], next(Levels.components(*event)))

    def test_kick(self):
        kick = kit.kick()
        self.assertGreater(np.max(np.abs(kick)), 0.1)
        self.assertLess(np.std(kick[-500:]), 0.01)
