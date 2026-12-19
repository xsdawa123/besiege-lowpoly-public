import unittest
import numpy as np
import trimesh as tr
from join_check import scan, summary, gate, relief_gate


class TestJoin(unittest.TestCase):
    def strip(self, gap=0., step=0., scale=1.):
        parts = []
        for side in [-1, 1]:
            box = tr.creation.box(extents=[1 - gap, .5, 1])
            box.apply_translation([side * (.5 + gap / 2), step if side == 1 else 0., 0])
            parts.append(box)
        m = tr.util.concatenate(parts).apply_scale(scale)
        path = np.array([[0, 0, -.2], [0, 0, .2]]) * scale
        return scan(m, path, [0, 1, 0], [1, 0, 0], .4 * scale, 201)

    def test_steps_without_daylight(self):
        for f in (.1, 1., 20.):
            r = summary(self.strip(step=.03, scale=f), self.strip(scale=f))
            self.assertEqual(r['new_void'], 0)
            self.assertAlmostEqual(r['residual']['peak'] / f, .03, places=5)

    def test_opening_and_crack(self):
        open_, solid = self.strip(.05), self.strip()
        self.assertGreater(summary(open_, solid)['new_void'], 0)
        self.assertGreater(summary(solid, open_)['filled'], 0)
        self.assertEqual(summary(open_, open_)['new_void'], 0)

    def test_intended_step_must_survive(self):
        left = tr.creation.box().apply_translation([-.5, 0., 0.])
        right = tr.creation.box().apply_translation([.5, .07, 0.])
        stepped = tr.util.concatenate([left, right])
        plain = tr.creation.box(extents=[2., 1., 1.])
        base = dict(name="edge", path=[[0, 0, .2]], nodes=["part"], eye=[0, 1, 0], across=[1, 0, 0], half=.2)
        limits = dict(base, max_rise_error=.01, max_depth_error=.02)
        for m, expected in [(plain, ["relief:edge"]), (stepped, [])]:
            state = {"issues": []}
            relief_gate({"part": m}, stepped, [limits], state)
            self.assertEqual(state["issues"], expected)
        state = {"issues": []}
        gate({"part": stepped}, [dict(base, max_jump=.01)], state)
        self.assertEqual(state["issues"], ["strip:edge"])

    def test_missing_and_misaligned(self):
        blank = np.full((4, 9), np.nan)
        self.assertIsNone(summary(blank)['jump']['peak'])
        with self.assertRaises(ValueError):
            summary(blank, blank[:2])


if __name__ == '__main__':
    unittest.main()
