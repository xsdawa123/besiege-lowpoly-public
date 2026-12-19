import unittest
import numpy as np
import trimesh as tr
from join_check import scan, summary, gate, relief_gate, section_gate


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

    def test_parent_recess_under_attachment(self):
        def block(x, height):
            return tr.creation.box(extents=[.5, .5, 1]).apply_translation([x, height, 0.])
        parts = dict(left=block(-.5, 0.), right=block(.5, 0.), cover=block(0., .02))
        strip = dict(name="body", nodes=["left", "right", "middle"], path=[[0, 0, 0]],
                     eye=[0, 1, 0], across=[1, 0, 0], half=.6, samples=81, max_jump=.05)
        for height, expected in [(-.02, ["recess:body"]), (0., [])]:
            parts["middle"] = block(0., height)
            state = {"issues": []}
            gate(parts, [dict(strip, max_recess=.01)], state)
            self.assertEqual(state["issues"], expected)
            self.assertAlmostEqual(state["strips"]["body"]["recess"]["peak"], max(0., -height), places=5)
        parts["curve"] = tr.creation.icosphere(subdivisions=4)
        state = {"issues": []}
        gate(parts, [dict(strip, nodes=["curve"], max_recess=.001)], state)
        self.assertEqual(state["issues"], [])
        parts["middle"] = block(0., -.02)
        state = {"issues": []}
        gate(parts, [strip], state)  # An intentional recess has no convexity requirement.
        self.assertEqual(state["issues"], [])
        with self.assertRaises(ValueError):
            gate(parts, [dict(strip, max_recess=-.01)], state)

    def test_contact_at_both_ends_cannot_hide_a_gap(self):
        hull = tr.creation.box()
        def rib(x, z, length):
            return tr.creation.box(extents=[.2, .3, length]).apply_translation([x, 0., z])
        parts = dict(hull=hull, rib=rib(.65, 0., 1.2), cover=rib(.55, 0., 1.2),
                     end1=rib(.55, -.4, .2), end2=rib(.55, .4, .2))
        row = dict(name="root", nodes=["rib", "end1", "end2"], against=["hull"],
                   axis=[0, 0, -2], start=-.4, end=.4, samples=5, max_gap=.001)
        state = dict(issues=[])
        section_gate(parts, [row], state)
        self.assertEqual(state["issues"], ["section_join:root"])
        report = state["section_joins"]["root"]
        self.assertEqual(report["separated"], 3)
        self.assertAlmostEqual(report["peak"], .05)
        state = dict(issues=[])
        section_gate(parts, [dict(row, nodes=["cover"])], state)
        self.assertFalse(state["issues"])
        section_gate(parts, [dict(row, start=-.7, end=.7)], state)
        self.assertEqual(state["section_joins"]["root"]["misses"], 2)
        with self.assertRaises(ValueError):
            section_gate(parts, [dict(row, nodes=["hull"])], state)

    def test_missing_and_misaligned(self):
        blank = np.full((4, 9), np.nan)
        self.assertIsNone(summary(blank)['jump']['peak'])
        with self.assertRaises(ValueError):
            summary(blank, blank[:2])


if __name__ == '__main__':
    unittest.main()
