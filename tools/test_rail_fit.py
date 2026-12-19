# Besiege LowPoly | Copyright (c) 2026 xsd
import unittest

import numpy as np

from hybridfit.surface import Spec, Surface
from rail_fit import align, deform, edge_moves, facing, matches, outline


def panel(x, z=0., flipped=False, rotation=None):
    points = np.array([[0., 0., z], [2., 0., z], [2., 1., z], [0., 1., z]])
    points[:, 0] += x
    if flipped:
        points = points[::-1].copy()
    if rotation is not None:
        points = points @ rotation
    return Surface(Spec(points, (points + np.roll(points, -1, axis=0)) / 2))


class RailFitTests(unittest.TestCase):
    def test_opposed_orders_and_rotations(self):
        for flip in (True, False):
            for rot in (np.eye(3), np.roll(np.eye(3), 1, axis=1)):
                s = {"a": panel(0., rotation=rot), "b": panel(2.03, .04, flip, rot)}
                pairs = list(matches(s, set(s), .12))
                self.assertEqual(pairs, [("a", 1, "b", 3, 1 if flip else -1)])
                move = align(s, pairs, [1], .06)
                left, right = [Surface(deform(m.spec, move[k])) for k, m in s.items()]
                a, b = [outline(m, j)[0].mean((0, 1)) @ rot.T
                        for m, j in [(left, 1), (right, 3)]]
                self.assertLess(abs(a[2] - b[2]), .004)
                self.assertGreater(a[0], b[0])
                self.assertTrue(left.straight and right.straight)
                self.assertAlmostEqual(s["b"].spec.nodes[0, np.argmax(rot[0])], 2.03)

    def test_exclusions_and_locked_edge(self):
        s = {"a": panel(0.), "b": panel(2.02)}
        self.assertFalse(list(matches(s, {"a"}, .1)))
        self.assertFalse(list(matches(s, set(s), .001)))
        pairs = list(matches(s, set(s), .1))
        self.assertEqual(align(s, pairs, [0], .04), {})
        self.assertEqual(set(align(s, pairs, [1], .04, fixed={"b"})), {"a"})
        self.assertEqual(facing(s, [], None), [])
        with self.assertRaises(ValueError):
            align(s, pairs, [], .04)

    def test_no_extension_on_stacked_panels(self):
        s = {"a": panel(0.), "b": panel(0., .01)}
        pairs = list(matches(s, set(s), .1))
        self.assertEqual(len(pairs), 4)
        self.assertEqual(edge_moves(s, pairs), {})

    def test_bounds_and_invalid_controls(self):
        s = {"a": panel(0.), "b": panel(2.02)}
        pairs = list(matches(s, set(s), .1))
        change = edge_moves(s, pairs, maximum=.007)
        self.assertAlmostEqual(change["a"][1][0, 0], .007)
        with self.assertRaises(ValueError):
            deform(s["a"].spec, {1: np.full((3, 3), np.nan)})
        with self.assertRaises(ValueError):
            deform(s["b"].spec, {}, 1.5)


if __name__ == "__main__":
    unittest.main()
