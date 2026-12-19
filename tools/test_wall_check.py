import unittest
import numpy as np
import trimesh as tr
from wall_check import wall_gate, wall_views


def slab(x0, x1, top):
    p = np.array([[x0, top, -1.], [x1, top, -1.], [x0, top, 1.], [x1, top, 1.]])
    faces = [[0, 2, 1], [1, 2, 3], [4, 5, 6], [5, 7, 6]]
    for i, j in [(0,1), (1,3), (3,2), (2,0)]:
        faces.extend([[i, j, 4+i], [4+i, j, 4+j]])
    return tr.Trimesh(np.vstack([p, p - [0., .3, 0.]]), faces, process=False)


class TestExposedWalls(unittest.TestCase):
    def test_unbroken_projection_still_has_a_step(self):
        for scale in [.1, 1., 10.]:
            for angle in [0., .8]:
                rot = tr.transformations.rotation_matrix(angle, [0., 1., 0.])
                for rise in [0., .04]:
                    parts = {"a": slab(-1, .01, rise), "b": slab(-.01, 1, 0.)}
                    for m in parts.values():
                        m.apply_transform(rot).apply_scale(scale)
                    rows = wall_views(parts, ["a", "b"], np.array([[1,1,0], [0,1,0]]) @ rot[:3,:3].T,
                                      np.array([-.28,-.1,-.28])*scale, np.array([.28,.1,.28])*scale, 96)
                    self.assertTrue(all(r["hits"] > 0 for r in rows))
                    self.assertEqual(rows[0]["walls"] > 0, rise > 0.)
                    self.assertEqual(rows[1]["walls"], 0)

    def test_lip_top_visible_but_not_sidewall(self):
        for scale in [.2, 1., 3.]:
            for angle in [0., .68]:
                transform = tr.transformations.rotation_matrix(angle,[0,0,1])
                axis = transform[:3,1]
                for gap in [-.02, .04]:
                    parts = {"rim":slab(-1,1,0.), "top":slab(-1,-gap,.07),
                             "cover":slab(gap,1,.07)}
                    for mesh in parts.values():
                        mesh.apply_transform(transform).apply_scale(scale)
                    def measure(selector):
                        return wall_views(parts, ["rim"], [axis], np.full(3,-.25*scale),
                                          np.full(3,.25*scale), 96, selector, axis)[0]["walls"]
                    self.assertEqual(measure("walls"), 0)
                    self.assertEqual(measure("parallel") > 0, gap > 0)
                    self.assertEqual(measure("all") > 0, gap > 0)

    def test_hidden_surface_is_not_a_fault(self):
        pieces = {"a": slab(-1, .01, .07), "b": slab(-.01, 1, 0.), "cover": slab(-1, 1, .12)}
        spec = dict(nodes=["a","b"], name="test", eyes=[[1,1,0]], low=[-.25,-.1,-.2],
                    high=[.25,.2,.2], resolution=64, max_fraction=0.)
        state = dict(issues=[])
        wall_gate(pieces, [spec], state)
        self.assertEqual(state["issues"], [])
        wall_gate(pieces, [dict(spec, low=[2,2,2], high=[3,3,3])], state)
        self.assertEqual(state["issues"], ["wall:test"])


if __name__ == "__main__":
    unittest.main()
