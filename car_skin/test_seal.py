"""No game, external assets, SciPy or network needed."""
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import unittest
import numpy as np
from audit import audit
from coach import Car
from seal_check import enclosed, regions, inspect_mesh


def shell(path, drop=0):
    """A connected, bottomless shell. Two straight runs above one long edge."""
    car = Car()
    def cross(z):
        return [[-400, 0, z], [400, 0, z], [400, 600, z], [-400, 600, z]]
    a, b, c, d = cross(-1000)
    back = cross(1000)
    left, mid, right = [[x, 270, -1000] for x in (-400, 0, 400)]
    car.panel('grille', [a, b, right, left], 'backing',
              bows={2: [0, 270-drop, -1000]})
    car.panel('left', [left, mid, [0, 600, -1000], d])
    car.panel('right', [mid, right, c, [0, 600, -1000]])
    car.panel('top', [d, c, back[2], back[3]])
    car.panel('wall1', [a, d, back[3], back[0]])
    car.panel('wall2', [b, c, back[2], back[1]])
    car.panel('rear', back)
    return car.save(path, 8)


class Seal(unittest.TestCase):
    def test_bottom_open_and_t_joint(self):
        with TemporaryDirectory() as tmp:
            t = Path(tmp)
            path = t/'solid.bsg'
            shell(path)
            a = audit(path, 8, seal_dir=t/'good', seal_width=192)
            self.assertEqual(a['components'], 1)
            self.assertTrue(a['seal']['ok'], a['seal'])
            self.assertEqual(a['seal']['views'], 17)
            self.assertTrue((t/'good/index.html').exists())
            bad = t/'open.bsg'
            shell(bad, 31)
            a = audit(bad, 8, seal_dir=t/'bad', seal_width=192)
            self.assertEqual(a['components'], 1)
            self.assertFalse(a['seal']['ok'])
            self.assertGreaterEqual(a['seal']['split_suspects'], 1)
            report = json.loads((t/'bad/seal.json').read_text(encoding='utf-8'))
            self.assertGreater(report['views']['nose']['regions'][0]['far'], 0)
            self.assertGreater(report['views']['nose-high']['regions'][0]['background'], 0)
            with self.assertRaisesRegex(ValueError, 'Stale'):
                audit(bad, 8, seal_dir=t/'another', seal_width=192,
                      manifest=path.with_suffix('.parts.json'))

    def test_fine_gap_below_one_pixel(self):
        with TemporaryDirectory() as tmp:
            f = Path(tmp)/'fine.bsg'
            # 6 mm is below one nose pixel at 128 px, above the game's straight-edge cutoff.
            shell(f, 6)
            result = audit(f, 8, seal_dir=Path(tmp)/'test', seal_width=128)
            self.assertGreaterEqual(result['seal']['split_suspects'], 1)

    def test_vent_open_to_lower_edge(self):
        # A vertical slit that is not surrounded by closed pixels still reaches the interior.
        points = []
        def face(x, a, b, y, h):
            quad = np.array([[x, y, a], [x, y, b], [x, h, b], [x, h, a]])
            points.extend(quad[[[0, 1, 2], [2, 3, 0]]])
        face(2, -1, -.06, 0, 1)
        face(2, .06, 1, 0, 1)
        face(2, -.06, .06, .41, 1)
        face(-2, -1, 1, 0, 1)
        with TemporaryDirectory() as tmp:
            r = inspect_mesh(points, np.zeros(len(points), int), ['strip'], tmp,
                             width=192, views={'nose': (1, 0, 0)})
            self.assertFalse(r['ok'])
            self.assertGreater(r['views']['nose']['regions'][0]['interior'], 0)

    def test_exterior_and_row_boundaries(self):
        m = np.zeros((9, 14), bool)
        m[1:5, 3:9] = True
        m[6:, 10:] = True
        self.assertEqual(enclosed(m).sum(), 24)
        m[0, 3] = True
        self.assertFalse(enclosed(m).any())
        m[:] = False
        m[3, -1] = m[4, 0] = True
        self.assertEqual(len(list(regions(m))), 2)


if __name__ == '__main__':
    unittest.main()
