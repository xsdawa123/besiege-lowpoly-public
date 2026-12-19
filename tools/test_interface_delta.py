# Besiege LowPoly | Copyright (c) 2026 xsd
"""Exercise the assembly comparison on temporary projected depths."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from interface_delta import review


def fixture(d, flags):
    d.mkdir()
    (d / 'result.json').write_text(json.dumps(dict(config='cfg', flags=flags)))
    for name in ('x1', 'x2'):
        p = d / name
        p.mkdir()
        data = dict(name='test', flags=flags, missing=0, deep=0, extra=0,
                    high=8 if flags else 0, loss_boxes=[], fill_boxes=[[0, 0, 1, 8]] if flags else [])
        (p / 'results.json').write_text(json.dumps(dict(config=name, checks=[data])))
        np.savez(p / '0.npz', src=np.ones((8, 1)))


class TestDelta(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.a, self.b = (Path(tmp.name) / k for k in ('a', 'b'))
        fixture(self.a, [])
        fixture(self.b, ['fill'])

    def test_narrow_changes_remain_visible(self):
        result = review(self.a, self.b)
        self.assertEqual(len(result['windows']), 2)
        self.assertEqual(result['after'], ['fill'])
        self.assertEqual(result['windows'][1]['after']['box_sizes_px'], [[1, 8]])
        self.assertEqual(review(self.b, self.a)['windows'][0]['after']['pixels'], 0)

    def test_changed_depth(self):
        np.savez(self.b / 'x2/0.npz', src=np.zeros((8, 1)))
        with self.assertRaisesRegex(ValueError, 'Source depth'):
            review(self.a, self.b)

    def test_changed_plan(self):
        (self.b / 'result.json').write_text(json.dumps(dict(config='other', flags=[])))
        with self.assertRaisesRegex(ValueError, 'Different interface'):
            review(self.a, self.b)


if __name__ == '__main__':
    unittest.main()
