# Besiege LowPoly | Copyright (c) 2026 xsd
"""Compare two assembly runs without changing the original pass/fail decisions."""
import argparse
import json
from pathlib import Path

import numpy as np


def load(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def review(left, right):
    reports = [load(d / 'result.json') for d in (left, right)]
    if not reports[0].get('config') or reports[0]['config'] != reports[1].get('config'):
        raise ValueError('Different interface plans')
    out = {'before': reports[0]['flags'], 'after': reports[1]['flags'], 'windows': []}
    keys = ('missing', 'deep', 'extra', 'high')
    for scale in ('x1', 'x2'):
        runs = [load(d / scale / 'results.json') for d in (left, right)]
        if runs[0]['config'] != runs[1]['config']:
            raise ValueError('Different projection settings')
        for i, (a, b) in enumerate(zip(*(x['checks'] for x in runs), strict=True)):
            if a['name'] != b['name']:
                raise ValueError('Window order changed')
            with np.load(left / scale / f'{i}.npz') as x, np.load(right / scale / f'{i}.npz') as y:
                if not np.array_equal(x['src'], y['src']):
                    raise ValueError('Source depth changed at ' + a['name'])
            def summarize(r):
                boxes = r['loss_boxes'] + r['fill_boxes']
                return {'flags': r['flags'], 'pixels': sum(r[k] for k in keys),
                        'box_sizes_px': [[X-x, Y-y] for x, y, X, Y in boxes]}
            out['windows'].append({'scale': scale, 'name': a['name'],
                                   'before': summarize(a), 'after': summarize(b)})
    return out


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('before', type=Path)
    parser.add_argument('after', type=Path)
    parser.add_argument('out', type=Path)
    args = parser.parse_args()
    result = review(args.before, args.after)
    with args.out.open('x', encoding='utf-8') as fp:
        json.dump(result, fp, ensure_ascii=False, indent=2)
    if result['after']:
        raise SystemExit(2)
