"""Summarize unresolved depth changes, including areas withheld from repair."""
import sys
import csv
import json
from pathlib import Path


def summarize(path):
    data=json.loads(path.read_text(encoding='utf-8-sig'))
    warnings=[]
    target=path.with_name('seam_review.csv')
    with target.open('w',newline='',encoding='utf-8-sig') as f:
        out=csv.writer(f)
        out.writerow(['group','edge_a','edge_b','protected','before_jump','after_jump',
                      'missing_rays','blocked_rays','review','probe_center'])
        for part in data['parts']:
            for pair in part['pairs']:
                e=pair['pair']
                x=pair['baseline']
                y=pair.get('candidate',x)
                need=y['jump'] is None or y['jump']>.001 or y['blocked'] or y['lost']
                if need:warnings.append((part['name'],e['a'],e['b']))
                out.writerow([part['name'],e['a']+'/'+str(e['i']),e['b']+'/'+str(e['j']),
                              pair['protected'],x['jump'],y['jump'],y['lost'],y['blocked'],
                              bool(need),pair['stations'][1]])
    print('Check protected boundaries and remaining depth or coverage differences:',len(warnings),target)
    return warnings


if __name__=='__main__':
    summarize(Path(sys.argv[1]))
