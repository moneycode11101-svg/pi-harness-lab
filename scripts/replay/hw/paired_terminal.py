"""Descriptive sensitivity on the nine matched historical tasks, not the full suite.

Resample paired tasks within each difficulty (3 of 3 with replacement). The
empirical distribution has 27**3 equally likely ordered resamples. These
tasks were purposively selected, so this is not a population confidence claim.
"""
import argparse
from fractions import Fraction
from hashlib import sha256
from itertools import product
import json
from math import ceil
from pathlib import Path

HERE=Path(__file__).resolve().parent
LEVELS=('easy','medium','hard')

def values(row):
    if row['strict']!=1 or row['resume'] or not row['start']:
        raise ValueError('incomplete independent task')
    passed,total=row['checks']
    if passed!=total or not total:
        raise ValueError('unmatched quality')
    n=row['cost']['net']
    start=row['first_net']
    if n!=row['cost']['fresh']+row['cost']['output'] or not 0<start<n:
        raise ValueError('meter')
    return (n,start,n-start,row['cost']['gross'])

def relative(rows):
    # Ratio of sums inside each draw. Joint resampling keeps the two sessions paired.
    return [sum(x[j+4] for x in rows)/sum(x[j] for x in rows)-1 for j in range(4)]

def audit(suite):
    groups={k:[] for k in LEVELS}
    seen=set()
    details=[]
    for c,p in zip(suite['arms']['cli']['rows'],suite['arms']['pi']['rows'],strict=True):
        key=c['id']
        if key in seen or key!=p['id'] or c['level']!=p['level'] or c['checks']!=p['checks']:
            raise ValueError('pair identity and rubric')
        seen.add(key)
        row=values(c)+values(p)
        groups[c['level']].append(row)
        details.append(dict(task=key,level=c['level'],cli=row[:4],pi=row[4:]))
    if any(len(rows)!=3 for rows in groups.values()):
        raise ValueError('three independent tasks per level required')
    allrows=sum(groups.values(),[])
    def aggregate(draw):
        return tuple(map(sum,zip(*draw)))
    draws=[[aggregate(d) for d in product(rows,repeat=3)] for rows in groups.values()]
    dist=list(zip(*(relative(d) for d in product(*draws))))
    report={}
    for j,key in enumerate(('net','initial','follow','gross')):
        samples=sorted(dist[j])
        def percentile(q):
            return 100*samples[ceil(len(samples)*q)-1]
        x=aggregate(allrows)
        saving=[v[j]-v[j+4] for v in allrows]
        report[key]=dict(
            cli=x[j],pi=x[j+4],delta=x[j+4]-x[j],relative_pct=100*relative(allrows)[j],
            interval_pct=[percentile(Fraction(1,40)),percentile(Fraction(39,40))],
            wins=sum(v>0 for v in saving),ties=saving.count(0),losses=sum(v<0 for v in saving))
    return dict(pairs=details,resamples=len(dist[0]),columns=list(report),observed=report,
                limits='Descriptive paired percentile interval, equal strata of three selected tasks. No inference for the full suite or the current harness.')

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--out',type=Path)
    args=ap.parse_args()
    raw=(HERE/'results/benchmarks.json').read_bytes()
    d=audit(json.loads(raw)['suites']['terminal9'])
    d['source']=sha256(raw).hexdigest()
    if args.out:
        with args.out.open('x') as f:
            json.dump(d,f,indent=2,allow_nan=False)
            f.write('\n')
    print(d['observed'])

if __name__=='__main__':
    main()
