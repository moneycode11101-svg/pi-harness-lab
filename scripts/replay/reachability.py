"""Retrospective exact counts, no generation of new requests or model calls."""
from pathlib import Path
import json
from collections import Counter
def availability(rows,observed):
    out=Counter()
    for arm,g in rows.items():
        r=g['rows']
        # This proxy is accepted only after comparing it to the original parser's flags.
        assert len(r)==100 and all(x['events'] for x in r)
        reg=[r[i]['value']for i in range(0,100,10)]
        old=[r[i]['value'] for i in range(1,100,10)]
        assert all(reg)
        if observed is not None:assert old==observed[arm]
        for n in range(1,11):
            # n states * n original lookups for the n-th recall.
            out['possible']+=n*n
            out['available']+=n*sum(old[:n])
            out['earlier_only']+=(n-1)**2
            out['earlier_ok']+=(n-1)*sum(old[:n-1])
            if n>=9:
                out['late']+=n*n;out['late_ok']+=n*sum(old[:n])
            if not old[n-1]:out['source_gaps']+=1
    out['absent']=out['possible']-out['available']
    out['earlier_absent']=out['earlier_only']-out['earlier_ok']
    return dict(out)
def valid_rows():
    d=json.loads(Path(__file__).with_name('numeric.json').read_bytes())
    return {k:v for k,v in d['long'].items() if all(t['events'] for t in v['rows'])}
if __name__=='__main__':
    q=availability(valid_rows(),None)
    assert q['possible']==3465 and q['absent']==27
    assert q['earlier_only']==2565 and q['earlier_absent']==17
    assert q['source_gaps']==1
    print(json.dumps(q))
