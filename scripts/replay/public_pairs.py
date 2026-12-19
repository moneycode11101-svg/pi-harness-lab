"""Exact, two-sided sign-flip reference distribution for shared-evidence clusters.
This is a paired sensitivity check. The methods are not randomized treatments.
"""
import collections,json,sys
from pathlib import Path
BASE=Path(__file__).resolve().parent
def contrast(rows,left,right):
    cells=collections.Counter()
    diffs=collections.Counter()
    for x in rows:
        a=int(left(x));b=int(right(x))
        assert a in (0,1)and b in(0,1)
        diffs[x['group']]+=b-a
        cells[(a,b)]+=1
    gain=cells[0,1];loss=cells[1,0]
    assert sum(diffs.values())==gain-loss
    distribution={0:1}
    for d in diffs.values():
        if not d:continue
        step=collections.Counter()
        for value,n in distribution.items():
            step[value+d]+=n;step[value-d]+=n
        distribution=step
    threshold=abs(gain-loss)
    both=cells[1,1]
    chance=sum(t for v,t in distribution.items()if abs(v)>=threshold)/sum(distribution.values())
    return dict(n=len(rows),groups=len(diffs),left=both+loss,right=both+gain,both=both,gained=gain,
                lost=loss,neither=cells[0,0],p_swap=chance)
def calculate():
    series=json.loads((BASE/'public7/transfer.json').read_bytes())['rows']
    common=[r for r in series if r['S']['eligible']and r['M']['eligible']]
    assert len(series)==201 and len(common)==183
    assert all((r['S']['flags'],r['S']['user_flags'])==(r['M']['flags'],r['M']['user_flags'])for r in common)
    def read(policy,side='M',step=1,mode='tagged',idx=0):
        return lambda r:r[side][mode]['scores'][policy][step][idx]
    result={}
    for side in 'SM':
        for name in ('turn-dense','turn-mix','half','roles','pair-mix'):
            for base in ('session-blend','turn-dense','turn-mix'):
                if name==base:continue
                result[f'{side}_{base}_{name}']=contrast(common,read(base,side),read(name,side))
        for name in ('turn-dense','turn-mix','session-blend'):
            result[f'{side}_metadata_{name}']=contrast(common,read(name,side,mode='body'),read(name,side))
    for name in ('turn-dense','turn-mix','session-blend'):
        result['growth_'+name]=contrast(common,read(name,'S'),read(name))
    result['8k_vs_32k']=contrast(common,read('session-blend',step=3),read('turn-mix'))
    result['8k_vs_32k_strict']=contrast(series,read('session-blend',step=3,idx=1),read('turn-mix',idx=1))
    return result
if __name__=='__main__':
    result=calculate()
    path=BASE/'public_pairs.json'
    if sys.argv[1:]==['--store']:
        with path.open('x')as out:json.dump(result,out,indent=2)
    else:assert result==json.loads(path.read_bytes())
    print('paired comparisons verified',len(result))
