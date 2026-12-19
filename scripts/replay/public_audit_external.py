"""Offline validation of speaker swaps and exact metadata token counts."""
from collections import Counter
from pathlib import Path
from public_policy import CONTROL
from public_pairs import contrast
from public_audit_roles import read,digest
import statistics,json,sys
def covered(row,method,step,who):
    values=[x[step][0]for x in row['scores'][method]]
    return min(values)if who==2 else values[who]
def tally(rows,method,step):
    def complete(row):return covered(row,method,step,2)
    def base(row):return covered(row,'dense',step,2)
    subset=[[r for r in rows if r['group']==g]for g in range(10)]
    by_group=[sum(map(complete,s))for s in subset]
    ref=[sum(map(base,s))for s in subset]
    a,b=[sum(covered(r,method,step,j)for r in rows)for j in (0,1)]
    n=len(rows);both=sum(by_group)
    return dict(n=n,a=a,b=b,both=both,unstable=a+b-2*both,
                pooled=both/n,macro=statistics.mean(k/len(group)for k,group in zip(by_group,subset)),
                per_group=by_group,win=sum(t>u for t,u in zip(by_group,ref)),loss=sum(t<u for t,u in zip(by_group,ref)),
                joint=contrast(rows,base,complete),golds=sum(r['gold']for r in rows),
                multi=sum(r['role']==2 for r in rows),multi_ok=sum(complete(r)for r in rows if r['role']==2))
def audit():
    if not __debug__:raise RuntimeError('assertions required')
    result=read('public11/external.json')
    assert result['lock']==digest('public_lock.json')and result['winner']==read('public9/chosen.json')['config']['winner']
    assert result['code']==digest('public_external.py')==read('public_external_spec.json')['code']
    assert result['spec']==digest('public_external_spec.json')
    assert result['blob']=='d95b872480b413d935821fdc3c84f8a8f5f29e73'
    assert result['revision']=='cbfbc1dba6bc53d00625212a0f22d55ffee7c1fc'
    assert result['caps']==[2000,8000]and len(result['parts'])==10
    methods=(*CONTROL,result['winner'])
    rows=[];counts=Counter()
    for k,part in enumerate(result['parts']):
        counts.update(part['counts']);cases=part['rows']
        assert len(cases)==len({r['i']for r in cases})==part['counts']['eligible']
        assert all(r['group']==k and r['kind'] in [1,2,3,4] and 0<r['role']<=min(2,r['gold'])for r in cases)
        for r in cases:
            assert set(r['scores'])==set(methods)
            for name,s in r['scores'].items():
                assert len(s)==2
                if name in ('dense','split',result['winner']):assert s[0]==s[1]
                for orientation in s:
                    assert len(orientation)==2
                    for cap,(complete,hit,tokens,n)in zip(result['caps'],orientation):
                        assert int(hit==r['gold'])==complete and 0<=hit<=r['gold']and hit<=n<=tokens<=cap
            assert len(r['wire'])==2 and all(a>0 and b>0 for a,b in r['wire'])
        rows.extend(cases)
    costs=[]
    for i,cap in enumerate(result['caps']):
        old=[r['wire'][i][0]for r in rows]
        packed=[r['wire'][i][1]for r in rows]
        costs.append(dict(old=sum(old),new=sum(packed),shorter=sum(a>b for a,b in zip(old,packed)),
                    tie=sum(a==b for a,b in zip(old,packed)),old_over=sum(a>cap for a in old),new_over=sum(a>cap for a in packed),
                    median=statistics.median(a-b for a,b in zip(old,packed)),min_diff=min(a-b for a,b in zip(old,packed)),
                    max_diff=max(a-b for a,b in zip(old,packed))))
    return dict(counts=dict(counts),questions=sum(counts.values()),sessions=sum(p['sessions']for p in result['parts']),
                messages=sum(p['messages']for p in result['parts']),tokens=[p['tokens']for p in result['parts']],
                group_size=[len(p['rows'])for p in result['parts']],caps=result['caps'],wire=costs,
                methods={name:[tally(rows,name,i)for i in range(2)]for name in methods})
if __name__=='__main__':
    report=audit()
    if sys.argv[1:]==['--store']:
        with Path(__file__).with_name('public_external_numbers.json').open('x')as target:json.dump(report,target,indent=2)
    else:assert read('public_external_numbers.json')==report
    print('external speaker swaps verified',report['counts'])
