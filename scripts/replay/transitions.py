"""Exact same-session attribution. A residual is a comparison with the -3 rule, not causal loss."""
from collections import Counter
import json
from pathlib import Path
HERE=Path(__file__).resolve().parent
def read(name):return json.loads((HERE/name).read_bytes())
def serial(rows):
    out=Counter()
    for task in rows:
        events=task['events']
        out['tools']+=task['tools']
        out['passed']+=task['passed']
        out['calls']+=len(events)
        out['first']+=sum(events[0][::2])
        out['fresh']+=sum(z[0]for z in events)
        out['read']+=sum(z[1]for z in events)
        out['out']+=sum(z[2]for z in events)
        out['tail_out']+=sum(z[2]for z in events[1:])
        out['base']+=3*(len(events)-1)
        out['growth']+=sum(events[-1][:2])-sum(events[0][:2])
        for j,(old,new) in enumerate(zip(events,events[1:]),2):
            last=sum(old[:2])
            gap=last-3-new[1]
            out['residual']+=gap
            out['second' if j==2 else 'third' if j==3 else 'later']+=gap
            out['zero']+=new[1]==0
            out['cold_gap']+=gap*(new[1]==0)
            out['deviation']+=int(gap!=0)
    out['net']=out['fresh']+out['out']
    out['tail']=out['net']-out['first']
    assert out['tail']==out['growth']+out['base']+out['tail_out']+out['residual']
    assert out['residual']==out['second']+out['third']+out['later']
    return dict(out)
def whole(rows):
    return dict(events=[ev for r in rows for ev in r['events']],tools=sum(x['tools']for x in rows),passed=sum(x['passed']for x in rows))
def check():
    data=read('matched.json');other=read('numeric.json')
    results={}
    for key in ("original","paired","terminal"):
        rows=data[key]
        results[key]={a:serial([r[a] for r in rows] if key=='terminal'else [whole([r[a]for r in rows])])for a in ('cli','pi')}
    results['paired15']={a:serial([whole([r[a] for r in data['paired'][:15]])])for a in ('cli','pi')}
    c,p=[results['terminal'][a]for a in ('cli','pi')]
    assert c['residual']==0 and p['later']==0 and p['zero']==6
    assert all(w['pi']['loads']==1 and sum(w['pi']['events'][1][:2])-sum(w['pi']['events'][0][:2])==372 for w in data['terminal'])
    assert p['tail']-c['tail']==9094 and p['second']==5539 and p['third']==1969
    assert all(v['residual']==0 for v in results['paired'].values())
    assert [results[k]['pi']['net'] for k in ('original','paired15','paired')]==[8803,2959,3524]
    other_rows=[whole(g)for s in other['short'].values() for a,g in
                ((k,[dict(t,passed=t['strict'])for t in x]) for k,x in s.items()) if a!='cli']
    other_rows+=[whole([dict(t,passed=t['strict'])for t in q['rows']])for a,q in other['long'].items() if a not in ('cli','hand')]
    z=serial(other_rows)
    assert z['cold_gap']==z['residual'] and z['zero']==21
    jumps=[(sum(a[:2]),b[1])for col in other_rows for a,b in zip(col['events'],col['events'][1:])]
    v=('tinyref','tinytest','restored')
    for tag in v:
        block=whole(data[tag]);m=serial([block])
        assert m['fresh']+m['read']==7185 and m['out']==39 and m['calls']==5 and m['passed']==4
        assert data[tag][:3]==data['tinyref'][:3]
        assert data[tag][-1]['events'][0][0]==(640 if tag=='tinyref' else 29)
        results[tag]=m
    results['boundary']=dict(count=len(jumps),largest_zero=max(x for x,y in jumps if not y),
            lowest_positive=min(x for x,y in jumps if y),under=sum(not y for x,y in jumps),
            positive_exact=sum(x-3==y for x,y in jumps if y))
    assert len(jumps)==1689 and results['boundary']['largest_zero']==1024 and results['boundary']['lowest_positive']==1031
    for col in other_rows:
        assert all(not b[1] or sum(a[:2])-3==b[1]for a,b in zip(col['events'],col['events'][1:]))
    return results
if __name__=='__main__':
    result=check()
    print(json.dumps(result,ensure_ascii=False,indent=2))
