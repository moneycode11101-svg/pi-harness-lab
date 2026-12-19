"""Exact lower envelope of already measured full-session costs. No LLM or replay."""
from fractions import Fraction as F
from itertools import combinations
from pathlib import Path
import json
BASE=Path(__file__).resolve().parent
def split(data):
    a,b=(data['short'][s] for s in ('bbh','files'))
    ids=sorted(a.keys()&b.keys())
    assert len(ids)==13
    assert not {q['kind']for q in a[ids[0]]}&{q['kind']for q in b[ids[0]]}
    return {k:(a[k],b[k]) for k in ids}
def count(rows):
    es=[event for row in rows for event in row['events']]
    f,c,o=map(sum,zip(*es))
    return dict(n=len(rows),strict=sum(x['strict'] for x in rows),value=sum(x['value'] for x in rows),
    new=f,cache=c,out=o,net=f+o,total=f+c+o,calls=len(es),tools=sum(r['tools'] for r in rows),
    first=es[0][0]+es[0][2],cold=sum(z[1]==0 for z in es))
def compare(pairs,grade='strict',scale=0,per_question=False):
    results={}
    for k,rows in pairs.items():
        x,y=map(count,rows)
        if x[grade]!=x['n'] or y[grade]!=y['n']:continue
        results[k]=tuple(F(v['net']*10000+scale*v['cache'],10000*(v['n'] if per_question else 1))for v in (x,y))
    return results
def cost(point,p):
    return point[0]*(1-p)+point[1]*p
def solve(lines):
    a=min(x[0]for x in lines.values());b=min(x[1]for x in lines.values())
    baseline=(a,b)
    regret={k:max(x[0]/a,x[1]/b)-1 for k,x in lines.items()}
    intersections={F(0),F(1)}
    for (s,t),(u,v) in combinations(lines.values(),2):
        if s-t!=u-v:
            q=(s-u)/(s-t-u+v)
            if 0<q<1:intersections.add(q)
    points=sorted(intersections)
    chunks=[]
    for lo,hi in zip(points,points[1:]):
        mid=(lo+hi)/2
        k=min(lines,key=lambda x:(cost(lines[x],mid),x))
        if chunks and chunks[-1][0]==k:chunks[-1][2]=hi
        else:chunks.append([k,lo,hi])
    for k,lo,hi in chunks:
        for p in (lo,hi):
            assert all(cost(lines[k],p)<=cost(z,p) for z in lines.values())
    robust=min(regret,key=lambda k:(regret[k],k))
    equal=min(lines,key=lambda k:(sum(lines[k]),k))
    return dict(eligible=len(lines),minimax=robust,worst_extra=float(regret[robust]),
                balanced=equal,balanced_sum=float(sum(lines[equal])),oracle_sum=float(sum(baseline)),
                intervals=[dict(profile=k,start=str(a),stop=str(b),lo=float(a),hi=float(b))for k,a,b in chunks])
def check(data):
    pairs=split(data)
    s={k:[count(l)for l in v]for k,v in pairs.items()}
    out={'observed':s}
    for grade in ('strict','value'):
        for scope in ('sessions','questions'):
            for price in (0,100,1000,10000):
                name=f'{grade}-{scope}-{price}'
                out[name]=solve(compare(pairs,grade,price,scope=='questions'))
    assert out['strict-sessions-0']['balanced']=='context5'
    assert out['strict-sessions-0']['balanced_sum']==5711
    assert out['strict-sessions-0']['oracle_sum']==5348
    hold={}
    # Fragments are from a continuous conversation. Past errors remain in its state.
    for i,j in [(4,4),(6,5),(8,6),(9,8)]:
        dev={k:(x[:i],y[:j])for k,(x,y)in pairs.items()}
        tail={k:(x[i:],y[j:])for k,(x,y)in pairs.items()}
        chosen=solve(compare(dev))['minimax']
        per=[min(dev,key=lambda z:(-count(dev[z][m])['strict'],count(dev[z][m])['net'],z))for m in (0,1)]
        hold[f'{i}+{j}']={}
        for method,arms in [('fixed',[chosen,chosen]),('per_task',per)]:
            results=[count(tail[u][m])for m,u in enumerate(arms)]
            hold[f'{i}+{j}'][method]={'policies':arms,'pass':sum(r['strict']for r in results),
                                     'tasks':sum(r['n']for r in results),'net':sum(r['net']for r in results)}
    out['tail']=hold
    return out
if __name__=='__main__':
    z=check(json.loads((BASE/'numeric.json').read_bytes()))
    for name in ['strict-sessions-0','strict-questions-0','value-sessions-0','strict-sessions-10000','tail']:
        print(name,z[name])
    (BASE/'mix.json').write_text(json.dumps(z,indent=2)+'\n')
