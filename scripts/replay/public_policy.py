"""Deterministic role protection and rank fusion. No model or judging metadata in the ranker."""
from collections import Counter
CONTROL=('dense','boost','half','split')
CANDIDATES=CONTROL+('reserve25','reserve50','mix','mix-split','topic','topic-split','triple','triple-split')
CAPS=(2000,8000,16000,32000)
def rescale(x):
    m=min(x);d=max(x)-m
    return [(v-m)/d if d>1e-9 else 0.0 for v in x]
def rrf(items,positive=False):
    count=Counter(items)
    place=1;weight={}
    for k in sorted(count,reverse=True):
        weight[k]=0.0 if positive and k<=0 else 1.0/(60+place)
        place+=count[k]
    return [weight[k]for k in items]
def rankers(turn,groups):
    bm,cos,user=turn
    assert len(bm)==len(cos)==len(user)==len(groups)>0
    assert min(groups)==0 and all(v in (0,1)for v in user)
    by_group=[0.0]*(max(groups)+1)
    for g,w in zip(groups,bm):by_group[g]+=w
    docs=rrf(by_group,True)
    sem=rrf(cos)
    lex=rrf(bm,True)
    session=[docs[g]for g in groups]
    norm=rescale(cos)
    def sort(values):
        return sorted(range(len(cos)),key=values.__getitem__,reverse=True)
    signals=dict(dense=cos,boost=[s+.25*u for s,u in zip(norm,user)],half=[s+.125*u for s,u in zip(norm,user)],
                 mix=[s+w for s,w in zip(sem,lex)],topic=[w+t for w,t in zip(lex,session)],
                 triple=[s+w+t for s,w,t in zip(sem,lex,session)])
    return {k:sort(v)for k,v in signals.items()}
def choose(rank,users,sizes,cap,name):
    assert name in CANDIDATES and cap>0 and len(users)==len(sizes)and min(sizes)>0
    picked=set()
    left=cap
    def fill(indices,quota,who=None):
        nonlocal left
        assert quota<=left
        for i in indices:
            if i in picked or who is not None and users[i]!=who:continue
            n=sizes[i]
            if n<=quota:
                picked.add(i)
                quota-=n
                left-=n
                if not quota:break
    if name.startswith('reserve'):
        fill(rank['dense'],cap//(4 if name=='reserve25'else 2),0)
        fill(rank['boost'],left)
    elif name=='split'or name.endswith('-split'):
        order=rank['dense'if name=='split'else name.split('-')[0]]
        for role in (0,1):fill(order,cap//2,role)
        fill(order,left)
    else:fill(rank[name],left)
    assert sum(sizes[i]for i in picked)==cap-left and 0<=left<=cap
    return picked,cap-left
def comparison(rows,name,offset=1):
    before=after=won=lost=strict=base_strict=cost=kept=0
    counts=Counter();hit=Counter();loss=Counter()
    for row in rows:
        a=row['v']['dense'][offset]
        b=row['v'][name][offset]
        base_strict+=a[1];strict+=b[1];cost+=b[2];kept+=b[3]
        if not row['eligible']:continue
        role=row['role']
        counts[role]+=1;hit[role]+=b[0];loss[role]+=int(a[0]and not b[0])
        before+=a[0];after+=b[0]
        won+=int(not a[0]and b[0]);lost+=int(a[0]and not b[0])
    assert after==before+won-lost
    return dict(n=len(rows),eligible=sum(counts.values()),dense=before,marked=after,gained=won,lost=lost,
                strong=strict,dense_strong=base_strict,roles=dict(counts),hits=dict(hit),losses=dict(loss),
                protected=(loss['assistant']==0 and strict>=base_strict),total=cost,delivered=kept)
def decide(rows):
    results={k:comparison(rows,k)for k in CANDIDATES}
    allowed=[k for k in CANDIDATES if results[k]['protected']]
    assert 'dense'in allowed
    winner=min(allowed,key=lambda k:(-results[k]['marked'],results[k]['lost'],-results[k]['strong'],CANDIDATES.index(k)))
    return dict(scores=results,allowed=allowed,winner=winner)
def selftest():
    assert rrf([3,3,1,0],True)==[1/61,1/61,1/63,0]
    assert rescale([3,3,3])==[0,0,0]
    for g,t,s in [([0,0,1,2],[[3,0,0,1],[4,3,1,2],[1,0,1,0]],[8,7,5,3]),
                  ([0,0],[[0,0],[1,1],[0,0]],[8,1]),([0],[[0],[1],[1]],[100])]:
        rank=rankers(t,g)
        for k in CANDIDATES:
            for b in range(1,2*sum(s)+1):
                sel,cost=choose(rank,t[2],s,b,k)
                assert all(i in sel or cost+n>b for i,n in enumerate(s))
                if b>=sum(s):assert len(sel)==len(s)
    assert rankers([[0,0],[1,1],[0,0]],[0,0])['topic']==[0,1]
if __name__=='__main__':selftest();print('policy checks passed')
