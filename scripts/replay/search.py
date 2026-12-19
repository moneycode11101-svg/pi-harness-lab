"""Rollout-based, evidence-gated candidate search and fixed-budget controls."""
from collections import Counter
from random import Random
from statistics import median
from time import perf_counter
from scenario import BASE, eligible, ARMS
from scoring import score, summarize
ALL=65536
GENERAL=(0,1,2,8)
TASK=(3,4,5,6,7)
LABELS=('profile','threshold','recent','pinned','state','lookup','delta','log','format')
VALUES=(tuple(range(7)),tuple(range(8000,250001,2000)),(0,1,2,3,5,8,13,21,34,55),(0,1,2,3,5,8),
        *((0,1,2,3,4,5,6,7,8,9,10,12,16,24,32,50,100,250,500,ALL),)*4,(371,740))
def initial(rng,protected):
    p=[rng.choice(x) for x in VALUES]
    if protected or rng.random()<.2:
        p[4:8]=[ALL]*4
    if protected:p[3]=0
    return tuple(p)
def adjust(p,i,v):
    return p[:i]+(v,)+p[i+1:]
def group(p,i):
    if i in GENERAL:return 'shared'
    return 'domain'
def propose(p,fields,rng,memory):
    # Retrieve a modification that helped when starting from the current value.
    # Retain an exploration floor. No references, answer labels or future tapes.
    i=rng.choice(fields)
    options=VALUES[i]
    if memory and rng.random()<.58:
        choices=memory.get((i,p[i]),{})
        ranked=sorted((-(w+1)/(w+n+2),-w,v) for v,(w,n) in choices.items() if v!=p[i] and w>n)
        if ranked:return adjust(p,i,rng.choice(ranked[:4])[2]),i,True
    v=p[i]
    while v==p[i]:
        v=rng.choice(options)
        if i==1 and rng.random()<.5:
            v=max(8000,min(250000,p[i]+rng.choice((-4,-1,1,4))*2000))
    return adjust(p,i,v),i,False
def record(memory,i,p,q,old,new):
    if p[i]==q[i]:return
    t=memory.setdefault((i,p[i]),{}).setdefault(q[i],[0,0])
    t[int(new>=old)]+=1
def families(size):
    if size<2 or size>8192:raise ValueError('unsupported group count')
    return range(size)
def evolve(backend,base,seed=918112,generations=12,size=128,method='guided',bp=0,protected=False,prior=None):
    if method not in ('guided','uniform','blind'):raise ValueError(method)
    if protected:raise ValueError('use fullgrid() for the protected control')
    if not 1<=generations<=100:raise ValueError('generation count')
    rng=Random(seed);start=perf_counter()
    book={}
    for i,source,dest,win,no in prior or []:
        if i not in range(9) or source not in VALUES[i] or dest not in VALUES[i] or win<0 or no<0:raise ValueError('bad library')
        book.setdefault((i,source),{})[dest]=[win,no]
    seen={};best=None;curve=[];examples=[];calls=0
    teval=tprop=0
    def probe(pop):
        nonlocal best,calls,teval
        if not all(eligible(p) for p in pop):raise ValueError('unexpected profile')
        t=perf_counter();rows=backend.run(pop);teval+=perf_counter()-t
        if len(rows)!=len(pop):raise AssertionError('incomplete batch')
        calls+=len(pop)
        ranks=[]
        for p,r in zip(pop,rows):
            k=score(r,base,bp)
            if p in seen and seen[p]!=k:raise AssertionError('not deterministic')
            seen[p]=k
            if best is None or (k,p)<best:best=(k,p)
            ranks.append(k)
        return ranks
    # Identical first parents in all search arms. Controls also receive BASE.
    parents=[BASE]+[initial(rng,False)for _ in range(size-1)]
    for g in range(generations):
        before=len(seen);ct=Counter()
        if method=='uniform':
            t=perf_counter()
            batch=parents+[initial(rng,False)for _ in range(3*size)] if not g else [initial(rng,False)for _ in range(4*size)]
            tprop+=perf_counter()-t
            probe(batch)
        else:
            t=perf_counter()
            memo=book if method=='guided' else {}
            a=[propose(p,GENERAL,rng,memo)for p in parents]
            b=[propose(p,TASK,rng,memo)for p in parents]
            ct['retrieved']=sum(1 for _,_,r in a+b if r)
            tprop+=perf_counter()-t
            ranks=probe(parents+[v[0]for v in a]+[v[0]for v in b])
            t=perf_counter()
            mixed=[];ab=[]
            for j,p in enumerate(parents):
                x,y=a[j][0],b[j][0]
                prev,ra,rb=(ranks[j+k*size] for k in range(3))
                for label,move,outcome in [('general',a[j],ra),('domain',b[j],rb)]:
                    record(book,move[1],p,move[0],prev,outcome)
                    ct[label+('_better' if outcome<prev else '_tie' if outcome==prev else '_worse')]+=1
                    if outcome[0]>0:ct[label+'_unsafe']+=1
                # Compose improvements only when both independently beat the parent.
                # If just one helped, probe a new edit of that child. Otherwise explore.
                if ra<prev and rb<prev:
                    q=adjust(x,b[j][1],y[b[j][1]])
                    ct['composed']+=1;ab.append(True)
                elif min(ra,rb)<prev:
                    who=x if ra<=rb else y
                    q=propose(who,TASK if ra<=rb else GENERAL,rng,{})[0]
                    ct['one_side']+=1;ab.append(False)
                else:
                    q=initial(rng,False);ct['restart']+=1;ab.append(False)
                mixed.append(q)
            tprop+=perf_counter()-t
            rc=probe(mixed)
            t=perf_counter()
            for j in range(size):
                if not ab[j]:continue
                beat=rc[j]<min(ranks[size+j],ranks[2*size+j])
                ct['both_win' if beat else 'both_rejected']+=1
                if len(examples)<3*(g+1):
                    examples.append(dict(g=g+1,parent=parents[j],general=a[j][0],domain=b[j][0],combined=mixed[j],
                                         ranks=[ranks[j],ranks[size+j],ranks[2*size+j],rc[j]],adopt=beat))
            archive=sorted((k,p)for p,k in seen.items())
            parents=[best[1]]
            for _ in range(size-1):
                if rng.random()<.20:
                    parents.append(initial(rng,False));continue
                pool=archive[:min(len(archive),2*size)]
                parents.append(min(rng.choice(pool)for _ in range(3))[1])
            tprop+=perf_counter()-t
        curve.append(dict(epoch=g+1,unique=len(seen),added=len(seen)-before,positions=calls,
                          best=best[1],rank=best[0],passed=sum(k[0]==0 for k in seen.values()),events=dict(ct)))
    if calls!=size*4*generations:raise AssertionError('wrong search budget')
    if best[0][0]:raise ValueError('no feasible candidate')
    shortlist=[]
    for k,p in sorted((k,p) for p,k in seen.items() if not k[0]):
        if p[0] not in [q[0] for q in shortlist]:
            shortlist.append(p)
        if len(shortlist)==3:break
    saved=sorted((i,old,new,w,n)for (i,old),v in book.items()for new,(w,n) in v.items())
    return dict(method=method,seed=seed,curve=curve,positions=calls,unique=len(seen),
                evals=calls*len(base),shortlist=shortlist,rank=best[0],top=best[1],library=saved,
                samples=examples,seconds=dict(propose=tprop,run=teval,wall=perf_counter()-start))
def fullgrid():
    # Safety by construction for every type of dependency, including unseen ages.
    return [(arm,f,r,0,ALL,ALL,ALL,ALL,371)for arm in range(7)for f in VALUES[1]for r in (0,2)]
def grid(backend,base,items,bp=0):
    if not all(eligible(t) for t in items):raise ValueError('bad grid')
    t=perf_counter()
    rows=[]
    for k in range(0,len(items),512):rows.extend(backend.run(items[k:k+512]))
    ranked=sorted((score(r,base,bp),p)for r,p in zip(rows,items))
    if ranked[0][0][0]:raise ValueError('all unsafe')
    return dict(top=ranked[0][1],rank=ranked[0][0],positions=len(items),unique=len(set(items)),evals=len(items)*len(base),
                passed=sum(not s[0]for s,p in ranked),wall=perf_counter()-t)
