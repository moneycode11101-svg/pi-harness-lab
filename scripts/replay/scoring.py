"""Pre-declared ordering for cost replay. No claim about unobserved model quality."""
from statistics import median
from scenario import BASE,ARMS,safe
def net(x): return x[0]+x[2]
def bill(x,bp): return net(x)*10000+bp*x[1]
def gross(x):return net(x)+x[1]
def pct(num,den):
    if den<=0:raise ValueError('reference must be positive')
    return num*1000000//den
def score(rows,base,bp=0):
    """Lexicographic minimization. All violations come before any cost."""
    if len(rows)!=len(base) or not rows or not 0<=bp<=10000:raise ValueError('mismatched score arguments')
    relative=[pct(bill(x,bp),bill(y,bp)) for x,y in zip(rows,base)]
    return (sum(not safe(r)for r in rows),sum(x[7] for x in rows),sum(max(x[8]-272000,0) for x in rows),
            int(median(relative)),max(relative),sum(relative)//len(relative),
            pct(sum(map(gross,rows)),sum(map(gross,base))))
def summarize(rows,base,bp=0):
    rank=score(rows,base,bp)
    sums=list(map(sum,zip(*rows)))
    fresh,cache,out,calls,tools,folds,lost,absent,_,_,memo,cold=sums
    rel=[net(r)/net(b) for r,b in zip(rows,base)]
    return dict(rank=rank,worlds=len(rows),safe=len(rows)-rank[0],lost=lost,missing=absent,
                peak=max(x[8] for x in rows),end=int(median(x[9] for x in rows)),
                final_max=max(x[9] for x in rows),over=sum(x[8]>272000 for x in rows),
                fresh=fresh,output=out,read=cache,net=fresh+out,total=fresh+out+cache,
                net_ppm=pct(fresh+out,sum(map(net,base))),gross_ppm=rank[-1],
                median_net=round(median(rel)*1e6),worst_net=round(max(rel)*1e6),
                hits=round(1e6*cache/(fresh+cache)),calls=calls,tools=tools,folds=folds,
                memory=memo,cold=cold,wins=sum(z<1 for z in rel))
def freeze_fit(population,rows,base,n=3,bp=0):
    by=dict(zip(population,rows))
    ranked=sorted((score(r,base,bp),p)for p,r in by.items())
    result=[]
    for rank,p in ranked:
        if rank[0]!=0:break
        if not any(c[0]==p[0] for c in result):
            result.append(p)
            if len(result)>=n:break
    return result
def signature(policy):
    return ARMS[policy[0]]+'-'+'-'.join(str(x) for x in policy[1:])
