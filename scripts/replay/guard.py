"""Closed-form evaluation at compression boundaries. No model calls."""
from pathlib import Path
from functools import lru_cache
import json,math,sys,itertools,hashlib,statistics,time
from cards import HERE,generate,run
from experiment import freeze
def net(x):return x[0]+x[2]+x[14]
RATES=(0,0.001,0.005,0.01,0.02)
def episodes(d,w):
    # Only the evaluation layer sees traces of future requests. Rules see history at cuts.
    assert w['rates'][0]==0
    rows=d['long']['pi']['rows']
    start=sum(rows[0]['events'][0][:2])
    inst=[];prior=start
    for row in rows:
        one=[]
        for f,c,o in row['events']:
            one.append(f+c-prior)
            prior=f+c
        inst.append(one)
    rate=w['rates'][1]//40;head=start;incs=[];intervals=[]
    seen=set();bound=0;full=0;queries=0;unknown=0;fetches=0
    for j,b in enumerate(w['seq']):
        fold=j>2 and full>=240000
        if fold:
            head=start+sum(incs[-2:])
            bound=(j-2)*4
            full=head+bound*rate
            seen=set()
            # Only attributes of preceding questions, no predicted requests.
            intervals.append([queries,unknown,j-1,0,0,0])
        elif not j:full=start
        cold=fold or w['reset'][j]
        amount=0
        lookup=w['lookups'][j]
        slots={10*(i+1)//len(lookup)-1:q for i,q in enumerate(lookup)}
        for i in range(10):
            delivery=0
            if i in slots and j:
                a,b2,uncertain,_=slots[i]
                queries+=1;unknown+=uncertain
                if bound>len(seen):
                    if uncertain:batch=set(range(bound))-seen
                    else:batch={k for k in (a,b2) if k<bound and k not in seen}
                    if batch:
                        seen.update(batch);delivery=len(batch)*rate;fetches+=1
            for z,growth in enumerate(inst[10*b+i]):
                g=growth*(w['scale'] if j else 1)
                if bound:
                    cost0=full if cold else 3
                    cost1=head if cold else 3
                    intervals[-1][3]+=cost0-cost1-delivery
                    if delivery and not cold:
                        intervals[-1][4]+=1
                        intervals[-1][5]+=head-3
                full+=g;head+=g+delivery;amount+=g;delivery=0
                cold=False
        incs.append(amount)
        # Both policies face the exact same future cut schedule.
        assert full-head==rate*(bound-len(seen))
    return intervals,fetches
def collect(d,kind,k,seed,count,n=1000,gpu=False):
    ws=generate(d,kind,n,count,k,seed,24 if kind=='wide' else 13)
    pair=run(d,ws,[(0,0),(1,0)],gpu)
    if gpu:pair=pair.tolist()
    totals=[];stats=[]
    for w,base,one in zip(ws,*pair):
        steps,loads=episodes(d,w)
        assert len(steps)==base[5]
        assert sum(a[3]for a in steps)==net(base)-net(one)
        assert loads==one[10] and all(x[3]>=0 for x in steps)
        totals.append(net(base));stats.append(steps)
    return {'kind':kind,'density':k,'n':n*10,'seed':seed,'ref':totals,'steps':stats,'digest':freeze(ws)}
@lru_cache(maxsize=100000)
def active(m,p,k):
    if k==0:return 0.
    if k<0 or p==0 or m<k:return 1.
    # Probability of fewer than k observed extra losses before this episode.
    return sum(math.comb(m,j)*p**j*(1-p)**(m-j) for j in range(k))
def expected(tape,p,policy):
    cap,amb,k=policy
    value=0.
    for intervals in tape['steps']:
        past=0
        for q,u,count,win,events,exposure in intervals:
            if q>cap*count or u*100>amb*q:continue
            value+=active(past,p,k)*(win-p*exposure)
            past+=events
    return value/sum(tape['ref'])
def runs(d,cases,kset,seed,count,gpu):
    return [collect(d,kind,k,seed,count,1000,gpu)for kind,k in itertools.product(cases,kset)]
FULL=(10,100,0)
ONE=(10,100,-1)
STOP=(10,100,1)
def scores(tapes,policy):
    return [expected(t,p,policy)for t in tapes for p in RATES]
def choose(tapes):
    baseline=[max(0,v)for v in scores(tapes,ONE)]
    opts=[FULL]+list(itertools.product((1,5,10),(0,1,5,10,25,50,100),(1,2,3,5,10,-1)))
    def rank(v):
        diff=[ref-x for ref,x in zip(baseline,v)]
        return max(diff),statistics.mean(diff),-statistics.mean(v)
    r=sorted((rank(scores(tapes,p)),p)for p in opts)
    return dict(best=r[0][1],choices=len(opts),rank=r[0][0],shortlist=r[:4])
def report(data,policies):
    ref=scores(data,ONE)
    result={}
    for name,p in policies.items():
        values=scores(data,p);regret=[max(0,b)-v for b,v in zip(ref,values)]
        result[name]=dict(worst=max(regret),avg=statistics.mean(regret),min_gain=min(values),
                          by_p=[statistics.mean(values[i::len(RATES)])for i in range(len(RATES))],
                          losses=sum(x<0 for x in values),values=values)
    return result
def main(folder):
    d=json.loads((HERE/'numeric.json').read_bytes())
    folder.mkdir(exist_ok=False)
    t=time.perf_counter()
    train=runs(d,['quiet','random','ambiguous','wide'],[1,10],352141,16,True)
    sel=choose(train)
    policy={'all':FULL,'always':ONE,'stop':STOP,'best':sel['best']}
    print('fit',sel,flush=True)
    plan={'search':sel,'policy':policy,'p':RATES}
    (folder/'plan.json').write_text(json.dumps(plan,separators=(',',':')))
    seal=freeze(plan);print('freeze',seal,flush=True)
    test=runs(d,['quiet','random','blind','rare','mixed','hot','remote','late','surprise','wide'],[1,5,10],697057,32,True)
    assert seal==freeze(plan)
    evidence={'train':train,'test':test}
    out={'fit':report(train,policy),'hold':report(test,policy),'seal':seal,'checks':sum(len(q['steps'])for t in evidence.values()for q in t),
       'wall':time.perf_counter()-t,'code':{f:hashlib.sha256((HERE/f).read_bytes()).hexdigest()for f in ('guard.py','cards.py','cards.cu','numeric.json')}}
    for lab,v in out['hold'].items():
        print(lab,v['worst'],v['avg'],v['losses'],v['by_p'],flush=True)
    for lab,v in [('report',out),('raw',evidence)]:(folder/(lab+'.json')).write_text(json.dumps(v,separators=(',',':')))
if __name__=='__main__':main(Path(sys.argv[1]))
