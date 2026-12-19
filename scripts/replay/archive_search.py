"""V2 paired runs on T4. No model, no quality prediction. Python 3, NumPy, CuPy."""
import itertools,json,time,hashlib,sys
from pathlib import Path
from archive_engine import tests,Archive,environment,HERE,FIELDS
from scenario import worlds
from experiment import freeze
REF=(0,240000,240000,2,0)
CLI=(7,240000,240000,2,0)
GROUPS=['all','miss','group','repeat']
def space():
    hi=sorted(set(list(range(8,249,4))+[30,250]))
    row=[(0,h*1000,l*1000,t,m)for m in range(4)for h in hi for l in sorted({h}|{v for v in [12,24,36,48,64,96,128]if v<h})for t in [0,2,5,10,24,64]]
    assert REF in row and len(set(row))==len(row)
    return row
def pack(data,phase,setup,depth=1000,n=32,seed=833202):
    # All schedules in paired counterfactual conditions use the same observed block stream.
    loaded=worlds(data,depth,phase,n,seed)
    for j,w in enumerate(loaded):
        i=(j//4)%4
        if setup=='steady':w.update(reset=[0]*depth,ppm=0)
        if setup=='restart':w.update(reset=[int(b>0 and b%[100,50,20,10][i]==0) for b in range(depth)],ppm=0)
        if setup=='leak':w.update(reset=[0]*depth,ppm=[100,500,1000,2000][i])
        if setup=='irregular':
            from random import Random
            rng=Random(f'interrupt_{seed}_{j}')
            w.update(reset=[0]+[int(rng.random()<[.005,.02,.05,.1][i])for _ in range(1,depth)],ppm=0)
    return [environment(w,unknown={'ambiguous':.10,'rare':.01,'opaque':1,'mix':.03}.get(setup,0),
                        price=740 if setup=='rich' else 371,unit=24 if setup=='rich' else 12,
                        header=14 if setup=='rich' else 5,fee={'fee':2048,'mix':512}.get(setup,0),seed=seed)for w in loaded]
def costs(raw,weight=0):
    return (raw[...,0]+raw[...,2]+raw[...,14])*10000 + weight*raw[...,1]
def raw_batches(data,tape,candidates):
    import numpy as np
    dev=Archive(data,tape)
    return np.concatenate([dev.run(candidates[i:i+1024]) for i in range(0,len(candidates),1024)],axis=0)
def select(data,policies):
    import numpy as np
    arrays=[];meta=[];t=time.perf_counter()
    for st,n,b,seed in [('steady',16,1000,582019),('steady',16,100,793521),('observed_mix',16,1000,582019),('mix',16,1000,615102),('restart',16,100,793521)]:
        tape=pack(data,'fit',st,b,n,seed)
        meta.append(dict(id=st,n=n,depth=b,seed=seed,digest=freeze(tape)))
        arr=raw_batches(data,tape,policies);arrays.append(arr)
    raw=np.concatenate(arrays,axis=1)
    peak=raw[:,:,6].max(axis=1)
    feasible=peak<=272000
    rid=policies.index(REF)
    chosen={'pi':REF,'cli':CLI,'full_v1_threshold':(0,156000,156000,0,0)}
    summary={}
    def add(label,mask,wt=0,objective='med'):
        rows=np.where(mask & feasible)[0]
        values=costs(raw,wt)
        ratios=values[rows]/values[rid]
        median=np.median(ratios,axis=1)
        worst=ratios.max(axis=1)
        avg=ratios.mean(axis=1)
        total=values[rows].sum(axis=1)/values[rid].sum()
        j=np.lexsort((rows,total,avg,worst,median)if objective=='med'else(rows,total,avg,median,worst))[0]
        winner=policies[int(rows[j])]
        summary[label]=dict(policy=winner,weight=wt,n=len(rows),median=float(median[j]),worst=float(worst[j]),mean=float(avg[j]),total_ratio=float(total[j]),goal=objective)
        chosen[label]=winner
    for m,name in enumerate(GROUPS):
        eligible=np.array([p[-1]==m for p in policies])
        simple=np.array([p[1]==p[2] for p in policies])
        add(name,eligible)
        add(name+'_fixed',eligible&simple)
        add(name+'_worst',eligible,objective='worst')
    eligible=np.array([p[-1] in (0,2,3) for p in policies])
    add('eligible',eligible)
    add('cautious',eligible,objective='worst')
    add('read1',eligible,100)
    add('read10',eligible,1000)
    add('gross',eligible,10000)
    return chosen,dict(rows=len(policies),passes=int(feasible.sum()),meta=meta,search=summary,evals=raw.shape[0]*raw.shape[1],seconds=time.perf_counter()-t)
def abbreviate(raw):
    import numpy as np
    ref=costs(raw[0])
    results=[]
    for part in raw:
        r=costs(part)/ref
        gross=costs(part,10000)/costs(raw[0],10000)
        summed=dict(zip(FIELDS,map(int,part.sum(axis=0))))
        results.append(dict(totals=summed,n=len(part),cap=int((part[:,6]<=272000).sum()),peak=int(part[:,6].max()),
                      hit=float(summed['read']/(summed['read']+summed['fresh'])),median=float(np.median(r)),worst=float(r.max()),wins=int((r<1).sum()),
                      avg=float(r.mean()),ratio=float(costs(part).sum()/ref.sum()),median_gross=float(np.median(gross)),
                      ratio_gross=float(costs(part,10000).sum()/costs(raw[0],10000).sum())))
    return results
def main(directory):
    start=time.perf_counter()
    d=json.loads((HERE/'numeric.json').read_bytes())
    checks=tests(d,True);print('T4 validation',checks,flush=True)
    searchspace=space();picked,ars=select(d,searchspace)
    print('candidates',ars['rows'],'training pairs',ars['evals'],'policy seconds',round(ars['seconds'],3),flush=True)
    directory.mkdir(exist_ok=False)
    (directory/'choices.json').write_text(json.dumps(picked,separators=(',',':')))
    locked=freeze(picked)
    print('frozen',locked,picked['eligible'],picked['cautious'],flush=True)
    unique=list(dict.fromkeys(picked.values()))
    export={'policies':unique,'mapping':{k:unique.index(v) for k,v in picked.items()},'tapes':{}}
    result=dict(checks=checks,fit=ars,freeze=locked,sets={},costs='fresh+out+fee',code={s:hashlib.sha256((HERE/s).read_bytes()).hexdigest() for s in ('archive.cu','archive_engine.py','archive_search.py','numeric.json')})
    for length in [100,1000]:
        for phase,st in [('test','steady'),('drift','steady'),('test','observed_mix'),('drift','observed_mix'),('drift','restart'),('drift','leak'),('drift','irregular'),('drift','rare'),('drift','ambiguous'),('drift','opaque'),('drift','rich'),('drift','fee'),('drift','mix')]:
            label=f'{phase}-{st}-{10*length}'
            seed=148043+length
            tape=pack(d,phase,st,length,32,seed)
            raw=raw_batches(d,tape,unique)
            summaries=abbreviate(raw)
            result['sets'][label]=dict(hash=freeze(tape),n=len(tape),seed=seed,summary={k:summaries[i] for k,i in export['mapping'].items()})
            export['tapes'][label]=raw.tolist()
            if phase=='drift':
                print(label, *(f"{k} {summaries[export['mapping'][k]]['median']:.3f}" for k in ('cli','all','miss','group','eligible','cautious')),flush=True)
    assert locked==freeze(picked)
    result['wall']=time.perf_counter()-start
    (directory/'archive.json').write_text(json.dumps(result,separators=(',',':')))
    (directory/'raw.json').write_text(json.dumps(export,separators=(',',':')))
    print('total',result['wall'])
if __name__=='__main__':main(Path(sys.argv[1]))
