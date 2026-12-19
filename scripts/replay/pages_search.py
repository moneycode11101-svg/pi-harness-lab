"""V4. Inspect the cost bound and its breakdown with nonzero formatting overhead."""
from pathlib import Path
import itertools,random,sys,json,time,hashlib
from pages import B,simulate,validate,HERE
from controller_search import schedules
from archive_search import costs,abbreviate
from experiment import freeze
def candidates(fee):
    return sorted(set((size,fee,fill,skip,cap)for size,fill,skip,cap in itertools.product((1,2,4,8,16,32),(0,20,50,80,100),(0,1,10,50),(0,48,128,256,512))if fill or not cap))
def tape(d,phase,length,n,kind,seed):
    q=schedules(d,phase,kind,length,n,seed)
    if kind in ('remote','recent','hot','surprise'):
        for i,w in enumerate(q):
            R=random.Random(f'queries-{seed}-{i}')
            for j in range(1,length):
                u=0 if kind=='hot' else R.randrange(j) if kind!='recent' else max(0,j-3)
                v=0 if kind=='hot' else R.randrange(j) if kind!='recent' else max(0,j-4)
                w['refs'][j]=[u,0,v,1]
                if kind=='surprise' and j*10//length==8:w['missing_id'][j]=1
    return q
def choose(d):
    import numpy as np
    policies=[B]
    for f in (0,5,16,64):policies.extend(candidates(f))
    arrays=[];gross=[];meta=[]
    for kind in ('quiet','random','blind','rare','mixture','wide','mixed'):
        models=tape(d,'fit',1000,16,kind,250381)
        raw=simulate(d,models,policies)
        if raw[:,:,6].max()>272000:raise AssertionError('training limit')
        meta.append([kind,freeze(models)])
        arrays.append(costs(raw)/costs(raw[0]))
        gross.append(costs(raw,10000)/costs(raw[0],10000))
    net=np.concatenate(arrays,axis=1);allr=np.concatenate(gross,axis=1)
    worst=net.max(axis=1);median=np.median(net,axis=1);avg=net.mean(axis=1)
    choices={'pi':B,'instant':(1,0,0,0,0),'naked5':(1,5,0,0,0),'naked16':(1,16,0,0,0)}
    for cap in (0,5,16,64):
        allowed=np.where(np.array([p[0]>0 and p[1]==cap for p in policies]))[0]
        for name in ('mean','robust'):
            priority=(allowed,median[allowed],worst[allowed],avg[allowed])if name=='mean'else(allowed,median[allowed],avg[allowed],worst[allowed])
            ix=allowed[np.lexsort(priority)[0]]
            choices[name+str(cap)]=policies[ix]
    return choices,dict(tapes=meta,policies=len(policies),pairs=int(net.size),checks=[float(worst.min()),float(avg.min()),float(np.min(allr.mean(axis=1)))])
def main(folder):
    import numpy as np
    start=time.perf_counter();d=json.loads((HERE/'numeric.json').read_bytes())
    checks=validate(d,True);print('unit checks',checks,flush=True)
    choose_t=time.perf_counter();chosen,meta=choose(d)
    folder.mkdir(exist_ok=False)
    meta['seconds']=time.perf_counter()-choose_t
    (folder/'selected.json').write_text(json.dumps(chosen,separators=(',',':')))
    locked=freeze(chosen);unique=list(dict.fromkeys(chosen.values()))
    print('frozen',meta['pairs'],locked,chosen,flush=True)
    export={'policies':unique,'mapping':{k:unique.index(v)for k,v in chosen.items()},'tapes':{}}
    r=dict(checks=checks,train=meta,sets={},freeze=locked,code={s:hashlib.sha256((HERE/s).read_bytes()).hexdigest() for s in ('pages.cu','pages.py','pages_search.py','controller_search.py','numeric.json')})
    count=0
    for h in [100,1000]:
        for kind in ('quiet','random','blind','rare','ambiguous','mixture','fee','leak','wide','rarewide','blindwide','shift','mixed','late','remote','recent','hot','surprise'):
            seed=870103+h
            label=kind+'-'+str(h*10);ws=tape(d,'drift',h,32,kind,seed)
            raw=simulate(d,ws,unique)
            a=abbreviate(raw)
            for i,pol in enumerate(unique):
                if pol[1]==0:
                    assert (raw[i,:,5]==raw[0,:,5]).all()
                    assert (raw[i,:,16]==0).all()
                    assert (raw[i,:,6]<=raw[0,:,6]).all()
                    assert (costs(raw[i])<=costs(raw[0])).all()
                    assert (costs(raw[i],10000)<=costs(raw[0],10000)).all()
                    if pol[0]>0:count+=len(ws)
            z={k:a[i] for k,i in export['mapping'].items()}
            r['sets'][label]=dict(seed=seed,hash=freeze(ws),summary=z)
            export['tapes'][label]=raw.tolist()
            if h==1000 and kind in ('quiet','random','rare','blind','mixed','hot','recent','remote','surprise'):
                print(label,*[k+' %.4f/%.4f'%(z[k]['median'],z[k]['worst'])for k in ('instant','mean5','robust5','mean16','robust64')],flush=True)
    r['ceiling_tests']=count
    assert locked==freeze(chosen)
    r['wall']=time.perf_counter()-start
    for k,v in [('report',r),('raw',export)]: (folder/(k+'.json')).write_text(json.dumps(v,separators=(',',':')))
    print('bound checks',count,'seconds',r['wall'])
if __name__=='__main__':main(Path(sys.argv[1]))
