"""Third round. Minimax on multiple failure mechanisms. Holdout introduces regime switches."""
from pathlib import Path
import itertools,random,sys,json,time,hashlib
from controller import checks,Controlled
from archive_engine import HERE,environment,Archive
from archive_search import costs,abbreviate
from experiment import freeze
from scenario import worlds
def candidate(g,h=240000,l=12000,t=2,mode=2,q=5,k=100,n=128):
    return (0,h,l,t,mode,g,k,q,n)
REF=candidate(1,l=240000,mode=0)
CLI=(7,)+REF[1:]
FULL=candidate(1,h=232000,l=232000,t=0)
OLD=candidate(1,h=80000,t=0)
def candidates():
    # Hold the measured Pi harness and full-question restoration fixed. Retain 20 or 50 turns.
    out=set()
    for h,l,t,n in itertools.product((160000,208000,232000,240000),(8000,12000,24000,48000),(2,5),(32,64,128)):
        out.add(candidate(1,h,l,t,n=n))
        for g,k,q in itertools.product((2,3),(55,75,100,125,160,220),(1,5,20)):
            out.add(candidate(g,h,l,t,q=q,k=k,n=n))
    for h,t in itertools.product((80000,160000,208000,232000,240000),(2,5)):out.add(candidate(1,h,h,t))
    return sorted(out)
def schedules(d,phase,kind,length,count,seed):
    # All controls in one comparison face the same sequence of requests.
    tape=worlds(d,length,phase,count,seed)
    out=[]
    for j,w in enumerate(tape):
        r=random.Random(f'cost-{seed}-{j}')
        freq=(0,.01,.025,.08)[(j//4)%4]
        w['reset']=[0]+[int(r.random()<freq)for _ in range(length-1)]
        w['ppm']=0
        if kind in ('quiet','leak','shift'):
            w['reset']=[0]*length
        if kind=='leak':w['ppm']=(50,150,700,1400)[(j//4)%4]
        if kind in ('shift','mixed'):
            w['reset']=[0]+[int(r.random() < (.09 if ((i*3//length)%2+j%2)%2 else 0))for i in range(1,length)]
        fee=0 if kind not in ('fee','mixture','mixed') else (1000,500,2500,3200)[(j//4)%4]
        rich=kind in ('wide','mixed','rarewide','blindwide')
        unknown={'rare':.01,'ambiguous':.10,'blind':1,'mixture':.04,'rarewide':.01,'blindwide':1,'mixed':.025}.get(kind,0)
        t=environment(w,unknown,740 if rich else 371,24 if rich else 12,14 if rich else 5,fee,seed)
        if kind=='mixed':
            # Sudden switch to ambiguous IDs with realistic correlation across nearby requests.
            for i in range(length//3,2*length//3):t['missing_id'][i]=int(r.random()<.55)
        if kind=='late':t['missing_id'][-3]=1
        out.append(t)
    return out
def evaluate(d,tape,options):
    import numpy as np
    engine=Controlled(d,tape)
    return np.concatenate([engine.run(options[i:i+512])for i in range(0,len(options),512)],axis=0)
def train(d,space):
    import numpy as np
    t=time.perf_counter(); scores=[];sample=[];peaks=[]
    for length,kind in itertools.product((100,1000),('quiet','random','blind','rare','ambiguous','mixture','fee')):
        seed=810021+length
        ws=schedules(d,'fit',kind,length,16,seed)
        raw=evaluate(d,ws,[REF]+space)
        charge=costs(raw)
        scores.append(charge[1:]/charge[0])
        peaks.append(raw[1:,:,6].max(axis=1))
        sample.append([length,kind,freeze(ws)])
    peak=np.maximum.reduce(peaks)
    ratio=np.concatenate(scores,axis=1)
    med=np.median(ratio,axis=1);worst=ratio.max(axis=1);avg=ratio.mean(axis=1)
    best={};summary={}
    cohorts={'all':np.ones(len(space),dtype=bool),'threshold':np.array([p[5]==1 for p in space]),'root':np.array([p[5]!=1 for p in space])}
    for label,mask in cohorts.items():
        use=(peak<=272000)&mask
        for risk in ('median','max','bound'):
            valid=np.where(use & ((worst<=1.05) if risk=='bound' else True))[0]
            if len(valid)==0:continue
            order=(valid,avg[valid],med[valid],worst[valid]) if risk=='max' else (valid,avg[valid],worst[valid],med[valid])
            ix=int(valid[np.lexsort(order)[0]])
            key=label+'_'+risk
            best[key]=space[ix]
            summary[key]=dict(worst=float(worst[ix]),median=float(med[ix]),avg=float(avg[ix]),peak=int(peak[ix]),valid=int(len(valid)))
    return best,dict(total=len(space),eligible=int((peak<=272000).sum()),evals=int(ratio.size),seconds=time.perf_counter()-t,selected=summary,tapes=sample)
def main(folder):
    import numpy as np
    start=time.perf_counter()
    d=json.loads((HERE/'numeric.json').read_bytes())
    tests=checks(d,True);print('checked',tests,flush=True)
    opts=candidates();winners,summary=train(d,opts)
    choose={'pi':REF,'cli':CLI,'guarded_fast':OLD,'guarded_late':FULL,'derived':candidate(2),'guarded':candidate(3),**winners}
    # Keep controls and selected policies locked while generating the new schedules.
    folder.mkdir(exist_ok=False)
    locked=freeze(choose)
    (folder/'selected.json').write_text(json.dumps(choose,separators=(',',':')))
    print('sealed',summary['evals'],summary['seconds'],locked,choose.get('all_bound'),flush=True)
    unique=list(dict.fromkeys(choose.values()))
    export={'policies':unique,'mapping':{k:unique.index(v) for k,v in choose.items()},'tapes':{}}
    report=dict(tests=tests,train=summary,sets={},freeze=locked,code={s:hashlib.sha256((HERE/s).read_bytes()).hexdigest() for s in ('archive.cu','archive_engine.py','controller.py','control_step.h','controller_search.py','numeric.json')})
    for length in [100,1000]:
        for kind in ('quiet','random','blind','rare','ambiguous','mixture','fee','leak','wide','rarewide','blindwide','shift','mixed','late'):
            label=f'{kind}-{10*length}';seed=291179+length
            ws=schedules(d,'drift',kind,length,32,seed)
            raw=evaluate(d,ws,unique)
            # Include the old two unguarded policies under identical conditions for a paired check.
            old=Archive(d,ws).run([OLD[:5],FULL[:5]])
            results=abbreviate(raw);data={k:results[i] for k,i in export['mapping'].items()}
            former=abbreviate(np.concatenate([raw[:1],old],axis=0))
            data.update(v2_unobservable=former[1],v2_conservative=former[2])
            report['sets'][label]=dict(seed=seed,tape=freeze(ws),summary=data)
            export['tapes'][label]=np.concatenate([raw,old],axis=0).tolist()
            if length==1000:
                print(label,*[k+' %.3f/%.3f'%(data[k]['median'],data[k]['worst'])for k in ('guarded_fast','all_max','all_bound','derived') if k in data],flush=True)
    export['mapping'].update(v2_unobservable=len(unique),v2_conservative=len(unique)+1)
    assert locked==freeze(choose)
    report['wall']=time.perf_counter()-start
    for k,v in [('report',report),('raw',export)]: (folder/(k+'.json')).write_text(json.dumps(v,separators=(',',':')))
    print('total',report['wall'])
if __name__=='__main__':main(Path(sys.argv[1]))
