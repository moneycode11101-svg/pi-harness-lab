"""Run the registered search. Use 'python3 experiment.py --gpu' on the requested Colab device."""
from pathlib import Path
from time import perf_counter as clock
from datetime import datetime, timezone
from statistics import median
from random import Random
from hashlib import sha256
import os, json, argparse, platform
from scenario import BASE,ARMS,worlds,exact
from engine import Serial,Device,unit_checks
from scoring import summarize,score
from search import evolve,grid,fullgrid,initial,ALL
HERE=Path(__file__).resolve().parent
def raw_digest(data):return sha256(data).hexdigest()
def freeze(obj):return raw_digest(json.dumps(obj,sort_keys=True,separators=(',',':')).encode())
def save(folder,name,obj):
    p=folder/name
    t=p.with_suffix('.part')
    t.write_text(json.dumps(obj,ensure_ascii=False,separators=(',',':')))
    t.replace(p)
    return raw_digest(p.read_bytes())
def utc():return datetime.now(timezone.utc).isoformat()
def info(*x):print(utc(),*x,flush=True)
def performance(data,worldset,dev,gpu,quick):
    rng=Random(7842)
    P=[initial(rng,False)for _ in range(8 if quick else 512)]
    one=Serial(data,worldset)if gpu else dev
    results=dict(positions=len(P),scenarios=len(worldset),length=dev.b*10)
    values={}
    repeats=2 if quick else 5
    names=['serial','gpu'] if gpu else ['serial']
    for name,backend in zip(names,(one,dev)):
        t=clock();out=backend.raw(P);results[name+'_first']=clock()-t
        values[name]=out.tobytes()
        times=[]
        for _ in range(repeats):
            t=clock();raw=backend.raw(P);times.append(clock()-t)
            if raw.tobytes()!=values[name]:raise AssertionError('unstable '+name)
        results[name+'_warm']=times
        results[name+'_median']=median(times)
        results[name+'_eps']=len(P)*len(worldset)/median(times)
    if gpu:
        if values['gpu']!=values['serial']:raise AssertionError('GPU vs CPU')
        results['proof']=raw_digest(values['gpu'])
        results['serial_over_gpu']=results['serial_median']/results['gpu_median']
        # The transfer-free timings use the exact same launch configuration as raw().
        cp=dev.cp;np=dev.np;n=len(P)
        x=cp.asarray(P,dtype=cp.int32);out=cp.empty((n,dev.s,12),dtype=cp.int64)
        args=(x,*dev.inputs,np.int32(n),np.int32(dev.s),np.int32(dev.b),out)
        elapsed=[]
        for _ in range(repeats):
            a=cp.cuda.Event();b=cp.cuda.Event()
            a.record();dev.kernel(((n*dev.s+127)//128,),(128,),args);b.record();b.synchronize()
            elapsed.append(cp.cuda.get_elapsed_time(a,b)/1000.)
        assert out.get().tobytes()==values['serial']
        results['kernel']=elapsed
    return results
def measure(data,z):
    rows=data['long'][z]['rows'];es=[e for row in rows for e in row['events']]
    f,c,o=map(sum,zip(*es))
    return dict(strict=sum(row['strict']for row in rows),value=sum(row['value']for row in rows),fresh=f,read=c,output=o,
                tools=sum(row['tools']for row in rows),calls=len(es),first=sum(es[0][::2]),resumes=sum(row['resume']for row in rows))
def judge(data,B,arena,policies,bp,store_rows=False):
    if policies['pi']!=BASE:raise AssertionError('need matched base')
    backend=B(data,arena)
    raw=backend.run(list(policies.values()))
    base=raw[list(policies).index('pi')]
    stats={key:summarize(row,base,bp)for key,row in zip(policies,raw)}
    result=dict(summary=stats,tape=freeze(arena),turns=len(arena[0]['seq'])*10,
                labels=[[w['scale'],sum(w['reset']),w['ppm']]for w in arena])
    if store_rows:result['raw']=dict(zip(policies,raw))
    return result
def experiment(directory,gpu,quick=False,seed=918112,bp=0):
    overall=clock()
    directory.mkdir(parents=True,exist_ok=False)
    B=Device if gpu else Serial
    db=(HERE/'numeric.json').read_bytes(); data=json.loads(db)
    root=dict(start=utc(),engine='gpu'if gpu else 'cpu',smoke=quick,seed=seed,bp=bp,python=platform.python_version(),
              source=raw_digest(db),measured={a:measure(data,a) for a in ARMS},
              code={n:raw_digest((HERE/n).read_bytes()) for n in ('engine.py','oracle.py','packs.py','scenario.py',
                         'replay.cu','scoring.py','search.py','experiment.py')})
    t=clock();root['checks']=unit_checks(data,gpu);root['check_wall']=clock()-t
    info('ledger',root['checks'])
    blocks,ns,pop,epochs=(12,2,3,2)if quick else (1000,16,128,12)
    fit=worlds(data,blocks,'fit',ns)
    root.update(blocks=blocks,cases=ns,families=pop,generations=epochs,fit_digest=freeze(fit))
    t=clock();backend=B(data,fit);root['pack_wall']=clock()-t
    if gpu:
        root['device']=backend.gpu
        if not (os.environ.get('JJ_DEVICE','L4') in backend.gpu):raise ValueError('unexpected accelerator')
        root['cupy']=backend.cp.__version__
    else:root['device']=platform.machine()
    base=backend.run([BASE])[0]
    root['benchmark']=performance(data,fit,backend,gpu,quick)
    info('matched benchmark',root['benchmark'])
    policies={'pi':BASE,'cli':(7,)+BASE[1:]}
    for a in range(1,7):policies[ARMS[a]]=(a,)+BASE[1:]
    root['runs']={}
    for method in ('guided','blind','uniform'):
        r=evolve(backend,base,seed=seed,method=method,bp=bp,size=pop,generations=epochs)
        policies[method]=r['top']
        for j,p in enumerate(r['shortlist'][1:]):policies[method+str(j+2)]=p
        save(directory,method+'_experience.json',dict(library=r.pop('library'),examples=r.pop('samples')))
        root['runs'][method]=r
        info(method,'positions',r['evals'],'unique',r['unique'],'rank',r['rank'],'wall',round(r['seconds']['wall'],3))
    items=fullgrid()
    if quick:items=items[::100]+[BASE]
    static=grid(backend,base,items,bp)
    policies['grid']=static['top']
    root['grid']=static
    # Freeze all choices before creating any held-out schedule.
    root['freeze']=save(directory,'frozen.json',dict(seed=seed,policies=policies,lock=utc(),fit_digest=root['fit_digest']))
    root['policies']=policies;root['sets']={}
    root['sets']['fit']=judge(data,B,fit,policies,bp,True)
    for name,part,count,h,sd in [('test','test',32,1000,987631),('shift','drift',32,1000,127771),
                                ('short','test',32,100,208771),('short_shift','drift',32,100,840131),
                                ('extreme','diagnostic',16,1000,531197)]:
        arena=worlds(data,min(h,15)if quick else h,part,2 if quick else count,sd)
        root['sets'][name]=judge(data,B,arena,policies,bp,True)
        stats=root['sets'][name]['summary']
        info(name,[(k,stats[k]['safe'],stats[k]['worlds'],stats[k]['median_net'],stats[k]['missing'])for k in ('guided','uniform','grid')])
    root['finished']=utc();root['wall']=clock()-overall
    save(directory,'result.json',root)
    info('complete',root['freeze'],root['wall'])
    return root
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--gpu',action='store_true')
    parser.add_argument('--smoke',action='store_true')
    parser.add_argument('--dir',type=Path,default=Path('batch1'))
    parser.add_argument('--seed',type=int,default=918112)
    parser.add_argument('--cache-bp',type=int,default=0)
    args=parser.parse_args()
    experiment(args.dir,args.gpu,args.smoke,args.seed,args.cache_bp)
