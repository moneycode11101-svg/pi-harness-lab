from wire_model import inputs,experiments,LOADS,NAMES,series_for,TRIALS,BASE,replay,tag,sha,report
from pathlib import Path
import sys,time,json,itertools,platform
def run(dest):
    import numpy as np
    import cupy as cp
    name=cp.cuda.runtime.getDeviceProperties(0)['name']
    if isinstance(name,bytes):name=name.decode()
    assert 'T4'in name
    start=time.perf_counter()
    kit=inputs()
    prefix,turns,costs=kit
    emissions=[]
    for chunk in turns:
        n=len(chunk)
        emissions.append([sum(x for x,y in chunk),n,sum((n-j-1)*x for j,(x,y)in enumerate(chunk)),sum(y for x,y in chunk)])
    slices=[];flat=[]
    for key in LOADS[:-1]:
        slices.extend([len(flat),len(costs[key])])
        flat.extend(costs[key])
    tasks=[(t,period,cap,LOADS.index(kind),seed,mode)for t,period,cap,kind in experiments()for seed in range(TRIALS)for mode in range(3)]
    banks=list(zip(*(series_for(i)for i in range(TRIALS))))
    arrays=[cp.asarray(x,dtype=cp.int32)for x in (tasks,emissions,banks[0],banks[1],flat,slices)]
    n=len(tasks)
    out=cp.empty((n,5),dtype=cp.int64)
    fn=cp.RawKernel((BASE/'wire_device.cu').read_text(),'wire',options=('-std=c++17',))
    fn(((n+127)//128,),(128,),(*arrays,np.int32(prefix),np.int32(n),out))
    values=out.get().reshape(-1,TRIALS,3,5).tolist()
    elapsed=time.perf_counter()-start
    raw={tag(task):v for task,v in zip(experiments(),values,strict=True)}
    print('T4 paths',n,'seconds',elapsed,flush=True)
    checks=0
    for ix,task in enumerate(experiments()):
        seed=ix%TRIALS
        for m,mode in enumerate(NAMES):
            expected=replay(kit,*task,seed,mode)
            assert raw[tag(task)][seed][m]==expected,(task,seed,mode,expected,raw[tag(task)][seed][m])
            checks+=len(expected)
    cfg={f:sha(f)for f in ('wire_model.py','wire_device.cu','wire_calibration.json','wire_batch.py','numeric.json','wire_protocol.json')}
    record=dict(paths=n,turns=sum(t[0]for t in tasks),checks=checks,t4=name,seconds=elapsed,version=cp.__version__,python=platform.python_version(),sig=cfg)
    dest.mkdir(exist_ok=False)
    for k,obj in [('results',raw),('metadata',record),('scores',report(raw))]:
        (dest/(k+'.json')).write_text(json.dumps(obj,separators=(',',':')))
    print('verified',checks,'values',round(time.perf_counter()-start,2),flush=True)
if __name__=='__main__':run(Path(sys.argv[1]))
