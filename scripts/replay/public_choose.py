"""Lock the additional search on M histories from S-train only."""
import os
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
import sys,json,time,hashlib
from pathlib import Path
from public_policy import CONTROL,CANDIDATES,CAPS,rankers,choose,decide,selftest
from public_length import requirements,two_roles,summarize
from public_tune import packages,deliver,fit_turn,scores,order,DENSE
from public_data import HERE,CACHE,sha
import numpy as np
def read(p):return json.loads(p.read_bytes())
def canonical(x):return hashlib.sha256(json.dumps(x,sort_keys=True,separators=(',',':')).encode()).hexdigest()
def dataset(side):
    src=HERE/'public8/pool.json'
    assert side in ('train','dev')
    pool=read(src);metrics=read(HERE/'public4/metrics.json')['rows']
    assert sha(HERE/'public_pool.py')==pool['code']
    assert sha(HERE/'public_extension_plan.json')==pool['plan']
    file=CACHE/f'long_{side}.jsonl'
    assert sha(file)==pool['features']['files'][side]
    ids={r['i']:r['group']for r in metrics if r['part']==side}
    assert len(ids)==pool['features']['counts'][side]
    with file.open()as f:
        for line in f:
            row=json.loads(line)
            assert ids.pop(row['i'])==row['group']
            yield row
    assert not ids
def previous(f):
    dense=scores(f,DENSE)
    order0=order(np.array(f['turn'][1])).tolist()
    basic=packages(f,order0,'single')
    sets={'dense':basic}
    for name,factor in [('boost',.25),('half',.125)]:
        sets[name]=fit_turn(f,['single',[0,1,0,factor]],dense)
    return dict(**{k:[deliver(v,b)for b in CAPS]for k,v in sets.items()},
                split=[two_roles(order0,f['turn'][2],f['length'],b)for b in CAPS])
def grade(row,names,keep=False):
    x=row['features']
    assert set(x)=={'doc','turn','index','length'}
    j=row['judge'];u=x['turn'][2];size=x['length']
    base=previous(x)
    rank=rankers(x['turn'],x['index'])
    targets=requirements(j,x)
    flags=j['flag']
    need=sum(int(u[t])for t in flags)
    role=('user'if need==len(flags)else'assistant'if not need else'mixed')if j['eligible']else'partial'
    record=dict(i=row['i'],group=row['group'],eligible=j['eligible'],role=role,flags=len(flags),u=need,v={})
    choices={}
    for name in names:
        vals=[]
        for i,cap in enumerate(CAPS):
            sel=choose(rank,u,size,cap,name)
            if name in CONTROL:assert sel==base[name][i]
            vals.append(summarize(sel,j,targets,size))
            if keep and cap==8000:choices[name]=sorted(sel[0])
        record['v'][name]=vals
    return (record,choices)if keep else record
def precheck():
    selftest()
    protocol=read(HERE/'public_spec.json')
    for path,digest in protocol['code'].items():assert sha(HERE/path)==digest
def main(dest):
    precheck()
    tick=time.perf_counter()
    rows=[]
    for row in dataset('train'):
        rows.append(grade(row,CANDIDATES))
        if len(rows)%40==0:print('train',len(rows),round(time.perf_counter()-tick,2),flush=True)
    assert len(rows)==183
    report=decide(rows)
    bundle={'rows':rows,'config':report,'caps':CAPS,'spec':sha(HERE/'public_spec.json'),'pool':sha(HERE/'public8/pool.json')}
    dest.mkdir(exist_ok=False)
    (dest/'chosen.json').write_text(json.dumps(bundle,separators=(',',':'),sort_keys=True))
    print('winner',report['winner'],sha(dest/'chosen.json'),flush=True)
if __name__=='__main__':main(Path(sys.argv[1]))
