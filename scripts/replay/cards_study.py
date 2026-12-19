"""Registered finite evaluation, no parameter tuning on these comparisons."""
from pathlib import Path
import json,sys,time,hashlib
from cards import HERE,check,run,generate,POL,FIELDS
from experiment import freeze
def main(folder):
    import numpy as np
    import cupy as cp
    start=time.perf_counter()
    d=json.loads((HERE/'numeric.json').read_bytes())
    folder.mkdir(exist_ok=False)
    tests=check(d,True);print('checked',tests,flush=True)
    kinds=['quiet','random','blind','rare','mixed','late','remote','recent','hot','surprise','leak','wide']
    plan={'kinds':kinds,'density':[1,5,10],'blocks':[100,1000],'seeds':[560117,805471],'rep':32,'unit':13,'wide':24,'policies':POL}
    locked=freeze(plan)
    print('locked',locked,flush=True)
    (folder/'plan.json').write_text(json.dumps(plan,separators=(',',':')))
    report=dict(checked=tests,digests={s:hashlib.sha256((HERE/s).read_bytes()).hexdigest() for s in ['cards.py','cards.cu','cards_study.py','numeric.json','pages_search.py','controller_search.py','scenario.py','packs.py']},frozen=locked,fields=FIELDS,device=cp.cuda.runtime.getDeviceProperties(0)['name'].decode(),sets={})
    raw={}
    for n,seed in zip(plan['blocks'],plan['seeds']):
        for k in plan['density']:
            for kind in kinds:
                worlds=generate(d,kind,n,plan['rep'],k,seed,plan['wide']if kind=='wide'else plan['unit'])
                label=f'{kind}-{10*n}-{k}'
                x=run(d,worlds,list(POL.values()),True)
                assert x.shape==(5,32,19)
                net=x[:,:,0]+x[:,:,2]+x[:,:,14];gross=net+x[:,:,1]
                assert (x[:,:,3:6]==x[0,:,3:6]).all()
                assert (x[:3,:,6]<=x[0,:,6]).all()
                assert (net[2]<=net[1]).all()and(net[1]<=net[0]).all()
                assert (gross[2]<=gross[1]).all()and(gross[1]<=gross[0]).all()
                assert x[:3,:,16].max()==0
                assert x[:3,:,6].max()<=264000
                report['sets'][label]=dict(seed=seed,tape=freeze(worlds))
                raw[label]=x.tolist()
                if k in (1,10)and kind in ('quiet','random','blind','mixed','wide')and n==1000:
                    print(label,np.median(net[2]/net[0]),np.median(net[1]/net[0]),int((net[4]>net[0]).sum()),flush=True)
    assert locked==freeze(plan)
    report['wall']=time.perf_counter()-start
    for k,v in [('raw',raw),('report',report)]: (folder/(k+'.json')).write_text(json.dumps(v,separators=(',',':')))
    print('verified',len(raw)*32*len(POL),'policy/path pairs',report['wall'],flush=True)
if __name__=='__main__':main(Path(sys.argv[1]))
