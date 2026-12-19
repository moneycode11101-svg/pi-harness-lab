"""Operator replication. The training tapes stay fixed, only optimizer seeds change."""
from pathlib import Path
import json,sys,random,hashlib,time
from statistics import median
from scenario import BASE,worlds
from engine import Device
from search import evolve,fullgrid,grid
from scoring import summarize
from experiment import freeze
HERE=Path(__file__).resolve().parent
SEEDS=[1281083+7919*j for j in range(20)]
def main(folder):
    t0=time.perf_counter()
    data=json.loads((HERE/'numeric.json').read_bytes())
    fit=worlds(data,1000,'fit',16)
    dev=Device(data,fit)
    assert 'T4' in dev.gpu
    ref=dev.run([BASE])[0]
    library=evolve(dev,ref,918112,method='guided')['library']
    opt=grid(dev,ref,fullgrid())
    rows=[]; policies={'pi':BASE,'cli':(7,)+BASE[1:],'full':opt['top']}
    for j,s in enumerate(SEEDS):
        for tag in ('guided','blind','uniform','carry'):
            v=evolve(dev,ref,s,method='guided' if tag=='carry' else tag,prior=library if tag=='carry' else None)
            assert v['evals']==98304
            uid=f'{tag}-{j:02}'
            policies[uid]=v['top']
            rows.append(dict(id=uid,method=tag,seed=s,policy=v['top'],rank=v['rank'],unique=v['unique'],seconds=v['seconds'],evals=v['evals'],
                             loss=[item['rank'][3] for item in v['curve']],retrieved=sum(a['events'].get('retrieved',0)for a in v['curve'])))
        if (j+1)%5==0:print('completed optimizer seeds',j+1,flush=True)
    lock=freeze(policies)
    folder.mkdir(exist_ok=False)
    (folder/'frozen.json').write_text(json.dumps(policies,separators=(',',':')))
    sets={}
    for part,n,seed in [('test',32,2551041),('drift',32,363118),('diagnostic',16,478513)]:
        worlds_t=worlds(data,1000,part,n,seed)
        for cond in ('original','ideal'):
            if cond=='ideal':
                for w in worlds_t:w.update(reset=[0]*1000,ppm=0)
            env=Device(data,worlds_t)
            raw=env.run(list(policies.values()))
            table={}
            for uid,p in zip(policies,raw):
                a=summarize(p,raw[0]);table[uid]={k:a[k]for k in ('safe','worlds','missing','peak','net','total','median_net','worst_net','hits','folds','wins')}
            sets[part+'-'+cond]={'tape':freeze(worlds_t),'scores':table}
    assert lock==freeze(policies)
    out=dict(seed_count=len(SEEDS),tapes=freeze(fit),library=freeze(library),freeze=lock,rows=rows,sets=sets,device=dev.gpu,full=opt,
             wall=time.perf_counter()-t0,source=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    (folder/'results.json').write_text(json.dumps(out,separators=(',',':')))
    for part,st in sets.items():
        table=st['scores']
        print(part,'all passed (n), median cost ratio (ppm), median missing')
        for m in ('guided','blind','uniform','carry','full'):
            a=[v for uid,v in table.items() if uid.split('-')[0]==m]
            print(m,sum(v['safe']==v['worlds'] for v in a),median(v['median_net']for v in a),median(v['missing']for v in a))
    print('repeat seconds',out['wall'])
if __name__=='__main__':main(Path(sys.argv[1]))
