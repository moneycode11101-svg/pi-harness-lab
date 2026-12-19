"""Validate the registered comparisons and compute sensitivity on public counts."""
from pathlib import Path
import json,hashlib,statistics,sys
ROOT=Path(__file__).resolve().parent
def sha(b):return hashlib.sha256(b).hexdigest()
def net(x):return x[0]+x[2]+x[14]
def row(a,b):
    # Trigger a differential cache loss only on candidate paths with new loads.
    ref=sum(map(net,a))
    cost=sum(map(net,b))
    read=sum(x[1] for x in b if x[10])
    gain=ref-cost
    idx=[i for i,x in enumerate(b)if x[5]]
    leak={}
    for ppm in (0,10,50,100,200,1000):
        values=[net(x)+(x[1]*ppm//1000000 if x[10]else 0)for x in b]
        leak[str(ppm)]={'sum':sum(values),'wins':sum(v<net(r)for v,r in zip(values,a)),'loss':sum(v>net(r)for v,r in zip(values,a)),'median':statistics.median(v/net(r)for v,r in zip(values,a))}
    return dict(n=len(a),folds=sum(x[5]for x in b),affected=len(idx),loads=sum(x[10]for x in b),exp=sum(x[17]for x in b),top=max(x[6]for x in b),over=sum(x[6]>264000 for x in b),
       net=cost,ref=ref,net_ratio=cost/ref,worst=max(net(y)/net(x) for x,y in zip(a,b)),
       gross=sum(net(y)+y[1]for y in b),gross_ref=sum(net(x)+x[1]for x in a),
       break_even_ppm=gain*1e6/read if read else None,leak=leak,
       median_cut=statistics.median(net(b[i])/net(a[i])for i in idx)if idx else None,
       expected_any_at_001=statistics.mean(1-.999**x[17]for x in b))
def compute(where):
    load=lambda f:json.loads((where/(f+'.json')).read_bytes())
    report,plan,raw=map(load,['report','plan','raw'])
    assert sha(json.dumps(plan,sort_keys=True,separators=(',',':')).encode())==report['frozen']
    for f,v in report['digests'].items():assert sha((ROOT/f).read_bytes())==v,f
    assert list(plan['policies'])==['all','block','one','short','long']
    assert set(raw)==set(report['sets'])=={f'{kind}-{n*10}-{k}'for n in plan['blocks'] for k in plan['density'] for kind in plan['kinds']}
    out={}
    for key,data in raw.items():
        assert len(data)==5
        for policy,arm in zip(plan['policies'],data):
            assert len(arm)==32
            for i,x in enumerate(arm):
                assert len(x)==19 and all(type(n)==int and n>=0 for n in x)
                assert x[2:6]==data[0][i][2:6] and x[15]==data[0][i][15]
                if policy in ('block','one'):
                    assert net(x)<=net(data[0][i]) and x[1]+net(x)<=net(data[0][i])+data[0][i][1]
                    assert x[16]==0 and x[6]<=264000
                if x[5]==0:assert x==data[0][i]
    for n in (1000,10000):
        combined=[[]for _ in range(5)]
        for k in (1,5,10):
            for kind in plan['kinds']:
                label=f'{kind}-{n}-{k}'
                data=raw[label]
                for dest,ary in zip(combined,data):dest.extend(ary)
                out[label]={tag:row(data[0],arm)for tag,arm in zip(plan['policies'],data)}
        out['all-'+str(n)]={tag:row(combined[0],arm)for tag,arm in zip(plan['policies'],combined)}
    return out
if __name__=='__main__':
    dest=Path(sys.argv[1])if len(sys.argv)>1 else ROOT/'archive5'
    out=compute(dest)
    (dest/'scores.json').write_text(json.dumps(out,separators=(',',':'))+'\n')
    for l in ['all-1000','all-10000']+[f'{f}-10000-{k}'for f in ['quiet','random','blind','rare','mixed','hot','late','wide']for k in [1,10]]:
        q=out[l]['one'];p=q['leak']['0']
        print(l,'n',q['n'],'cut',q['affected'],'w/l',p['wins'],p['loss'],'med%',round(100*(1-p['median']),3),'sum%',round(100*(1-q['net_ratio']),3),'ppm',round(q['break_even_ppm']or 0,1),'loss100',q['leak']['100']['loss'],'err',round(q['expected_any_at_001'],3),'top',q['top'])
