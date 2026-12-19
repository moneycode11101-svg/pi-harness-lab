"""Local audit. Run from anywhere with python3 -B verify.py. Standard library only."""
from pathlib import Path
from statistics import median
from collections import Counter, defaultdict
from hashlib import sha256
from importlib.util import spec_from_file_location, module_from_spec
import json, sys, csv

sys.dont_write_bytecode=True
OUT = Path(__file__).resolve().parent
DIR = OUT.parent
R = json.loads((DIR/'t4v1/result.json').read_bytes())
DB = json.loads((DIR/'numeric.json').read_bytes())
G = R['policies']['guided']
assert G == [5,30000,0,0,7,6,0,12,371]
KINDS = ['state','lookup','delta','log']
def sha(raw):
    return sha256(raw).hexdigest()
def sig(obj):
    return sha(json.dumps(obj,sort_keys=True,separators=(',',':')).encode())
def save(name,obj):
    (OUT/name).write_text(json.dumps(obj,ensure_ascii=False,sort_keys=True,indent=2)+'\n')
for f,h in [('numeric.json',R['source']),('t4v1/frozen.json',R['freeze']), *[(f,R['code'][f]) for f in ['scenario.py','oracle.py','scoring.py','experiment.py','replay.cu','packs.py']]]:
    assert sha((DIR/f).read_bytes())==h, f
F=json.loads((DIR/'t4v1/frozen.json').read_bytes())
assert F['policies']==R['policies'] and F['fit_digest']==R['fit_digest'] and R['start']<=F['lock']<=R['finished']
# Only the scenario generator is imported. Verify all inputs match the recorded tape digests.
spec=spec_from_file_location('audited_tapes',DIR/'scenario.py')
S=module_from_spec(spec)
spec.loader.exec_module(S)
def events(arm):
    rows=DB['long'][arm]['rows']
    return [[e for row in rows[i:i+10] for e in row['events']] for i in range(0,100,10)]
peaks={}
for a,m in R['measured'].items():
    e=[e for block in events(a) for e in block]
    p=max(f+c for f,c,o in e)
    assert [sum(column) for column in zip(*e)]==[m['fresh'],m['read'],m['output']]
    assert m['calls']==len(e)
    peaks[a]=p
orig=events('path')
assert peaks['path']<G[1]
tools=[sum(r['tools'] for r in DB['long']['path']['rows'][i:i+10]) for i in range(0,100,10)]
diff=[[] for _ in orig]
prev=0
for i,block in enumerate(orig):
    for f,c,o in block:
        if i>0:
            assert prev-c==3
            diff[i].append((f+c-prev,o))
        prev=f+c
# Rebuild all 12 counters from individual requests and an explicit set of records.
# Specific to v1 guided (no reserved raw blocks and no pinned initial records).
def replay(w,miss_by_kind_age):
    base=sum(orig[0][0][:2])
    ctx=sum(orig[0][-1][:2])
    peak=max(f+c for f,c,o in orig[0])
    fresh,read0,output=map(sum,zip(*orig[0]))
    cold=sum(c==0 for f,c,o in orig[0])
    calls=len(orig[0])
    ntools=tools[0]
    live=[{0} for _ in KINDS]
    boundary=read=folds=lost=missing=memo=after=dup=0
    first=firstfold=None
    for j,tpl in enumerate(w['seq'][1:],1):
        fold=ctx>=G[1]
        if fold:
            folds+=1
            if firstfold is None:firstfold=j
            boundary=j
            for k in range(4):
                live[k]=set(sorted(live[k],reverse=True)[:G[k+4]])
            charge=-(-sum(map(len,live))*G[8]//40)
            ctx=base+charge
            memo+=charge
        a,b,c,d=w['refs'][j]
        errs=[]
        for target,k in ((a,b),(c,d)):
            if target!=j and target not in live[k]:
                err=dict(kind=KINDS[k],target=target,age=j-target,tail=G[k+4],
                         kept_from=max(0,boundary-G[k+4]),shortfall=boundary-G[k+4]-target)
                assert err['shortfall']>0
                errs.append(err)
                miss_by_kind_age[KINDS[k],err['age'],j-boundary]+=1
        if errs:
            lost+=1
            missing+=len(errs)
            after+=int(not fold)
            dup+=len(errs)==2 and errs[0]==errs[1]
            if first is None:
                first=dict(block=j,template=tpl,recall_turn=10*(j+1),boundary=boundary,
                           lag=j-boundary,first_fold=firstfold,errors=errs)
        clear=fold or bool(w['reset'][j])
        for inc,o in diff[tpl]:
            cached=0 if clear or ctx-3<1024 else ctx-3
            ctx+=inc*w['scale']
            fresh+=ctx-cached
            read+=cached
            output+=o
            calls+=1
            cold+=cached==0
            peak=max(peak,ctx)
            clear=False
        ntools+=tools[tpl]
        for s in live:s.add(j)
    shift=read*w['ppm']//1_000_000
    row=[fresh+shift,read+read0-shift,output,calls,ntools,folds,lost,missing,peak,ctx,memo,cold]
    return row,first,firstfold,after,dup
def describe(x):
    return [min(x),median(x),max(x)] if x else None
def net(r):
    return r[0]+r[2]
def costs(batch):
    results={}
    for policy in ['guided','uniform','grid','tools','book','path']:
        groups=defaultdict(list)
        for (scale,resets,ppm),x,b in zip(batch['labels'],batch['raw'][policy],batch['raw']['pi']):
            for key in ('all',f'resets={resets},ppm={ppm}'):
                groups[key].append((net(x),net(b), x[6]==x[7]==0 and x[8]<=272000))
        out={}
        for k,items in groups.items():
            a,b,s=zip(*items)
            ratios=[i/j for i,j in zip(a,b)]
            out[k]=dict(n=len(a),safe=sum(s),wins=sum(r<1 for r in ratios),median=median(ratios),
                        pooled=sum(a)/sum(b),max=max(ratios))
        results[policy]=out
        assert round(out['all']['median']*1e6)==batch['summary'][policy]['median_net']
        assert out['all']['safe']==batch['summary'][policy]['safe']
    return results
specs={'fit':('fit',178621),'test':('test',987631),'shift':('drift',127771),'short':('test',208771),
       'short_shift':('drift',840131),'extreme':('diagnostic',531197)}
failures=[]
report={}
costtable={}
age_rows=[]
for name,(part,seed) in specs.items():
    batch=R['sets'][name]
    n=len(batch['labels'])
    h=batch['turns']//10
    arena=S.worlds(DB,h,part,n,seed)
    assert sig(arena)==batch['tape']
    if name=='fit':assert sig(arena)==R['fit_digest']
    miss=Counter()
    firsts=[]
    after=dup=0
    firstfolds=[]
    for i,w in enumerate(arena):
        row,detail,fold,delay,doubled=replay(w,miss)
        assert row==batch['raw']['guided'][i],(name,i,row,batch['raw']['guided'][i])
        after+=delay
        dup+=doubled
        if fold is not None:firstfolds.append(fold)
        if detail:
            firsts.append(detail)
            failures.append(dict(batch=name,world=i,scale=w['scale'],**detail))
    totals=batch['summary']['guided']
    assert sum(miss.values())==totals['missing']
    kinds=Counter()
    for (k,a,lag),v in sorted(miss.items()):
        kinds[k]+=v
        age_rows.append([name,k,a,lag,v])
    report[name]=dict(n=n,turns=h*10,raw_matches=n*12,missed_worlds=len(firsts),
        first_fold_block=describe(firstfolds),first_recall_turn=describe([x['recall_turn'] for x in firsts]),
        first_on_first_fold=sum(x['block']==x['first_fold'] for x in firsts),
        first_on_any_fold=sum(x['lag']==0 for x in firsts),
        first_excluded_kinds=Counter('+'.join([e['kind'] for e in x['errors']]) for x in firsts),
        missed_blocks=totals['lost'],missed_blocks_later_than_fold=after,
        missed_refs=sum(miss.values()),missed_both_same_ref=dup,
        missed_by_kind=kinds,eligible_ref_slots=n*(h-1)*2,total_folds=totals['folds'])
    costtable[name]=costs(batch)
with (OUT/'age_lag.csv').open('w',newline='') as f:
    out=csv.writer(f)
    out.writerow(['batch','kind','age_blocks','blocks_since_fold','missed_ref_slots'])
    out.writerows(age_rows)
save('first_failure.json',failures)
save('costs.json',costtable)
bench=R['benchmark']
timing={k:median(bench[k+'_warm'])*1000 for k in ('serial','gpu')}
timing['kernel']=median(bench['kernel'])*1000
timing['speedup']=timing['serial']/timing['gpu']
assert abs(timing['speedup']-bench['serial_over_gpu'])<1e-9
audit=dict(summary=report,elapsed_ms=timing,source_peaks=peaks,policy=G,result_sha256=sha((DIR/'t4v1/result.json').read_bytes()))
save('audit.json',audit)
print(json.dumps(report,indent=2))
print('test first',next(x for x in failures if x['batch']=='test'))
# Paired sensitivity. No new policy is fit. For identical world sequences and scales,
# derive how much cached input each exogenous reset reclassified. A fold remains cold.
def counterfactual(w,p,row):
    a=S.ARMS[p[0]]
    assert a in ('pi','path') and p[3]==0
    blocks=events(a)
    base=sum(blocks[0][0][:2])
    ctx=sum(blocks[0][-1][:2])
    initial=sum(c for f,c,o in blocks[0])
    growth=[ctx-base]
    rescued=read=0
    for j,b in enumerate(w['seq'][1:],1):
        fold=j>p[2] and ctx>=p[1]
        if fold:
            n=j-p[2]
            held=sum(min(n,count) for count in p[4:8])
            ctx=base+sum(growth[n:])+(p[8]*held+39)//40
        before=ctx
        for i,(f,c,o) in enumerate(blocks[b]):
            hit=(ctx-3) if ctx>=1027 and not(fold and i==0) else 0
            if i==0 and w['reset'][j]:rescued+=hit
            else:read+=hit
            ctx+=(f-3)*w['scale']
        growth.append(ctx-before)
    penalty=read*w['ppm']//1_000_000
    assert initial+read-penalty==row[1] and ctx==row[9]
    return {'both':net(row),'reset_only':net(row)-penalty,
            'neither':net(row)-penalty-rescued,
            'ppm_only':net(row)-penalty-rescued+(read+rescued)*w['ppm']//1_000_000}
sensitivity={}
for name in ('test','short','shift','short_shift'):
    b=R['sets'][name]
    part,seed=specs[name]
    arena=S.worlds(DB,b['turns']//10,part,len(b['labels']),seed)
    vals={p:[counterfactual(w,R['policies'][p],x) for w,x in zip(arena,b['raw'][p])]
          for p in ['pi','guided','uniform','grid']}
    sensitivity[name]={}
    for p in ('guided','uniform','grid'):
        stats={}
        for attr in vals[p][0]:
            pairs=[(x[attr],y[attr]) for x,y in zip(vals[p],vals['pi'])]
            stats[attr]=dict(median=median(x/y for x,y in pairs),wins=sum(x<y for x,y in pairs),
                             pooled=sum(x for x,y in pairs)/sum(y for x,y in pairs))
        assert stats['both']['median']==costtable[name][p]['all']['median']
        sensitivity[name][p]=stats
        print(name,p,[f'{k}={v["median"]:.6f},wins={v["wins"]}' for k,v in stats.items()])
save('paired_sensitivity.json',sensitivity)
