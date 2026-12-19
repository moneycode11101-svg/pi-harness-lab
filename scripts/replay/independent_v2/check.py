"""Read the local V2 outputs. No search or model, no network, no GPU required.
Run with python3 -B independent_v2/check.py. Only writes independent_v2/report.json.
"""
import hashlib
import json
import math
from pathlib import Path
from statistics import median, mean
import sys
sys.dont_write_bytecode=True
HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path.insert(0,str(ROOT))
# The official generators are used only to reproduce the paired test tapes.
# The event-level arithmetic below works directly from the original 100-turn data.
from archive_search import pack
from archive_engine import environment, stepwise
from scenario import exact
fields="fresh read output requests tools folds peak end mem cold lookups injected fallback extra overhead older responsive".split()
data=json.loads((ROOT/"numeric.json").read_bytes())
raw=json.loads((ROOT/"archive2/raw.json").read_bytes())
summ=json.loads((ROOT/"archive2/archive.json").read_bytes())
chosen=json.loads((ROOT/"archive2/choices.json").read_bytes())
def digest(obj):
    return hashlib.sha256(json.dumps(obj,sort_keys=True,separators=(',',':')).encode()).hexdigest()
def cost(row,bps=0):
    return int(row[0]+row[2]+row[14])*10000+bps*row[1]
def compare(group,base,bps=0):
    a=[cost(x,bps)for x in group]
    b=[cost(x,bps)for x in base]
    r=[x/y for x,y in zip(a,b)]
    return dict(median=median(r),worst=max(r),wins=sum(x<1 for x in r),
                avg=mean(r),ratio=sum(a)/sum(b))
def validate():
    assert digest(chosen)==summ["freeze"]
    for name,sha in summ["code"].items():
        assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==sha
    for label,idx in raw["mapping"].items():
        assert raw['policies'][idx]==chosen[label]
    assert set(raw["tapes"])==set(summ["sets"])
    count=0; nraw=0; ncap=0; peak=0
    weighted={}
    for name,groups in raw["tapes"].items():
        base=groups[raw['mapping']['pi']]
        nraw+=sum(map(len,groups))
        peak=max(peak,max(row[6]for group in groups for row in group))
        ncap+=sum(row[6]>272000 for group in groups for row in group)
        for label,idx in raw["mapping"].items():
            group=groups[idx]; ref=summ['sets'][name]['summary'][label]
            tot=dict(zip(fields,map(sum,zip(*group))))
            assert all(len(r)==17 and min(r)>=0 for r in group)
            assert tot==ref['totals']
            assert ref['n']==len(group)==len(base)==32
            assert ref['peak']==max(r[6]for r in group)
            assert ref['cap']==sum(r[6]<=272000 for r in group)
            result=compare(group,base)
            all_cost=compare(group,base,10000)
            result.update(hit=tot['read']/(tot['read']+tot['fresh']),
                          median_gross=all_cost['median'],ratio_gross=all_cost['ratio'])
            for k,v in result.items():
                assert math.isclose(v,ref[k],abs_tol=1e-13,rel_tol=1e-13),(name,label,k,ref[k],v)
            count+=1
        if name in ('test-steady-1000','test-steady-10000','drift-opaque-10000'):
            weighted[name]={label:{f"{bps}bps":compare(groups[raw['mapping'][label]],base,bps)for bps in (0,100,1000,10000)} for label in ('eligible','cautious','read1')}
    return dict(choices_unique=len(raw['policies']),n_sets=len(raw["tapes"]),checked_summaries=count,
                unique_index_rows=nraw,beyond_cap=ncap,max_input=peak,
                weighted_costs=weighted, code_digests_match=True, choices_digest_matches=True)
rows=data['long']['pi']['rows']
events=[[tuple(q) for r in rows[j*10:j*10+10]for q in r['events']] for j in range(10)]
tool_counts=[sum(r['tools'] for r in rows[10*j:10*j+10])for j in range(10)]
assert all(len(r["events"])==1 for r in rows[9::10])
last=None
for block in events:
    for f,c,o in block:
        if block is not events[0]:
            assert c==last-3 and f>3
        last=f+c
def run(w,p,observe_all=True,trace=False):
    """Independent Pi group-only, tail 0 replay. Reconstruct each input from fresh-3."""
    assert p[0]==0 and p[3:]==[0,2]
    ppm,price,unit,header,fee=w['rates']
    m=dict.fromkeys(fields,0)
    loaded=False;old_before=0;resets=0;overlap=0;record=[]
    initial=sum(events[0][0][:2]);ctx=initial
    for j,src in enumerate(w['seq']):
        cold=bool(w['reset'][j]);injected=0
        hit_low=resets>0 and resets*100>=j
        fold=j!=0 and ctx>=p[2 if hit_low else 1]
        if fold:
            m['folds']+=1;m['responsive']+=int(hit_low and p[1]!=p[2])
            old_before=j;loaded=False;ctx=initial;m['overhead']+=fee
        overlap+=int(fold and cold)
        # If the policy has no explicit reset indicator, a fold already forces cold.
        if cold and (observe_all or not fold):
            resets+=1
        for k,(f,c,o) in enumerate(events[src]):
            if j:
                total=ctx+w['scale']*(f-3)
                if k==len(events[src])-1:
                    x,u,y,v=w['refs'][j]
                    assert max(x,y)<=j
                    past=min(x,y)<old_before
                    m['older']+=int(past)
                    if old_before and not loaded:
                        if w['missing_id'][j]:
                            loaded=True;injected=header+math.ceil(old_before*4*price/40)
                            m['fallback']+=1
                        elif past:
                            n=len({(x,u),(y,v),(j,0)})
                            m['lookups']+=1;m['injected']+=n
                            injected=header+unit*n
                    m['extra']+=injected
                    total+=injected
                assert ctx>=1027
                c=ctx-3 if k or not (cold or fold) else 0
                f=total-c
            ctx=f+c
            m['fresh']+=f;m['read']+=c;m['output']+=o
            m['requests']+=1;m['cold']+=int(c==0)
            m['peak']=max(m['peak'],ctx)
        m['tools']+=tool_counts[src]
        if trace:record.append([j,int(fold),m['fresh'],m['read'],m['cold'],ctx,injected])
    shifted=(m['read']-sum(q[1] for q in events[0]))*ppm//1000000
    m['fresh']+=shifted;m['read']-=shifted;m['end']=ctx
    return [m[k] for k in fields],overlap,record
def reference():
    # There are no real folds on the full 100 turns for either selected policy.
    out={}
    for label in ('pi','eligible','cautious','cli'):
        p=chosen[label]; arm='cli' if p[0]==7 else 'pi'
        items=[q for row in data['long'][arm]['rows']for q in row['events']]
        direct=list(map(sum,zip(*items)))+[len(items),sum(r['tools']for r in data['long'][arm]['rows']),0,max(f+c for f,c,o in items),sum(items[-1][:2])]
        result=stepwise(data,environment(exact(data)),p)
        assert direct==result[:8]
        out[label]=dict(zip(fields[:8],direct))
    return out
def hidden():
    p=chosen['eligible']
    w=environment(dict(seq=[0]+[1]*31,reset=[0]*32,refs=[[0,0,0,1]]*32,scale=4,ppm=0,name='hidden'))
    a,_,ta=run(w,p,trace=True)
    assert a==stepwise(data,w,p)
    w['reset'][27]=1
    b,_,tb=run(w,p,trace=True)
    assert b==stepwise(data,w,p)
    c,_,tc=run(w,p,False,True)
    assert ta[:31]==tb[:31] and ta[31]!=tb[31]
    assert c==a and ta==tc
    return dict(shared_prefix_0_to_30=True,fields='block fold cumulative_fresh cumulative_read cumulative_cold end charge'.split(),
                reset_absent=ta[26:],reset_27=tb[26:],first_different_block=31,extra_fresh=b[0]-a[0])
def overflow():
    p=chosen['cautious']
    w=environment(dict(seq=[0]+[1]*999,reset=[0]*1000,refs=[[0,0,0,1]]+[[j-1,0,j,1]for j in range(1,1000)],scale=4,ppm=0,name='cap'),price=740,unit=24,header=14)
    a,_,ta=run(w,p,trace=True)
    assert a==stepwise(data,w,p)
    w['missing_id'][912]=1
    b,_,tb=run(w,p,trace=True)
    assert b==stepwise(data,w,p)
    assert a[6]<=272000<b[6]
    cutoff=max(row[0]for row in tb[:913]if row[1])
    return dict(no_missing_peak=a[6],missing_peak=b[6],limit=272000,excess=b[6]-272000,
                start_block_of_last_fold=cutoff,query_block=912,turn=9130,
                before_add=ta[912][5],fallback_add=tb[912][6],archive_entries=cutoff*4)
def observed():
    out={};p=chosen["eligible"]
    for name in ('drift-observed_mix-10000','drift-irregular-10000','drift-opaque-10000','test-steady-1000'):
        phase,setup,turns=name.split('-')
        settings=summ['sets'][name]
        ws=pack(data,phase,setup,int(turns)//10,settings['n'],settings['seed'])
        assert digest(ws)==settings['hash']
        baseline=raw['tapes'][name][raw['mapping']['pi']]
        original=raw['tapes'][name][raw['mapping']['eligible']]
        alternative=[];collisions=0; affected=0; diff=0
        for i,w in enumerate(ws):
            first,overlap,_=run(w,p)
            assert first==original[i],(name,i,first,original[i])
            collisions+=overlap;affected+=int(overlap>0)
            changed=run(w,p,False)[0] if overlap else first
            diff+=int(first!=changed);alternative.append(changed)
        out[name]=dict(checked=len(ws),overlap=collisions,with_overlap=affected,different=diff,
                       given_reset_flag=compare(original,baseline),
                       inferred_from_cache_only=compare(alternative,baseline))
    return out
if __name__=='__main__':
    result=dict(check=validate(),actual100=reference(),hidden_reset=hidden(),cap=overflow(),observation=observed())
    (HERE/'report.json').write_text(json.dumps(result,indent=2,ensure_ascii=False)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k!='check'},indent=2,ensure_ascii=False))
    print({k:v for k,v in result['check'].items() if k!='weighted_costs'})
