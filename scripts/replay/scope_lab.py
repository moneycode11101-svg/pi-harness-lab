"""Tiny offline regression for versioned lookup. No user credentials, API, real account or filesystem paths."""
from dataclasses import dataclass
from collections import Counter
from pathlib import Path
from hashlib import sha256
import json
# Each field is an opaque token supplied by a caller, not a string path or secret.
NAMES=('profile','login_epoch','project','tab','version','phase','invalidate')
FULL=(1<<len(NAMES))-1
ROOT=Path(__file__).resolve().parent
def features(bits):return [k for idx,k in enumerate(NAMES)if bits&(1<<idx)]
def slab(p,n):
    return tuple(x for idx,x in enumerate(p) if n&(1<<idx))
@dataclass(frozen=True)
class Put:
    point:tuple
    source:object
@dataclass(frozen=True)
class Query:
    point:tuple
    want:object
def suite(data,start,stop,shift=False):
    # Each trace version has two phases. Reuse the recorded success of the original
    # lookup and revision as availability. All values are synthetic provenance labels.
    records=[]
    for tag in range(start,stop):
        for num,arm in enumerate(data):
            a=(0,0,0,0,tag,0)
            for phase in range(2):
                p=(*a[:5],phase)
                ok=data[arm]['rows'][tag*10+(1 if not phase else 3)]['value']
                old=(*p,'old',num)
                good=(*p,'new',num) if ok else None
                # A failed refresh must mark the requested record unavailable.
                writes=[Put(p,old),Put(p,good)]
                if shift:writes=[Put(p,old),Put(p,old),Put(p,good)]
                records.append(('failed' if not ok else 'updated',writes+[Query(p,good)]))
                for i,d in enumerate(NAMES[:-1]):
                    # The second value changes one component only.
                    other=list(p);other[i]=(1-p[i]) if i!=4 else (tag+1+int(shift))
                    other=tuple(other)
                    wrong=(*other,'other',num)
                    w=[Put(p,good),Put(other,wrong)]
                    if shift:w=[Put(other,wrong),Put(p,good)]
                    records.append((d,w+[Query(p,good),Query(other,wrong)]))
                if shift:
                    sibling=(1,1,1,1,tag+2,1-phase)
                    records.append(('unknown',[Put(sibling,(*sibling,'unknown',num)),Query(p,None)]))
                    records.append(('empty',[Query(p,None)]))
    return records
def judge(records,mask,abstain=False):
    counts=Counter();groups=Counter()
    for kind,events in records:
        mem={}
        for ev in events:
            k=slab(ev.point,mask)
            if isinstance(ev,Put):
                if ev.source is not None:mem[k]=ev.source
                elif mask&64:mem.pop(k,None)
                continue
            actual=None if abstain else mem.get(k)
            counts['queries']+=1
            counts['available' if ev.want is not None else 'unavailable']+=1
            if actual==ev.want:
                counts['correct' if actual is not None else 'withheld']+=1;continue
            groups[kind]+=1
            if actual is None:counts['missed']+=1
            elif tuple(actual[:4])!=ev.point[:4]:counts['foreign']+=1
            elif ev.want is None:counts['false_answer']+=1
            else:counts['wrong_revision']+=1
    r={k:counts[k] for k in ('queries','available','unavailable','correct','withheld','missed','foreign','false_answer','wrong_revision')}
    r['errors']=sum(groups.values())
    assert r['correct']+r['withheld']+r['errors']==r['queries']
    r['failed_groups']=dict(groups)
    return r
def train(records):
    history=[]
    def ordering(test,mask):
        return (test['foreign'],test['false_answer'],test['wrong_revision'],test['missed'],mask.bit_count(),mask)
    n=0
    cache={}
    while True:
        options=[n]+[n|(1<<i) for i in range(len(NAMES)) if not n&(1<<i)]
        for b in options:
            if b not in cache:cache[b]=judge(records,b)
        history.append({'mask':n,'active':features(n),'score':cache[n]})
        k=min(options,key=lambda i:ordering(cache[i],i))
        if k==n:break
        n=k
    return dict(mask=n,rule=features(n),trace=history,candidates=len(cache))
def source():
    data=json.loads((ROOT/'numeric.json').read_bytes())['long']
    arms={a:r for a,r in data.items()if all(v['events']for v in r['rows'])}
    assert len(arms)==9
    return arms
def main():
    db=source()
    fit=suite(db,0,8)
    record=train(fit)
    mask=record['mask']
    lock=sha256(json.dumps(record,sort_keys=True).encode()).hexdigest()
    # Hold the rule fixed for later and shifted queries. No revisions based on either output.
    hold=suite(db,8,10)
    shift=suite(db,8,10,True)
    result=dict(lock=lock,search=record)
    for label,tr in [('fit',fit),('test',hold),('shift',shift)]:
        result[label]={'global':judge(tr,0),'version':judge(tr,48),'namespaced':judge(tr,63),
                       'decline_all':judge(tr,mask,True),'selected':judge(tr,mask)}
        assert result[label]['selected']['errors']==0
    result['negative']={name:judge(fit,mask&~(1<<i))['errors']for i,name in enumerate(NAMES)}
    assert mask==FULL and all(result['negative'].values())
    return result
if __name__=='__main__':
    z=main()
    print('masks',z['search']['candidates'],'chosen',z['search']['rule'],z['negative'])
    for key in ('fit','test','shift'):
        print(key,[(k,v['errors'],v['queries'])for k,v in z[key].items()])
    (ROOT/'scope.json').write_text(json.dumps(z,indent=2)+'\n')
