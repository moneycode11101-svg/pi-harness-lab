"""Challenge the selected scope key with multiple elements per version and late completions.
Each 'serial' is assigned when the request begins, before any answers are observed.
There are no real accounts, files or model calls in this test.
"""
from itertools import permutations
from collections import Counter
import json
from scope_lab import source,main as scope_fit,ROOT
def route(events,queries,by_slot,by_serial):
    store={}
    for key,slot,serial,result in events:
        index=(key,slot)if by_slot else key
        if by_serial and index in store and store[index][0]>serial:continue
        # A failed latest request is an explicit absence. Store its serial too.
        store[index]=(serial,result)
    return [store.get((key,slot)if by_slot else key,(0,None))[1]for key,slot in queries]
def challenge(start,end,mode):
    docs=source()
    for i in range(start,end):
        for a in docs.values():
            key=(0,0,0,0,i,0)
            ok=a['rows'][10*i+1]['value']
            x1=(key,1,1,'1A')
            x2=(key,1,2,'1B'if ok else None)
            y1=(key,2,1,'2A')
            if mode=='training':
                yield [x1,y1],[(key,1),(key,2)],['1A','2A']
                yield [x2,x1],[(key,1)],[x2[3]]
            elif mode=='combine':
                # All six arrival orders, including simultaneous exposure to both failures.
                for z in permutations((x1,x2,y1)):
                    yield z,[(key,1),(key,2),(key,3)],[x2[3],'2A',None]
            elif mode=='fresh':
                # Different structure. Independent in-flight updates to both elements,
                # failed latest write, duplicate delivery and another tab with the same slot.
                k2=(0,0,0,1,i,0)
                y2=(key,2,2,None)
                other=(k2,1,1,'tab-B')
                for z in [(x2,y2,other,x1,x1,y1),(other,x2,y1,x1,y2,y1),(y2,x1,other,y1,x2,x1)]:
                    yield z,[(key,1),(key,2),(k2,1),(k2,2)],[x2[3],None,'tab-B',None]
            else:raise ValueError(mode)
def grade(cases,state):
    c=Counter()
    for events,q,answers in cases:
        found=route(events,q,*state)
        assert len(found)==len(answers)
        for actual,truth in zip(found,answers):
            c['queries']+=1
            if actual==truth:
                c['withheld' if actual is None else 'delivered']+=1
            else:
                c['wrong']+=1
                c['false_answer'if truth is None else 'miss' if actual is None else 'misattributed']+=1
    return {k:c[k] for k in ('queries','delivered','withheld','wrong','false_answer','miss','misattributed')}
OPTIONS={'previous':(0,0),'slot':(1,0),'sequence':(0,1),'both':(1,1)}
def main():
    first=scope_fit()
    assert first['search']['mask']==127
    records={}
    for label,cut in [('training',(0,8)),('combine',(8,10)),('fresh',(8,10))]:
        cases=list(challenge(*cut,label))
        records[label]={k:grade(cases,v)for k,v in OPTIONS.items()}
        if label=='training':
            selected=min(OPTIONS,key=lambda m:(records[label][m]['wrong'],sum(OPTIONS[m]),m))
    assert selected=='both'
    assert all(rows[selected]['wrong']==0 for rows in records.values())
    return {'scope_lock':first['lock'],'selected':selected,'groups':records}
if __name__=='__main__':
    z=main()
    for g,modes in z['groups'].items():print(g,[(k,t['wrong'],t['queries']) for k,t in modes.items()])
    (ROOT/'ordering.json').write_text(json.dumps(z,indent=2)+'\n')
