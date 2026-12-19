"""Paired outcome calibration followed by an exact integer sensitivity grid.

Task positions come only from the prior contract. No response content is required.
These are independent short, cold-start sessions. They are not a long dialogue.
"""
from argparse import ArgumentParser
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
from statistics import fmean

HERE=Path(__file__).resolve().parent
ARMS=('base','check','defer','both')
TASKS=('calc','revision','missing')
LOSSES=(0,1,10,50,100)
SCALE=200*10*100
def net(row):
    return sum(e['fresh']+e['out'] for e in row['events'])

def cache(row):
    return sum(e['cache'] for e in row['events'])

def qualified(row):
    return bool(row['strict'] and row['value'] and row['format'] and row['evidence']!=0)

def parse(data):
    table={}
    for r in data['rows']:
        key=(r['task'],r['arm'])
        if key in table or not r['events']:
            raise ValueError('not a complete, unique comparison')
        table[key]=r
        for i,e in enumerate(r['events'],1):
            if e['call']!=i or not (0<=e['out']<=e['maxOutput'] and
                    0<=e['fresh'] and 0<=e['cache'] and e['fresh']+e['cache']<=e['inputReserve']):
                raise ValueError('meter')
    if set(table)!=set(product(range(3),range(4))):
        raise ValueError('missing matched session')
    if sum(map(net,table.values()))!=data['totals']['net'] or data['totals']['net']>25000:
        raise ValueError('session budget')
    if sum(map(cache,table.values()))!=data['totals']['cache'] or data['totals']['unknown']:
        raise ValueError('unknown usage')
    return [[table[t,a] for a in range(4)] for t in range(3)]

def calibrate(cells):
    """Forward diagnostic: only earlier real slates with the same declared file need.
    This choice of residual model was made after inspecting results, not preregistered.
    """
    memory={False:[],True:[]}
    logs=[]
    for i,slate in enumerate(cells):
        group=i>0
        prior=[r['prior']['net'] for r in slate]
        bank=memory[group]
        pred=[v+(round(fmean(b[a] for b in bank)) if bank else 0) for a,v in enumerate(prior)]
        # Freeze the nominal choices before releasing this slate to the update step.
        frozen={'task':TASKS[i],'previous_sets':len(bank),'original':prior,'adjusted':pred,
                'choice_before':ARMS[prior.index(min(prior))],'choice_after':ARMS[pred.index(min(pred))]}
        digest=sha256(json.dumps(frozen,sort_keys=True).encode()).hexdigest()
        actual=[net(r) for r in slate]
        valid=[a for a,r in enumerate(slate) if qualified(r)]
        if not valid:
            raise ValueError('no qualifying arm')
        winner=min(valid,key=actual.__getitem__)
        bank.append([v-x for v,x in zip(actual,prior)])
        logs.append(dict(**frozen,decision=digest,actual=actual,best=ARMS[winner],
            signed_errors=bank[-1],errors_after=[v-x for v,x in zip(actual,pred)]))
    return dict(steps=logs,
        before_mae=fmean(abs(e) for row in logs for e in row['signed_errors']),
        after_mae=fmean(abs(e) for row in logs for e in row['errors_after']),
        before_hits=sum(r['choice_before']==r['best'] for r in logs),
        after_hits=sum(r['choice_after']==r['best'] for r in logs))

def paired(cells):
    def compare(assignment):
        rows=[cells[i][a] for i,a in enumerate(assignment)]
        events=[e for r in rows for e in r['events']]
        tools=[t for r in rows for t in r['tools']]
        fresh=sum(e['fresh'] for e in events)
        read=sum(e['cache'] for e in events)
        out=sum(e['out'] for e in events)
        first=sum(e['fresh']+e['out'] for e in events if e['call']==1)
        return dict(arms=[ARMS[a] for a in assignment],qualified=sum(map(qualified,rows)),
          net=fresh+out,initial=first,follow=fresh+out-first,fresh=fresh,cache=read,
          output=out,gross=fresh+out+read,hit_ratio=read/(read+fresh),calls=len(events),
          tools=len(tools),load_calls=sum(t['id']==0 for t in tools),
          expected_missing=sum(t['expectedAbsent'] for t in tools),ms=sum(r['ms'] for r in rows))
    results={name:compare([i]*3) for i,name in enumerate(ARMS)}
    results['given_file_hint']=compare([2,0,0])
    results['without_hint']=compare([2,2,2])
    return results

def deltas(cells):
    if not all(qualified(row) for task in cells for row in task):
        raise ValueError('cost-only grid blocked by quality regression')
    return [(net(s[2])-net(s[0]),cache(s[2])-cache(s[0])) for s in cells]

def scalar(ds,p,q,fp,fn,loss):
    weights=(2*(100-p),p*q,p*(2-q))
    late=[w*(n*100+c*loss) for w,(n,c) in zip(weights,ds)]
    fixed=sum(late)*10
    gated=late[0]*(10-fp)+(late[1]+late[2])*fn
    return fixed,gated,gated-min(fixed,0)

def grid(ds,gpu=False):
    # All arithmetic in 1/200000ths of one new+output token, no stochastic trials.
    import array
    triples=product(range(101),range(3),range(11),range(11),LOSSES)
    cpu=array.array('q')
    for params in triples:
        cpu.extend(scalar(ds,*params))
    if gpu:
        import cupy as cp
        ns=cp.arange(len(cpu)//3,dtype=cp.int64)
        loss=cp.asarray(LOSSES,dtype=cp.int64)[ns%len(LOSSES)]; ns//=len(LOSSES)
        fn=ns%11; ns//=11
        fp=ns%11; ns//=11
        q=ns%3; p=ns//3
        diff=[t*100+c*loss for t,c in ds]
        plain=2*(100-p)*diff[0]
        files=p*(q*diff[1]+(2-q)*diff[2])
        fixed=10*(plain+files)
        routed=(10-fp)*plain+fn*files
        arr=cp.stack([fixed,routed,routed-cp.minimum(fixed,0)],axis=1)
        if arr.get().tobytes()!=cpu.tobytes():
            raise ValueError('device mismatch')
    scores=cpu[2::3]
    return dict(conditions=len(scores),cpu_gpu_checked=len(cpu) if gpu else 0,
        sha256=sha256(cpu.tobytes()).hexdigest(),wins=sum(i<0 for i in scores),
        ties=scores.count(0),losses=sum(i>0 for i in scores),
        min_extra=min(scores)/SCALE,max_extra=max(scores)/SCALE)

def evaluate(input_data,gpu=False):
    cells=parse(input_data)
    ds=deltas(cells)
    breakdown=[]
    for loss in LOSSES:
        delta=[v+c*loss/100 for v,c in ds]
        # For this sample only, the two observed file tasks are equally weighted.
        file_delta=fmean(delta[1:])
        cut=None if file_delta==delta[0] else -delta[0]/(file_delta-delta[0])
        if cut is not None and not 0<=cut<=1:
            cut=None
        breakdown.append(dict(reprocess_percent=loss,late_minus_early=delta,file_fraction_break_even=cut))
    return dict(protocol='feedback-1',unit='independent short sessions, conditional reweighting',
        input_digest=sha256(json.dumps(input_data,sort_keys=True).encode()).hexdigest(),
        notes='Diagnostic after the trial. Hints are hypothetical. Repeated grid rows are not new answers.',
        paired=paired(cells),calibration=calibrate(cells),
        sensitivity=breakdown,grid=grid(ds,gpu))

if __name__=='__main__':
    ap=ArgumentParser()
    ap.add_argument('--input',type=Path,default=HERE/'results/feedback_input.json')
    ap.add_argument('--out',type=Path)
    ap.add_argument('--gpu',action='store_true')
    args=ap.parse_args()
    d=evaluate(json.loads(args.input.read_bytes()),args.gpu)
    if args.out:
        with args.out.open('x') as f:
            json.dump(d,f,sort_keys=True,indent=2,allow_nan=False)
            f.write(chr(10))
    print(d['grid'],d['calibration']['after_hits'])
