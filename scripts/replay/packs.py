"""Pack 10-turn traces for cost replay. Running this module only checks numeric.json."""
import json
from pathlib import Path
from itertools import accumulate
from operator import index

LIMIT=2**31-1

def _int(x):
    if isinstance(x,bool):
        raise ValueError('boolean is not a block number or scale')
    return index(x)

def _cases(scenarios,blocks):
    blocks=_int(blocks)
    if blocks<1:
        raise ValueError('blocks must include the first block')
    result=[]
    for case in scenarios:
        seq=tuple(map(_int,case['seq']))
        scale=_int(case['scale'])
        if len(seq)!=blocks or seq[0]!=0 or any(not 1<=i<=9 for i in seq[1:]):
            raise ValueError('seq must start with 0 and continue with blocks 1..9')
        if scale not in (1,2,4):
            raise ValueError('scale must be 1, 2 or 4')
        result.append((seq,scale))
    return result

def _source(data,arm):
    rows=data['long'][arm]['rows']
    if len(rows)!=100 or any(not r['events'] for r in rows):
        raise ValueError(f'{arm}: expected 100 nonempty turns')
    first=[e for r in rows[:10] for e in r['events']]
    inputs=[f+c for f,c,o in first]
    start=[inputs[0],inputs[-1],sum(e[0] for e in first),sum(e[1] for e in first),
           sum(e[2] for e in first),len(first),sum(r['tools'] for r in rows[:10]),
           max(inputs),sum(c==0 for f,c,o in first)]
    if min(start)<0 or max(start)>LIMIT or start[1]<=3:
        raise ValueError(f'{arm}: invalid start')
    previous=start[1]
    templates=[[0]*14]
    for b in range(1,10):
        offsets=[]
        out=tools=0
        origin=previous
        for t in range(b*10,b*10+10):
            row=rows[t]
            tools+=row['tools']
            for q,(fresh,cache,output) in enumerate(row['events'],1):
                current=fresh+cache
                if previous-cache!=3 or current<=previous:
                    raise ValueError(f'{arm} T{t+1} call {q}: previous-cache={previous-cache}, growth={current-previous}, expected 3 and positive growth')
                offsets.append(current-origin)
                previous=current
                out+=output
        if start[0]+offsets[7]<1027:
            raise AssertionError(f"{arm} block {b}: ninth request may be cold")
        templates.append([offsets[-1],sum(offsets),out,len(offsets),tools,0,*offsets[:8]])
    if any(not 0<=x<=LIMIT//4 for v in templates for x in v):
        raise OverflowError('template outside scaled int32 range')
    return start,templates

def build_lists(data,arms,scenarios,blocks):
    """Pure-Python reference. Each output row is an independent list."""
    cases=_cases(scenarios,blocks)
    starts=[]; events=[]
    for arm in arms:
        start,templates=_source(data,arm)
        starts.append(start)
        armrows=[]
        for seq,scale in cases:
            series=[]; running=0
            for b in seq:
                values=templates[b].copy()
                for k in (0,1,*range(6,14)):
                    values[k]*=scale
                running+=values[0]
                if running>LIMIT:raise OverflowError('cumulative growth exceeds int32')
                values[5]=running
                series.append(values)
            armrows.append(series)
        events.append(armrows)
    return starts,events

def build(data,arms,scenarios,blocks):
    """C-contiguous int32 arrays [arm,9] and [arm,scenario,block,14]."""
    import numpy as np
    arms=list(arms)
    cases=_cases(scenarios,blocks)
    seq=np.asarray([c[0] for c in cases],dtype=np.intp).reshape(len(cases),blocks)
    scale=np.asarray([c[1] for c in cases],dtype=np.int32).reshape(-1,1,1)
    starts=np.empty((len(arms),9),dtype=np.int32,order='C')
    events=np.empty((len(arms),len(cases),blocks,14),dtype=np.int32,order='C')
    for a,arm in enumerate(arms):
        start,templates=_source(data,arm)
        starts[a]=start
        dst=events[a]
        dst[:]=np.asarray(templates,dtype=np.int32)[seq]
        dst[:,:,:2]*=scale
        dst[:,:,6:]*=scale
        growth=np.cumsum(dst[:,:,0],axis=1,dtype=np.int64)
        if growth.size and growth.max()>LIMIT:
            raise OverflowError('cumulative growth exceeds int32')
        dst[:,:,5]=growth
    return starts,events

def _replay(start,series):
    result=list(start)
    assert series[0]==[0]*14
    for row in series[1:]:
        delta,relative,out,n,tools,growth,*prefix=row
        base=result[1]
        gross=n*base+relative
        net_input=delta+3*n
        result[1]+=delta
        result[2]+=net_input
        result[3]+=gross-net_input
        result[4]+=out
        result[5]+=n
        result[6]+=tools
        result[7]=max(result[7],result[1])
        assert start[1]+growth==result[1] and len(prefix)==8 and all(x<y for x,y in zip([0]+prefix,prefix)) and prefix[-1]<=delta
    return result

def _direct(rows,seq,scale):
    # Independent request-level oracle. For natural order, take source counts
    # verbatim. For remixed blocks use fresh-3 as a second derivation of growth.
    history=[tuple(e) for r in rows[:10] for e in r['events']]
    tools=sum(r['tools'] for r in rows[:10])
    natural=seq==list(range(len(seq))) and scale==1
    for b in seq[1:]:
        for r in rows[10*b:10*b+10]:
            tools+=r['tools']
            for f,c,o in r['events']:
                if not natural:
                    c=sum(history[-1][:2])-3
                    f=(f-3)*scale+3
                history.append((f,c,o))
    f,c,o=zip(*history)
    inputs=list(map(sum,zip(f,c)))
    return [inputs[0],inputs[-1],sum(f),sum(c),sum(o),len(history),tools,max(inputs),c.count(0)]

def check(data):
    arms=[k for k in data['long'] if k!='hand']
    assert len(arms)==9
    cases=[dict(seq=list(range(10)),scale=1),
           dict(seq=[0,9,1,1,4,3,7,2,8,5],scale=2),
           dict(seq=[0,7,8,9,4,5,5,5,1,2],scale=4)]
    starts,events=build_lists(data,arms,cases,10)
    calls=0
    prefixes=[]
    for a,arm in enumerate(arms):
        rows=data['long'][arm]['rows']
        for s,case in enumerate(cases):
            series=events[a][s]
            for stop in range(1,11):
                seq=case['seq'][:stop]
                assert _replay(starts[a],series[:stop])==_direct(rows,seq,case['scale']),(arm,s,stop)
                if stop>1:
                    b=seq[-1]
                    changes=[(f-3)*case['scale'] for r in rows[10*b:10*b+10] for f,c,o in r['events']]
                    offsets=list(accumulate(changes))
                    assert series[stop-1][6:]==offsets[:8]
                    assert series[stop-1][1]==sum(offsets)
                    if s==0:
                        calls+=len(offsets)
                        prefixes.append([starts[a][0]+v for v in offsets[:8]])
    print('below threshold after requests 1..8:',[sum(x<1027 for x in col) for col in zip(*prefixes)])
    assert all(p[7]>=1027 for p in prefixes)
    print('minimum inputs',list(map(min,zip(*prefixes))))
    if 'hand' in data['long']:
        try: _source(data,'hand')
        except ValueError as exc: assert 'nonempty turns' in str(exc) or 'T87' in str(exc)
        else: raise AssertionError('unexpectedly accepted nonconforming trace')
    try:
        ns,ne=build(data,arms,cases,10)
    except ModuleNotFoundError as exc:
        if exc.name!='numpy':raise
        print('numpy unavailable; checked list reference only')
    else:
        assert ns.shape==(9,9) and ne.shape==(9,3,10,14)
        assert all(t.flags.c_contiguous and str(t.dtype)=='int32' for t in (ns,ne))
        assert ns.tolist()==starts and ne.tolist()==events
        print('NumPy and list outputs agree')
    print(f'{len(arms)} arms, {calls} post-start requests, 270 prefixes x 9 metrics OK')

if __name__=='__main__':
    check(json.loads((Path(__file__).resolve().parent/'numeric.json').read_text()))
