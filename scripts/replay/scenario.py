"""Scenario construction uses public integer tapes only. No prompts or answers."""
from itertools import product
import random
ARMS=('pi','tools','book','both','tiny','path','agency','cli','lazy')
KINDS={'state':0,'lookup':1,'delta':2,'log':3}
BASE=(0,240000,2,0,65536,65536,65536,65536,371)
def raw_refs(data):
    refs=[]
    for j in range(10):
        b=data['refs'][10*j:10*(j+1)]
        assert [c['kind'] for c in b if c['card']]==list(KINDS)
        assert b[3]['sources']==[10*j+2] # local lookup, already in the same block
        required=b[9]['sources']
        assert len(required)==3 and required[-1]==10*j+1
        pair=[]
        for r in required[:2]:
            assert 0<r<=10*(j+1)
            pair.extend([(r-1)//10,KINDS[data['refs'][r-1]['kind']]])
        refs.append(pair)
    return refs

def exact(data):
    return {'seq':list(range(10)), 'reset':[0]*10,'scale':1,'ppm':0,
            'refs':raw_refs(data),'name':'measured'}

def scenario(data,blocks,id,part='fit',seed=178621):
    if part not in ('fit','test','drift','diagnostic'):raise ValueError(part)
    if not 2<=blocks<=10000:raise ValueError('2..10000 blocks')
    # Paired tapes across all arms. Hold back the last two blocks for evaluation.
    rng=random.Random(f'{seed}:{part}:{id}')
    seq=[0]; refs=[[0,0,0,1]]; reset=[0]; template=raw_refs(data)
    if part=='fit':
        scale=(1,1,2,4)[id%4]; period=(0,0,50,20)[(id//4)%4]
        ppm=(0,100,0,1000)[(id//4)%4]
    elif part=='test':
        scale=(1,1,2,4)[id%4];period=(0,0,50,20)[(id//4)%4]
        ppm=(0,100,0,1000)[(id//4)%4]
    elif part=='drift':
        scale=(1,2,2,4)[id%4]; period=(0,100,25,10)[(id//4)%4]
        ppm=(50,200,500,2000)[(id//4)%4]
    else:
        scale=(1,1,2,4)[id%4];period=0;ppm=0
    for j in range(1,blocks):
        if part=='fit':source=(j-1)%7+1 if id==0 else rng.randrange(1,8)
        elif part=='test':source=8+(j-1)%2 if id==0 else rng.randrange(8,10)
        else:source=rng.randrange(1,10)
        seq.append(source)
        reset.append(int(period>0 and j%period==0))
        ref=template[source]; pair=[]
        for k in (0,2):
            # In a repeat, preserve source age rather than copying the original absolute ID.
            target=max(0,j-(source-ref[k]));kind=ref[k+1]
            if part=='drift':
                # New synthetic demand for old evidence, including unseen record types.
                if rng.random()<0.22:kind=rng.randrange(4)
                if rng.random()<0.25:target=rng.randrange(0,j)
            elif part=='diagnostic':
                if id%4==1:target=0
                if id%4==2:target=rng.randrange(j)
                if id%4==3:kind=k//2+2
            pair.extend([target,kind])
        refs.append(pair)
    return {'seq':seq,'refs':refs,'reset':reset,'scale':scale,'ppm':ppm,
            'name':f'{part}-{id:03d}'}

def worlds(data,blocks,part='fit',n=16,seed=178621):
    return [scenario(data,blocks,i,part,seed) for i in range(n)]

def safe(row):
    return row[6]==0 and row[7]==0 and row[8]<=272000

def eligible(c):
    return len(c)==9 and 0<=c[0]<7 and 8000<=c[1]<=250000 and all(0<=v<=65536 for v in c[2:8]) and c[8] in (371,740)
