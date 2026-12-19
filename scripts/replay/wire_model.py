"""Memory transport sensitivity only. The model's choice of output is kept fixed."""
from pathlib import Path
import hashlib,json,random,statistics
from functools import lru_cache
from itertools import product
BASE=Path(__file__).resolve().parent
def sha(name):return hashlib.sha256((BASE/name).read_bytes()).hexdigest()
def read(name):return json.loads((BASE/name).read_bytes())
LOADS=('single','two','multi','long','short2','short8','mixed')
NAMES=('tag','pack','gate')
PPM=(0,100,1000,10000)
LENGTH=(1000,10000)
EVERY=(10,50,100)
CAP=(120000,240000)
TRIALS=32
def inputs():
    counts=read('wire_calibration.json')
    assert counts['source']==sha('numeric.json')and counts['extra']==2
    rows=read('numeric.json')['long']['pi']['rows']
    assert len(rows)==100 and len(rows[0]['events'])==1
    start=rows[0]['events'][0][0]
    tail=0
    series=[]
    for t,r in enumerate(rows):
        chunk=[]
        for fresh,cached,out in r['events']:
            assert cached==max(tail-3,0)
            g=fresh+cached-tail if t else 0
            chunk.append((g,out));tail=fresh+cached
        assert min(z[0]for z in chunk)>=0
        series.append(chunk)
    data=(start,series,counts['costs'])
    expected=[sum(e[j]for r in rows for e in r['events'])for j in range(3)]
    assert replay(data,100,1000,240000,'single',0,'tag')[:3]==expected==[11353,893842,1998]
    return data
@lru_cache(None)
def series_for(seed):
    gen=random.Random(210789+seed*1009)
    blocks=list(range(10))+[gen.randrange(1,10)for _ in range(990)]
    loads=[gen.randrange(1<<29)for _ in range(1000)]
    return blocks,loads
def cost_pair(costs,kind,r):
    name=kind
    if kind=='mixed':
        name='single'if r%2 else'two'
        r//=2
    return costs[name][r%len(costs[name])]
def replay(data,length,period,cap,kind,seed,mode):
    """Explicit event interpreter, independent of the aggregated device formula."""
    start,source,costs=data
    prefix=start+{'tag':0,'pack':2,'gate':32}[mode]
    blocks,draws=series_for(seed)
    fresh=cache=output=cuts=peak=0
    history=[];tail=prefix
    visited=0
    for t in range(length):
        j=10*blocks[t//10]+t%10
        add=0
        if (t+1)%period==0:
            a,b=cost_pair(costs,kind,draws[visited]);visited+=1
            add=a if mode=='tag'else b if mode=='pack'else min(a,b)
        chunk=source[j]
        change=add+sum(p[0]for p in chunk)
        reset=tail+change>cap
        if reset:
            tail=prefix+sum(history[-10:])
            cuts+=1
        for i,(inc,o)in enumerate(chunk):
            active=0 if (reset or t==0)and i==0 else tail-3
            tail+=inc+(add if i==0 else 0)
            fresh+=tail-active;cache+=active;output+=o
        peak=max(peak,tail)
        assert tail<=cap
        history.append(change)
    assert visited==length//period
    return [fresh,cache,output,cuts,peak]
def experiments():
    return list(product(LENGTH,EVERY,CAP,LOADS))
def tag(condition):return '-'.join(map(str,condition))
def report(raw):
    allresults={}
    for key,paths in raw.items():
        assert len(paths)==TRIALS
        def money(e):return e[0]+e[2]
        assert all(len(row)==3 and row[0][2]==row[1][2]==row[2][2]for row in paths)
        cap=int(key.split('-')[2])
        assert all(0<z[4]<=cap and z[3]>=0 and min(z[:3])>=0 for row in paths for z in row)
        details={}
        for j,name in enumerate(NAMES):
            values=[path[j]for path in paths]
            z=dict(net=sum(map(money,values)),cache=sum(v[1]for v in values),folds=sum(v[3]for v in values),max=max(v[4]for v in values))
            if j:
                for ppm in PPM:
                    deltas=[money(path[0])-money(path[j])-path[j][1]*ppm//1000000 for path in paths]
                    rate=[100*d/money(path[0])for d,path in zip(deltas,paths)]
                    z[str(ppm)]=dict(median=statistics.median(rate),min=min(rate),max=max(rate),wins=sum(d>0 for d in deltas),losses=sum(d<0 for d in deltas),total=sum(deltas))
                z['break_even']=100*z['0']['total']/z['cache']
            details[name]=z
        allresults[key]=details
    return allresults
