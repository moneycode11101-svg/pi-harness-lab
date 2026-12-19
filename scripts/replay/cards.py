"""One structured record per key. No learned retrieval, no access to future questions."""
from array import array
from pathlib import Path
from functools import lru_cache
import ctypes as ct,sys,subprocess,tempfile,json,shutil,random
from pages_search import tape
from pages import simulate as previous
from archive_engine import HERE,vec,ptr,packs,vector,ARMS
POL={'all':(0,0),'block':(4,0),'one':(1,0),'short':(1,4),'long':(1,10)}
FIELDS='fresh read output requests tools folds peak end preload cold loads rows fallback added overhead older above explicit_loads explicit_rows'.split()
SLOTS={1:[9],5:[1,3,5,7,9],10:list(range(10))}
def generate(d,kind,n,count,k,seed,unit=13):
    ws=tape(d,'drift',n,count,kind,seed)
    lengths=[len(r['events'])for r in d['long']['pi']['rows']]
    for z,w in enumerate(ws):
        rng=random.Random(f'v5-{seed}-{z}')
        w['rates'][1]=unit*40
        tasks=[]
        for j,b in enumerate(w['seq']):
            ref=w['refs'][j]
            group=[]
            for i in SLOTS[k]:
                if i==9:
                    left=4*ref[0]+ref[1];right=4*ref[2]+ref[3]
                elif j:
                    left=rng.randrange(4*j);right=rng.randrange(4*j)
                else:
                    left=right=0
                group.append([left,right,w['missing_id'][j],sum(lengths[b*10+i:b*10+10])])
            tasks.append(group)
        w['lookups']=tasks
    return ws
def validate_input(d,ws,pol):
    if not 0<len(ws)<=128 or not 0<len(pol)<=32:raise ValueError('size')
    n=len(ws[0]['seq']);k=len(ws[0]['lookups'][0])
    if not 2<=n<=1000 or k not in SLOTS:raise ValueError('shape')
    if any(len(p)!=2 or any(type(a)!=int for a in p) or p[0]not in (0,1,2,4)or not 0<=p[1]<=64 or p[0]==0 and p[1] for p in pol):raise ValueError('policy')
    vector(ws)
    costs=[];qs=[]
    lens=[len(r['events'])for r in d['long']['pi']['rows']]
    for w in ws:
        r=w['rates']
        if r[1]%40 or not 40<=r[1]<=960 or w['reset'][0] or w['missing_id'][0]:raise ValueError('rate or first block')
        if len(w['lookups'])!=n:raise ValueError('tapes')
        costs.append([r[0],r[1]//40,r[4]])
        for j,ask in enumerate(w['lookups']):
            if len(ask)!=k:raise ValueError('density')
            b=w['seq'][j]
            qs.append(w['reset'][j])
            for i,row in zip(SLOTS[k],ask):
                a,c,m,v=row
                suffix=sum(lens[b*10+i:b*10+10])
                if (any(type(f)!=int for f in row)or not 0<=min(a,c)<=max(a,c)<4*(j+1)
                        or m not in (0,1) or (j==0 and m) or v!=suffix):raise ValueError('bad reference')
                qs.extend(row)
    return n,k,costs,qs
@lru_cache(maxsize=1)
def compile_cpu():
    with tempfile.TemporaryDirectory() as td:
        dll=Path(td)/'reference.so'
        subprocess.run([shutil.which('g++')or shutil.which('clang++'),'-std=c++17','-O3','-fPIC','-dynamiclib'if sys.platform=='darwin'else'-shared','-x','c++',str(HERE/'cards.cu'),'-o',str(dll)],check=True)
        lib=ct.CDLL(str(dll))
        lib.cpu.argtypes=[ct.c_void_p]*5+[ct.c_int]*4+[ct.c_void_p]
        lib.cpu.restype=None
        return lib
def run(d,ws,pol,gpu=False):
    n,k,rates,qs=validate_input(d,ws,pol)
    s=len(ws);m=len(pol);t=len(FIELDS)
    st,ev=packs.build_lists(d,ARMS[:1],ws,n)
    if st[0][0]<1027:raise ValueError('calibration')
    if gpu:
        import cupy as cp,numpy as np
        if 'T4' not in cp.cuda.runtime.getDeviceProperties(0)['name'].decode():raise ValueError('GPU')
        args=tuple(cp.asarray(x,dtype=cp.int32)for x in (pol,st,ev,rates,qs))
        buf=cp.empty((m,s,t),cp.int64)
        kernel=cp.RawKernel((HERE/'cards.cu').read_text(),'cards',options=('-std=c++17',))
        kernel(((s*m+127)//128,),(128,),(*args,np.int32(m),np.int32(s),np.int32(n),np.int32(k),buf))
        results=buf.get()
        if results.min()<0:raise ValueError('invariant')
        return results
    args=tuple(vec(x)for x in (pol,st,ev,rates,qs))
    dest=array('q',[0])*(m*s*t)
    compile_cpu().cpu(*map(ptr,args),m,s,n,k,ptr(dest))
    if min(dest)<0:raise ValueError('invariant')
    return [[list(dest[(i*s+j)*t:(i*s+j+1)*t])for j in range(s)]for i in range(m)]
def oracle(d,w,p):
    rows=d['long']['pi']['rows']
    start=sum(rows[0]['events'][0][:2]);prev=start
    deltas=[]
    for row in rows:
        v=[]
        for f,c,o in row['events']:
            v.append((f,c,o,f+c-prev));prev=f+c
        deltas.append(v)
    ppm,rate,_,_,fee=w['rates'];rate//=40
    group,expense=p
    met=dict.fromkeys(FIELDS,0)
    shadow=start;cur=start;increments=[];cut=0;hidden=set();cache_first=0
    for j,b in enumerate(w['seq']):
        fold=j>2 and shadow>=240000
        if fold:
            met['folds']+=1;met['overhead']+=fee
            cur=start+sum(increments[-2:])
            cut=4*(j-2);hidden=set(range(cut))
            shadow=cur+cut*rate
            if not group:
                met['preload']+=cut*rate
                cur=shadow;hidden.clear()
        cold=fold or w['reset'][j]
        requests=dict(zip(SLOTS[len(w['lookups'][j])],w['lookups'][j]))
        total=0
        for i in range(10):
            idx=10*b+i;met['tools']+=rows[idx]['tools']
            if i in requests and j:
                a,c,unknown,_=requests[i]
                met['older']+=int(min(a,c)<cut)
                keep=set()
                if hidden and unknown:
                    keep=hidden.copy();met['fallback']+=1
                elif hidden:
                    for at in (a,c):
                        if at in hidden:keep.update(range(at//group*group,at//group*group+group))
                    if keep:met['explicit_loads']+=1;met['explicit_rows']+=len(keep)
                if keep:
                    hidden.difference_update(keep)
                    deliv=expense+rate*len(keep)
                    met['rows']+=len(keep);met['added']+=deliv;met['loads']+=1
                else:deliv=0
                assert a not in hidden and c not in hidden
            else:deliv=0
            for z,(f,c,o,gain)in enumerate(deltas[idx]):
                if j:
                    c=0 if cold else cur-3
                    raw=gain*w['scale'];total+=raw
                    cur+=raw+(deliv if z==0 else 0)
                    f=cur-c
                else:
                    cur=f+c;cache_first+=c;total+=gain
                met['requests']+=1;met['fresh']+=f;met['read']+=c;met['output']+=o
                met['cold']+=int(c==0);met['peak']=max(met['peak'],cur)
                cold=False
        shadow+=total;increments.append(total)
        met['above']+=int(cur>shadow)
    loss=(met['read']-cache_first)*ppm//1_000_000
    met['read']-=loss;met['fresh']+=loss;met['end']=cur
    return list(met.values())
def check(d,gpu=False):
    import copy
    count=compat=bounds=0
    pol=list(POL.values())
    for k in (1,5,10):
        ws=generate(d,'mixed',176,4,k,111009,13)
        ws[2]=generate(d,'remote',176,1,k,178941,24)[0]
        ws[2]['scale']=4
        ws[2]['rates'][0]=1200
        vals=run(d,ws,pol)
        if gpu:assert vals==run(d,ws,pol,True).tolist()
        for i,p in enumerate(pol):
            for j,w in enumerate(ws):
                gold=oracle(d,w,p)
                assert gold==vals[i][j],(k,p,j,gold,vals[i][j])
                count+=len(gold)
        if k==1:
            old=previous(d,ws,[(0,0,0,0,0),(1,0,0,0,0)],False)
            for a,b in zip(vals[:2],old):
                for x,y in zip(a,b):
                    for u in [0,1,2,3,4,5,6,7,8,9,10,12,13,14,15,16]:
                        assert x[u]==y[u],(u,x,y)
                        compat+=1
        for f in ('reset','missing_id','lookup','suffix'):
            bad=copy.deepcopy(ws[0])
            if f=='lookup':bad['lookups'][3][0][0]=16
            elif f=='suffix':bad['lookups'][3][0][3]=0
            else:bad[f][0]=1
            try:validate_input(d,[bad],pol)
            except ValueError:bounds+=1
            else:raise ValueError('accepted invalid '+f)
    return dict(three_way=count,compat=compat,rejected=bounds,gpu=gpu)
if __name__=='__main__':print(check(json.loads((HERE/'numeric.json').read_bytes()),'--gpu'in sys.argv))
