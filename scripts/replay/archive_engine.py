"""Archive replay, paired with an independent per-request, explicit state reference."""
import ctypes as C,sys,subprocess,shutil,tempfile
from array import array
from functools import lru_cache
from pathlib import Path
from engine import vec,ptr,Serial
from scenario import ARMS,worlds,exact,BASE
import packs,random,json,math
HERE=Path(__file__).resolve().parent
FIELDS='fresh read output requests tools folds peak end mem cold lookups injected fallback extra overhead older responsive'.split()
def environment(w,unknown=0,price=371,unit=12,header=5,fee=0,seed=77):
    n=len(w['seq'])
    r=random.Random(str(seed)+w['name'])
    ambiguities=[0]+[int(r.random()<unknown) for _ in range(n-1)]
    return {**w,'missing_id':ambiguities,'rates':[w['ppm'],price,unit,header,fee]}
def vector(worldset):
    n=len(worldset[0]['seq'])
    if not(2<=n<=10000 and 1<=len(worldset)<=256):raise ValueError('length')
    tasks=[]
    for w in worldset:
        if not all(len(w[k])==n for k in ('seq','refs','reset','missing_id')):raise ValueError('not aligned')
        if len(w['rates'])!=5 or any(not isinstance(v,int) or not 0<=v<=cap for v,cap in zip(w['rates'],(1_000_000,4000,1024,2000,1000000))):raise ValueError('rates')
        for i,(r,(x,u,y,v),m) in enumerate(zip(w['reset'],w['refs'],w['missing_id'])):
            if not (r in (0,1) and m in (0,1) and 0<=x<=i and 0<=y<=i and 0<=u<=3 and 0<=v<=3):raise ValueError('future ref or flags')
            tasks.extend((r,x,u,y,v,m))
    return vec([w['rates'] for w in worldset]),array('i',tasks)
@lru_cache(maxsize=1)
def compile_ref():
    with tempfile.TemporaryDirectory() as t:
        so=Path(t)/'archive.so'
        subprocess.run([shutil.which('g++')or shutil.which('clang++'),'-std=c++17','-O3','-fPIC','-dynamiclib' if sys.platform=='darwin' else '-shared','-x','c++',str(HERE/'archive.cu'),'-o',str(so)],check=True)
        dll=C.CDLL(str(so));dll.archive_cpu.argtypes=[C.c_void_p]*5+[C.c_int]*3+[C.c_void_p];dll.archive_cpu.restype=None
        return dll
def checkpol(pol):
    if not pol:raise ValueError('empty')
    for p in pol:
        a,h,l,t,v=p
        if not(all(type(v)==int for v in p) and 0<=a<8 and 1000<=l<=h<=270000 and 0<=t<=10000 and v in range(4)):raise ValueError('policy')
class Archive:
    def __init__(self,data,worldset,gpu=True):
        self.s=len(worldset);self.n=len(worldset[0]['seq']);self.gpu=gpu
        meta,task=vector(worldset)
        if gpu:
            import cupy as cp,numpy as np
            self.np=np;self.cp=cp
            self.name=cp.cuda.runtime.getDeviceProperties(0)['name'].decode()
            if 'T4' not in self.name:raise ValueError('requires requested T4')
            self.kernel=cp.RawKernel((HERE/'archive.cu').read_text(),'archive',options=('-std=c++17',))
            starts,tapes=packs.build(data,ARMS[:8],worldset,self.n)
            self.inputs=tuple(cp.asarray(x) for x in (starts,tapes,np.frombuffer(meta,dtype=np.int32),np.frombuffer(task,dtype=np.int32)))
        else:
            starts,tapes=packs.build_lists(data,ARMS[:8],worldset,self.n)
            self.inputs=(vec(starts),vec(tapes),meta,task)
            self.dll=compile_ref()
    def run(self,policies):
        checkpol(policies)
        length=len(policies)*self.s
        if length>600000:raise ValueError('chunk')
        if self.gpu:
            cp,np=self.cp,self.np
            opts=cp.asarray(policies,dtype=cp.int32)
            out=cp.empty((len(policies),self.s,len(FIELDS)),dtype=cp.int64)
            self.kernel(((length+127)//128,),(128,),(opts,*self.inputs,np.int32(len(policies)),np.int32(self.s),np.int32(self.n),out))
            return out.get()
        p=vec(policies); out=array('q',[0])*(length*len(FIELDS))
        self.dll.archive_cpu(ptr(p),*[ptr(t)for t in self.inputs],len(policies),self.s,self.n,ptr(out))
        return [[list(out[(i*self.s+j)*17:(i*self.s+j+1)*17])for j in range(self.s)]for i in range(len(policies))]
def stepwise(data,w,p):
    """No aggregate arrays. Every visible card has (time,kind). Missing IDs trigger full recovery."""
    a,h,l,tail,method=p
    rows=data['long'][ARMS[a]]['rows']
    ppm,rate,item,header,fee=w['rates']
    tokens=lambda n:math.ceil(n*rate/40)
    previous=base=sum(rows[0]['events'][0][:2])
    periods=[]
    for i in range(10):
        part=[]
        for row in rows[10*i:10*i+10]:
            for f,c,o in row['events']:
                part.append((f,c,o,f+c-previous));previous=f+c
        periods.append(part)
    m={key:0 for key in FIELDS};ctx=base;active=set();archive=set();raw=[];resets=0;read=0
    for j,source in enumerate(w['seq']):
        lower=bool(resets and resets*100>=j)
        fold=bool(j>tail and ctx>=(l if lower else h))
        if fold:
            m['folds']+=1;m['overhead']+=fee;m['responsive']+=int(lower and l<h)
            first=j-tail
            active={pair for pair in archive if pair[0]>=first}
            saved=archive-active
            if method==0:
                active=archive.copy()
                payload=tokens(len(saved))
                m['mem']+=payload
            else:payload=0
            ctx=base+sum(raw[first:])+payload
        resets+=w['reset'][j]
        off=fold or w['reset'][j]
        start=ctx;add=0
        records={(j,t)for t in range(4)}
        archive.update(records);active.update(records)
        ids=w['refs'][j]
        requested={(ids[0],ids[1]),(ids[2],ids[3]),(j,0)}
        if m['folds'] and any(t<first for t,k in requested):m['older']+=1
        if archive-active:
            if w['missing_id'][j]:
                add=header+tokens(len(archive-active))
                active=archive.copy()
                m['fallback']+=1
            else:
                missing=requested-active
                if method==3 or missing:
                    emit=missing if method==1 else requested
                    m['lookups']+=1;m['injected']+=len(emit)
                    add=header+item*len(emit)
                    assert requested.issubset(active|emit)
        else:assert requested<=active
        m['extra']+=add
        for k,(f,c,o,gain) in enumerate(periods[source]):
            if j:
                c=0 if off or ctx<1027 else ctx-3
                ctx+=gain*w['scale']+add*int(k+1==len(periods[source]))
                f=ctx-c;read+=c
            else:ctx=f+c
            off=False
            m['fresh']+=f;m['read']+=c;m['output']+=o;m['requests']+=1;m['cold']+=int(c==0)
            m['peak']=max(ctx,m['peak'])
        raw.append(ctx-start-add)
        m['tools']+=sum(row['tools']for row in rows[source*10:source*10+10])
    moved=read*ppm//1000000;m['fresh']+=moved;m['read']-=moved;m['end']=ctx
    return [m[k]for k in FIELDS]
def tests(data,gpu=False):
    rng=random.Random(31755)
    scenarios=[environment(x,t,unit=16,header=9,fee=150,seed=55)for t,x in zip((0,.25,1,.5,0,0,.12,.02),worlds(data,32,'drift',8,16001))]
    scenarios+=[environment({**s,'reset':[0,1]*16})for s in worlds(data,32,'diagnostic',4,17)]
    policies=[(i,240000,240000,2,0) for i in range(8)]
    policies+=[(rng.randrange(8),rng.choice([3000,16000,40000]),1000,rng.choice([0,1,2,10,100]),i%4)for i in range(48)]
    ref=Archive(data,scenarios,False).run(policies)
    for i,p in enumerate(policies):
        for j,w in enumerate(scenarios):
            expected=stepwise(data,w,p)
            if ref[i][j]!=expected:raise AssertionError((i,j,p,ref[i][j],expected))
    if gpu:
        if Archive(data,scenarios,True).run(policies).tolist()!=ref:raise AssertionError('T4 disagreement')
    classic=[environment(x)for x in worlds(data,64,'drift',4)]
    oldpol=[(a,lim,t,*BASE[3:])for a,lim,t in [(k,8000+2000*k,2)for k in range(8)]]
    newpol=[(p[0],p[1],p[1],p[2],0)for p in oldpol]
    legacy=Serial(data,classic).run(oldpol)
    modern=Archive(data,classic,False).run(newpol)
    assert [[r[:6]+r[8:]for r in group]for group in legacy]==[[r[:10]for r in group]for group in modern]
    return dict(worlds=len(scenarios),policies=len(policies),checks=len(scenarios)*len(policies)*len(FIELDS),vs_first=4*len(newpol)*10,with_gpu=gpu)
if __name__=='__main__':print(tests(json.loads((HERE/'numeric.json').read_bytes()),'--gpu' in sys.argv))
