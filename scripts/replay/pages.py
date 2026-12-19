"""Aligned-cut schedule and exact numbered archive pages. No learned or semantic matching."""
import ctypes as C,sys,subprocess,shutil,tempfile,itertools,random,time,math,hashlib,json
from functools import lru_cache
from pathlib import Path
from array import array
from archive_engine import HERE,FIELDS,Archive,vec,ptr,vector,packs,ARMS
from controller_search import schedules
from archive_search import costs,abbreviate
from experiment import freeze
B=(0,0,0,0,0)
@lru_cache(maxsize=1)
def ref_lib():
    with tempfile.TemporaryDirectory()as folder:
        dst=Path(folder)/'pages.so'
        subprocess.run([shutil.which('g++')or shutil.which('clang++'),'-std=c++17','-O3','-fPIC','-dynamiclib'if sys.platform=='darwin'else'-shared','-x','c++',str(HERE/'pages.cu'),'-o',str(dst)],check=True)
        dll=C.CDLL(str(dst));dll.pages_cpu.argtypes=[C.c_void_p]*5+[C.c_int]*3+[C.c_void_p];dll.pages_cpu.restype=None
        return dll
def simulate(data,worldset,p,gpu=True):
    s=len(worldset);n=len(worldset[0]['seq'])
    if not 2<=n<=1000 or not 0<len(p)*s<600001:raise ValueError('range')
    if any(w['reset'][0] or w['missing_id'][0] or not 1<=w['rates'][1]<=1000 for w in worldset):raise ValueError('boundary')
    if any(any(type(x)!=int or x<0 for x in a)or a[0]>1000 or a[1]>500 or a[2]>100 or a[3]>100 or a[4]>1_000_000 for a in p):raise ValueError('policy')
    meta,q=vector(worldset)
    if gpu:
        import cupy as cp,numpy as np
        if 'T4' not in cp.cuda.runtime.getDeviceProperties(0)['name'].decode():raise ValueError('GPU')
        st,ev=packs.build(data,ARMS[:1],worldset,n)
        args=tuple(cp.asarray(x) for x in (np.array(p,dtype=np.int32),st,ev,np.frombuffer(meta,dtype=np.int32),np.frombuffer(q,dtype=np.int32)))
        out=cp.empty((len(p),s,17),cp.int64)
        kernel=cp.RawKernel((HERE/'pages.cu').read_text(),'pages',options=('-std=c++17',))
        kernel(((len(p)*s+127)//128,),(128,),(*args,np.int32(len(p)),np.int32(s),np.int32(n),out))
        raw=out.get()
        if (raw[:,:,0]<0).any():raise AssertionError('cost ceiling or remaining archive')
        return raw
    st,ev=packs.build_lists(data,ARMS[:1],worldset,n)
    args=(vec(p),vec(st),vec(ev),meta,q);out=array('q',[0])*(len(p)*s*17)
    ref_lib().pages_cpu(*map(ptr,args),len(p),s,n,ptr(out))
    return [[list(out[(i*s+j)*17:(i*s+j+1)*17])for j in range(s)]for i in range(len(p))]
def oracle(data,w,opt):
    rows=data['long']['pi']['rows'];prev=base=sum(rows[0]['events'][0][:2]);events=[]
    pp,rate,_,_,fee=w['rates']
    for row in rows:
        ev=[]
        for f,c,o in row['events']:ev.append((f,c,o,f+c-prev));prev=f+c
        events.append(ev)
    record=lambda a:math.ceil(a*rate/10)
    page,fee_tx,fill,skip,allow=opt
    raw=[];current=shadow=base;total_read=0
    scheduled=set();seen=set();charges={};missing=set();bound=0;over=False;cross=0
    m={k:0 for k in FIELDS}
    for j,x in enumerate(w['seq']):
        fold=shadow>=240000 and j>2
        if fold:
            bound=j-2
            m['folds']+=1;m['overhead']+=fee
            current=base+sum(raw[-2:]);shadow=current+record(bound)
            scheduled=set(range(bound));seen=set();missing=scheduled.copy();cross=0
            charges={k:record(k+1)-record(k)for k in scheduled}
            if page==0 or (skip and sum(w['missing_id'][1:j])*100>=skip*(j-1)):
                m['mem']+=record(bound);current=shadow;seen=scheduled.copy();missing.clear()
        add=0
        hx,_,hy,_=w['refs'][j];ids={hx,hy}
        m['older']+=int(min(ids)<bound)
        if missing:
            if w['missing_id'][j]:
                new=missing.copy();m['fallback']+=1
            else:
                pages={a//page for a in ids&missing}
                m['injected']+=len(pages)
                new={a for a in missing if a//page in pages}
            if new:
                m['lookups']+=1
                if fill and (sum(charges[a]for a in seen|new)*100>=fill*record(bound) or cross+fee_tx>allow):
                    new=missing.copy()
                add=sum(charges[a]for a in new)+fee_tx;cross+=fee_tx
                missing-=new;seen|=new
        if not (ids&scheduled)<=seen:raise AssertionError('source missing')
        cold=fold or w['reset'][j];start=current
        for k in range(10*x,10*x+10):
            m['tools']+=rows[k]['tools']
            for z,(f,c,o,g) in enumerate(events[k]):
                if j:
                    c=0 if cold or current<1027 else current-3;current+=g*w['scale']
                    if k%10==9 and z==len(events[k])-1:current+=add
                    f=current-c;total_read+=c
                else:current=f+c
                m['fresh']+=f;m['read']+=c;m['output']+=o;m['requests']+=1
                cold=False;m['cold']+=int(c==0);m['peak']=max(m['peak'],current)
        raw.append(current-start-add);shadow+=raw[-1]
        m['extra']+=add;m['responsive']+=int(current>shadow)
    lost=total_read*pp//1_000_000;m['fresh']+=lost;m['read']-=lost;m['end']=current
    return [m[k] for k in FIELDS]
def validate(data,gpu=False):
    ws=schedules(data,'drift','mixed',162,4,897088)
    ws[3]['missing_id']=[0]*162;ws[2]['missing_id']=[0,1]*81;ws[1]['scale']=4
    opts=[B,(1,0,0,0,0),(3,5,50,0,40),(16,8,95,1,640),(2,12,0,0,0)]
    cpu=simulate(data,ws,opts,False)
    for i,p in enumerate(opts):
        for j,w in enumerate(ws):
            row=oracle(data,w,p)
            if cpu[i][j]!=row:raise AssertionError((i,j,cpu[i][j],row))
    if gpu and simulate(data,ws,opts).tolist()!=cpu:raise AssertionError('GPU')
    r=Archive(data,ws,False).run([(0,240000,240000,2,0)])[0]
    assert all(a[:16]==b[:16]for a,b in zip(cpu[0],r))
    return dict(n=len(ws)*len(opts)*17,gpu=gpu,compat=16*len(r))
if __name__=='__main__':print(validate(json.loads((HERE/'numeric.json').read_bytes()),'--gpu'in sys.argv))
