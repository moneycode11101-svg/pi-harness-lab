"""Same integer replay compiled for serial CPU and, in a Colab GPU runtime, CUDA."""
import ctypes as ct
from array import array
from functools import lru_cache
from pathlib import Path
import math,sys,os,tempfile,subprocess,time,shutil
import packs
from scenario import ARMS
ROOT=Path(__file__).resolve().parent
def flat(z):
    if isinstance(z,(list,tuple)):
        for u in z: yield from flat(u)
    else:yield int(z)
def vec(x):return array('i',flat(x))
def ptr(x):return ct.c_void_p(x.buffer_info()[0])
@lru_cache(maxsize=1)
def build_cpu():
    cc=shutil.which('g++') or shutil.which('clang++')
    if not cc:raise EnvironmentError('C++17 compiler needed')
    with tempfile.TemporaryDirectory() as root:
        lib=Path(root)/'ref.so'
        shared='-dynamiclib' if sys.platform=='darwin' else '-shared'
        subprocess.run([cc,'-std=c++17','-O3',shared,'-fPIC','-x','c++',str(ROOT/'replay.cu'),'-o',str(lib)],check=True)
        dll=ct.CDLL(str(lib))
        dll.serial.argtypes=[ct.c_void_p]*5+[ct.c_int]*3+[ct.c_void_p]
        dll.serial.restype=None
        return dll
class Serial:
    def __init__(self,data,scenarios):
        self.s=len(scenarios);self.b=len(scenarios[0]['seq'])
        st,ev=packs.build_lists(data,ARMS,scenarios,self.b)
        assert all(len(s)==9 for s in st) and len(ev[0][0][0])==14
        self.arr=(vec(st),vec(ev),worldvec(scenarios),vec([s['ppm']for s in scenarios]))
        self.lib=build_cpu()
    def raw(self,policies):
        check(policies)
        p=vec(policies)
        out=array('q',[0])*(len(policies)*self.s*12)
        self.lib.serial(ptr(p),*[ptr(a) for a in self.arr],len(policies),self.s,self.b,ptr(out))
        return out
    def run(self,policies):
        out=self.raw(policies)
        return [[list(out[(i*self.s+j)*12:(i*self.s+j+1)*12]) for j in range(self.s)] for i in range(len(policies))]
def check(p):
    if not p or len(p)>200000:raise ValueError('population size')
    for c in p:
        if not(len(c)==9 and 0<=c[0]<len(ARMS) and 0<c[1]<10000000 and all(0<=v<=65536 for v in c[2:8]) and c[8] in (371,740) and all(type(v)==int for v in c)):
            raise ValueError('invalid policy '+str(c))
def worldvec(worlds):
    a=array('i')
    b=len(worlds[0]['seq'])
    if b>10000 or len(worlds)>512:raise ValueError('out of range')
    for w in worlds:
        if len(w['reset'])!=len(w['refs']) or len(w['refs'])!=b or not 0<=w['ppm']<=1000000:raise ValueError('bad scenario')
        for j,(v,r) in enumerate(zip(w['reset'],w['refs'])):
            if v not in (0,1)or len(r)!=4 or any(not 0<=r[k]<=j or not 0<=r[k+1]<=3 for k in (0,2)):raise ValueError('invalid reference')
            a.append(int(v));a.extend(r)
    return a
class Device:
    def __init__(self,data,scenarios):
        import numpy as np
        import cupy as cp
        self.cp=cp;self.np=np
        self.s=len(scenarios);self.b=len(scenarios[0]['seq'])
        self.kernel=cp.RawKernel((ROOT/'replay.cu').read_text(),'replay',options=('-std=c++17',))
        st,ev=packs.build(data,ARMS,scenarios,self.b)
        self.inputs=(cp.asarray(st),cp.asarray(ev),cp.asarray(np.frombuffer(worldvec(scenarios),dtype=np.int32)),cp.asarray([s['ppm'] for s in scenarios],dtype=cp.int32))
        assert ev.shape==(len(ARMS),self.s,self.b,14)
        self.gpu=cp.cuda.runtime.getDeviceProperties(0)['name'].decode()
        cp.cuda.Stream.null.synchronize()
    def raw(self,p):
        check(p)
        cp,np=self.cp,self.np
        n=len(p)
        if self.s*n>900000:raise ValueError('batch too large')
        x=cp.asarray(p,dtype=cp.int32)
        out=cp.empty((n,self.s,12),dtype=cp.int64)
        self.kernel(((n*self.s+127)//128,),(128,),(x,*self.inputs,np.int32(n),np.int32(self.s),np.int32(self.b),out))
        return out.get()
    def run(self,p):return self.raw(p).tolist()
def unit_checks(data,device=False):
    import scenario,oracle,random
    rng=random.Random(120919)
    modes=[scenario.exact(data)]+scenario.worlds(data,10,part='drift',n=5)
    modes += [{'seq':[0]+[1]*9,'scale':1,'reset':[0,1]*5,'refs':[[0,0,0,1]]*10,'ppm':0}]
    test=Serial(data,modes)
    policies=[(i,240000,0,0,0,0,0,0,371) for i in range(len(ARMS))]
    for i in range(50):
        policies.append((i%len(ARMS),rng.choice([1,1000,2048,4500,8000]),*(rng.choice([0,0,1,2,5,7])for _ in range(6)),rng.choice([371,740])))
    results=test.run(policies)
    for i,c in enumerate(policies):
        for j,s in enumerate(modes):
            y=oracle.check_one(data,ARMS[c[0]],c,s)
            if results[i][j]!=y:raise AssertionError((i,j,c,results[i][j],y))
    for i,name in enumerate(ARMS):
        rows=data['long'][name]['rows'];e=[z for r in rows for z in r['events']]
        wanted=[sum(t[j]for t in e)for j in range(3)]+[len(e),sum(r['tools'] for r in rows)]
        if results[i][0][:5]!=wanted:raise AssertionError(name)
    if device:
        dev=Device(data,modes)
        if dev.run(policies)!=results:raise AssertionError('CUDA and CPU mismatch')
    return {'oracle_pairs':len(policies)*len(modes),'checks':12*len(policies)*len(modes),'matched_100t':len(ARMS),'gpu_compared':device}
if __name__=='__main__':
    import json
    print(unit_checks(json.loads((ROOT/'numeric.json').read_bytes()),'--gpu' in sys.argv))
