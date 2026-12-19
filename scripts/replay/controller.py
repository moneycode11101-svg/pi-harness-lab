"""V3: reuse the V2 accounting verbatim, replace only the decision and feedback rules."""
import math,random,json,sys,tempfile,subprocess,ctypes as C,shutil
from functools import lru_cache
from pathlib import Path
from array import array
from archive_engine import environment,Archive,FIELDS,vec,ptr,vector,packs,HERE,ARMS
from scenario import worlds
def substitute(source,old,new):
    if source.count(old)!=1:raise ValueError('stale source anchor '+old)
    return source.replace(old,new)
def source():
    raw=(HERE/'archive.cu').read_text()
    anchor='LOCAL void trace('
    extra=(HERE/'control_step.h').read_text()
    s=substitute(raw,anchor,extra+'\n'+anchor)
    s=substitute(s,'policies+a*5','policies+a*9')
    s=substitute(s,'int base=s[0]', 'int seen_resets=0,ambiguous=0; unsigned int signals[4]={0,0,0,0}; int base=s[0]')
    s=substitute(s,'int limit=lower?p[2]:p[1];','''int limited=0;
        int limit=limiter(p,m,j,seen_resets,ambiguous,b[(j-1)*14+5],covered,bound,base,&limited);
        lower=limited!=0;''')
    s=substitute(s,'interruptions+=now[0];','''// A cache flush that coincides with voluntary compaction is not observable.
        int slot=(j-1)%p[8], word=slot/32, bit=slot%32;
        unsigned int mask=1u<<bit;
        int visible=(now[0] && !fold && ctx>=1027);
        seen_resets+=visible-int((signals[word]&mask)!=0);
        if(visible)signals[word]|=mask;
        else signals[word]&=~mask;
        ambiguous+=now[5]-(j>p[8]?q[(j-p[8])*6+5]:0);''')
    return s
@lru_cache(maxsize=1)
def lib():
    with tempfile.TemporaryDirectory() as tmp:
        p=Path(tmp)/'controller.cpp'
        p.write_text('#include <cmath>\n'+source())
        so=Path(tmp)/'controller.so'
        subprocess.run([shutil.which('g++') or shutil.which('clang++'),'-std=c++17','-O3','-fPIC','-dynamiclib'if sys.platform=='darwin'else'-shared',str(p),'-o',str(so)],check=True)
        dll=C.CDLL(str(so));dll.archive_cpu.argtypes=[C.c_void_p]*5+[C.c_int]*3+[C.c_void_p];dll.archive_cpu.restype=None
        return dll
def validate(p):
    arm,h,l,tail,mode,rule,factor,uncertain,window=p
    if not (all(type(x)==int for x in p)and 0<=arm<8 and 8000<=l<=h<=250000 and 0<=tail<=5 and mode in range(4) and rule in (1,2,3)and 1<=factor<=300 and 0<=uncertain<=100 and 1<=window<=128):
        raise ValueError('policy')
def check_domain(st,ev,v):
    # Supply bounds for the measured templates, not for arbitrary live conversations.
    if st>12000 or ev+v*3+256>12000:raise ValueError('growth reserve insufficient')
class Controlled:
    def __init__(self,data,tape,gpu=True):
        self.s=len(tape);self.n=len(tape[0]['seq']);self.gpu=gpu
        meta,query=vector(tape)
        if self.n>1000 or any(w['rates'][1]>740 or w['rates'][3]>128 for w in tape):raise ValueError('uncertified extension')
        v=max(w['rates'][2]for w in tape)
        if gpu:
            import cupy as cp,numpy as np
            self.np=np;self.cp=cp
            if 'T4' not in cp.cuda.runtime.getDeviceProperties(0)['name'].decode():raise ValueError('GPU changed')
            self.kernel=cp.RawKernel(source(),'archive',options=('-std=c++17',))
            st,ev=packs.build(data,ARMS[:8],tape,self.n)
            check_domain(int(st[:,0].max()),int(ev[:,:,:,0].max()),v)
            self.inputs=tuple(cp.asarray(x)for x in (st,ev,np.frombuffer(meta,dtype=np.int32),np.frombuffer(query,dtype=np.int32)))
        else:
            st,ev=packs.build_lists(data,ARMS[:8],tape,self.n)
            check_domain(max(a[0]for a in st),max(r[0]for a in ev for s in a for r in s),v)
            self.inputs=(vec(st),vec(ev),meta,query);self.dll=lib()
    def run(self,policies):
        for p in policies:validate(p)
        length=len(policies)*self.s
        if not 1<=length<=600000:raise ValueError('batch')
        if self.gpu:
            cp,np=self.cp,self.np
            opts=cp.asarray(policies,dtype=cp.int32)
            out=cp.empty((len(policies),self.s,len(FIELDS)),dtype=cp.int64)
            self.kernel(((length+127)//128,),(128,),(opts,*self.inputs,np.int32(len(policies)),np.int32(self.s),np.int32(self.n),out))
            return out.get()
        p=vec(policies);out=array('q',[0])*(length*17)
        self.dll.archive_cpu(ptr(p),*[ptr(t)for t in self.inputs],len(policies),self.s,self.n,ptr(out))
        return [[list(out[(i*self.s+j)*17:(i*self.s+j+1)*17])for j in range(self.s)]for i in range(len(policies))]
def reference(data,w,p):
    # Independent unbounded queue of *observable* events. Replay every actual call.
    a,h,l,tail,mode,rule,factor,threshold,window=p
    rows=data['long'][ARMS[a]]['rows']
    ppm,rate,item,header,fee=w['rates']
    prev=base=sum(rows[0]['events'][0][:2])
    periods=[]
    for i in range(10):
        part=[]
        for row in rows[10*i:10*i+10]:
            for f,c,o in row['events']:
                part.append((f,c,o,f+c-prev));prev=f+c
        periods.append(part)
    result={k:0 for k in FIELDS}
    size=base;active=set();allslots=set();raw=[];feedback=[];history=[];eligible_cache=0
    tokens=lambda n:math.ceil(n*rate/40)
    for j,source_id in enumerate(w['seq']):
        observed=sum(feedback[-window:]);amb=sum(history[-window:]);n=len(history[-window:])
        limit=h
        if observed:
            if rule==1:limit=l if 100*observed>=n else h
            else:
                d=max(1,sum(raw[1:])//(j-1))
                wide=amb>0 and amb*100>=threshold*n
                b=base+(tokens(4*j)+header if wide else 0)+d*tail
                x=math.floor(math.sqrt(2*(b+fee)*d*n/observed)*factor/100)
                limit=h if wide and rule==3 else min(h,max(l,b+x))
        if allslots-active:
            limit=min(limit,260000-header-tokens(len(allslots-active)))
        fold=j>tail and size>=limit
        if fold:
            result['folds']+=1;result['overhead']+=fee
            result['responsive']+=int(limit<h and l<h)
            first=j-tail
            active={q for q in allslots if q[0]>=first}
            mem=0
            if mode==0:
                mem=tokens(len(allslots-active));active=allslots.copy()
            result['mem']+=mem
            size=base+sum(raw[first:])+mem
        if j:
            feedback.append(int(w['reset'][j]and not fold and size>=1027))
            history.append(w['missing_id'][j])
        off=w['reset'][j] or fold
        start=size;charge=0
        records={(j,k)for k in range(4)}
        allslots|=records;active|=records
        x,u,y,v=w['refs'][j]
        needed={(x,u),(y,v),(j,0)}
        if result['folds']and min(x,y)<first:result['older']+=1
        if allslots-active:
            if w['missing_id'][j]:
                charge=tokens(len(allslots-active))+header;active=allslots.copy();result['fallback']+=1
            elif mode==3 or needed-active:
                extra=needed-active if mode==1 else needed
                assert needed<=(extra|active)
                charge=item*len(extra)+header
                result['lookups']+=1;result['injected']+=len(extra)
        result['extra']+=charge
        for k,(f,c,o,diff) in enumerate(periods[source_id]):
            if j:
                c=0 if off or size<1027 else size-3
                size+=diff*w['scale']+int(k==len(periods[source_id])-1)*charge
                f=size-c;eligible_cache+=c
            else:size=f+c
            off=False
            result['fresh']+=f;result['read']+=c;result['output']+=o;result['requests']+=1
            result['cold']+=int(c==0);result['peak']=max(size,result['peak'])
        result['tools']+=sum(r['tools']for r in rows[source_id*10:source_id*10+10])
        raw.append(size-start-charge)
    move=eligible_cache*ppm//1000000;result['fresh']+=move;result['read']-=move;result['end']=size
    return [result[k]for k in FIELDS]
def attacks(data,gpu):
    def test_world(n,s):
        w=worlds(data,n,'fit',1)[0]
        w.update(reset=[0]*n,seq=[0]+[1]*(n-1),scale=4,refs=[[0,0,0,1]]*n,ppm=0)
        return environment(w,price=740 if s else 371,unit=24 if s else 12,header=14 if s else 5)
    simple=test_world(32,False);both=test_world(32,False);both['reset'][27]=1
    b=(0,80000,12000,0,2)
    r=Controlled(data,[simple,both],gpu).run([b+(1,100,1,128)])[0]
    old=Archive(data,[simple,both],gpu).run([b])[0]
    if not list(r[0])==list(r[1]) or list(old[0])==list(old[1]):raise AssertionError('hidden resets')
    delayed=test_world(1000,True)
    delayed['refs']=[[max(0,j-1),0,j,1]for j in range(1000)]
    delayed['missing_id'][912]=1
    c=(0,232000,232000,0,2)
    prior=Archive(data,[delayed],gpu).run([c])[0][0]
    new=Controlled(data,[delayed],gpu).run([c+(1,100,1,128)])[0][0]
    if prior[6]<=272000 or new[6]>272000:raise AssertionError('failed reserve')
    return dict(coincident_old=[int(x[0])for x in old],coincident_new=[int(x[0])for x in r],old_peak=int(prior[6]),new_peak=int(new[6]))
def checks(data,gpu=False):
    ws=[environment(w,.08,740,24,14,55,621)for w in worlds(data,145,'drift',6,17272)]
    for w in ws:w['reset'][47]=w['reset'][48]=1
    p=[(0,80000,12000,0,2,1,100,1,128)]
    rng=random.Random(333)
    for i in range(18):
        p.append((i%8,96000,12000,i%4,1+i%3,1+(i//2)%3,rng.choice((70,100,175)),i%12,rng.choice((1,32,48,128))))
    out=Controlled(data,ws,False).run(p)
    for j,pol in enumerate(p):
        for k,w in enumerate(ws):
            exp=reference(data,w,pol)
            if out[j][k]!=exp:raise AssertionError((pol,j,k,out[j][k],exp))
    if gpu and Controlled(data,ws,True).run(p).tolist()!=out:raise AssertionError('GPU')
    return dict(checks=len(p)*len(ws)*17,gpu=gpu,attacks=attacks(data,gpu))
if __name__=='__main__':print(checks(json.loads((HERE/'numeric.json').read_bytes()),'--gpu'in sys.argv))
