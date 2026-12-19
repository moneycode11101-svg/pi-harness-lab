"""Feature extraction only. Public text and embeddings remain on the compute device."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
import math,time,re,sys,json,hashlib,collections
from pathlib import Path
import numpy as np
from public_data import CACHE,HERE,read,sha
from public_encoder import enc_inputs,input_digest
STOP=set("a the an and of is it on in that to for was i do how has did my had am any have as with this at were would could its if me from what be are which you about your when can there can they made please want need should".split())
PAT=re.compile(r"[a-z0-9]+")
def decompose(text):
    return [k for k in PAT.findall(text.lower())if k not in STOP]
def lexical(question,components):
    vocab=sorted(set(decompose(question)))
    def vector(message):
        ws=decompose(message);c=collections.Counter(ws)
        return [len(ws)]+[c[k]for k in vocab]
    matrix=np.asarray([vector(m)for m in components],np.float64)
    return matrix
def bm(docs):
    length=docs[:,0];tf=docs[:,1:]
    n=len(docs)
    df=(tf>0).sum(0)
    idf=np.log1p((n-df+.5)/(df+.5))
    base=1.2*(.25+.75*length/max(float(length.mean()),1.))
    return (idf*2.2*tf/(tf+base[:,None])).sum(axis=1)
def dense_rank(signal):
    # Equal scores receive the same best rank. Earlier timestamps resolve final ties.
    a=np.asarray(signal)
    return np.searchsorted(np.sort(-a),-a)
def normalized(values):
    z=np.asarray(values,dtype=np.float64)
    span=z.max()-z.min()
    return (z-z.min())/span if span>1e-9 else np.zeros_like(z)
def features(query,sessions,table,vectors,qvec,sizes):
    # No labels, question types or session identifiers are available here.
    msgs=[turn for session in sessions for turn in session]
    indices=np.array([table[t['content']]for t in msgs])
    users=np.array([t['role']=='user'for t in msgs])
    lens=np.array([len(s)for s in sessions])
    assert lens.min()>0
    group=np.repeat(np.arange(len(lens)),lens)
    first=np.r_[0,np.cumsum(lens)[:-1]]
    vec=lexical(query,[t['content']for t in msgs])
    byrole=vec*users[:,None]
    allterms=np.add.reduceat(vec,first,axis=0)
    userterms=np.add.reduceat(byrole,first,axis=0)
    bm_msg=bm(vec)
    cos=vectors[indices].astype(np.float32)@qvec.astype(np.float32)
    def maxi(x):return np.maximum.reduceat(x,first)
    def user_max(x):return maxi(np.where(users,x,0.))
    def second(x):
        values=np.zeros(len(lens))
        for j,(a,n) in enumerate(zip(first,lens)):
            part=x[a:a+n]
            values[j]=np.sort(part)[-2:].mean()
        return values
    base=[bm(allterms),bm(userterms),maxi(bm_msg),user_max(bm_msg),maxi(cos),user_max(cos),second(cos),second(bm_msg)]
    turn=[bm_msg,cos,users.astype(float)]
    assert np.isfinite(np.vstack(base)).all()
    return dict(doc=np.round(np.array(base),7).tolist(),turn=np.round(np.array(turn),7).tolist(),index=group.tolist(),length=sizes[indices].tolist())
def sha_text(text):return hashlib.sha256(text.encode()).hexdigest()
def groups(items):
    # Union duplicate tasks and evidence sources before making our own split.
    n=len(items);parent=list(range(n));seen={}
    def base(i):
        while parent[i]!=i:
            parent[i]=parent[parent[i]];i=parent[i]
        return i
    for j,r in enumerate(items):
        keys=[('query',r['question'].strip().casefold())]
        gold=set(r['answer_session_ids'])
        for key,s in zip(r['haystack_session_ids'],r['haystack_sessions']):
            if key not in gold:continue
            keys.append(('key',key));keys.append(('content',input_digest([t['content']for t in s])))
        for key in keys:
            root=base(seen.setdefault(key,j));parent[base(j)]=root
    components=collections.defaultdict(list)
    for j in range(n):components[base(j)].append(j)
    where={}
    for cluster,ids in enumerate(components.values()):
        code='jem-eval-2026-12-'+str(min(ids))
        bucket=int(sha_text(code),16)%5
        part='train'if bucket<2 else'dev'if bucket==2 else'test'
        for j in ids:where[j]=[part,cluster]
    return where
def labels(r):
    ids=r['haystack_session_ids']
    ids_code={v:i for i,v in enumerate(dict.fromkeys(ids))}
    order=[ids_code[k]for k in ids]
    gold=sorted(set(ids_code[k]for k in r['answer_session_ids']))
    evidence=[t.get('has_answer',False)is True for s in r['haystack_sessions']for t in s]
    active={idx for idx,s in zip(order,r['haystack_sessions'])if any(t.get('has_answer',False)is True for t in s)}
    return dict(code=order,gold=gold,flag=[i for i,v in enumerate(evidence)if v],eligible=sorted(active)==gold,kind=r['question_type'])
def main(dest):
    tick=time.perf_counter()
    enc=json.loads((HERE/'public1/encoder.json').read_bytes())
    assert sha(CACHE/'lengths.npy')==enc['lengths'] and sha(CACHE/'vectors.npy')==enc['scores']
    v=np.load(CACHE/'vectors.npy',allow_pickle=False)
    sizes=np.load(CACHE/'lengths.npy',allow_pickle=False)
    data=read();m,q=enc_inputs(data)
    assert input_digest(list(m)+q)==enc['digest']
    rows=[r for r in data if not r['question_id'].endswith('_abs')]
    partitions=groups(rows)
    out=[]
    for j,r in enumerate(rows):
        clean=[[{'role':t['role'],'content':t['content']}for t in s]for s in r['haystack_sessions']]
        f=features(r['question'],clean,m,v,v[len(m)+j],sizes)
        entry=dict(number=j,side=partitions[j][0],group=partitions[j][1],features=f,judge=labels(r))
        out.append(entry)
        if j%100==99:print('extracted',j+1,round(time.perf_counter()-tick,2),flush=True)
    assert sum(len(t['judge']['code'])for t in out)==22419
    dest.mkdir(exist_ok=False)
    path=CACHE/'features.json'
    path.write_text(json.dumps(out,separators=(',',':')))
    record=dict(version=sha(HERE/'public_index.py'),dataset=sha(path),groups=len({t['group']for t in out}),largest=max(collections.Counter(t['group']for t in out).values()),
       counts=collections.Counter(t['side']for t in out),flags=collections.Counter(t['side']for t in out if t['judge']['eligible']),
       time=time.perf_counter()-tick)
    print('record',record,flush=True)
    (dest/'index.json').write_text(json.dumps(record))
if __name__=='__main__':main(Path(sys.argv[1]))
