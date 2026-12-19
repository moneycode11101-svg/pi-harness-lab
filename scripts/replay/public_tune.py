"""Freeze retrieval choices on two partitions before scoring the last partition."""
import json,sys,itertools,math,time
from pathlib import Path
import numpy as np
from public_data import HERE,CACHE,sha
from public_index import dense_rank,normalized
BUDGETS=(2000,8000,16000,32000)
BM=['raw',[1,0,0,0,0,0,0,0]]
USER=['raw',[0,1,0,0,0,0,0,0]]
DENSE=['raw',[0,0,0,0,1,0,0,0]]
RECENT=['recent',[]]
def read_features():
    source=json.loads((HERE/'public2/index.json').read_bytes())
    assert sha(CACHE/'features.json')==source['dataset']
    rows=json.loads((CACHE/'features.json').read_bytes())
    assert len(rows)==470
    groups={}
    for r in rows:
        assert groups.setdefault(r['group'],r['side'])==r['side']
    return rows
def normalize_matrix(features,method):
    data=features['doc']
    if method=='recent':return np.arange(len(data[0]),dtype=float)[None,:]
    if method=='raw':return np.array([normalized(x) for x in data])
    k=int(method)
    return np.array([1./(k+1+dense_rank(x))for x in data])
def scores(features,policy):
    method,weights=policy
    matrix=normalize_matrix(features,method)
    return matrix[0]if method=='recent'else np.asarray(weights)@matrix
def order(signal):return np.argsort(-signal,kind='stable')
def doc_result(r,ids):
    j=r['judge'];gold=set(j['gold']);codes=j['code']
    rank={}
    for pos,h in enumerate(ids):
        rank.setdefault(codes[h],pos+1)
    best=min(rank[x]for x in gold);last=max(rank[x]for x in gold)
    f=r['features'];cost=np.bincount(f['index'],weights=f['length']).astype(np.int64)
    return [int(best),int(last),int(cost[ids[:5]].sum()),int(cost[ids[:10]].sum()),int(cost.sum())]
def key(rows):
    return [-sum(u[1]<=5 for u in rows),-sum(u[1]<=10 for u in rows),sum(u[2] for u in rows)]
def grid():
    weights=[]
    for picks in itertools.combinations_with_replacement(range(8),3):
        weights.append([picks.count(j)for j in range(8)])
    return weights
def tune_docs(train,dev):
    finalists={'bm':BM,'user':USER,'dense':DENSE}
    weights=grid();trials=[]
    for family in ('raw','5','50'):
        metrics=np.zeros((len(weights),3),dtype=np.int64)
        for r in train:
            f=r['features'];signal=np.array(weights)@normalize_matrix(f,family)
            ranks=np.argsort(-signal,kind='stable',axis=1)
            doc=np.bincount(f['index'],weights=f['length'])
            cost=doc[ranks[:,:5]].sum(axis=1)
            judges=r['judge']
            labels=np.asarray(judges['code'])[ranks[:,:10]]
            for pos,k in enumerate((5,10)):
                all_in=np.ones(len(weights),dtype=bool)
                for correct in judges['gold']:all_in&=(labels[:,:k]==correct).any(axis=1)
                metrics[:,pos]-=all_in
            metrics[:,2]+=cost.astype(np.int64)
        best=min(range(len(weights)),key=lambda i:metrics[i].tolist())
        finalists['fit_'+family]=[family,weights[best]]
        trials.append([family,metrics[best].tolist(),len(weights)])
    def score(p):return key([doc_result(r,order(scores(r['features'],p))) for r in dev])
    validation={k:score(p)for k,p in finalists.items()}
    chosen=min(finalists,key=validation.get)
    return dict(candidates=finalists,train=trials,dev=validation,winner=chosen,policy=finalists[chosen])
def turn_features(f,session):
    lexical,semantic,users=f['turn']
    return np.asarray([normalized(lexical),normalized(semantic),normalized(session)[f['index']],users],dtype=float)
def fit_turn(f,policy,doc):
    grouping,weights=policy
    row=np.asarray(weights)@turn_features(f,doc)
    return packages(f,order(row),grouping)
def packages(f,ranking,grouping):
    groups=f['index'];users=f['turn'][2];sizes=f['length'];n=len(sizes)
    done=set()
    packets=[]
    for v in ranking:
        idx=int(v)
        if idx in done:continue
        if grouping=='pair':
            tag=idx+(1 if users[idx]else -1)
            group=[idx,tag]if 0<=tag<n and groups[idx]==groups[tag]and users[idx]!=users[tag] else[idx]
        elif grouping=='session':group=[j for j,x in enumerate(groups)if x==idx]
        else:group=[idx]
        if grouping=='session':done.add(idx)
        else:done.update(group)
        packets.append((group,sum(sizes[j]for j in group)))
    return packets
def deliver(packets,budget):
    remaining=budget
    active=set()
    for seq,n in packets:
        if n<=remaining:
            active.update(seq);remaining-=n
    return active,budget-remaining
def marks(packets,budget,judge):
    active,cost=deliver(packets,budget)
    gold=set(judge['flag'])
    return [int(gold<=active),len(gold&active),len(gold),cost,len(active)]
def tune_turn(train,dev,policy):
    # Session structure here is not the evidence label.
    weights=[[x,y,z,u]for x,y,z in ((1,0,0),(0,1,0),(1,1,0),(1,2,0),(2,1,0),(1,1,1),(1,2,1),(2,1,1),(1,1,2),(1,2,2)) for u in (0,.25)]
    def evaluate(data,policies):
        report=[[0,0,0]for _ in policies]
        for r in data:
            if not r['judge']['eligible']:continue
            f=r['features'];doc=scores(f,policy)
            matrix=turn_features(f,doc)
            for i,(kind,coef) in enumerate(policies):
                pack=packages(f,order(np.array(coef)@matrix),kind)
                success,count,_,cost,_=marks(pack,8000,r['judge'])
                report[i][0]-=success;report[i][1]-=count;report[i][2]+=cost
        return report
    candidates=[];fit=[]
    for kind in ('single','pair'):
        pool=[[kind,w]for w in weights];results=evaluate(train,pool)
        best=min(range(len(weights)),key=lambda i:results[i])
        candidates.append(pool[best]);fit.append(results[best])
    val=evaluate(dev,candidates);chosen=min(range(len(val)),key=lambda i:val[i])
    return dict(candidates=candidates,train=fit,dev=val,winner=chosen,policy=candidates[chosen],per_kind=len(weights))
def main(directory):
    start=time.perf_counter()
    data=read_features()
    train=[r for r in data if r['side']=='train']
    dev=[r for r in data if r['side']=='dev']
    docs=tune_docs(train,dev)
    print('docs',docs['train'],docs['dev'],'choice',docs['policy'],flush=True)
    msg=tune_turn(train,dev,docs['policy'])
    print('turns',msg,flush=True)
    plan=dict(docs=docs,turns=msg,budgets=BUDGETS,code=sha(HERE/'public_tune.py'),index=sha(CACHE/'features.json'))
    directory.mkdir(exist_ok=False)
    target=directory/'locked.json'
    target.write_text(json.dumps(plan,separators=(',',':')))
    print('frozen',sha(target),'seconds',time.perf_counter()-start,flush=True)
if __name__=='__main__':main(Path(sys.argv[1]))
