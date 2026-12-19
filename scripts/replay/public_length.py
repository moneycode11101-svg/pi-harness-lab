"""Transfer the frozen retriever to longer histories, at equal content or line budgets."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
from pathlib import Path
import sys,json,time
import numpy as np
from public_long import select
from public_data import HERE,CACHE,sha
from public_index import features,labels,normalized
from public_tune import scores,order,packages,deliver,fit_turn,doc_result,read_features,BUDGETS,DENSE,BM
LOCK='65f6b59986f5cd352570f92a974295a42f59f0a738c6eb909a833ef6a04a40e4'
def tagged_lengths(r,enc):
    # Count each complete record with conversation index, message index, date and role.
    assert len(r['haystack_dates'])==len(r['haystack_sessions'])
    return [len(enc.encode_ordinary(f'[{i+1}/{j+1} {stamp}] {t["role"]}\n{t["content"]}\n'))
            for i,(stamp,s)in enumerate(zip(r['haystack_dates'],r['haystack_sessions']))for j,t in enumerate(s)]
def two_roles(indices,users,sizes,budget):
    # Exploratory only. Reserve half per role. Spend unused amounts by rank.
    chosen=set();remaining=budget
    for who in (0,1):
        left=budget//2
        for i in indices:
            if users[i]==who and sizes[i]<=left:
                chosen.add(i);remaining-=sizes[i];left-=sizes[i]
    for i in indices:
        if i not in chosen and sizes[i]<=remaining:
            chosen.add(i);remaining-=sizes[i]
    return chosen,budget-remaining
def requirements(labels,f):
    mandatory=set(labels['flag'])
    for key in set(labels['gold']):
        positions=[i for i,t in enumerate(f['index'])if labels['code'][t]==key]
        assert positions
        if not any(i in mandatory for i in positions):mandatory.update(positions)
    return mandatory
def summarize(selection,j,mandatory,amount):
    active,cost=selection
    assert sum(amount[i]for i in active)==cost
    return [int(set(j['flag'])<=active),int(mandatory<=active),cost,len(active)]
def run_item(r,f,judge,plan,enc,ref=None):
    assert all(k not in f for k in ('judge','flag','answer','gold','kind'))
    dense=scores(f,plan['docs']['policy'])
    assert plan['docs']['policy']==DENSE
    result=dict(count=len(f['doc'][0]),turns=len(f['length']),eligible=judge['eligible'],kind=judge['kind'],
       flags=len(judge['flag']),user_flags=sum(int(f['turn'][2][i])for i in judge['flag']),ngold=len(judge['gold']))
    doc={mode:doc_result(dict(features=f,judge=judge),order(scores(f,policy)))for mode,policy in [('bm',BM),('dense',DENSE)]}
    result['doc']=doc
    if ref is not None:
        for key in doc:assert ref['doc'][key]==doc[key]
    required=requirements(judge,f)
    result['mandatory']=len(required)
    assert not judge['eligible']or len(required)==len(judge['flag'])
    for mode,amount in [('body',f['length']),('tagged',tagged_lengths(r,enc))]:
        assert len(amount)==len(f['length'])
        u=dict(f,length=amount)
        ranking=order(np.array(f['turn'][1])).tolist()
        controls={'session-blend':packages(u,order(dense),'session'),'turn-dense':packages(u,ranking,'single'),
              'turn-mix':fit_turn(u,plan['turns']['policy'],dense),'pair-mix':fit_turn(u,plan['turns']['candidates'][1],dense),
              'half':fit_turn(u,['single',[0,1,0,.125]],dense)}
        for packets in controls.values():
            assert sorted(a for xs,_ in packets for a in xs)==list(range(len(amount)))
            assert sum(k for seq,k in packets)==sum(amount)
        summary={}
        for tag,pack in controls.items():
            summary[tag]=[summarize(deliver(pack,b),judge,required,amount)for b in BUDGETS]
        summary['roles']=[summarize(two_roles(ranking,u['turn'][2],amount,b),judge,required,amount)for b in BUDGETS]
        assert all(t[2]<=b for values in summary.values()for b,t in zip(BUDGETS,values))
        if ref and mode=='body'and judge['eligible']:
            for name in ('turn-dense','session-blend','turn-mix','pair-mix'):
                assert all([v[0],v[2],v[3]]==[w[0],w[3],w[4]]for v,w in zip(summary[name],ref['turn'][name]))
        result[mode]=dict(all=sum(amount),scores=summary)
    return result
def main(dest):
    start=time.perf_counter()
    import tiktoken
    enc=tiktoken.get_encoding('o200k_base')
    meta=lambda p:json.loads((HERE/p).read_bytes())
    assert sha(HERE/'public3/locked.json')==LOCK
    plan=meta('public3/locked.json')
    info=meta('public1/encoder.json');new=meta('public6/more.json');idx=meta('public5/index.json')
    assert info['scores']==sha(CACHE/'vectors.npy')and info['lengths']==sha(CACHE/'lengths.npy')
    assert new['digest']==sha(CACHE/'extra.npy')and new['lengths']==sha(CACHE/'extra_sizes.npy')
    assert idx['held']==sha(CACHE/'held.jsonl')
    inputs=read_features()
    rows,chosen=select()
    grading=meta('public4/metrics.json')['rows']
    assert info['texts']+470==len(np.load(CACHE/'vectors.npy',mmap_mode='r',allow_pickle=False))
    load=lambda f:np.load(CACHE/f,mmap_mode='r',allow_pickle=False)
    vectors=load('vectors.npy')
    mat=np.concatenate((vectors[:info['texts']],load('extra.npy')))
    sizes=np.concatenate((load('lengths.npy'),load('extra_sizes.npy')))
    assert len(mat)==len(sizes)==info['texts']+new['count']
    out=[]
    for i in sorted(chosen.values()):
        u=inputs[i]
        assert u['side']=='test'and u['number']==i
        assert labels(rows[i])==u['judge']
        out.append(dict(i=i,group=u['group'],S=run_item(rows[i],u['features'],u['judge'],plan,enc,grading[i])))
    print('S verified',len(out),round(time.perf_counter()-start,1),flush=True)
    links={row['i']:row for row in out}
    with (CACHE/'held.jsonl').open(encoding='utf8')as held:
        for j,line in enumerate(held):
            i,r=json.loads(line)
            assert i in links and 'M'not in links[i]and r['question']==rows[i]['question']
            assert set(r['answer_session_ids'])==set(rows[i]['answer_session_ids'])
            table={t['content']:t['idx']for s in r['haystack_sessions']for t in s}
            clean=[[{'content':t['content'],'role':t['role']}for t in s]for s in r['haystack_sessions']]
            feat=features(r['question'],clean,table,mat,vectors[info['texts']+i],sizes)
            links[i]['M']=run_item(r,feat,labels(r),plan,enc)
            if j%20==19:print('M graded',j+1,round(time.perf_counter()-start,1),flush=True)
    assert len(out)==201 and all('M'in r for r in out)
    dest.mkdir(exist_ok=False)
    dataset=dict(rows=out,budgets=BUDGETS,lock=LOCK,seconds=time.perf_counter()-start,code=sha(HERE/'public_length.py'))
    (dest/'transfer.json').write_text(json.dumps(dataset,separators=(',',':')))
    for side in 'SM':
        known=[r[side]for r in out if r[side]['eligible']]
        print(side,len(known),[sum(r[side]['doc'][k][1]<=5 for r in out)for k in ('bm','dense')],flush=True)
        for mode in ('body','tagged'):
            print(mode,{k:[sum(r[mode]['scores'][k][ix][0]for r in known)for ix in range(4)]for k in known[0][mode]['scores']},flush=True)
    print('finished',dataset['seconds'],flush=True)
if __name__=='__main__':main(Path(sys.argv[1]))
