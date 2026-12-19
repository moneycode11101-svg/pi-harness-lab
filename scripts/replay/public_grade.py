"""Evaluate exactly once against the frozen choices. Return ranks and counts only."""
from pathlib import Path
import sys,json,math,time
import numpy as np
from public_tune import BM,USER,DENSE,RECENT,read_features,order,scores,doc_result,packages,marks,fit_turn,deliver,BUDGETS
from public_data import HERE,CACHE,sha
def evaluate(rows,plan):
    labels={'recent':RECENT,'bm':BM,'user':USER,'dense':DENSE,'blend':plan['docs']['policy']}
    records=[]
    for r in rows:
        f=r['features'];judge=r['judge']
        s={name:scores(f,mode)for name,mode in labels.items()}
        ranks={name:order(a)for name,a in s.items()}
        content={name:doc_result(r,ids)for name,ids in ranks.items()}
        packets={'session-bm':packages(f,ranks['bm'],'session'),
                 'session-blend':packages(f,ranks['blend'],'session'),
                 'turn-bm':packages(f,order(np.asarray(f['turn'][0])),'single'),
                 'turn-dense':packages(f,order(np.asarray(f['turn'][1])),'single'),
                 'turn-mix':fit_turn(f,plan['turns']['candidates'][0],s['blend']),
                 'pair-mix':fit_turn(f,plan['turns']['candidates'][1],s['blend'])}
        budgets={}
        for tag,p in packets.items():
            total=len(f['length'])
            assert sorted(t for group,_ in p for t in group)==list(range(total))
            assert sum(n for _,n in p)==sum(f['length'])
            if judge['eligible']:
                budgets[tag]=[marks(p,b,judge) for b in BUDGETS]
                for b,mark in zip(BUDGETS,budgets[tag]):
                    assert mark[3]<=b
                    active,cost=deliver(p,b)
                    assert sum(f['length'][i]for i in active)==cost
                assert marks(p,sum(f['length']),judge)[0]==1
        records.append(dict(i=r['number'],group=r['group'],part=r['side'],kind=judge['kind'],
            gold=len(judge['gold']),eligible=judge['eligible'],count=len(judge['code']),duplicated=len(set(judge['code']))!=len(judge['code']),
            flag_total=len(judge['flag']),user_flags=sum(int(f['turn'][2][i])for i in judge['flag']),doc=content,turn=budgets))
    return records
def main(dest):
    start=time.perf_counter();source=HERE/'public3/locked.json'
    seal=sha(source);plan=json.loads(source.read_bytes())
    assert sha(HERE/'public_tune.py')==plan['code']and sha(CACHE/'features.json')==plan['index']
    assert seal==EXPECTED
    rows=evaluate(read_features(),plan)
    assert sha(source)==seal
    dest.mkdir(exist_ok=False)
    (dest/'metrics.json').write_text(json.dumps(dict(lock=seal,code=sha(HERE/'public_grade.py'),rows=rows),separators=(',',':')))
    for part in ['train','dev','test']:
        active=[r for r in rows if r['part']==part];known=[r for r in active if r['eligible']]
        print(part,len(active),len(known),
              {k:sum(r['doc'][k][1]<=5 for r in active) for k in active[0]['doc']},
              {k:sum(r['turn'][k][1][0]for r in known) for k in known[0]['turn']},flush=True)
    print('seconds',time.perf_counter()-start,flush=True)
EXPECTED='65f6b59986f5cd352570f92a974295a42f59f0a738c6eb909a833ef6a04a40e4'
if __name__=='__main__':main(Path(sys.argv[1]))
