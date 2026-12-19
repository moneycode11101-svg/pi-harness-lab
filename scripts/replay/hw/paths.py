"""Time-ordered diagnostic on real fixed histories. Does not claim an in-session switch.

All forecasts see the same ten-turn parent measurement. Only two warm-up blocks
and the chosen primary policy's observed first edit feed the online learner.
No score for a simulated successor can enter its training set.
"""
import argparse
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
from random import Random
from statistics import fmean

HERE = Path(__file__).resolve().parent
NAMES = ('pi','book','tools','tiny','agency','both','path')
FIRST = ('book','tools','tiny','agency')
# Both is a diamond (manual+tools). Use just one parent path to that node.
# A short instruction without a path allows the path-only extension.
FOLLOW = {'book':'both', 'tiny':'path'}
FIELDS = ('strict','value','net','tools','calls','cold')
ARMS = ('keep','always_tools','random','last','frozen','no_behavior','one','two')
def sha(x):
    return sha256(json.dumps(x,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()

def measure(rows):
    ev = [v for r in rows for v in r['events']]
    if len(rows)!=10 or not all(row['events'] for row in rows):
        raise ValueError('incomplete ten-turn block')
    return dict(strict=sum(x['strict'] for x in rows), value=sum(x['value'] for x in rows),
                net=sum(f+o for f,c,o in ev), tools=sum(x['tools'] for x in rows),
                calls=len(ev), cold=sum(c==0 for f,c,o in ev))

def predict(pairs,parent,behavior=True):
    # Local constant regression on paired differences, not labels from a next block.
    if not pairs:
        raise ValueError('unseen edit')
    def weight(before):
        if not behavior:
            return 1.
        dist = abs(before['tools']-parent['tools']) + 0.5*abs(before['calls']-parent['calls'])
        dist += abs(before['cold']-parent['cold'])
        return 1/(1+dist)
    weights=[weight(before) for before,_ in pairs]
    out={}
    for key in FIELDS:
        avg=sum(w*(b[key]-a[key]) for w,(a,b) in zip(weights,pairs))/sum(weights)
        out[key]=round(max(0.0,parent[key]+avg),5)
    out['value']=min(10,out['value'])
    out['strict']=min(out['value'],out['strict'])
    return out

def score(m):
    return (m['strict'],m['value'],-m['net'])

def accept(before,after):
    return (after['strict']>=before['strict'] and after['value']>=before['value']
            and score(after)>score(before))

def rank_path(first,second=None):
    # Early termination carries forward the last score. Quality precedes token cost.
    if second is None or not accept(first,second):
        second=first
    return tuple(round((7*a+2*b)/9,5) for a,b in zip(score(first),score(second)))

def choices(parent,bank,fixed,seed):
    predictions={}
    for flavor,hist in [('frozen',fixed),('no_behavior',bank),('one',bank),('two',bank)]:
        result={}
        for arm in FIRST:
            a=predict(hist[('pi',arm)],parent,flavor!='no_behavior')
            second=None
            if flavor in ('two','frozen','no_behavior') and arm in FOLLOW and accept(parent,a):
                second=predict(hist[(arm,FOLLOW[arm])],a,flavor!='no_behavior')
            result[arm]=dict(first=a,second=second,rank=rank_path(a,second))
        predictions[flavor]=result
    selected={k:max(FIRST,key=lambda h:table[h]['rank']) for k,table in predictions.items()}
    selected.update(keep='pi',always_tools='tools',random=Random(seed).choice(FIRST),
                    last=max(FIRST,key=lambda h:score(bank['pi',h][-1][1])))
    return dict(selected=selected,forecasts=predictions)

def audit_block(state,lock):
    best=max(FIRST,key=lambda a:score(state[a]))
    results={}
    for method,a in lock['selected'].items():
        accepted=accept(state['pi'],state[a])
        first=a if accepted else 'pi'
        final=first
        if accepted and a in FOLLOW and accept(state[a],state[FOLLOW[a]]):
            final=FOLLOW[a]
        # The two depths are compared with the same possible follow-up after selection.
        results[method]=dict(arm=a,accepted=accepted,retained=first,terminal=final,
            hit=int(score(state[a])==score(state[best])),
            quality_gap=state[best]['strict']-state[a]['strict'],
            signed_extra_vs_best_edit_if_tied=(state[a]['net']-state[best]['net']
                            if score(state[a])[:2]==score(state[best])[:2] else None),
            net_after_first=state[first]['net'],net_after_followup=state[final]['net'],
            strict_after_first=state[first]['strict'],strict_after_followup=state[final]['strict'])
    return dict(best=best,observed=state,results=results)

def run(data):
    def block(a,n):
        return measure(data['long'][a]['rows'][10*n:10*(n+1)])
    news=defaultdict(list)
    for n in (1,2):
        for a,b in [('pi',k) for k in FIRST]+list(FOLLOW.items()):
            news[a,b].append((block(a,n),block(b,n)))
    fixed={k:list(v) for k,v in news.items()}
    log=[]
    for n in range(3,10):
        parent=block('pi',n)
        locked=choices(parent,news,fixed,5439+n)
        committed=sha(locked)
        # The full audit slate opens only after the forecasts and choices are fixed.
        state={a:block(a,n) for a in NAMES}
        promoted=locked['selected']['two']
        news['pi',promoted].append((parent,state[promoted]))
        resume=[a for a in NAMES if any(r['resume'] for r in data['long'][a]['rows'][10*n:10*(n+1)])]
        audit=audit_block(state,locked)
        log.append(dict(turns=[n*10+1,n*10+10],resume=resume,locked=locked,
                        lock=committed,update=promoted,**audit))
    def summarize(items):
        result={}
        for method in ARMS:
            rows=[x['results'][method] for x in items]
            regret=[r['signed_extra_vs_best_edit_if_tied'] for r in rows
                    if r['signed_extra_vs_best_edit_if_tied'] is not None]
            entry=dict(n=len(items),hits=sum(r['hit'] for r in rows),quality_gap=sum(r['quality_gap'] for r in rows),
                tied_n=len(regret),extra_when_tied=sum(regret),kept=sum(r['accepted'] for r in rows),
                final_strict=sum(r['strict_after_followup'] for r in rows),
                final_net=sum(r['net_after_followup'] for r in rows),
                first_net=sum(r['net_after_first'] for r in rows))
            if method in items[0]['locked']['forecasts']:
                for field in ('net','calls','tools','strict'):
                    vals=[abs(x['observed'][arm][field]-x['locked']['forecasts'][method][arm]['first'][field])
                          for x in items for arm in FIRST]
                    entry['mae_'+field]=round(fmean(vals),4)
            result[method]=entry
        changed=[x for x in items if x['results']['one']['arm']!=x['results']['two']['arm']]
        return dict(methods=result,changed=len(changed),
                    delta_net_two_minus_one=result['two']['final_net']-result['one']['final_net'],
                    audit_only_random_expected_hits=sum(sum(score(x['observed'][a])==score(x['observed'][x['best']])
                        for a in FIRST)/len(FIRST) for x in items))
    return dict(protocol='fixed-history-paired-replay-v2', caveat='No in-session change, independent tasks or saved model calls. Time blocks share histories. Signed excess compares to best edit excluding keep. always_tools is a retrospective control.',
        source=sha(data['long']),training_turns=[11,30],primary_selector='two',first=list(FIRST),follow=FOLLOW,
        all=summarize(log),without_any_resume=summarize([x for x in log if not x['resume']]),rounds=log)


def main():
    a=argparse.ArgumentParser()
    a.add_argument('--out',type=Path)
    args=a.parse_args()
    d=run(json.loads((HERE.parent/'numeric.json').read_bytes()))
    if args.out:
        with args.out.open('x') as file:
            json.dump(d,file,sort_keys=True,separators=(',',':'),allow_nan=False)
            file.write('\n')
    print(json.dumps(d['all'],indent=1))

if __name__=='__main__':
    main()
