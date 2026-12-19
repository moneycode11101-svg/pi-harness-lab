"""Replay measured counters and score causal forecasts. No model calls or credentials."""
from pathlib import Path
from statistics import median
import itertools,json
HERE=Path(__file__).resolve().parent
def measure(events):
    f,c,o=map(sum,zip(*events))
    return {'fresh':f,'cached':c,'output':o,'net':f+o,'gross':f+c+o,'hit_pct':100*c/(f+c),'calls':len(events)}
def stack(rows):return [e for r in rows for e in r['events']]
def project(rows,length):
    # At least two full 10-turn periods follow the initial period.
    assert 30<=len(rows)<=80 and not len(rows)%10 and length%10==0 and length>0
    events=stack(rows)
    windows=[]
    for s in range(10,len(rows),10):
        before=sum(rows[s-1]['events'][-1][:2])
        block=stack(rows[s:s+10]);previous=before
        for f,c,o in block:
            assert c==previous-3
            previous=f+c
        w=measure(block)
        w.update(gain=previous-before,offset=w['cached']-w['calls']*before)
        windows.append(w)
    W={k:sum(e[k]for e in windows)/len(windows)for k in ('net','cached','fresh','calls','gain','offset')}
    current=sum(events[-1][:2])
    m=length//10
    cached=m*(W['calls']*current+W['offset'])+m*(m-1)/2*W['calls']*W['gain']
    fresh=m*W['fresh']
    return {'net':W['net']*m,'fresh':fresh,'cached':cached,'hit_pct':100*cached/(cached+fresh),'end':current+m*W['gain']}
def study(data):
    rows={k:v['rows']for k,v in data['long'].items() if all(r['events']for r in v['rows'])}
    assert len(rows)==9
    actual={k:measure(stack(r))for k,r in rows.items()}
    pi=actual['pi'];cli=actual['cli']
    margin=cli['net']-pi['net']
    split={k:[measure(x) for x in (stack(r)[:1],stack(r)[1:],stack(r[:10]),stack(r[10:]))] for k,r in rows.items()}
    profile={}
    for k,r in rows.items():
        deltas=[];s=0
        for i in range(0,100,10):
            a=measure(stack(rows['cli'][i:i+10]))['net']-measure(stack(r[i:i+10]))['net']
            deltas.append(a);s+=a
        profile[k]={'cli_minus_arm':deltas,'sum':s,'wins':sum(a>0 for a in deltas)}
    back=[];paired=[]
    for t,h in [(40,20),(60,20),(80,20),(40,60),(60,40)]:
        part={}
        for k,r in rows.items():
            proj=project(r[:t],h)
            target=measure(stack(r[t:t+h]))
            err={'net_pct':abs(100*(proj['net']/target['net']-1)), 'hit_pp':abs(proj['hit_pct']-target['hit_pct'])}
            back.append(dict(arm=k,observed=t,ahead=h,estimate=proj,actual=target,error=err))
            part[k]=(proj['net'],target['net'])
        paired.append(dict(observed=t,ahead=h,predicted_margin=part['cli'][0]-part['pi'][0],margin=part['cli'][1]-part['pi'][1]))
    dist={}
    for h in (20,40,60):
        sub=[r for r in back if r['ahead']==h]
        dist[h]={'n':len(sub)}
        for field in ('net_pct','hit_pp'):
            errors=[r['error'][field] for r in sub]
            dist[h][field]={'median':median(errors),'max':max(errors)}
    # Extra Pi read failures are moved from cached -> fresh. No new requests here.
    threshold=100*margin/(pi['fresh']+pi['cached'])
    return dict(measured=actual,split=split,blocks=profile,first_only=split['cli'][0]['net']-split['pi'][0]['net'],margin=margin,
                differential_miss_pp=threshold,loss_share_of_reads=margin/pi['cached'],
                paired=paired,error=dist,backtest=back,incidents={k:sum(r['resume']for r in v)for k,v in rows.items()})
if __name__=='__main__':
    d=study(json.loads((HERE.parent/'numeric.json').read_bytes()))
    print('pi-cli',d['first_only'],d['margin'],d['differential_miss_pp'],d['blocks']['pi'])
    print(d['paired'],d['error'])
    (HERE/'paired.json').write_text(json.dumps(d,ensure_ascii=False,separators=(',',':'))+'\n')
