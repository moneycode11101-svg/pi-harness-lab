"""Static decomposition of the already-computed 400k replay. No new model/GPU runs.

A pause is not a cache reset. None of these groups has a measured frequency
in a user session. A path is one old, reused schedule per horizon and price.
"""
import argparse
import json
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path
from statistics import median

HERE=Path(__file__).resolve().parent
M=1_000_000
PRICES=('371','740')
HORIZONS=(100,400,1000,2000)
COLUMNS=('fresh','read','output','calls','tools','folds','failed_blocks','missing',
         'peak','end','summary_tokens','cold','input','net','total',
         'raw20_missing_blocks','consecutive_folds','first_fold_turn',
         'max_post_fold','over_272k_blocks','over_400k_blocks','trigger_crossings')
COST=('fresh','read','output','net','total','calls','tools','folds','cold','summary_tokens')
def decode(vec):
    r=dict(zip(COLUMNS,vec,strict=True))
    if not all((k=='first_fold_turn' and v is None) or type(v) is int and v>=0 for k,v in r.items()):
        raise ValueError('invalid meter')
    if r['input']!=r['fresh']+r['read'] or r['net']!=r['fresh']+r['output'] or r['total']!=r['net']+r['read']:
        raise ValueError('cost mismatch')
    if any(r[k] for k in ('failed_blocks','missing','raw20_missing_blocks','consecutive_folds','over_400k_blocks')) or r['peak']>400000:
        raise ValueError('required retention, stability or capacity failed')
    return r

def pair(lo,hi):
    a,b=decode(lo),decode(hi)
    if a['peak']>272000 or a['over_272k_blocks'] or any(a[k]!=b[k] for k in ('calls','output','tools')):
        raise ValueError('unmatched comparison')
    return a,b

def tally(delta):
    c=Counter('win' if x<0 else 'tie' if x==0 else 'loss' for x in delta)
    return {key:c[key] for key in ('win','tie','loss')}

def break_even(savings,extra):
    return M*savings/extra if savings>0 and extra>0 else None

def totals(rows):
    x={k:sum(r[k] for r in rows) for k in COST}
    x['peak']=max(r['peak'] for r in rows)
    x['hit_pct']=100*x['read']/(x['read']+x['fresh'])
    x['median_net']=median(r['net'] for r in rows)
    return x

def compare(pairs):
    """Higher trigger vs lower. Hit is weighted by input. Medians are paired per path."""
    if not pairs:
        raise ValueError('empty cohort')
    a,b=[totals(rows) for rows in zip(*pairs)]
    changes=[hi['net']-lo['net'] for lo,hi in pairs]
    ratios=[100*d/lo['net'] for d,(lo,_) in zip(changes,pairs)]
    result=dict(n=len(pairs),base=a,late=b,net_change=b['net']-a['net'],
        net_pct=100*(b['net']-a['net'])/a['net'],gross_pct=100*(b['total']-a['total'])/a['total'],
        median_pct=median(ratios),min_pct=min(ratios),max_pct=max(ratios),**tally(changes))
    # Per-path integer floors replicate the existing sensitivity convention.
    for label,common in [('common',True),('late_only',False)]:
        def charged(r,ppm):
            return r['net']+r['read']*ppm//M
        change=sum(x['read']-(y['read'] if common else 0) for y,x in pairs)
        cutoffs=[break_even(x['net']-y['net'],y['read']-(x['read'] if common else 0)) for x,y in pairs]
        cuts=[c for c in cutoffs if c is not None]
        extra=[charged(y,50)-charged(x,50 if common else 0) for x,y in pairs]
        result[label]=dict(
            finite_win_count=len(cuts),median_winning_ppm=median(cuts) if cuts else None,
            aggregate_ppm=break_even(a['net']-b['net'],change),
            at_50ppm=dict(**tally(extra),net_change=sum(extra)))
    # Additional fresh+out tokens per compaction, equally charged under both settings.
    saved=a['folds']-b['folds']
    result['saved_folds']=saved
    result['equal_extra_per_fold_to_offset_loss']=(
        (b['net']-a['net'])/saved if saved>0 and b['net']>a['net'] else None)
    return result

def group(s):
    return ('reset' if s['resets'] else 'none')+'-'+str(s['ppm'])

def analyze(data):
    if tuple(data['settings']['fields'])!=COLUMNS or data['settings']['measured_quality'] is not None:
        raise ValueError('schema or scope changed')
    result={}
    for split in ('test','drift'):
        result[split]={}
        for arm in ('pi','cli'):
            groups=defaultdict(list)
            detail={}
            for n in HORIZONS:
                run=data['sets'][split][str(n)]
                meta=run['schedules']
                if len(meta)!=32 or len({r['id'] for r in meta})!=32:
                    raise ValueError('expected 32 unique schedule ids per case')
                for price in PRICES:
                    records=run['prices'][price][arm]
                    by=records['rows_by_trigger']
                    pairs=[pair(a,b) for a,b in zip(by['240000'],by['360000'],strict=True)]
                    if len(pairs)!=32:
                        raise ValueError('incomplete pair')
                    cell=compare(pairs)
                    for field,key in [('base','400/240'),('late','400/360')]:
                        for k in COST:
                            if cell[field][k]!=records['actions'][key][k]:
                                raise ValueError('cannot reconcile stored T4 aggregate')
                    if records['actions']['272/240']['net']!=cell['base']['net']:
                        raise ValueError('capacity changed unchanged compressor')
                    parts=defaultdict(list)
                    for s,p in zip(meta,pairs):
                        parts[group(s)].append(p)
                        groups[group(s)].append(p)
                    detail[str(n*10)+'/'+price]=dict(all=cell,by_state={k:compare(g) for k,g in parts.items()},
                        by_trigger={k:{z:v[z] for z in ('net','total','folds','peak','net_rank')}
                                    for k,v in records['actions'].items() if k.startswith('400/')})
            result[split][arm]=dict(windows=detail,by_state={k:compare(v) for k,v in groups.items()})
    return dict(version=1,source='t4/large.json',model_calls=0,
        definition='Changes are (360k minus 240k) under a hypothetical 400k limit. Only a separate 272/240 control uses a lower cap.',
        caveats=['Existing matched numeric tapes. A schedule is reused across prices and horizons.',
            'Cache loss and reset counts are assumptions. No measured rate for persistent mode.',
            'Cached processing charges are sensitivity terms, not prices or observed cache misses.',
            'The replay tracks included references and recent turns. It does not grade generated answers.',
            'Summary token sizes contribute to the input. No separate model-generated summary costs in the base.'],
        groups=result)

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path)
    a=p.parse_args()
    src=(HERE/'results/t4/large.json').read_bytes()
    d=analyze(json.loads(src))
    d['sha256']=sha256(src).hexdigest()
    if a.out:
        with a.out.open('x') as f:
            json.dump(d,f,separators=(',',':'),sort_keys=True,allow_nan=False)
            f.write('\n')
    for arm,x in d['groups']['test'].items():
        for state,c in x['by_state'].items():
            print(arm,state,[c[k] for k in ('win','tie','loss')],*[round(c[k],5) for k in ('median_pct','net_pct','gross_pct')],c['saved_folds'])

if __name__=='__main__':
    main()
