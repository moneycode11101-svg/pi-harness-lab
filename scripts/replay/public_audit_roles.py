"""Check the locked selection, test boundaries, overlap and role-specific comparisons offline."""
import hashlib,json,sys,statistics
from pathlib import Path
from public_policy import comparison,decide,selftest,CAPS,CANDIDATES,CONTROL
from public_pairs import contrast
from public_wire import check_wire
BASE=Path(__file__).resolve().parent
def read(name):return json.loads((BASE/name).read_bytes())
def digest(name):return hashlib.sha256((BASE/name).read_bytes()).hexdigest()
def summarize(data,names):
    res={}
    for name in names:
        scores=[comparison(data,name,j)for j in range(4)]
        old=lambda x:x['v']['dense'][1][0]
        new=lambda x:x['v'][name][1][0]
        overlap=contrast([r for r in data if r['eligible']],old,new)
        note=scores[1]
        assert note['marked']==overlap['right']and note['lost']==overlap['lost']
        res[name]=dict(scores=scores,pairs=overlap,passed=bool(note['protected']and note['marked']>note['dense']))
    return res
def audit():
    if not __debug__:raise RuntimeError('assertions required')
    selftest()
    check_wire()
    fixed=read('public_spec.json')
    for code,sig in fixed['code'].items():assert sig==digest(code)
    pool=read('public8/pool.json')
    assert pool['plan']==digest('public_extension_plan.json')and pool['code']==digest('public_pool.py')==pool['more']['code']
    assert pool['index']['new']==pool['more']['count']and pool['more']['model']==read('public0/public.json')['files']['model.safetensors']
    assert pool['features']['counts']==dict(train=183,dev=86)
    train=read('public9/chosen.json');test=read('public10/evidence.json')
    assert train['config']==decide(train['rows'])
    assert train['spec']==test['spec']==digest('public_spec.json')
    assert train['pool']==digest('public8/pool.json')
    assert test['lock']==digest('public_lock.json')and read('public_lock.json')['chosen']==digest('public9/chosen.json')
    winner=train['config']['winner']
    assert test['winner']==winner
    names=list(dict.fromkeys((*CONTROL,winner)))
    assert list(CAPS)==train['caps']==test['caps']
    metrics=read('public4/metrics.json')['rows']
    previous={r['group']for r in metrics if r['part']=='test'}
    for part,rows,choices in [('train',train['rows'],CANDIDATES),('dev',test['rows'],names)]:
        sources={r['i']:r for r in metrics if r['part']==part}
        assert len(sources)==len(rows)==pool['features']['counts'][part]
        groups={r['group']for r in rows}
        assert not groups.intersection(previous)
        previous.update(groups)
        for row in rows:
            origin=sources.pop(row['i'])
            assert origin['group']==row['group'] and origin['eligible']==row['eligible']
            assert origin['flag_total']==row['flags']and origin['user_flags']==row['u']
            assert set(row['v'])==set(choices)
            assert row['role']==(('assistant'if not row['u']else 'user'if row['u']==row['flags']else'mixed')if row['eligible']else'partial')
            for values in row['v'].values():
                assert len(values)==len(CAPS)
                for cap,(m,s,k,n)in zip(CAPS,values):
                    assert 0<=s<=m<=1 and 0<=n<=k<=cap
                    if row['eligible']:assert m==s
            if part=='dev':
                old,new,sessions=row['wire']
                assert old>0 and new>0 and 0<sessions<=row['v'][winner][1][3]
        assert not sources
    assert len(previous)==452
    a=test['rows']
    held=summarize(a,names)
    assert test['scores']=={k:v['scores']for k,v in held.items()}
    grouped=[r['wire'][1]for r in a]
    repeated=[r['wire'][0]for r in a]
    billed=[r['v'][winner][1][2]for r in a]
    wire=dict(n=len(a),old=sum(repeated),new=sum(grouped),budgeted=sum(billed),
              old_over=sum(x>8000 for x in repeated),new_over=sum(x>8000 for x in grouped),
              shorter=sum(x<y for x,y in zip(grouped,repeated)),equal=sum(x==y for x,y in zip(grouped,repeated)),
              min_diff=min(y-x for x,y in zip(grouped,repeated)),max_diff=max(y-x for x,y in zip(grouped,repeated)),
              median_diff=statistics.median(y-x for x,y in zip(grouped,repeated)))
    return dict(winner=winner,train=train['config'],validation=held,wire=wire)
if __name__=='__main__':
    status=audit()
    if sys.argv[1:]==['--store']:
        with (BASE/'public_roles.json').open('x')as target:json.dump(status,target,indent=2,sort_keys=True)
    else:assert status==read('public_roles.json')
    print('role split, costs and frozen choices verified',status['winner'],status['wire']['n'])
