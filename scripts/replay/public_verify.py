"""Standard-library checks on numerical evidence. Original data and models are unnecessary."""
from pathlib import Path
import hashlib,json,collections,statistics,math,sys,subprocess
BASE=Path(__file__).resolve().parent
def get(item):return json.loads((BASE/item).read_bytes())
def sig(item):return hashlib.sha256((BASE/item).read_bytes()).hexdigest()
def paired(records,f,g):
    a=[int(f(x))for x in records];b=[int(g(x))for x in records]
    diffs=collections.Counter(v-w for v,w in zip(a,b))
    return [sum(a),sum(b),diffs[1],diffs[-1],len(records)]
def validate():
    if not __debug__:raise ValueError('assertions required')
    recheck=json.loads(subprocess.check_output([sys.executable,'-B',str(BASE/'transfer_review/check.py')]))
    assert recheck==get('transfer_review/summary.json')
    meta=get('public0/public.json')
    graded=get('public4/metrics.json')
    final=get('public7/transfer.json')
    data=final['rows']
    a=get('public5/index.json');b=get('public6/more.json')
    assert a['code']==sig('public_long.py')
    assert b['code']==sig('public_extra.py')and b['model']==meta['files']['model.safetensors']
    assert a['stats']['extra']==b['count']
    assert final['code']==sig('public_length.py')and final['lock']==sig('public3/locked.json')
    assert final['budgets']==get('public3/locked.json')['budgets']==[2000,8000,16000,32000]
    source={r['i']:r for r in graded['rows']if r['part']=='test'}
    assert len(data)==len({r['i']for r in data})==len(source)==a['stats']['matched_both']==201
    summaries={}
    for side in 'SM':
        allq=[];eligible=[]
        for entry in data:
            x=entry[side];original=source[entry['i']]
            assert original['group']==entry['group']and original['kind']==x['kind']
            assert original['gold']==x['ngold']
            assert x['mandatory']>=x['flags']>0 or x['mandatory']>0 and x['flags']==0
            if x['eligible']:assert x['mandatory']==x['flags']
            for k,y in x['doc'].items():
                best,last,t5,t10,total=y
                assert 1<=best<=last<=x['count']and x['ngold']<=last
                assert 0<=t5<=t10<=total==x['body']['all']
                if side=='S':assert original['doc'][k]==y
            assert x['tagged']['all']>=x['body']['all']
            for mode in ['body','tagged']:
                cap=x[mode]
                for name,scores in cap['scores'].items():
                    assert len(scores)==4
                    for i,(match,strong,tokens,n)in enumerate(scores):
                        assert 0<=strong<=match<=1 and (not x['eligible'] or strong==match)
                        assert 0<=tokens<=min(cap['all'],final['budgets'][i])and 0<=n<=x['turns']
                        if strong:assert n>=x['mandatory']
                        if side=='S'and x['eligible']and mode=='body'and name in original['turn']:
                            z=original['turn'][name][i];assert [match,tokens,n]==[z[0],z[3],z[4]]
            if side=='S':assert original['eligible']==x['eligible']
            allq.append(x)
            if x['eligible']:eligible.append(x)
        if side=='M':
            assert sum(x['count']for x in allq)==a['stats']['sessions']
            assert sum(x['turns']for x in allq)==a['stats']['turns']
        rep=dict(n=len(allq),eligible=len(eligible),n_sessions=sum(x['count']for x in allq),n_turns=sum(x['turns']for x in allq),median=statistics.median(x['body']['all']for x in allq),doc={},budgets={})
        for k in ('bm','dense'):
            rep['doc'][k]=dict(all=[sum(x['doc'][k][1]<=i for x in allq)for i in (1,3,5,10,20)],
                mean=statistics.mean(x['doc'][k][2]for x in allq))
        rep['role']={role:sum((x['user_flags']==x['flags']if role=='user'else x['user_flags']==0 if role=='assistant'else 0<x['user_flags']<x['flags'])for x in eligible)for role in ('user','assistant','mixed')}
        for mode in ('body','tagged'):
            sets=rep['budgets'][mode]={}
            for tag in allq[0][mode]['scores']:
                values=[]
                for i in range(4):
                    def v(x):return x[mode]['scores'][tag][i]
                    records=dict(marked=sum(v(x)[0]for x in eligible),strong=sum(v(x)[1]for x in allq),
                        cost=sum(v(x)[2]for x in allq),turns=sum(v(x)[3]for x in allq),flags=sum(v(x)[0]for x in allq if x['flags']),
                        fit_all=sum(v(x)[0]for x in eligible if x['user_flags']==x['flags']),
                        fit_assistant=sum(v(x)[0]for x in eligible if x['user_flags']==0),
                        fit_both=sum(v(x)[0]for x in eligible if 0<x['user_flags']<x['flags']))
                    assert records['marked']==records['fit_all']+records['fit_assistant']+records['fit_both']
                    values.append(records)
                sets[tag]=values
        summaries[side]=rep
    common=[x for x in data if x['S']['eligible']and x['M']['eligible']]
    summaries['paired']={'document':paired(data,lambda x:x['S']['doc']['dense'][1]<=5,lambda x:x['M']['doc']['dense'][1]<=5),
        'turn':{tag:[paired(common,lambda x:x['S'][tag]['scores']['turn-mix'][i][0],lambda x:x['M'][tag]['scores']['turn-mix'][i][0])for i in range(4)]for tag in ('body','tagged')}}
    return summaries
if __name__=='__main__':
    report=validate()
    if len(sys.argv)>1:
        path=Path(sys.argv[1])
        with path.open('x',encoding='utf8')as target:json.dump(report,target,ensure_ascii=False,indent=2)
    else:assert report==get('public_summary.json')
    print('public benchmark verified',report['paired'])
