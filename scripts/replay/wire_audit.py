"""Verify synthetic answer hashes and the *same* two encodings as the public evaluations."""
from pathlib import Path
import hashlib,json,subprocess,sys
from public_wire import pack,unpack,tagged
BASE=Path(__file__).resolve().parent
PROOF='2f097566fec7d255f63fc548b270393fbbec455d06661461d779ce1f69eacd97'
def sha(s):return hashlib.sha256(s.encode('utf8')).hexdigest()
def audit():
    if not __debug__:raise ValueError('assertions required')
    block="""import {fixture,experiment}from './live/stage9.mjs';import {hash}from './live/probe.mjs';
const e=experiment();console.log(JSON.stringify([fixture(),e,hash(e)]))"""
    raw,plan,signature=json.loads(subprocess.check_output(['node','--input-type=module','-e',block],cwd=BASE))
    source=json.loads((BASE/'live/stage9.json').read_bytes())
    assert source['stage']=='9'and source['complete']and source['order']==plan['order']
    assert plan['model']==source['model']and plan['effort']==source['effort']
    assert PROOF==source['seal']==signature
    assert len(raw)==4 and [len(x)for x in raw]==[10,6,4,0]
    assert len(source['rows'])==8 and source['amount']['n']==8
    for k,records in enumerate(raw):
        old,new=[plan['arms'][p]['tasks'][k]for p in plan['order']]
        batch=list(map(tuple,records));assert batch==unpack(pack(batch))
        assert old['expected']==new['expected']==['29/27/33','-4/-3/-8','-2/17/18','15/41/?/19'][k]
        if batch:
            left=''.join(tagged(batch));right=pack(batch)
            assert left in old['prompt']and right in new['prompt']
            assert old['prompt'].split(left)[1]==new['prompt'].split(right)[1]
        else:assert old['prompt']==new['prompt']
    results={}
    for name in plan['order']:
        questions=plan['arms'][name]['tasks']
        answers=[r for r in source['rows']if r['arm']==name]
        assert len(questions)==len(answers)==4
        for q,row in zip(questions,answers):
            assert row['promptHash']==q['sha256']==sha(q['prompt'])
            assert row['exact']==(row['replyHash']==sha(q['expected']))
            assert (q['turn'],q['kind'],q['added'],q['active'])==(row['turn'],row['kind'],row['added'],row['active'])
            assert row['valid']and row['tools']==row['write']==0 and row['calls']==1
        sums={k:sum(r[k]for r in answers)for k in ('fresh','cache','out','calls','exact','tools','matched','fields')}
        sums['net']=sums['fresh']+sums['out'];sums['total']=sums['net']+sums['cache']
        sums['transitions']=[later['cache']-prior['fresh']-prior['cache']for prior,later in zip(answers,answers[1:])]
        sums['hit']=sums['cache']/(sums['fresh']+sums['cache'])
        results[name]=sums
    assert source['amount']['net']==sum(r['net']for r in results.values())<7000
    assert source['amount']['all']==sum(r['total']for r in results.values())<36000
    return results
if __name__=='__main__':
    result=audit()
    if sys.argv[1:]==['--store']:
        with (BASE/'wire_live.json').open('x')as f:json.dump(result,f,indent=2)
    else:assert result==json.loads((BASE/'wire_live.json').read_bytes())
    print('Korean wire test verified',sum(r['calls']for r in result.values()))
