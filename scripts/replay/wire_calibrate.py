"""Build a numeric-only payload for a budget replay, without any conversation text."""
import json,sys,hashlib,subprocess
from pathlib import Path
BASE=Path(__file__).resolve().parent
def get(f):return json.loads((BASE/f).read_bytes())
def sha(f):return hashlib.sha256((BASE/f).read_bytes()).hexdigest()
def make():
    units=get('wireunits/units.json');rep=get('live/stage9.json')
    assert units['source']==sha('wire_examples.json')and units['code']==sha('wire_units.py')
    js="""import {experiment,fixture} from './live/stage9.mjs';const p=experiment();const [old,packed]=p.order.map(k=>p.arms[k].tasks.map(q=>q.prompt));console.log(JSON.stringify({events:fixture(),old,new:packed}))"""
    assert json.loads(subprocess.check_output(['node','--input-type=module','-e',js],cwd=BASE))==get('wire_examples.json')
    old,new=[[r['fresh']for r in rep['rows']if r['arm']==k]for k in rep['order']]
    assert rep['complete']and len(old)==len(new)==4
    assert [a-b for a,b in zip(old,new)]==[v[2]for v in units['raw']]==[116,74,28,0]
    assert [a-v[0]for a,v in zip(old,units['raw'])]==[b-v[1]for b,v in zip(new,units['raw'])]
    extra=units['pairs']['multi'][0][0]-units['pairs']['multi'][0][1]-(old[0]-new[0])
    assert extra==2
    m=get('public10/evidence.json')['rows'];ext=get('public11/external.json')['parts']
    costs=dict(units['pairs'])
    costs['long']=[r['wire'][:2]for r in m]
    for idx,k in enumerate(('short2','short8')):
        costs[k]=[r['wire'][idx]for part in ext for r in part['rows']]
    assert {k:len(v)for k,v in costs.items()}==dict(single=20,two=15,multi=3,long=86,short2=1527,short8=1527)
    return dict(source=sha('numeric.json'),extra=extra,costs=costs)
if __name__=='__main__':
    x=make()
    if sys.argv[1:]==['--store']:
        with (BASE/'wire_calibration.json').open('x')as f:json.dump(x,f,separators=(',',':'))
    else:assert get('wire_calibration.json')==x
    print('wire payloads and per-request deltas verified')
