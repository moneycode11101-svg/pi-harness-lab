"""Unpack small numeric fixtures in a fresh folder and run the offline release checks."""
import gzip,hashlib,json,math,os,shutil,statistics,subprocess,sys,tempfile
from pathlib import Path
ROOT=Path(__file__).resolve().parent
SOURCE=ROOT.parents[1]/'data'
def read(path):return json.loads(path.read_bytes())
def digest(b):return hashlib.sha256(b).hexdigest()
def canonical(x):return digest(json.dumps(x,sort_keys=True,separators=(',',':')).encode())
def unpack(root):
    base=SOURCE/'replay'
    manifest=read(base/'manifest.json')
    for file,(size,checksum)in manifest.items():
        target=root/file
        assert target.resolve().is_relative_to(root.resolve()) and not target.exists()
        assert size<4_000_000
        with gzip.open(base/(file+'.gz'),'rb')as h:data=h.read(size+1)
        assert len(data)==size and digest(data)==checksum
        target.parent.mkdir(exist_ok=True,parents=True)
        target.write_bytes(data)
    return len(manifest)
def verify(root):
    get=lambda x:read(root/x)
    def command(*args):
        env=dict(os.environ,PYTHONDONTWRITEBYTECODE='1',PYTHONNOUSERSITE='1')
        env.pop('PYTHONPATH',None);env.pop('NODE_OPTIONS',None)
        r=subprocess.run(list(args),cwd=root,env=env,stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True)
        if r.returncode:raise ValueError((args,r.stderr[-1400:],r.stdout[-200:]))
        return r.stdout
    def py(*args):return command(sys.executable,'-B',*args)
    def replay(file,out,node=False):
        want=get(out)
        if node:command('node',file)
        else:py(file)
        assert get(out)==want,file
    def near(a,b):
        if isinstance(a,dict):return a.keys()==b.keys()and all(near(v,b[k])for k,v in a.items())
        if isinstance(a,(tuple,list)):return len(a)==len(b)and all(near(v,w)for v,w in zip(a,b))
        if isinstance(a,float):return math.isclose(a,b,abs_tol=1e-11)
        return a==b
    a=get('seeds/results.json')
    assert sum(v['evals']for v in a['rows'])==7864320
    assert len({r['seed']for r in a['rows']})==20
    for u,expected in [('test-original',[4,9,13,2]),('drift-original',[0,0,0,0])]:
        z=a['sets'][u]['scores']
        winners=[sum(z[v['id']]['safe']==32 for v in a['rows']if v['method']==m) for m in ['guided','blind','uniform','carry']]
        assert winners==expected and z['full']['safe']==32
    for i in range(2,7):
        prefix=f'archive{i}/'
        doc=get(prefix+('archive.json'if i==2 else'report.json'))
        for f,x in doc.get('code',doc.get('digests',{})).items():assert digest((root/f).read_bytes())==x,(i,f)
        lock=get(prefix+('choices.json'if i==2 else'selected.json'if i<5 else'plan.json'))
        assert canonical(lock)==doc.get('freeze',doc.get('seal',doc.get('frozen'))),i
        raw=get(prefix+'raw.json')
        if i in (2,3,4):
            assert {k:raw['policies'][v]for k,v in raw['mapping'].items() if k in lock}==lock
            extra={k:v for k,v in raw['mapping'].items() if k not in lock}
            assert extra==({'v2_unobservable':11,'v2_conservative':12} if i==3 else {})
            assert set(raw['tapes'])==set(doc['sets'])
            for world,series in raw['tapes'].items():
                for tag,idx in raw['mapping'].items():
                    rows=series[idx]
                    ref=series[raw['mapping']['pi']]
                    assert len(rows)==len(ref)==32
                    def net(x):return x[0]+x[2]+x[14]
                    ratio=[net(x)/net(y)for x,y in zip(rows,ref)]
                    report=doc['sets'][world]['summary'][tag]
                    assert near(report['median'],statistics.median(ratio))
                    assert near(report['worst'],max(ratio))
                    assert report['wins']==sum(x<1 for x in ratio)
        print('frozen',i,'OK',flush=True)
    py('-m','unittest','test_audit','test_search','test_records')
    py('math/paired.py')
    assert near(get('math/paired.json'),read(SOURCE/'paired.json'))
    py('blind_stem/build.py','--check')
    replay('paired_check/check.mjs','paired_check/numbers.json',True)
    replay('structured.mjs','structured.json',True)
    group=eligible=0
    for i in range(1,9):
        d=get(f'live/stage{i}.json')
        assert all(r['valid']and not r['tools']for r in d['rows'])
        for name in d['order']:
            rr=[r for r in d['rows']if r['arm']==name]
            for x,y in zip(rr,rr[1:]):
                assert y['cache']==x['fresh']+x['cache']-3
                group+=1;eligible+=int(y['added']>0)
    assert (group,eligible)==(224,127)
    print('real logs OK',group,eligible,flush=True)
    replay('scope_lab.py','scope.json')
    replay('ordering_lab.py','ordering.json')
    assert json.loads(py('record_gate_check/check.py'))==get('record_gate_check/results.json')
    replay('independent_v1/verify.py','independent_v1/audit.json')
    replay('independent_v2/check.py','independent_v2/report.json')
    replay('independent_v2/first_reset.py','independent_v2/first_reset.json')
    replay('page_gate/check.py','page_gate/numbers.json')
    for source in ('controller.py','pages.py','cards.py'):
        print(source,py(source).strip()[:165],flush=True)
    py('cards_eval.py')
    results=get('archive5/scores.json')
    assert [results['all-'+str(n)]['one']['leak']['0']['wins']for n in (1000,10000)]==[225,1020]
    source="""import guard,json
from pathlib import Path
a=Path('archive6')
raw=json.loads((a/'raw.json').read_bytes())
plan=json.loads((a/'plan.json').read_bytes())
c=guard.choose(raw['train'])
print(json.dumps(dict(search=c,fit=guard.report(raw['train'],plan['policy']),hold=guard.report(raw['test'],plan['policy']))))
"""
    scores=json.loads(py('-c',source))
    assert near(scores['search'],get('archive6/plan.json')['search'])
    for part in ['fit','hold']:assert near(scores[part],get('archive6/report.json')[part])
    print('guards and replication OK',flush=True)
    print(py('public_verify.py').split('verified')[0]+'verified',flush=True)
    print(py('public_pairs.py'),flush=True)
    for proof,plan in [('public_extension_plan.json','계획-공개보완.md'),
                       ('public_spec.json','계획-역할.md'),
                       ('public_external_spec.json','계획-타자료.md'),
                       ('wire_protocol.json','계획-표시비용.md')]:
        assert get(proof)['protocol']==digest((root.parents[1]/plan).read_bytes())
    for code in ('public_audit_roles.py','public_audit_external.py','wire_audit.py',
                 'wire_calibrate.py','wire_verify.py','wire_risk.py'):
        extra_flags=['--all'] if code=='wire_verify.py' and '--all'in sys.argv else []
        print(py(code,*extra_flags).strip(),flush=True)
    extra=get('live/stage9.json')
    totals=[row for i in range(1,10)for row in get(f'live/stage{i}.json')['rows']]
    assert len(totals)==262 and all(r['valid']and not r['tools']for r in totals)
    assert [sum(r[k]for r in totals)for k in ('exact','fresh','out','cache','calls')]==[256,75983,3405,455835,262]
    for name in extra['order']:
        seq=[row for row in extra['rows']if row['arm']==name]
        assert len(seq)==4
        assert all(y['cache']==x['fresh']+x['cache']-3 for x,y in zip(seq,seq[1:]))
    print('all 262 responses and 230 observed transitions OK')
def main():
    if not __debug__:raise RuntimeError('assertions required')
    with tempfile.TemporaryDirectory(prefix='jj-evidence-')as tmp:
        root=Path(tmp)/'journal'/'scripts'/'replay'
        shutil.copytree(ROOT.parents[1],root.parents[1],ignore=shutil.ignore_patterns('__pycache__','*.pyc','public_cache'))
        print('unpacked',unpack(root),flush=True)
        verify(root)
if __name__=='__main__':main()
