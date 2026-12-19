"""Ledger consistency tests. No network, shell calls, account or cost-producing action."""
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import unittest
import paired_terminal as pt

HERE=Path(__file__).resolve().parent
R=HERE/'results'

def read(p):
    return json.loads((R/p).read_bytes())

class Artifacts(unittest.TestCase):
    def test_t4_sources_and_output(self):
        files=sorted((R/'t4').glob('*dispatch.json'))
        self.assertEqual(len(files),6)
        accounted=set()
        for path in files:
            d=json.loads(path.read_bytes())
            self.assertEqual(d['gpu'],'Tesla T4')
            self.assertEqual(len(d['jobs']),len(d['seconds']))
            for name,digest in d['source'].items():
                p=(HERE.parent/name).resolve()
                self.assertIn(HERE.parent,p.parents)
                self.assertEqual(sha256(p.read_bytes()).hexdigest(),digest,name)
            for args in d['jobs']:
                self.assertIn(args[0],d['source'])
                self.assertIn('--gpu',args)
                name=Path(args[args.index('--out')+1]).name
                self.assertNotIn(name,accounted)
                accounted.add(name)
                report=read('t4/'+name)
                if 'device' in report:
                    self.assertEqual(report['device'],'Tesla T4')
        self.assertEqual(accounted,{'feedback.json','inner100.json','inner1000.json','large.json',
                                     'cli_compare.json','robust.json','robust_jitter.json'})

    def test_terminal_percentile_audit(self):
        raw=(R/'benchmarks.json').read_bytes()
        a=pt.audit(json.loads(raw)['suites']['terminal9'])
        self.assertEqual(a['resamples'],19683)
        self.assertEqual(a['observed']['net']['wins'],9)
        self.assertEqual(a['observed']['follow']['losses'],8)
        self.assertEqual(a['observed']['follow']['delta'],9094)
        self.assertGreater(a['observed']['follow']['interval_pct'][0],0)
        self.assertLess(a['observed']['net']['interval_pct'][1],0)
        a['source']=sha256(raw).hexdigest()
        self.assertEqual(json.loads(json.dumps(a)),read('paired_terminal.json'))

    def test_no_mismatched_task(self):
        d=read('benchmarks.json')['suites']['terminal9']
        for field,v in [('strict',0),('checks',[1,11]),('resume',True),('id','other'),('level','hard')]:
            bad=deepcopy(d)
            bad['arms']['pi']['rows'][0][field]=v
            with self.assertRaises(ValueError):
                pt.audit(bad)

    def test_mock_separated_from_paid_summaries(self):
        w=read('wire.json')
        raw=read('feedback_input.json')
        self.assertEqual(w['paid']['source'],raw['source'])
        self.assertFalse(w['paid']['sessionKeyRecorded'] or w['paid']['previousItemIdentityAvailable'])
        self.assertEqual((w['mock']['network'],w['mock']['distinctSessions']),(0,12))
        added=follow=0
        for r,a in zip(w['rows'],raw['rows'],strict=True):
            self.assertEqual((r['arm'],r['task']),(a['arm'],a['task']))
            shape=r['mockDeclarationGroups']
            for i,(m,e) in enumerate(zip(r['paid'],a['events'],strict=True)):
                self.assertEqual((m['input'],m['cache']),(e['fresh']+e['cache'],e['cache']))
                if i:
                    self.assertEqual(m['schemaChanged'],shape[i]>shape[i-1])
                    added+=m['schemaChanged']
                    follow+=1
        self.assertEqual((added,follow),(4,12))

    def test_matched_100(self):
        summary=read('benchmarks.json')['suites']['long100']
        self.assertEqual(set(summary['eligible_vs_both']),{'book','tools'})
        self.assertEqual(summary['arms']['book']['resume'],[86])
        self.assertEqual(summary['arms']['pi']['strict_miss'],[70])
        self.assertEqual(summary['arms']['cli']['first']['cache'],8448)
        self.assertEqual(summary['arms']['pi']['value'],100)
        self.assertEqual(summary['arms']['tools']['strict'],100)

if __name__=='__main__':
    unittest.main()
