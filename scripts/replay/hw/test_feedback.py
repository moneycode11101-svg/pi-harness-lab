"""Verify the frozen inputs, the paid-call envelope and the order of observations."""
import hashlib
import json
from pathlib import Path
import unittest

import feedback
import paths

HERE=Path(__file__).resolve().parent

def read(name):
    return json.loads((HERE/name).read_bytes())

def digest(path):
    return hashlib.sha256((HERE/path).read_bytes()).hexdigest()

class Paired(unittest.TestCase):
    def setUp(self):
        self.data=read('results/feedback_input.json')
        self.cells=feedback.parse(self.data)

    def test_ledger_contract(self):
        d=self.data
        self.assertEqual(d['lock'],digest('results/lock.json'))
        files=[digest('live/'+x+'.mjs') for x in ['plan','guard','bridge','run']]
        self.assertEqual(d['code'],hashlib.sha256(json.dumps(files,separators=(',',':')).encode()).hexdigest())
        spent=0
        events=[]
        for row in d['rows']:
            self.assertIn(len(row['events']),range(1,6))
            self.assertEqual(row['evidence'],1 if row['task'] else None)
            for event in row['events']:
                self.assertEqual(event['maxOutput'],384)
                self.assertEqual(event['spentBefore'],spent)
                self.assertLessEqual(spent+event['inputReserve']+event['maxOutput'],25000)
                spent+=event['fresh']+event['out']
                events.append(event)
        for key in ('fresh','cache','out','write'):
            self.assertEqual(sum(e[key] for e in events),d['totals'][key])
        self.assertEqual([len(events),spent,spent+d['totals']['cache']],
            [d['totals'][k] for k in ('n','net','all')])
        self.assertEqual(len(events),24)
        self.assertEqual(spent,18302)

    def test_unpaired_or_invalid_blocked(self):
        self.cells[2][1]['strict']=0
        with self.assertRaises(ValueError):
            feedback.deltas(self.cells)
        self.data['rows'].pop()
        with self.assertRaises(ValueError):
            feedback.parse(self.data)
        for key,value in [('out',385),('fresh',-1),('cache',1234567),('call',2)]:
            data=read('results/feedback_input.json')
            data['rows'][0]['events'][0][key]=value
            with self.assertRaises(ValueError):
                feedback.parse(data)

    def test_current_answers_do_not_change_their_own_forecasts(self):
        original=feedback.calibrate(self.cells)['steps']
        self.cells[2][0]['events'][0]['fresh']+=150
        future=feedback.calibrate(self.cells)['steps']
        self.assertEqual([x['decision'] for x in original],[x['decision'] for x in future])
        self.assertNotEqual(original[-1]['best'],future[-1]['best'])
        self.cells[1][0]['events'][0]['fresh']+=150
        early=feedback.calibrate(self.cells)['steps']
        self.assertEqual(future[:1],early[:1])
        self.assertEqual(future[1]['decision'],early[1]['decision'])
        self.assertNotEqual(future[2]['decision'],early[2]['decision'])

    def test_scalar_endpoints(self):
        ds=feedback.deltas(self.cells)
        self.assertEqual(ds,[(-154,0),(102,1078),(102,1055)])
        s=feedback.SCALE
        self.assertEqual(feedback.scalar(ds,0,1,0,0,0),(-154*s,-154*s,0))
        self.assertEqual(feedback.scalar(ds,100,2,0,0,100),(1180*s,0,0))
        self.assertEqual(feedback.scalar(ds,100,0,10,10,100),(1157*s,1157*s,1157*s))
        for p in range(101):
            a,b,_=feedback.scalar(ds,p,1,0,10,10)
            self.assertEqual(a,b)
            self.assertEqual(feedback.scalar(ds,p,1,10,0,10)[1],0)

    def test_device_results(self):
        expected=read('results/t4/feedback.json')
        self.assertEqual(expected['grid']['cpu_gpu_checked'],3*expected['grid']['conditions'])
        expected['grid']['cpu_gpu_checked']=0
        self.assertEqual(feedback.evaluate(self.data),expected)

class Temporal(unittest.TestCase):
    def setUp(self):
        self.data=read('../numeric.json')

    def test_sequences(self):
        actual=paths.run(self.data)
        self.assertEqual(json.loads(json.dumps(actual,allow_nan=False)),read('results/paths.json'))
        self.assertEqual([r['turns'] for r in actual['rounds']],[[i+1,i+10] for i in range(30,100,10)])
        for r in actual['rounds']:
            self.assertEqual(paths.sha(r['locked']),r['lock'])
            self.assertEqual(r['update'],r['locked']['selected']['two'])
        methods=actual['all']['methods']
        for m in ('always_tools','one','two','frozen'):
            self.assertEqual([methods[m][k] for k in ('final_net','final_strict','hits')],[7147,70,6])

    def test_plateau_and_stopping(self):
        parent={'strict':9,'value':10,'net':33}
        invalid={'strict':8,'value':10,'net':1}
        improved={'strict':10,'value':10,'net':40}
        self.assertFalse(paths.accept(parent,parent))
        self.assertFalse(paths.accept(parent,invalid))
        self.assertEqual(paths.rank_path(parent,invalid),paths.score(parent))
        self.assertEqual(paths.rank_path(parent,improved), (round(83/9,5),10,round(-311/9,5)))
        self.assertFalse(paths.accept(parent,dict(improved,value=9)))

    def test_data_dependencies(self):
        base=paths.run(self.data)['rounds']
        # An observation on an unselected candidate can change the audit but not training.
        unchosen=next(a for a in paths.FIRST if a!=base[0]['update'])
        self.data['long'][unchosen]['rows'][30]['events'][0][0]+=100000
        self.data['long']['pi']['rows'][0]['tools']+=100
        after=paths.run(self.data)['rounds']
        self.assertEqual([r['lock'] for r in base],[r['lock'] for r in after])
        self.assertNotEqual(base[0]['observed'],after[0]['observed'])
        # A chosen outcome can enter only later forecasts. Frozen is a separate control.
        self.data['long'][base[0]['update']]['rows'][30]['events'][0][0]+=100000
        released=paths.run(self.data)['rounds']
        self.assertEqual(base[0]['lock'],released[0]['lock'])
        self.assertNotEqual(base[1]['lock'],released[1]['lock'])
        self.assertEqual(base[1]['locked']['forecasts']['frozen'],released[1]['locked']['forecasts']['frozen'])
        with self.assertRaises(ValueError):
            paths.measure(self.data['long']['pi']['rows'][:9])

if __name__=='__main__':
    unittest.main()
