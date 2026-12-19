"""Cross-check the 400k interpretation without regenerating schedules or calling models."""
import json
from hashlib import sha256
from pathlib import Path
import unittest
import persistence as p

HERE=Path(__file__).resolve().parent

class Audit(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        data=(HERE/'results/t4/large.json').read_bytes()
        cls.raw=json.loads(data)
        cls.d=p.analyze(cls.raw)
        cls.d['sha256']=sha256(data).hexdigest()
        cls.x=cls.d['groups']['test']

    def test_same_records_and_ranks(self):
        self.assertEqual(self.d,json.loads((HERE/'results/persistence.json').read_bytes()))
        ranks=[]
        for split in self.d['groups'].values():
            for arm,entry in split.items():
                for v in entry['windows'].values():
                    self.assertEqual(v['all']['n'],32)
                    self.assertEqual(sum(a['n'] for a in v['by_state'].values()),32)
                    for k in ('base','late'):
                        for m in p.COST:
                            self.assertEqual(v['all'][k][m],sum(a[k][m] for a in v['by_state'].values()))
                    self.assertEqual(len(v['by_trigger']),6)
                    ranks.append(min(v['by_trigger'],key=lambda k:v['by_trigger'][k]['net']))
        self.assertEqual(ranks,['400/240']*32)

    def test_grouped_judgments(self):
        for name,k in [('pi',37.52847),('cli',49.92328)]:
            stable=self.x[name]['by_state']['none-0']
            trouble=self.x[name]['by_state']['reset-1000']
            self.assertEqual([stable[v] for v in ('win','tie','loss')],[52,12,0])
            self.assertEqual([trouble[v] for v in ('win','tie','loss')],[0,12,52])
            self.assertLess(stable['net_pct'],0)
            self.assertGreater(stable['gross_pct'],0)
            self.assertAlmostEqual(stable['late_only']['median_winning_ppm'],k,places=4)
            self.assertEqual(stable['late_only']['finite_win_count'],52)
            self.assertGreater(stable['common']['median_winning_ppm'],k)
            self.assertGreater(trouble['late']['hit_pct'],trouble['base']['hit_pct'])
            self.assertGreater(trouble['late']['net'],trouble['base']['net'])

    def test_threshold_math(self):
        x=self.x['pi']['windows']['10000/371']['by_state']['none-0']
        self.assertEqual(x['net_change'],-532870)
        for k,extra in [('late_only',18649571771),('common',5520825102)]:
            self.assertAlmostEqual(x[k]['aggregate_ppm'],532870*10**6/extra)
        self.assertIsNone(p.break_even(-1,1))
        self.assertIsNone(p.break_even(2,0))
        self.assertIsNone(p.break_even(0,1))
        y=self.x['pi']['windows']['10000/371']['all']
        self.assertAlmostEqual(y['equal_extra_per_fold_to_offset_loss']*y['saved_folds'],y['net_change'])
        self.assertIsNone(x['equal_extra_per_fold_to_offset_loss'])

    def test_no_bad_context_or_unmatched_counters(self):
        data=self.raw['sets']['test']['1000']['prices']['371']['cli']['rows_by_trigger']
        a,b=data['240000'][0],data['360000'][0]
        for pos in [0,1,2,3,4,6,7,8,15,16,20]:
            altered=list(b)
            altered[pos]+=500000
            with self.assertRaises(ValueError):
                p.pair(a,altered)
        with self.assertRaises(ValueError):
            p.compare([])

if __name__=='__main__':
    unittest.main()
