"""Determinism, population accounting, saturation, and safety constraints."""
import json, unittest
from pathlib import Path
from engine import Serial, unit_checks
from search import evolve,fullgrid
from scenario import BASE,worlds,eligible,exact,safe
from scoring import score,summarize
DATA=json.loads((Path(__file__).resolve().parent/'numeric.json').read_bytes())
class Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.env=Serial(DATA,worlds(DATA,30,'fit',4))
        cls.ref=cls.env.run([BASE])[0]
    def test_checks(self):
        self.assertEqual(unit_checks(DATA)['checks'],4956)
    def test_repeated(self):
        def run():return evolve(self.env,self.ref,size=6,generations=4)
        a,b=run(),run()
        self.assertEqual(a['curve'],b['curve'])
        self.assertEqual(a['library'],b['library'])
        self.assertEqual(a['samples'],b['samples'])
        self.assertEqual(a['positions'],96)
        self.assertEqual(a['evals'],384)
        self.assertLessEqual(a['unique'],96)
        self.assertGreater(len(a['library']),0)
        self.assertEqual(a['rank'][0],0)
        self.assertTrue(eligible(a['top']))
    def test_noop(self):
        w=worlds(DATA,30,'fit',4)[3]
        env=Serial(DATA,[w]);result=env.run([(0,f,65536,0,0,0,0,0,371)for f in (8000,250000)])
        self.assertEqual(result[0],result[1])
        self.assertEqual(result[0][0][0],95870)
    def test_control(self):
        for method in ('blind','uniform'):
            x=evolve(self.env,self.ref,size=6,generations=4,method=method)
            self.assertEqual(x['evals'],384)
            self.assertEqual(sum(g['events'].get('retrieved',0)for g in x['curve']),0)
    def test_guard(self):
        self.assertEqual(len(fullgrid()),1708)
        self.assertTrue(all(eligible(p)for p in fullgrid()))
        costs=[row.copy()for row in self.ref]
        costs[0][0]=1;costs[0][7]=1
        self.assertLess(score(self.ref,self.ref),score(costs,self.ref))
        costs[0][7]=0;costs[0][8]=272001
        self.assertFalse(safe(costs[0]))
        self.assertLess(score(self.ref,self.ref),score(costs,self.ref))
        self.assertEqual(summarize(self.ref,self.ref)['net_ppm'],1000000)
    def test_price(self):
        x=[r[:]for r in self.ref]
        for r in x:r[0]-=1;r[1]+=1
        self.assertLess(score(x,self.ref),score(self.ref,self.ref))
        self.assertEqual(score(x,self.ref,10000),score(self.ref,self.ref,10000))
    def test_hold(self):
        for w in worlds(DATA,25):
            self.assertTrue(set(w['seq'][1:])<=set(range(1,8)))
        for w in worlds(DATA,25,'test'):
            self.assertTrue(set(w['seq'][1:])<={8,9})
        self.assertFalse(eligible((7,)+BASE[1:]))
        self.assertFalse(eligible((8,)+BASE[1:]))
    def test_bad(self):
        for p in [(),(3,),(-1,)+BASE[1:],(0,-1)+BASE[2:],(0,)+BASE[1:8]+(0,)]:
            with self.assertRaises(ValueError):self.env.run([p])
if __name__=='__main__':unittest.main()
