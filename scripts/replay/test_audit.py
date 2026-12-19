"""Small, offline diagnostics for the original 10-turn-block model.

These tests pin observations and modelling limits. They do not estimate accuracy.
Run with python3 -B -m unittest test_audit.
"""
from copy import deepcopy
import json
from pathlib import Path
import unittest

import oracle
import scenario

DATA = json.loads(Path(__file__).with_name('numeric.json').read_text())
RECENT = (0, 8000, 0, 0, 9, 9, 0, 0, 371)


def replay(world, policy=RECENT):
    return oracle.check_one(DATA, 'pi', policy, world)


class Audit(unittest.TestCase):
    def test_disk_visits_already_metered(self):
        turns = [i for i, r in enumerate(DATA['refs'], 1) if r['reopen']]
        self.assertEqual(turns, [17, 37, 57, 77, 97])
        for i in turns:
            self.assertEqual(DATA['refs'][i-1]['reopen'], [i-10])
            for arm in scenario.ARMS:
                self.assertEqual(DATA['long'][arm]['rows'][i-1]['tools'], 1)
        # Even with no original history retained, recorded tools remain charged.
        world = scenario.exact(DATA)
        self.assertEqual(replay(world, (0,1,0,0,0,0,0,0,371))[4],
                         sum(t['tools'] for t in DATA['long']['pi']['rows']))

    def test_no_future_demand_in_measured_reference_pairs(self):
        template = scenario.raw_refs(DATA)
        ages = []
        for j, (a,kind_a,b,kind_b) in enumerate(template):
            self.assertEqual((kind_a,kind_b),(0,1))
            self.assertTrue(0<=a<=j and 0<=b<=j)
            ages.append(max(j-a,j-b))
        self.assertEqual(max(ages[1:8]),6)
        self.assertEqual(max(ages[8:]),9)

    def test_one_old_reference_flips_safety(self):
        for part in ('fit','test'):
            world = scenario.scenario(DATA,30,3,part)
            baseline = replay(world)
            self.assertGreater(baseline[5],0)
            self.assertTrue(scenario.safe(baseline))
            edited = deepcopy(world)
            edited['refs'][-1][:2] = [0,0]
            changed = replay(edited)
            self.assertEqual(changed[6:8],[1,1])
            self.assertFalse(scenario.safe(changed))
            self.assertEqual(changed[:6]+changed[8:],baseline[:6]+baseline[8:])

    def test_deleted_records_do_not_return(self):
        world = scenario.scenario(DATA, 8, 0)
        # Synthetic tiny trigger forces a fold each block. Keep the first
        # and latest state. The second state must not reappear at later folds.
        world['refs'] = [[0,0,max(0,j-1),0] for j in range(8)]
        policy = (0,1,0,1,1,0,0,0,371)
        self.assertEqual(replay(world, policy)[6:8],[0,0])
        world['refs'][4] = world['refs'][7] = [1,0,1,0]
        self.assertEqual(replay(world, policy)[6:8],[2,4])

    def test_replay_safety_is_not_correctness(self):
        result = replay(scenario.exact(DATA))
        self.assertTrue(scenario.safe(result))
        self.assertEqual(sum(r['strict'] for r in DATA['long']['pi']['rows']),99)
        self.assertEqual(sum(r['value'] for r in DATA['long']['pi']['rows']),100)

    def test_noop_fold_skipped(self):
        world = scenario.scenario(DATA,30,3,'fit')
        forced = replay(world,(0,8000,65536,0,0,0,0,0,371))
        natural = replay(world,(0,250000,65536,0,0,0,0,0,371))
        self.assertEqual(forced[8:11],natural[8:11])
        self.assertEqual(forced[2:5],natural[2:5])
        self.assertEqual(sum(forced[:2]),sum(natural[:2]))
        self.assertEqual(forced,natural)
        self.assertEqual((forced[5],forced[11],forced[0]),(0,1,95870))
        # Reconstruct pre-fix cost by forcing the former 27 cold requests.
        previous = deepcopy(world)
        previous['reset'][3:] = [1]*27
        old = replay(previous,(0,250000,65536,0,0,0,0,0,371))
        self.assertEqual((old[11],old[0]),(28,1465280))


if __name__=='__main__':
    unittest.main()
