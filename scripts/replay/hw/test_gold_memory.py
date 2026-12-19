"""Independent checks of the public packet admission and grading boundary."""
import copy
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gold_memory as g


class GoldMemoryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.out = g.run()
        cls.wire = cls.out["wire"]
        cls.rows = [r for part in g.archive(g.LOCOMO)["parts"] for r in part["rows"]]

    def test_report_reproduces(self):
        saved = Path(__file__).resolve().parent / "results" / "gold_memory.json"
        self.assertEqual(json.loads(saved.read_bytes()), self.out)
        self.assertEqual(self.out["previously_unseen_groups"], 0)
        self.assertEqual(self.out["longmem_split_groups"], dict(train=181, dev=81, test=190))

    def test_boundary_no_truncation(self):
        big, small = g.Offer(8000, 6100, 101), g.Offer(2000, 1600, 34)
        self.assertIsNone(g.admit([big, small], 1599))
        self.assertEqual(g.admit([big, small], 1600), 1)
        self.assertEqual(g.admit([big, small], 6099), 1)
        self.assertEqual(g.admit([big, small], 6100), 0)
        with self.assertRaises(ValueError):
            g.admit([big, big], 9999)
        with self.assertRaises(ValueError):
            g.admit([g.Offer(2000, -1, 5)], 2000)

    def test_freeze_precedes_judgment(self):
        offer = g.Offer(2000, 1900, 5)
        with patch.object(g, "freeze", wraps=g.freeze) as lock:
            def judge():
                self.assertEqual(lock.call_count, 1)
                return {"x": [[g.Judgment(1)]]}, [0], [True]
            z = g.assess({"x": [[offer]]}, (1850, 1950), "x", judge)
        self.assertEqual(z["caps"]["1850"]["cost_winners"], [])
        self.assertEqual(z["caps"]["1950"]["cost_winners"], ["x"])

    def test_metadata_cannot_change_admission(self):
        original = self.rows[:10]
        modified = copy.deepcopy(original)
        for i, row in enumerate(modified):
            row.update(i=4000+i, group=50+i, gold=1, role=2, kind=1)
            for orient in row["scores"][g.RETRIEVER]:
                for item in orient:
                    item[0:2] = [0, 0]
        old = g.wire_panel(original, True)
        new = g.wire_panel(modified, True)
        self.assertEqual(old["plan_sha256"], new["plan_sha256"])
        self.assertNotEqual(old["caps"]["8000"]["metrics"], new["caps"]["8000"]["metrics"])
        self.assertEqual(g.expansions(original)["plan_sha256"], g.expansions(modified)["plan_sha256"])

    def test_independent_direct_count(self):
        for cap, row in self.wire["locomo"]["caps"].items():
            for j, label in enumerate(("repeated", "grouped")):
                hits, sent, cost = 0, 0, 0
                for r in self.rows:
                    tier = 1 if r["wire"][1][j] <= int(cap) else 0
                    if r["wire"][tier][j] > int(cap):
                        continue
                    sent += 1
                    cost += r["wire"][tier][j]
                    hits += r["scores"]["mix-split"][0][tier][1] == r["gold"]
                z = row["metrics"][label]
                self.assertEqual((hits, sent, cost), (z["complete"], z["sent"], z["spent"]))
                self.assertEqual(z["complete"] + z["sent_incomplete"] + z["deferred"], 1527)
                self.assertEqual(row["cost_winners"], [])

    def test_regression_and_joint_cost(self):
        r = self.wire["locomo"]["caps"]["6000"]
        p = r["comparisons"]["grouped"]
        self.assertEqual((p["both"], p["gained"], p["lost"], p["neither"]), (1021, 160, 1, 345))
        self.assertEqual((p["groups_better"], p["groups_worse"]), (10, 0))
        self.assertEqual(p["change_on_both"], 2151097)
        self.assertEqual(r["metrics"]["grouped"]["missing_utterances"], 558)
        self.assertEqual(self.wire["locomo"]["caps"]["8000"]["comparisons"]["grouped"]["change_on_both"],
                         -2564571)
        bad, = self.wire["regression_examples"]
        self.assertEqual((bad["small_units"], bad["large_units"]), (47, 171))
        self.assertEqual((bad["small_hits"], bad["large_hits"]), (1, 0))
        self.assertEqual(sum(k[1] for k in bad["lengths"]), 7526)

    def test_posthoc_expansion_bounds(self):
        z = self.wire["expansions"]
        self.assertEqual(z["minimum_joint_cost"], 6996)
        r = z["caps"]["6000"]
        self.assertEqual(r["metrics"]["fourfold"]["complete"], 1087)
        self.assertEqual(r["comparisons"]["fourfold"]["lost"], 0)
        self.assertEqual(r["metrics"]["both_lower"]["tiers"], {"2000": 1527})
        high = z["caps"]["8000"]["metrics"]
        self.assertEqual([high[m]["complete"] for m in ("both_lower", "both_upper")], [1259, 1352])
        self.assertEqual(high["both_lower"]["spent"], high["both_upper"]["spent"])

    def test_ambiguous_union_and_no_cost_win_for_unknown_success(self):
        sample = copy.deepcopy(self.rows[0])
        sample["gold"] = 2
        for r in sample["scores"][g.RETRIEVER][0]:
            r[0:2] = [0, 1]
        sample["wire"] = [[2000, 1500], [8000, 5900]]
        z = g.expansions([sample])["caps"]["8000"]
        self.assertEqual(z["metrics"]["both_lower"]["complete"], 0)
        self.assertEqual(z["metrics"]["both_upper"]["complete"], 1)
        self.assertEqual(z["cost_winners"], [])

    def test_longmem_panels(self):
        marked = self.wire["longmem_m"]["caps"]
        strict = self.wire["longmem_m_conservative"]["caps"]
        self.assertEqual(marked["7500"]["metrics"]["grouped"]["deferred"], 48)
        self.assertEqual(marked["8000"]["metrics"]["grouped"]["complete"], 72)
        self.assertEqual(strict["7500"]["metrics"]["grouped"]["sent_incomplete"], 3)
        self.assertEqual(strict["8000"]["metrics"]["grouped"]["failed"], 14)
        self.assertEqual(self.wire["longmem_m"]["plan_sha256"],
                         self.wire["longmem_m_conservative"]["plan_sha256"])
        r = self.out["recent"]["results"]["caps"]["16000"]["metrics"]
        self.assertEqual([r[m]["complete"] for m in ("recent", "bm", "dense")], [10, 149, 172])
        z = self.out["roles"]["M"]["8000"]["marked"]["caps"]["8000"]
        self.assertEqual(z["metrics"]["most_rows"]["complete"], 161)
        self.assertEqual(z["comparisons"]["most_rows"]["lost"], 4)


if __name__ == "__main__":
    unittest.main()
