"""python3 -I -B test_benchmarks.py
HW_EVIDENCE_ROOT="$ROOT" python3 -I -B test_benchmarks.py for the private audit, too.
"""
import os
import sys
import unittest
from copy import deepcopy
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parent))
from benchmarks import build, compare, item, summarize


class Outcomes(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.report = build(os.environ.get("HW_EVIDENCE_ROOT"))
        cls.s = cls.report["suites"]

    def test_observations_with_same_totals_can_lose_a_different_item(self):
        def sequence(labels, cost):
            return [item(i,f"task-{i}",dict(strict=x,value=1,tools=0,events=[[cost,0,1]]))
                    for i,x in enumerate(labels,1)]
        before = sequence([1,0],20)
        after = sequence([0,1],5)
        result = compare(before, after)
        self.assertTrue(result["cheaper"])
        self.assertEqual((result["lost"],result["gained"]),([1],[2]))
        self.assertFalse(result["eligible"])
        self.assertFalse(compare(before,before)["eligible"])
        self.assertTrue(compare(before, sequence([1,1],10))["eligible"])

    def test_require_exact_item_level_and_denominator_alignment(self):
        rows = [item(i,f"q{i}",dict(strict=1,value=1,tools=0,events=[[5,6,7]]),
                     level="easy",checks=(1,1)) for i in (1,2)]
        for field, changed in [("level","hard"),("id","q40"),("turn",3),("value",None),
                               ("checks",(4,4)),("start",True)]:
            other = deepcopy(rows)
            other[1][field] = changed
            with self.assertRaises(ValueError):compare(rows,other)
        for other in (rows[:1],rows[::-1],[]):
            with self.assertRaises(ValueError):compare(rows,other)
        with self.assertRaises(ValueError):summarize(rows+rows)

    def test_keep_quality_and_cost_gates_separate(self):
        before = [item(1,"q",dict(strict=0,value=1,tools=1,events=[[4,11,1]]),checks=(8,9))]
        after = [item(1,"q",dict(strict=0,value=0,tools=1,events=[[1,11,1]]),checks=(7,9))]
        diff = compare(before,after)
        self.assertTrue(diff["cheaper"])
        self.assertEqual(diff["losses"]["checks"],[1])
        self.assertEqual(diff["losses"]["value"],[1])
        self.assertFalse(diff["eligible"])
        self.assertIsNone(summarize(before)["per_success"])

    def test_long_observation_is_not_a_price_only_win(self):
        suite = self.s["long100"]
        a = suite["arms"]
        self.assertEqual(set(suite["eligible_vs_both"]),{"book","tools"})
        self.assertEqual(a["pi"]["strict_miss"],[70])
        self.assertEqual(a["pi"]["value_miss"],[])
        self.assertEqual(a["lazy"]["strict_miss"],[72,74])
        self.assertEqual(a["hand"]["missing"],[86])
        self.assertEqual(a["hand"]["strict_miss"],[61,86])
        self.assertIsNone(a["hand"]["per_success"])
        self.assertIsNone(a["hand"]["rows"][85]["cost"])
        self.assertIsNone(suite["comparisons"]["cli"]["hand"]["saved"])
        self.assertFalse(suite["comparisons"]["cli"]["pi"]["eligible"])
        for arm,expected in {"cli":(15369,2318,13051),"pi":(13351,1264,12087),
                             "book":(12687,2266,10421),"tools":(13084,1940,11144)}.items():
            m = a[arm]
            self.assertEqual((m["net"],m["first"]["net"],m["followup"]["net"]),expected)
        self.assertEqual(a["cli"]["first"]["cache"],8448)
        self.assertEqual(a["book"]["resume"],[86])
        self.assertTrue(all(v["checks"]==dict(passed=8410,total=8410,items=10) for v in a.values()))
        self.assertEqual(suite["comparisons"]["pi"]["book"]["saved"],664)
        self.assertEqual(suite["comparisons"]["pi"]["tools"]["saved"],267)

    def test_terminal_sessions_and_levels(self):
        suite=self.s["terminal9"]
        a=suite["arms"]
        for name,m in a.items():
            self.assertEqual(m["strict"],9)
            self.assertEqual(m["sessions"],9)
            self.assertEqual(m["checks"],dict(passed=24,total=24,items=9))
            self.assertIsNone(m["value"])
            levels=[s["arms"][name] for s in suite["levels"].values()]
            self.assertEqual([v["n"] for v in levels],[3,3,3])
            self.assertEqual(sum(v["net"] for v in levels),m["net"])
            self.assertEqual(sum(v["first"]["net"] for v in levels),m["first"]["net"])
        self.assertEqual([a[x]["net"] for x in ("cli","pi")],[120075,42570])
        self.assertEqual(a["pi"]["per_success"],4730)
        comparison=suite["comparisons"]["cli"]["pi"]
        self.assertEqual(comparison["saved"],77505)
        self.assertEqual(comparison["followup_saved"],-9094)
        self.assertTrue(comparison["eligible"])

    def test_ledger_exact_digests_and_fields(self):
        s=self.s["ledgerA8"]
        site=s["arms"]["pi-site"]
        self.assertEqual((site["strict"],site["value"],site["strict_miss"]),(6,None,[3,6]))
        self.assertEqual(site["fields"],dict(passed=18,total=22,items=8))
        self.assertEqual(s["arms"]["pi-all"]["per_success"],309)
        self.assertAlmostEqual(site["per_success"],2008/6)
        result=s["comparisons"]["pi"]["pi-site"]
        self.assertEqual(result["saved"],464)
        self.assertEqual(result["losses"]["fields"],[3,6])
        self.assertFalse(result["eligible"])
        self.assertFalse(s["eligible"]["pi"])

    def test_short_no_missing_comparators_or_pooling(self):
        bbh=self.s["bbh"]
        self.assertEqual(bbh["baselines"],dict(cli="cli",pi="base5"))
        self.assertEqual(len(bbh["arms"]),14)
        self.assertTrue(all(x["strict"]==x["value"]==12 for x in bbh["arms"].values()))
        self.assertEqual(bbh["arms"]["combined2"]["net"],2515)
        self.assertEqual(self.s["files"]["comparisons"]["cli"],{})
        self.assertEqual(self.s["T"]["comparisons"]["pi"],{})
        self.assertEqual(self.s["files"]["arms"]["base5"]["strict_miss"],[1,4,6,9])
        self.assertEqual(self.s["files"]["arms"]["base5"]["value_miss"],[])
        self.assertEqual(self.s["T"]["arms"]["cli"]["rows"][10]["id"],
                         self.s["P"]["arms"]["proof"]["rows"][6]["id"])
        self.assertNotIn("pooled", self.report)

    def test_prefix_and_complete_experiments_stay_separate(self):
        s15,s20 = self.s["inventory15"],self.s["inventory20"]
        self.assertEqual(s15["arms"]["pi"]["net"],8803)
        self.assertEqual(s15["arms"]["pi_tuned"]["net"],2959)
        self.assertEqual(s20["arms"]["pi_tuned"]["net"],3524)
        self.assertEqual(s15["arms"]["pi_tuned"]["rows"],s20["arms"]["pi_tuned"]["rows"][:15])
        self.assertIsNone(s20["baselines"]["pi"])
        self.assertEqual(self.s["cache4"]["arms"]["tinytest"]["net"],1917)

    def test_all_suites_reconcile_requests_and_turns(self):
        for suite in self.s.values():
            for name,a in suite["arms"].items():
                for key in ("fresh","cache","output","net","gross","calls"):
                    self.assertEqual(a[key],a["first"][key]+a["followup"][key],name)
                    self.assertEqual(a[key],sum(r["cost"][key] for r in a["rows"] if r["cost"]),name)
                self.assertEqual(a["gross"],a["net"]+a["cache"])
                self.assertEqual(a["net"],a["fresh"]+a["output"])
                self.assertEqual(a["strict"],sum(r["strict"] for r in a["rows"]))
                self.assertEqual(a["tools"],sum(r["tools"] for r in a["rows"]))

    @unittest.skipUnless(os.environ.get("HW_EVIDENCE_ROOT"),"optional private evidence root")
    def test_private_score_sources(self):
        audit=self.report["source_audit"]
        self.assertEqual(audit["long100"]["rescored"],999)
        self.assertEqual(audit["long100"]["predicate_checks"],84100)
        self.assertEqual(audit["terminal9"]["receipts"],18)
        self.assertEqual(audit["terminal9"]["test_files"],23)
        self.assertEqual(audit["short"]["bbh_and_files_prompt_hash_matches"],298)
        self.assertEqual(audit["short"]["unique_ids"],94)
        self.assertEqual(audit["inventory"]["reused_turns"],15)


if __name__=="__main__":
    unittest.main()
