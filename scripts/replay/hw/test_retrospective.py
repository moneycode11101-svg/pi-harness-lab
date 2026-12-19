"""Independent stage-0 audit. Only local aggregate ledgers are opened."""
import copy
import json
import subprocess
import sys
import unittest
from fractions import Fraction
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import retrospective as r


class RetrospectiveTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = r.read_numeric()
        cls.short = cls.data["short"]
        cls.stats = r.short_stats(cls.short)
        cls.family, cls.items = r.families(cls.short)
        cls.report = r.run()

    def test_reconcile_both_ledgers_and_p7(self):
        cells = self.report["cells"]
        self.assertEqual(cells["audit"]["short_csv_rows"], 67)
        self.assertEqual(cells["audit"]["long_csv_blocks"], 100)
        self.assertEqual(cells["short"]["sessions"], 65)
        self.assertEqual(cells["short"]["fresh"] + cells["short"]["output"], 260814)
        self.assertEqual(cells["long_lower_bound"]["metered"], 999)
        self.assertEqual(cells["unmetered_long"], [{"arm": "hand", "turn": 86}])
        proof = cells["short_cells"]["P"]["proof"]
        self.assertEqual((proof["n"], proof["first"], proof["net"]), (7, 1363, 3762))
        self.assertIsNone(proof["write"])

    def test_fail_closed_before_selection(self):
        bad = copy.deepcopy(self.data)
        bad["short"]["P"]["proof"][-1]["events"][0][0] += 1
        with patch.object(r, "read_numeric", return_value=bad), patch.object(r, "selection") as model:
            with self.assertRaisesRegex(ValueError, "P7"):
                r.run("selection")
            model.assert_not_called()
        bad = copy.deepcopy(self.data)
        bad["long"]["cli"]["rows"][25]["events"][0][1] += 1
        with self.assertRaisesRegex(ValueError, "long CSV"):
            r.check_csv(bad["short"], bad["long"])

    def test_schema_alignment_duplicate_and_missing(self):
        with self.assertRaisesRegex(ValueError, "duplicate"):
            json.loads('{"arm":1,"arm":2}', object_pairs_hook=r.unique_dict)
        bad = copy.deepcopy(self.short)
        bad["files"]["base2"].reverse()
        with self.assertRaisesRegex(ValueError, "order mismatch"):
            r.families(bad)
        bad = copy.deepcopy(self.short)
        for rows in bad["Q"].values():
            rows[1]["kind"] = rows[0]["kind"]
        with self.assertRaisesRegex(ValueError, "repeated"):
            r.families(bad)
        with self.assertRaisesRegex(ValueError, "unmetered"):
            r.summary([dict(events=[], strict=0, value=0, tools=0)])

    def test_pair_coverage(self):
        c = self.report["cells"]
        self.assertEqual((c["short_pairs"], c["pi_pairs"], c["one_label_axis"]), (223, 209, 80))
        self.assertEqual(c["pair_kinds"], dict(external=14, prompt_label=43, tool_count=37,
                                              both=85, untyped=44))
        self.assertEqual(c["missing_grid_cells"]["Q"], ["fieldbase6", "fieldcombined5", "fieldcombined6"])
        self.assertEqual(c["known_precise_edits"], 0)
        for p in c["pairs"]:
            self.assertEqual(p["delta"]["ok"], p["strict_gains"] - p["strict_regressions"])
            self.assertEqual(p["delta"]["net"], p["delta"]["first"] + p["delta"]["tail"])

    def test_crossing_and_quality(self):
        z = self.report["counterexamples"]
        self.assertEqual(z["value_only_hits"], 12)
        self.assertEqual(z["files_winner_by_grade"], {"ok": "context5", "values": "base5"})
        self.assertEqual([z["execution_to_combined"][k]["difference"] for k in ("bbh", "files")],
                         [18, -1015])
        x = z["first_vs_tail"]["files"]
        self.assertEqual((x["first"], x["tail"], x["net"], x["tail_zero"]), (-373, 3997, 3624, 4))
        self.assertEqual(z["posthoc_only"]["upper_bound"], 363)

    def test_evidence_guard(self):
        good = [b"accountA/job1/01", b"accountA/job1/02"]
        for bad in [good[:1], good[:1] * 2, [good[0], b"accountA/job1/03"],
                    [good[0], b"accountB/job1/02"], good + [good[0]]]:
            self.assertFalse(r.evidence_ok(good, bad))
        self.assertFalse(r.evidence_ok([], []))
        self.assertTrue(r.evidence_ok(good, good[::-1]))
        z = self.report["counterexamples"]["evidence"]
        self.assertEqual((z["correct"], z["compression_loss"], z["same_bytes_rejected"]), (47, 47, 235))
        with patch.object(r, "evidence_ok", return_value=True), patch.object(r, "selection") as model:
            with self.assertRaisesRegex(ValueError, "bad evidence"):
                r.run("selection")
            model.assert_not_called()

    def test_grouped_holdouts(self):
        self.assertEqual(self.items["frequencies"], {"1": 82, "2": 11, "3": 1})
        self.assertEqual(len(set(self.family.values())), 6)
        self.assertEqual(self.family["Y"], self.family["R"])  # Y -> T -> P -> R
        self.assertEqual(self.family["A"], self.family["B"])
        ids = {s: {x["kind"] for x in next(iter(group.values()))} for s, group in self.short.items()}
        for s, group in self.family.items():
            for t in self.family:
                if self.family[t] != group:
                    self.assertTrue(ids[s].isdisjoint(ids[t]))
        for mode in ("prefix", "leave_family_out", "single_axis"):
            for fold in self.report["selection"][mode]["folds"]:
                for t in fold["source_suites"]:
                    self.assertNotEqual(fold["held_out"], self.family[t])
                    if mode == "prefix":
                        self.assertLess(r.ORDER.index(t), r.ORDER.index(fold["suite"]))
                self.assertNotIn("cli", fold["pool"])

    def test_hidden_children_and_parent_grades_do_not_change_plan(self):
        for s in ("bbh", "files", "Q", "A", "B"):
            frozen = r.freeze_panel(s, self.stats, self.family)
            altered = copy.deepcopy(self.stats)
            for t in self.family:
                if self.family[t] == self.family[s]:
                    for a, cell in altered[t].items():
                        if t != s or a != r.ANCHOR[s]:
                            altered[t][a] = {}  # no meter, label, answer or behavior accessible
                        else:
                            altered[t][a] = {k: cell[k] for k in ("n", "tools", "tail_zero", "calls")}
            self.assertEqual(frozen, r.freeze_panel(s, altered, self.family))

    def test_past_only_cannot_read_later_scores(self):
        altered = copy.deepcopy(self.stats)
        for s in r.ORDER[2:]:
            altered[s] = {}
        self.assertEqual(r.freeze_panel("files", altered, self.family, prefix=True),
                         r.freeze_panel("files", self.stats, self.family, prefix=True))

    def test_prediction_uses_behavior_when_the_data_support_it(self):
        def cell(tail, tools):
            return dict(n=2, first=1, tail=tail, tools=tools, calls=2 + tools, tail_read=0,
                        tail_zero=0, values=2, ok=2)
        low = {"p": cell(20, 0), "a": cell(10, 0)}
        high = {"p": cell(20, 2), "a": cell(32, 2)}
        history = [(low, 1), (high, 1)]
        self.assertEqual(r.predict(history, ["p", "a"], 2)["order"][0], "p")
        self.assertEqual(r.predict(history, ["p", "a"], 2, (0, 0))["order"][0], "a")

    def test_common_pools_and_equal_family_weight(self):
        z = self.report["selection"]["leave_family_out"]
        self.assertEqual((z["scored_suites"], z["scored_families"], z["abstained_scored"]), (5, 4, 5))
        self.assertEqual(z["behavior_rank_changes"], 0)
        self.assertEqual(z["source_families_to_scored_suites"], {"1": 5})
        self.assertEqual(z["denominators"]["hit_and_same_quality_families"], 4)
        masses = z["denominators"]["extra_if_equal_family_mass"]
        self.assertEqual((masses["fixed"], masses["parent_behavior"]), (3, 4))
        self.assertAlmostEqual(masses["uniform"], 3 + 10 / 13)
        scored = [f for f in z["folds"] if f["pool"]]
        self.assertEqual([len(f["pool"]) for f in scored], [13, 13, 3, 3, 3])
        for f in scored:
            self.assertEqual(f["source_families"], 1)
            self.assertEqual(f["methods"]["fixed"]["order"][0], f["anchor"])
            for name in ("last_cost", "settings", "parent_behavior"):
                self.assertCountEqual(f["methods"][name]["order"], f["pool"])
        macro = z["macro_if_forced"]
        self.assertAlmostEqual(macro["uniform"]["hit"], float((Fraction(2, 13) + Fraction(2, 3)) / 4))
        self.assertAlmostEqual(macro["settings"]["extra_if_equal"], (363 + 1813 + 112 + 1935) / 4)
        self.assertEqual(macro["fixed"]["same_quality"], 0.75)
        self.assertIsNone(scored[1]["evaluation"]["results"]["fixed"]["extra_if_equal"])
        self.assertEqual(self.report["selection"]["prefix"]["scored_suites"], 2)
        self.assertIn("axis_votes", self.report["selection"]["single_axis"]["macro_if_forced"])

    def test_cli_from_outside_study(self):
        p = subprocess.run([sys.executable, "-IB", r.__file__, "--section", "counterexamples"],
                           cwd=r.DATA, capture_output=True, check=True, text=True, timeout=15)
        out = json.loads(p.stdout)
        self.assertEqual(out["new_model_calls"], 0)
        self.assertEqual(out["counterexamples"], self.report["counterexamples"])
        self.assertNotIn("selection", out)


if __name__ == "__main__":
    unittest.main()
