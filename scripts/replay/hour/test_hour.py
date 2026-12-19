import sys
from itertools import accumulate
from pathlib import Path
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import replay as r
import study


class Meters(unittest.TestCase):
    def test_measured_and_scripted_counts_are_separate(self):
        all_live = []
        for a in r.ARMS:
            rows = r.FACTS["live"][a]
            self.assertEqual(len(rows), 3)
            for row, task in zip(rows, r.load("../loadout/tasks.json")["main"]["tasks"]):
                self.assertEqual((row["task"], row["answer"]), (task["id"], task["expected"]))
                self.assertEqual(bool(row["tools"]), bool(task["files"]))
            all_live.extend(e for row in rows for e in row["calls"])
            for mode in ("mixed", "single"):
                wire = r.FACTS["mock_structure"][a+"-"+mode]
                self.assertEqual(wire["user_turns"], 500 if mode == "mixed" else 1)
                self.assertEqual(wire["calls"], wire["tools"] + wire["user_turns"])
                self.assertEqual(wire["matching_transitions"], wire["calls"]-1)
                self.assertEqual(wire["lost_items_per_followup"], int(a != "cli"))
                m = r.replay(r.steps("mixed" if mode == "mixed" else "one_job", a))["end"]
                self.assertEqual((m["calls"], m["tools"]), (wire["calls"], wire["tools"]))
        f, c, o = map(sum, zip(*all_live))
        self.assertEqual((len(all_live), f, c, o), (12, 15184, 40646, 568))
        self.assertEqual(r.FACTS["spent"], dict(fresh=f, cache=c, out=o, net=f+o, gross=f+c+o, calls=12, unknown=0))
        for k in ("cli_paced_local", "cli_paced_one_job"):
            paced = r.FACTS[k]
            self.assertEqual(paced["tail_reminders"], paced["turns"] if k.endswith("local") else paced["requests"])

    def test_calibration_reconstructs_uncached_deltas(self):
        for a in r.ARMS:
            m = r.COEF[a]
            self.assertEqual((m["gap"], m["add_user"], m["add_tool"]),
                             (35, 185, 32) if a == "cli" else (48, 0, 0))
            live, low = r.FACTS["live"][a], r.LOW[a]
            for i in (1, 2):
                residual = live[i]["calls"][0][0] - low[i]["calls"][0][0]
                out_diff = live[i-1]["calls"][-1][2] - low[i-1]["calls"][-1][2]
                self.assertEqual(residual - out_diff, m["add_user"] + m["gap"] - 3)

    def test_short_replay_reproduces_first_cycle(self):
        for suite, sizes in r.SHORT_LENGTHS.items():
            for a in r.ARMS:
                if a not in r.TRIALS[suite]:
                    continue
                measured = r.TRIALS[suite][a]
                m = r.replay(r.repeat_short(suite, a, len(sizes), persistent=False))["end"]
                f, c, o = map(sum, zip(*(ev for row in measured for ev in row["calls"])))
                self.assertEqual((m["fresh"], m["cache"], m["output"]), (f, c, o))
                self.assertEqual(m["tools"], sum(len(row["tools"]) for row in measured))

    def test_search_loads_once_and_off_pattern_cli_is_absent(self):
        for a, count in (("base", 251), ("v2", 250)):
            m = r.replay(r.repeat_short("search", a))["end"]
            self.assertEqual((m["tools"], m["calls"]), (count, count+500))
        with self.assertRaises(ValueError):
            list(r.repeat_short("search", "cli"))

    def test_no_second_start_and_historical_reconstruction(self):
        for a, cost in (("cli", 15369), ("base", 13351)):
            self.assertEqual(study.holdout(a)["actual100"]["net"], cost)
        for seed in (None, 0, 31):
            mapping = r.schedule(seed=seed)
            self.assertEqual(mapping[:100], list(range(100)))
            self.assertEqual(len(mapping), 500)
            self.assertTrue(all(10 <= q < 100 for q in mapping[100:]))
            self.assertTrue(all(i % 10 == q % 10 for i, q in enumerate(mapping)))

    def test_closed_form_for_unbroken_prefix(self):
        for s in r.SCENARIOS:
            for a in r.ARMS:
                steps = list(r.steps(s, a))
                inputs = list(accumulate(v.growth for v in steps))
                outputs = sum(v.output for v in steps)
                result = r.replay(steps)["end"]
                fresh = inputs[-1] + sum(v.gap for v in steps[1:])
                self.assertEqual((result["folds"], result["fresh"], result["net"]), (0, fresh, fresh+outputs))
                self.assertEqual((result["gross"], result["cache"]), (sum(inputs)+outputs, sum(inputs)-fresh))
                at = next(i for i, v in enumerate(steps) if v.turn == 251)
                loss = r.replay(steps, cold_at=[251])["end"]
                self.assertEqual(loss["net"] - result["net"], inputs[at-1] - steps[at].gap)
                self.assertEqual(loss["gross"], result["gross"])

    def test_compression_is_cold_and_retains_recent_work(self):
        seq = list(r.steps("heavy", "v2"))
        baseline = r.replay(seq)["end"]
        x = r.replay(seq, threshold=240000, capacity=272000, marks=range(1,501))
        index, = x["fold_at"]
        before, after = x["series"][index-1], x["series"][index]
        self.assertEqual(index, 478)
        self.assertEqual(after["cache"], before["cache"])
        self.assertLess(after["input_now"], 240000)
        self.assertEqual(baseline["output"], x["end"]["output"])
        self.assertEqual(baseline["tools"], x["end"]["tools"])
        with self.assertRaises(ValueError):
            r.replay(seq, capacity=272000, threshold=360000)
        with self.assertRaises(ValueError):
            r.replay(seq, threshold=2300, capacity=3000)

    def test_small_change_can_reverse_the_pi_ranking(self):
        base = r.replay(r.steps("mixed", "base"))["end"]
        v2 = r.replay(r.steps("mixed", "v2"))["end"]
        one_extra = r.replay(r.steps("mixed", "v2", extra=1))["end"]
        self.assertEqual(base["net"]-v2["net"], 144)
        self.assertEqual(base["later"], v2["later"])
        self.assertEqual(one_extra["net"]-v2["net"], 999)
        self.assertGreater(one_extra["net"], base["net"])


if __name__ == "__main__":
    unittest.main()
