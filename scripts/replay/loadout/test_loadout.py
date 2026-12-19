import copy
import sys
from pathlib import Path
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import check


class Trial(unittest.TestCase):
    def setUp(self):
        self.tasks = check.load("tasks.json")
        self.runs = check.load("results.json")["runs"]

    def measure(self, name, arm):
        return check.sum_rows(self.runs[name][arm], self.tasks[name]["tasks"], arm, check.answers(self.tasks))

    def test_all_legs_and_budget(self):
        report = check.report()
        self.assertTrue(report["accepted"])
        self.assertEqual(report["total"], dict(turns=37, calls=50, tools=12, fresh=21098,
                                               cached=142840, output=966, net=22064, gross=164904))
        main, search = report["measured"]["main"], report["measured"]["search"]
        for a, m in main.items():
            self.assertEqual(m["passed"], 7 if a == "pilot" else 8)
            self.assertEqual(m["first"] + m["later"], m["net"])
            self.assertEqual(m["gross"], m["net"] + m["cached"])
        self.assertEqual([main[a]["net"] for a in ("cli", "base", "v2")], [10536, 2303, 2156])
        self.assertEqual([search[a]["next_cache"] for a in ("base", "pilot", "v2")], [1181, 0, 1041])

    def test_incomplete_pilot_is_not_an_eight_turn_result(self):
        with self.assertRaisesRegex(ValueError, "missing"):
            self.measure("main", "pilot")

    def test_exact_answer_and_tool_delivery(self):
        self.runs["main"]["v2"][4]["answer"] = "971|L3,L5,L4"
        self.assertEqual(self.measure("main", "v2")["passed"], 7)
        self.runs["search"]["v2"][1]["tools"] = []
        with self.assertRaisesRegex(ValueError, "tool trace"):
            self.measure("search", "v2")

    def test_usage_cannot_be_negative_or_warm_at_start(self):
        self.runs["main"]["cli"][0]["calls"][0][1] = 1
        with self.assertRaisesRegex(ValueError, "warm initial"):
            self.measure("main", "cli")
        self.runs["main"]["cli"][0]["calls"][0][0] = -1
        with self.assertRaisesRegex(ValueError, "token count"):
            self.measure("main", "cli")

    def test_estimate_does_not_depend_on_v2_or_reference_answers(self):
        design = check.load("design.json")
        original = check.forecast(self.tasks, self.runs, design)
        subset = {suite: {"pilot": [{"calls": [[arms["pilot"][0]["calls"][0][0]]]}]}
                  for suite, arms in self.runs.items()}
        without_key = copy.deepcopy(self.tasks)
        for plan in without_key.values():
            for task in plan["tasks"]:
                del task["expected"]
        self.assertEqual(original, check.forecast(without_key, subset, design))


if __name__ == "__main__":
    unittest.main()
