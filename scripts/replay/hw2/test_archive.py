"""Offline checks against the portable ledgers, plus a local-only rebuild."""
import collections
import copy
import importlib.util
import json
from pathlib import Path
import unittest


spec = importlib.util.spec_from_file_location("hw2_archive", Path(__file__).with_name("archive.py"))
a = importlib.util.module_from_spec(spec)
spec.loader.exec_module(a)


class ArchiveTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = a.validate(a.load(a.TARGET))
        cls.tasks, cls.configs, cls.sessions = (a.index(cls.data[k]) for k in ("tasks", "configs", "sessions"))
        cls.cells = {(r["session"], r["turn"]): r for r in cls.data["rows"]}

    def test_counts_and_control_boundary(self):
        self.assertEqual(len(self.cells), 1646)
        self.assertEqual(len({t["shared_source"] for t in self.tasks.values()}), 211)
        self.assertEqual(collections.Counter(s["tier"] for s in self.sessions.values()),
                         {"primary": 48, "external": 45, "control": 3, "incomplete": 1})
        primary = [r for r in self.cells.values() if self.sessions[r["session"]]["tier"] == "primary"]
        self.assertEqual(len(primary), 366)
        self.assertEqual({r["session"] for r in primary if not r["labels"]["strict"]},
                         {"files:base5", "files:base11", "files:context2"})
        self.assertEqual(sum(r["labels"]["strict"] for r in primary), 354)
        self.assertTrue(all(r["labels"]["value"] == 1 for r in primary))
        self.assertEqual({k for k, s in self.sessions.items() if s["tier"] == "control"},
                         {"long:cli", "bbh:cli", "T:cli"})
        self.assertEqual({k for k, s in self.sessions.items() if s["tier"] == "incomplete"},
                         {"long:hand"})

    def test_every_short_and_long_cell_matches_numeric_ledger(self):
        ledger = a.ledger()
        panels = dict(ledger["short"], long={k: v["rows"] for k, v in ledger["long"].items()})
        count = 0
        for panel, arms in panels.items():
            for arm, rows in arms.items():
                for i, src in enumerate(rows, 1):
                    row = self.cells[f"{panel}:{arm}", i]
                    y = row["labels"]
                    self.assertEqual((y["strict"], y["value"]), (src["strict"], src["value"]))
                    if panel != "long":
                        self.assertEqual(self.tasks[row["task"]]["shared_source"], f"short:{src['kind']}")
                    if src["events"]:
                        self.assertEqual(y["calls"], len(src["events"]))
                        self.assertEqual(y["tools"], src["tools"])
                        for j, k in enumerate(("fresh", "cache", "output")):
                            self.assertEqual(y[k], sum(e[j] for e in src["events"]))
                            self.assertEqual(y["first_" + k], src["events"][0][j])
                        self.assertEqual(y["tail_zero"], sum(e[1] == 0 for e in src["events"][1:]))
                    else:
                        self.assertEqual((panel, arm, i), ("long", "hand", 86))
                        self.assertIsNone(y["calls"])
                        self.assertIsNone(y["tools"])
                    count += 1
        self.assertEqual(count, 1564)

    def test_pilot_uses_only_static_features(self):
        raw = a.load(a.HW / "results" / "feedback_input.json")
        for seq, src in enumerate(raw["rows"], 1):
            task = a.PILOT[src["task"]]
            arm = a.PILOT_ARMS[src["arm"]]
            row = self.cells["hw1_" + task + ":" + arm, 1]
            self.assertEqual(row["sequence"], seq)
            for k in ("strict", "value", "format", "evidence"):
                self.assertEqual(row["labels"][k], src[k])
            self.assertEqual(row["labels"]["fresh"], sum(e["fresh"] for e in src["events"]))
            self.assertEqual(row["features"]["read_visible"], int(arm in ("base", "check")))
            self.assertIsNone(row["features"]["system_chars"])
            self.assertEqual(row["features"]["estimatedBytes"], (0, 82, 28)[src["task"]])
            self.assertEqual(row["features"]["promptBytes"], (231, 278, 225)[src["task"]])
        self.assertEqual(sum(r["labels"]["evidence"] is not None for r in self.cells.values()), 8)
        for row in self.cells.values():
            self.assertFalse(set(row["features"]) & (set(row["labels"]) | {"session", "task", "sequence"}))

    def test_external_comparisons_and_shared_groups(self):
        for panel, expected in {"G": [4, 3, 3], "J": [3, 2], "P": [7, 6], "R": [4, 3]}.items():
            scores = []
            for sid, s in self.sessions.items():
                if s["panel"] == panel:
                    self.assertEqual(s["tier"], "external")
                    scores.append(sum(r["labels"]["strict"] for (name, _), r in self.cells.items()
                                      if name == sid))
            self.assertEqual(sorted(scores), sorted(expected))
        self.assertEqual(len({self.tasks[k]["shared_source"] for k in ("P:7", "Z:6", "T:11")}), 1)
        for panels in (("P", "R", "Z", "Y", "T"), ("long",), ("A", "B"), ("G", "J")):
            self.assertEqual(len({t["group"] for t in self.tasks.values() if t["panel"] in panels}), 1)
        earlier = [r["labels"] for r in self.cells.values() if r["session"].startswith("prompt_")]
        self.assertEqual(len(earlier), 70)
        self.assertEqual(sum(r["calls"] for r in earlier), 157)
        self.assertTrue(all(y["value"] is None for y in earlier))
        self.assertTrue(all(r["labels"]["cache_write"] is None
                            for r in self.cells.values() if r["session"].startswith("long:")))

    def test_reject_contamination(self):
        for fault in ("leak", "split", "control", "raw", "duplicate", "free"):
            with self.subTest(fault=fault):
                bad = copy.deepcopy(self.data)
                if fault == "leak":
                    bad["rows"][0]["features"]["fresh"] = 1
                elif fault == "split":
                    a.index(bad["tasks"])["P:7"]["group"] = "disjoint"
                elif fault == "control":
                    a.index(bad["sessions"])["bbh:cli"]["tier"] = "primary"
                elif fault == "raw":
                    bad["configs"][0]["role"] = "unapproved text"
                elif fault == "duplicate":
                    bad["rows"].append(bad["rows"][0])
                elif fault == "free":
                    next(r for r in bad["rows"] if r["labels"]["calls"] is None)["labels"]["fresh"] = 0
                with self.assertRaises(ValueError):
                    a.validate(bad)

    @unittest.skipUnless((a.DEFAULT_SOURCE / "long" / "pi-100-evidence.zip").is_file(),
                         "original offline sources are not part of the portable study")
    def test_optional_byte_exact_rebuild(self):
        rebuilt = a.build()
        self.assertEqual((json.dumps(rebuilt, separators=(",", ":"), allow_nan=False) + "\n").encode(),
                         a.TARGET.read_bytes())
        self.assertEqual(a.build(primary_only=True)["rows"],
                         [r for r in rebuilt["rows"] if self.sessions[r["session"]]["tier"] == "primary"])


if __name__ == "__main__":
    unittest.main()
