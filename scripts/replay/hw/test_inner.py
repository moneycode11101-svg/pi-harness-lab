"""Run from scripts/replay with python3 -B -m unittest hw.test_inner."""
from dataclasses import replace
import hashlib
import json
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory
import unittest

if __package__:
    from . import inner as h
else:
    import inner as h
import oracle

DATA = json.loads((h.ROOT / "numeric.json").read_bytes())


class InnerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tapes = h.schedule(DATA, "fit", 100, 8)
        cls.engine = h.Replay(DATA, cls.tapes, False)
        cls.base = cls.engine.run([h.BASE])[0]

    def test_certificate(self):
        # At the maximum possible boundary, retaining head+tail = old is enough.
        c = (0, 8000, 2, 1, 96, 96, 96, 96, 371)
        self.assertTrue(h.certified(c, 100))
        self.assertEqual(h.bounds(h.search.adjust(c, 6, 95), 100)[0], 1)
        self.assertFalse(h.certified(h.search.adjust(h.BASE, 2, 55)[:-1] + (740,), 1000))
        self.assertEqual(h.canonical(h.search.adjust(h.BASE, 3, 2), 100), h.BASE)
        self.assertEqual(h.canonical(c, 100)[3:8], (0, h.ALL, h.ALL, h.ALL, h.ALL))
        self.assertNotEqual(h.canonical(h.search.adjust(c, 6, 95), 100), h.canonical(c, 100))

    def test_independent_request_accounting(self):
        worlds = h.schedule(DATA, "drift", 100, 3)
        h.validate_envelope(DATA, worlds)
        policies = [h.BASE, (5, 40000, 0, 0, *([h.ALL] * 4), 371),
                    (0, 8000, 0, 0, 0, 1, 0, 1, 371)]
        rows = h.Replay(DATA, worlds, False).run(policies)
        for p, scores in zip(policies, rows):
            for r, tape in zip(scores, worlds):
                self.assertEqual(r, oracle.check_one(DATA, h.scenario.ARMS[p[0]], p, tape))
                self.assertLessEqual(r[8], h.bounds(p, 100)[1])
                if h.certified(p, 100):
                    self.assertTrue(h.scenario.safe(r))
        bad = h.measurement(rows[-1], rows[0], policies[-1], 100)
        self.assertFalse(bad["eligible"])
        self.assertGreater(bad["missing"], 0)

    def test_no_unscored_safety_loss(self):
        root = h.point(h.BASE, self.base, self.base, 100)
        invalid = [list(x) for x in self.base]
        invalid[0][7] += 1
        with self.assertRaises(AssertionError):
            h.point(h.BASE, invalid, self.base, 100)
        with self.assertRaises(ValueError):
            h.point(h.BASE, invalid[:-1], self.base, 100)
        unprotected = replace(root, p=h.search.adjust(h.BASE, 6, 0),
                              rank=(0, 0, 0, 1, 1, 1, 1), certified=False, stress=1)
        picked = h.select([root, unprotected])
        self.assertEqual(picked["empirical"], unprotected)
        for tag in ("certified", "pi", "stress"):
            self.assertEqual(picked[tag], root)
        unsafe = replace(unprotected, rank=(1, 1, 0, 1, 1, 1, 1))
        self.assertEqual(h.select([root, unsafe])["empirical"], root)
        self.assertRaises(ValueError, h.select, [unsafe])

    def test_generation_and_lineage(self):
        for m in h.METHODS:
            stats, points = h.evolve(self.engine, self.base, m, 58122, 100, 24, 3)
            self.assertEqual(len(points), len(set(x.p for x in points)))
            self.assertEqual(stats["evals"], (len(points) - 1) * len(self.tapes))
            self.assertLessEqual(stats["unique"], 24 * 3)
            for idx, point in enumerate(points[1:], 1):
                self.assertTrue(0 <= point.parent < idx)
                parent = points[point.parent]
                self.assertTrue(parent.safe)
                self.assertEqual([i for i, (a, b) in enumerate(zip(point.p, parent.p))
                                  if a != b], [point.axis])
                self.assertEqual(h.lineage(points, idx)[-1][0], idx)
            again, repeated = h.evolve(self.engine, self.base, m, 58122, 100, 24, 3)
            self.assertEqual(stats["generations"], again["generations"])
            self.assertEqual(stats["ballots"], again["ballots"])
            self.assertEqual(points, repeated)
            locked = h.locked_run(stats, points, 12, {})
            for key in locked["stages"]["matched"].values():
                self.assertLessEqual(locked["choices"][key]["id"], 12)

    def test_stop_after_two_stale_rounds(self):
        # An environment in which every changed configuration costs strictly more.
        class Worse:
            n, evals, gpu = len(self.tapes), 0, False

            def run(inner, policies):
                inner.evals += len(policies) * inner.n
                return [[[row[0]+1, *row[1:]] for row in self.base] for _ in policies]

            def stats(inner):
                return dict(evals=inner.evals, replay_wall_s=0, kernel_s=None)
        stats, points = h.evolve(Worse(), self.base, "context", 82, 100, 12, 8)
        self.assertEqual(stats["stop"], "no_new_survivor")
        self.assertEqual(stats["unique"], 24)
        self.assertEqual([r["stale"] for r in stats["generations"]], [1, 2])
        self.assertEqual(h.select(points)["certified"].p, h.BASE)

    def test_split_and_envelope(self):
        self.assertTrue(all(set(t["seq"][1:]) <= set(range(1, 8)) for t in self.tapes))
        held = h.schedule(DATA, "test", 100, 8)
        self.assertTrue(all(set(t["seq"][1:]) <= {8, 9} for t in held))
        self.assertNotEqual(h.digest(self.tapes), h.digest(held))
        self.assertNotEqual(h.digest(held), h.digest(h.schedule(DATA, "drift", 100, 8)))
        with self.assertRaises(ValueError):
            h.validate_envelope(DATA, [dict(held[0], scale=8)])

    def test_precommit_and_budget(self):
        with TemporaryDirectory() as tmp:
            out = Path(tmp) / "inner.json"
            args = h.argparse.Namespace(out=out, trace=None, blocks=100, seeds=1, n=2,
                                        gpu=False, width=8, generations=2)
            result = h.run(args)
            frozen = out.with_suffix(".lock.json")
            self.assertEqual(hashlib.sha256(frozen.read_bytes()).hexdigest(), result["lock"])
            self.assertEqual(json.loads(frozen.read_text())["policies"],
                             json.loads(out.read_text())["policies"])
            self.assertEqual(result["fit"]["evals"], 2 + sum(r["evals"] for r in result["runs"]))
            self.assertEqual(result["settings"]["subscription_calls"], 0)
            for split in result["sets"].values():
                self.assertEqual(split["evals"], 2 * len(result["policies"]))
            with self.assertRaises(FileExistsError):
                h.run(args)


if __name__ == "__main__":
    unittest.main()
