import json
from dataclasses import replace
import unittest

import forecast as f
import world as w


class TestWorld(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = f.training_rows()
        cls.reader = [o for o in cls.rows if o.design.protocol=="reader"]
        cls.wm = w.World(cls.reader)
        cls.questions,_,_ = f.public_inputs()

    def test_eligibility(self):
        data = json.loads((f.RESULTS/"archive.json").read_bytes())
        sessions = {s["id"]:s for s in data["sessions"]}
        for row in data["rows"]:
            if sessions[row["session"]]["tier"]!="primary":
                row["labels"] = None
        self.assertEqual(w.archive(data),self.rows)
        self.assertEqual(len(self.rows),366)
        self.assertEqual(sum(1-o.y["strict"] for o in self.rows),12)
        self.assertEqual(len(set(o.task for o in self.rows)),40)
        next(s for s in sessions.values() if s["tier"]=="primary")["effort"] = "other"
        with self.assertRaises(ValueError):
            w.archive(data)

    def test_holdout_and_abstention(self):
        train = [o for o in self.rows if o.group!="field"]
        held = [o for o in self.rows if o.group=="field"]
        self.assertFalse({o.session for o in train}&{o.session for o in held})
        self.assertFalse({o.source for o in train}&{o.source for o in held})
        world = w.World(iter(train))
        o = next(o for o in held if o.arm=="fieldbase3")
        with self.assertRaises(w.Unsupported):
            world.forecast(o.query,o.design)
        with self.assertRaises(ValueError):
            w.reader().__class__("reader","freeform",("load_tools",))
        with self.assertRaises(w.Unsupported):
            world.forecast(o.query,replace(o.design,system="new",tools=("load_tools","read")))
        with self.assertRaises(ValueError):
            w.rank(o.query,w.MENU,self.wm,0)
        self.assertRaises(ValueError,w.Query,-2,1,1,False)

    def test_no_grade_as_feature(self):
        self.assertEqual(set(w.Query.__dataclass_fields__),
                         {"prompt_bytes","file_bytes","reads","evidence","turn"})
        for t,q in self.questions.items():
            raw = {"promptBytes":q.prompt_bytes,"estimatedBytes":q.file_bytes,
                   "requiredReads":q.reads,"evidenceRequired":q.evidence,
                   "id":"different","labels":{"strict":0},"event_count":9999}
            self.assertEqual(f.prediction(self.wm,w.Query.before(raw)),f.prediction(self.wm,q))

    def test_predictions_and_rollout(self):
        for t,q in self.questions.items():
            pred = f.prediction(self.wm,q)
            self.assertEqual(set(pred["byArm"]),set(w.ARMS))
            self.assertFalse(pred["promotion"])
            for one in pred["paths"].values():
                path = one["path"]
                self.assertEqual(len(path),len(set(path)))
                self.assertLessEqual(len(path),2)
                self.assertTrue(len(path)==1 or "base" not in path)
            self.assertNotIn("both",pred["paths"])
            self.assertEqual(pred["paths"]["defer"]["path"],["defer","both"])
            y = pred["byArm"]["defer"]
            self.assertEqual(y["evidence"] is None,not q.evidence)
            self.assertAlmostEqual(y["gross"],y["cache"]+y["net"],places=6)
            self.assertAlmostEqual(y["net"],y["fresh"]+y["output"],places=6)
            self.assertFalse(pred["support"]["check"]["informative"])
            self.assertLess(y["first_fresh"],pred["byArm"]["base"]["first_fresh"])
            self.assertEqual(pred["choices"]["joint"],"base" if q.reads else "defer")

    def test_feedback(self):
        o = self.reader[0]
        with self.assertRaises(ValueError):
            self.wm.append_feedback([o])
        with self.assertRaises(ValueError):
            self.wm.append_feedback([self.wm.forecast(o.query,o.design)])
        with self.assertRaises(ValueError):
            self.wm.append_feedback([replace(o,task="new",y=self.wm.forecast(o.query,o.design))])
        new = [replace(x,task="new",group="new",source="new",session="new"+x.arm,
                       y=dict(x.y,strict=0.) if x.arm=="check" else x.y)
               for x in self.reader if x.task==o.task]
        wm2 = self.wm.append_feedback(iter(new))
        self.assertEqual(len(self.wm.rows),12)
        self.assertEqual(len(wm2.rows),16)
        self.assertLess(wm2.forecast(o.query,w.reader(True))["strict"],
                        self.wm.forecast(o.query,w.reader(True))["strict"])
        self.assertEqual(len(wm2.edges[w.reader(),w.reader(True)]),4)

    def test_behavior_matters_only_if_observed(self):
        # Same query, same initial cost and score, different measured traces.
        o = self.reader[0]
        rows = []
        for task,n,passed in (("alpha",0,1),("beta",3,0)):
            for i,d in enumerate([w.reader(),w.reader(True)]):
                y = w.measured(dict(o.y,strict=passed if i else 1,tools=n,calls=n+1))
                rows.append(replace(o,task=task,session=task+str(i),arm=w.ARMS[i],design=d,y=y))
        model = w.World(rows)
        def predict(index,use):
            return model.transition(o.query,w.reader(),w.reader(True),rows[index].y,behavior=use)
        self.assertAlmostEqual(predict(0,False)["strict"],predict(2,False)["strict"])
        self.assertGreater(predict(0,True)["strict"],predict(2,True)["strict"])

    def test_unseen_combination(self):
        d = w.MENU["both"]
        q = self.questions["t01"]
        partial = w.World([o for o in self.reader if o.design!=d])
        self.assertEqual(partial.support(q,d)["observed"],0)
        self.assertGreater(partial.forecast(q,d)["net"],0)
        self.assertRaises(w.Unsupported,partial.transition,q,w.reader(),d,
                          partial.forecast(q,w.reader()))

    def test_accounting(self):
        o = self.reader[0]
        for patch in ({"fresh":0},{"strict":2},{"tools":-1},{"evidence":0},
                      {"format":0},{"calls":1.25},{"cache":None},{"output":float("nan")}):
            with self.assertRaises(ValueError):
                w.measured(dict(o.y,**patch))
        for a in w.ARMS:
            self.assertGreater(self.wm.forecast(w.Query(32,0,9999,False),w.MENU[a])["net"],0)


if __name__=="__main__":
    unittest.main()
