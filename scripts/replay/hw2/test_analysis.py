import copy
import unittest

import archive
import backtest
import evaluate
import forecast as f
import online
import phase
import prefix
import prospective
import quality
import score
import session
import session_eval
import simulate
import structural
import transfer
import world as w


class TestMeasurement(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.measured,cls.lock=prospective.freeze_inputs()
        cls.rows=f.training_rows()
        cls.results=prospective.run(cls.measured,cls.lock,cls.rows)

    def test_aggregate_and_pairs(self):
        report=self.results["frozen"]
        self.assertEqual(report["observed"]["n"],16)
        self.assertEqual(report["observed"]["strict"],16)
        self.assertEqual(report["observed"]["net"],23031)
        self.assertEqual(report["observed"]["calls"],28)
        self.assertEqual(report["observed"]["evidence_n"],8)
        self.assertEqual(report["policies"]["always_base"]["net"],5742)
        self.assertEqual(report["policies"]["joint"]["net"],5439)
        self.assertEqual(report["policies"]["joint"]["selected"],report["policies"]["explicit_read"]["selected"])
        self.assertEqual(report["models"]["prediction"]["rank"]["net"]["pairs"],24)
        self.assertEqual(report["models"]["prediction"]["rank"]["net"]["macro"],1)
        self.assertEqual(report["models"]["prediction"]["rank"]["strict"]["pairs"],0)
        self.assertIsNone(report["models"]["prediction"]["rank"]["strict"]["macro"])
        self.assertAlmostEqual(report["models"]["prediction"]["errors"]["net"]["wape"],.0455227856)
        self.assertIsNone(report["models"]["prediction"]["errors"]["errors"]["wape"])
        self.assertNotEqual(report["policies"]["joint"]["net"],report["observed"]["net"])
        self.assertAlmostEqual(report["policies"]["uniform"]["net"],23031/4)
        self.assertEqual(self.results["effects"]["defer"]["net"]["cases"]["t02"]["actual"],104)
        self.assertEqual(self.results["effects"]["interaction"]["net"]["cases"]["t02"]["actual"],-4)
        self.assertEqual(self.results["feedback_development_only"]["kept_even_if_slower"],8)

    def test_tampered_data(self):
        for k,v in (("complete",False),("mode","mock"),("lock","changed"),("effort","other")):
            with self.assertRaises(ValueError):
                prospective.verify(dict(self.measured,**{k:v}),self.lock)
        for k,v in (("task","x"),("net",0),("calls",7),("strict",0),("complete",False),
                    ("unknown",1),("tools",8),("first_fresh",7),("evidence",None)):
            d=copy.deepcopy(self.measured)
            d["rows"][0][k]=v
            with self.assertRaises(ValueError,msg=k):
                prospective.verify(d,self.lock)
        with self.assertRaises(ValueError):
            prospective.verify(dict(self.measured,rows=self.measured["rows"][:-1]),self.lock)

    def test_no_future_in_feedback(self):
        cases=prospective.cases(self.measured,self.lock)
        model=prospective.pilot(self.rows)
        info=prospective.reader_info(self.lock)
        old=prospective.walk(model,cases,info)
        cases["t04"]["actual"]["defer"]["strict"]=0
        now=prospective.walk(model,cases,info)
        self.assertEqual([x["choice"] for x in old["steps"].values()],
                         [x["choice"] for x in now["steps"].values()])
        self.assertEqual([x["rows_before"] for x in old["steps"].values()],[12,16,20,24])
        self.assertEqual(len(model.rows),12)

    def test_precision_and_ties(self):
        self.assertIsNone(score.diff(11,0))
        self.assertEqual(score.diff(0,1),.5)
        self.assertEqual(score.diff(-1,1),0)
        self.assertEqual(score.diff(-1,-1),1)
        for m in (self.results["split"]["file"],self.results["split"]["no_file"]):
            self.assertEqual(m["policies"]["joint"]["strict"],2)
        p=self.results["split"]["no_file"]["models"]["prediction"]["errors"]
        self.assertEqual(p["evidence"],dict(n=0))
        self.assertIsNone(p["cache"]["wape"])


class TestDesignControls(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data=archive.load(archive.TARGET)
        cls.rows=f.training_rows()
        cls.raw=archive.ledger()

    def test_family_split(self):
        for _,train,test in backtest.folds(self.rows):
            for field in ("session","source","task","group"):
                self.assertFalse({getattr(o,field) for o in train}&{getattr(o,field) for o in test})
        report=archive.load(f.RESULTS/"groups.json")
        for stage in transfer.ESTIMATORS:
            summary=report[stage]["folds"]["aggregate"]
            self.assertEqual(summary["observed"]["n"],306)
            ranks=summary["models"]["prediction"]["rank"]["strict"]
            self.assertEqual(ranks["pairs"],108)
            self.assertEqual(ranks["informative_tasks"],4)
            self.assertEqual(ranks["tied_predictions"],108)
            self.assertEqual(len(report[stage]["folds"]["excluded"]),4)
            n=report[stage]["hidden_design"]["metrics"]["composed"]["net"]["n"]
            self.assertEqual(n,306)

    def test_cost_prediction_requires_phase(self):
        obs=[x for x in self.rows if x.design.protocol=="short" and x.query.turn>1]
        with self.assertRaises(w.Unsupported):
            phase.Phased(obs).forecast(w.Query(300,0,0,False),obs[0].design)
        missing=next(x for x in self.rows if x.arm=="fieldbase6")
        no_field=structural.Structural([x for x in self.rows if x.group!="field"])
        with self.assertRaises(w.Unsupported):
            no_field.forecast(missing.query,missing.design)

    def test_no_external_observation_for_estimation(self):
        expected,data=transfer.read_expected()
        training=[o for o in self.rows if o.design.protocol=="short"]
        metadata={k:data[k] for k in ("tasks","configs")}
        self.assertEqual(expected,transfer.make(training,metadata))
        self.assertEqual(expected["rows"],69)
        outcome=transfer.evaluate(expected,data)
        self.assertEqual(outcome["counts"]["tasks"],47)
        proof=quality.probe(data)
        self.assertFalse(proof["eligible_for_training"])
        self.assertEqual(proof["same_family"]["ranking"]["pairs"],1)
        self.assertEqual(proof["omit_training_disagreement"]["ranking"]["tied_predictions"],1)

    def test_cohort_masking_including_raw_traces(self):
        _,train,test=next(fold for fold in backtest.folds(self.rows) if fold[0]=="reasoning")
        permitted={o.panel for o in train}
        masked={k:v for k,v in self.raw["short"].items() if k in permitted}
        first=session.Sequence(train,self.raw["short"])
        second=session.Sequence(train,masked)
        query,menu,base=backtest.signature([o for o in test if o.query.turn==1])
        self.assertEqual(first.grow(query,menu[base]),second.grow(query,menu[base]))
        with self.assertRaises(ValueError):
            session.Sequence(train[:-1],masked)
        with self.assertRaises(ValueError):
            session.Sequence(self.rows)

    def test_turn_continuity(self):
        short=[x for x in self.rows if x.design.protocol=="short"]
        model=session.Sequence(short,self.raw["short"])
        q=w.Query(255,0,0,False)
        d=short[0].design
        self.assertEqual(model.overhead,3)
        with self.assertRaises(ValueError):
            model.forecast([q,q],d)
        for tr in model.traces:
            self.assertTrue(all(n>=0 for n in tr.increments))
        self.assertEqual(len(model.traces),354)

    def test_boundary_and_invariance(self):
        self.assertEqual(prefix.predict(1024),0)
        self.assertEqual(prefix.predict(1026),0)
        self.assertEqual(prefix.predict(1027),1024)
        self.assertEqual(prefix.predict(1027,lost=True),0)
        self.assertEqual(prefix.predict(None),0)
        with self.assertRaises(ValueError):
            session.project([-1])
        path,last=session.project([999,28,34,30])
        self.assertEqual([e["cache"] for e in path],[0,0,0,1052])
        self.assertEqual(last,1082)
        missed,end=session.project([999,28,34,30],break_at={3})
        self.assertEqual(end,last)
        self.assertEqual(missed[3]["fresh"]-path[3]["fresh"],1052)
        gap=[dict(events=[[1432,0,1]]),dict(events=[]),dict(events=[[2000,0,1]])]
        self.assertFalse(list(prefix.transitions(gap)))

    def test_recorded_prefix_counts(self):
        audit=prefix.evaluate(self.raw)
        self.assertEqual(audit["train"]["n"],445)
        self.assertEqual(audit["long"]["n"],1046)
        self.assertEqual(audit["long"]["amount_exact"],1046)
        self.assertEqual(audit["long"]["hits"],1038)
        self.assertNotIn("hand",audit["by_arm"])
        self.assertNotIn("cli",audit["by_arm"])

    def test_online_temporal_invariance(self):
        y=session_eval.labels(self.data,"long",["pi"])["pi"]
        queries=sorted([w.Query.before(t) for t in self.data["tasks"] if t["panel"]=="long"],key=lambda q:q.turn)
        predictions=[dict(z,output=z["output"]+1) for z in y]
        altered=copy.deepcopy(y)
        for i in range(32,len(y)):
            altered[i]=w.measured(dict(y[i],output=y[i]["output"]+80))
        for ctor in (online.Calibration,online.Robust):
            original=online.evaluate(queries,predictions,y,method=ctor)
            perturbed=online.evaluate(queries,predictions,altered,method=ctor)
            self.assertEqual(original[:33],perturbed[:33])
            self.assertNotEqual(original[-1],perturbed[-1])
            self.assertEqual(online.suffix(queries,predictions,y,32,method=ctor),
                             online.suffix(queries,predictions,altered,32,method=ctor))

    def test_offline_cli(self):
        q=simulate.parse_turn("240,1,125,1",1)
        free=simulate.parse_turn("300,0,0",1)
        a=simulate.simulate("reader",[q])
        b=simulate.simulate("reader",[free],True)
        self.assertEqual(a["lowest_expected_net"],"base")
        self.assertEqual(b["lowest_expected_net"],"defer")
        self.assertEqual(b["keep_for_deployment"],"base")
        self.assertEqual(b["training"]["observations"],28)
        self.assertTrue(all(s["calibrated_success_probability"] is None for s in b["alternatives"].values()))
        c=simulate.simulate("short",[q,simulate.parse_turn("150,0,0",2)],False,[2])
        self.assertTrue(all(x["net_with_breaks"]>=x["net"] for x in c["alternatives"].values()))
        self.assertEqual(len(c["alternatives"]),12)
        with self.assertRaises(w.Unsupported):
            simulate.simulate("reader",[q,free])
        with self.assertRaises(ValueError):
            simulate.simulate("field",[q],True)
        for text in ("", "a,b,c", "0,0,0","99,-1,200","230,0,100", "100,0,0,1"):
            self.assertRaises(ValueError,simulate.parse_turn,text,1)

    def test_fixed_historical_controls(self):
        result=archive.load(f.RESULTS/"sessions.json")
        details=evaluate.native_comparison(self.data,result)
        self.assertEqual(details["bbh"]["chosen"],"context2")
        self.assertEqual(details["long"]["chosen"],"tools")
        self.assertFalse(details["bbh"]["prospective"])
        self.assertEqual(details["long"]["actual"]["cli"]["net"],15369)
        self.assertEqual(details["long"]["actual"]["pi"]["net"],13351)
        self.assertEqual(details["long"]["actual"]["tools"]["net"],13084)
        self.assertEqual(result["panels"]["long"]["arms"]["tools"]["extrapolated"],88)


if __name__=="__main__":
    unittest.main()
