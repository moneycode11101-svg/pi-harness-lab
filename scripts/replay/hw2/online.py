"""Chronological calibration on the current arm only.

The already-observed turns are charged and never scored as predictions in
a suffix test. No alternate arm's measurements enter the state.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from math import isfinite
from statistics import median

if __package__:
    from . import world as w, score, session, session_eval, phase
else:
    import world as w, score, session, session_eval, phase


def key(q):
    if q.turn==1:
        return "initial"
    if phase.demand(q):
        return "binary_or_unknown_size" if q.file_bytes is None else "file"
    return "ambiguous" if q.reads is None else "no_file"


QUANTITIES = ("first_fresh","tail_fresh","output","cache","tools","calls","strict","value")


@dataclass
class Calibration:
    prior_weight: float = 3.0
    seen: dict = field(default_factory=lambda:defaultdict(list))

    def correction(self,values):
        return sum(values)/(self.prior_weight+len(values))

    def predict(self,q,before):
        if not isfinite(self.prior_weight) or self.prior_weight<=0:
            raise ValueError("expected positive prior strength")
        prev = self.seen.get(key(q),())
        if not prev:
            return dict(before)
        updated = dict(before)
        for metric in QUANTITIES:
            if before[metric] is None:
                continue
            values = [e[metric] for e in prev if e[metric] is not None]
            if metric in ("strict","value"):
                updated[metric] = (self.prior_weight*before[metric]+sum(values))/(self.prior_weight+len(values))
            else:
                updated[metric] = before[metric]+self.correction(values)
        return w.accounting(updated)

    def ingest(self,q,before,y):
        if w.measured(y)!=y:
            raise ValueError("unverified meter shape")
        self.seen[key(q)].append({k:(None if y[k] is None or before[k] is None else
             y[k] if k in ("strict","value") else y[k]-before[k]) for k in QUANTITIES})


class Robust(Calibration):
    """First exposure stays outside the residual estimate. Size is not a file identity."""
    def correction(self,values):
        repeat = values[1:]
        if len(repeat)<2:
            return 0.
        return median(repeat)*len(repeat)/(self.prior_weight+len(repeat))


def evaluate(qs,baseline,truth,weight=3.0,method=Calibration):
    if len(qs)!=len(baseline) or len(truth)!=len(qs):
        raise ValueError("length mismatch")
    tracker = method(weight)
    forecasts = []
    for i,(q,pred) in enumerate(zip(qs,baseline)):
        forecasts.append(tracker.predict(q,pred))
        # First access to this label, after the prediction for turn i.
        tracker.ingest(q,pred,truth[i])
    return forecasts


def suffix(qs,baseline,truth,cut,weight=3.0,method=Calibration):
    if not 0<=cut<len(qs) or not len(qs)==len(baseline)==len(truth):
        raise ValueError("invalid prefix length")
    tracker = method(weight)
    for i in range(cut):
        tracker.ingest(qs[i],baseline[i],truth[i])
    return [tracker.predict(q,p) for q,p in zip(qs[cut:],baseline[cut:])]


def two_predictions(p,updated,y):
    def item(points):
        errors = score.loss(list(zip(points,y)))
        return {k:errors[k] for k in QUANTITIES+("net","hit")}
    return dict(prior=item(p),feedback=item(updated))


def run(rows,raw,data,method=Calibration):
    tasks = sorted([t for t in data["tasks"] if t["panel"]=="long"],key=lambda t:t["turn"])
    qs = [w.Query.before(t) for t in tasks]
    estimator = session.Sequence([o for o in rows if o.design.protocol=="short"],raw["short"])
    baselines = {}
    for a in ("pi","tools"):
        cfg = next(c for c in data["configs"] if c["id"]=="long:"+a)
        d = w.Design("short","base",tuple(cfg["tools"]))
        baselines[a] = estimator.simulate(estimator.forecast(qs,d))["rows"]
    observations = session_eval.labels(data,"long",baselines)
    per_arm = {}
    all_runs = []
    for a,p in baselines.items():
        y = observations[a]
        updated = evaluate(qs,p,y,method=method)
        all_runs.extend(zip(p,updated,y))
        fixed = {}
        for cut in (0,10,20,50,80):
            remaining = suffix(qs,p,y,cut,method=method)
            costs = [sum(m["net"] for m in v) for v in (p[cut:],remaining,y[cut:])]
            fixed[str(cut)] = dict(spent=sum(r["net"] for r in y[:cut]),prior=costs[0],
                                  estimate=costs[1],actual=costs[2],count=len(remaining),
                                  err_prior=(costs[0]-costs[2])/costs[2],
                                  err_updated=(costs[1]-costs[2])/costs[2])
        per_arm[a] = dict(prefix_then_freeze=fixed,walk_forward=two_predictions(p,updated,y),
                          by_strength={str(k):two_predictions(p,evaluate(qs,p,y,k,method),y)["feedback"]["net"]
                                       for k in (1,3,10)})
    return dict(only_same_arm_past=True,reused_for_development=True,method=method.__name__,
                labels_at_prediction="past only",prior_strength=3,training_horizon=estimator.max_turn,
                arms=per_arm,walk_forward=two_predictions(*zip(*all_runs)))
