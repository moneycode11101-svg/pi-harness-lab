"""Multi-turn forecasts from pre-call descriptors and training-only input deltas.

An intact candidate is held fixed for each scenario. Online cache accounting and
forecasting the entire sequence are deliberately separate evaluations.
"""
from __future__ import annotations
from dataclasses import dataclass
from collections import defaultdict
from math import log1p,isfinite
from statistics import median

if __package__:
    from . import archive, world as w, structural, prefix, score
else:
    import archive, world as w, structural, prefix, score


@dataclass(frozen=True)
class Trace:
    sample: w.Observation
    increments: tuple[float,...]


def counts(trace):
    return [[e["fresh"],e["cache"],e["out"]] for e in trace]


def recover_training(rows,raw=None):
    """Derive observed prefix growth, never a new outcome. No test traces are required."""
    if not rows:
        raise ValueError("empty session data")
    protocols = {x.design.protocol for x in rows}
    if len(protocols)!=1:
        raise ValueError("use one protocol")
    if raw is None:
        if protocols=={"short"}:
            raw = archive.ledger()["short"]
        else:
            raw = defaultdict(dict)
            data = archive.load(archive.HW/"results"/"feedback_input.json")
            for row in data["rows"]:
                raw["hw1_"+archive.PILOT[row["task"]]][w.ARMS[row["arm"]]] = [
                    dict(events=counts(row["events"]))]
    sessions = defaultdict(list)
    for o in rows:
        sessions[o.session].append(o)
    offsets,parsed = [],{}
    for key,obs in sessions.items():
        obs.sort(key=lambda o:o.query.turn)
        series = raw[obs[0].panel][obs[0].arm]
        if len(series)!=len(obs) or any(o.query.turn!=j+1 for j,o in enumerate(obs)):
            raise ValueError("part of a conversation is missing")
        previous = None
        for o,point in zip(obs,series):
            events = point["events"]
            if not events or len(events)!=o.y["calls"] or events[0][0]!=o.y["first_fresh"]:
                raise ValueError("wrong meter")
            if any(sum(e[i] for e in events)!=o.y[k] for i,k in enumerate(("fresh","cache","output"))):
                raise ValueError("training trace mismatch")
            for new,cache,out in events:
                if cache and previous is not None:
                    offsets.append(previous-cache)
                previous = new+cache
        parsed[key]=(obs,series)
    if not offsets:
        raise w.Unsupported("no observed cache reuse")
    overhead = int(median(offsets))
    if overhead<0:
        raise w.Unsupported("unstable prefix length")
    result = []
    for obs,series in parsed.values():
        previous = 0
        for o,point in zip(obs,series):
            deltas = []
            for new,cache,out in point["events"]:
                current = new+cache
                delta = current-max(0,previous-overhead)
                if delta<0:
                    raise w.Unsupported("context truncation requires a different transition")
                deltas.append(delta)
                previous = current
            result.append(Trace(o,tuple(deltas)))
    return tuple(result),overhead


def project(increments,previous=0,*,overhead=3,threshold=1024,break_at=()):
    """Advance total input independently of whether earlier content was billed again."""
    if not increments or any(not isfinite(n) or n<0 for n in increments):
        raise ValueError("empty or invalid growth")
    events = []
    for j,n in enumerate(increments):
        stable = max(0,previous-overhead)
        current = stable+n
        reused = prefix.predict(previous,overhead=overhead,threshold=threshold,lost=j in break_at)
        events.append(dict(input=current,cache=reused,fresh=current-reused))
        previous = current
    return events,previous


class Sequence:
    def __init__(self,rows,raw=None):
        self.rows = tuple(rows)
        self.model = structural.Structural(self.rows)
        self.traces,self.overhead = recover_training(self.rows,raw)
        self.protocol = self.rows[0].design.protocol
        self.max_turn = max(o.query.turn for o in self.rows)

    def grow(self,q,d):
        """Estimate increments without seeing the trace or task id of the new session."""
        y = self.model.forecast(q,d)
        first = y["first_fresh"]
        if q.turn>1:
            items = []
            for tr in self.traces:
                o,t = tr.sample,tr.sample.query
                if t.turn==1:
                    continue
                # Stable warm prompts share an envelope, even when boot costs differ.
                cost = abs(log1p(q.turn)-log1p(t.turn))*.55+abs(log1p(q.prompt_bytes)-log1p(t.prompt_bytes))
                cost += .2*w.design_distance(d,o.design)
                val = max(0,tr.increments[0]+(q.prompt_bytes-t.prompt_bytes)/4)
                items.append((cost,o.task,val))
            first = w.weighted((v,wt) for wt,v in w.normalized(items))
        calls = max(1,round(y["calls"]))
        items = []
        if calls>1:
            for tr in self.traces:
                if len(tr.increments)==1:
                    continue
                o,t = tr.sample,tr.sample.query
                # The cost of a tool reply depends on what is returned, not just file size.
                dis = (w.design_distance(d,o.design) + .55*abs(log1p(t.prompt_bytes)-log1p(q.prompt_bytes))
                       +2.0*abs(calls-len(tr.increments))+1.8*((t.file_bytes is None)!=(q.file_bytes is None))
                       +.65*abs(log1p(t.file_bytes or 0)-log1p(q.file_bytes or 0))
                       +.6*((q.turn==1)!=(t.turn==1)))
                items.append((dis,o.task,tr.increments[1:]))
            if not items:
                raise w.Unsupported("no observed tool costs")
            weights = w.normalized(items)
            extra = [w.weighted(((v[i] if len(v)==calls-1 else sum(v)/(calls-1)),wt)
                                for wt,v in weights) for i in range(calls-1)]
        else:
            extra = []
        return dict(prediction=y,increments=[first,*extra],call_scenario=calls,
                    extrapolated=q.turn>self.max_turn)

    def forecast(self,questions,design):
        if not questions or any(q.turn!=i+1 for i,q in enumerate(questions)):
            raise ValueError("expected consecutive turns from 1")
        return [self.grow(q,design) for q in questions]

    def simulate(self,steps,threshold=1024,break_turns=()):
        previous = 0
        outcomes,history = [],[]
        for i,step in enumerate(steps):
            first_break = (0,) if i+1 in break_turns else ()
            events,previous = project(step["increments"],previous,overhead=self.overhead,
                                      threshold=threshold,break_at=first_break)
            base = step["prediction"]
            y = w.accounting(dict(base,first_fresh=events[0]["fresh"],
                 tail_fresh=sum(e["fresh"] for e in events[1:]),cache=sum(e["cache"] for e in events),
                 calls=len(events)))
            outcomes.append(y)
            history.append(events)
        return dict(rows=outcomes,history=history,totals=score.totals(outcomes),
                    extrapolated=sum(s["extrapolated"] for s in steps))

    def candidates(self,questions,menu):
        alternatives = {}
        for arm,d in menu.items():
            steps = self.forecast(questions,d)
            main = self.simulate(steps)
            extra = {str(n):self.simulate(steps,threshold=n)["totals"]["net"]
                     for n in (960,1024,1088)}
            alternatives[arm] = dict(total=main["totals"],history=main["history"],
               turn_metrics=main["rows"],by_threshold=extra,extrapolated=main["extrapolated"],
               no_mechanism=score.totals([s["prediction"] for s in steps])["net"])
        # Estimates for research, not a deployment rule. No grade is read to choose.
        def rank(which):
            return min(menu,key=lambda a:which(alternatives[a]))
        return dict(alternatives=alternatives,
                    cache_aware=rank(lambda s:s["total"]["net"]),
                    cache_agnostic=rank(lambda s:s["no_mechanism"]),
                    stress=rank(lambda s:max(s["by_threshold"].values())),
                    approved_for_deployment=False)
