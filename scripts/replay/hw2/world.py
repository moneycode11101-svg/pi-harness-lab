"""Finite, evidence-conditioned Pi simulator. Only measured rows enter the kernel.

An inference request has no label, task identifier, elapsed clock, response, tool
trace or evaluator. This is a small analogue of edit dynamics, not an LLM.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from itertools import permutations
from math import exp, isfinite, log1p
from statistics import fmean

FLAGS = ("strict", "value", "evidence", "format")
ACTION = ("tools", "calls", "load_tools", "reads", "errors", "retries")
TOKENS = ("first_fresh", "tail_fresh", "output", "cache")
TARGETS = FLAGS + ACTION + TOKENS
ARMS = ("base", "check", "defer", "both")


@dataclass(frozen=True)
class Query:
    prompt_bytes: int
    file_bytes: int | None
    reads: int | None
    evidence: bool | None
    turn: int = 1

    def __post_init__(self):
        if any(v is not None and (type(v) is not int or v < 0)
               for v in (self.prompt_bytes, self.file_bytes, self.reads, self.turn)):
            raise ValueError("invalid query measurement")
        if not self.turn or not self.prompt_bytes or self.evidence not in (True, False, None):
            raise ValueError("empty query or invalid evidence flag")

    @classmethod
    def before(cls, t):
        return cls(t["promptBytes"], t["estimatedBytes"], t["requiredReads"],
                   t["evidenceRequired"], t.get("turn", 1))


@dataclass(frozen=True)
class Design:
    protocol: str
    system: str
    tools: tuple[str, ...]

    def __post_init__(self):
        if not self.tools or len(set(self.tools)) != len(self.tools) or not self.system:
            raise ValueError("bad design")
        if self.protocol == "reader":
            if self.system not in ("base", "verify") or self.tools not in (
                    ("load_tools",), ("load_tools", "read")):
                raise ValueError("unsupported prompt or tool set")

    @property
    def defer(self):
        return "read" not in self.tools


def reader(check=False, defer=False):
    return Design("reader", "verify" if check else "base",
                  ("load_tools",) if defer else ("load_tools", "read"))


MENU = dict(zip(ARMS, (reader(), reader(True), reader(False, True), reader(True, True))))


@dataclass(frozen=True)
class Observation:
    group: str
    task: str
    panel: str
    source: str
    session: str
    arm: str
    query: Query
    design: Design
    y: dict


def measured(labels):
    y = {k:labels.get(k) for k in TARGETS}
    if any(labels.get(k) is None for k in ("fresh","first_fresh","output","cache",
                                             "strict","value","calls","tools")):
        raise ValueError("incomplete observation")
    y["tail_fresh"] = labels["fresh"] - y["first_fresh"]
    if any(v is not None and (not isfinite(v) or v < 0 or v != int(v)) for v in y.values()):
        raise ValueError("invalid count")
    if any(y[k] not in (0,1,None) for k in FLAGS) or y["calls"] < 1:
        raise ValueError("invalid quality or calls")
    if y["strict"] and 0 in (y["value"],y["evidence"],y["format"]):
        raise ValueError("success conflicts with evidence")
    return accounting(y)


def accounting(y):
    y = dict(y)
    for k in TARGETS:
        if y[k] is not None:
            if not isfinite(y[k]):
                raise ValueError("nonfinite prediction")
            y[k] = max(int(k == "calls"), y[k])
            if k in FLAGS:
                y[k] = min(1., y[k])
    y["strict"] = min(v for k in FLAGS if (v := y[k]) is not None)
    y["fresh"] = y["first_fresh"] + y["tail_fresh"]
    y["net"] = y["fresh"] + y["output"]
    y["gross"] = y["net"] + y["cache"]
    y["hit"] = y["cache"] / max(1., y["fresh"] + y["cache"])
    return y


def archive(data):
    """The study/tier boundary is checked before loading any outcome values."""
    tables = {k:{v["id"]:v for v in data[k]} for k in ("tasks","configs","sessions")}
    if any(len(v) != len(data[k]) for k,v in tables.items()):
        raise ValueError("repeated entity")
    observed = []
    keys = set()
    for row in data["rows"]:
        s = tables["sessions"][row["session"]]
        if s["tier"] != "primary":
            continue
        t,c = tables["tasks"][row["task"]], tables["configs"][row["config"]]
        if (s["engine"],s["model"],s["effort"],s["sdk"],s["revision"]) != (
                "pi","gpt-6.3-astra","low","1.10.0","8786f8e"):
            raise ValueError("changed runtime")
        if (s["config"] != c["id"] or s["panel"] != t["panel"] or row["turn"] != t["turn"]
                or not c["verified"] or c["tool_count"] != len(c["tools"])):
            raise ValueError("unverified design binding")
        protocol = {"hw1":"reader","factorial":"short"}[c["id"].split(":")[0]]
        d = Design(protocol,c["system_kind"],tuple(c["tools"]))
        name = c["id"].split(":")[-1]
        if protocol == "reader" and d != MENU[name]:
            raise ValueError("wrong intervention")
        key = (t["id"], d)
        if key in keys:
            raise ValueError("duplicate task and design")
        keys.add(key)
        observed.append(Observation(t["group"],t["id"],s["panel"],t["shared_source"],
                                    row["session"],name,Query.before(t),d,measured(row["labels"])))
    if not observed:
        raise ValueError("empty training view")
    return sorted(observed,key=lambda o:(o.panel,o.task,o.arm))


def distance(a, b):
    """Same question descriptors for every candidate. No output-derived categories."""
    def spread(x,y):
        if x is None or y is None:
            return float(x != y)
        return abs(log1p(x)-log1p(y))
    mismatch = (a.turn == 1) != (b.turn == 1)
    file_mismatch = bool(a.reads) != bool(b.reads)
    return (4.0*mismatch + 5.0*file_mismatch + .55*spread(a.turn,b.turn)
            + 1.3*spread(a.prompt_bytes,b.prompt_bytes)
            + .34*spread(a.file_bytes,b.file_bytes)
            + 2.5*abs((a.reads or 0)-(b.reads or 0))
            + .4*(a.evidence != b.evidence) + .5*((a.reads is None) != (b.reads is None)))


def design_distance(a,b):
    if a.protocol != b.protocol:
        return float("inf")
    A,B = set(a.tools),set(b.tools)
    return (1.15*(a.system != b.system) + 1.1*len(A ^ B)/len(A | B)
            + .25*abs(len(A)-len(B)) + 2.5*(a.defer != b.defer))


def state_distance(a,b,behavior=True):
    score = abs(a["strict"]-b["strict"]) + abs(log1p(a["net"])-log1p(b["net"]))
    if behavior:
        score += (abs(a["tools"]-b["tools"]) + .8*abs(a["calls"]-b["calls"])
                  + abs(a["hit"]-b["hit"]))
    return min(7., score)


def weighted(pairs):
    xs = [(v,w) for v,w in pairs if v is not None and w>0]
    return sum(v*w for v,w in xs)/sum(w for _,w in xs) if xs else None


def shifted(q, old, y):
    """Approximate length correction only for the added bytes, not a second tool bill."""
    result = dict(y)
    prompt = (q.prompt_bytes-old.prompt_bytes)/4
    result["first_fresh"] = max(0, y["first_fresh"] + prompt)
    file_delta = 0
    if q.reads and q.reads == old.reads and q.file_bytes is not None and old.file_bytes is not None:
        file_delta = (q.file_bytes-old.file_bytes)/4
    if y["calls"] > 1:
        result["tail_fresh"] = max(0,y["tail_fresh"] + file_delta + (prompt if y["tail_fresh"] else 0))
    return result


def normalized(items):
    """A question with twelve treatments must not count as twelve independent tasks."""
    if not items:
        raise ValueError("no comparable measurements")
    mass = defaultdict(float)
    peak = defaultdict(float)
    offset = min(x[0] for x in items)
    parts = []
    for cost,task,value in items:
        w = exp(-(cost-offset))
        if not w:
            continue
        mass[task] += w
        peak[task] = max(peak[task], w)
        parts.append((w,task,value))
    return [(w*peak[t]/mass[t],v) for w,t,v in parts]


def aggregate(items,keys=TARGETS):
    return {k:weighted((v[k],w) for w,v in items) for k in keys}


def metric(y, scale):
    # Success dominates any possible token saving on observed binary responses.
    return .25 + .75*y["strict"] - .075*y["net"]/(y["net"]+scale)


class Unsupported(ValueError):
    pass


class World:
    """Instance-based response model. Both good and bad executions remain available."""
    def __init__(self, rows):
        self.rows = tuple(rows)
        self.by_design = defaultdict(list)
        self.by_task = defaultdict(dict)
        for obs in self.rows:
            if not isinstance(obs,Observation) or obs.design in self.by_task[obs.task]:
                raise ValueError("an observed task needs distinct treatments")
            if measured(obs.y) != obs.y:
                raise ValueError("inconsistent measurement")
            prev = next(iter(self.by_task[obs.task].values()),None)
            if prev and (prev.query != obs.query or prev.source != obs.source or prev.panel != obs.panel):
                raise ValueError("unmatched query")
            self.by_design[obs.design].append(obs)
            self.by_task[obs.task][obs.design] = obs
        self.priors = {}
        for protocol in {d.protocol for d in self.by_design}:
            same = [group for group in self.by_task.values() if next(iter(group)).protocol == protocol]
            prior = {}
            for k in FLAGS:
                avgs = [fmean(v) for group in same
                        if (v := [r.y[k] for r in group.values() if r.y[k] is not None])]
                prior[k] = (sum(avgs)+.5)/(len(avgs)+1) if avgs else None
            self.priors[protocol] = prior
        self.edges = defaultdict(list)
        for group in self.by_task.values():
            for old,new in permutations(group.values(),2):
                if old.design.protocol != new.design.protocol:
                    raise ValueError("cross-protocol edge")
                self.edges[old.design,new.design].append((old,new))

    def support(self,q,d):
        same = self.by_design.get(d,())
        joint = [o for o in same if (o.query.turn == 1)==(q.turn == 1)
                 and bool(o.query.reads)==bool(q.reads)]
        return dict(observed=len(same), similar=len(joint), groups=len({o.group for o in joint}),
                    informative=len({o.y["strict"] for o in joint})==2)

    def forecast(self,q,d,*,ignore_query=False,ignore_design=False):
        # A full unseen combination of known components can receive an explicitly
        # exploratory estimate. An unknown instruction or grant cannot.
        if d.protocol not in self.priors or not any(x.protocol == d.protocol and
                x.system == d.system for x in self.by_design) or not any(
                x.protocol == d.protocol and x.tools == d.tools for x in self.by_design):
            raise Unsupported("unobserved directive or initial tool set")
        exact = self.by_design.get(d)
        pool = (exact if exact and not ignore_design else
                [o for o in self.rows if o.design.protocol==d.protocol])
        items = []
        for o in pool:
            weight = (0 if ignore_query else distance(q,o.query))
            if not ignore_design:
                weight += design_distance(d,o.design)
            value = o.y if ignore_query else shifted(q,o.query,o.y)
            items.append((weight,o.task,value))
        out = aggregate(normalized(items))
        # Regularization uses task-level, not variant-level, Bernoulli counts.
        for k in FLAGS:
            if out[k] is not None:
                out[k] = .8*out[k] + .2*self.priors[d.protocol][k]
        if not q.evidence:
            out["evidence"] = None
        return accounting(out)

    def transition(self,q,left,right,state,*,behavior=True):
        """Estimate the effect using matched observed transitions, never the target trace."""
        if left == right:
            return dict(state)
        direct = self.forecast(q,right)
        rows = self.edges.get((left,right))
        if not rows:
            raise Unsupported("no matched parent and child")
        edits = []
        for parent,child in rows:
            dis = distance(q,parent.query) + state_distance(state,parent.y,behavior)
            delta = {k:(child.y[k]-parent.y[k] if parent.y[k] is not None
                         and child.y[k] is not None else None) for k in TARGETS}
            edits.append((dis,parent.task,delta))
        delta = aggregate(normalized(edits))
        result = {}
        for k in TARGETS:
            value = direct[k]
            if delta[k] is not None and state[k] is not None and value is not None:
                if behavior or k not in ACTION:
                    value = (value + 2*(state[k]+delta[k]))/3
            result[k] = value
        return accounting(result)

    def preferences(self,q,menu,scale):
        """Paired preference, learned on same-query execution utility differences."""
        scores = Counter()
        for a,b in permutations(menu,2):
            pairs = self.edges.get((menu[a],menu[b]),())
            if not pairs:
                continue
            examples = [(distance(q,x.query),x.task,metric(x.y,scale)-metric(y.y,scale))
                        for x,y in pairs]
            gap = weighted((v,w) for w,v in normalized(examples))
            scores[a] += gap
        return dict(scores)

    def append_feedback(self, observations):
        """No accept/reject filter. A prediction or incomplete record cannot be appended."""
        observations = tuple(observations)
        if not observations or not all(isinstance(o,Observation) for o in observations):
            raise ValueError("only observed transitions")
        return World((*self.rows,*observations))


def best(values):
    return max(values,key=lambda k:values[k])


def rank(q,menu,world,scale,mode="joint"):
    if not isfinite(scale) or scale <= 0:
        raise ValueError("invalid cost scale")
    if not menu or len(set(menu.values())) != len(menu):
        raise ValueError("empty or duplicate menu")
    if mode not in ("joint","pooled","fixed","direct"):
        raise ValueError("unknown planning mode")
    by_arm = {a:world.forecast(q,d,ignore_query=mode=="fixed",ignore_design=mode=="pooled")
              for a,d in menu.items()}
    prefs = world.preferences(q,menu,scale) if mode=="joint" else {}
    # Blend the conditional means with within-question advantage. Only the
    # matched comparisons influence the additional term. Do not fit to the test.
    score = {a:metric(y,scale)+prefs.get(a,0)/len(menu) for a,y in by_arm.items()}
    return dict(byArm=by_arm, utility=score, selected=best(score),
                costOnly=min(by_arm,key=lambda a:by_arm[a]["net"]),
                performance=best({a:y["strict"] for a,y in by_arm.items()}),
                support={a:world.support(q,d) for a,d in menu.items()})


def plan(q,menu,world,scale,base,initial=None,*,behavior=True,depth=2):
    """Pick only the first edit. A virtual continuation only sees predicted state."""
    if depth not in (1,2) or base not in menu:
        raise ValueError("invalid planning depth or base")
    def step(a,b):
        left,right = menu[a],menu[b]
        return (int(left.system != right.system)+int(left.tools != right.tools)==1 and
                (left,right) in world.edges)
    parent = menu[base]
    state = world.forecast(q,parent) if initial is None else initial
    candidates = [a for a in menu if step(base,a)]
    paths = {base:dict(path=[base],first=state,score=metric(state,scale))}
    for a in candidates:
        first = world.transition(q,parent,menu[a],state,behavior=behavior)
        s1 = metric(first,scale)
        path = [a]
        last = first
        if depth == 2:
            follow = {b:world.transition(q,menu[a],menu[b],first,behavior=behavior)
                      for b in menu if b not in (base,a) and step(a,b)}
            if follow:
                b = best({name:metric(p,scale) for name,p in follow.items()})
                last = follow[b]
                path.append(b)
        paths[a] = dict(path=path,first=first,score=(7*s1+2*metric(last,scale))/9,final=last)
    return dict(paths=paths,selected=best({a:p["score"] for a,p in paths.items()}),
                parent_observed=initial is not None,behavior=behavior,depth=depth)
