"""Offline stress tests by family. These are retrospective, not fresh validations."""
from __future__ import annotations
from collections import defaultdict, Counter
import json

if __package__:
    from . import forecast as f, world as w, score
else:
    import forecast as f, world as w, score


def folds(rows):
    for family in sorted(set(o.group for o in rows)):
        test = [o for o in rows if o.group==family]
        protocols = set(o.design.protocol for o in test)
        train = [o for o in rows if o.group!=family and o.design.protocol in protocols]
        for key in ("session","task","source"):
            if {getattr(o,key) for o in test}&{getattr(o,key) for o in train}:
                raise ValueError("holdout leakage: "+key)
        if len(protocols)!=1:
            raise ValueError("inconsistent protocol")
        yield family,train,test


def applicable(d,wm):
    return any(o.protocol==d.protocol and o.system==d.system for o in wm.by_design) and any(
        o.protocol==d.protocol and o.tools==d.tools for o in wm.by_design)


def signature(rows):
    q = rows[0].query
    panel = rows[0].panel
    if not all(o.query==q and o.panel==panel and o.task==rows[0].task for o in rows):
        raise ValueError("not paired")
    base = ("fieldbase5" if panel in ("A","B") else
            "base" if rows[0].design.protocol=="reader" else "base5")
    arms = {o.arm:o.design for o in rows}
    ordered = w.ARMS if base=="base" else (base,*sorted(set(arms)-{base}))
    return q,{a:arms[a] for a in ordered},base


def blind(q,menu,base,wm):
    """No outcome, identifier or session in this interface."""
    allowed = {a:d for a,d in menu.items() if applicable(d,wm)}
    if base not in allowed or len(allowed)<2:
        raise w.Unsupported("no cross-family comparator")
    main = w.rank(q,allowed,wm,f.SCALE)
    direct = w.rank(q,allowed,wm,f.SCALE,mode="direct")
    fixed = w.rank(q,allowed,wm,f.SCALE,mode="fixed")
    pooled = w.rank(q,allowed,wm,f.SCALE,mode="pooled")
    one = w.plan(q,allowed,wm,f.SCALE,base,depth=1)
    two = w.plan(q,allowed,wm,f.SCALE,base)
    ablated = w.plan(q,allowed,wm,f.SCALE,base,behavior=False)
    by_arm = main["byArm"]
    choices = dict(always_base=base, fixed=fixed["selected"], joint=main["selected"],
                   direct=direct["selected"], strict_only=main["performance"],
                   cost_only=main["costOnly"], first_only=min(by_arm,key=lambda a:by_arm[a]["first_fresh"]),
                   one_step=one["selected"], two_step=two["selected"], no_behavior=ablated["selected"])
    return dict(prediction=by_arm,pooled=pooled["byArm"],fixed=fixed["byArm"],
                joint_scores=main["utility"],support=main["support"],base=base,choices=choices,
                excluded=sorted(set(menu)-set(allowed)))


def parents(cases,wm,signature_map):
    """Parent-known transition diagnostic. Never used as the first-request policy."""
    pairs = defaultdict(list)
    second = defaultdict(list)
    via = {}
    for t,case in cases.items():
        q,menu,base = signature_map[t]
        parent = case["actual"][base]
        restricted = {a:d for a,d in menu.items() if a in case["actual"]}
        via[t] = {}
        for name,beh,seed in [("observed_parent",True,parent),("without_behavior",False,parent),
                              ("predicted_parent",True,None)]:
            run = w.plan(q,restricted,wm,f.SCALE,base,initial=seed,behavior=beh)
            via[t][name] = run["selected"]
            for a,entry in run["paths"].items():
                if a==base:
                    continue
                actual = case["actual"][a]
                pairs[name].append((entry["first"],actual))
                if name=="observed_parent":
                    pairs["direct"].append((case["prediction"][a],actual))
                if len(entry["path"])==2:
                    nxt = entry["path"][1]
                    target = case["actual"][nxt]
                    second[name].append((entry["final"],target))
    return dict(first={k:score.loss(v) for k,v in pairs.items()},
                followup_on_model_chosen_paths={k:score.loss(v) for k,v in second.items()},
                choices=via)


def family_hidden(rows,estimator=w.World):
    all_cases,diagnostics,skips = {},{},Counter()
    for family,train,test in folds(rows):
        wm = estimator(train)
        tasks = defaultdict(list)
        for o in test:
            tasks[o.task].append(o)
        cases,info = {},{}
        for t,data in tasks.items():
            q,menu,base = signature(data)
            info[t] = (q,menu,base)
            estimate = blind(q,menu,base,wm)
            skips.update(estimate["excluded"])
            labels = {x.arm:x.y for x in data}
            cases[t] = dict(**estimate,actual={a:labels[a] for a in estimate["prediction"]})
        diagnostics[family] = dict(training_groups=sorted(set(o.group for o in train)),
            training_sessions=len(set(o.session for o in train)),held_sessions=len(set(o.session for o in test)),
            test_n=len(test),scored_n=sum(len(c["actual"]) for c in cases.values()),
            result=score.report(cases),transition=parents(cases,wm,info))
        all_cases.update(cases)
    return dict(groups=diagnostics,excluded=dict(skips),aggregate=score.report(all_cases)),all_cases


def double_holdout(rows,estimator=w.World):
    """Hide both a family and a whole prompt × initial-tool pairing, including aliases."""
    metrics = defaultdict(list)
    coverage = {}
    for family,train,test in folds(rows):
        counts = Counter()
        for d in sorted(set(o.design for o in test),key=lambda x:(x.protocol,x.system,x.tools)):
            subset = [o for o in test if o.design==d]
            counts["planned"]+=len(subset)
            wm = estimator([o for o in train if o.design!=d])
            if not applicable(d,wm):
                counts["unsupported"]+=len(subset)
                continue
            for o in subset:
                if wm.support(o.query,d)["observed"]!=0:
                    raise ValueError("held treatment leaked")
                pred = wm.forecast(o.query,d)
                pooled = wm.forecast(o.query,d,ignore_design=True)
                metrics["composed"].append((pred,o.y))
                metrics["pooled"].append((pooled,o.y))
                counts["scored"]+=1
        coverage[family] = dict(counts)
    return dict(coverage=coverage,metrics={k:score.loss(v) for k,v in metrics.items()})


def history_control(cases):
    """Compare three intact historical BBH sessions. Always select one arm for all 12 turns."""
    data = json.loads((f.RESULTS/"archive.json").read_bytes())
    cli = {row["task"]:w.measured(row["labels"]) for row in data["rows"] if row["session"]=="bbh:cli"}
    subset = {k:c for k,c in cases.items() if k.startswith("bbh:")}
    if set(cli)!=set(subset) or len(cli)!=12:
        raise ValueError("unexpected native control")
    arms = list(next(iter(subset.values()))["prediction"])
    # This score uses the question descriptions and fold-external training records only.
    values = {a:sum(c["joint_scores"][a] for c in subset.values()) for a in arms}
    chosen = w.best(values)
    if not all(c["base"]=="base5" and list(c["prediction"])==arms for c in subset.values()):
        raise ValueError("unmatched BBH menu")
    def actual(a):
        return score.totals([c["actual"][a] for c in subset.values()])
    return dict(study="retrospective BBH 12, single fixed configuration",selection=chosen,
                selection_scores=values,cli=score.totals(list(cli.values())),base5=actual("base5"),
                chosen=actual(chosen),includes_first=True,prospective=False)


def run(rows):
    result,cases = family_hidden(rows)
    return dict(held_family=result,held_family_and_design=double_holdout(rows),
                intact_history=history_control(cases),estimates_only=True,
                actual_user_deployment=False,paid_calls_added=0)
