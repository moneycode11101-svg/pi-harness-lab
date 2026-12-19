"""Evaluate entire fixed-arm conversations, without switching arms after observing results."""
from __future__ import annotations
from collections import defaultdict
from dataclasses import replace
import json

if __package__:
    from . import archive, forecast as f, world as w, score, backtest, session, transfer, prefix
else:
    import archive, forecast as f, world as w, score, backtest, session, transfer, prefix


def session_result(planned,actual,base):
    predictions = planned["alternatives"]
    if set(predictions)!=set(actual) or base not in actual:
        raise ValueError("unmatched session panel")
    per_arm,turn_pairs,totals = {},[],{}
    for name,model in predictions.items():
        truth = actual[name]
        if len(truth)!=len(model["turn_metrics"]):
            raise ValueError("mismatched history")
        y = score.totals(truth)
        totals[name]=y
        p = model["total"]
        pairs = list(zip(model["turn_metrics"],truth))
        turn_pairs.extend(pairs)
        per_arm[name] = dict(expected=p,actual=y,agnostic=model["no_mechanism"],stress=model["by_threshold"],
             extrapolated=model["extrapolated"],error=p["net"]-y["net"],
             agnostic_error=model["no_mechanism"]-y["net"],
             turn_metrics=score.loss(pairs),differences=[i+1 for i,(x,b) in enumerate(zip(truth,actual[base]))
                                                     if x["strict"]!=b["strict"]])
    choices = {k:planned[k] for k in ("cache_aware","cache_agnostic","stress")}
    choices["base"] = base
    choices["hindsight"] = max(totals,key=lambda a:(totals[a]["strict"],-totals[a]["net"]))
    summary = {k:dict(selected=a,strict=totals[a]["strict"],net=totals[a]["net"],
                       missed=[i+1 for i,(y,b) in enumerate(zip(actual[a],actual[base]))
                               if y["strict"]<b["strict"]],
                       delta=totals[a]["net"]-totals[base]["net"])
               for k,a in choices.items()}
    return dict(arms=per_arm,comparison=summary,turns=len(actual[base]),all_errors=score.loss(turn_pairs))


def projections(rows,raw,data):
    short = [o for o in rows if o.design.protocol=="short"]
    configs = {c["id"]:c for c in data["configs"]}
    estimates = {}
    for family,train,test in backtest.folds(short):
        model = session.Sequence(train,raw["short"])
        for panel in sorted({o.panel for o in test}):
            first = [o for o in test if o.panel==panel and o.query.turn==1]
            _,all_arms,base = backtest.signature(first)
            menu = {a:d for a,d in all_arms.items() if d in model.model.by_design}
            queries = sorted([o.query for o in test if o.panel==panel and o.arm==base],key=lambda q:q.turn)
            estimates[panel]=dict(base=base,split="family",plan=model.candidates(queries,menu))
    full = session.Sequence(short,raw["short"])
    for panel in ("Q","D","V","Y","Z","G","J","long"):
        queries = []
        for t in data["tasks"]:
            if t["panel"]!=panel:
                continue
            q = w.Query.before(t)
            if panel!="long" and t["fileCount"]:
                q = replace(q,reads=t["fileCount"])
            queries.append(q)
        queries.sort(key=lambda q:q.turn)
        arms = ("pi","tools") if panel=="long" else transfer.PANEL[panel]
        menu = {}
        for a in arms:
            cfg = configs[("long:" if panel=="long" else "external:")+a]
            system = "base" if panel=="long" else cfg["system_kind"]
            d = w.Design("short",system,tuple(cfg["tools"]))
            if d not in full.model.by_design:
                raise ValueError("nominal design missing")
            menu[a] = d
        estimates[panel] = dict(base=arms[0],split="nominal_transfer",plan=full.candidates(queries,menu))
    return estimates


def labels(data,panel,arms):
    tasks = defaultdict(list)
    for r in data["rows"]:
        session_panel,arm = r["session"].split(":",1)
        if session_panel==panel and arm in arms:
            tasks[arm].append((r["turn"],w.measured(r["labels"])))
    if any([i for i,y in sorted(v)]!=list(range(1,len(v)+1)) for v in tasks.values()):
        raise ValueError("sequence not continuous")
    return {a:[y for i,y in sorted(v)] for a,v in tasks.items()}


def summarize(values):
    runs = [arm for p in values for arm in p["arms"].values()]
    actual = sum(m["actual"]["net"] for m in runs)
    decisions = {}
    for strategy in ("base","cache_aware","cache_agnostic","stress","hindsight"):
        choices = [p["comparison"][strategy] for p in values]
        decisions[strategy] = dict(sessions=len(choices),answers=sum(p["turns"] for p in values),
          passed=sum(c["strict"] for c in choices),missed_vs_baseline=sum(len(c["missed"]) for c in choices),
          cost=sum(c["net"] for c in choices))
    return dict(sessions=len(runs),actual=actual,
                cost_wape=sum(abs(m["error"]) for m in runs)/actual,
                agnostic_wape=sum(abs(m["agnostic_error"]) for m in runs)/actual,
                outcomes=decisions)


def run(rows,raw,data,measured):
    estimates = projections(rows,raw,{k:data[k] for k in ("tasks","configs")})
    panels = {}
    for name,item in estimates.items():
        plan = item["plan"]
        y = labels(data,name,plan["alternatives"])
        panels[name]=dict(split=item["split"],**session_result(plan,y,item["base"]))
    groups = dict(primary=tuple("AB")+("bbh","files"),transfer_choices=("Q","D"),
                  transfer_single=("V","Y","Z","G","J"),long=("long",))
    check = prefix.evaluate(raw)
    check["new_reader"] = prefix.stats([pair for r in measured["rows"]
        for pair in prefix.transitions([dict(events=session.counts(r["steps"]))])],check["overhead"])
    check["cli_context_only"] = prefix.stats(list(prefix.transitions(raw["long"]["cli"]["rows"])),
                                              check["overhead"])
    return dict(request_check=check,panels=panels,
                summary={g:summarize([panels[k] for k in v]) for g,v in groups.items()},
                logged_history=True,rule_developed_after_transfer_observed=True,
                cost_selection_includes_quality=False,deploy=False)


if __name__=="__main__":
    r = run(f.training_rows(),archive.ledger(),archive.load(archive.TARGET),archive.load(f.RESULTS/"measured.json"))
    print(json.dumps(f.compact(r["summary"]),indent=1))
