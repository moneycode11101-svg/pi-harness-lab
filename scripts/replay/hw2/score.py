"""Paired comparisons. A policy only selects one logged arm on an identical question."""
from __future__ import annotations

from itertools import combinations
from math import isclose,ceil
from statistics import fmean

if __package__:
    from . import world as w
else:
    import world as w


def avg(xs):
    data = [x for x in xs if x is not None]
    return fmean(data) if data else None


def ratio(a,b):
    return a/b if b else None


def diff(pred,truth):
    """Half credit for tied forecasts. No credit or penalty for tied outcomes."""
    if isclose(truth,0,abs_tol=1e-9):
        return None
    return .5 if isclose(pred,0,abs_tol=1e-7) else float(pred*truth>0)


def loss(pairs):
    out = {}
    for k in w.TARGETS+("fresh","net","gross","hit"):
        points = [(p[k],y[k]) for p,y in pairs if p[k] is not None and y[k] is not None]
        if not points:
            out[k] = dict(n=0)
            continue
        a,b = zip(*points)
        errors = [x-y for x,y in points]
        absolute = [abs(v) for v in errors]
        n = len(points)
        out[k] = dict(n=n,actual=sum(b),predicted=sum(a),bias=avg(errors),
                      mae=avg(absolute),p90=sorted(absolute)[ceil(.9*n)-1],
                      wape=ratio(sum(absolute),sum(b)))
        if k=="hit":
            # Unlike token counts and pass counts, per-case rates are not additive.
            out[k].update(actual=avg(b),predicted=avg(a),aggregation="mean_of_cases")
        if k in w.FLAGS:
            out[k].update(brier=avg(z*z for z in errors))
    return out


def pairwise(panels):
    # Macro scores are per informative question. Micro scores weight all discordant pairs.
    out = {}
    for key in ("strict","value","evidence","net","calls","tools"):
        macro,all_scores,all_ties,possible = [], [], 0, 0
        for pred,actual in panels:
            per = []
            for a,b in combinations(actual,2):
                values = pred[a][key],pred[b][key],actual[a][key],actual[b][key]
                if None in values:
                    continue
                possible += 1
                v = diff(values[0]-values[1],values[2]-values[3])
                if v is None:
                    continue
                per.append(v)
                all_ties += int(v==.5)
            if per:
                macro.append(avg(per))
                all_scores.extend(per)
        out[key] = dict(informative_tasks=len(macro),all_tasks=len(panels),pairs=len(all_scores),
                        comparable=possible,tied_predictions=all_ties,
                        macro=avg(macro),micro=avg(all_scores))
    return out


def totals(rows):
    result = dict(n=len(rows))
    for k in w.FLAGS+("net","fresh","output","cache","gross","tools","calls","first_fresh",
                      "reads","load_tools","errors","retries"):
        labels = [row[k] for row in rows if row[k] is not None]
        result[k] = sum(labels) if labels else None
        if k in w.FLAGS:
            result[k+"_n"] = len(labels)
    result["hit"] = ratio(result["cache"],result["cache"]+result["fresh"]) if rows else None
    return result


def optimum(actual):
    # Strict score enforces correctness, format, citations and any explicit tool prohibition.
    return max(actual,key=lambda a:(actual[a]["strict"],-actual[a]["net"]))


def compare(cases,policy):
    chosen,selection,misses,evidence_losses,gains,extra,paid_tasks = [],{},[],[],[],[],0
    correct_cost,exact_cost,strict_loss,strict_regret = 0,0,0,0
    for t,c in cases.items():
        actual,base = c["actual"],c["base"]
        ref = actual[base]
        best = actual[optimum(actual)]
        if policy=="uniform":
            result = {k:avg(x[k] for x in actual.values()) for k in ref}
            selection[t] = None
        else:
            selection[t] = optimum(actual) if policy=="oracle" else c["choices"][policy]
            result = actual[selection[t]]
        strict_regret += best["strict"]-result["strict"]
        if result["strict"]<ref["strict"]:
            misses.append(t)
        if result["strict"]>ref["strict"]:
            gains.append(t)
        if ref["evidence"]==1 and result["evidence"]!=1:
            evidence_losses.append(t)
        chosen.append(result)
        if policy=="uniform":
            continue
        if result["strict"]==best["strict"]==1:
            correct_cost += result["net"]
            exact_cost += best["net"]
            extra.append(result["net"]-best["net"])
            paid_tasks += 1
        if result["strict"]<best["strict"]:
            strict_loss+=1
    out = totals(chosen)
    ref = totals([c["actual"][c["base"]] for c in cases.values()])
    out.update(net_delta=out["net"]-ref["net"],saved=1-ratio(out["net"],ref["net"]),
               selected=selection,strict_regret=strict_regret,losses=misses,gains=gains,
               evidence_losses=evidence_losses,
               matches_no_loss=not misses and not evidence_losses and policy!="uniform")
    if policy!="uniform":
        out.update(missed_best_count=strict_loss,success_cost_regret=sum(extra),
                   success_cost_regret_ratio=ratio(correct_cost-exact_cost,exact_cost),
                   optimal_on_success=sum(v==0 for v in extra),success_comparisons=paid_tasks)
    return out


def report(cases):
    if not cases:
        return {}
    first = next(iter(cases.values()))
    if any(set(c["choices"])!=set(first["choices"]) for c in cases.values()):
        raise ValueError("policy availability differs")
    policies = {p:compare(cases,p) for p in [*first["choices"],"uniform","oracle"]}
    models = {}
    for model in ("prediction","pooled","fixed"):
        panels = [(entry[model],entry["actual"]) for entry in cases.values()]
        pairs = [(p[a],a_y) for p,y in panels for a,a_y in y.items()]
        models[model] = dict(errors=loss(pairs),rank=pairwise(panels))
    actual = totals([y for c in cases.values() for y in c["actual"].values()])
    return dict(tasks=len(cases),observed=actual,models=models,policies=policies)


def effects(cases):
    out = {}
    for name,weights in {"check":(-1,1,0,0),"defer":(-1,0,1,0),"both":(-1,0,0,1),
                         "check_when_deferred":(0,0,-1,1),"defer_when_checked":(0,-1,0,1),
                         "interaction":(1,-1,-1,1)}.items():
        metrics = {}
        for k in ("strict","value","evidence","first_fresh","fresh","output","cache","hit",
                  "net","gross","calls","tools","load_tools","reads"):
            values = {}
            for t,c in cases.items():
                def change(table):
                    points = [(a,table[arm][k]) for arm,a in zip(w.ARMS,weights) if a]
                    return None if any(v is None for _,v in points) else sum(a*v for a,v in points)
                p,y = change(c["prediction"]),change(c["actual"])
                if y is not None and p is not None:
                    values[t] = dict(predicted=p,actual=y,error=p-y,direction=diff(p,y))
            metrics[k] = dict(cases=values,mean=avg(v["actual"] for v in values.values()),
                             predicted=avg(v["predicted"] for v in values.values()),
                             mae=avg(abs(v["error"]) for v in values.values()),
                             directional=avg(v["direction"] for v in values.values()))
        out[name] = metrics
    return out
