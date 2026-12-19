"""Score the pre-registered Pi experiment. The winner is read from a locked prediction."""
from __future__ import annotations

from collections import defaultdict
import json

if __package__:
    from . import forecast as f, world as w, extract, score, backtest
    from .extract import need
else:
    import forecast as f, world as w, extract, score, backtest
    from extract import need


def verify(measured,lock):
    need(measured["study"]=="hw2-v1" and measured["mode"]=="live" and measured["complete"],
         "the four-way comparison requires a fully metered study")
    need(measured["seal"]==lock["seal"] and measured["codeHash"]==lock["codeHash"]
         and measured["lock"]==f.digest(f.canonical(lock)), "different study or lock")
    need(measured["planned"]==len(measured["rows"])==16,"missing observations")
    expected = {(t,a) for t in lock["predictions"] for a in w.ARMS}
    need({(r["task"],r["arm"]) for r in measured["rows"]}==expected,"arm overlap")
    need((measured["model"],measured["effort"],measured["sdk"])==("gpt-6.3-astra","low","1.10.0"),
         "runtime drift")
    for r in measured["rows"]:
        need(r["complete"] and not r["unknown"] and len(r["steps"])==r["calls"]<=5,"invalid trial")
        need(r["net"]==r["fresh"]+r["output"] and r["tools"]==r["load_tools"]+r["reads"],"sum")
        need(all(r[k]==sum(s["out" if k=="output" else k] for s in r["steps"])
                 for k in ("fresh","cache","output")),"invalid usage")
        need(r["steps"][0]["fresh"]==r["first_fresh"] and r["steps"][0]["cache"]==r["initialCache"],
             "invalid opening")
        need(all(0<=e["out"]<=384 for e in r["steps"]),"output cap")
        need((r["evidence"] is not None)==lock["predictions"][r["task"]]["query"]["evidence"],
             "wrong coverage")
        need(r["strict"]==int(r["exact"] and r["evidence"]!=0 and (r["task"]!="t04" or not r["tools"])),
             "invalid strict label")
        w.measured(r)
    for k,field in (("net","net"),("fresh","fresh"),("output","out"),("cache","cache"),
                    ("unknown","unknown"),("calls","n")):
        need(sum(r[k] for r in measured["rows"])==measured["amount"][field],"totals")
    need(measured["amount"]["net"]<=28000 and not measured["amount"]["unknown"],"budget")


def cases(measured,lock):
    verify(measured,lock)
    observed = defaultdict(dict)
    for r in measured["rows"]:
        observed[r["task"]][r["arm"]] = w.measured(r)
    return {t:dict(prediction=z["byArm"],choices=z["choices"],fixed=z["fixed_predictions"],
                   pooled=dict.fromkeys(w.ARMS,z["pooled"]),base=f.BASE,
                   actual={a:observed[t][a] for a in w.ARMS})
            for t,z in lock["predictions"].items()}


def freeze_inputs():
    f.verify(extract.LOCK)
    return json.loads(extract.OUTPUT.read_bytes()), json.loads(extract.LOCK.read_bytes())


def pilot(rows):
    return w.World([o for o in rows if o.design.protocol=="reader"])


def reader_info(lock):
    return {t:(w.Query(**z["query"]),w.MENU,f.BASE) for t,z in lock["predictions"].items()}


def feedback_batch(t,q,actual):
    return [w.Observation("hw2_"+t,"hw2_"+t,"hw2_"+t,"hw2_"+t,"hw2_"+t+"_"+a,
                          a,q,w.MENU[a],actual[a]) for a in w.ARMS]


def walk(model,cases,info):
    """Exploratory only. No in-sample training predictions are included in prospective scores."""
    pairs,unchanged = [],[]
    live = model
    path = {}
    for t in sorted(cases):
        q,menu,base = info[t]
        # The name of the action is fixed before consulting this task's measurements.
        pred = w.rank(q,menu,live,f.SCALE)
        plan = w.plan(q,menu,live,f.SCALE,base)
        ref = w.rank(q,menu,model,f.SCALE)
        current = cases[t]["actual"]
        for a in menu:
            pairs.append((pred["byArm"][a],current[a]))
            unchanged.append((ref["byArm"][a],current[a]))
        decision = {a:(current[a]["strict"]>=current[base]["strict"]
                       and current[a]["net"]<current[base]["net"]) for a in menu if a!=base}
        path[t] = dict(rows_before=len(live.rows),choice=pred["selected"],first_edit=plan["selected"],
                       net=current[pred["selected"]]["net"],net_improved_without_loss=decision)
        # All observed alternatives are retained. No deployment authority follows from this update.
        live = live.append_feedback(feedback_batch(t,q,current))
    return dict(diagnostic_only=True,all_outcomes_enter=True,new_rows=len(live.rows)-len(model.rows),
                kept_even_if_slower=sum(not flag for run in path.values()
                                        for flag in run["net_improved_without_loss"].values()),
                static=score.loss(unchanged),updated=score.loss(pairs),steps=path)


def run(measured,lock,rows):
    c = cases(measured,lock)
    model = pilot(rows)
    info = reader_info(lock)
    compact_tasks = {}
    for t,case in c.items():
        compact_tasks[t] = dict(selected=case["choices"]["joint"],rule=case["choices"]["explicit_read"],
           oracle=score.optimum(case["actual"]),measurements=case["actual"],
           predictions=case["prediction"],prior_support=lock["predictions"][t]["support"])
    sides = {role:score.report({t:case for t,case in c.items() if bool(info[t][0].reads)==flag})
             for role,flag in [("file",True),("no_file",False)]}
    return dict(frozen=score.report(c),effects=score.effects(c),questions=compact_tasks,split=sides,
                parent_known_exploratory=backtest.parents(c,model,info),
                feedback_development_only=walk(model,c,info),
                budget=dict(max_net=28000,used=measured["amount"],sessions=16),
                primary="joint",empirical_deployment=False,unseen_strict_quality_unresolved=True)
