"""Where do we have any evidence about quality? Keep diagnostic tasks out of training."""
from __future__ import annotations

from itertools import combinations
from collections import defaultdict
from statistics import fmean

if __package__:
    from . import world as w, score, forecast as f
else:
    import world as w, score, forecast as f


def contrasts(rows):
    items = defaultdict(list)
    for o in rows:
        items[o.task].append(o)
    pairs = defaultdict(list)
    for t,choices in items.items():
        for a,b in combinations(choices,2):
            axis = ("tool" if a.design.system==b.design.system else
                    "system" if a.design.tools==b.design.tools else "both")
            pairs[axis].append((a,b))
    result = {}
    for name,comparisons in pairs.items():
        def info(k):
            observed = [(a,b) for a,b in comparisons if None not in (a.y[k],b.y[k])]
            changed = [(a,b) for a,b in observed if a.y[k]!=b.y[k]]
            return dict(compared=len(observed),discordant=len(changed),
                        tasks=sorted(set(a.task for a,b in changed)),
                        groups=sorted(set(a.group for a,b in changed)))
        result[name]={k:info(k) for k in ("strict","value","evidence")}
    return result


def external(data,panel,base,alt):
    """Identical assigned tools and preload flag, but not verified factorial exposures."""
    configs={c["id"]:c for c in data["configs"]}
    tasks = {t["id"]:t for t in data["tasks"] if t["panel"]==panel}
    sessions={s["id"]:s for s in data["sessions"]}
    names = (base,alt)
    selected = [configs["external:"+a] for a in names]
    if (any(c["verified"] or c["input_variant"]!="standard" for c in selected)
        or not all(selected[0][k]==selected[1][k] for k in ("tools","preload"))):
        raise ValueError("not a nominal prompt comparison")
    obs = []
    out = defaultdict(dict)
    for row in data["rows"]:
        if row["task"] not in tasks:
            continue
        t,arm = tasks[row["task"]],row["config"].split(":")[-1]
        if arm not in names:
            continue
        s,c = sessions[row["session"]],configs[row["config"]]
        if s["tier"]!="external" or s["engine"]!="pi":
            raise ValueError("unexpected evidence tier")
        design = w.Design("nominal_"+t["family"],c["system_kind"],tuple(c["tools"]))
        y = w.measured(row["labels"])
        obs.append(w.Observation(t["group"],t["id"],panel,t["shared_source"],s["id"],arm,
                                 w.Query.before(t),design,y))
        out[t["id"]][arm]=y
    if set(out)!=set(tasks) or any(set(v)!=set(names) for v in out.values()):
        raise ValueError("missing external pair")
    return obs,dict(panel=panel,base=base,alt=alt,
                    totals={a:score.totals([x[a] for x in out.values()]) for a in names},
                    improved=[t for t,x in out.items() if x[alt]["value"]>x[base]["value"]],
                    worsened=[t for t,x in out.items() if x[alt]["value"]<x[base]["value"]])


def probe(data):
    """Post-hoc P -> R probe within the same family. Neither validation nor a deployment rule."""
    p,pt = external(data,"P","routed","proof")
    r,rt = external(data,"R","routed","proof")
    _,grid = external(data,"G","pi","review5")
    if {o.source for o in p}&{o.source for o in r}:
        raise ValueError("directly repeated measurement")
    if {o.group for o in p}!={o.group for o in r}:
        raise ValueError("unexpected family")
    menu = {a:next(o.design for o in p if o.arm==a) for a in ("routed","proof")}
    def compare(training):
        wm = w.World(training)
        panels,rows,chosen = [],[],[]
        for t in sorted({o.task for o in r}):
            task = [o for o in r if o.task==t]
            pl = w.rank(task[0].query,menu,wm,f.SCALE)
            outcome = {o.arm:o.y for o in task}
            forecast = pl["byArm"]
            panels.append((forecast,outcome))
            rows.extend((forecast[a],outcome[a]) for a in menu)
            chosen.append(pl["selected"])
        return dict(selection=chosen,ranking=score.pairwise(panels)["value"],
                    brier=score.loss(rows)["value"]["brier"],
                    always_success_brier=fmean((1-y["value"])**2 for pr,y in rows))
    # Both observed disagreements occur at position four. Remove that one training pair.
    return dict(probe_only=True,shared_family=True,eligible_for_training=False,
                evidence={"P":pt,"R":rt,"G":grid},same_family=compare(p),
                omit_training_disagreement=compare([o for o in p if o.query.turn!=4]))
