"""Additional archived stress test, never a training set or prospective trial.

Only nominally matched baseline variants from other experimental schedules are
usable. They have different instructions for the surrounding assignment and
have not met the controlled panel's proof requirements.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import replace
import json
import sys

if __package__:
    from . import forecast as f, world as w, score, phase, structural, backtest
else:
    import forecast as f, world as w, score, phase, structural, backtest

ESTIMATORS = {"locked":w.World,"phase":phase.Phased,"structural":structural.Structural}
PANEL = {"Q":("fieldbase5","fieldbase3","fieldcombined3"),
         "D":("pi","lean","combined"), **dict.fromkeys(("V","Y","Z","G","J"),("pi",))}
EXTERNAL_LOCK = f.RESULTS/"transfer_lock.json"


def load():
    data = json.loads((f.RESULTS/"archive.json").read_bytes())
    train = [o for o in w.archive(data) if o.design.protocol=="short"]
    return train,data


def make(train,metadata):
    tasks = {o["id"]:o for o in metadata["tasks"] if o["panel"] in PANEL}
    if {o.source for o in train}&{v["shared_source"] for v in tasks.values()}:
        raise ValueError("external query also used in training")
    config = {c["id"].split(":")[1]:c for c in metadata["configs"] if c["id"].startswith("external:")}
    estimators = {name:ctor(train) for name,ctor in ESTIMATORS.items()}
    result = {}
    for t,x in tasks.items():
        panel = x["panel"]
        q = w.Query.before(x)
        # Count only explicitly named files. A question with no inventory is ambiguous.
        if x["fileCount"]:
            q = replace(q,reads=x["fileCount"])
        menu = {}
        for a in PANEL[panel]:
            cfg = config[a]
            if cfg["preload"] or cfg["input_variant"]!="standard" or cfg["verified"]:
                raise ValueError("unexpected transfer protocol")
            d = w.Design("short",cfg["system_kind"],tuple(cfg["tools"]))
            if d not in estimators["locked"].by_design:
                raise ValueError("missing nominally comparable arm")
            menu[a] = d
        predictions = {k:w.rank(q,menu,wm,f.SCALE) for k,wm in estimators.items()}
        result[t] = dict(panel=panel,predictions=predictions)
    expected = sum(len(y["predictions"]["locked"]["byArm"]) for y in result.values())
    if expected!=69 or len(result)!=47:
        raise ValueError("transfer cover changed")
    return f.compact(dict(training=f.training_id(train),protocol="descriptive-only",items=result,rows=expected,
        source={p:f.digest((f.HERE/p).read_bytes()) for p in ("world.py","phase.py","structural.py","transfer.py")}))


def read_expected():
    train,data = load()
    result = make(train,{k:data[k] for k in ("tasks","configs")})
    if f.canonical(result)!=EXTERNAL_LOCK.read_bytes():
        raise ValueError("historical transfer prediction drift")
    return result,data


def evaluate(expected,data):
    answers,classes = defaultdict(dict),{}
    sessions = {s["id"]:s for s in data["sessions"]}
    for r in data["rows"]:
        t = r["task"]
        if t not in expected["items"]:
            continue
        meta = expected["items"][t]
        panel = meta["panel"]
        arm = r["config"].split(":")[-1]
        if arm not in PANEL[panel]:
            continue
        s = sessions[r["session"]]
        if ((s["tier"],s["engine"],s["model"],s["effort"],s["sdk"],s["revision"])
            !=("external","pi","gpt-6.3-astra","low","1.10.0","8786f8e") or arm in answers[t]):
            raise ValueError("wrong historical schedule")
        answers[t][arm] = w.measured(r["labels"])
        classes[t]=panel
    if set(answers)!=set(expected["items"]) or any(set(PANEL[classes[t]])!=set(v) for t,v in answers.items()):
        raise ValueError("external row coverage changed")
    counts = dict(tasks=len(answers),rows=sum(len(x) for x in answers.values()))
    analysis = {}
    for group,scope in {"all":tuple(PANEL),"paired":("Q","D"),"singleton":("V","Y","Z","G","J"),
                        "grid":("G","J"),"mixed":("V","Y","Z"),"quick":("Q",),"hard":("D",)}.items():
        subset = {t:g for t,g in answers.items() if classes[t] in scope}
        analysis[group] = {}
        for k in ESTIMATORS:
            panels = [(expected["items"][t]["predictions"][k]["byArm"],a) for t,a in subset.items()]
            pairs = [(p[arm],y) for p,g in panels for arm,y in g.items()]
            item = dict(metrics=score.loss(pairs),rank=score.pairwise(panels))
            if all(len(a)>1 for a in subset.values()):
                decisions = {t:expected["items"][t]["predictions"][k]["selected"] for t in subset}
                item["logged_selection"] = score.totals([a[decisions[t]] for t,a in subset.items()])
                item["logged_base"] = score.totals([a[PANEL[classes[t]][0]] for t,a in subset.items()])
                item["decisions"] = decisions
            analysis[group][k] = item
    return dict(nominal_schedules_only=True,prospective=False,counts=counts,panels=analysis)


if __name__=="__main__":
    if sys.argv[1:]==["--freeze"]:
        train,data = load()
        f.write_new(EXTERNAL_LOCK,make(train,{k:data[k] for k in ("tasks","configs")}))
    elif sys.argv[1:]!=["--verify"]:
        raise SystemExit("use --freeze once or --verify")
    print(read_expected()[0]["rows"],f.digest(EXTERNAL_LOCK.read_bytes()))
