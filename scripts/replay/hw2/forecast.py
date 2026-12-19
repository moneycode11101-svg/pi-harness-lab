"""Freeze estimates without the grader, an answer file or the executor."""
from __future__ import annotations
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import subprocess
import sys

if __package__:
    from . import world as w
else:
    import world as w

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
SCALE = 1000
BASE = "base"


def digest(data):
    return hashlib.sha256(data).hexdigest()


def canonical(obj):
    return (json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",",":"),
                       allow_nan=False)+"\n").encode()


def write_new(path,obj):
    with path.open("xb") as f:
        f.write(canonical(obj))


def public_inputs():
    # Public task inputs are transformed into five numeric features. No model calls.
    dry = json.loads(subprocess.check_output(["node",str(HERE/"live/run.mjs"),"--dry-run"]))
    plan = dry["plan"]
    if (plan["model"],plan["effort"],plan["sdk"],plan["limits"]["net"]) != (
            "gpt-6.3-astra","low","1.10.0",28000):
        raise ValueError("changed model or budget")
    if tuple(plan["arms"]) != w.ARMS or any(w.reader(**cfg)!=w.MENU[arm]
                                              for arm,cfg in plan["arms"].items()):
        raise ValueError("study has an unfamiliar intervention")
    if (plan["checkLine"] != "Before answering, check the requested values, units and output format."
            or plan["tools"] != ["load_tools","read"]):
        raise ValueError("unknown directive or grant")
    queries = {task:w.Query.before(dict(t,promptBytes=len(t["prompt"].encode())))
               for task,t in plan["tasks"].items()}
    expected = {(task,a) for task in queries for a in w.ARMS}
    if len(plan["order"])!=16 or {(x["task"],x["arm"]) for x in plan["order"]}!=expected:
        raise ValueError("unpaired evaluation")
    return queries, dry["seal"], dry["codeHash"]


def compact(y):
    if isinstance(y,dict):
        return {k:compact(v) for k,v in y.items()}
    if isinstance(y,list):
        return [compact(v) for v in y]
    return round(y,8) if isinstance(y,float) else y


def training_rows():
    data = json.loads((RESULTS/"archive.json").read_bytes())
    return w.archive(data)


def training_id(rows):
    return digest(canonical([asdict(x) for x in rows]))


def prediction(world,q):
    main = w.rank(q,w.MENU,world,SCALE)
    direct = w.rank(q,w.MENU,world,SCALE,mode="direct")
    fixed = w.rank(q,w.MENU,world,SCALE,mode="fixed")
    pooled = w.rank(q,w.MENU,world,SCALE,mode="pooled")
    one = w.plan(q,w.MENU,world,SCALE,BASE,depth=1)
    two = w.plan(q,w.MENU,world,SCALE,BASE,depth=2)
    simpler = w.plan(q,w.MENU,world,SCALE,BASE,depth=2,behavior=False)
    reference = main["byArm"]
    choices = dict(always_base=BASE, always_check="check", always_defer="defer", both="both",
                   first_only=min(reference,key=lambda a:reference[a]["first_fresh"]),
                   fixed=fixed["selected"], explicit_read=BASE if q.reads else "defer",
                   joint=main["selected"], direct=direct["selected"], cost_only=main["costOnly"],
                   strict_only=main["performance"], one_step=one["selected"],
                   two_step=two["selected"], no_behavior=simpler["selected"])
    def effects(k):
        a,b,c,d = [reference[name][k] for name in w.ARMS]
        if None in (a,b,c,d):
            return None
        return dict(check=b-a, defer=c-a, both=d-a, interaction=d-b-c+a)
    return compact(dict(query=asdict(q),byArm=reference,choices=choices,support=main["support"],
                        scores=main["utility"],direct_scores=direct["utility"],
                        pooled=pooled["byArm"][BASE], fixed_predictions=fixed["byArm"],
                        paths=two["paths"], one_step=one["paths"], no_behavior=simpler["paths"],
                        effects={k:effects(k) for k in ("net","strict","calls","tools","cache")},
                        promotion=False))


def freeze():
    queries,seal,code = public_inputs()
    rows = training_rows()
    # Strict separation by protocol: the benchmark grid does not train the reader panel.
    source = [r for r in rows if r.design.protocol=="reader"]
    if len(source)!=12 or len({r.task for r in source})!=3:
        raise ValueError("wrong development sample")
    wm = w.World(source)
    return dict(protocol="hw2-v1",seal=seal,codeHash=code,model="gpt-6.3-astra",split="prospective",
                training=dict(rows=len(source),tasks=len(wm.by_task),digest=training_id(source),
                              primaryDigest=training_id(rows),strict_failures=sum(1-o.y["strict"] for o in source)),
                source={p:digest((HERE/p).read_bytes()) for p in ("world.py","forecast.py",
                        "../../../계획-HW2.md","live/public.mjs","live/run.mjs")},
                tool_permission_change=False,first_call_uses_candidate_outcomes=False,
                measure="fresh + output",scale=SCALE,quality_discrimination_established=False,
                predictions={t:prediction(wm,q) for t,q in queries.items()})


def verify(path):
    raw = path.read_bytes()
    if canonical(freeze())!=raw:
        raise ValueError("prediction or source drift")
    return digest(raw)


if __name__ == "__main__":
    path = RESULTS/"lock.json"
    if sys.argv[1:] == ["--freeze"]:
        write_new(path,freeze())
    elif sys.argv[1:] != ["--verify"]:
        raise SystemExit("use --freeze once, then --verify")
    print(verify(path))
    for t,x in json.loads(path.read_bytes())["predictions"].items():
        print(t,x["choices"]["joint"],*(round(x["byArm"][k]["net"]) for k in w.ARMS))
