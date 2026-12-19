"""Verify the single private HW2 ledger. Export counters and booleans only."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import subprocess

if __package__:
    from . import forecast as f
else:
    import forecast as f

LOCK = f.RESULTS/"lock.json"
OUTPUT = f.RESULTS/"measured.json"
COUNT = ("calls","requests","successes","failures","retries","fresh","cache","out","net","unknown")
SCORES = ("strict","exact","value","format","unit","citation","evidence")
META = ("firstTokenMs","ms","initialCache","write","unnecessary")


def need(test,msg):
    if not test:
        raise ValueError(msg)


def count(n):
    return type(n) is int and n>=0


def sanitize(row):
    valid = row["valid"]
    need(type(valid) is bool and type(row["resumed"]) is bool,"missing validity")
    need(all(count(row[k]) for k in COUNT),"invalid counter")
    need(all(row[k] is None or type(row[k]) is bool for k in SCORES),"invalid score")
    need(all(row[k] is None or count(row[k]) for k in META),"invalid optional counter")
    need(all(t["name"] in ("load_tools","read") for t in row["tools"]),"unfamiliar tool")
    first = row["events"][0].get("fresh") if row["events"] else None
    need(first is None or count(first),"unexpected first request")
    scores = {k:(int(row[k]) if row[k] is not None else None) for k in SCORES}
    events = row["events"]
    steps = [{k:e[k] for k in ("fresh","cache","out","write")} for e in events if e.get("metered")]
    if valid:
        need(all(scores[k] is not None for k in ("strict","value","format","exact")),"ungraded")
        need(len(steps)==row["calls"] and not row["unknown"],"unmetered")
    else:
        need(all(v is None for v in scores.values()),"partial run graded")
    return dict(task=row["task"],arm=row["arm"],complete=valid,resumed=row["resumed"],
                **scores,calls=row["calls"],tools=row["requests"],errors=row["failures"],
                reads=sum(t["name"]=="read" for t in row["tools"]),
                load_tools=sum(t["name"]=="load_tools" for t in row["tools"]),
                retries=row["retries"],fresh=row["fresh"],cache=row["cache"],output=row["out"],
                net=row["net"],unknown=row["unknown"],first_fresh=first,steps=steps,
                **{k:row[k] for k in META})


def extract(ledger):
    lock_id = f.verify(LOCK)
    lock = json.loads(LOCK.read_bytes())
    raw = ledger.read_bytes()
    data = json.loads(raw)
    result = json.loads(subprocess.check_output(["node",str(f.HERE/"live/run.mjs"),"--verify",
                                                "--lock",str(LOCK),"--out",str(ledger)]))
    need(data["mode"]=="live" and ledger.read_bytes()==raw,"wrong mode or ledger changed")
    need(data["codeHash"]==lock["codeHash"] and result["codeMatches"],"wrong runner")
    need(data["lockHash"]==lock_id and data["seal"]==lock["seal"],"wrong study")
    need(result["amount"]==data["amount"] and result["pending"] is None,"pending request")
    need(result["amount"]["net"]<=28000 and result["amount"]["unknown"]==0,"bad metering")
    need(result["complete"]==data["complete"],"completion drift")
    need(all(set(data[key])=={"n","fresh","cache","out","write","net","all","unknown"}
             and all(count(v) or (k=="write" and v is None) for k,v in data[key].items())
             for key in ["amount"]),"invalid totals")
    rows = [sanitize(r) for r in data["rows"]]
    return dict(study="hw2-v1",mode="live",ledger_sha256=f.digest(raw),lock=lock_id,
                seal=lock["seal"],codeHash=lock["codeHash"],model=data["model"],
                effort=data["effort"],sdk=data["sdk"],complete=data["complete"],amount=data["amount"],
                planned=16,rows=rows)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("ledger",type=Path)
    p.add_argument("--write",action="store_true")
    args = p.parse_args()
    obj = extract(args.ledger.resolve(strict=True))
    if args.write:
        f.write_new(OUTPUT,obj)
    need(OUTPUT.read_bytes()==f.canonical(obj),"public summary drift")
    print(json.dumps({"rows":len(obj["rows"]),"complete":obj["complete"],"amount":obj["amount"]}))
