"""Measured outcomes only. No generation, tool simulation, or cross-suite leaderboard.

python3 -I -B benchmarks.py [--evidence-root "$ROOT"] [--summary] [--output result.json]
The optional root checks private historical exports against the portable numbers.
The output never includes prompts, replies, accounts, or per-request payloads.
"""
import argparse
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
REPLAY = HERE.parent
sys.path.insert(0, str(HERE))
from benchmarks_sources import (LONG_NAMES, TERMINAL, BBH, CODE_CHECKS, private_audit,
                                require, read_portable, ledger_plan, SOURCES)


def total(events):
    fresh = cache = output = 0
    for event in events:
        require(len(event) == 3 and all(type(v) is int and v >= 0 for v in event), "bad usage")
        f, c, o = event
        fresh, cache, output = fresh + f, cache + c, output + o
    return dict(fresh=fresh, cache=cache, output=output, net=fresh+output,
                gross=fresh+cache+output, calls=len(events))


def item(turn, key, row, *, level=None, new=False, checks=None, fields=None):
    strict = row.get("strict", row.get("passed"))
    value = row.get("value")
    require(strict in (0, 1) and (value is None or strict <= value <= 1), "invalid score")
    require(type(row["tools"]) is int and row["tools"] >= 0, "invalid tool count")
    for pair in (checks, fields):
        if pair:
            require(0 <= pair[0] <= pair[1] and pair[1] > 0, "invalid test or field count")
    events = row["events"]
    first = bool(turn == 1 or new)
    require(not first or events, "missing first call")
    return dict(turn=turn, id=key, level=level, strict=int(strict), value=value,
                checks=checks, fields=fields, resume=bool(row.get("resume")),
                tools=row["tools"], events=events, start=first)


def scores(rows, field):
    pairs = [r[field] for r in rows if r[field] is not None]
    return (dict(passed=sum(p for p, _ in pairs), total=sum(n for _, n in pairs),
                 items=len(pairs)) if pairs else None)


def summarize(rows, detail=True):
    require(rows and len({r["id"] for r in rows}) == len(rows), "duplicate or empty item set")
    events = [e for r in rows for e in r["events"]]
    first = [r["events"][0] for r in rows if r["start"]]
    tail = [e for r in rows for e in r["events"][int(r["start"]):]]
    usage = total(events)
    missing = [r["turn"] for r in rows if not r["events"]]
    strict = sum(r["strict"] for r in rows)
    value = None if any(r["value"] is None for r in rows) else sum(r["value"] for r in rows)
    denominator = usage["fresh"] + usage["cache"]
    result = dict(n=len(rows), sessions=len(first), strict=strict, value=value,
                  checks=scores(rows, "checks"), fields=scores(rows, "fields"),
                  strict_miss=[r["turn"] for r in rows if not r["strict"]],
                  value_miss=None if value is None else [r["turn"] for r in rows if not r["value"]],
                  missing=missing, metered=len(rows)-len(missing), cost_lower_bound=bool(missing),
                  resume=[r["turn"] for r in rows if r["resume"]],
                  tools=sum(r["tools"] for r in rows), **usage,
                  first=total(first), followup=total(tail),
                  per_success=usage["net"]/strict if strict and not missing else None,
                  per_value=usage["net"]/value if value and not missing else None,
                  cache_pct=100*usage["cache"]/denominator if denominator and not missing else None)
    if detail:
        result["rows"] = [{**{k:v for k,v in r.items() if k != "events"},
                           "cost":total(r["events"]) if r["events"] else None,
                           "first_net":sum(r["events"][0][::2]) if r["start"] else 0}
                          for r in rows]
    return result


def compare(reference, candidate):
    """Only compare the same ordered task, complexity, session starts and grading surface."""
    def signature(r):
        return (r["turn"], r["id"], r["level"], r["start"], r["value"] is None,
                *(r[k][1] if r[k] else None for k in ("checks", "fields")))
    require(reference and list(map(signature, reference)) == list(map(signature, candidate)),
            "different tasks, order, levels, sessions, or tests")
    a, b = summarize(reference, False), summarize(candidate, False)
    pairs = list(zip(reference, candidate))
    losses = {}
    for key in ("strict", "value", "checks", "fields"):
        def points(r):
            return r[key][0] if key in ("checks", "fields") else r[key]
        losses[key] = [x["turn"] for x,y in pairs if x[key] is not None and points(x) > points(y)]
    lost = sorted({i for turns in losses.values() for i in turns})
    gained = [x["turn"] for x,y in pairs if y["strict"] > x["strict"]]
    priced = not (a["missing"] or b["missing"])
    saved = a["net"]-b["net"] if priced else None
    cheaper = saved > 0 if priced else None
    return dict(lost=lost, losses=losses, gained=gained, cheaper=cheaper, saved=saved,
                saved_pct=100*saved/a["net"] if priced and a["net"] else None,
                first_saved=a["first"]["net"]-b["first"]["net"],
                followup_saved=a["followup"]["net"]-b["followup"]["net"] if priced else None,
                per_success_saved=a["per_success"]-b["per_success"]
                if a["per_success"] is not None and b["per_success"] is not None else None,
                eligible=bool(cheaper and not lost and b["strict"]),
                all_pass=b["strict"] == b["n"])


def suite(groups, cli=None, pi=None, *, anchor=None, detail=True, **meta):
    baselines = {"cli":cli, "pi":pi}
    if anchor:
        baselines["other"] = anchor
    for rows in groups.values():
        compare(next(iter(groups.values())), rows)
    arms = {name:summarize(rows,detail) for name,rows in groups.items()}
    comparisons = {kind:({name:compare(groups[ref], rows) for name,rows in groups.items()
                            if name != ref} if ref else {}) for kind,ref in baselines.items()}
    eligible = {kind:[name for name,pair in comp.items() if pair["eligible"]]
                for kind,comp in comparisons.items()}
    both = [k for k in eligible["cli"] if k in eligible["pi"]] if cli and pi else None
    return dict(**meta, baselines=baselines, arms=arms, comparisons=comparisons,
                eligible=eligible, eligible_vs_both=both)


def ledger_rows(stage, plan):
    require(stage["complete"] and stage["seal"] == plan["seal"], "ledger seal")
    groups = {}
    for arm in stage["order"]:
        rows = [r for r in stage["rows"] if r["arm"] == arm]
        require(len(rows) == len(plan["arms"][arm]) == 8, "ledger size")
        items = []
        for i, (row, key) in enumerate(zip(rows, plan["arms"][arm]), 1):
            require(row["valid"] and row["turn"] == i and row["kind"] == key["kind"]
                    and row["calls"] == 1 and not row["tools"] and row["write"] == 0
                    and row["promptHash"] == key["prompt"] and row["fields"] == key["fields"]
                    and row["exact"] == (row["replyHash"] == key["answer"]), "ledger mismatch")
            record = dict(strict=row["exact"], tools=0, events=[[row["fresh"],row["cache"],row["out"]]])
            items.append(item(i, "ledgerA:"+row["kind"], record, fields=(row["matched"],row["fields"])))
        groups[arm] = items
    return groups


def build(evidence_root=None, detail=True):
    raw, matched, stage = read_portable(REPLAY)
    audit = private_audit(Path(evidence_root), raw, matched) if evidence_root else None
    report = {}
    def add(name, groups, *args, **kwargs):
        report[name] = suite(groups,*args,detail=detail,**kwargs)

    long = {a:[item(i, "long:%d:%s"%(i, raw["refs"][i-1]["kind"]), r,
                    checks=CODE_CHECKS if raw["refs"][i-1]["kind"] == "code" else None)
               for i,r in enumerate(g["rows"],1)] for a,g in raw["long"].items()}
    add("long100", long, "cli", "pi", labels=LONG_NAMES, source="numeric.json#long",
        match="same 100 prompts and per-turn file snapshots; one conversation per arm",
        grade="value + format + execution protocol; 10 predicate tasks each checked on 841 inputs",
        limits="Pi 70 format only. lazy 72 cloud failure affects 74. hand 86 interrupted, preview only.")
    terminal = {a:[item(i, name, matched["terminal"][i-1][a], new=True, level=level,
                        checks=(n,n)) for i,(name,level,n) in enumerate(TERMINAL,1)] for a in ("cli","pi")}
    add("terminal9", terminal, "cli", "pi", source="matched.json#terminal",
        match="same final request and starting tree per task; three tasks per level; separate sessions",
        grade="all official checks must pass; no separate scalar value score",
        limits="Selected Terminal-Bench 2.0 tasks on Debian 13. Historical Pi. No leaderboard inference.")
    report["terminal9"]["levels"] = {
        level:suite({a:[r for r in rs if r["level"] == level] for a,rs in terminal.items()},
                    "cli","pi",detail=False) for level in ("easy","medium","hard")}
    add("ledgerA8",ledger_rows(stage,ledger_plan(REPLAY)),"cli-all","pi-all",
        source="live/stage1.json + live/probe.mjs", match="same generated questions, order and targets; context selection varies",
        grade="valid and exact reply digest; field counts from original log; no independent semantic value grade",
        limits="First run only. Later repeats excluded. pi-all and cli-all also have identical prompt hashes.")

    for name, group in raw["short"].items():
        def key(r):
            return "short:"+str(r["kind"])
        rows = {a:[item(i,key(r),r) for i,r in enumerate(items,1)] for a,items in group.items()}
        base = next((a for a in ("base5","fieldbase5","pi") if a in group),None)
        add(name, rows,"cli" if "cli" in group else None,base,anchor="routed" if name in ("P","R") else None,
            source="numeric.json#short/"+name, match="same ordered item IDs within this suite only",
            grade="recorded strict score; value also accepts comma in place of slash" if name=="files"
                  else "recorded strict and value flags; identical rubric",
            limits="T reuses 12 Y/Z items. P7 repeats T11 and Z6. No joining across suites.")
    report["bbh"]["source_items"] = BBH

    def cache(key, arm, n):
        return [item(i,"inventory:"+str(i),r[arm]) for i,r in enumerate(matched[key][:n],1)]
    add("inventory15",dict(cli=cache("original","cli",15),pi=cache("original","pi",15),
                           cli_retest=cache("paired","cli",15),pi_tuned=cache("paired","pi",15)),
        "cli","pi",source="matched.json#original + paired[0:15]",
        match="same 15 prompts, answers and starting tree. Later pair reuses inventory20 turns 1–15.",
        grade="recorded answer and command success; no secondary value metric")
    add("inventory20",dict(cli=cache("paired","cli",20),pi_tuned=cache("paired","pi",20)),
        "cli",source="matched.json#paired",match="same 20 turns; no 20-turn original Pi",
        grade="recorded answer and command success; first 15 also shown in inventory15")
    add("cache4",{a:[item(i,"cache:"+str(i),r) for i,r in enumerate(matched[a],1)]
                  for a in ("tinyref","tinytest","restored")},anchor="tinyref",
        source="matched.json#tinyref,tinytest,restored",match="same four prompts; restored includes idle restart",
        grade="stored exact response and requested tool protocol")
    return {"scope":"historical measured rows; no pooled win rate, generation, or adoption claim",
            "cost":"fresh + output. First = first model request per session. Cache reads excluded. "
                   "Per success includes failed items. Missing usage prevents a cost decision.",
            "rule":"eligible requires complete metering, lower total net and no lost strict, value, test or field score on any matched item",
            "sources":SOURCES, "source_audit":audit, "suites":report}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence-root",type=Path)
    parser.add_argument("--output",type=Path)
    parser.add_argument("--summary",action="store_true")
    args = parser.parse_args()
    data = build(args.evidence_root, not args.summary)
    text = json.dumps(data,ensure_ascii=False,allow_nan=False,separators=(",",":"))+"\n"
    if args.output:
        args.output.write_text(text,encoding="utf8")
    else:
        print(text,end="")


if __name__ == "__main__":
    main()
