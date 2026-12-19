"""Independent cross-file invariants for the follow-up T4 runs.

From scripts/replay: python3 -B hw/robust_verify.py [--jitter]
Use --cpu report-name=cpu-report-path to compare full non-hardware fields.
"""
import argparse
import hashlib
import json
from pathlib import Path
from statistics import median

if __package__:
    from . import cli_compare, inner_verify, large, robust, robust_jitter
else:
    import cli_compare, inner_verify, large, robust, robust_jitter

HERE = Path(__file__).resolve().parent
DEFAULT = HERE / "results" / "t4"


def check(value, what):
    if not value:
        raise ValueError(what)


def read(path):
    return json.loads(path.read_bytes())


def verify_pairing(cohort, baseline, budgets, profile, horizon):
    labels = ("net", "input", "fresh", "read", "output", "calls", "tools", "peak", "missing")
    actions = budgets["actions"]
    old = actions["272/240"]
    check({**old,"cap":400000} == actions["400/240"],"cap changed physical counters")
    check(all(baseline[k] == old[k] for k in labels), "old ledger drift")
    for left, right in zip(baseline["rows"], budgets["rows_by_trigger"]["240000"]):
        check(right[:16]+[right[17], int(right[8] > 272000)] == left, "native baseline drift")
    views = {}
    for k, item in actions.items():
        trigger = item["trigger"]
        rows = budgets["rows_by_trigger"][str(trigger)]
        check(len(rows)==robust.N and all(len(x)==len(large.COLUMNS) for x in rows),"missing rows")
        check(all(large.safe(row,item["cap"]) for row in rows),"cap, evidence, or raw-window failure")
        for row in rows:
            check(row[0]+row[1]==row[12] and row[0]+row[2]==row[13] and row[12]+row[2]==row[14],
                  "input or output mismatch")
            check(row[5]+int(row[9]>=trigger)==row[21],"crossing count")
            check(row[8] <= item["envelope"]["peak_bound"],"peak bound")
            if row[17] is not None:
                check(1 <= row[17] <= int(horizon)*10,"fold outside horizon")
        check(item["net"]==sum(row[13] for row in rows),"total")
        check(item["median_net"]==median(row[13] for row in rows),"median")
        check(item["vs_240"]==large.paired(rows, budgets["rows_by_trigger"]["240000"],trigger!=240000),
              "paired cost drift")
        check(item["vs_same_cli"]==large.paired(rows,cohort["cli"]["rows_by_trigger"][str(trigger)],
                                                profile!="cli"),"same-trigger CLI cost drift")
        if item["cap"]==400000:
            views[k]=item
    for item in views.values():
        check(item["net_rank"]==1+sum(v["net"]<item["net"] for v in views.values()),"wrong rank")


def verify(folder=DEFAULT, jitter=False, compare=()):
    names = ["robust", "cli_compare", "large"] + (["robust_jitter"] if jitter else [])
    reports = {name:read(folder/f"{name}.json") for name in names}
    summaries = {}
    for name, report in reports.items():
        check("T4" in report["device"] and report["parity"]["gpu_compared"],"not a T4 replay")
        check(report["parity"]["checks"]==4956, "incomplete numerical self-check")
        if "lock" in report:
            lock_path = folder / f"{name}.lock.json"
            check(report["lock"]==inner_verify.sha(lock_path),"precommit digest changed")
            lock = read(lock_path)
            check(report["settings"]==lock["settings"],"changed conditions")
            if name=="large":
                check(report["chosen"]==large.select(report["fit"])==lock["chosen"],"changed selector")
                check(report["fit"]==lock["development_summary"],"changed development evidence")
            if name=="robust":
                check(report["routes"]==lock["routes"],"changed prefix rule")
        else:
            check(report["robust_lock"]==cli_compare.LOCK,"different robust lock")
        summaries[name] = dict(sha256=inner_verify.sha(folder/f"{name}.json"),
                               numerical_sha256=robust.h.digest(inner_verify.semantic(report)))
    routes = cli_compare.load_lock(folder/"robust.lock.json")
    a, b, c = (reports[name] for name in names[:3])
    check(a["summary"]==robust.aggregate(a["sets"]),"robust aggregate")
    check(b["virtual"]["summary"]==cli_compare.summarize(b["virtual"]["sets"]),"CLI aggregate")
    check(b["actual_100t"]["rows"]["pi"]["net"]==13351,"Pi 100-turn net")
    check(b["actual_100t"]["rows"]["cli"]["net"]==15369,"CLI 100-turn net")
    check(c["evals"]==3*len(large.PERIODS)*len(large.PRICES)*len(large.THRESHOLDS)*2*large.N,
          "large evaluation budget")
    for part in ("test","drift"):
        check(large.overview(c["sets"][part])==c["summary"][part],"large aggregate")
        for n in robust.HOLDOUT:
            x = a["sets"][part][str(n)]
            y = b["virtual"]["sets"][part][str(n)]
            z = c["sets"][part][str(n)]
            check(x["tape"]==y["tape"]==z["tape"] and x["prefix"]==y["prefix"],"unpaired tapes")
            choices=[robust.route(routes,g)["router_asymmetric"] for g in x["observed"]]
            check(robust.h.digest(choices)==y["assignments"],"post-hoc routing")
            for price in ("371","740"):
                primary=x["scores"][price]
                cli=y["prices"][price]
                big=z["prices"][price]
                for arm,method in (("router","router_asymmetric"),("pi","base")):
                    for key in ("net","fresh","read","output","peak","tools","calls","missing"):
                        check(primary[method][key]==cli[arm][key],"changed robust ledger")
                    check(primary[method]["ratios"]==cli[arm]["vs_pi"]["ratios_ppm"],"changed ratios")
                for arm in ("pi","cli"):
                    verify_pairing(big,cli[arm],big[arm],arm,n)
                for i, choice in enumerate(choices):
                    expected=cli["pi" if choice==robust.BASE else "fixed188"]["rows"][i]
                    check(expected==cli["router"]["rows"][i],"inconsistent route")
                check(not cli["raw0"]["eligible"] and not cli["raw0"]["raw20_contract"],
                      "aggressive comparison treated as eligible")
    if jitter:
        report=reports["robust_jitter"]
        for ppm, combinations in report["sets"].items():
            check(robust_jitter.summary(combinations)==report["summary"][ppm],"jitter summary")
            for groups in combinations.values():
                check(len({m["source"] for m in groups.values()})==1,"mismatched jitter tasks")
                check(len({v["first"] for k,v in groups.items() if k!="late"})==1,"mismatched prefix")
                check(groups["periodic"]["second"]==groups["double"]["second"],"mismatched retry prefix")
    for arg in compare:
        name,path=arg.split("=",1)
        reference=read(Path(path))
        check(reference["device"]=="CPU","expected CPU reference")
        check(inner_verify.semantic(reports[name])==inner_verify.semantic(reference),"CPU disagreement")
        summaries[name]["cpu_match"]=True
    return summaries


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--folder",type=Path,default=DEFAULT)
    p.add_argument("--cpu",action="append",default=[])
    p.add_argument("--jitter",action="store_true")
    args=p.parse_args()
    print(json.dumps(verify(args.folder,args.jitter,args.cpu),sort_keys=True))
