"""Rebuild the one-hour comparisons using the portable evidence in this repository."""
import argparse
import json
import sys
from pathlib import Path

if __package__:
    from . import replay as r
else:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import replay as r

N = 512
WINDOWS = {"272/240": (272000, 240000), "272/255616": (272000, 255616), "400/360": (400000, 360000)}
TARGET = r.HERE / "summary.json"


def compact(m):
    return {k: m[k] for k in ("net", "gross", "hit_pct", "calls", "tools", "input_now", "folds")}


def observed(arm):
    """Reference meter from the historical 100-turn session. Keep the initial cache read."""
    rows = r.long_rows(arm)
    calls = [e for row in rows for e in row["events"]]
    f, c, o = map(sum, zip(*calls))
    return dict(net=f+o, gross=f+c+o, calls=len(calls), tools=sum(row["tools"] for row in rows),
                hit_pct=r.hit(c, f), input_now=sum(calls[-1][:2]), folds=0)


def holdout(arm):
    """Forecast warm blocks 6-10 with blocks 2-5. Only the question lengths of 6-10 are known."""
    warm = r.long_rows(arm)[0]["events"][0][1]
    hist = r.replay(r.mixed(arm, r.schedule(100, 100), persistent=False), initial_cache=warm)
    actual = observed(arm)
    r.require(compact(hist["end"]) == actual, "historical meter failed")
    test = r.replay(r.mixed(arm, r.schedule(50, 100), persistent=False), initial_cache=warm)
    start = hist["series"][50]
    r.require(test["series"][50] == start, "holdout changed the prefix")
    def tail(m):
        return {k: m[k] - start[k] for k in ("net", "gross", "calls", "tools")} | {
            "hit_pct": r.hit(m["cache"]-start["cache"], m["fresh"]-start["fresh"])}
    y, guess = tail(hist["end"]), tail(test["end"])
    return dict(actual100=actual, actual_last50=y, predicted_last50=guess,
                net_error_pct=round(100*(guess["net"]-y["net"])/y["net"], 6),
                hit_error_pp=round(guess["hit_pct"] - y["hit_pct"], 6))


def range90(values):
    ordered = sorted(values)
    return [ordered[round((len(ordered)-1)*p/100)] for p in (5, 50, 95)]


def vary_workload():
    """Paired schedule perturbations. Quantiles of scenarios, not confidence limits."""
    metrics = ("net", "hit_pct")
    results = {}
    for scenario in ("mixed", "heavy"):
        records = {a: [] for a in r.ARMS}
        for seed in range(N):
            for a in r.ARMS:
                m = r.replay(r.steps(scenario, a, seed=seed), marks=(500,))["end"]
                records[a].append(m)
        results[scenario] = {a: {k: range90([v[k] for v in rows]) for k in metrics}
                             for a, rows in records.items()}
        delta = [v["net"]-b["net"] for v,b in zip(records["v2"], records["base"], strict=True)]
        results[scenario]["paired_v2_minus_base"] = range90(delta)
    return results


def summarize(scenario, arm):
    seq = list(r.steps(scenario, arm))
    nominal = r.replay(seq, marks=range(1, 501))
    checkpoints = {str(k): compact(nominal["series"][k]) for k in r.CHECKPOINTS}
    crossing = next((i for i, m in nominal["series"].items() if m["hit_pct"] >= 99), None)
    changes = {}
    for name, when in [("one_mid", [251]), ("one_late", [451]), ("every_100", [101,201,301,401])]:
        changes[name] = compact(r.replay(seq, cold_at=when)["end"])
    for name, (cap, trigger) in WINDOWS.items():
        data = r.replay(seq, threshold=trigger, capacity=cap)
        changes[name] = compact(data["end"]) | {"fold_at": data["fold_at"]}
    changes["plus_30_visible"] = compact(r.replay(r.steps(scenario, arm, extra=30))["end"])
    if scenario == "mixed":
        changes["pilot_output_sensitivity"] = compact(r.replay(
            r.steps("mixed", arm, extra=r.COEF[arm]["output_offset"]))["end"])
    # What if all responses could reuse the prefix up to the last 3 tokens?
    # This is an accounting bound. It is not an implemented optimization.
    changes["gap_3_if_reusable"] = compact(r.replay(seq, calibration_gap=3)["end"])
    return dict(estimate=nominal["end"], first_cumulative_99=crossing, checkpoints=checkpoints,
                sensitivity=changes)


def repeated(name, arm):
    run = r.replay(r.repeat_short(name, arm), marks=range(1, 501))
    return dict(measured_output_pattern=run["end"],
                same_pi_outputs=r.replay(r.repeat_short(name, arm, fixed_pi=True))["end"],
                first_cumulative_99=next((i for i, v in run["series"].items() if v["hit_pct"] >= 99), None),
                checkpoints={str(k): compact(run["series"][k]) for k in r.CHECKPOINTS})


def build():
    return dict(metadata=dict(virtual_seconds=3600, units=500, interval_seconds=7.2,
                              fixed_quality=None, subscription_calls_during_replay=0,
                              paired_seeds=N, workload_percentiles=[5,50,95],
                              nominal_window="400/360", meters="net=uncached+output, gross=net+cached"),
                measured_pilot=r.FACTS["spent"], calibrated=r.COEF,
                backtest={arm: holdout(arm) for arm in ("cli","base")},
                repeated={name:{arm:repeated(name, arm)
                    for arm in r.ARMS if arm in r.TRIALS[name]} for name in r.SHORT_LENGTHS},
                simulated={s:{a:summarize(s,a) for a in r.ARMS} for s in r.SCENARIOS},
                workload_sensitivity=vary_workload())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--check", action="store_true", help="Compare recomputed results with summary.json")
    group.add_argument("--json", action="store_true", help="Print the complete new report to stdout")
    args = parser.parse_args()
    doc = build()
    if args.json:
        print(json.dumps(doc, indent=2, allow_nan=False))
        return
    if args.check:
        r.require(doc == json.loads(TARGET.read_bytes()), "stored and recomputed results differ")
        print("summary.json matches")
    print("Simulation, 500 units in a virtual hour. No live calls or quality estimates.")
    print("work         arm    calls   tools   fresh  output     net  cache hit        gross")
    for s, arms in doc["simulated"].items():
        for a, item in arms.items():
            m = item["estimate"]
            print(f"{s:12} {a:6} {m['calls']:5} {m['tools']:7} {m['fresh']:7} {m['output']:7}"
                  f" {m['net']:7} {m['hit_pct']:9.4f}% {m['gross']:12}")


if __name__ == "__main__":
    main()
