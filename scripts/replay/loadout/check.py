"""Recalculate synthetic answers, measured costs and the pre-v2 HW2 forecast offline."""
import argparse
import csv
from fractions import Fraction
from io import StringIO
import json
from statistics import median
from math import isclose
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))
from hw2 import session, simulate, world


def require(condition, why):
    if not condition:
        raise ValueError(why)


def load(name):
    return json.loads((ROOT / name).read_bytes())


def table(raw):
    return list(csv.DictReader(StringIO(raw)))


def answers(suites):
    """Derive the answer key without consulting any model response."""
    fixtures = suites["main"]["files"]
    state = table(fixtures["state.csv"])
    prices = {r["sku"]: (n, int(r["cents"])) for n, r in enumerate(table(fixtures["rates.csv"]), 2)}

    def winners(cutoff):
        latest = {}
        for n, row in enumerate(state, 2):
            key = int(row["t"]), int(row["rev"])
            job = row["job"]
            if key[0] <= cutoff and (job not in latest or latest[job][0] < key):
                latest[job] = (key, n, row)
        return {n: r for _, n, r in latest.values() if r["active"] == "1"}

    def qty(rows):
        return sum(int(r["qty"]) for r in rows.values())

    def cite(numbers):
        return ",".join(f"L{n}" for n in sorted(set(numbers)))

    active, earlier = winners(20), winners(19)
    total = sum(int(r["qty"]) * prices[r["sku"]][1] for r in active.values())
    delta = sum(int(r["qty"]) * (19 - prices["t"][1]) for r in active.values() if r["sku"] == "t")
    opt, _, x, y = max((17*x + 23*y, -x-y, -x, -y)
                       for x in range(43//4 + 1) for y in range(43//7 + 1)
                       if 4*x + 7*y <= 43 and 7*x + 3*y <= 42)
    time = Fraction(160160, 48000) - Fraction(20, 1000)
    frame = time * Fraction(30000, 1001)

    def side(size):
        return (size + 2*2 - 2*(3-1) - 1)//2 + 1

    lookup = table(suites["search"]["files"]["state.csv"])
    match, = [r["qty"] for r in lookup if r["key"] == "K27"]
    return {
        "sensor": str(sum(19 <= t < 83 for t in range(3, 84, 8))),
        "latest": f"{qty(active)}|{cite(active)}",
        "replay": "".join(sorted(r["job"] for r in earlier.values())) + f"|{qty(earlier)}",
        "convolution": f"{(12//4*3*3+1)*24}|{side(19)}|{side(23)}",
        "join": f"{total}|{cite(prices[r['sku']][0] for r in active.values())}",
        "allocation": f"{-x}|{-y}|{opt}",
        "sync": str(frame.numerator // frame.denominator),
        "correction": f"{total}|{total+delta}|{delta}",
        "short": str(2 + 3), "lookup": match,
    }


def sum_rows(rows, tasks, arm, key):
    require([r["task"] for r in rows] == [t["id"] for t in tasks], "missing or reordered task")
    passed = 0
    for row, task in zip(rows, tasks):
        target = key[task["id"]]
        require(target == task["expected"], "fixture and key disagree")
        tools = []
        if task["id"] == "lookup":
            tools = ["load_tools", "grep"] if arm == "base" else ["grep"]
        elif task["files"]:
            tools = ["cat"] if arm == "cli" else ["read"]
        require(row["tools"] == tools, "unexpected tool trace")
        require(len(row["calls"]) > len(tools), "absent tool response")
        require(type(row["ms"]) is int and type(row["first_text_ms"]) is int and
                0 <= row["first_text_ms"] <= row["ms"], "invalid duration")
        passed += row["answer"] == target
    calls = [event for row in rows for event in row["calls"]]
    for event in calls:
        require(len(event) == 3 and all(type(v) is int and v >= 0 for v in event), "bad token count")
    fresh, cached, output = map(sum, zip(*calls))
    first = calls[0][0] + calls[0][2]
    require(calls[0][1] == 0, "warm initial request")
    require(fresh + cached > calls[0][0], "empty follow-up")
    return dict(turns=len(rows), passed=passed, calls=len(calls), tools=sum(len(r["tools"]) for r in rows),
                ms=sum(r["ms"] for r in rows), first_text_median_ms=median(r["first_text_ms"] for r in rows),
                fresh=fresh, cached=cached, output=output,
                net=fresh + output, gross=fresh + output + cached, first=first, later=fresh + output - first,
                first_input=calls[0][0], next_cache=calls[1][1],
                hit_pct=round(100 * cached / (fresh + cached), 3),
                later_hit_pct=round(100 * cached / (fresh + cached - calls[0][0]), 3))


def forecast(suites, data, design):
    """Only use the pilot's first input to set the starting cost. No v2 answers or usage."""
    engine, menu = simulate.source("field", False)
    size = {k: len(v.encode()) for k, v in design["preambles"].items()}
    shift = (size["v2"] - size["pilot"]) / 4
    require(shift == (design["wire_prompt_bytes"]["v2"] - design["wire_prompt_bytes"]["pilot"]) / 4,
            "preamble size change")
    out = {}
    for suite, plan in suites.items():
        qs = [world.Query(len(t["prompt"].encode()), sum(len(plan["files"][f].encode()) for f in t["files"]),
                          len(t["files"]), bool(t["files"]), i)
              for i, t in enumerate(plan["tasks"], 1)]
        steps = engine.forecast(qs, menu["fieldbase6"])
        for delta in (0, 24, shift, 96):
            expected = design["forecast"][suite][str(delta)]
            first = data[suite]["pilot"][0]["calls"][0][0] + delta
            steps[0]["increments"][0] = first
            reuse = session.project([first, 60], overhead=engine.overhead)[0][1]["cache"]
            require(first == expected["first"] and reuse == expected["next_cache"], "forecast prefix drift")
            for threshold in (960, 1024, 1088):
                estimate = engine.simulate(steps, threshold=threshold)["totals"]["net"]
                require(isclose(expected["net"][str(threshold)], estimate, rel_tol=1e-9), "forecast drift")
            if delta == shift:
                out[suite] = expected
    return out


def report():
    suites, raw, design = load("tasks.json"), load("results.json"), load("design.json")
    require(raw["meters"] == ["fresh", "cached", "output"], "column order")
    data, key = raw["runs"], answers(suites)
    require(set(data) == set(suites) == {"main", "search"}, "suite list")
    prior = forecast(suites, data, design)
    metrics = {}
    for name, arms in data.items():
        want = {"base", "v2", "pilot"}
        if name == "main":
            want.add("cli")
        require(set(arms) == want, "unmatched arms")
        metrics[name] = {}
        for arm, rows in arms.items():
            tasks = suites[name]["tasks"]
            if name == "main" and arm == "pilot":
                tasks = tasks[:7]  # Budget check stopped before sending turn eight.
            metrics[name][arm] = sum_rows(rows, tasks, arm, key)
    totals = {k: sum(r[k] for arms in metrics.values() for r in arms.values())
              for k in ("turns", "calls", "tools", "fresh", "cached", "output", "net", "gross")}
    require(totals["net"] <= 30000 and totals["gross"] <= 500000 and totals["calls"] <= 50, "budget")
    accepted = all(arms["v2"]["passed"] == arms["v2"]["turns"] and arms["v2"]["net"] < arms["base"]["net"]
                   for arms in metrics.values()) and metrics["search"]["v2"]["next_cache"] > 0
    return dict(measured=metrics, forecast=prior, total=totals, accepted=accepted)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    summary = report()
    if args.json:
        print(json.dumps(summary, indent=2))
    else:
        print("suite  arm    exact  calls  tools  first  later    net  cached%  gross")
        for suite, arms in summary["measured"].items():
            for arm, m in arms.items():
                print(f"{suite:6} {arm:5} {m['passed']:2}/{m['turns']:<2} {m['calls']:6} {m['tools']:6}"
                      f" {m['first']:6} {m['later']:6} {m['net']:6} {m['hit_pct']:7.2f} {m['gross']:7}")
            print(f"  HW2 v2 estimate at 1024 = {summary['forecast'][suite]['net']['1024']:.1f}")
        print("All runs", summary["total"])
        print("Accepted", summary["accepted"])
