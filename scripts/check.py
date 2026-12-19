"""실측표 및 시간 순서 검산. 표준 Python 3.10+만 사용한다."""
from collections import Counter
import csv
from itertools import combinations
from pathlib import Path
from statistics import median, mean

DATA = Path(__file__).resolve().parent.parent / "data"


def read(name):
    with (DATA / (name + ".csv")).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def total(rows, key):
    return sum(int(r[key]) for r in rows)


def net(rows):
    return total(rows, "fresh") + total(rows, "output")


def require(ok, label):
    if not ok:
        raise ValueError(label)


def shortlist(actual, guess, k=3):
    best = min(actual.values())
    choices = sorted(actual, key=lambda a: (guess[a], a))[:k]
    regret = min(actual[a] for a in choices) - best
    return ",".join(choices), regret


def audit():
    logs = read("long-blocks")
    short = read("observations")
    forecasts = read("forecasts")
    require(Counter(r["arm"] for r in logs) == Counter({k: 10 for k in
        "pi cli tiny path tools book agency both lazy hand".split()}), "long conditions")
    require(total(logs, "metered") == 999 and total(logs, "calls") == 1317, "metering")
    require(net(logs) == 148396 and total(logs, "cache") + net(logs) == 9892013, "long totals")
    require(total(short, "n") == 564 and total(short, "calls") == 730, "short coverage")
    require(net(short) == 260814 and net(short) + total(short, "cache") == 1907021, "short totals")
    require(total(short, "ok") == 533 and total(short, "values") == 545, "scores")
    for suites, arms in [(["Y", "Z"], ["pi", "routed"]), (["P", "R"], ["routed", "proof"]),
                         (["T"], ["cli", "routed"]), (["G"], ["pi", "review5", "visual"]),
                         (["J"], ["pi", "rows"])]:
        for a in arms:
            rr = [q for q in short if q["suite"] in suites and q["arm"] == a]
            require(len(rr) == len(suites), (suites, a))
            after = net(rr) - total(rr, "first_fresh") - total(rr, "first_output")
            print("".join(suites), a, f"{total(rr,'ok')}/{total(rr,'n')}", net(rr),
                  "after first call", after, "gross", net(rr) + total(rr, "cache"))
    # Split on time, never on individual calls from a turn.
    models = list(forecasts[0])[3:]
    def err(m, rs):
        return [abs(float(r[m]) - int(r["observed"])) / int(r["observed"]) for r in rs]
    dev = [r for r in forecasts if int(r["cut"]) in (40, 60)]
    def key(m):
        e = err(m, dev)
        return (median(e), max(e), sum(abs(float(r[m]) - int(r["observed"])) for r in dev), m)
    model = min(models, key=key)
    require(model == "median" and len(dev) == 18 and len(forecasts) == 27, "selection")
    print("Development selected", model)
    for cut in [40, 60, 80]:
        rows = [r for r in forecasts if int(r["cut"]) == cut]
        actual = {r["arm"]: int(r["observed"]) for r in rows}
        pred = {r["arm"]: float(r[model]) for r in rows}
        recent = {}
        for arm in actual:
            blocks = sorted([r for r in logs if r["arm"] == arm], key=lambda r: int(r["start"]))
            i = cut // 10
            require([int(r["stop"]) for r in blocks] == list(range(10, 101, 10)), arm)
            require(all(int(r["metered"]) == 10 for r in blocks), arm)
            require(actual[arm] == net(blocks[i:i+2]), (cut, arm, "observed"))
            require(pred[arm] == median(net([r]) for r in blocks[1:i])*2, (cut, arm, "forecast"))
            recent[arm] = net(blocks[i-2:i])
        e = err(model, rows)
        rev = sum((actual[a]-actual[b])*(pred[a]-pred[b]) < 0 for a,b in combinations(actual,2))
        print("Next 20 T", cut, "median APE %.2f%% max %.2f%%" % (100*median(e),100*max(e)),
              "strict rank reversals",rev,"of",len(list(combinations(actual,2))))
        for mode in ("all", "pi7"):
            eligible = {k:v for k,v in actual.items() if mode=='all' or k not in ('cli','lazy')}
            best = min(eligible.values())
            outcomes = [min(eligible[k] for k in subset)-best for subset in combinations(eligible,3)]
            print(mode, "best", [k for k,v in eligible.items() if v==best], "median", shortlist(eligible,pred),
                  "recent", shortlist(eligible,recent), "random hit %.2f%% mean regret %.2f" %
                  (100*outcomes.count(0)/len(outcomes),mean(outcomes)))
    print("OK")


if __name__ == "__main__":
    audit()
