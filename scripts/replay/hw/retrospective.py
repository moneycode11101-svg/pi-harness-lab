"""Stage 0. Read only the archived numeric ledgers and write aggregate JSON.

Run from the study directory with
    python3 -I -B scripts/replay/hw/retrospective.py --section selection

The archive has labels, not reconstructable edits. Nothing produced here is a
training transition, a prospective result, or authorization to run a model.
"""
import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from itertools import combinations, product
from pathlib import Path
from statistics import fmean

HERE = Path(__file__).resolve().parent.parent
DATA = HERE.parents[1] / "data"
ORDER = "bbh files A B Q D V Y Z T G J P R".split()  # CSV order, no timestamps
FAMILIES = (("bbh",), ("files",), ("A", "B"), ("Q",),
            ("D", "V", "Y", "Z", "T"), ("G", "J"), ("P", "R"))
# The source labels do not establish that e.g. fieldbase5 and base5 are equal.
GRIDS = {
    "standard": (("bbh", "files"), ("base", "execution", "context", "combined"), (2, 5, 11)),
    "field": (("A", "B", "Q"), ("fieldbase", "fieldcombined"), (3, 5, 6)),
}
ANCHOR = {"bbh": "base5", "files": "base5", "A": "fieldbase5",
          "B": "fieldbase5", "Q": "fieldbase5", "P": "routed", "R": "routed",
          "T": "routed", **dict.fromkeys(("D", "V", "Y", "Z", "G", "J"), "pi")}
METRICS = ("n", "ok", "values", "calls", "tools", "fresh", "cache", "output",
           "first_fresh", "first_output")
DELTA = ("ok", "values", "calls", "tools", "fresh", "output", "first", "tail",
         "net", "tail_read", "tail_zero")


def require(condition, why):
    if not condition:
        raise ValueError(why)


def unique_dict(pairs):
    result = {}
    for k, v in pairs:
        require(k not in result, f"duplicate key {k}")
        result[k] = v
    return result


def read_numeric():
    return json.loads((HERE / "numeric.json").read_bytes(), object_pairs_hook=unique_dict)


def summary(rows, allow_missing=False):
    events = []
    for r in rows:
        require(all(type(r[k]) is int and r[k] >= 0 for k in ("strict", "value", "tools"))
                and r["strict"] <= r["value"] <= 1, "bad grade or tool count")
        require(r["events"] or allow_missing, "unmetered short turn")
        for e in r["events"]:
            require(len(e) == 3 and all(type(v) is int and v >= 0 for v in e), "bad meter")
            events.append(e)
    require(events, "empty session")
    f, c, o = map(sum, zip(*events))
    first_f, first_c, first_o = events[0]
    return dict(n=len(rows), ok=sum(r["strict"] for r in rows),
                values=sum(r["value"] for r in rows), calls=len(events),
                tools=sum(r["tools"] for r in rows), fresh=f, cache=c,
                output=o, first_fresh=first_f, first_output=first_o, first_read=first_c,
                first=first_f + first_o, net=f + o, tail=f + o - first_f - first_o,
                tail_read=c - first_c, tail_zero=sum(x[1] == 0 for x in events[1:]),
                write=None, hit_fraction=c / (f + c) if f + c else None,
                metered=sum(bool(r["events"]) for r in rows),
                renewed=sum(r.get("resume", 0) for r in rows))


def check_csv(short, long, directory=DATA):
    # P7 belongs to the same two P sessions. Its first event is not a cold start.
    with (directory / "observations.csv").open(encoding="utf-8", newline="") as src:
        records = list(csv.DictReader(src))
    parts = {}
    for suite, group in short.items():
        for arm, rows in group.items():
            if suite == "P":
                parts["P", arm] = rows[:6]
                parts["P7", arm] = rows[6:]
            else:
                parts[suite, arm] = rows
    for row in records:
        key = row["suite"], row["arm"]
        require(key in parts, f"duplicate or unknown short cell {key}")
        got = summary(parts.pop(key))
        for k in METRICS:
            require(got[k] == int(row[k]), f"short CSV mismatch {key} {k}")
    require(not parts, f"missing short cells {list(parts)}")

    with (directory / "long-blocks.csv").open(encoding="utf-8", newline="") as src:
        blocks = list(csv.DictReader(src))
    pending = {(arm, j + 1, j + 10): group["rows"][j:j + 10]
               for arm, group in long.items() for j in range(0, len(group["rows"]), 10)}
    for row in blocks:
        key = row["arm"], int(row["start"]), int(row["stop"])
        require(key in pending, f"duplicate or unknown long block {key}")
        rows = pending.pop(key)
        require(len(rows) == 10, "incomplete long block")
        got = summary(rows, allow_missing=True)
        for k in ("metered", "renewed", "ok", "values", "calls", "tools", "fresh", "cache", "output"):
            require(got[k] == int(row[k]), f"long CSV mismatch {key} {k}")
    require(not pending, f"missing long blocks {list(pending)}")
    return dict(short_csv_rows=len(records), p7_continuations=2, long_csv_blocks=len(blocks),
                matched=True, not_checked=["total_ms", "cache_write", "raw_answers"])


def families(short):
    """Merge known task families transitively across shared source IDs."""
    require(set(short) == set(ORDER), "unexpected suite inventory")
    ids = {}
    for s, group in short.items():
        orders = {tuple(r["kind"] for r in rows) for rows in group.values()}
        require(len(orders) == 1, f"item order mismatch {s}")
        seq = orders.pop()
        require(seq and len(set(seq)) == len(seq), f"empty or repeated items in {s}")
        ids[s] = set(seq)
    buckets = [set(g) for g in FAMILIES]
    overlaps = []
    for s, t in combinations(ORDER, 2):
        count = len(ids[s] & ids[t])
        if count:
            overlaps.append(dict(suites=[s, t], shared=count))
            a, b = [next(g for g in buckets if u in g) for u in (s, t)]
            if a is not b:
                a.update(b)
                buckets.remove(b)
    membership = {s: "+".join(u for u in ORDER if u in g) for g in buckets for s in g}
    freq = Counter(i for group in ids.values() for i in group)
    return membership, dict(slots=sum(freq.values()), distinct=len(freq),
                            reused=sum(n > 1 for n in freq.values()),
                            frequencies={str(n): v for n, v in sorted(Counter(freq.values()).items())},
                            overlap=overlaps)


def grid(s):
    for suites, prompts, tools in GRIDS.values():
        if s in suites:
            return {p + str(t): (p, t) for p, t in product(prompts, tools)}
    return {}


def pair_class(s, a, b):
    if "cli" in (a, b):
        return "external"
    axes = grid(s)
    if not {a, b} <= axes.keys():
        return "untyped"
    (pa, ta), (pb, tb) = axes[a], axes[b]
    return "tool_count" if pa == pb else "prompt_label" if ta == tb else "both"


def contrast(group, a, b):
    x, y = group[a], group[b]
    d = {k: y[k] - x[k] for k in DELTA}
    require(d["first"] + d["tail"] == d["net"], "first and tail disagree")
    return d


def short_stats(short):
    return {s: {a: summary(rows) for a, rows in short[s].items()} for s in ORDER}


def totals(records):
    result = {k: sum(r[k] for r in records) for k in
              ("n", "metered", "ok", "values", "calls", "tools", "fresh", "cache", "output", "net")}
    result["gross"] = result["net"] + result["cache"]
    result["sessions"] = len(records)
    return result


def cells(data, stats, membership, ids):
    short, long = data["short"], data["long"]
    checks = check_csv(short, long)
    pairs, missing = [], {}
    for s, group in stats.items():
        if grid(s):
            missing[s] = sorted(grid(s).keys() - group.keys())
        for a, b in combinations(group, 2):
            delta = contrast(group, a, b)
            rows = list(zip(short[s][a], short[s][b]))
            regressed = sum(x["strict"] > y["strict"] for x, y in rows)
            improved = sum(x["strict"] < y["strict"] for x, y in rows)
            require(improved - regressed == delta["ok"], "unpaired grades")
            pairs.append(dict(suite=s, start=a, end=b, kind=pair_class(s, a, b),
                              strict_gains=improved, strict_regressions=regressed, delta=delta))
    counts = Counter(p["kind"] for p in pairs)
    long_stats = {k: summary(g["rows"], allow_missing=True) for k, g in long.items()}
    gaps = [{"arm": a, "turn": i} for a, g in long.items()
            for i, r in enumerate(g["rows"], 1) if not r["events"]]
    short_total = totals([x for group in stats.values() for x in group.values()])
    long_total = totals(list(long_stats.values()))
    for actual, expected in ((short_total, (65, 564, 730, 533, 545, 260814, 1907021)),
                             (long_total, (10, 1000, 1317, 148396, 9892013))):
        fields = ["sessions", "n", "calls"]
        if actual is short_total:
            fields += ["ok", "values"]
        fields += ["net", "gross"]
        require(tuple(actual[k] for k in fields) == expected, "published totals disagree")
    return dict(audit=checks, suites=len(stats), short=short_total, long_lower_bound=long_total,
                unmetered_long=gaps, items=ids, family=membership,
                missing_grid_cells=missing, duplicate_session_keys=0,
                short_pairs=len(pairs), pi_pairs=len(pairs) - counts["external"],
                one_label_axis=counts["tool_count"] + counts["prompt_label"],
                pair_kinds=dict(counts), known_precise_edits=0,
                unobserved=["exact prompt", "tool visibility and order", "permission equivalence",
                            "work snapshot", "per-call cache write", "required evidence correctness"],
                short_cells=stats, long_cells=long_stats, pairs=pairs)


def evidence_ok(expected, delivered):
    """Closed request for canonical rows. Unknown, partial or extra rows fail."""
    return (bool(expected) and len(set(expected)) == len(expected)
            and len(delivered) == len(expected) and set(delivered) == set(expected))


def compression_checks(refs):
    """Synthetic cuts against actual source positions. No tokenization assumptions."""
    require(len(refs) == 100, "wrong reference schedule length")
    cards = {i for i, row in enumerate(refs, 1) if row["card"]}
    # A synthetic fixed-width wire record includes the scope, key and version.
    def record(i):
        return f"acct0/tab0/job0/{i:03d}/v1".encode("ascii")

    cases = Counter()
    for turn, row in enumerate(refs, 1):
        required = set(row["sources"] + row["reopen"])
        require(all(0 < i < turn and i in cards for i in required), "bad source")
        for cut in range(10, turn, 10):
            old = sorted(i for i in required if i <= cut)
            if not old:
                continue
            archive = {i: record(i) for i in cards if i <= cut}
            expected = [record(i) for i in old]
            delivered = [archive[i] for i in old]
            require(evidence_ok(expected, delivered), "correct delivery blocked")
            cases["correct"] += 1
            # Losing an archived card must never be offset by a lower bill.
            del archive[old[0]]
            lost = [archive[i] for i in old if i in archive]
            other = next(i for i in sorted(archive) if i not in required)
            for key, mutation in (
                ("compression_loss", lost),
                ("wrong_key", [archive[other], *lost]),
                ("wrong_version", [delivered[0][:-1] + b"2", *lost]),
                ("duplicate", [*delivered, delivered[0]]),
                *((k.decode(), [delivered[0].replace(k + b"0", k + b"1"), *lost])
                  for k in (b"acct", b"tab", b"job")),
            ):
                if key not in ("compression_loss", "duplicate"):
                    require(sum(map(len, mutation)) == sum(map(len, delivered)), "wire length changed")
                    cases["same_bytes_rejected"] += 1
                require(not evidence_ok(expected, mutation), f"bad evidence accepted {key}")
                cases[key] += 1
    require(cases["correct"] > 0, "empty evidence audit")
    return dict(basis="numeric.refs source and reopen positions, synthetic fixed-width bytes",
                cuts="10..90 before each dependent turn, reused references", **cases)


def actual_order(group, arms, metric="ok"):
    return sorted(arms, key=lambda a: (-group[a][metric], -group[a]["values"], group[a]["net"]))


def counterexamples(data, stats):
    b, f = stats["bbh"], stats["files"]
    reversal = {s: contrast(stats[s], "base5", "base2") for s in ("bbh", "files")}
    require([(d["first"], d["tail"], d["net"], d["tail_zero"]) for d in reversal.values()]
            == [(-373, 958, 585, 1), (-373, 3997, 3624, 4)], "reversal changed")
    panel = ("base5", "base2", "context5", "context2")
    grades = {a: {k: f[a][k] for k in ("ok", "values", "net", "tools")} for a in panel}
    require([g["ok"] for g in grades.values()] == [6, 10, 10, 6]
            and all(g["values"] == 10 for g in grades.values()), "format reversal changed")
    winner = {k: actual_order(f, f, k)[0] for k in ("ok", "values")}
    interactions = {}
    for s in ("bbh", "files"):
        d2, d5 = [contrast(stats[s], f"execution{t}", f"combined{t}")["net"] for t in (2, 5)]
        interactions[s] = dict(two=d2, five=d5, difference=d5 - d2)
    pool = sorted(b.keys() & f.keys())
    perfect = [a for a in pool if all(g[a]["ok"] == g[a]["n"] for g in (b, f))]
    fixed = min(perfect, key=lambda a: b[a]["net"] + f[a]["net"])
    oracle = [min(perfect, key=lambda a: g[a]["net"]) for g in (b, f)]
    fixed_net = b[fixed]["net"] + f[fixed]["net"]
    oracle_net = b[oracle[0]]["net"] + f[oracle[1]]["net"]
    require((len(pool), len(perfect), fixed_net, oracle_net) == (13, 10, 5711, 5348),
            "post-hoc ceiling changed")
    return dict(first_vs_tail=reversal, files_panel=grades, files_winner_by_grade=winner,
                value_only_hits=sum(r["values"] - r["ok"] for r in f.values()),
                execution_to_combined=interactions,
                posthoc_only=dict(common=len(pool), perfect=len(perfect), fixed=fixed,
                                  fixed_net=fixed_net, oracle=oracle, oracle_net=oracle_net,
                                  upper_bound=fixed_net - oracle_net),
                evidence=compression_checks(data["refs"]))


def behavior(cell):
    # The only held-out parent measurements available to the estimator.
    return cell["tools"] / cell["n"], cell["tail_zero"] / max(1, cell["calls"] - 1)


def predict(history, arms, turns, parent_behavior=None):
    """Anonymous donor cells. The held-out suite, child cells and IDs are absent."""
    anchor = arms[0]
    weights = []
    for group, mass in history:
        distance = 0
        if parent_behavior is not None:
            distance = sum(abs(a - b) for a, b in zip(parent_behavior, behavior(group[anchor])))
        weights.append(mass / (1 + distance))
    weights = [w / sum(weights) for w in weights]
    forecasts = {}
    for a in arms:
        values = [g[a] for g, _ in history]
        def mean(k, scale=True):
            return sum(w * r[k] * (turns / r["n"] if scale else 1) for w, r in zip(weights, values))
        first = mean("first", False)
        forecast = {k: mean(k) for k in ("ok", "values", "calls", "tools", "tail", "tail_zero", "tail_read")}
        forecast.update(first=first, net=first + forecast["tail"])
        forecasts[a] = forecast
    return dict(order=actual_order(forecasts, arms), weights=weights, forecasts=forecasts)


def axis_votes(history, arms, axes):
    """A proxy for an old per-setting win table, pooling the unchanged axis."""
    anchor = axes[arms[0]]
    votes = {arms[0]: 0.0}
    for arm in arms[1:]:
        dest = axes[arm]
        i, = [j for j in (0, 1) if anchor[j] != dest[j]]
        scores = []
        for group, mass in history:
            wins = []
            for a, b in product(group, repeat=2):
                if (a in axes and b in axes and axes[a][i] == anchor[i]
                        and axes[b][i] == dest[i] and axes[a][1 - i] == axes[b][1 - i]):
                    x, y = [(-r["ok"], -r["values"], r["net"]) for r in (group[a], group[b])]
                    wins.append((y < x) - (y > x))
            scores.append((mass, fmean(wins)))
        votes[arm] = sum(m * v for m, v in scores) / sum(m for m, v in scores)
    return dict(order=sorted(arms, key=lambda a: -votes[a]), signed_win=votes)


def freeze_panel(s, stats, membership, prefix=False, single_axis=False):
    """Construct a common panel from availability only, before opening held-out scores."""
    anchor = ANCHOR[s]
    candidates = [a for a in stats[s] if a != "cli" and a != anchor]
    if single_axis:
        candidates = [a for a in candidates if pair_class(s, anchor, a) in ("tool_count", "prompt_label")]
    history = ORDER[:ORDER.index(s)] if prefix else ORDER
    sources = [t for t in history if membership[s] != membership[t] and anchor in stats[t]
               and any(a in stats[t] for a in candidates)]
    # A common donor set also prevents different candidates from seeing different histories.
    common = [a for a in candidates if sources and all(a in stats[t] for t in sources)]
    base = dict(suite=s, held_out=membership[s], source_suites=sources,
                source_families=len({membership[t] for t in sources}),
                anchor=anchor, unpaired=[a for a in candidates if a not in common])
    if not common:
        return dict(**base, pool=[], abstain=["no cross-family matched alternatives"])
    arms = [anchor, *common]
    mass = Counter(membership[t] for t in sources)
    train = [(stats[t], 1 / mass[membership[t]]) for t in sources]
    parent = stats[s][anchor]
    signals = behavior(parent)
    methods = {
        "fixed": dict(order=[anchor]),
        "last_cost": dict(order=sorted(arms, key=lambda a: train[-1][0][a]["net"])),
        "uniform": dict(probability=1 / len(arms)),
        "settings": predict(train, arms, parent["n"]),
        "parent_behavior": predict(train, arms, parent["n"], signals),
    }
    if single_axis:
        methods["axis_votes"] = axis_votes(train, arms, grid(s))
    reasons = []
    if len(mass) < 2:
        reasons.append("fewer than two donor families")
    for i, key in enumerate(("tools per turn", "zero-read share after first call")):
        distances = [behavior(g[anchor])[i] for g, _ in train]
        if not min(distances) <= signals[i] <= max(distances):
            reasons.append(f"out of range: {key}")
    plan = dict(**base, pool=arms, turns=parent["n"], parent_behavior=signals,
                abstain=reasons, methods=methods)
    payload = json.dumps(plan, separators=(",", ":"), sort_keys=True, allow_nan=False)
    return dict(**plan, plan_sha256=hashlib.sha256(payload.encode()).hexdigest())


def rank_correlation(predicted, measured):
    """Spearman rho on ranks after the deterministic proposal-order tiebreak."""
    n = len(predicted)
    return 1 - 6 * sum((i - measured.index(a)) ** 2 for i, a in enumerate(predicted)) / (n * (n*n - 1))


def evaluate(plan, observed):
    arms = plan["pool"]
    ranked = actual_order(observed, arms)
    best = observed[ranked[0]]
    def quality(a):
        return observed[a]["ok"], observed[a]["values"]
    def exact(a):
        return quality(a) == quality(ranked[0]) and observed[a]["net"] == best["net"]
    results = {}
    for name, p in plan["methods"].items():
        # Integrate the random top choice exactly. No random seeds are pseudo-replicates.
        choices = arms if name == "uniform" else p["order"][:1]
        equal = [a for a in choices if quality(a) == quality(ranked[0])]
        rho = None
        if name not in ("fixed", "uniform"):
            require(sorted(p["order"]) == sorted(arms), "different comparison pools")
            rho = rank_correlation(p["order"], ranked)
        r = dict(pick=None if name == "uniform" else choices[0],
                 hit=fmean(exact(a) for a in choices), rho=rho,
                 strict_gap=fmean((best["ok"] - observed[a]["ok"]) / best["n"] for a in choices),
                 same_quality=len(equal) / len(choices),
                 extra_if_equal=fmean(observed[a]["net"] - best["net"] for a in equal) if equal else None,
                 net=fmean(observed[a]["net"] for a in choices),
                 tail_zero=fmean(observed[a]["tail_zero"] for a in choices))
        if "forecasts" in p:
            r["mae"] = {k: fmean(abs(p["forecasts"][a][k] - observed[a][k]) for a in arms[1:])
                        for k in ("ok", "values", "calls", "tools", "first", "tail", "net", "tail_zero", "tail_read")}
        results[name] = r
    return dict(actual_order=ranked, actual_best=[a for a in ranked if exact(a)], results=results)


def aggregate(rows):
    """Each held-out family gets the same mass. Conditional regret excludes lower quality."""
    if not rows:
        return {}
    sizes = Counter(x["held_out"] for x in rows)
    weights = [1 / (len(sizes) * sizes[x["held_out"]]) for x in rows]
    out = {}
    for method in rows[0]["evaluation"]["results"]:
        scores = [x["evaluation"]["results"][method] for x in rows]
        macro = {}
        for k in ("hit", "strict_gap", "same_quality", "rho"):
            macro[k] = (sum(w * r[k] for w, r in zip(weights, scores))
                        if all(r[k] is not None for r in scores) else None)
        macro["extra_if_equal"] = (sum(w * r["same_quality"] * (r["extra_if_equal"] or 0)
                                       for w, r in zip(weights, scores)) / macro["same_quality"]
                                   if macro["same_quality"] else None)
        out[method] = macro
    return out


def study(stats, membership, prefix=False, single_axis=False):
    plans = [freeze_panel(s, stats, membership, prefix, single_axis) for s in ORDER]
    active = [p for p in plans if p["pool"]]
    # Predictions for every fold are materialized before evaluating any fold.
    for p in active:
        p["evaluation"] = evaluate(p, stats[p["suite"]])
    n_groups = len({p["held_out"] for p in active})
    macro = aggregate(active)
    # Hit and quality share one denominator. Quality-conditional regret has its own
    # denominator for each method, fractional for expected uniform choices.
    denominators = dict(hit_and_same_quality_families=n_groups,
                        extra_if_equal_family_mass={k: v["same_quality"] * n_groups
                                                    for k, v in macro.items()})
    support = Counter(p["source_families"] for p in active)
    return dict(folds=plans, scored_suites=len(active), no_pool=len(plans) - len(active),
                scored_families=n_groups, denominators=denominators,
                source_families_to_scored_suites={str(k): v for k, v in support.items()},
                abstained_scored=sum(bool(p["abstain"]) for p in active),
                behavior_rank_changes=sum(p["methods"]["settings"]["order"] !=
                                          p["methods"]["parent_behavior"]["order"] for p in active),
                macro_if_forced=macro)


def selection(stats, membership):
    return dict(
        design={
            "split": "Whole families plus transitive shared item links. No item IDs in features.",
            "prefix": "Ledger order only, no timestamps. Prefix excludes later rows and held-out family.",
            "pool": "Same anchor and exact labels across all eligible donors. CLI excluded.",
            "ranking": "Strict, then value, then lower fresh+output. Proposal order breaks ties, anchor first.",
            "fixed": "Keep the designated observed parent, not hindsight-optimal fixed context5.",
            "last_cost": "Lowest raw session cost in the last eligible ledger suite.",
            "uniform": "Exact expectation of a uniform choice on the same panel. No rank forecast.",
            "settings": "Donor family means by arm. First cost plus tail per turn times scheduled turns.",
            "parent_behavior": "Same estimator weighted by 1/(1+L1 distance) on parent tools/turn and tail zero-read share.",
            "axis_votes": "Single-axis proxy only. Pool wins minus losses across other settings.",
            "uncertainty": "Abstain below two donor families or outside parent support. Forced picks are diagnostic.",
            "metrics": "Equal family mass. Strict gap is a fraction. Token regret conditional on equal strict and value counts.",
            "support": "Only one independent donor family for every scored fold in this archive. Multiple suites from one family are dependent.",
            "limits": "Already reviewed suites. Other semantic overlaps unknown. No evidence of safe adoption or causal effects.",
        },
        prefix=study(stats, membership, prefix=True),
        leave_family_out=study(stats, membership),
        single_axis=study(stats, membership, single_axis=True),
    )


def run(section="all"):
    data = read_numeric()
    membership, ids = families(data["short"])
    stats = short_stats(data["short"])
    # Fail closed on reconciliation or safety failures even when requesting only ranks.
    result = dict(cells=cells(data, stats, membership, ids), counterexamples=counterexamples(data, stats))
    if section in ("selection", "all"):
        result["selection"] = selection(stats, membership)
    return dict(schema="hw.retrospective.v1", scope="retrospective-only", new_model_calls=0,
                exact_edit_training_rows=0, **(result if section == "all" else {section: result[section]}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--section", choices=("all", "cells", "counterexamples", "selection"), default="all")
    parser.add_argument("--output", type=Path, help="New relative file. Defaults to stdout.")
    args = parser.parse_args()
    result = json.dumps(run(args.section), ensure_ascii=False, sort_keys=True, allow_nan=False, indent=2)
    if args.output:
        if args.output.is_absolute() or ".." in args.output.parts:
            parser.error("use a relative path within the working directory")
        with args.output.open("x", encoding="utf-8") as dst:
            dst.write(result + "\n")
    else:
        print(result)


if __name__ == "__main__":
    main()
