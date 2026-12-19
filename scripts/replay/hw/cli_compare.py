"""Exact 100-turn CLI/Pi ledgers, then paired common-compressor projections.

The CLI counterfactual uses the same accounting simulator as Pi. It is not the
CLI product's compression policy. Long-run model outputs, tools and requests
come from replayed numeric templates. Their prospective quality is unknown.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
from statistics import median
import time

if __package__:
    from . import robust as r
else:
    import robust as r

h = r.h
LOCK = "a7e5f83efd69f00cddcfc04d5c3b82215e1d2d0480ec51178a2acc725990bff7"
DEFAULT_LOCK = Path(__file__).resolve().parent / "results" / "t4" / "robust.lock.json"
COLUMNS = ("fresh", "read", "output", "calls", "tools", "folds", "failed_blocks",
           "missing", "peak", "end", "summary_tokens", "cold", "input", "net",
           "total", "raw20_missing_blocks", "first_fold_turn", "over")
LABELS = ("cli", "pi", "router", "fixed188", "raw0")
MILLION = 1_000_000


def load_lock(path=DEFAULT_LOCK):
    if hashlib.sha256(path.read_bytes()).hexdigest() != LOCK:
        raise ValueError("required prior decision file changed")
    config = json.loads(path.read_bytes())
    for name, key in config["inputs"].items():
        path = h.ROOT / name
        if name in ("inner.py", "robust.py"):
            path = Path(__file__).resolve().parent / name
        if hashlib.sha256(path.read_bytes()).hexdigest() != key:
            raise ValueError("prior replay source changed")
    routes = config["routes"]
    for group in routes:
        expected = (188000, 2) if group == "2-restart" else r.BASE
        if r.route(routes, group)["router_asymmetric"] != expected:
            raise ValueError("unexpected locked rule")
    return routes


def original(data, gpu):
    """Reconcile the source ledger request by request with the native-order replay."""
    env = h.Replay(data, [h.scenario.exact(data)], gpu)
    rows = env.run([(arm,) + h.BASE[1:] for arm in (0, 7)])
    result = {}
    for name, observed in zip(("pi", "cli"), rows):
        raw = data["long"][name]["rows"]
        events = [event for row in raw for event in row["events"]]
        if len(raw) != 100 or any(not row["events"] for row in raw):
            raise ValueError("missing metering")
        f, read, out = map(sum, zip(*events))
        peak = max(x + y for x, y, _ in events)
        tools = sum(row["tools"] for row in raw)
        expected = [f, read, out, len(events), tools, 0, 0, 0, peak, sum(events[-1][:2]),
                    0, sum(e[1] == 0 for e in events)]
        if observed[0] != expected:
            raise AssertionError("original trace diverged")
        result[name] = dict(turns=len(raw), strict=sum(row["strict"] for row in raw),
            value=sum(row["value"] for row in raw), calls=len(events), tools=tools, peak=peak,
            fresh=f, read=read, output=out, input=f+read, net=f+out, total=f+read+out,
            first=dict(fresh=events[0][0], read=events[0][1], output=events[0][2],
                       net=events[0][0]+events[0][2]),
            later_net=f+out-events[0][0]-events[0][2], cold=expected[11], write=None)
    return dict(rows=result, replay=env.stats(),
                pi_minus_cli_net=result["pi"]["net"] - result["cli"]["net"],
                pi_vs_cli_ppm=r.ratio(result["pi"]["net"], result["cli"]["net"]))


def growth_table(data, arm):
    """Independent block lengths from the last metered request in each block."""
    rows = data["long"][h.scenario.ARMS[arm]]["rows"]
    starts = [sum(rows[10*j+9]["events"][-1][:2]) for j in range(10)]
    delta = [0] + [b-a for a, b in zip(starts, starts[1:])]
    return sum(rows[0]["events"][0][:2]), starts[0], delta


def audit(table, policy, tape, row):
    """Count boundaries missing either of the last two complete raw blocks."""
    _, threshold, recent, pinned, *fields = policy
    if pinned or tuple(fields[:-1]) != (h.ALL,)*4:
        raise ValueError("requires all four summaries")
    head, initial, delta = table
    ctx = peak = initial
    previous = old = folds = memo = missing = 0
    first_fold = None
    for j, source in enumerate(tape["seq"][1:], 1):
        if j > recent and ctx >= threshold:
            old = j - recent
            size = (4 * old * fields[-1] + 39)//40
            ctx = head + size + previous
            memo += size
            folds += 1
            if first_fold is None:
                first_fold = j*10+1
        missing += int(j >= 2 and old > j-2)
        growth = delta[source] * tape["scale"]
        previous += growth
        if j > recent:
            previous -= delta[tape["seq"][j-recent]] * tape["scale"]
        ctx += growth
        peak = max(peak, ctx)
    if [folds, peak, ctx, memo] != [row[5], row[8], row[9], row[10]]:
        raise AssertionError("independent context accounting diverged")
    if recent >= 2 and missing:
        raise AssertionError("raw-context contract violated")
    return [*row, row[0]+row[1], row[0]+row[2], sum(row[:3]), missing, first_fold,
            int(peak > h.CAP)]


def paired(rows, reference, ids):
    costs = [row[13] for row in rows]
    base = [row[13] for row in reference]
    ratios = [r.ratio(a, b) for a, b in zip(costs, base)]
    delta = [a-b for a, b in zip(costs, base)]
    worse = max(range(len(rows)), key=lambda i: ratios[i])
    return dict(median_ppm=median(ratios), aggregate_ppm=r.ratio(sum(costs), sum(base)),
                worst_ppm=ratios[worse], worst_id=ids[worse], max_extra=max(0, max(delta)),
                net_delta=sum(delta), positive_extra=sum(max(0, x) for x in delta),
                wins=sum(x < 0 for x in delta), ties=delta.count(0),
                losses=sum(x > 0 for x in delta), delta=delta, ratios_ppm=ratios)


def report(rows, refs, ids, label):
    sums = [sum(row[k] for row in rows) for k in range(16)]
    late = [row[16] for row in rows if row[16] is not None]
    if any(row[6] or row[7] or row[17] for row in rows):
        raise AssertionError("summary evidence or cap failure")
    return dict(fresh=sums[0], read=sums[1], output=sums[2], input=sums[12],
                net=sums[13], total=sums[14], median_net=median(row[13] for row in rows),
                tools=sums[4], calls=sums[3], folds=sums[5], cold=sums[11], peak=max(x[8] for x in rows),
                first_fold_median=median(late) if late else None,
                missing=sums[7], failed_blocks=sums[6], over=sum(x[17] for x in rows),
                raw20_missing_blocks=sums[15], raw20_missing_paths=sum(x[15] > 0 for x in rows),
                raw20_contract=label != "raw0", eligible=label not in ("cli", "raw0"),
                vs_cli=paired(rows, refs["cli"], ids), vs_pi=paired(rows, refs["pi"], ids),
                rows=rows)


def replay(data, routes, part, blocks, gpu):
    env, _, groups, meta = r.prepare(data, part, blocks, gpu)
    tapes = r.schedule(data, part, blocks)
    if meta["tape"] != h.digest(tapes):
        raise AssertionError("mismatched validation tapes")
    chosen = [r.route(routes, group)["router_asymmetric"] for group in groups]
    assignments = h.digest(chosen)
    ids = list(range(64, 64+r.N))
    schedules = [dict(id=i, seed=f"{r.SEEDS[part]+blocks}:{part}:{i}",
                      scale=w["scale"], base_ppm=w["ppm"], resets=sum(w["reset"]),
                      router_t=t, router_recent=raw)
                 for i, w, (t, raw) in zip(ids, tapes, chosen)]
    tables = {a: growth_table(data, a) for a in (0, 7)}
    prices = {}
    for price in r.PRICES:
        base = r.policy(r.BASE, price)
        candidates = dict(pi=base, cli=(7,)+base[1:], fixed188=r.policy((188000, 2), price),
                          raw0=(0, 156000, 0, *base[3:]))
        scores = env.run(list(candidates.values()))
        rows = {}
        for (label, p), values in zip(candidates.items(), scores):
            rows[label] = [audit(tables[p[0]], p, w, v) for w, v in zip(tapes, values)]
        # A router uses only already measured rows with matching prefix and action.
        rows["router"] = [rows["pi" if a == r.BASE else "fixed188"][i]
                          for i, a in enumerate(chosen)]
        prices[str(price)] = {m: report(rows[m], rows, ids, m) for m in LABELS}
    if assignments != h.digest(chosen):
        raise AssertionError("routing changed after looking at the answers")
    return dict(**meta, replay=env.stats(), prices=prices, schedules=schedules,
                assignments=assignments, selected=sum(a != r.BASE for a in chosen))


def summarize(sets):
    result = {}
    for split, horizons in sets.items():
        result[split] = {}
        for method in LABELS:
            rows = [price[method] for rec in horizons.values() for price in rec["prices"].values()]
            sums = dict(cells=len(rows), peak=max(row["peak"] for row in rows),
                        missing=sum(row["missing"] for row in rows), over=sum(row["over"] for row in rows),
                        raw20_missing_paths=sum(row["raw20_missing_paths"] for row in rows))
            for name in ("vs_cli", "vs_pi"):
                data = [row[name] for row in rows]
                sums[name] = dict(better_median_cells=sum(x["median_ppm"] < MILLION for x in data),
                    better_total_cells=sum(x["aggregate_ppm"] < MILLION for x in data),
                    median_range=[min(x["median_ppm"] for x in data), max(x["median_ppm"] for x in data)],
                    aggregate_range=[min(x["aggregate_ppm"] for x in data), max(x["aggregate_ppm"] for x in data)],
                    worst_ppm=max(x["worst_ppm"] for x in data),
                    wins=sum(x["wins"] for x in data), ties=sum(x["ties"] for x in data),
                    losses=sum(x["losses"] for x in data))
            result[split][method] = sums
    return result


def run(out, gpu=False, lock_path=DEFAULT_LOCK):
    t0 = time.perf_counter()
    if out.exists():
        raise FileExistsError(out)
    data = json.loads((h.ROOT/"numeric.json").read_bytes())
    routes = load_lock(lock_path)
    checks = h.engine.unit_checks(data, device=gpu)
    actual = original(data, gpu)
    sets = {part: {str(b): replay(data, routes, part, b, gpu) for b in r.HOLDOUT}
            for part in ("test", "drift")}
    records = [rec for hs in sets.values() for rec in hs.values()]
    metrics = [actual["replay"], *(rec[k] for rec in records for k in ("prefix_run", "replay"))]
    device = "CPU"
    if gpu:
        import cupy as cp
        device = cp.cuda.runtime.getDeviceProperties(0)["name"].decode()
    result = dict(version="cli-compare-v1", device=device, robust_lock=LOCK,
                  source=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  actual_100t=actual, virtual=dict(sets=sets, summary=summarize(sets), columns=COLUMNS,
                  worlds=r.N, quality=None, cache_write=None, model_requests=0,
                  note="Modeled compression for CLI and Pi. CLI is an external reference. "
                       "raw0 is ineligible even when all summarized references survive. "
                       "Prices use the same paired tapes. Lower than 1000000 ppm is cheaper."),
                  parity=checks, full_evals=sum(rec["replay"]["evals"] for rec in records),
                  prefix_evals=sum(rec["prefix_run"]["evals"] for rec in records),
                  actual_evals=actual["replay"]["evals"],
                  kernel_s=round(sum(x["kernel_s"] for x in metrics), 6) if gpu else None,
                  wall_s=round(time.perf_counter()-t0, 6))
    with out.open("xb") as f:
        f.write(h.encode(result))
    print(device, "locked comparison", result["full_evals"], result["wall_s"], flush=True)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", action="store_true")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--robust-lock", type=Path, default=DEFAULT_LOCK)
    args = parser.parse_args()
    run(args.out, args.gpu, args.robust_lock)
