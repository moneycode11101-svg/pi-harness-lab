"""Separate 400k context assumption. Does not assert product support.

No original search, source trace or cap is changed. A context limit is a
constraint, not a cost discount. With an unchanged trigger both 240k cases
must have exactly the same counters. CLI and Pi get the same virtual compressor.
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
THRESHOLDS = (240000, 300000, 320000, 340000, 360000, 380000)
CAPS = (272000, 400000)
PROFILES = {"pi": 0, "cli": 7}
PRICES = (371, 740)
PERIODS = (100, 400, 1000, 2000)
N = 32
M = 1_000_000
COLUMNS = ("fresh", "read", "output", "calls", "tools", "folds", "failed_blocks", "missing",
           "peak", "end", "summary_tokens", "cold", "input", "net", "total",
           "raw20_missing_blocks", "consecutive_folds", "first_fold_turn",
           "max_post_fold", "over_272k_blocks", "over_400k_blocks", "trigger_crossings")


def config(arm, trigger, price):
    if arm not in PROFILES or trigger not in THRESHOLDS or price not in PRICES:
        raise ValueError("only declared full-evidence policies")
    return (PROFILES[arm], trigger, 2, 0, h.ALL, h.ALL, h.ALL, h.ALL, price)


def safe(row, cap):
    if cap not in CAPS:
        raise ValueError("undeclared context limit")
    return not (row[6] or row[7] or row[15] or row[16]) and row[8] <= cap


def templates(data, arm):
    """Independent block-cost oracle from raw metered request lengths."""
    rows = data["long"][arm]["rows"]
    first = [e for row in rows[:10] for e in row["events"]]
    inputs = [f+c for f, c, _ in first]
    if min(inputs) < 1027:
        raise ValueError("this oracle assumes all cold transitions are explicit")
    init = (inputs[0], inputs[-1], sum(e[0] for e in first), sum(e[1] for e in first),
            sum(e[2] for e in first), len(first), sum(row["tools"] for row in rows[:10]),
            max(inputs), sum(c == 0 for _, c, _ in first))
    old = inputs[-1]
    bank = [None]
    for j in range(1, 10):
        block = rows[10*j:10*(j+1)]
        events = [e for row in block for e in row["events"]]
        offsets = [f + c - old for f, c, _ in events]
        if not all(x < y for x, y in zip([0]+offsets, offsets)):
            raise ValueError("bad source growth")
        bank.append((offsets[-1], sum(offsets), sum(e[2] for e in events),
                     len(events), sum(row["tools"] for row in block)))
        old += offsets[-1]
    return init, bank


def physical_bounds(table, price, blocks, trigger):
    init, bank = table
    growth = max(item[0] for item in bank[1:]) * 4
    memo = (max(0, blocks-3) * 4 * price + 39)//40
    recovery = init[0] + 3*growth + memo
    return dict(max_block_growth=growth, max_recovery=recovery,
                peak_bound=max(init[7] + 2*growth, recovery, trigger - 1 + growth),
                min_recovery_headroom=trigger - recovery)


def audit(table, tape, trigger, price, actual):
    """Verify all 12 native counters and locate problems at each 10-turn boundary."""
    init, bank = table
    base, ctx, fresh, initial_read, output, calls, tools, peak, cold = init
    total = fresh + initial_read
    old = last_growth = preceding_growth = memo = folds = gap = repeated = 0
    first_fold = None
    after_peak = over272 = over400 = crossings = 0
    last_fold = -10
    scale = tape["scale"]
    for j, token in enumerate(tape["seq"][1:], 1):
        reset = tape["reset"][j]
        fold = j > 2 and ctx >= trigger
        if fold:
            old = j - 2
            charge = (4 * old * price + 39) // 40
            ctx = base + last_growth + preceding_growth + charge
            memo += charge
            repeated += int(j == last_fold+1)
            last_fold = j
            folds += 1
            first_fold = first_fold or (j*10 + 1)
            reset = True
        gap += int(j >= 2 and old > j - 2)
        delta, accumulated, out, requests, invoked = bank[token]
        growth = delta * scale
        total += ctx * requests + accumulated * scale
        fresh += growth + 3*requests + (ctx - 3 if reset else 0)
        cold += int(reset)
        ctx += growth
        peak = max(peak, ctx)
        calls += requests
        tools += invoked
        output += out
        after_peak = max(after_peak, ctx) if fold else after_peak
        over272 += int(ctx > 272000)
        over400 += int(ctx > 400000)
        crossings += int(ctx >= trigger)
        preceding_growth, last_growth = last_growth, growth
    fresh += (total - fresh - initial_read) * tape["ppm"] // M
    expected = [fresh, total-fresh, output, calls, tools, folds, 0, 0, peak, ctx, memo, cold]
    if expected != actual or crossings != folds + int(ctx >= trigger):
        raise AssertionError("independent accounting or threshold mismatch")
    return [*actual, total, fresh+output, total+output, gap, repeated, first_fold,
            after_peak, over272, over400, crossings]


def paired(rows, base, changed=True):
    deltas = [x[13]-y[13] for x, y in zip(rows, base)]
    ratios = [r.ratio(x[13], y[13]) for x, y in zip(rows, base)]
    shared, asymmetric = [], []
    for x, y in zip(rows, base):
        fee, baseline = x[1]*h.SHOCK//M, y[1]*h.SHOCK//M
        shared.append(r.ratio(x[13]+fee, y[13]+baseline))
        asymmetric.append(r.ratio(x[13]+(fee if changed else 0), y[13]))
    return dict(median_ppm=median(ratios), aggregate_ppm=r.ratio(sum(x[13] for x in rows),
                sum(x[13] for x in base)), worst_ppm=max(ratios), worst_id=64+ratios.index(max(ratios)),
                wins=sum(x < 0 for x in deltas), ties=deltas.count(0), losses=sum(x > 0 for x in deltas),
                net_delta=sum(deltas), max_extra=max(0, max(deltas)), positive_extra=sum(max(0,x) for x in deltas),
                common_median_ppm=median(shared), common_worst_ppm=max(shared),
                unilateral_median_ppm=median(asymmetric), unilateral_worst_ppm=max(asymmetric))


def summarize(rows, ref, other, trigger, cap, envelope):
    counts = {COLUMNS[i]: sum(x[i] for x in rows) for i in
              (0, 1, 2, 3, 4, 5, 6, 7, 10, 11, 12, 13, 14, 15, 16, 19, 20, 21)}
    if max(row[8] for row in rows) > envelope["peak_bound"]:
        raise AssertionError("physical peak bound invalid")
    if max(row[18] for row in rows) > envelope["max_recovery"]:
        raise AssertionError("recovery bound invalid")
    first = [row[17] for row in rows if row[17] is not None]
    return dict(**counts, cap=cap, trigger=trigger, envelope=envelope,
                safe=sum(safe(row, cap) for row in rows), over=sum(row[8] > cap for row in rows),
                over_272k_paths=sum(row[8] > 272000 for row in rows),
                folded_paths=len(first), first_fold_median=median(first) if first else None,
                median_net=median(row[13] for row in rows), post_fold_peak=max(row[18] for row in rows),
                peak=max(row[8] for row in rows), median_peak=median(row[8] for row in rows),
                cache_hit_ppm=counts["read"]*M//counts["input"],
                vs_240=paired(rows, ref, trigger != 240000), vs_same_cli=paired(rows, other, rows != other))


def cohort(data, part, blocks, gpu):
    tapes = r.schedule(data, part, blocks)
    env = h.Replay(data, tapes, gpu)
    tables = {a:templates(data, a) for a in PROFILES}
    labels = [(a, t, price) for a in PROFILES for t in THRESHOLDS for price in PRICES]
    scores = env.run([config(*label) for label in labels])
    pool = {}
    for (a,t,price), values in zip(labels, scores):
        pool[a,t,price] = [audit(tables[a], w, t, price, row)
                           for w, row in zip(tapes, values)]
    cells = {}
    for price in PRICES:
        cells[str(price)] = {}
        for a in PROFILES:
            by_action, paths = {}, {}
            for trigger in THRESHOLDS:
                label = "400/" + str(trigger//1000)
                trajectories = pool[a,trigger,price]
                old_ref, cli = pool[a,240000,price], pool["cli",trigger,price]
                envelope = physical_bounds(tables[a], price, blocks, trigger)
                by_action[label] = summarize(trajectories, old_ref, cli, trigger, 400000, envelope)
                paths[str(trigger)] = trajectories
                if trigger == 240000:
                    old = summarize(trajectories, old_ref, cli, trigger, 272000, envelope)
                    by_action["272/240"] = old
                    if {**old, "cap":400000} != by_action[label]:
                        raise AssertionError("changing an unenforced cap changed costs")
            accepted = [k for k, v in by_action.items() if v["safe"] == N and v["cap"] == 400000]
            for label in accepted:
                item = by_action[label]
                item["net_rank"] = 1 + sum(by_action[k]["net"] < item["net"] for k in accepted)
                item["median_rank"] = 1 + sum(by_action[k]["vs_240"]["median_ppm"]
                                            < item["vs_240"]["median_ppm"] for k in accepted)
            for name in ("net_rank", "median_rank"):
                by_action["272/240"][name] = by_action["400/240"][name]
            cells[str(price)][a] = dict(actions=by_action, rows_by_trigger=paths)
    seeds = [dict(id=i, seed=f"{r.SEEDS[part]+blocks}:{part}:{i}", ppm=w["ppm"], scale=w["scale"],
                  resets=sum(w["reset"])) for i, w in enumerate(tapes, 64)]
    return dict(tape=h.digest(tapes), schedules=seeds, prices=cells, replay=env.stats(),
                device=env.device.gpu if gpu else "CPU")


def overview(horizons):
    result = {}
    for arm in PROFILES:
        result[arm] = {}
        for trigger in THRESHOLDS:
            label = "400/" + str(trigger//1000)
            records = [cell[arm]["actions"][label] for rec in horizons.values()
                       for cell in rec["prices"].values()]
            paired_rows = [u["vs_240"] for u in records]
            ratios = [v["median_ppm"] for v in paired_rows]
            totals = [v["aggregate_ppm"] for v in paired_rows]
            result[arm][label] = dict(cells=len(records),
                peak=max(u["peak"] for u in records), over=sum(u["over"] for u in records),
                missing=sum(u["missing"] for u in records),
                raw20_missing=sum(u["raw20_missing_blocks"] for u in records),
                repeated=sum(u["consecutive_folds"] for u in records),
                over_272k_paths=sum(u["over_272k_paths"] for u in records),
                safe=sum(u["safe"] for u in records),
                total_best_cells=sum(u["net_rank"]==1 for u in records),
                median_best_cells=sum(u["median_rank"]==1 for u in records),
                wins=sum(v["wins"] for v in paired_rows), losses=sum(v["losses"] for v in paired_rows),
                ties=sum(v["ties"] for v in paired_rows), worst_ppm=max(v["worst_ppm"] for v in paired_rows),
                common_worst_ppm=max(v["common_worst_ppm"] for v in paired_rows),
                asymmetric_worst_ppm=max(v["unilateral_worst_ppm"] for v in paired_rows),
                median_of_medians_ppm=median(ratios), median_range=[min(ratios), max(ratios)],
                total_range=[min(totals), max(totals)],
                cheaper_total_cells=sum(x < M for x in totals), cheaper_median_cells=sum(x < M for x in ratios))
    return result


def select(summary):
    """Development-only retrospective controls. 360k remains the user-specified target."""
    selected = {}
    for arm, actions in summary.items():
        valid = [k for k, rec in actions.items() if rec["safe"] == rec["cells"]*N]
        if "400/240" not in valid:
            raise ValueError("invalid baseline")
        quality = lambda k: actions[k]["median_of_medians_ppm"]
        harm = lambda k: actions[k]["worst_ppm"]
        selected[arm] = dict(minimax=min(valid,key=lambda k:(harm(k),quality(k),k)),
                 median=min(valid,key=lambda k:(quality(k),harm(k),k)),
                 balanced=min(valid,key=lambda k:(quality(k)+max(0,harm(k)-M),harm(k),k)))
    return selected


def run(out, gpu=False):
    t0 = time.perf_counter()
    lock = out.with_suffix(".lock.json")
    if out.exists() or lock.exists() or out == lock:
        raise FileExistsError("fresh output path required")
    data = json.loads((h.ROOT / "numeric.json").read_bytes())
    checks = h.engine.unit_checks(data, device=gpu)
    manifests = [Path(__file__), Path(r.__file__), Path(h.__file__),
        *(h.ROOT / p for p in ("numeric.json", "scenario.py", "replay.cu", "engine.py",
                               "packs.py", "oracle.py", "search.py", "scoring.py"))]
    settings = dict(sha={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in manifests},
        version="large-v1", thresholds=THRESHOLDS, caps=CAPS, n=N, prices=PRICES,
        periods=PERIODS, arms=PROFILES, fields=COLUMNS, recent_turns=20, all_cards=True,
        extra_cache_loss_ppm=h.SHOCK, ranks="competition ranking among six safe 400k triggers",
        measured_quality=None, cache_write=None, model_requests=0,
        note="400k is hypothetical. Same numeric compressor for both engines. "
             "272/240 and 400/240 refer to the same replay. Paired schedules previously used for CLI.")
    fit = {str(b):cohort(data,"fit",b,gpu) for b in PERIODS}
    fit_summary = overview(fit)
    chosen = select(fit_summary)
    frozen = dict(settings=settings, target="400/360", control="272/240", chosen=chosen,
                  development_summary=fit_summary, tapes={b:v["tape"] for b,v in fit.items()})
    lock_hash = h.digest(frozen)
    with lock.open("xb") as f:
        f.write(h.encode(frozen))
    print("frozen",lock_hash,chosen,flush=True)
    sets = {part:{str(b):cohort(data,part,b,gpu) for b in PERIODS} for part in ("test","drift")}
    if h.digest(frozen)!=lock_hash or hashlib.sha256(lock.read_bytes()).hexdigest()!=lock_hash:
        raise AssertionError("modified selection")
    metrics = [rec["replay"] for hs in (fit,*sets.values()) for rec in hs.values()]
    report = dict(settings=settings, lock=lock_hash, chosen=chosen, fit=fit_summary,
         sets=sets, summary={part:overview(hs) for part,hs in sets.items()},
         fit_tapes=frozen["tapes"], parity=checks, device=next(iter(fit.values()))["device"],
         evals=sum(v["evals"] for v in metrics), fit_evals=sum(v["replay"]["evals"] for v in fit.values()),
         kernel_s=round(sum(v["kernel_s"] for v in metrics),6) if gpu else None,
         replay_wall_s=round(sum(v["replay_wall_s"] for v in metrics),6),
         wall_s=round(time.perf_counter()-t0,6))
    with out.open("xb") as f:
        f.write(h.encode(report))
    print(report["device"],report["evals"],report["wall_s"],flush=True)
    return report


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu",action="store_true")
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    run(args.out,args.gpu)
