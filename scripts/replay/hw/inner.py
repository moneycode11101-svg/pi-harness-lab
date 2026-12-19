"""Prospectively lock one-edit replay searches before reading the two test schedules.

Only an integer trace is replayed. An optimizer seed changes proposals, never the
development tasks. No answer labels, later tool outcomes or language model calls.
Run from scripts/replay with python3 -B hw/inner.py --gpu --out inner.json.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
import gzip
import hashlib
import json
import math
from pathlib import Path
from random import Random
from statistics import median
import sys
import time

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import engine
import packs
import scenario
import scoring
import search

BASE = scenario.BASE
ALL = search.ALL
METHODS = ("uniform", "wins", "bounds", "context")
SPLITS = {"fit": 178621, "test": 62072553, "drift": 74125319}
# Published replicate.py seeds. These are optimizer repetitions, not independent data.
SEEDS = [1281083 + 7919 * j for j in range(20)]
CAP, DELTA, START, PREFIX = 272000, 4096, 8192, 4096
SHOCK = 50  # additional ppm of all *remaining* reads, not an observed miss rate
PROTOCOL = "inner-v1"
def encode(obj):
    return json.dumps(obj, ensure_ascii=False, sort_keys=True,
                      separators=(",", ":"), allow_nan=False).encode()


def digest(obj):
    return hashlib.sha256(encode(obj)).hexdigest()


def policy_id(p):
    return digest(p)[:16]


def validate_envelope(data, worlds):
    """Check the ex ante bounds for the actual tape, including any held-out split."""
    peak = start = prefix = 0
    for arm in scenario.ARMS[:7]:
        init, rows = packs._source(data, arm)
        start = max(start, init[7])
        prefix = max(prefix, init[0])
        peak = max(peak, max(w["scale"] * rows[t][0] for w in worlds for t in w["seq"]))
    if start > START or peak > DELTA or prefix > PREFIX:
        raise ValueError("replay exceeds predeclared certificate assumptions")
    return dict(first_peak=start, prefix=prefix, block_growth=peak)


def bounds(p, blocks):
    """Sufficient, not necessary: zero discarded records and bounded peak input.

    At block j, old <= j - raw. For each kind head+tail >= old covers
    [0, old). Without a fold, context is below the trigger or still in the raw
    startup window. With a fold add prefix, raw tail, summary and one new block.
    """
    last = blocks - 1
    raw = min(p[2], last)
    old = last - raw
    gap = max(0, old - p[3] - min(p[4:8]))
    peak = START + raw * DELTA
    if old:
        memo = (4 * old * p[8] + 39) // 40
        peak = max(peak, p[1] - 1 + DELTA, PREFIX + (raw + 1) * DELTA + memo)
    return gap, peak


def certified(p, blocks):
    gap, peak = bounds(p, blocks)
    return gap == 0 and peak <= CAP


def canonical(p, blocks):
    # Pinned records change nothing when all four kinds are retained. A finite
    # window spanning the whole remaining horizon is equivalent to full retention.
    old = max(0, blocks - 1 - p[2])
    tails = tuple(ALL if p[3] + t >= old else t for t in p[4:8])
    return (*p[:3], 0 if min(tails) == ALL else p[3], *tails, p[8])


@dataclass(frozen=True)
class Point:
    p: tuple
    rank: tuple
    certified: bool
    net: int
    read: int
    folds: int
    cold: int
    memo: int
    calls: int
    peak: int
    stress: int
    parent: int = -1
    axis: int = -1

    @property
    def safe(self):
        return self.rank[0] == 0

    @property
    def admissible(self):
        return self.safe and self.certified


def point(p, rows, base, blocks, parent=-1, axis=-1):
    if len(rows) != len(base) or any(len(r) != 12 or min(r) < 0 for r in rows):
        raise ValueError("incomplete or invalid numeric tape")
    rank = scoring.score(rows, base)
    cert = certified(p, blocks)
    if cert and rank[0]:
        raise AssertionError("certificate violated, stop before selection")
    net, read, out, calls, _, folds, _, _, _, _, memo, cold = map(sum, zip(*rows))
    penalty = 0 if p == BASE else sum(r[1] * SHOCK // 1_000_000 for r in rows)
    return Point(p, rank, cert, net + out, read, folds, cold,
                 memo, calls, max(r[8] for r in rows), net + out + penalty, parent, axis)


def objective(x):
    # Legacy median, worst, mean and gross. This identical selector is applied
    # to all proposal arms, with a separate structural guard ablation below.
    return x.rank, x.p


def select(points):
    safe = [x for x in points if x.safe]
    feasible = [x for x in safe if x.certified]
    if not feasible:
        raise ValueError("no fully bounded policy, including the fixed control")
    return {
        "empirical": min(safe, key=objective),
        "certified": min(feasible, key=objective),
        "pi": min((x for x in feasible if not x.p[0]), key=objective),
        "stress": min(feasible, key=lambda x: (x.stress, x.rank, x.p)),
    }


def survivors(points, limit=8):
    """Training-safe Pareto parents. Keep low cost, worst ratio, and evidence coverage."""
    remaining = sorted((idx for idx, x in enumerate(points) if x.safe),
                       key=lambda i: objective(points[i]))
    front = []
    occupied = set()
    for i in remaining:
        x = points[i]
        cost = (x.rank[3], x.rank[4], x.stress, int(not x.certified))
        if cost in occupied or any(all(a <= b for a, b in zip(c, cost)) for c, _ in front):
            continue
        front = [(c, k) for c, k in front if not all(a <= b for a, b in zip(cost, c))]
        front.append((cost, i))
        occupied.add(cost)
    # Round-robin across three objectives, for both empirical and bounded fronts.
    chosen = []
    for safe_only in (True, False):
        subset = [(c, i) for c, i in front if not safe_only or points[i].certified]
        if not subset:
            continue
        for axis in range(3):
            chosen.append(min(subset, key=lambda z: (z[0][axis], z[0]))[1])
    chosen += [i for _, i in front]
    return list(dict.fromkeys(chosen))[:limit]


def neighborhood(points, seen, blocks, rng):
    """Common one-coordinate proposal space. Never evaluate the same policy twice."""
    candidates = {}
    for i in survivors(points):
        p = points[i].p
        for axis, choices in enumerate(search.VALUES):
            for v in choices:
                if v == p[axis]:
                    continue
                child = search.adjust(p, axis, v)
                if child in seen or canonical(child, blocks) != child:
                    continue
                candidates.setdefault(child, (i, axis, child))
    batch = list(candidates.values())
    rng.shuffle(batch)
    return batch


def win_priority(book, source, target, axis):
    # Same (field, old value, new value) counts and Laplace win rate as search.py.
    w, n = book.get((axis, source[axis]), {}).get(target[axis], (0, 0))
    return ((w + 1) / (w + n + 2), w) if w > n else (0, 0)


def predicted_delta(parent, axis, child, n, blocks):
    """First-order development-state cost proxy, never a label or a second replay.

    A shorter threshold trades more folds against smaller cold restarts and
    shorter cached prefixes. At unchanged workload, fold frequency scales
    inversely with free space. Averages are inferred only from prior replays.
    """
    p = parent.p
    if axis not in (1, 2, 8) or not parent.folds:
        return 0.0
    after = parent.memo / parent.folds
    # Average fresh growth is an upper bound including cold reads. Bound its
    # effect by the declared maximum growth rather than reading future events.
    growth = min(DELTA, parent.net / (n * blocks))
    floor = PREFIX / 2 + after + growth * p[2]
    new_floor = PREFIX / 2 + after * child[8] / p[8] + growth * child[2]
    freq = min((blocks - 1) * n, parent.folds * max(growth, p[1] - floor)
               / max(growth, child[1] - new_floor))
    restarts = max(0, parent.cold - parent.folds - n)
    shift = ((child[1] - p[1]) + (new_floor - floor)) / 2
    return (freq * new_floor - parent.folds * floor
            + shift * (restarts + parent.calls * SHOCK / 1_000_000))


def priorities(items, points, book, blocks, n):
    """Ablations differ only in access to state and behavior, before probing."""
    result = []
    for parent, axis, p in items:
        x = points[parent]
        wins = win_priority(book, x.p, p, axis)
        bounded = int(certified(p, blocks))
        estimate = x.stress + predicted_delta(x, axis, p, n, blocks)
        result.append({"wins": wins, "bounds": (bounded, wins),
                       "context": (bounded, -estimate, wins)})
    return result


def propose(method, rows, priorities_, rng, width):
    if method == "uniform":
        return rows[:width]
    # The same randomized candidate order breaks ties. Keep the legacy 58%
    # retrieval probability while precluding duplicates and delaying all labels.
    order = sorted(range(len(rows)), key=lambda j: priorities_[j][method], reverse=True)
    exploitation = iter(order)
    exploration = iter(range(len(rows)))
    used = set()
    batch = []
    for _ in range(min(width, len(rows))):
        stream = exploitation if rng.random() < .58 else exploration
        index = next(i for i in stream if i not in used)
        used.add(index)
        batch.append(rows[index])
    return batch


class Replay:
    """Use the existing CPU/CUDA integer engine; CUDA events bracket only kernels."""
    def __init__(self, data, tapes, gpu):
        self.device = engine.Device(data, tapes) if gpu else engine.Serial(data, tapes)
        self.seconds = 0.
        self.kernels = 0.
        self.evals = 0
        self.n = len(tapes)
        self.gpu = gpu
        if gpu:
            kernel = self.device.kernel
            cuda = self.device.cp.cuda
            kernel.compile()

            def timed(*args):
                self.start = cuda.Event()
                self.end = cuda.Event()
                self.start.record()
                kernel(*args)
                self.end.record()
            self.device.kernel = timed

    def run(self, policies):
        t = time.perf_counter()
        rows = self.device.run(policies)
        if len(rows) != len(policies) or any(len(r) != self.n for r in rows):
            raise AssertionError("incomplete replay")
        if self.gpu:
            self.end.synchronize()
            self.kernels += self.device.cp.cuda.get_elapsed_time(self.start, self.end) / 1000
        self.seconds += time.perf_counter() - t
        self.evals += len(policies) * self.n
        return rows

    def stats(self):
        return dict(evals=self.evals, replay_wall_s=round(self.seconds, 6),
                    kernel_s=round(self.kernels, 6) if self.gpu else None)


def lineage(points, idx):
    path = []
    while idx:
        x = points[idx]
        if not 0 <= x.parent < idx:
            raise AssertionError("bad ancestry")
        parent = points[x.parent].p
        path.append([idx, x.parent, x.axis, parent[x.axis], x.p[x.axis]])
        idx = x.parent
    return path[::-1]


def evolve(env, base, method, seed, blocks, width, generations, trace=None):
    if method not in METHODS or not 1 <= width <= 128 or not 1 <= generations <= 8:
        raise ValueError("bad search condition")
    start = time.perf_counter()
    prior = env.stats()
    rng = Random(seed)
    points = [point(BASE, base, base, blocks)]
    if not points[0].admissible:
        raise ValueError("control must be admissible")
    seen = {BASE}
    book, curve, ballots = {}, [], []
    stale = 0
    reason = "cap"
    for g in range(1, generations + 1):
        rows = neighborhood(points, seen, blocks, rng)
        if not rows:
            reason = "exhausted"
            break
        keys = priorities(rows, points, book, blocks, env.n)
        batch = propose(method, rows, keys, rng, width)
        ballots_before = {}
        if method == "uniform":
            # Hold proposals fixed and mask behavioral information before any probe.
            for selector in METHODS:
                choice = 0 if selector == "uniform" else max(
                    range(len(batch)), key=lambda j: keys[j][selector])
                ballots_before[selector] = choice
        before = len(points)
        pool_lock = digest([batch, ballots_before])
        scores = env.run([p for _, _, p in batch])
        for (parent, axis, p), r in zip(batch, scores):
            if p in seen or not scenario.eligible(p):
                raise AssertionError("duplicate or ineligible edit")
            x = point(p, r, base, blocks, parent, axis)
            points.append(x)
            seen.add(p)
            old = points[parent]
            search.record(book, axis, old.p, p, old.rank, x.rank)
        if ballots_before:
            best = min((x.rank[3] for x in points[before:] if x.admissible), default=None)
            votes = {}
            for selector, j in ballots_before.items():
                x = points[before + j]
                votes[selector] = [before + j, int(x.safe), int(x.admissible),
                                   x.rank[3] - best if x.admissible else None]
            ballots.append(dict(gen=g, first=before, last=len(points)-1,
                                best_cost_ppm=best, votes=votes, lock=pool_lock))
        parents = survivors(points)
        fresh = sum(i >= before for i in parents)
        stale = 0 if fresh else stale + 1
        picks = select(points)
        curve.append(dict(gen=g, proposed=len(rows), added=len(batch), unique=len(seen)-1,
                          safe=sum(x.safe for x in points[before:]),
                          bounded=sum(x.admissible for x in points[before:]),
                          new_survivors=fresh, stale=stale, lock=pool_lock,
                          ids={k: points.index(v) for k, v in picks.items()},
                          median_ppm=picks["certified"].rank[3]))
        if stale >= 2:
            reason = "no_new_survivor"
            break
    used = len(points) - 1
    current = env.stats()
    if env.evals - prior["evals"] != env.n * used or used > width * generations:
        raise AssertionError("budget accounting mismatch")
    stats = dict(method=method, seed=seed, generations=curve, stop=reason,
                 evals=used * env.n, unique=used, safe=sum(x.safe for x in points[1:]),
                 bounded=sum(x.admissible for x in points[1:]), ballots=ballots,
                 replay_s=round(current["replay_wall_s"] - prior["replay_wall_s"], 6),
                 kernel_s=round(current["kernel_s"] - prior["kernel_s"], 6) if env.gpu else None,
                 wall_s=round(time.perf_counter()-start, 6))
    if trace:
        # Candidate IDs are local to (method, optimizer seed). The root is ID 0.
        for idx, pt in enumerate(points):
            trace.write(encode([seed, method, idx, pt.parent, pt.axis, pt.p, pt.rank,
                                int(pt.certified), pt.net, pt.read, pt.folds, pt.cold,
                                pt.memo, pt.calls, pt.peak, pt.stress]) + b"\n")
    return stats, points


def locked_run(stats, points, matched, policies):
    """Record the common prefix and the unrestricted ending separately."""
    by_id = {x.p: i for i, x in enumerate(points)}
    stages = {}
    choices = {}
    for stage, count in (("matched", matched), ("final", len(points)-1)):
        picks = select(points[:count + 1])
        stages[stage] = {}
        for selector, x in picks.items():
            key = policy_id(x.p)
            if policies.setdefault(key, x.p) != x.p:
                raise ValueError("short policy id collision")
            stages[stage][selector] = key
            if key not in choices:
                idx = by_id[x.p]
                choices[key] = dict(id=idx, lineage=lineage(points, idx), rank=x.rank,
                                    net=x.net, read=x.read, stress=x.stress,
                                    folds=x.folds, cold=x.cold, peak=x.peak)
    stats.update(stages=stages, choices=choices)
    return {k: stats[k] for k in ("seed", "method", "stages", "choices", "unique")}


def schedule(data, part, blocks, n):
    if part == "fit":
        return scenario.worlds(data, blocks, part, n, SPLITS[part])
    # IDs >= 32 avoid the deterministic test id 0 in the prior public experiment.
    return [scenario.scenario(data, blocks, i, part, SPLITS[part]) for i in range(32, 32 + n)]


def measurement(rows, base, p, blocks):
    """Diagnostics stay visible on failure. Only bounded passing results are eligible."""
    stat = scoring.summarize(rows, base)
    cert = certified(p, blocks)
    passed = stat["safe"] == len(base)
    if cert and not passed:
        raise AssertionError("a structurally protected policy failed")
    gap, bound = bounds(p, blocks)
    if stat["peak"] > bound:
        raise AssertionError("input exceeded the structural upper bound")
    shift = sum(r[1] * SHOCK // 1_000_000 for r in rows)
    base_shift = sum(r[1] * SHOCK // 1_000_000 for r in base)
    base_net = sum(map(scoring.net, base))
    changed = p != BASE
    nominal = stat["net"]
    asymmetric = nominal + (shift if changed else 0)
    shared = nominal + shift
    # Raw cache sensitivity is a conditional break-even point, not a miss probability.
    return dict(safe=stat["safe"], missing=stat["missing"], over=stat["over"],
                certified=cert, eligible=cert and passed, gap=gap, peak_bound=bound,
                peak=stat["peak"], fresh=stat["fresh"], read=stat["read"],
                output=stat["output"], net=nominal, folds=stat["folds"], cold=stat["cold"],
                calls=stat["calls"], tools=stat["tools"], wins=stat["wins"],
                median_ppm=stat["median_net"], worst_ppm=stat["worst_net"],
                total_net_ppm=stat["net_ppm"],
                common_ppm=scoring.pct(shared, base_net + base_shift),
                asymmetric_ppm=scoring.pct(asymmetric, base_net),
                reversal=changed and nominal < base_net <= asymmetric,
                break_even_ppm=(round((base_net-nominal)*1e6/stat["read"], 3)
                                if changed and stat["read"] and nominal < base_net else None))


def heldout(data, policies, part, blocks, n, gpu):
    tapes = schedule(data, part, blocks, n)
    envelope = validate_envelope(data, tapes)
    env = Replay(data, tapes, gpu)
    keys = list(policies)
    raw = env.run([policies[k] for k in keys])
    reference = raw[keys.index(policy_id(BASE))]
    scores = {k: measurement(rows, reference, policies[k], blocks)
              for k, rows in zip(keys, raw)}
    return dict(tape=digest(tapes), envelope=envelope, **env.stats(), scores=scores)


def summarize_methods(runs, scores, stage):
    """Count optimizer seeds, not distinct tasks. Exclude failed rows from all cost ranks."""
    out = {}
    for m in METHODS:
        rows = [r["stages"][stage] for r in runs if r["method"] == m]
        out[m] = {}
        for selector in rows[0]:
            keys = [r[selector] for r in rows]
            values = [scores[k] for k in keys]
            eligible = [v for v in values if v["eligible"]]
            at = lambda k: median(v[k] for v in eligible) if eligible else None
            out[m][selector] = dict(distinct=len(set(keys)),
                all_safe=sum(not v["missing"] and not v["over"] for v in values),
                eligible=len(eligible), missing=median(v["missing"] for v in values),
                median_ppm=at("median_ppm"), worst_ppm=at("worst_ppm"),
                net_ppm=at("total_net_ppm"), common_ppm=at("common_ppm"),
                asymmetric_ppm=at("asymmetric_ppm"), wins=at("wins"),
                reversals=sum(v["reversal"] for v in eligible))
    return out


def summarize_ballots(runs, matched):
    ballots = [b for r in runs for b in r["ballots"] if b["last"] <= matched]
    out = {}
    for m in METHODS:
        votes = [b["votes"][m] for b in ballots]
        ratios = [v[3] for v in votes if v[3] is not None]
        out[m] = dict(pools=len(votes), fit_safe=sum(v[1] for v in votes),
                      eligible=len(ratios), best_ties_included=ratios.count(0),
                      median_excess_ppm=median(ratios) if ratios else None)
    return out


def run(args):
    if not (100 <= args.blocks <= 1000 and 1 <= args.n <= 32 and
            1 <= args.seeds <= len(SEEDS) and 1 <= args.width <= 128 and 1 <= args.generations <= 8):
        raise ValueError("outside protocol ceilings")
    start = time.perf_counter()
    out = args.out
    lock_path = out.with_suffix(".lock.json")
    if out == lock_path or any(p.exists() for p in (out, lock_path, args.trace) if p):
        raise FileExistsError("use fresh output, precommit and trace paths")
    files = [Path(__file__), *(ROOT / f for f in ("engine.py", "scenario.py", "search.py",
        "packs.py", "scoring.py", "oracle.py", "replay.cu", "numeric.json"))]
    sources = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    data = json.loads((ROOT/"numeric.json").read_bytes())
    checks = engine.unit_checks(data, device=args.gpu)
    tapes = schedule(data, "fit", args.blocks, args.n)
    envelope = validate_envelope(data, tapes)
    env = Replay(data, tapes, args.gpu)
    base = env.run([BASE])[0]
    control = measurement(base, base, BASE, args.blocks)
    if not control["eligible"]:
        raise AssertionError("invalid control")
    time_setup = time.perf_counter() - start
    stats, records = [], []
    seedset = SEEDS[:args.seeds]
    trace = gzip.open(args.trace, "xb") if args.trace else None
    try:
        for j, seed in enumerate(seedset, 1):
            for m in METHODS:
                item, points = evolve(env, base, m, seed, args.blocks, args.width,
                                      args.generations, trace)
                stats.append(item)
                records.append(points)
            print(f"fit {j}/{len(seedset)}: {env.evals} replay pairs", flush=True)
    finally:
        if trace:
            trace.close()
    if env.evals != args.n + sum(r["evals"] for r in stats):
        raise AssertionError("incorrect fit accounting")
    matched = min(s["unique"] for s in stats)
    policies = {policy_id(BASE): BASE}
    frozen = [locked_run(s, p, matched, policies) for s, p in zip(stats, records)]
    settings = dict(version=PROTOCOL, blocks=args.blocks, turns=args.blocks*10,
              methods=METHODS, seeds=seedset, tapes=SPLITS, n=args.n, width=args.width,
              generations=args.generations, patience=2, matched=matched,
              matched_evals_per_seed_method=matched*args.n, stress_ppm=SHOCK,
              max_evals_per_seed_method=args.width * args.n * args.generations,
              cap=CAP, max_growth=DELTA, max_initial=START, max_prefix=PREFIX,
              field_names=search.LABELS, profiles=scenario.ARMS[:7],
              lineage_columns=["id", "parent", "axis", "old", "new"],
              votes_columns=["id", "fit_safe", "certified_safe", "excess_median_ppm"],
              supplied_quality=None, cache_write=None, usd=None, subscription_calls=0,
              holdout_id_start=32)
    fit = dict(tape=digest(tapes), control=control, envelope=envelope,
               baseline_evals=args.n, search_evals=env.evals-args.n, **env.stats())
    lock = dict(sources=sources, settings=settings, policies=policies,
                runs=frozen, fit_tape=fit["tape"],
                pool_hashes=[[g["lock"] for g in r["generations"]] for r in stats])
    with lock_path.open("xb") as f:
        f.write(encode(lock))
    lock_hash = digest(lock)
    print(f"locked {lock_hash} matched {matched} edits, {len(policies)} policies", flush=True)
    # No held-out tape is generated before all optimizer decisions are immutable.
    results = {}
    for part in ("test", "drift"):
        cohort = heldout(data, policies, part, args.blocks, args.n, args.gpu)
        cohort["summary"] = {stage: summarize_methods(stats, cohort["scores"], stage)
                             for stage in ("matched", "final")}
        results[part] = cohort
    if digest(lock) != lock_hash or hashlib.sha256(lock_path.read_bytes()).hexdigest() != lock_hash:
        raise AssertionError("precommit changed")
    result = dict(sources=sources, settings=settings, policies=policies, runs=stats,
             lock=lock_hash, control_id=policy_id(BASE), fit=fit, sets=results,
             same_pool=summarize_ballots(stats, matched), parity=checks,
             device=env.device.gpu if args.gpu else "CPU",
             setup_wall_s=round(time_setup, 6),
             wall_s=round(time.perf_counter()-start, 6))
    with out.open("xb") as f:
        f.write(encode(result))
    print(json.dumps(dict(device=result["device"], wall_s=result["wall_s"], fit=fit["evals"],
                          heldout=sum(v["evals"] for v in results.values()),
                          same_pool=result["same_pool"], report=str(out)), sort_keys=True))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", action="store_true", help="require working CUDA/CuPy")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--trace", type=Path, help="optional .jsonl.gz records for every edit")
    parser.add_argument("--seeds", type=int, default=20)
    parser.add_argument("--n", type=int, default=32)
    parser.add_argument("--blocks", type=int, default=1000)
    parser.add_argument("--generations", type=int, default=8)
    parser.add_argument("--width", type=int, default=128)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
