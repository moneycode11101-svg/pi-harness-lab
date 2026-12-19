"""Pi-only, full-evidence, recent >= 20 turns. Prefix router vs constant policies.

Only the 210-turn prefix costs in this numeric replay can affect routing. No
future duration, source-template ID, cache loss parameter, future reset or
answer bit is an input to this decision. Prices are uncertainty cases, not edits.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
from statistics import median
import time

if __package__:
    from . import inner as h
else:
    import inner as h

FIT = (100, 1000)
HOLDOUT = (100, 400, 1000, 2000)
PRICES = (371, 740)
SEEDS = {"fit": 851211, "test": 9753107, "drift": 3038429}
N = 32
PREFIX_BLOCKS = 21
PREFIX_MAX = h.START + (PREFIX_BLOCKS - 1) * h.DELTA
BASE = (240000, 2)
FIXED = {"base": BASE, "fixed200": (200000, 2), "fixed156": (156000, 2)}
ACTIONS = [(t, r) for t in range(92000, 250001, 2000) for r in (2, 3, 5, 8, 13, 21)]
MILLION = 1_000_000
OBJECTIVES = ("uncapped", "guarded", "minimax", "balanced", "strict", "asymmetric")
METHODS = (*FIXED, "rule", "rule_restart", *(f"{kind}_{target}" for target in OBJECTIVES
                             for kind in ("static", "router")))


def policy(action, price):
    t, r = action
    if t <= PREFIX_MAX or r < 2 or price not in PRICES:
        raise ValueError("action can change the prefix or violate the recent minimum")
    p = (0, t, r, 0, h.ALL, h.ALL, h.ALL, h.ALL, price)
    if not h.scenario.eligible(p) or not h.certified(p, max(HOLDOUT)):
        raise ValueError("action outside bounded Pi search")
    return p


def recovery_bound(raw, price=max(PRICES), horizon=max(HOLDOUT)):
    # Worst case immediately after a fold including its newly appended block.
    # Trigger strictly above this upper bound prevents consecutive folds.
    old = max(0, horizon - 1 - raw)
    return h.PREFIX + (raw + 1) * h.DELTA + (4 * old * price + 39) // 40


def protected(action):
    return action[0] > recovery_bound(action[1])


def schedule(data, part, blocks):
    return [h.scenario.scenario(data, blocks, j, part, SEEDS[part] + blocks)
            for j in range(64, 64 + N)]


def truncate(tape):
    stop = PREFIX_BLOCKS
    return {**tape, **{k: tape[k][:stop] for k in ("seq", "reset", "refs")}}


def features(prefix, init):
    """Use only observed prefix counters. The first ten turns remain unmodified."""
    if prefix[5] or prefix[6] or prefix[7] or prefix[8] > PREFIX_MAX:
        raise ValueError("prefix is not exchangeable")
    growth = prefix[9] - init[1]
    cold = prefix[11] - init[8]
    # The trace model's expected fresh input for a chain of uninterrupted reads.
    fresh_growth = growth + 3 * (prefix[3] - init[5])
    excess = prefix[0] - init[2] - fresh_growth
    if min(growth, cold, excess) < 0:
        raise ValueError("inconsistent prefix counters")
    band = sum(growth >= (PREFIX_BLOCKS - 1) * x for x in (1024, 2048))
    mode = "restart" if cold else "extra" if excess else "clean"
    return f"{band}-{mode}"


def ratio(x, y):
    """Ceiling avoids treating a small positive regression as a tie."""
    if y <= 0:
        raise ValueError("bad control")
    return (x * MILLION + y - 1) // y


def compare(row, base, initial, action):
    if not h.scenario.safe(row) or not h.scenario.safe(base):
        raise AssertionError("safety regression")
    if row[2:5] != base[2:5]:
        raise AssertionError("a fixed Pi workload unexpectedly changed")
    net, control = h.scoring.net(row), h.scoring.net(base)
    # Only the cached reads remaining *after* the routing decision are exposed
    # to this extra loss. It is an accounting sensitivity, not a cache hit rate.
    if min(row[1], base[1]) < initial[1]:
        raise ValueError("inconsistent read accounting")
    shock = (row[1] - initial[1]) * h.SHOCK // MILLION
    base_shock = (base[1] - initial[1]) * h.SHOCK // MILLION
    return (ratio(net, control), ratio(net + shock, control + base_shock),
            ratio(net + (shock if action != BASE else 0), control))


def risk(rows):
    nominal, shared, asymmetric = zip(*rows)
    center = median(nominal)
    worst = max(max(nominal), max(shared))
    return dict(median=center, worst=worst, adverse=max(worst, max(asymmetric)),
                mean=sum(nominal) / len(nominal), paths=len(nominal))


def choose(costs, target):
    """All branches use the same data, with a declared objective and tie rule."""
    def key(action):
        r = costs[action]
        m, w, a = r["median"], r["worst"], r["adverse"]
        tail = (r["mean"], action != BASE, action[1], abs(action[0] - BASE[0]), action)
        if target in ("uncapped", "guarded"):
            return (m, w, *tail)
        if target == "minimax":
            return (w, m, *tail)
        if target == "balanced":
            # A percentage point of worst-case loss cancels an equal median gain.
            return (m + max(0, w - MILLION), w, m, *tail)
        if target in ("strict", "asymmetric"):
            return (m, w, *tail)
        raise ValueError(target)

    allowed = [a for a, r in costs.items()
               if (target == "uncapped" or protected(a))
               and (target != "strict" or r["worst"] <= MILLION)
               and (target != "asymmetric" or r["adverse"] <= MILLION)]
    if BASE not in allowed:
        raise ValueError("no baseline fallback")
    return min(allowed, key=key)


def train(samples):
    # Partition only by pre-fold behavior; horizon and price are pooled.
    decisions = {}
    for group, rows in sorted(samples.items()):
        costs = {a: risk(v) for a, v in rows.items()}
        if set(costs) != set(ACTIONS):
            raise AssertionError("incomplete training grid")
        decisions[group] = {}
        for name in OBJECTIVES:
            selected = choose(costs, name)
            decisions[group][name] = dict(action=selected, fit=costs[selected],
                                          cooldown=protected(selected))
    return decisions


def route(decisions, group):
    assignments = {**FIXED, "rule": BASE if group.endswith("-clean") else FIXED["fixed200"]}
    assignments["rule_restart"] = FIXED["fixed200"] if group.endswith("-restart") else BASE
    for name in OBJECTIVES:
        assignments["static_" + name] = tuple(decisions["all"][name]["action"])
        assignments["router_" + name] = tuple(decisions.get(group, decisions["all"])[name]["action"])
    if set(assignments) != set(METHODS):
        raise ValueError("bad route table")
    return assignments


def prepare(data, part, blocks, gpu):
    tapes = schedule(data, part, blocks)
    envelope = h.validate_envelope(data, tapes)
    start, _ = h.packs._source(data, "pi")
    prefix_env = h.Replay(data, [truncate(w) for w in tapes], gpu)
    prefix = prefix_env.run([h.BASE])[0]
    groups = [features(row, start) for row in prefix]
    # No evaluation of a changed policy occurs before these routing inputs freeze.
    meta = dict(tape=h.digest(tapes), prefix=h.digest(prefix), observed=groups,
                counts=dict(Counter(groups)), envelope=envelope, prefix_run=prefix_env.stats())
    return h.Replay(data, tapes, gpu), prefix, groups, meta


def simulate(env, actions):
    rows = {}
    for price in PRICES:
        for start in range(0, len(actions), 128):
            chunk = actions[start:start+128]
            scored = env.run([policy(x, price) for x in chunk])
            for action, result in zip(chunk, scored):
                if any(not h.scenario.safe(r) for r in result):
                    raise AssertionError("evidence lost or context cap exceeded")
                rows[price, action] = result
    if len(rows) != len(actions) * len(PRICES):
        raise AssertionError("duplicate action")
    return rows


def fit(data, gpu):
    samples = defaultdict(lambda: defaultdict(list))
    reports = {}
    for blocks in FIT:
        env, prefix, groups, meta = prepare(data, "fit", blocks, gpu)
        rows = simulate(env, ACTIONS)
        for price in PRICES:
            base = rows[price, BASE]
            for a in ACTIONS:
                for row, ref, observed, k in zip(rows[price, a], base, prefix, groups):
                    v = compare(row, ref, observed, a)
                    samples[k][a].append(v)
                    samples["all"][a].append(v)
        reports[str(blocks)] = dict(**meta, replay=env.stats())
    return train(samples), reports, env.device.gpu if gpu else "CPU"


def measure(rows, base, prefix, actions):
    scores = [compare(r, b, init, a) for r, b, init, a in zip(rows, base, prefix, actions)]
    nominal, shared, asymmetric = zip(*scores)
    effects = dict(median_ppm=median(nominal), worst_ppm=max(nominal),
                   common_median_ppm=median(shared), common_worst_ppm=max(shared),
                   asymmetric_median_ppm=median(asymmetric), asymmetric_worst_ppm=max(asymmetric),
                   wins=sum(x < MILLION for x in nominal), ties=nominal.count(MILLION),
                   losses=sum(x > MILLION for x in nominal), changed=sum(a != BASE for a in actions))
    fresh, read, output, calls, tools, folds, lost, absent, _, _, memo, cold = map(sum, zip(*rows))
    return dict(**effects, net=fresh+output, fresh=fresh, read=read, output=output,
                aggregate_ppm=ratio(fresh+output, sum(map(h.scoring.net, base))),
                peak=max(x[8] for x in rows), missing=absent, failed_blocks=lost,
                folds=folds, memo=memo, cold=cold, calls=calls, tools=tools,
                ratios=nominal)


def holdout(data, decisions, part, blocks, gpu):
    env, prefix, groups, meta = prepare(data, part, blocks, gpu)
    frozen = [route(decisions, k) for k in groups]
    assignments = {m: [entry[m] for entry in frozen] for m in METHODS}
    actions = sorted(set(a for items in assignments.values() for a in items))
    key = h.digest(assignments)
    scored = simulate(env, actions)
    scores = {}
    for price in PRICES:
        scores[str(price)] = {}
        for method, selected in assignments.items():
            rows = [scored[price, a][i] for i, a in enumerate(selected)]
            scores[str(price)][method] = measure(rows, scored[price, BASE], prefix, selected)
    if key != h.digest(assignments):
        raise AssertionError("route assignments changed")
    return dict(**meta, action_count=len(actions), assignment_hash=key,
                actions=actions, replay=env.stats(), scores=scores)


def aggregate(sets):
    result = {}
    for part, horizons in sets.items():
        result[part] = {}
        for method in METHODS:
            entries = [table[method] for rec in horizons.values()
                       for table in rec["scores"].values()]
            result[part][method] = dict(cells=len(entries),
                median_of_medians_ppm=median(e["median_ppm"] for e in entries),
                worst_median_ppm=max(e["median_ppm"] for e in entries),
                worst_ppm=max(e["worst_ppm"] for e in entries),
                common_worst_ppm=max(e["common_worst_ppm"] for e in entries),
                asymmetric_worst_ppm=max(e["asymmetric_worst_ppm"] for e in entries),
                improved_cells=sum(e["median_ppm"] < MILLION for e in entries),
                no_loss_cells=sum(e["worst_ppm"] <= MILLION for e in entries),
                peak=max(e["peak"] for e in entries), missing=sum(e["missing"] for e in entries))
    return result


def run(out, gpu=False, fit_only=False):
    t = time.perf_counter()
    locked = out.with_suffix(".lock.json")
    if out.exists() or locked.exists() or out == locked:
        raise FileExistsError("fresh paths required")
    source_files = [Path(__file__), Path(h.__file__),
                    *(h.ROOT / s for s in ("engine.py", "scenario.py", "search.py",
                                          "packs.py", "oracle.py", "scoring.py", "numeric.json",
                                          "replay.cu"))]
    inputs = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in source_files}
    data = json.loads((h.ROOT / "numeric.json").read_bytes())
    checks = h.engine.unit_checks(data, device=gpu)
    decisions, reports, device = fit(data, gpu)
    settings = dict(version="robust-v1", n=N, seeds=SEEDS, seed_offset="add horizon blocks",
                    tape_ids=[64, 64+N-1], fit=FIT, holdout=HOLDOUT, prices=PRICES,
                    prefix_blocks=PREFIX_BLOCKS, prefix_upper=PREFIX_MAX, methods=METHODS,
                    actions=ACTIONS, guarded=sum(protected(a) for a in ACTIONS),
                    recovery_bound={str(raw): recovery_bound(raw) for raw in (2,3,5,8,13,21)},
                    max_growth=h.DELTA, max_prefix=h.PREFIX, max_initial=h.START,
                    cap=h.CAP, shock_post_prefix_ppm=h.SHOCK, quality=None,
                    model_requests=0, cached_writes=None, usd=None)
    frozen = dict(settings=settings, inputs=inputs, routes=decisions,
                  fit={k: {x: v[x] for x in ("tape", "prefix", "counts")} for k,v in reports.items()})
    lock_hash = h.digest(frozen)
    with locked.open("xb") as f:
        f.write(h.encode(frozen))
    print("frozen", lock_hash, "actions", len(ACTIONS), "guarded", settings["guarded"], flush=True)
    if fit_only:
        print(json.dumps(decisions["all"], sort_keys=True))
        return frozen
    sets = {part: {str(blocks): holdout(data, decisions, part, blocks, gpu)
                   for blocks in HOLDOUT} for part in ("test", "drift")}
    if h.digest(frozen) != lock_hash or hashlib.sha256(locked.read_bytes()).hexdigest() != lock_hash:
        raise AssertionError("decision lock changed")
    metadata = [*reports.values(), *(r for s in sets.values() for r in s.values())]
    devices = [r[k] for r in metadata for k in ("prefix_run", "replay")]
    counts = dict(prefix_evals=sum(r["prefix_run"]["evals"] for r in metadata),
                  fit_evals=sum(r["replay"]["evals"] for r in reports.values()),
                  holdout_evals=sum(r["replay"]["evals"] for s in sets.values() for r in s.values()),
                  total_evals=sum(r["evals"] for r in devices))
    result = dict(settings=settings, inputs=inputs, routes=decisions, fit=reports,
                  sets=sets, summary=aggregate(sets), lock=lock_hash, device=device,
                  parity=checks, counts=counts,
                  kernel_s=round(sum(r["kernel_s"] for r in devices), 6) if gpu else None,
                  wall_s=round(time.perf_counter() - t, 6))
    with out.open("xb") as f:
        f.write(h.encode(result))
    print("completed", device, counts, result["wall_s"], flush=True)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", action="store_true")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--fit-only", action="store_true")
    args = parser.parse_args()
    run(args.out, args.gpu, args.fit_only)
