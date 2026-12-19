"""Counterexamples for the previously frozen restart rule. No tuning or new answers."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from random import Random
from statistics import median
import time

if __package__:
    from . import cli_compare as cli
else:
    import cli_compare as cli

r, h = cli.r, cli.h
MODES = ("periodic", "single", "double", "jitter", "late")
HORIZONS = (100, 400, 1000, 2000)
PPM = (0, 1000)
SEED = 7204319
CONFIRM = 41  # blocks: take a second reading before *either* trigger can fire
ALT = (188000, 2)
METHODS = ("base", "fixed188", "frozen", "confirm")


def reset_schedule(mode, blocks, i):
    if mode == "periodic":
        indices = range(20, blocks, 20)
    elif mode == "single":
        indices = (20,)
    elif mode == "double":
        indices = (20,40)
    elif mode == "late":
        indices = range(21, blocks, 20)
    elif mode == "jitter":
        rng = Random(f"{SEED}:{blocks}:{i}:jitter")
        indices = [20]
        while indices[-1] < blocks:
            indices.append(indices[-1]+rng.randint(10,30))
    else:
        raise ValueError(mode)
    active = set(indices)
    return [int(j in active) for j in range(blocks)]


def tapes(data, blocks, mode, ppm):
    # The source sequence, ages, record types, fresh growth and token loss are
    # identical across these five paired conditions. Only reset positions change.
    rows = []
    for i in range(r.N):
        w = h.scenario.scenario(data, blocks, 79+16*i, "test", SEED+blocks)
        if w["scale"] != 4:
            raise ValueError("challenge requires high input growth")
        w.update(reset=reset_schedule(mode,blocks,i), ppm=ppm)
        rows.append(w)
    return rows


def prefix(data, worlds, n, gpu):
    items = [{**tape, **{k:tape[k][:n] for k in ("seq","reset","refs")}} for tape in worlds]
    env = h.Replay(data, items, gpu)
    rows = env.run([h.BASE])[0]
    if any(row[5] or row[8] >= ALT[0] for row in rows):
        raise AssertionError("a routing decision used a future fold")
    return rows, env.stats()


def summarize(rows, base, first, chosen):
    effects = [r.compare(row, ref, initial, action)
               for row, ref, initial, action in zip(rows, base, first, chosen)]
    nominal, shared, asymmetric = zip(*effects)
    net = sum(map(h.scoring.net, rows))
    return dict(net=net, read=sum(x[1] for x in rows), output=sum(x[2] for x in rows),
                fresh=sum(x[0] for x in rows), folds=sum(x[5] for x in rows),
                peak=max(x[8] for x in rows), missing=sum(x[7] for x in rows),
                selected=sum(a != r.BASE for a in chosen),
                wins=sum(x < r.MILLION for x in nominal), ties=nominal.count(r.MILLION),
                losses=sum(x > r.MILLION for x in nominal),
                aggregate_ppm=r.ratio(net,sum(map(h.scoring.net, base))),
                median_ppm=median(nominal), worst_ppm=max(nominal),
                common_worst_ppm=max(shared), unilateral_worst_ppm=max(asymmetric),
                ratios=nominal)


def challenge(data, routes, init, blocks, mode, ppm, gpu):
    worlds = tapes(data, blocks, mode, ppm)
    first, one = prefix(data, worlds, r.PREFIX_BLOCKS, gpu)
    second, two = prefix(data, worlds, CONFIRM, gpu)
    groups = [r.features(row, init) for row in first]
    chosen = [r.route(routes, g)["router_asymmetric"] for g in groups]
    # This is only a diagnostic ablation. It does not replace the frozen policy.
    confirmed = [a if b[11] - init[8] >= 2 else r.BASE for a,b in zip(chosen, second)]
    choices = dict(base=[r.BASE]*r.N, fixed188=[ALT]*r.N, frozen=chosen, confirm=confirmed)
    lock = h.digest(choices)
    env = h.Replay(data, worlds, gpu)
    rows = r.simulate(env, [r.BASE, ALT])
    by_price = {}
    for price in r.PRICES:
        base = rows[price, r.BASE]
        by_price[str(price)] = {}
        for name, selected in choices.items():
            runs = [rows[price,a][j] for j,a in enumerate(selected)]
            by_price[str(price)][name] = summarize(runs, base, first, selected)
    if h.digest(choices) != lock:
        raise AssertionError("decision changed")
    return dict(tape=h.digest(worlds), source=h.digest([w["seq"] for w in worlds]),
                first=h.digest(first), second=h.digest(second), decisions=lock,
                selected=[int(a != r.BASE) for a in chosen],
                confirmed=[int(a != r.BASE) for a in confirmed],
                resets=[sum(w["reset"]) for w in worlds], scores=by_price,
                evals=one["evals"] + two["evals"] + env.evals,
                kernel_s=round(one["kernel_s"] + two["kernel_s"] + env.kernels, 6) if gpu else None,
                device=env.device.gpu if gpu else "CPU")


def summary(cells):
    by_mode = {}
    for mode in MODES:
        by_mode[mode] = {}
        for method in METHODS:
            entries = [price[method] for block in cells.values() for price in block[mode]["scores"].values()]
            by_mode[mode][method] = dict(cells=len(entries),
                selected=sum(x["selected"] for x in entries),
                wins=sum(x["wins"] for x in entries),ties=sum(x["ties"] for x in entries),
                losses=sum(x["losses"] for x in entries),
                cheaper_totals=sum(x["aggregate_ppm"] < r.MILLION for x in entries),
                median_range=[min(x["median_ppm"] for x in entries),max(x["median_ppm"] for x in entries)],
                worst_ppm=max(x["worst_ppm"] for x in entries),
                aggregate_range=[min(x["aggregate_ppm"] for x in entries), max(x["aggregate_ppm"] for x in entries)],
                unilateral_worst_ppm=max(x["unilateral_worst_ppm"] for x in entries))
    return by_mode


def run(out, gpu=False):
    t0 = time.perf_counter()
    if out.exists():
        raise FileExistsError(out)
    routes = cli.load_lock()
    if h.START+(CONFIRM-1)*h.DELTA >= ALT[0]:
        raise AssertionError("second decision could be too late")
    data = json.loads((h.ROOT/"numeric.json").read_bytes())
    init, _ = h.packs._source(data,"pi")
    checks = h.engine.unit_checks(data,device=gpu)
    sets = {}
    for ppm in PPM:
        horizons = {}
        for blocks in HORIZONS:
            print("jitter",ppm,blocks,flush=True)
            groups = {mode:challenge(data,routes,init,blocks,mode,ppm,gpu) for mode in MODES}
            if len({v["source"] for v in groups.values()}) != 1:
                raise AssertionError("unpaired workload")
            if len({v["first"] for k,v in groups.items() if k != "late"}) != 1:
                raise AssertionError("visible prefixes differ")
            if groups["periodic"]["second"] != groups["double"]["second"]:
                raise AssertionError("confirmation prefixes differ")
            horizons[str(blocks)] = groups
        sets[str(ppm)] = horizons
    items = [x for horizons in sets.values() for groups in horizons.values() for x in groups.values()]
    result = dict(version="robust-jitter-v1", robust_lock=cli.LOCK, sets=sets,
          summary={p:summary(hs) for p,hs in sets.items()},
          seed=SEED, source_ids="79+16*i, i=0..31", quality=None, model_requests=0,
          note="Paired high-growth stress only. Repeated prices, prefixes and resets are not new independent tasks.",
          source=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
          device=items[0]["device"],parity=checks,evals=sum(x["evals"] for x in items),
          kernel_s=round(sum(x["kernel_s"] for x in items),6) if gpu else None,
          wall_s=round(time.perf_counter()-t0,6))
    with out.open("xb") as file:
        file.write(h.encode(result))
    print(result["device"],result["evals"],result["wall_s"],flush=True)
    return result


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu",action="store_true")
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    run(args.out,args.gpu)
