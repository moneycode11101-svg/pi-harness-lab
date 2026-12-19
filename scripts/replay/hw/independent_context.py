"""Post-hoc raw-context and cache sensitivity audit, with no held-out schedules.

Run with python3 -I -B scripts/replay/hw/independent_context.py.
This is a stress test on repeated templates 1..7. Neither answer generation nor
summary fidelity is modeled. No chosen configuration is fed back into search.
"""
from __future__ import annotations

from collections import Counter
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import inner

BLOCKS = 1000
WINDOWS = (1, 2, 5)
MODES = {"stable": (0, 0), "restart20": (20, 0), "loss1000": (0, 1000), "both": (20, 1000)}
SCALES = (1, 2, 4)
CONFIGS = ((240000, 2), (156000, 0), (156000, 1), (156000, 2), (156000, 5))
ARMS = inner.scenario.ARMS[:7]


def synthetic(data, scale, period, ppm):
    """Identical cyclic development schedule for every cache condition."""
    seq = [0, *(1 + j % 7 for j in range(BLOCKS - 1))]
    refs = []
    for j, source in enumerate(seq):
        row = data["refs"][10 * source + 9]
        pair = []
        for turn in row["sources"][:2]:
            age = source - (turn - 1) // 10
            pair.extend((max(0, j - age), inner.scenario.KINDS[data["refs"][turn - 1]["kind"]]))
        refs.append(pair)
    return dict(seq=seq, refs=refs, scale=scale, ppm=ppm,
                reset=[int(period > 0 and j > 0 and j % period == 0) for j in range(BLOCKS)])


def request_templates(data, profile):
    """Reference input differences by call, independent of C++ packing."""
    blocks = [[] for _ in range(10)]
    rows = data["long"][profile]["rows"]
    prefix = previous = sum(rows[0]["events"][0][:2])
    for turn, r in enumerate(rows):
        for f, c, o in r["events"]:
            blocks[turn // 10].append((f, c, o, f + c - previous))
            previous = f + c
    return prefix, blocks, [sum(r["tools"] for r in rows[j:j + 10]) for j in range(0, 100, 10)]


def audit_one(source, policy, world, refs):
    """For full-card policies, check all twelve counters and an independent raw-window contract."""
    prefix, blocks, tool_counts = source
    _, trigger, keep, pinned, *other = policy
    if pinned or other != [inner.ALL] * 4 + [371]:
        raise ValueError("audit requires four full card sets at the fixed rate")
    fresh = read = output = count = tools = folds = peak = memo = cold = eligible_read = 0
    ctx = prefix
    removed = 0
    growth = []
    raw_miss = Counter({k: 0 for k in WINDOWS})
    reopen_needing_raw = 0
    first_fold = None
    for j, s in enumerate(world["seq"]):
        reset = bool(world["reset"][j])
        if j > keep and ctx >= trigger:
            folds += 1
            if first_fold is None:
                first_fold = 10 * j + 1
            reset = True
            removed = j - keep
            # Count every record once. The audit assumes that each card is correct.
            amount = (removed * 4 * 371 + 39) // 40
            memo += amount
            ctx = prefix + sum(growth[removed:]) + amount
        # A deliberately stronger condition asks at EACH block boundary for the
        # last k complete blocks verbatim, beyond the four summarized fields.
        for k in WINDOWS:
            if j >= k and removed > j - k:
                raw_miss[k] += 1
        # Reopening is an external operation in the archive. This counter only
        # matters if an application must serve it from local *original* content.
        for old in refs[s * 10 + 6]["reopen"]:
            target = j - (s - (old - 1) // 10)
            reopen_needing_raw += int(target < removed)
        start = ctx
        tools += tool_counts[s]
        for f, c, out, delta in blocks[s]:
            if not j:
                ctx = f + c
                cached = c
            else:
                cached = 0 if reset or ctx < 1027 else ctx - 3
                eligible_read += cached
                ctx += world["scale"] * delta
            reset = False
            count += 1
            output += out
            read += cached
            fresh += ctx - cached
            peak = max(peak, ctx)
            cold += int(not cached)
        growth.append(ctx - start)
    loss = eligible_read * world["ppm"] // 1_000_000
    tape = [fresh + loss, read - loss, output, count, tools, folds, 0, 0, peak, ctx, memo, cold]
    return tape, dict(first_fold_turn=first_fold, raw_missing_blocks=dict(raw_miss),
                      reopen_raw_gap=reopen_needing_raw)


def attribution(data, world):
    """Count identity mismatches only under a literal replay of the original source IDs."""
    changed = 0
    cross = 0
    for j, source in enumerate(world["seq"][1:], 1):
        row = data["refs"][10 * source + 9]
        for slot, turn in enumerate(row["sources"][:2]):
            assigned = world["refs"][j][2 * slot]
            if assigned < j:
                cross += 1
                changed += int(world["seq"][assigned] != (turn - 1) // 10)
    return dict(cross_block_slots=cross, different_template_if_unrewritten=changed)


def mild_loss(data, rows):
    """Analytic sensitivity for Pi. The original ten turns are exempt from common loss."""
    initial = sum(e[1] for r in data["long"]["pi"]["rows"][:10] for e in r["events"])
    results = []
    for scale in SCALES:
        sample = [r for r in rows if r["arm"] == "pi" and r["scale"] == scale]
        base = next(r for r in sample if r["mode"] == "stable" and r["trigger"] == 240000)
        for x in sample:
            if x["mode"] != "stable" or x["trigger"] != 156000:
                continue
            def delta(common, extra):
                loss = (x["read"] - initial) * common // 1_000_000
                base_loss = (base["read"] - initial) * common // 1_000_000
                return x["delta"] + loss - base_loss + (x["read"] - loss) * extra // 1_000_000

            check = next(r for r in sample if r["mode"] == "loss1000"
                         and r["keep"] == x["keep"] and r["trigger"] == 156000)
            if (delta(1000, 0), delta(1000, 50)) != (check["delta"], check["delta_shock50"]):
                raise AssertionError("loss arithmetic disagrees with replay")
            results.append(dict(scale=scale, keep=x["keep"],
                                common_break_even_ppm_before_rounding=round(
                                    x["delta"] * 1e6 / (base["read"] - x["read"]), 3),
                                delta_common100=delta(100, 0), delta_common100_extra50=delta(100, 50)))
    return results


def evidence_counterexample(data, world):
    """A change in demand. No claim that external reopen required local storage."""
    augmented = dict(world, refs=[pair[:] for pair in world["refs"]])
    changed = 0
    for j, s in enumerate(world["seq"]):
        requested = data["refs"][10 * s + 6]["reopen"]
        if requested:
            source, = requested
            target = j - (s - (source - 1) // 10)
            augmented["refs"][j][2:] = [target, inner.scenario.KINDS["log"]]
            changed += 1
    full = (0, 156000, 0, 0, *([inner.ALL] * 4), 371)
    drop_log = (*full[:7], 0, 371)
    cases = inner.engine.Serial(data, [world, augmented]).run([drop_log, full])
    missed = [[r[7] for r in pair] for pair in cases]
    if (inner.certified(drop_log, BLOCKS) or missed[0][0] or not missed[0][1]
            or not inner.certified(full, BLOCKS) or any(missed[1])):
        raise AssertionError("log demand control failed")
    # The synthetic payload is external to the cost model. A role mutation leaves
    # every numeric input identical while invalidating exact evidence delivery.
    expected = b"tab0/job0/log0/v1/user"
    swapped = b"tab0/job0/log0/v1/tool"
    if expected == swapped or len(expected) != len(swapped):
        raise AssertionError("invalid role counterexample")
    return dict(demand="Replace slot 2 with the prior log when the template reopens a file.",
                replaced_requests=changed, drop_log_missing_before_after=missed[0],
                full_missing_before_after=missed[1], drop_log_structurally_rejected=True,
                role_check=dict(same_bytes=len(expected) == len(swapped), payload_equal=expected == swapped,
                                role_supplied_to_replay=False))


def audit():
    data = json.loads((inner.ROOT / "numeric.json").read_bytes())
    keys = [(s, m) for s in SCALES for m in MODES]
    worlds = [synthetic(data, s, *MODES[m]) for s, m in keys]
    envelope = inner.validate_envelope(data, worlds)
    policies = [(i, t, k, 0, *([inner.ALL] * 4), 371)
                for i in range(len(ARMS)) for t, k in CONFIGS]
    raw = inner.engine.Serial(data, worlds).run(policies)
    baseline = raw[policies.index(inner.BASE)]
    rows = []
    for p, scores in zip(policies, raw):
        name = ARMS[p[0]]
        templates = request_templates(data, name)
        if not inner.certified(p, BLOCKS):
            raise AssertionError("policy lacks even the four-card bound")
        for (scale, mode), w, r, b in zip(keys, worlds, scores, baseline):
            expected, raw_contract = audit_one(templates, p, w, data["refs"])
            if expected != r or r[8] > inner.bounds(p, BLOCKS)[1]:
                raise AssertionError((p, scale, mode, r, expected))
            if p[2] == 0 and raw_contract["raw_missing_blocks"][1] != r[5]:
                raise AssertionError("first boundary after each fold must have lost the prior raw block")
            cost, reference = r[0] + r[2], b[0] + b[2]
            shock = 0 if p == inner.BASE else r[1] * 50 // 1_000_000
            rows.append(dict(arm=name, trigger=p[1], keep=p[2], scale=scale, mode=mode,
                             net=cost, read=r[1], peak=r[8], cold=r[11], folds=r[5],
                             delta=cost-reference, delta_shock50=cost+shock-reference,
                             **raw_contract))
    summaries = []
    for arm in ARMS:
        for trigger, keep in CONFIGS:
            group = [z for z in rows if (z["arm"], z["trigger"], z["keep"]) == (arm, trigger, keep)]
            summary = dict(arm=arm, trigger=trigger, keep=keep,
                           folds=sum(z["folds"] for z in group),
                           raw_missing={str(k): sum(z["raw_missing_blocks"][k] for z in group) for k in WINDOWS},
                           modes={})
            for m in MODES:
                sample = [z for z in group if z["mode"] == m]
                summary["modes"][m] = dict(
                    delta_by_scale=[z["delta"] for z in sample],
                    shock50_by_scale=[z["delta_shock50"] for z in sample],
                )
            summaries.append(summary)
    return dict(templates="numeric 0 then cyclic 1..7, no new answer generation",
                timing="post-hoc sensitivity only", blocks=BLOCKS, modes=MODES, scales=SCALES,
                comparisons=len(rows), fields_compared_per_pair=12, envelope=envelope,
                contract="Additional raw-window requests every block. Four summary fields do not supply verbatim originals.",
                attribution=attribution(data, worlds[0]), proof_scope=evidence_counterexample(data, worlds[0]),
                mild_pi=mild_loss(data, rows), summary=summaries, details=rows)


if __name__ == "__main__":
    print(json.dumps(audit(), ensure_ascii=False, sort_keys=True, allow_nan=False))
