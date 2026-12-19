"""Python 3.9+. Build cases.json, verify it with --check, or --score a JSON
array of eight answer strings in file order. Use --score - to read stdin.
Scoring ignores surrounding whitespace only. No external dependencies.
"""
import argparse
import hashlib
import itertools
import json
import re
import sys
from fractions import Fraction
from pathlib import Path

OUTPUT = Path(__file__).with_name("cases.json")


def require(value, message):
    if not value:
        raise ValueError(message)


def case(kind, level, prompt, result, independent):
    require(result == independent, f"{kind}: independent checks disagree")
    expected = "/".join(map(str, result))
    prompt = " ".join(prompt.split())
    require(prompt.isascii() and len(prompt.split()) <= 100, f"{kind}: prompt")
    require(len(expected) <= 18 and re.fullmatch(r"(?:[A-Z]+|[0-9]+)(?:/(?:[A-Z]+|[0-9]+))*", expected), f"{kind}: format")
    require(expected not in prompt, f"{kind}: answer appears verbatim")
    return dict(kind=kind, prompt=prompt, expected=expected, difficulty=level)


def weights():
    prompt = """
    Two branches share the same trainable convolution stack. Its depthwise 1D
    convolution has 6 input channels, two distinct length-5 filters per input
    channel, and one bias per filter. A bias-free pointwise convolution maps
    all resulting channels to 5 outputs. Each branch then applies its own
    trainable scalar gain per output channel. The results are averaged with
    fixed weights. There are no other parameters. How many distinct trainable
    scalars are there? Reply only with one decimal integer.
    """
    count = 6 * 2 * (5 + 1) + 12 * 5 + 2 * 5
    ids = set()
    for branch in range(2):
        for channel in range(6):
            for filt in range(2):
                ids.add(("bias", channel, filt))
                for tap in range(5):
                    ids.add(("kernel", channel, filt, tap))
                for out in range(5):
                    ids.add(("mix", channel, filt, out))
                    ids.add(("gain", branch, out))
    return case("shared_parameters", "medium", prompt, (count,), (len(ids),))


def support():
    prompt = """
    In a causal network, h[t] reads exactly x[2t], x[2t-3], and x[2t-6].
    Output y[t] reads exactly h[t], h[t-2], and h[t-4]. Negative indices
    are fixed zero padding. Count distinct real input indices of x that
    can influence both y[5] and y[6], then distinct real indices that can
    influence at least one of them. Count index 0 as real. Ignore weight
    cancellations. Reply only with two decimal integers separated by /,
    intersection first and union second.
    """
    def coverage(t):
        return {2*t - 4*j - 3*k for j in range(3) for k in range(3)
                if 2*t - 4*j - 3*k >= 0}
    a, b = coverage(5), coverage(6)
    # Simulate an impulse at each real input, with all weights equal to one.
    hits = []
    for pos in range(13):
        h = [sum(pos == i for i in (2*t, 2*t-3, 2*t-6)) for t in range(7)]
        hits.append(sum(h[t] + h[t-2] + h[t-4] > 0 for t in [5, 6]))
    return case("causal_support", "hard", prompt, (len(a & b), len(a | b)),
                (hits.count(2), len(hits) - hits.count(0)))


def tank():
    prompt = """
    A tank twin starts at 4 liters with the pump off. Each tick first
    drains 3 liters or all remaining water if less. It then adds 5 liters
    if the pump was on at the start of that tick. Finally it sets the pump
    for the next tick to on at levels of 2 liters or less, off at 8 liters
    or more, and otherwise leaves its state unchanged. After seven ticks,
    report final liters and number of ticks that added water. Reply only
    with two decimal integers separated by /, liters first.
    """
    level, pump, added = 4, False, 0
    for _ in range(7):
        level = max(0, level - 3) + 5 * pump
        added += pump
        if level <= 2:
            pump = True
        if level >= 8:
            pump = False
    # Exhaust all pump histories. Recover the water volume by mass balance.
    valid = []
    for flags in itertools.product((0, 1), repeat=7):
        water = 4
        previous = 0
        for flag in flags:
            if flag != (water < 3 or (water < 8 and previous)):
                break
            water += 5 * flag - min(water, 3)
            previous = flag
        else:
            valid.append((water, sum(flags)))
    require(len(valid) == 1, "tank: nonunique history")
    return case("tank_control", "medium", prompt, (level, added), valid[0])


def calibration():
    prompt = """
    A machine twin predicts sensor readings as y[t] = g*x[t-d] + b.
    Delay d is 0, 1, or 2 ticks. Gain g is 1 or 2. Offset b is an
    integer from 0 through 9. At ticks 0 through 6, x is respectively
    [3, 8, 5, 12, 7, 2, 9]. At ticks 2 through 6, recorded y is
    respectively [19, 16, 27, 17, 7]. Exactly one recorded y differs
    from the prediction. Find d, g, b, and the corrupted tick t.
    Reply only with four decimal integers in that order separated by /.
    """
    x = [3, 8, 5, 12, 7, 2, 9]
    y = dict(enumerate([19, 16, 27, 17, 7], 2))
    solutions = []
    for d, g, b in itertools.product(range(3), (1, 2), range(10)):
        wrong = [t for t, obs in y.items() if g*x[t-d]+b != obs]
        if len(wrong) == 1:
            solutions.append((d, g, b, wrong[0]))
    # Hold out each observation and solve the line using the first two inliers.
    fits = []
    for d, bad in itertools.product(range(3), y):
        times = [t for t in y if t != bad]
        i, j = times[:2]
        g = Fraction(y[i] - y[j], x[i-d] - x[j-d])
        offsets = {y[t] - g*x[t-d] for t in times}
        if g in (1, 2) and len(offsets) == 1:
            b = offsets.pop()
            if b in range(10) and y[bad] - g*x[bad-d] != b:
                fits.append((d, int(g), int(b), bad))
    require(len(solutions) == len(fits) == 1, "calibration: ambiguous")
    return case("sensor_calibration", "hard", prompt, solutions[0], fits[0])


def mix():
    prompt = """
    On 90 routine and 10 rare test cases, model M makes 9 routine errors
    and 4 rare errors. Model N makes 18 routine errors and 1 rare error.
    Deployment traffic is 60% routine and 40% rare. Assume each model's
    error rate within each group carries over exactly. Which model has
    the lower expected deployment error rate, and by how many percentage
    points? Reply only with the winning uppercase letter, a slash, and
    the decimal integer gap in percentage points.
    """
    rates = [60*Fraction(r, 90) + 40*Fraction(s, 10) for r, s in [(9,4), (18,1)]]
    gap = abs(rates[0] - rates[1])
    require(gap.denominator == 1 and gap > 0, "mix: invalid gap")
    # Reconstruct a 300-case deployment by replicating the test groups.
    totals = {"M": 2*9 + 12*4, "N": 2*18 + 12}
    return case("deployment_mix", "medium", prompt,
                ("MN"[rates.index(min(rates))], int(gap)),
                (min(totals, key=totals.get), Fraction(max(totals.values()) - min(totals.values()), 3)))


def stencil():
    prompt = """
    Four cells A, B, C, D initially hold [8, 2, 6, 4] from left to
    right. Fixed outside neighbors are 0 on the left and 10 on the
    right. Each sweep replaces each cell with the floor of the mean
    of its two immediate neighbors. The reference reads a snapshot
    taken at the start of each sweep. The implementation updates cells
    in place from A to D, reading current values. After two sweeps of
    each method, which cells differ between them? Reply only with their
    uppercase letters concatenated in alphabetical order.
    """
    ref = [0, 8, 2, 6, 4, 10]
    impl = ref[:]
    for _ in range(2):
        ref[1:5] = [(ref[i-1] + ref[i+1]) // 2 for i in range(1,5)]
        for i in range(1,5):
            impl[i] = (impl[i-1] + impl[i+1]) // 2
    diff = "".join(c for i, c in enumerate("ABCD", 1) if ref[i] != impl[i])
    def value(t, i, live):
        if not t or i in (0, 5):
            return [0, 8, 2, 6, 4, 10][i]
        return (value(t-1+live, i-1, live) + value(t-1, i+1, live)) // 2
    other = "".join(c for i,c in enumerate("ABCD", 1)
                    if value(2,i,False) != value(2,i,True))
    return case("in_place_update", "hard", prompt, (diff,), (other,))


def jobs():
    prompt = """
    Two identical robots each handle one job at a time. Jobs A through F
    last 3, 2, 4, 3, 2, 2 ticks respectively, each uninterrupted on one
    robot. A, B, C are ready at tick 0. D waits for A to finish, E for
    both A and B, F for both D and E. Starts must occur at integer ticks.
    Immediate handoffs and idling are allowed. Reply only with the minimum
    finish tick for all jobs, /, then the uppercase letters of jobs starting
    at 0 in every optimal schedule, alphabetically without spaces.
    """
    names = "ABCDEF"
    duration = dict(zip(names, (3,2,4,3,2,2)))
    deps = dict(zip(names, ("","","","A","AB","DE")))
    # Enumerate both machine queues. Left shifting a fixed pair of queues
    # gives its earliest possible finish; cyclic queue combinations fail.
    best = sum(duration.values())
    mandatory = set(names)
    for order in itertools.permutations(names):
        for split in range(7):
            edges = deps.copy()
            for q in (order[:split], order[split:]):
                for first, second in zip(q, q[1:]):
                    edges[second] += first
            done = {}
            while remaining := [j for j in names if j not in done
                                and all(p in done for p in edges[j])]:
                for j in remaining:
                    done[j] = duration[j] + max((done[p] for p in edges[j]), default=0)
            if len(done) == 6 and max(done.values()) <= best:
                if max(done.values()) < best:
                    best = max(done.values())
                    mandatory = set(names)
                # Reverse topological traversal computes the latest allowed
                # start of each job in this pair of optimal robot queues.
                latest = {}
                for j in reversed(done):
                    deadline = min((latest[k] for k in names if j in edges[k]), default=best)
                    latest[j] = deadline - duration[j]
                mandatory.intersection_update(j for j in names if latest[j] == 0)
    # Independent search over actual integer starts also covers voluntary
    # idle time. At most two overlapping intervals suffice on identical robots.
    def starts(limit, assigned, occupied, doubled):
        if len(assigned) == len(names):
            yield {j for j, start in assigned.items() if start == 0}
            return
        j = names[len(assigned)]
        earliest = max((assigned[p] + duration[p] for p in deps[j]), default=0)
        for t in range(earliest, limit - duration[j] + 1):
            mask = ((1 << duration[j]) - 1) << t
            if not mask & doubled:
                yield from starts(limit, {**assigned, j:t}, occupied | mask, doubled | (occupied & mask))
    limit = (sum(duration.values()) + 1) // 2
    while not (patterns := list(starts(limit, {}, 0, 0))):
        limit += 1
    common = "".join(sorted(set.intersection(*patterns)))
    require(common and best == limit, "jobs: invalid optimum")
    return case("robot_schedule", "hard", prompt,
                (best, "".join(sorted(mandatory))), (limit, common))


def paired():
    prompt = """
    On the same 120 labeled binary examples, the old classifier gets 89
    correct and the replacement gets 83 correct. They predict different
    labels on 24 examples. Each classifier always predicts exactly one
    of the two labels. How many old mistakes does the replacement fix,
    and how many previously correct predictions become wrong? Reply only
    with two decimal integers separated by /, fixes first and regressions
    second.
    """
    fixes = (24 + 83 - 89) // 2
    counts = []
    for both in range(121):
        lost, gained = 89 - both, 83 - both
        neither = 120 - both - lost - gained
        if min(lost, gained, neither) >= 0 and lost + gained == 24:
            counts.append((gained, lost))
    require(len(counts) == 1, "paired: ambiguous counts")
    return case("paired_outcomes", "medium", prompt, (fixes, 24-fixes), counts[0])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--check", action="store_true")
    group.add_argument("--score", metavar="FILE")
    args = parser.parse_args()
    cases = [weights(), support(), tank(), calibration(), mix(), stencil(), jobs(), paired()]
    require(len(set(c["kind"] for c in cases)) == 8, "duplicate kind")
    for level in ("medium", "hard"):
        require(sum(c["difficulty"] == level for c in cases) == 4, "difficulty count")
    data = (json.dumps(cases, ensure_ascii=True, indent=2) + "\n").encode("ascii")
    if not args.check and args.score is None:
        OUTPUT.write_bytes(data)
    require(OUTPUT.read_bytes() == data, "cases.json does not match the computed cases")
    if args.score is not None:
        answers = json.loads(sys.stdin.read() if args.score == "-" else Path(args.score).read_text(encoding="utf-8"))
        require(isinstance(answers, list) and len(answers) == len(cases)
                and all(isinstance(a, str) for a in answers), "expected eight answer strings")
        correct = [a.strip() == c["expected"] for a,c in zip(answers,cases)]
        print(json.dumps(dict(correct=sum(correct), total=len(cases), by_case=correct)))
    else:
        print(json.dumps(dict(verified=len(cases), medium=4, hard=4,
                              max_words=max(len(c["prompt"].split()) for c in cases),
                              max_chars=max(len(c["expected"]) for c in cases),
                              sha256=hashlib.sha256(data).hexdigest())))


if __name__ == "__main__":
    main()
