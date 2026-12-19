"""One virtual hour. Call-level cache replay, without network or inference."""
import json
import random
import sys
from dataclasses import dataclass
from pathlib import Path
from statistics import median

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from hw2.prefix import predict


def load(name):
    return json.loads((HERE / name).read_bytes())


def require(condition, message):
    if not condition:
        raise ValueError(message)


ARMS = ("cli", "base", "v2")
FACTS = load("calibration.json")
TRIALS = load("../loadout/results.json")["runs"]
LOW = TRIALS["main"]
LONG = load("../numeric.json")["long"]
LENGTHS = load("lengths.json")
Q = [n for block in LENGTHS["turns"] for n in block]
CHECKPOINTS = (1, 2, 8, 10, 20, 50, 100, 200, 250, 300, 400, 500)
SCENARIOS = ("mixed", "one_job", "heavy")
SHORT_LENGTHS = {"main": (35, 84, 41, 79, 85, 54, 68, 59), "search": (7, 39)}
FEES = ("fresh", "cache", "output", "net", "gross", "calls", "tools")


def calibration(arm):
    """Pair the same user turns and the actual file-result call, including the prior output."""
    low = LOW[arm][:3]
    live = FACTS["live"][arm]
    require([r["task"] for r in low] == [r["task"] for r in live], "unmatched pilot questions")
    require(all(u["answer"] == v["answer"] and u["tools"] == v["tools"]
                for u, v in zip(low, live, strict=True)), "unmatched pilot outcomes")
    events = [c for r in live for c in r["calls"]]
    gaps = [sum(prev[:2]) - curr[1] for prev, curr in zip(events, events[1:])]
    require(len(gaps) == 3 and len(set(gaps)) == 1, "inconsistent measured cache tail")
    gap = gaps[0]
    require(all(r[1] == 0 for r in (events[0], low[0]["calls"][0])), "expected cold pilot")
    # Low CLI used one additional model call before reading. Align the last
    # two requests of the file turn with the actual tool and its result.
    def change(prev, curr, prev0, curr0):
        return curr[0] - curr0[0] - (prev[2] - prev0[2]) - (gap - 3)
    user = [change(live[i-1]["calls"][-1], live[i]["calls"][0],
                   low[i-1]["calls"][-1], low[i]["calls"][0]) for i in (1, 2)]
    tool = change(*live[1]["calls"][-2:], *low[1]["calls"][-2:])
    require(user[0] == user[1], "unstable measured user overhead")
    return dict(gap=gap, add_user=user[0], add_tool=tool,
                start=events[0][0] + Q[0] - LENGTHS["sensor_tokens"],
                net=sum(f + o for f, c, o in events),
                output_offset=int(median([v["calls"][-1][2] - u["calls"][-1][2]
                                          for u, v in zip(low, live, strict=True)])))


COEF = {name: calibration(name) for name in ARMS}


@dataclass(frozen=True)
class Step:
    """First call takes an absolute input size. All later calls take context growth."""
    turn: int
    growth: int
    output: int
    tools: int
    gap: int


def long_rows(arm):
    return LONG["cli" if arm == "cli" else "pi"]["rows"]


def repeat_short(suite, arm, length=500, fixed_pi=False, persistent=True):
    """Extend the 8- and 2-turn templates with equal-length new items in a single session.

    The 6-token transition residual holds on every measured low user boundary.
    Keep the tool declaration once. The optional matched-output run prevents
    differences of a few output tokens from getting repeated as an optimization.
    """
    require(suite in SHORT_LENGTHS and arm in ARMS and arm in TRIALS[suite], "unobserved arm")
    rows = TRIALS[suite][arm]
    q = SHORT_LENGTHS[suite]
    coef = COEF[arm]
    prev_out = 0
    for i in range(length):
        idx = i % len(q)
        r = rows[idx]
        events = r["calls"]
        if suite == "search" and i >= len(q) and r["tools"][:1] == ["load_tools"]:
            events = events[-2:]
        for k, (f, cached, output) in enumerate(events):
            if i == k == 0:
                growth = f + cached + (coef["start"] - Q[0] + LENGTHS["sensor_tokens"] - LOW[arm][0]["calls"][0][0]
                                        if persistent else 0)
            elif k:
                growth = f + cached - sum(events[k-1][:2]) + (coef["add_tool"] if persistent else 0)
            else:
                growth = q[idx] + prev_out + 6 + (coef["add_user"] if persistent else 0)
            if fixed_pi and suite == "main" and arm == "v2":
                output = LOW["base"][idx]["calls"][k][2]
            prev_out = output
            # One CLI turn has an intermediate response without a tool.
            used = min(len(r["tools"]), len(events)-1) if k == 0 else 0
            yield Step(i+1, growth, output, used, coef["gap"] if persistent else 3)


def historical(arm):
    prev = None
    tape = []
    for turn in long_rows(arm):
        calls = []
        for fresh, cache, output in turn["events"]:
            size = fresh + cache
            if prev is not None:
                require(cache == predict(prev), "original 100-turn cache mismatch")
            calls.append((size if prev is None else size - prev, output))
            prev = size
        require(len(calls) == 1 + turn["tools"], "ambiguous original tool sequence")
        tape.append(calls)
    return tape


HISTORY = {name: historical(name) for name in ARMS}


def schedule(observed=100, length=500, seed=None):
    """Do not replay the one-time initial block. Draw whole 10-turn blocks in pairs across arms."""
    require(20 <= observed <= 100 and observed <= length <= 500 and
            length % 10 == observed % 10 == 0, "invalid block range")
    rng = random.Random(seed)
    mapping = list(range(observed))
    for i in range((length - observed)//10):
        block = 1 + i % (observed//10 - 1) if seed is None else rng.randrange(1, observed//10)
        mapping.extend(range(block*10, block*10 + 10))
    return mapping


def mixed(arm, mapping, persistent=True, extra=0):
    """Replay identical task positions. No repeated start fee, inferred lookup wins or quality labels."""
    coef = COEF[arm]
    previous_extra = 0
    for index, src in enumerate(mapping):
        calls = HISTORY[arm][src]
        for j, (growth, out) in enumerate(calls):
            if index == j == 0:
                if persistent:
                    growth = coef["start"]
            else:
                if not j:
                    growth += Q[index] - Q[src]
                if persistent:
                    growth += coef["add_tool" if j else "add_user"]
                growth += previous_extra
            final = j == len(calls) - 1
            previous_extra = extra if final else 0
            yield Step(index+1, growth, out + previous_extra, int(not final),
                       coef["gap"] if persistent else 3)


def terminal_bank():
    """Pool observed tool-return sizes. Exclude Pi's original one-off loader.
    Both engines get exactly the same stress inputs. No original solutions are replayed.
    """
    bank = []
    for pair in load("../matched.json")["terminal"]:
        for engine in ("cli", "pi"):
            trial = pair[engine]
            events = trial["events"][trial["loads"]:]
            require(len(events) == trial["shell"] + 1, "ambiguous terminal calls")
            for prev, curr in zip(events, events[1:]):
                bank.append((sum(curr[:2])-sum(prev[:2]), prev[2]))
    return bank


HEAVY = terminal_bank()


def job(arm, length=500, heavy=False, seed=None, extra=0):
    """One user request, N model calls, N-1 observations. Fixed work, not a completion forecast."""
    coef = COEF[arm]
    first, second = LOW["base"][1]["calls"]
    unit = (sum(second[:2]) - sum(first[:2]), first[2])
    bank = HEAVY if heavy else [unit]
    rng = random.Random(seed)
    growth = coef["start"]
    for i in range(length):
        final = i == length-1
        taken, out = bank[i % len(bank)] if seed is None else rng.choice(bank)
        output = FACTS["live"]["v2"][1]["calls"][-1][2] if final else out + extra
        yield Step(i+1, growth, output, int(not final), coef["gap"])
        growth = taken + coef["add_tool"] + extra


def steps(scenario, arm, seed=None, extra=0):
    require(scenario in SCENARIOS and arm in ARMS, "unknown scenario or arm")
    if scenario == "mixed":
        return mixed(arm, schedule(seed=seed), extra=extra)
    return job(arm, heavy=scenario == "heavy", seed=seed, extra=extra)


def hit(cache, fresh):
    return round(100*cache/(fresh+cache), 6) if fresh+cache else None


def replay(stream, *, threshold=360000, capacity=400000, cold_at=(), initial_cache=0,
           summary_price=371, keep=20, marks=CHECKPOINTS, calibration_gap=None):
    """Simulate the meter. Post-fold summary and last K complete units are reread cold.
    We do not charge an unknown model fee to write a summary. Use a common rule across engines.
    """
    require(0 < threshold < capacity and 0 < keep and summary_price >= 0, "invalid compression settings")
    fresh = cache = output = tools = prev = folds = peak = calls = first_net = 0
    delta = []
    saved, cuts = {}, []
    last_turn, start = 0, 0
    first_fresh = 0
    for row in stream:
        turn = row.turn
        require(row.growth >= 0 and row.output >= 0 and turn in (last_turn, last_turn+1) and turn >= 1,
                "nonmonotone workload")
        boundary = turn != last_turn
        if boundary:
            delta.append(0)
            last_turn = turn
        cold = boundary and turn in cold_at
        if not calls:
            start = row.growth
            size = start
            used = initial_cache
            require(0 <= used <= size, "invalid initial cache")
            first_fresh = size - used
            first_net = first_fresh + row.output
        else:
            if boundary and prev >= threshold:
                require(turn > keep+1, "insufficient compression history")
                old = turn - 1 - keep
                # Same size convention as HW1, 371 tokens per 100 older units.
                memo = (old*summary_price+99)//100
                prev = start + sum(delta[-keep-1:-1]) + memo
                require(prev < threshold, "fold fails to release context")
                cold = True
                cuts.append(turn)
                folds += 1
            gap = row.gap if calibration_gap is None else calibration_gap
            used = predict(prev, overhead=gap, lost=cold)
            size = prev + row.growth
            delta[-1] += row.growth
        require(size <= capacity and used <= size, "capacity or cache bound")
        fresh += size - used
        cache += used
        output += row.output
        tools += row.tools
        peak = max(peak, size)
        prev = size
        calls += 1
        # A unit may contain several calls. Keep only the last cumulative snapshot per unit.
        if turn in marks:
            saved[turn] = dict(fresh=fresh, cache=cache, output=output, net=fresh+output,
                gross=fresh+cache+output, input_now=size, peak=peak, calls=calls, tools=tools,
                folds=folds, hit_pct=hit(cache,fresh), first=first_net, later=fresh+output-first_net,
                later_hit_pct=hit(cache-initial_cache,fresh-first_fresh))
    require(last_turn in saved, "missing final checkpoint")
    return dict(series=saved, end=saved[last_turn], fold_at=cuts)
