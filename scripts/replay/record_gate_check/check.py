"""Offline count audit and bounded state exploration. No lab module imports."""
from collections import Counter
from itertools import permutations, product
from pathlib import Path
import json

ROOT = Path(__file__).resolve().parent.parent


def load(name):
    return json.loads((ROOT / (name + ".json")).read_bytes())


def verify(condition, message):
    if not condition:
        raise ValueError(message)


def counts():
    scope, order = load("scope"), load("ordering")
    arms = [a["rows"] for a in load("numeric")["long"].values()
            if all(r["events"] for r in a["rows"])]
    verify(len(arms) == 9, "unexpected arm count")
    verify(order["scope_lock"] == scope["lock"], "scope ID mismatch")
    pairs = [Counter((r[i+1]["value"], r[i+3]["value"])
                     for r in arms for i in indices)
             for indices in (range(0, 80, 10), range(80, 100, 10))]
    verify(pairs == [{(1, 1): 71, (0, 0): 1}, {(1, 1): 18}], "source bits changed")
    result = {"source_pairs": [{str(k): v for k, v in p.items()} for p in pairs]}

    # One refresh + six pairs of probes, plus two extra reads for shift.
    # Each omitted axis aliases one pair. No shifted refresh actually failed.
    for label, batch in (("fit", pairs[0]), ("test", pairs[1]), ("shift", pairs[1])):
        n = 2 * sum(batch.values())
        failures = sum((2 - sum(k)) * v for k, v in batch.items())
        extra = n if label == "shift" else 0
        q = 13*n + 2*extra
        expected = {"global": 6*n + failures + extra, "version": 4*n + failures,
                    "namespaced": failures, "decline_all": 13*n - 7*failures, "selected": 0}
        rows = scope[label]
        verify({k: (v["queries"], v["errors"]) for k, v in rows.items()} ==
               {k: (q, e) for k, e in expected.items()}, label)
        result[label] = dict(bits=n, failures=failures, queries=q, errors=expected)

    # A missing key field scores once in its own pair. Missing invalidation
    # scores once per failed refresh. These cases use disjoint stores.
    fields = ("profile", "login_epoch", "project", "tab", "version", "phase")
    loss = {field: result["fit"]["bits"] for field in fields}
    loss["invalidate"] = result["fit"]["failures"]
    verify(loss == scope["negative"], "single omissions")
    winners = [mask for mask in range(128)
               if not sum(cost for i, cost in enumerate(loss.values()) if not mask & (1 << i))]
    verify(winners == [scope["search"]["mask"]] == [127], "fit winner")
    result["fit"]["zero_error_masks"] = winners

    # a,b = first and second result of slot 1. c,d = slot 2.
    # e = other tab. u,v = empty slots. A query token names the expected source.
    probes = {"training": [("ac", "ac"), ("ba", "b")],
              "combine": [(p, "bcu") for p in permutations("abc")],
              "fresh": [(p, "bdev") for p in ("bdeaac", "ebcadc", "daecba")]}
    for label, cases in probes.items():
        batch = pairs[0 if label == "training" else 1]
        rows = order["groups"][label]
        errors = {}
        for mode in ("previous", "slot", "sequence", "both"):
            expected = replay(cases, batch, mode)
            verify(expected == rows[mode], (label, mode, expected))
            errors[mode] = expected["wrong"]
        result[label] = dict(schedules=len(cases), pairs=sum(batch.values()),
                             queries=expected["queries"], errors=errors)
    return result


def replay(cases, batch, mode):
    # Rank eligible deliveries offline per query, without mutable routing state.
    def address(token):
        tab = token in "ev"
        slot = dict(a=1, b=1, c=2, d=2, e=1, u=3, v=2)[token]
        return (tab, slot) if mode in ("slot", "both") else tab

    def rank(token):
        return mode in ("sequence", "both") and token in "bd"

    score = dict(queries=0, delivered=0, withheld=0, wrong=0,
                 false_answer=0, miss=0, misattributed=0)
    for (ok, _), n in batch.items():
        empty = {None, "u", "v", "d"} if ok else {None, "u", "v", "d", "b"}
        for arrivals, questions in cases:
            for question in questions:
                candidates = (x for x in reversed(arrivals) if address(x) == address(question))
                winner = max(candidates, key=rank, default=None)
                got = None if winner in empty else winner
                want = None if question in empty else question
                score["queries"] += n
                if got == want:
                    score["withheld" if got is None else "delivered"] += n
                else:
                    score["wrong"] += n
                    score["false_answer" if want is None else
                          "miss" if got is None else "misattributed"] += n
    return score


# +i starts a request, -i completes it. Two requests for A, one for B.
# A and B either differ in a visible field or collide on all six fields + slot.
def prefixes():
    for length in range(7):
        for trail in permutations((1, -1, 2, -2, 3, -3), length):
            if all(-i in trail[:j] for j, i in enumerate(trail) if i < 0):
                yield trail


def task_of(i):
    return "A" if i in (1, 2) else "B"


def read(trail, values, task, *, separate, on_start):
    # Simulate the strongest policy or the variant that clears on start.
    memory, serial = {}, {}
    for tick, event in enumerate(trail):
        request = abs(event)
        key = task_of(request) if separate else "*"
        if event > 0:
            serial[request] = tick
            if on_start:
                memory[key] = (tick, None)
        elif serial[request] >= memory.get(key, (-1, None))[0]:
            memory[key] = (serial[request], values[request])
    return memory.get(task if separate else "*", (-1, None))[1]


def oracle(trail, values, task, latest_started):
    # Reverse issue order, independent of the store and its update rule.
    for request in reversed(trail):
        if request < 0 or task_of(request) != task:
            continue
        if -request in trail:
            return values[request]
        if latest_started:
            return None
    return None


def explore():
    designs = {
        "completed": (True, False, False),
        "task_alias": (False, False, False),
        "pending": (True, False, True),
        "task_and_start_gate": (True, True, True),
    }
    out = {k: dict(probes=0, wrong=0) for k in designs}
    for trail in prefixes():
        for bits in product((1, 0), repeat=3):
            values = {i: i if bits[i-1] else None for i in (1, 2, 3)}
            for task in ("A", "B"):
                for name, (separate, on_start, latest_started) in designs.items():
                    truth = oracle(trail, values, task, latest_started)
                    actual = read(trail, values, task, separate=separate, on_start=on_start)
                    row = out[name]
                    row["probes"] += 1
                    if actual != truth:
                        row["wrong"] += 1
                        row.setdefault("shortest", dict(events=trail, outcomes=values,
                                                       read=task, want=truth, got=actual))
    for name, row in out.items():
        length = {"task_alias": 2, "pending": 3}.get(name)
        verify((not row["wrong"]) if length is None else
               len(row["shortest"]["events"]) == length, name)
    return out


if __name__ == "__main__":
    print(json.dumps({"recount": counts(), "synthetic": explore()}, indent=2))
