"""Prefix forecast for the next request given an observed or simulated prior input.

The model takes only the previous request length. It never sees the current usage,
new user text, actual task outcome or the new cache counter at prediction time.
"""
from __future__ import annotations
from collections import Counter, defaultdict
from statistics import median
import sys
import json

if __package__:
    from . import archive, forecast as f
else:
    import archive, forecast as f

THRESHOLD = 1024
PRIMARY = ("bbh","files","A","B")


def predict(previous, *, overhead=3, threshold=THRESHOLD, lost=False):
    if previous is None or lost:
        return 0
    if min(previous,overhead,threshold)<0:
        raise ValueError("negative length")
    stable = max(0,previous-overhead)
    return stable if stable>=threshold else 0


def transitions(rows):
    previous = None
    for i,row in enumerate(rows):
        if not row["events"]:
            previous = None  # never fill an unmetered gap
        for j,(fresh,cache,out) in enumerate(row["events"]):
            if previous is not None:
                yield previous,cache,i+1,j+1,bool(not j and row.get("resume"))
            previous = fresh+cache


def training(short,panels=PRIMARY):
    return [pair for panel in panels for arm,rows in short[panel].items()
            if arm not in ("cli","trim5") for pair in transitions(rows)]


def estimate(pairs):
    hits = [p-c for p,c,*_ in pairs if c>0]
    if not hits:
        raise ValueError("no stable-prefix observation")
    return int(median(hits))


def stats(pairs,overhead,threshold=THRESHOLD):
    points = [(predict(p,overhead=overhead,threshold=threshold),c) for p,c,*_ in pairs]
    err = [pred-y for pred,y in points]
    return dict(n=len(pairs),hits=sum(y>0 for _,y in points),predicted_hits=sum(p>0 for p,_ in points),
                hit_false_positives=sum(p>0 and y==0 for p,y in points),
                hit_false_negatives=sum(p==0 and y>0 for p,y in points),
                amount_exact=sum(e==0 for e in err),absolute=sum(abs(e) for e in err),
                actual=sum(y for _,y in points),predicted=sum(p for p,_ in points),
                max_error=max(map(abs,err),default=None),mae=sum(map(abs,err))/len(err) if err else None)


def evaluate(data):
    pairs = training(data["short"])
    overhead = estimate(pairs)
    if overhead!=3:
        raise ValueError("calibration drift")
    by_arm = {}
    flat = []
    for arm,session in data["long"].items():
        if arm in ("cli","hand"):
            continue
        if any(not row["events"] for row in session["rows"]):
            raise ValueError("incomplete long control")
        series = list(transitions(session["rows"]))
        by_arm[arm] = stats(series,overhead)
        flat += series
    external = [pair for panel,by_arm2 in data["short"].items() if panel not in PRIMARY
                for name,rows in by_arm2.items() if name!="cli" for pair in transitions(rows)]
    stream = dict(user_followup=[p for p in flat if p[3]==1 and not p[4]],
                  within_turn=[p for p in flat if p[3]>1],just_resumed=[p for p in flat if p[4]])
    return dict(overhead=overhead,threshold=THRESHOLD,train=stats(pairs,overhead),
                train_offset_counts=dict(Counter(str(p-c) for p,c,*_ in pairs if c)),
                external=stats(external,overhead),long=stats(flat,overhead),by_arm=by_arm,
                by_request={k:stats(g,overhead) for k,g in stream.items()},
                stress={str(t):stats(pairs,overhead,t) for t in (0,960,1024,1088,1152)},
                ever_used_current_events_as_features=False,whole_session_prediction=False)


if __name__=="__main__":
    if sys.argv[1:]==["--train"]:
        pairs = training(archive.ledger()["short"])
        print(json.dumps(stats(pairs,estimate(pairs))))
    elif sys.argv[1:]==["--audit"]:
        print(json.dumps(evaluate(archive.ledger()),indent=1))
    else:
        raise SystemExit("choose --train or --audit")
