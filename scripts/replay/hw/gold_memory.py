"""New packet admission experiments with archived public evidence judgments.

    python3 -I -B scripts/replay/hw/gold_memory.py [--section wire|recent|roles]

Uses no message text, embeddings, model, network or personal files. Each offer is
an entire frozen retrieval packet. Selection cannot inspect labels, row IDs, groups,
question type, gold count, successful roles or prior scores. The gold evidence IDs
were resolved in the original grader, only its per-packet judgments are preserved.
"""
import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
import gzip
import hashlib
import json
from pathlib import Path
from statistics import fmean

REPLAY = Path(__file__).resolve().parent.parent
ARCHIVE = REPLAY.parents[1] / "data" / "replay"
WIRE_CAPS = tuple(range(1500, 8001, 500))
BODY_CAPS = (8000, 16000, 32000)
RETRIEVER = "mix-split"
METRICS = "public4/metrics.json"
TRANSFER = "public7/transfer.json"
LONG = "public10/evidence.json"
LOCOMO = "public11/external.json"


def check(ok, message):
    if not ok:
        raise ValueError(message)


def sha(payload):
    return hashlib.sha256(payload).hexdigest()


def archive(name):
    manifest = json.loads((ARCHIVE / "manifest.json").read_bytes())
    raw = gzip.decompress((ARCHIVE / (name + ".gz")).read_bytes())
    check(manifest[name] == [len(raw), sha(raw)], f"archive changed: {name}")
    return json.loads(raw)


@dataclass(frozen=True)
class Offer:
    tier: int       # nominal retrieval budget or number of complete sessions
    cost: int       # measured length of this whole packet
    units: int      # number of messages or sessions


@dataclass(frozen=True)
class Judgment:
    complete: int
    matched: int | None = None
    required: int | None = None


def admit(menu, cap):
    """Prefer the larger retrieval tier. Never use the length of a cut-off packet."""
    check(type(cap) is int and cap > 0, "invalid budget")
    check(len(set(x.tier for x in menu)) == len(menu), "duplicate tier")
    check(all(type(x) is Offer and all(type(v) is int and v > 0 for v in (x.tier, x.cost, x.units))
              for x in menu), "bad offer")
    return max((j for j, x in enumerate(menu) if x.cost <= cap),
               key=lambda j: menu[j].tier, default=None)


def freeze(offers, caps):
    """Finish all choices for all budgets before requesting the private score columns."""
    sizes = {len(menus) for menus in offers.values()}
    check(len(sizes) == 1 and next(iter(sizes)) > 0, "unmatched panels")
    decisions = {cap: {name: [admit(menu, cap) for menu in menus]
                       for name, menus in offers.items()} for cap in caps}
    # Include the actual available lengths in this reproducibility check.
    payload = json.dumps([offers, decisions], sort_keys=True,
                         default=lambda x: (x.tier, x.cost, x.units), separators=(",", ":"))
    return decisions, sha(payload.encode())


def score(menus, chosen, answers, groups, include):
    check(len(menus) == len(chosen) == len(answers) == len(groups) == len(include),
          "missing grade or decision")
    outcomes, tiers, clusters = [], Counter(), defaultdict(list)
    needed = matched = 0
    known = True
    for menu, index, gold, group, use in zip(menus, chosen, answers, groups, include):
        if not use:
            continue
        check(len(gold) == len(menu), "packet not graded")
        check(all(type(g.complete) is int and g.complete in (0, 1) for g in gold), "invalid grade")
        required = gold[0].required
        if required is None:
            known = False
        else:
            check(all(g.required == required and 0 <= g.matched <= required and
                      g.complete == int(g.matched == required) for g in gold), "inconsistent evidence")
            needed += required
        if index is None:
            ok, cost = 0, 0
            tiers["defer"] += 1
        else:
            g = gold[index]
            ok, cost = g.complete, menu[index].cost
            tiers[str(menu[index].tier)] += 1
            matched += g.matched or 0
        outcomes.append((ok, cost))
        clusters[group].append(ok)
    success = sum(a for a, _ in outcomes)
    n = len(outcomes)
    sent = n - tiers["defer"]
    return dict(n=n, groups=len(clusters), sent=sent, deferred=n-sent, tiers=dict(tiers),
                complete=success, sent_incomplete=sent-success, failed=n-success,
                macro_complete=fmean(fmean(g) for g in clusters.values()),
                all_complete_groups=sum(all(g) for g in clusters.values()),
                gold_utterances=needed if known else None, missing_utterances=needed-matched if known else None,
                spent=sum(cost for _, cost in outcomes),
                spent_on_incomplete=sum(cost for ok, cost in outcomes if not ok),
                eligible_for_total_cost=success == n), outcomes


def paired(left, right, groups):
    check(len(left) == len(right) == len(groups), "different questions")
    counts = Counter((a, b) for (a, _), (b, _) in zip(left, right))
    both = [(a, b) for (x, a), (y, b) in zip(left, right) if x and y]
    net = Counter()
    for (a, _), (b, _), group in zip(left, right, groups):
        net[group] += b-a
    return dict(gained=counts[0, 1], lost=counts[1, 0], neither=counts[0, 0],
                groups_better=sum(x > 0 for x in net.values()), groups_worse=sum(x < 0 for x in net.values()),
                groups_tied=sum(x == 0 for x in net.values()),
                both=len(both), baseline_cost_on_both=sum(a for a, _ in both),
                candidate_cost_on_both=sum(b for _, b in both),
                change_on_both=sum(b-a for a, b in both) if both else None)


def assess(offers, caps, baseline, judge, estimates=()):
    fixed, seal = freeze(offers, caps)
    # Only now open the grade side of the archived entries.
    answers, groups, include = judge()
    used_groups = [g for g, use in zip(groups, include) if use]
    report = {}
    for cap, plan in fixed.items():
        metrics, outcomes = {}, {}
        for name, choices in plan.items():
            metrics[name], outcomes[name] = score(offers[name], choices, answers[name], groups, include)
            if name in estimates:
                metrics[name]["eligible_for_total_cost"] = False
        eligible = [k for k, z in metrics.items() if z["eligible_for_total_cost"]]
        best = min((metrics[k]["spent"] for k in eligible), default=None)
        report[str(cap)] = dict(metrics=metrics, comparisons={
            name: paired(outcomes[baseline], x, used_groups)
            for name, x in outcomes.items() if name != baseline
        }, cost_winners=[k for k in eligible if metrics[k]["spent"] == best])
    return dict(plan_sha256=seal, baseline=baseline, caps=report)


def wire_panel(rows, locomo, conservative=False):
    """Use measured token lengths of the complete connected serialized strings."""
    def menu(row, field):
        if locomo:
            lengths = row["wire"]
            scores = row["scores"][RETRIEVER][0]
            tiers = (2000, 8000)
        else:
            lengths = [row["wire"][:2]]
            scores = [row["v"][RETRIEVER][1]]
            tiers = (8000,)
        check(len(lengths) == len(tiers) == len(scores), "incomplete wire panel")
        return [Offer(t, length[field], packet[3]) for t, length, packet in zip(tiers, lengths, scores)]

    offers = {label: [menu(row, i) for row in rows]
              for i, label in enumerate(("repeated", "grouped"))}

    def judge():
        answers = []
        for row in rows:
            if locomo:
                a, b = row["scores"][RETRIEVER]
                check(a == b, "locked LoCoMo packets differ under role reversal")
                answers.append([Judgment(t[0], t[1], row["gold"]) for t in a])
            else:
                packet = row["v"][RETRIEVER][1]
                answers.append([Judgment(packet[int(conservative)])])
        return dict.fromkeys(offers, answers), [r["group"] for r in rows], [
            locomo or conservative or r["eligible"] for r in rows]
    return assess(offers, WIRE_CAPS, "repeated", judge)


def expansions(rows):
    """Post-hoc attempts to avoid losing a previously available small-packet hit.

    Retain both complete packets only when their separate lengths sum to the
    budget or less. There are no surviving IDs for deduplication or proof of
    overlap. Two incomplete packets may be complementary, so score both bounds.
    """
    options = {k: [] for k in ("small", "largest", "fourfold", "both_lower", "both_upper")}
    for row in rows:
        a, b = row["scores"][RETRIEVER][0]
        one = Offer(2000, row["wire"][0][1], a[3])
        two = Offer(8000, row["wire"][1][1], b[3])
        joint = Offer(10000, one.cost + two.cost, one.units + two.units)
        options["small"].append([one])
        options["largest"].append([one, two])
        options["fourfold"].append([one, two] if two.units >= 4 * one.units else [one])
        for name in ("both_lower", "both_upper"):
            options[name].append([one, joint])

    def judge():
        answers = {k: [] for k in options}
        for j, row in enumerate(rows):
            a, b = row["scores"][RETRIEVER][0]
            required = row["gold"]
            low, high = max(a[1], b[1]), min(required, a[1] + b[1])
            first, second = [Judgment(t[0], t[1], required) for t in (a, b)]
            answers["small"].append([first])
            answers["largest"].append([first, second])
            answers["fourfold"].append([first, second][:len(options["fourfold"][j])])
            for label, hits in (("both_lower", low), ("both_upper", high)):
                answers[label].append([first, Judgment(int(required == hits), hits, required)])
        return answers, [r["group"] for r in rows], [True] * len(rows)

    result = assess(options, (6000, 7000, 7500, 8000), "small", judge, estimates=("both_upper",))
    result.update(
        caveat="Designed after seeing a regression. No independent tuning or validation group.",
        fourfold="Admit the 8000 tier only with at least four times as many utterances as the 2000 tier.",
        both="Send the 2000 tier first, then the entire 8000 tier only if both fit. Separate grouped strings, no deduplication or service overhead.",
        bounds="Union hits between max(a,b) and min(gold,a+b). Unknown overlap, not two separate policies.",
        minimum_joint_cost=min(m[1].cost for m in options["both_lower"]))
    for point in result["caps"].values():
        lower, upper = [point["metrics"][name] for name in ("both_lower", "both_upper")]
        check(lower["complete"] <= upper["complete"] and lower["spent"] == upper["spent"],
              "inconsistent union bounds")
        check(point["comparisons"]["both_lower"]["lost"] == 0, "protected small packet lost")
    return result


def regression_examples(rows):
    """Aggregate evidence for failures. Never include source, task IDs or text."""
    found = []
    for row in rows:
        a, b = row["scores"][RETRIEVER][0]
        if a[0] and not b[0]:
            found.append(dict(required=row["gold"], small_units=a[3], large_units=b[3],
                              small_hits=a[1], large_hits=b[1], lengths=row["wire"]))
    return found


def wire(metrics):
    lme, lm = archive(LONG), archive(LOCOMO)
    check(lme["winner"] == lm["winner"] == RETRIEVER and lme["caps"][1] == 8000
          and lm["caps"] == [2000, 8000], "retrieval settings changed")
    check(lme["lock"] == lm["lock"] == sha((REPLAY / "public_lock.json").read_bytes()),
          "retrieval lock changed")
    check(lm["code"] == sha((REPLAY / "public_external.py").read_bytes()), "LoCoMo grader changed")
    external = [row for group in lm["parts"] for row in group["rows"]]
    check(len(external) == len({(r["group"], r["i"]) for r in external}) == 1527,
          "duplicate or missing LoCoMo questions")
    development = {(r["i"], r["group"]) for r in metrics["rows"] if r["part"] == "dev"}
    check(len(lme["rows"]) == 86 and sum(r["eligible"] for r in lme["rows"]) == 79
          and {(r["i"], r["group"]) for r in lme["rows"]} == development,
          "unexpected LongMemEval panel")
    return dict(
        measurement="Connected o200k_base history strings only. Same selected utterances at a given tier.",
        policy="Largest frozen packet that fits, no truncation. LoCoMo offers 8000 then 2000, LongMemEval M only 8000.",
        grade="All marked utterances required. Conservative M additionally requires entire answer sessions missing marks.",
        locomo=wire_panel(external, True),
        expansions=expansions(external), regression_examples=regression_examples(external),
        longmem_m=wire_panel(lme["rows"], False),
        longmem_m_conservative=wire_panel(lme["rows"], False, True))


def recent(metrics):
    """An alternate objective, all gold SESSION IDs, using saved last-gold ranks."""
    rows = [r for r in metrics["rows"] if r["part"] == "test"]
    check(all(r["count"] >= 10 for r in rows), "fewer than ten sessions")
    methods = ("recent", "bm", "dense")
    offers = {m: [[Offer(5, row["doc"][m][2], 5), Offer(10, row["doc"][m][3], 10)]
                  for row in rows] for m in methods}

    def judge():
        grades = {m: [[Judgment(int(row["doc"][m][1] <= k)) for k in (5, 10)] for row in rows]
                  for m in methods}
        return grades, [row["group"] for row in rows], [True] * len(rows)

    return dict(measurement="LongMemEval S. Sum of body lengths, without date, role or request overhead.",
                policy="Ten whole sessions if they fit, else five, else defer.",
                grade="Last required session rank at most the selected count. This is session recall, not marked utterance recall.",
                results=assess(offers, BODY_CAPS, "recent", judge))


def role_panel(rows, tier, conservative):
    """A new count-based choice among three equal-budget frozen retrieval packets."""
    names = ("turn-dense", "turn-mix", "roles")
    cap = (2000, 8000)[tier]
    scores = [row["tagged"]["scores"] for row in rows]
    offers = {m: [[Offer(cap, row[m][tier][2], row[m][tier][3])] for row in scores] for m in names}
    chosen = [max(names, key=lambda m: offers[m][j][0].units) for j in range(len(rows))]
    offers["most_rows"] = [offers[m][j] for j, m in enumerate(chosen)]

    def judge():
        answers = {m: [[Judgment(row[m][tier][int(conservative)])] for row in scores] for m in names}
        answers["most_rows"] = [answers[m][j] for j, m in enumerate(chosen)]
        return answers, [r["group"] for r in rows], [conservative or r["eligible"] for r in rows]

    return dict(assess(offers, (cap,), names[0], judge), chosen_on_all=dict(Counter(chosen)))


def roles(metrics):
    transfer = archive(TRANSFER)
    check(transfer["lock"] == metrics["lock"] and transfer["budgets"][:2] == [2000, 8000],
          "LongMemEval S/M locks differ")
    source = {(r["i"], r["group"]) for r in metrics["rows"] if r["part"] == "test"}
    check(len(transfer["rows"]) == len(source) == 201 and
          source == {(r["i"], r["group"]) for r in transfer["rows"]}, "S/M split mismatch")
    result = dict(
        measurement="Sum of tagged record lengths. S and M share the same 201 questions.",
        policy="Select the most utterances among dense, user +0.25 and half per role. Ties in that order.",
        grade="All marked utterances. Conservative also requires entire answer sessions without marks.")
    for side in ("S", "M"):
        rows = [dict(x[side], group=x["group"]) for x in transfer["rows"]]
        result[side] = {str(cap): {name: role_panel(rows, index, strict)
                                   for name, strict in (("marked", False), ("conservative", True))}
                        for index, cap in enumerate((2000, 8000))}
    return result


def run(section="all"):
    check(section in ("all", "wire", "recent", "roles"), "unknown section")
    metrics = archive(METRICS)
    check(metrics["lock"] == sha((REPLAY / "public3" / "locked.json").read_bytes())
          and metrics["code"] == sha((REPLAY / "public_grade.py").read_bytes()), "S grader changed")
    groups = defaultdict(set)
    for row in metrics["rows"]:
        groups[row["part"]].add(row["group"])
    check(len(groups) == 3 and sum(map(len, groups.values())) == len(set.union(*groups.values())) == 452,
          "development and evaluation share a question group")
    result = dict(
        schema="hw.gold_memory.v1", model_calls=0, previously_unseen_groups=0,
        longmem_split_groups={k: len(v) for k, v in groups.items()},
        limits=[
            "Post-hoc use of previously inspected public packets. No new independent trial.",
            "Wire uses M development questions and LoCoMo. Recent and roles use the earlier held-out LongMemEval questions, now reviewed.",
            "Question-level counts include dependent examples. Macro rates weight each original group equally.",
            "Per-packet gold judgments are archived. Individual evidence IDs and ranked utterances are unavailable.",
            "Selection uses lengths, tier and utterance counts only. No re-ranking or re-tokenization.",
            "Not answer accuracy, service token usage, or a compressed-summary fidelity test.",
            "Defer counts as failure. Cost comparisons require all evidence, paired costs condition on joint success.",
        ])
    if section in ("wire", "all"):
        result["wire"] = wire(metrics)
    if section in ("recent", "all"):
        result["recent"] = recent(metrics)
    if section in ("roles", "all"):
        result["roles"] = roles(metrics)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--section", choices=("wire", "recent", "roles", "all"), default="all")
    print(json.dumps(run(parser.parse_args().section), sort_keys=True, allow_nan=False, indent=2))
