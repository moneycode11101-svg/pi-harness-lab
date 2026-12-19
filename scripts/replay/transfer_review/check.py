"""공개 검색 결과의 저장된 수치만 표준 라이브러리로 대조한다."""
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

if not __debug__:
    raise RuntimeError("검산에는 Python 기본 모드가 필요합니다.")

root = Path(__file__).resolve().parent.parent


def digest(name):
    return hashlib.sha256((root / name).read_bytes()).hexdigest()


meta, enc, split, lock, grade = [
    json.loads((root / f"public{n}" / f"{name}.json").read_bytes())
    for n, name in enumerate(("public", "encoder", "index", "locked", "metrics"))
]
assert enc["code"] == digest("public_encoder.py")
assert split["version"] == digest("public_index.py")
assert lock["code"] == digest("public_tune.py") and lock["index"] == split["dataset"]
assert grade["code"] == digest("public_grade.py")
assert grade["lock"] == digest("public3/locked.json")
assert f"EXPECTED='{grade['lock']}'" in (root / "public_grade.py").read_text()
assert lock["budgets"] == [2000, 8000, 16000, 32000]
assert lock["docs"]["policy"] == ["raw", [0, 0, 0, 0, 1, 0, 0, 0]]
assert lock["turns"]["policy"] == ["single", [0, 1, 0, 0.25]]

rows = grade["rows"]
assert sorted(r["i"] for r in rows) == list(range(meta["success"]))
assert Counter(r["part"] for r in rows) == split["counts"]
assert Counter(r["part"] for r in rows if r["eligible"]) == split["flags"]
assert Counter(str(r["gold"]) for r in rows) == meta["n_gold"]
assert Counter(r["kind"] for r in rows) == meta["types"]
assert sum(r["flag_total"] for r in rows) == meta["flags"]["True"]
assert sum(r["count"] for r in rows) == meta["sessions"]
assert sum(r["duplicated"] for r in rows) == meta["multi_ids"]
groups = defaultdict(list)
for r in rows:
    groups[r["group"]].append(r)
    assert 0 <= r["user_flags"] <= r["flag_total"]
    assert r["doc"]["blend"] == r["doc"]["dense"]
    assert r["eligible"] == bool(r["turn"])
    assert len({doc[-1] for doc in r["doc"].values()}) == 1
    total = r["doc"]["dense"][-1]
    for first, last, five, ten, _ in r["doc"].values():
        assert 1 <= first <= last <= r["count"] and last - first + 1 >= r["gold"]
        assert (first == last) == (r["gold"] == 1)
        assert 0 <= five <= ten <= total
    for points in r["turn"].values():
        assert len(points) == 4
        for (hit, n, flags, cost, kept), budget in zip(points, lock["budgets"]):
            assert flags == r["flag_total"] >= r["gold"] > 0
            assert 0 <= n <= min(flags, kept) and hit == int(n == flags)
            assert 0 <= cost <= min(total, budget)
assert len(groups) == split["groups"] and max(map(len, groups.values())) == split["largest"]
for group in groups.values():
    seed = "jem-eval-2026-12-" + str(min(r["i"] for r in group))
    bucket = int.from_bytes(hashlib.sha256(seed.encode()).digest(), "big") % 5
    assert {r["part"] for r in group} == {("train", "train", "dev", "test", "test")[bucket]}


def doc_key(data, method):
    docs = [r["doc"][method] for r in data]
    return [-sum(d[1] <= k for d in docs) for k in (5, 10)] + [sum(d[2] for d in docs)]


dev = [r for r in rows if r["part"] == "dev"]
docs, turns = lock["docs"], lock["turns"]
for key in ("bm", "user", "dense"):
    assert doc_key(dev, key) == docs["dev"][key]
assert docs["winner"] == min(docs["dev"], key=docs["dev"].get) == "dense"
assert docs["policy"] == docs["candidates"][docs["winner"]]
assert turns["winner"] == min(range(len(turns["dev"])), key=turns["dev"].__getitem__) == 0
assert turns["policy"] == turns["candidates"][0]
for side in ("train", "dev"):
    for j, name in enumerate(("turn-mix", "pair-mix")):
        marks = [r["turn"][name][1] for r in rows if r["eligible"] and r["part"] == side]
        assert [-sum(m[0] for m in marks), -sum(m[1] for m in marks),
                sum(m[3] for m in marks)] == turns[side][j]


def paired(data, diff):
    # 같은 묶음은 함께 부호를 뒤집는다. 교환 가능하다고 가정한 양측 참고치.
    by_group = Counter()
    for r in data:
        by_group[r["group"]] += diff(r)
    outcomes = Counter(diff(r) for r in data)
    dist = Counter({0: 1})
    for value in filter(bool, by_group.values()):
        nxt = Counter()
        for x, n in dist.items():
            nxt[x + value] += n
            nxt[x - value] += n
        dist = nxt
    delta = abs(sum(by_group.values()))
    p = sum(n for x, n in dist.items() if abs(x) >= delta) / sum(dist.values())
    return dict(won=outcomes[1], lost=outcomes[-1], tied=outcomes[0], group_flip_p=p)


def documents(data):
    return dict(n=len(data), bm=sum(r["doc"]["bm"][1] <= 5 for r in data),
                dense=sum(r["doc"]["dense"][1] <= 5 for r in data),
                infeasible=sum(r["gold"] > 5 for r in data))


def evidence(data, j):
    def metric(r, method):
        return r["turn"]["turn-" + method][j]
    result = {"n": len(data)}
    for name in ("dense", "mix"):
        marks = [metric(r, name) for r in data]
        result[name] = dict(success=sum(m[0] for m in marks),
                            messages=round(mean(m[4] for m in marks), 2))
    result.update(paired(data, lambda r: metric(r, "mix")[0] - metric(r, "dense")[0]))
    return result


test = [r for r in rows if r["part"] == "test"]
known = [r for r in test if r["eligible"]]
missing = [r for r in test if not r["eligible"]]
roles = {"user_only": [r for r in known if r["user_flags"] == r["flag_total"]],
         "non_user_only": [r for r in known if r["user_flags"] == 0],
         "mixed": [r for r in known if 0 < r["user_flags"] < r["flag_total"]]}
assert sum(map(len, roles.values())) == len(known)
summary = dict(
    groups=len({r["group"] for r in test}),
    eligible_groups=len({r["group"] for r in known}),
    docs_at_5={"all": documents(test), "eligible": documents(known),
               "ineligible": documents(missing),
               "no_duplicates": documents([r for r in test if not r["duplicated"]]),
               "dense_vs_bm": paired(test, lambda r: int(r["doc"]["dense"][1] <= 5)
                                      - int(r["doc"]["bm"][1] <= 5))},
    excluded=Counter(r["kind"] for r in missing),
    user_flags=sum(r["user_flags"] for r in known),
    all_flags=sum(r["flag_total"] for r in known),
    by_budget={b: evidence(known, j) for j, b in enumerate(lock["budgets"])},
    by_role={b: {k: evidence(v, j) for k, v in roles.items()}
             for j, b in enumerate(lock["budgets"][:2])},
    no_duplicates_8000=evidence([r for r in known if not r["duplicated"]], 1))
print(json.dumps(summary, indent=2))
