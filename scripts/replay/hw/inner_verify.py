"""Check frozen numerical results, including full CPU/GPU parity when provided."""
import argparse
import hashlib
import json
from pathlib import Path

if __package__:
    from . import inner as h
else:
    import inner as h


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def semantic(obj):
    if isinstance(obj, dict):
        skip = {"device", "gpu_compared", "kernel_s", "replay_s", "replay_wall_s",
                "wall_s", "setup_wall_s"}
        return {key: semantic(value) for key, value in obj.items() if key not in skip}
    if isinstance(obj, list):
        return [semantic(v) for v in obj]
    return obj


def verify(path, cpu=None):
    raw = json.loads(path.read_bytes())
    lock = path.with_suffix(".lock.json")
    frozen = json.loads(lock.read_bytes())
    if sha(lock) != raw["lock"] or h.digest(frozen) != raw["lock"]:
        raise ValueError("lock digest mismatch")
    for name, value in raw["sources"].items():
        if name != "inner.py" and name not in {
            "engine.py", "scenario.py", "search.py", "packs.py", "scoring.py",
            "oracle.py", "replay.cu", "numeric.json"
        }:
            raise ValueError("unknown input")
        source = Path(h.__file__) if name == "inner.py" else h.ROOT / name
        if sha(source) != value:
            raise ValueError("source changed: " + name)
    if set(raw["sources"]) != {"engine.py", "scenario.py", "search.py", "packs.py",
                               "scoring.py", "oracle.py", "replay.cu", "numeric.json", "inner.py"}:
        raise ValueError("missing inputs")
    if any(raw[k] != frozen[k] for k in ("settings", "policies", "sources")):
        raise ValueError("configuration changed")
    settings = raw["settings"]
    n = settings["n"]
    if raw["fit"]["tape"] != frozen["fit_tape"]:
        raise ValueError("development tapes changed")
    if len(raw["runs"]) != len(settings["methods"]) * len(settings["seeds"]):
        raise ValueError("missing optimizer runs")
    if {(r["seed"], r["method"]) for r in raw["runs"]} != {
            (s, m) for s in settings["seeds"] for m in settings["methods"]}:
        raise ValueError("unpaired optimizer seeds")
    if len(frozen["runs"]) != len(raw["runs"]) or len(frozen["pool_hashes"]) != len(raw["runs"]):
        raise ValueError("incomplete decision lock")
    for r, record, pools in zip(raw["runs"], frozen["runs"], frozen["pool_hashes"]):
        if any(record[k] != r[k] for k in record) or pools != [g["lock"] for g in r["generations"]]:
            raise ValueError("changed choices")
        if r["evals"] != r["unique"] * n or r["unique"] != sum(g["added"] for g in r["generations"]):
            raise ValueError("training budget mismatch")
        if r["unique"] > settings["width"] * settings["generations"]:
            raise ValueError("per-run replay cap exceeded")
        for stage, mapping in r["stages"].items():
            for tag, pid in mapping.items():
                child = r["choices"][pid]
                if child["id"] > (settings["matched"] if stage == "matched" else r["unique"]):
                    raise ValueError("choice outside matched budget")
                current = h.BASE
                source = 0
                for index, parent, field, old, new in child["lineage"]:
                    if parent != source or index <= parent or current[field] != old or old == new:
                        raise ValueError("bad decision lineage")
                    source = index
                    current = h.search.adjust(current, field, new)
                if source != child["id"] or h.policy_id(current) != pid or list(current) != raw["policies"][pid]:
                    raise ValueError("wrong final policy")
                if tag != "empirical" and not h.certified(current, settings["blocks"]):
                    raise ValueError("unbounded policy selected")
                if tag == "pi" and current[0] != 0:
                    raise ValueError("Pi-only comparison includes profile editing")
    if raw["fit"]["evals"] != n + sum(r["evals"] for r in raw["runs"]):
        raise ValueError("fit accounting mismatch")
    if settings["matched"] != min(r["unique"] for r in raw["runs"]):
        raise ValueError("matched prefix mismatch")
    if set(raw["sets"]) != {"test", "drift"}:
        raise ValueError("incomplete test")
    for cohort in raw["sets"].values():
        if set(cohort["scores"]) != set(raw["policies"]) or cohort["evals"] != n*len(raw["policies"]):
            raise ValueError("held-out policy accounting")
        for stage in ("matched", "final"):
            if h.summarize_methods(raw["runs"], cohort["scores"], stage) != cohort["summary"][stage]:
                raise ValueError("summary mismatch")
        for pid, v in cohort["scores"].items():
            certified = h.certified(raw["policies"][pid], settings["blocks"])
            if certified != v["certified"] or v["eligible"] != (certified and v["safe"] == n):
                raise ValueError("eligibility changed")
            if v["eligible"] and (v["missing"] or v["over"] or v["peak"] > h.CAP):
                raise ValueError("evidence lost or input too long")
            if v["net"] != v["output"] + v["fresh"]:
                raise ValueError("token accounting mismatch")
    if cpu is not None:
        reference = json.loads(cpu.read_bytes())
        if reference["device"] != "CPU" or raw["device"] == "CPU":
            raise ValueError("expected CPU reference and GPU output")
        if not raw["parity"]["gpu_compared"] or raw["parity"]["checks"] != 4956:
            raise ValueError("device self-check missing")
        if semantic(reference) != semantic(raw):
            raise ValueError("CPU/GPU numerical or decision mismatch")
    return dict(file=path.name, sha256=sha(path), lock=sha(lock),
                semantic_sha256=h.digest(semantic(raw)), cpu_match=cpu is not None,
                fit_evals=raw["fit"]["evals"],
                heldout_evals=sum(x["evals"] for x in raw["sets"].values()),
                wall_s=raw["wall_s"], kernel_s=sum(x["kernel_s"] or 0 for x in
                                                    [raw["fit"], *raw["sets"].values()]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--cpu", type=Path)
    args = parser.parse_args()
    print(json.dumps(verify(args.path, args.cpu), sort_keys=True))
