"""Offline HW2 archive. Export only whitelisted metadata, counts and grades.

The static features come from the assignment, prompt length and offline instrument
checks. Never infer them from a measured request, response or successful action.
The portable JSON is sufficient for analysis. A rebuild also needs the original
experiment directory, which is deliberately not bundled with this study.

Use only row.features as numeric predictors. Role, tool names and the assigned
system kind are optional pre-run categories. Session order and row sequence
are local to order_scope. They do not establish chronology between sources.
For splitting use task.group, not task.id or shared_source alone. The group
also joins related fixtures, complete conversations and variant prompts.

Primary comprises two controlled factorial designs and the separately
instrumented HW1 pilot. Revision identifies the base worker, not equality
of their protocols. Restrict comparisons to candidates for the same panel.
External contains prior experiments and input or worker changes, control
is the native CLI, incomplete retains an interrupted session. Null is
unreported, never a free measurement. Strict and value are the original
grades, not evidence audits. Only HW1 graded evidence separately.

File counts refer to named fixtures or the declared task inventory, and
requiredReads to required source accesses (which may use search). Sizes
are UTF-8 bytes of the referenced public fixtures when available. Binary
and unknown inventories have no byte estimate. No actual read is a feature.
"""
from __future__ import annotations

import argparse
import ast
import csv
import io
from zipfile import ZipFile
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import re

HERE = Path(__file__).resolve().parent
REPLAY = HERE.parent
HW = REPLAY / "hw"
STUDY = REPLAY.parents[1]
# The historical capture tree is deeper than a portable, shallow checkout.
DEFAULT_SOURCE = STUDY.parents[3] if len(STUDY.parents)>3 else STUDY/".unavailable"
TARGET = HERE / "results" / "archive.json"
MODEL = "gpt-6.3-astra"
SDK = "1.10.0"
REVISION = "8786f8e"
TASK_FEATURES = ("fileCount", "requiredReads", "estimatedBytes", "evidenceRequired", "promptBytes")
CONFIG_FEATURES = ("system_chars", "tool_count", "read_visible", "deferred")
LABELS = ("strict", "value", "format", "evidence", "fresh", "output", "cache", "cache_write",
          "tools", "calls", "first_fresh", "first_output", "first_cache", "tail_zero",
          "errors", "retries", "resume", "load_tools", "reads")
PRIMARY = ("bbh", "files", "A", "B")
PILOT = ("calc", "revision", "missing")
PILOT_ARMS = ("base", "check", "defer", "both")
STUDY_HASH = "829cc422d006878684bb7f3f4e07d24da0a343677ae6d193e4f8481d9ab2e2bc"
PLAN_HASH = "42b525ed0043456af26af2e5c7c08eabed4b48820a53a48315dae20ab49f340b"
LEDGER_HASH = "3c8106905919e653dc6f41d2d241da4fa48a20ac67f9d5962f20481b0633251f"
EARLY_HASH = "46000fd5e9b253359a35b71dcee3aef71c499660f3125b216e5f71e5cfdd1a90"


def require(value, msg):
    if not value:
        raise ValueError(msg)


def load(path):
    return json.loads(path.read_bytes())


def sha(data):
    return hashlib.sha256(data).hexdigest()


def features(task, config):
    return {**{k: task[k] for k in TASK_FEATURES}, **{k: config[k] for k in CONFIG_FEATURES}}


def configuration(key, role, system_kind, system_chars, tools, verified,
                  deferred=None, **extra):
    return dict(id=key, role=role, system_kind=system_kind, system_chars=system_chars,
                tools=tools, tool_count=len(tools) if tools is not None else None,
                read_visible=int("read" in tools) if tools is not None else None,
                deferred=deferred, verified=int(verified), **extra)


def task(panel, turn, group, family, source, prompt_bytes=None, files=None, reads=None,
         size=None, evidence=None):
    return dict(id=f"{panel}:{turn}", group=group, family=family, turn=turn, panel=panel,
                shared_source=source, fileCount=files, requiredReads=reads, estimatedBytes=size,
                evidenceRequired=evidence, promptBytes=prompt_bytes)


def measure(row, *, names=None, write=None, errors=None, retries=None, form=None, evidence=None):
    events = row["events"]
    out = dict.fromkeys(LABELS)
    out.update(strict=row["strict"], value=row["value"], format=form, evidence=evidence,
               tools=row["tools"], errors=errors, retries=retries, resume=row.get("resume"))
    if names is not None:
        require(len(names) == row["tools"], "tool count mismatch")
        out.update(load_tools=names.count("load_tools"), reads=names.count("read"))
    if events:
        first = events[0]
        out.update(fresh=sum(e[0] for e in events), output=sum(e[2] for e in events),
                   cache=sum(e[1] for e in events), cache_write=write, calls=len(events),
                   first_fresh=first[0], first_output=first[2], first_cache=first[1],
                   tail_zero=sum(e[1] == 0 for e in events[1:]))
    return out


class Archive:
    def __init__(self):
        self.tasks = {}
        self.configs = {}
        self.sessions = {}
        self.rows = []
        self._sources = {}
        self._aliases = {}

    def add_task(self, t, fingerprint):
        require(t["id"] not in self.tasks, "duplicate task")
        source = t["shared_source"]
        require(self._sources.setdefault(fingerprint, source) == source and
                self._aliases.setdefault(source, fingerprint) == fingerprint,
                "inconsistent shared question aliases")
        self.tasks[t["id"]] = t

    def add_session(self, panel, arm, cfg, tier, order, clock, *, revision=REVISION,
                    engine="pi", reason=None):
        key = f"{panel}:{arm}"
        require(self.configs.setdefault(cfg["id"], cfg) == cfg, "inconsistent assignment")
        require(key not in self.sessions, "duplicate session")
        self.sessions[key] = dict(id=key, panel=panel, config=cfg["id"], tier=tier, engine=engine,
                                  model=MODEL, effort="low", sdk=SDK if engine == "pi" else None,
                                  revision=revision if engine == "pi" else None,
                                  cli_version="0.179.0-alpha.5.1" if engine == "cli" else None,
                                  order=order, order_scope=clock, reason=reason)
        return key

    def add_row(self, session, turn, labels, sequence):
        s = self.sessions[session]
        t = self.tasks[f"{s['panel']}:{turn}"]
        c = self.configs[s["config"]]
        self.rows.append(dict(session=session, task=t["id"], turn=turn, config=c["id"],
                              sequence=sequence, features=features(t, c), labels=labels))

    def result(self):
        tiers = {}
        for tier in ("primary", "external", "control", "incomplete"):
            sessions = [k for k, v in self.sessions.items() if v["tier"] == tier]
            rows = [r["labels"] for r in self.rows if r["session"] in sessions]
            tiers[tier] = dict(sessions=len(sessions), rows=len(rows),
                               unmetered=sum(r["calls"] is None for r in rows),
                               reported={k: sum(r[k] for r in rows if r[k] is not None)
                                         for k in ("fresh", "output", "cache", "tools", "calls")})
        return dict(schema="hw2.archive.v1", tasks=list(self.tasks.values()),
                    configs=list(self.configs.values()), sessions=list(self.sessions.values()),
                    rows=self.rows, summary=dict(tiers=tiers, tasks=len(self.tasks),
                    configs=len(self.configs), sessions=len(self.sessions), rows=len(self.rows),
                    feature_columns=[*TASK_FEATURES, *CONFIG_FEATURES], model_calls_added=0))


def fixture_sizes(plan, folder):
    sizes = {}
    for name, checksum in plan["files"].items():
        require(Path(name).name == name, "invalid fixture")
        body = (folder / name).read_bytes()
        require(sha(body) == checksum, "fixture mismatch")
        sizes[name] = None if name.endswith(".mp4") else len(body.decode("utf-8").encode("utf-8"))
    return sizes


def static_short_task(panel, item, source_number, sizes):
    text = item["prompt"]
    require(sha(text.encode()) == item["sha256"], "prompt mismatch")
    referenced = [n for n in sizes if n in text]
    size = None if any(sizes[n] is None for n in referenced) else sum(sizes[n] for n in referenced)
    # Minimal explicit file accesses. No inferred tool names from the run itself.
    access = None
    if "No tools" in text or "도구 없이" in text:
        access = 0
    elif item["kind"] in ("read", "grep", "delta", "twin", "harness", "clip"):
        access = 1
    family = {"bbh": "reasoning", "files": "file_compare", "A": "field", "B": "field"}[panel]
    return task(panel, item["turn"], family, family,
                f"short:{source_number}", len(text.encode()), len(referenced), access, size)


def short_labels(numeric, raw, native=False):
    names = raw["tools"]
    events = raw["events"]
    require([[e["fresh"], e["cache"], e["out"]] for e in events] == numeric["events"],
            "ledger mismatch")
    require(raw["status"] == "completed" and not raw["denied"], "incomplete session")
    if not native:
        require(len(raw["wire"]) == len(events) and
                all(w["hasEntry"] and w["hasCwd"] for w in raw["wire"]), "unverified payload")
    written = None if native or any(e.get("write") is None for e in events) else sum(e["write"] for e in events)
    return measure(numeric, names=names, write=written, errors=raw["errors"])


def factorial(arc, folder, numeric, primary_only):
    for plan_name, proof_name, raw_name, work in (
        ("plan", "offline", "runs", "work"), ("field", "off-field", "field-runs", "field")
    ):
        plan, proof, raw = (load(folder / (k + ".json")) for k in (plan_name, proof_name, raw_name))
        require((plan["model"], plan["effort"], plan["revision"]) == (MODEL, "low", REVISION),
                "unmatched runtime")
        sizes = fixture_sizes(plan, folder / work / "bench")
        by_key = {(r["suite"], r["arm"], r["turn"]): (i, r) for i, r in enumerate(raw, 1)}
        require(len(by_key) == len(raw), "duplicate factorial cell")
        for panel, items in plan["tasks"].items():
            group = numeric[panel]
            for index, item in enumerate(items):
                source, = {g[index]["kind"] for g in group.values()}
                arc.add_task(static_short_task(panel, item, source, sizes), item["sha256"])
            for arm, recorded in group.items():
                native = arm == "cli"
                cfg = plan["arms"][arm]
                first, raw_first = by_key[panel, arm, 1]
                if native:
                    info = configuration("factorial:cli", "control", None, None, None, False)
                    tier = "control"
                else:
                    expected = cfg["tools"]
                    wire = raw_first["wire"][0]
                    require(proof[arm]["schema"] == wire["names"] == expected
                            and proof[arm]["checks"] > 0 and wire["docs"] == (not cfg.get("noDocs")),
                            "initial schema mismatch")
                    role = cfg["prompt"]
                    info = configuration("factorial:" + arm, role, role, proof[arm]["length"],
                                         expected, True, 0, docs=int(not cfg.get("noDocs")))
                    tier = "external" if arm == "trim5" else "primary"
                export = not primary_only or tier == "primary"
                if export:
                    session = arc.add_session(panel, arm, info, tier, first, raw_name,
                        engine="cli" if native else "pi",
                        reason={"external": "extra_docs_intervention", "control": "native_cli"}.get(tier))
                require(len(recorded) == len(items), "incomplete assignment")
                for i, (row, item) in enumerate(zip(recorded, items), 1):
                    seq, event = by_key.pop((panel, arm, i))
                    require(event["sha"] == item["sha256"] and row["strict"] == int(event["ok"]),
                            "question or strict grade mismatch")
                    labels = short_labels(row, event, native)
                    if export:
                        arc.add_row(session, i, labels, seq)
        require(not by_key, "unexpected factorial rows")


def pilot(arc):
    source = (HW / "results" / "feedback_input.json").read_bytes()
    definition = (HW / "live" / "plan.mjs").read_bytes()
    require((sha(source), sha(definition)) == (STUDY_HASH, PLAN_HASH), "HW1 snapshot changed")
    data = json.loads(source)
    require(data["plan"] == load(HW / "results" / "lock.json")["seal"], "unlocked HW1 rows")
    # Read only quoted prompt and fixture lengths from the pinned JS literals.
    plan = definition.decode()
    for j, name in enumerate(PILOT):
        section = plan.split("  " + name + ": {", 1)[1].split("expected:", 1)[0]
        prompt = ast.literal_eval(re.search(r"prompt: ('.*'),", section).group(1))
        files = re.findall(r"'[^']+\.csv': ('[^']*')", section)
        size = sum(len(ast.literal_eval(body).encode()) for body in files)
        arc.add_task(task("hw1_" + name, 1, "hw1:" + name, "hw1_" + name, "hw1:" + name,
                          len(prompt.encode()), len(files), (0, 2, 1)[j], size, int(j != 0)),
                     sha(prompt.encode()))
    for seq, row in enumerate(data["rows"], 1):
        panel, arm = "hw1_" + PILOT[row["task"]], PILOT_ARMS[row["arm"]]
        check, defer = int(arm in ("check", "both")), int(arm in ("defer", "both"))
        tools = ["load_tools"] if defer else ["load_tools", "read"]
        role = "verify" if check else "base"
        cfg = configuration("hw1:" + arm, role, role, None, tools, True, defer)
        session = arc.add_session(panel, arm, cfg, "primary", seq, "hw1")
        events = row["events"]
        require(events[0]["readVisible"] == 1 - defer, "HW1 visibility mismatch")
        numeric = dict(strict=row["strict"], value=row["value"], tools=len(row["tools"]),
                       events=[[e["fresh"], e["cache"], e["out"]] for e in events])
        names = [("load_tools", "read")[t["id"]] for t in row["tools"]]
        write = None if any(e["write"] is None for e in events) else sum(e["write"] for e in events)
        labels = measure(numeric, names=names, write=write, errors=sum(1-t["ok"] for t in row["tools"]),
                         retries=sum(t["retry"] for t in row["tools"]), form=row["format"],
                         evidence=row["evidence"])
        arc.add_row(session, 1, labels, seq)


def external_short(arc, folder, numeric):
    sources = ("quick3-runs", "hard/quick-check", "hard/runs", "hard/paired",
               "hard/arc-runs", "hard/proof-runs", "hard/confirm-runs")
    by_key = {}
    for i, source in enumerate(sources):
        raw = load(folder / (source + ".json"))
        for seq, row in enumerate(raw, 1):
            key = (row["suite"], row["arm"], row["turn"])
            require(key not in by_key, "duplicate external row")
            by_key[key] = (f"short_batch_{i+1}", seq, row)
    for panel, group in numeric.items():
        if panel in PRIMARY:
            continue
        if panel == "Q":
            plan = load(folder / "quick.json")
            items, sizes = plan["tasks"]["Q"][:3], {}
        else:
            base = folder / "hard" / "sealed" / panel
            data = (base / "tasks.json").read_bytes()
            require(sha(data) == (base / "tasks.sha256").read_text().strip(), "unsealed tasks")
            plan = json.loads(data)
            items = plan["tasks"]
            sizes = fixture_sizes(plan, base / "bench")
        require((plan["revision"], plan["model"], plan["effort"]) == (REVISION, MODEL, "low"),
                "different external version")
        family = ("quick" if panel == "Q" else "grid" if panel in ("G", "J")
                  else "proof" if panel in ("P", "R") else "mixed")
        # Shared text joins the T and P sessions via P7, linking their task families too.
        block = "mixed_and_proof" if family in ("mixed", "proof") else family
        for j, item in enumerate(items):
            source_id, = {v[j]["kind"] for v in group.values()}
            require(sha(item["prompt"].encode()) == item["sha256"], "wrong external question")
            referenced = [f for f in sizes if f in item["prompt"]]
            amount = None if any(sizes[f] is None for f in referenced) else sum(sizes[f] for f in referenced)
            arc.add_task(task(panel, j+1, block, family, f"short:{source_id}",
                              len(item["prompt"].encode()), len(referenced), None, amount),
                         item["sha256"])
        for arm, recorded in group.items():
            native = arm == "cli"
            clock, first, event = by_key[panel, arm, 1]
            if arm in plan.get("arms", {}):
                cfg = plan["arms"][arm]
                check_hash = None
            else:
                spec = (folder / "hard" / (arm + ".json")).read_bytes()
                cfg, check_hash = json.loads(spec), sha(spec)
            role = cfg["prompt"]
            assigned = None if native else cfg["tools"]
            if not native:
                require(assigned == event["wire"][0]["names"], "unexpected initial tool list")
            variant = "image" if arm == "visual" else "rows" if arm == "rows" else "standard"
            info = configuration("external:" + arm, role, role, None, assigned, False,
                                 None if native else int("read" not in assigned),
                                 input_variant=variant, preload=int(bool(cfg.get("preload"))))
            reason = ("native_cli" if native else "input_variant_panel" if panel in ("G", "J")
                      else "nonfactorial_or_reused")
            sid = arc.add_session(panel, arm, info, "control" if native else "external",
                                  first, clock, engine="cli" if native else "pi", reason=reason)
            require(len(items) == len(recorded), "different external schedule")
            for i, (item, row) in enumerate(zip(items, recorded), 1):
                batch, seq, observed = by_key.pop((panel, arm, i))
                require(batch == clock and observed["sha"] == item["sha256"] and
                        int(observed["ok"]) == row["strict"], "unmatched question or score")
                if check_hash:
                    require(observed["armHash"] == check_hash, "external spec changed")
                arc.add_row(sid, i, short_labels(row, observed, native), seq)
    require(not by_key, "unmatched external rows")


def long_panel(arc, root, data):
    # Read selected numeric fields from a pinned archive. Do not import or execute its code.
    source = root / "long" / "pi-100-evidence.zip"
    require(sha(source.read_bytes()) == "6a18f10defbd6e858cab44cb0b4acc3e5a9b94537721775a3ceb539b80c9d97a",
            "long archive changed")
    with ZipFile(source) as z:
        plan = json.loads(z.read("plan.json"))
        offline = json.loads(z.read("offline.json"))
        csv_rows = list(csv.DictReader(io.StringIO(z.read("pi-100-turns.csv").decode("utf-8-sig"))))
        raw = [r for i in range(5) for r in json.loads(z.read(f"round-{i}.json"))["rows"]]
    require((plan["model"], plan["effort"], plan["revision"][:7]) == (MODEL, "low", REVISION),
            "unexpected long runtime")
    status = {(r["구성 ID"], int(r["턴"])): r for r in csv_rows}
    observed = {(r["arm"], r["turn"]): (j, r) for j, r in enumerate(raw, 1)}
    require(len(status) == len(observed) == len(csv_rows) == len(raw) == 1000, "long row duplicates")
    for i, item in enumerate(plan["turns"], 1):
        require(item["turn"] == i and item["kind"] == data["refs"][i-1]["kind"] and
                sha(item["prompt"].encode()) == item["sha256"], "long prompt mismatch")
        expected = int(item["must"] is not None)
        amount = (sum(len(body.encode()) for body in item["update"].values()) if item["update"]
                  else None if item["allowed"] else 0)
        arc.add_task(task("long", i, "long", "long_" + item["kind"], f"long:{i}",
                          len(item["prompt"].encode()), len(item["allowed"]),
                          expected if expected or not item["allowed"] else None, amount),
                     item["sha256"])
    for arm, bundle in data["long"].items():
        native = arm == "cli"
        spec = plan["arms"][arm]
        check = offline.get(arm, {})
        tools = check.get("tools")
        info = configuration("long:" + arm, "base" if spec["system"] == "default" else spec["system"],
                             spec["system"], check.get("systemChars"), tools, False,
                             None if native or arm == "hand" else int(spec["tools"] == "router"),
                             meter=int(spec["meter"]))
        tier = "control" if native else "incomplete" if arm == "hand" else "external"
        reason = "native_cli" if native else "missing_turn_meter" if arm == "hand" else "single_shared_history"
        key = arc.add_session("long", arm, info, tier, observed[arm, 1][0], "long_rounds",
                              engine="cli" if native else "pi", reason=reason)
        for i, row in enumerate(bundle["rows"], 1):
            seq, log = observed.pop((arm, i))
            record = status.pop((arm, i))
            require(log["promptHash"] == record["질문 SHA256"] == plan["turns"][i-1]["sha256"],
                    "mismatched long prompt")
            require(row["strict"] == int(record["엄격 통과"]) and row["value"] == int(record["값 정답"])
                    and row["resume"] == int(record["복원 직후"]), "long grade mismatch")
            require([[e["fresh"], e["cache"], e["out"]] for e in log["events"]] == row["events"],
                    "long usage mismatch")
            names = [t["name"] for t in log["tools"]]
            # The long exporter allowed unreported writes to appear as zero.
            labels = measure(row, names=names, errors=log["errors"], form=int(record["형식"]))
            if not row["events"]:
                require((arm, i) == ("hand", 86) and log.get("previewOnly"), "unexpected missing usage")
                for k in ("format", "tools", "load_tools", "reads", "errors"):
                    labels[k] = None
            arc.add_row(key, i, labels, seq)
    require(not observed and not status, "unmatched long rows")


def earlier_prompts(arc, root):
    """Different worker revision. The B arms were selected from A."""
    src = root / "prompts" / "packet"
    raw = (src / "analysis.json").read_bytes()
    require(sha(raw) == EARLY_HASH, "earlier ledger changed")
    history = json.loads(raw)
    require(set(history) == {f"A{i}" for i in range(8)} | {"B0", "B6"}, "unmatched prompt trial")
    # This trial built a distinct worker for each fixed addendum.
    require(all(g["worker"] == history["A" + str(g["arm"])]["worker"] for g in history.values()),
            "prompt worker changed on repetition")
    for phase in ("A", "B"):
        rows = [g for g in history.values() if g["phase"] == phase]
        require(len({g["systemExceptAddendum"] for g in rows}) == 1 and
                {g["planHash"] for g in rows} == {sha((src / (phase + ".json")).read_bytes())},
                "unmatched prompt baseline")
    phases = {k: load(src / (k + ".json"))["turns"] for k in ("A", "B")}
    for phase, items in phases.items():
        for i, item in enumerate(items, 1):
            require(sha(item["prompt"].encode()) == item["sha256"], "old prompt changed")
            panel = "prompt_" + phase
            arc.add_task(task(panel, i, "prior_prompt", "prior_prompt", f"{panel}:{i}",
                              len(item["prompt"].encode())), item["sha256"])
    ordered = sorted(history.values(), key=lambda g: g["rows"][0]["stamp"])
    seq = 0
    for group in ordered:
        require((group["model"], group["effort"], group["sdk"]) == (MODEL, "low", SDK),
                "old runtime mismatch")
        phase, arm = group["phase"], group["arm"]
        name = f"rule{arm}"
        cfg = configuration("prompt:" + name, "base" if not arm else "one_line",
                            name, None, None, False, added_chars=len(group["rule"]["rule"]))
        key = arc.add_session("prompt_" + phase, name, cfg, "external", seq + 1,
                              "earlier_prompt", revision="0082a9a", reason="different_worker")
        require(len(group["rows"]) == 7, "incomplete prompt arm")
        for i, r in enumerate(group["rows"], 1):
            item = phases[phase][i-1]
            require(r["turn"] == i and r["promptHash"] == item["sha256"], "old task mismatch")
            events = r["events"]
            # Only exact string agreement was graded. No separate semantic or evidence test.
            row = dict(strict=int(r["ok"]), value=None, tools=len(r["tools"]),
                       events=[[e["fresh"], e["cache"], e["out"]] for e in events])
            labels = measure(row, names=r["tools"], errors=r["errors"],
                             write=sum(e["write"] for e in events))
            seq += 1
            arc.add_row(key, i, labels, seq)


def ledger():
    raw = (REPLAY / "numeric.json").read_bytes()
    require(sha(raw) == LEDGER_HASH, "study ledger changed")
    return json.loads(raw)


def index(items):
    keyed = {item["id"]: item for item in items}
    require(len(keyed) == len(items), "duplicate id")
    return keyed


def validate(data, primary_only=False):
    """Validate the portable export without accessing any unbundled raw runs."""
    require(set(data) == {"schema", "tasks", "configs", "sessions", "rows", "summary"},
            "unknown archive field")
    # Reject raw paragraphs, paths, user handles, hashes and answer text.
    for token in re.findall(r'"([^"]*)"', json.dumps(data, allow_nan=False)):
        require(re.fullmatch(r"[A-Za-z0-9_.:-]{1,50}", token), "non-categorical string")
    arc = Archive()
    arc.tasks, arc.configs, arc.sessions = (index(data[k]) for k in ("tasks", "configs", "sessions"))
    arc.rows = data["rows"]
    panel_turns = defaultdict(set)
    groups = {}
    for t in arc.tasks.values():
        require(set(t) == {"id", "group", "family", "panel", "turn", "shared_source", *TASK_FEATURES}
                and t["id"] == f"{t['panel']}:{t['turn']}", "invalid task")
        panel_turns[t["panel"]].add(t["turn"])
        for key in (("source", t["shared_source"]), ("session", t["panel"])):
            require(groups.setdefault(key, t["group"]) == t["group"], "group split")
    for c in arc.configs.values():
        keys = {"id", "role", "system_kind", "tools", "verified", *CONFIG_FEATURES}
        require(keys <= set(c) <= keys | {"meter", "input_variant", "preload", "added_chars", "docs"},
                "invalid configuration")
        tools = c["tools"]
        require((tools is None and c["tool_count"] is None and c["read_visible"] is None) or
                (isinstance(tools, list) and c["tool_count"] == len(set(tools)) == len(tools)
                 and c["read_visible"] == int("read" in tools)), "exposure mismatch")
    schedule = defaultdict(list)
    seen = set()
    for row in arc.rows:
        require(set(row) == {"session", "config", "task", "turn", "sequence", "features", "labels"},
                "unexpected row field")
        s, t, c = arc.sessions[row["session"]], arc.tasks[row["task"]], arc.configs[row["config"]]
        require(s["panel"] == t["panel"] and s["config"] == c["id"] and row["turn"] == t["turn"],
                "crossed assignment")
        tick = (s["order_scope"], row["sequence"])
        require(tick not in seen, "duplicate local sequence")
        seen.add(tick)
        schedule[s["id"]].append((row["turn"], row["sequence"]))
        y = row["labels"]
        require(set(y) == set(LABELS) and row["features"] == features(t, c), "field leakage")
        require(all(v is None or (type(v) is int and v >= 0)
                    for block in (row["features"], y) for v in block.values()), "non-count")
        require(all(y[k] in (0, 1, None) for k in ("strict", "value", "format", "evidence", "resume")),
                "invalid grade")
        if y["calls"] is None:
            require(s["tier"] == "incomplete" and row["turn"] == 86 and
                    all(y[k] is None for k in LABELS if k not in ("strict", "value", "resume")),
                    "unmetered outcome treated as free")
        else:
            require(y["calls"] > y["tail_zero"] and
                    all(y[k] >= y["first_" + k] for k in ("fresh", "cache", "output")),
                    "inconsistent event counts")
    for s in arc.sessions.values():
        require(set(s) == {"id", "panel", "config", "tier", "engine", "model", "effort", "sdk",
                           "revision", "cli_version", "order", "order_scope", "reason"},
                "unexpected session field")
        turns, times = zip(*schedule[s["id"]])
        require(list(turns) == sorted(panel_turns[s["panel"]]) and times[0] == s["order"]
                and list(times) == sorted(times), "partial or unordered session")
        require((s["tier"] == "control") == (s["engine"] == "cli"), "misplaced CLI control")
        if s["tier"] == "primary":
            require(s["panel"] in (*PRIMARY, *("hw1_" + name for name in PILOT))
                    and s["engine"] == "pi" and s["revision"] == REVISION
                    and s["model"] == MODEL and s["sdk"] == SDK and s["effort"] == "low"
                    and arc.configs[s["config"]]["verified"] == 1 and s["reason"] is None,
                    "unverified primary assignment")
    expected = (40, 48, 366) if primary_only else (224, 97, 1646)
    require((len(arc.tasks), len(arc.sessions), len(arc.rows)) == expected, "incomplete archive")
    require(data == arc.result(), "summary mismatch")
    return data


def build(root=DEFAULT_SOURCE, primary_only=False):
    data = ledger()
    arc = Archive()
    factorial(arc, root / "factorial", data["short"], primary_only)
    pilot(arc)
    if not primary_only:
        external_short(arc, root / "factorial", data["short"])
        long_panel(arc, root, data)
        earlier_prompts(arc, root)
    return validate(arc.result(), primary_only)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--primary-only", action="store_true")
    parser.add_argument("--check", action="store_true", help="check the portable export in place")
    args = parser.parse_args()
    if args.check:
        result = validate(load(TARGET), args.primary_only)["summary"]
    else:
        result = build(args.source_root, args.primary_only)
    print(json.dumps(result, separators=(",", ":"), allow_nan=False))
