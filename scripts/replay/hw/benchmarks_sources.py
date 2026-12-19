"""Verify compact score labels against the source exports on the study machine.

The small public ID lists and check counts below are a transcription of the
pinned exports. private_audit verifies them item by item. No archive is extracted.
"""
import csv
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
import subprocess
from zipfile import ZipFile


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(data):
    return sha256(data.encode() if isinstance(data,str) else data).hexdigest()


def checked(path, expected):
    source = path.read_bytes()
    require(digest(source) == expected, "source drift: "+path.name)
    return source


LONG_NAMES = dict(cli="순정 CLI",pi="현재 Pi",tiny="초단문",path="초단문 + 경로",
                  book="초기 매뉴얼",tools="도구 선로딩",both="매뉴얼 + 도구",
                  lazy="라우터 한 개",agency="자율 지침",hand="FreeHand형")
# long/pi-100-turns.csv: each of the ten code rows per arm reports 841 of 841.
CODE_TURNS = (3,13,23,33,43,53,63,73,83,93)
CODE_CHECKS = (841,841)
# export/terminal-bench-data.json: task, supplied difficulty, official tests per submission.
TERMINAL = (("regex-log","medium",1),("prove-plus-comm","easy",4),
            ("sparql-university","hard",3),("constraints-scheduling","medium",3),
            ("cobol-modernization","easy",3),("polyglot-rust-c","hard",1),
            ("log-summary-date-ranges","medium",2),("overfull-hbox","easy",4),
            ("circuit-fibsqrt","hard",3))
BBH = tuple(zip(("logical_deduction_seven_objects","tracking_shuffled_objects_seven_objects",
                 "boolean_expressions","multistep_arithmetic_two","date_understanding","dyck_languages")*2,
                (206,216,214,73,54,109,207,214,47,3,32,137)))
PUBLIC_BBH = "9ee07bd481feebf959a6b59d61ea57bdcf30964d"
PUBLIC_TB = "2fd12b88aafdd04a52c298e3940bcb189f9766d6"
SOURCES = {
    "terminal": "https://github.com/harbor-framework/terminal-bench-2/tree/"+PUBLIC_TB,
    "bbh": "https://github.com/suzgunmirac/BIG-Bench-Hard/tree/"+PUBLIC_BBH+"/bbh",
    "ledger": "live/stage1.json + live/probe.mjs, fixture seed 704963",
    "code_tests": "long/pi-100-evidence.zip: pi-100-turns.csv + grade.py, local 29 x 29 grid",
    "portable_sha256": {
        "numeric.json":"3c8106905919e653dc6f41d2d241da4fa48a20ac67f9d5962f20481b0633251f",
        "matched.json":"80d93943750ae5005169f65c8605146914e8d0393898d4651b8f27b9b0f5c407",
        "live/stage1.json":"8d984edb75e540f0f34c143273aa6312746078613cc571734a7c0daa713637ee",
        "live/probe.mjs":"7ec85324c61811d8f6ecccd1e63af1c66c47d5cb25ed28e70111f3ac25e6a40c"
    },
    "private_sha256": {
        "long/pi-100-evidence.zip":"6a18f10defbd6e858cab44cb0b4acc3e5a9b94537721775a3ceb539b80c9d97a",
        "export/terminal-bench-data.json":"70654c5f0224c9f477aa4b28a49dcb6a0cc29b285c6d9aef97a73e8e824f8bc2",
        "factorial/report-data.json":"2013a84d552f2a29f1f4d8fac0074e59d181f570083748ba7b1228ba02f6c1d2",
        "factorial/plan.json":"e335db035b7f376b6b30db8792eb57f53d4e63fb0610e8bd1b16ea8d3fd17f68",
        "factorial/runs.json":"300f52b52cc069442706458b80177985372b0d5ba53250601394dad687e27205",
        "cache/report/pi-cache-tuning.json":"95e92bc57ae04800e4fda83ee2bde06cf0db7535389628e4b938a99c7f291a26"
    }
}


def read_portable(base):
    pins = SOURCES["portable_sha256"]
    raw, matched, stage = [json.loads(checked(base/k,pins[k]))
                           for k in ("numeric.json","matched.json","live/stage1.json")]
    require(set(raw["long"]) == set(LONG_NAMES), "100-turn arms")
    require(tuple(i for i,x in enumerate(raw["refs"],1) if x["kind"]=="code") == CODE_TURNS,
            "100-turn check positions")
    require(len(matched["terminal"]) == len(TERMINAL) and
            all(t[a]["passed"] == 1 for t in matched["terminal"] for a in ("pi","cli")),
            "terminal check set")
    return raw, matched, stage


def ledger_plan(base):
    path = base/"live/probe.mjs"
    checked(path, SOURCES["portable_sha256"]["live/probe.mjs"])
    # This checked, dependency-free generator imports only node:crypto and node:assert.
    script = """
import {experiment,fixture,hash,sha} from './live/probe.mjs'
import assert from 'node:assert/strict'
const p = experiment(), qs = fixture(p.seed).qs
const arms = {}
for(const [name,a] of Object.entries(p.arms)){
  arms[name] = a.tasks.map((t,i) => {
    assert.equal(t.prompt.split('\\n').at(-1),qs[i].question)
    assert.equal(t.expected,qs[i].expected)
    assert.equal(t.kind,qs[i].kind)
    assert.equal(t.sha256,sha(t.prompt))
    return {kind:t.kind,prompt:t.sha256,answer:sha(t.expected),fields:t.expected.split('/').length}
  })
}
assert.deepEqual(arms['cli-all'],arms['pi-all'])
console.log(JSON.stringify({seal:hash(p),arms}))
"""
    return json.loads(subprocess.check_output(["node","--input-type=module","-e",script],cwd=base))


def event_list(row):
    return [[e["fresh"],e["cache"],e["out"]] for e in row["events"]]


def verify_long(root, raw):
    name = "long/pi-100-evidence.zip"
    path = root/name
    checked(path,SOURCES["private_sha256"][name])
    with ZipFile(path) as z:
        load = lambda k: json.loads(z.read(k))
        manifest = load("manifest.json")
        hashes = manifest["files"]
        require(manifest["complete"] and len(hashes)==69 and
                all(digest(z.read(n))==h for n,h in hashes.items()),"100-turn manifest")
        plan = load("plan.json")
        require(plan["model"]=="gpt-6.3-astra" and plan["effort"]=="low" and
                {a:b["label"] for a,b in plan["arms"].items()} == LONG_NAMES, "long labels")
        dry = load("dry.json")["cases"]
        rows = [r for j in range(5) for r in load(f"round-{j}.json")["rows"]]
        observed = {(r["arm"],r["turn"]):r for r in rows}
        export = list(csv.DictReader(StringIO(z.read("pi-100-turns.csv").decode("utf-8-sig"))))
        # Frozen, reviewed local evaluator. It interprets an allowlist of expression AST
        # nodes on a bounded grid. Model answers are never run as Python source.
        judge = {"__name__":"frozen_grade"}
        grade = z.read("grade.py")
        require(digest(grade)=="447e9c2b2f96aa4673be96000c0c0e45a618d7d965fbf4323735a948c2eeeced",
                "unreviewed grader")
        exec(compile(grade.split(b"if __name__=='__main__':")[0],"frozen_grade.py","exec"),judge)
    require(len(export)==len(rows)==len(observed)==1000,"long coverage")
    graded = checks = 0
    for x in export:
        a, i = x["구성 ID"], int(x["턴"])
        row = observed.pop((a,i))
        t = plan["turns"][i-1]
        meter = raw["long"][a]["rows"][i-1]
        require(t["turn"]==i and t["kind"]==raw["refs"][i-1]["kind"] and
                digest(x["질문"])==t["sha256"]==row["promptHash"]==x["질문 SHA256"] and
                dry[i-1]["tree"]==row["fixture"]==x["파일 세트 SHA256"], "long task mismatch")
        prefix = "'" if i==23 else ""
        require(x["기대값 또는 기준식"]==prefix+t["expected"] and x["응답 원문"]==prefix+row["answer"],
                "long answer or key")
        require(event_list(row)==meter["events"] and len(row["tools"])==meter["tools"] and
                int(x["복원 직후"])==meter["resume"] and int(x["엄격 통과"])==meter["strict"] and
                int(x["값 정답"])==meter["value"], "long projection")
        passed, cases = int(x["코드 검사 통과"]),int(x["검사 수"])
        require((passed,cases)==(CODE_CHECKS if i in CODE_TURNS else (0,0)), "local checks")
        if (a,i) == ("hand",86):
            require(row["previewOnly"] and not row["events"] and not meter["strict"],"missing usage")
            continue
        require(digest(row["answer"])==x["응답 SHA256"],"long response digest")
        g = judge["grade"](t,row)
        require((g["pass_"],g["correct"],g["format"],g["protocol"],g["passed"],g["cases"]) ==
                (meter["strict"],meter["value"],int(x["형식"]),int(x["실행 조건"]),passed,cases),
                "long grade mismatch")
        graded += 1
        checks += cases
    require(not observed and graded==999 and checks==84100, "incomplete long evidence")
    return dict(same_prompt_and_fixture=1000,rescored=graded,preview_only=1,
                predicate_checks=checks,distinct_turns=100,revision=plan["revision"])


def verify_terminal(root, matched, report):
    require(report["meta"]["revision"]==PUBLIC_TB and len(report["tasks"])==9,"terminal source")
    checks = files = receipts = 0
    for i,(task,(name,level,n)) in enumerate(zip(report["tasks"],TERMINAL),1):
        require((task["num"],task["id"],task["level"])==(i,name,level),"terminal identity")
        folder = root/"source"/name
        checked(folder/"instruction.md",task["originalSHA256"])
        for path,h in task["testSHA256"].items():
            checked(folder/"tests"/path,h)
            files += 1
        for a in ("cli","pi"):
            run = json.loads((root/f"results/{i:02d}-{a}.json").read_bytes())
            receipt = json.loads((root/f"export/recheck/{i:02d}-{a}.json").read_bytes())
            arm = task[a]
            projected = matched["terminal"][i-1][a]
            require(run["subject"]==a and run["key"]==name and run["level"]==level and
                    run["promptHash"]==task["promptSHA256"] and
                    run["submission"]["initial"]==task["inputSHA256"],"terminal pairing")
            require(run["submission"]["tree"]==arm["submittedSHA256"]==receipt["submission"] and
                    run["grade"]["tests"]==arm["verdicts"]==receipt["tests"] and receipt["matched"] and
                    len(receipt["tests"])==arm["checks"]==arm["passes"]==n and
                    all(v["status"]=="passed" for v in receipt["tests"]),"terminal verdict")
            require(run["status"]=="completed" and run["events"]==arm["events"] and
                    event_list(run)==projected["events"] and sum(run["tools"].values())==projected["tools"]
                    and projected["passed"]==arm["ok"]==run["grade"]["pass"],"terminal projection")
            checks += n
            receipts += 1
    return dict(tasks=9, receipts=receipts, test_files=files, official_checks_per_engine=checks//2,
                scope="Stored original and recheck verdicts matched. No submitted program rerun.")


def verify_short(root, raw, report, plan, attempts):
    ids, total = {}, 0
    require(plan["source"]==PUBLIC_BBH, "BBH revision")
    for suite,groups in raw["short"].items():
        source = report["s"][suite]
        require(set(source["groups"])==set(groups),"short coverage")
        tasks = source["tasks"]
        for t in tasks:
            key = ("prompt",t["prompt"]) if t["prompt"] else ("source",t["source"],t.get("index"))
            ids.setdefault(key,len(ids)+1)
        for arm,rows in groups.items():
            measured = source["groups"][arm]["rows"]
            require(len(rows)==len(measured)==len(tasks),"short length")
            for i,(r,trial,t) in enumerate(zip(rows,measured,tasks),1):
                key = ("prompt",t["prompt"]) if t["prompt"] else ("source",t["source"],t.get("index"))
                strict = trial["answer"]==t["expected"]
                value = strict or (suite=="files" and trial["answer"].replace(",","/")==t["expected"])
                require(ids[key]==r["kind"] and trial["turn"]==i and trial["kind"]==t["kind"] and
                        trial["ok"]==r["strict"]==strict and value==r["value"] and
                        event_list(trial)==r["events"] and len(trial["tools"])==r["tools"],"short item")
                total += 1
    require(total==564 and len(ids)==94,"short uniqueness")
    for t,(kind,index) in zip(plan["tasks"]["bbh"],BBH):
        q = json.loads((root/"factorial/source"/(kind+".json")).read_bytes())["examples"][index]
        require((t["kind"],t["index"])==(kind,index) and t["expected"]==q["target"] and
                t["prompt"].split("\n",1)[1]==q["input"],"BBH answer key")
    for name,h in plan["files"].items():
        checked(root/"factorial/work/bench"/name,h)
    seen = set()
    for row in attempts:
        suite,a,i = key = row["suite"],row["arm"],row["turn"]
        require(key not in seen,"factorial duplicate")
        seen.add(key)
        trial = report["s"][suite]["groups"][a]["rows"][i-1]
        t = plan["tasks"][suite][i-1]
        require(digest(t["prompt"])==t["sha256"]==row["sha"] and
                t["expected"]==report["s"][suite]["tasks"][i-1]["expected"] and
                row["ok"]==trial["ok"] and row["answer"]==trial["answer"] and
                event_list(row)==event_list(trial),"factorial pairing")
    require(len(seen)==12*14+10*13,"factorial coverage")
    return dict(rows=total,unique_ids=len(ids),bbh_keys=12,bbh_and_files_prompt_hash_matches=len(seen),
                scope="Other short suites use archived task IDs and stored score keys.")


def verify_cache(root, matched, report):
    original = small = None
    for name in ("original", "paired", "tinyref", "tinytest", "restored"):
        group = matched[name]
        run = report["runs"][name]
        plan = json.loads(checked(root/"cache/report"/(name+"-plan.json"),run["spec"]))
        require(run["complete"] and run["tree"]==run["final"] and len(set(run["tree"]))==1,
                "cache workspace")
        if name=="original":
            original = (plan["turns"],run["tree"][0])
        if name=="paired":
            require(original==(plan["turns"][:15],run["tree"][0]),"reused inventory items")
        if name=="tinyref":
            small = (plan["turns"],run["tree"][0])
        if name in ("tinytest","restored"):
            require(small==(plan["turns"],run["tree"][0]),"cache comparison pairing")
        require(len(plan["turns"])==len(group),"cache task count")
        engines = ("cli","pi") if name in ("original","paired") else ("pi",)
        expected = {(i,a) for i in range(1,len(group)+1) for a in engines}
        observed = [(r["turn"],r["engine"]) for r in run["rows"]]
        require(set(observed)==expected and len(observed)==len(expected),"cache row coverage")
        for r in run["rows"]:
            i = r["turn"]-1
            t = plan["turns"][i]
            cell = group[i][r["engine"]] if name in ("original","paired") else group[i]
            require(digest(t["prompt"])==t["sha256"]==r["promptHash"] and
                    digest(t["expected"])==r["answerHash"] and r["status"]=="completed" and
                    r["ok"]==cell["passed"] and event_list(r)==cell["events"] and
                    len(r["tools"])==cell["tools"],"inventory response")
            require([v["commandHash"] for v in r["commands"]]==([digest(t["cmd"])] if t["cmd"] else [])
                    and all(v["rc"]==0 for v in r["commands"]),"inventory command")
    return dict(original_turns=15,paired_turns=20,reused_turns=15,cache_variants=3)


def private_audit(root, raw, matched):
    def load(name):
        return json.loads(checked(root/name,SOURCES["private_sha256"][name]))
    return dict(long100=verify_long(root,raw),
                terminal9=verify_terminal(root,matched,load("export/terminal-bench-data.json")),
                short=verify_short(root,raw,load("factorial/report-data.json"),
                                  load("factorial/plan.json"),load("factorial/runs.json")),
                inventory=verify_cache(root,matched,load("cache/report/pi-cache-tuning.json")))
