"""Offline simulator. Use --turn input_bytes,reads,file_bytes[,evidence] for every user turn."""
from __future__ import annotations
import argparse
from dataclasses import asdict
import json

if __package__:
    from . import archive,forecast as f,world as w,session,quality,prospective
else:
    import archive,forecast as f,world as w,session,quality,prospective


def parse_turn(text,i):
    fields = text.split(",")
    if len(fields) not in (3,4):
        raise ValueError("turn needs prompt_bytes,reads,file_bytes[,evidence]")
    n = lambda x:None if x=="?" else int(x)
    prompt,reads,size = map(n,fields[:3])
    evidence = n(fields[3]) if len(fields)==4 else None
    if evidence not in (0,1,None) or (evidence and not reads) or (reads==0 and size):
        raise ValueError("inconsistent task requirements")
    return w.Query(prompt,size,reads,bool(evidence) if evidence is not None else None,i)


def source(preset,include_new):
    rows = f.training_rows()
    protocol = "reader" if preset=="reader" else "short"
    training = [o for o in rows if o.design.protocol==protocol]
    if preset=="reader":
        menu = w.MENU
        if include_new:
            measured,lock = prospective.freeze_inputs()
            labels = prospective.cases(measured,lock)
            raw = {}
            pilot = archive.load(archive.HW/"results"/"feedback_input.json")
            for r in pilot["rows"]:
                panel = "hw1_"+archive.PILOT[r["task"]]
                raw.setdefault(panel,{})[w.ARMS[r["arm"]]] = [dict(events=session.counts(r["events"]))]
            for t,case in labels.items():
                q = w.Query(**lock["predictions"][t]["query"])
                training += prospective.feedback_batch(t,q,case["actual"])
            for r in measured["rows"]:
                raw.setdefault("hw2_"+r["task"],{})[r["arm"]] = [dict(events=session.counts(r["steps"]))]
            return session.Sequence(training,raw),menu
    else:
        if include_new:
            raise ValueError("fresh-session reader data cannot update a different protocol")
        if preset not in ("short","field"):
            raise ValueError("unknown preset")
        positions = ("base5","fieldbase5")
        base = positions[int(preset=="field")]
        names = sorted({o.arm for o in training if o.arm.startswith("field")==bool(preset=="field")})
        menu = {name:next(o.design for o in training if o.arm==name)
                for name in [base,*[n for n in names if n!=base]]}
    return session.Sequence(training),menu


def simulate(preset,queries,include_new=False,breaks=()):
    if preset=="reader" and len(queries)!=1:
        raise w.Unsupported("reader has only independent first-turn observations")
    if any(i<2 or i>len(queries) for i in breaks):
        raise ValueError("invalid cache-loss turn")
    engine,menu = source(preset,include_new)
    plans = engine.candidates(queries,menu)
    parent = next(iter(menu))
    data = plans["alternatives"]
    matches = quality.contrasts(engine.rows)
    records = {}
    for name,d in menu.items():
        model = data[name]
        summary = model["total"]
        y = {k:summary[k] for k in ("net","fresh","output","cache","hit","calls","tools","first_fresh")}
        signals = [engine.model.support(q,d) for q in queries]
        support = min(s["exact_work_tasks"] for s in signals)
        informative = all(s["informative"] for s in signals)
        # Support in the training data is different from validated discrimination.
        if breaks:
            shifted = engine.simulate(engine.forecast(queries,d),break_turns=breaks)["totals"]
            y["net_with_breaks"] = shifted["net"]
        records[name] = dict(**y,system=d.system,tools_at_start=d.tools,by_threshold=model["by_threshold"],
            min_similar_tasks=support,training_variation=informative,
            extrapolated_turns=model["extrapolated"],strict_index=summary["strict"]/len(queries),
            calibrated_success_probability=None)
    labels = {k:len(set(g for axis in matches.values() for g in axis[k]["groups"]))
              for k in ("strict","value","evidence")}
    plans_for_question = [w.rank(q,menu,engine.model,f.SCALE)["selected"] for q in queries]
    return dict(preset=preset,include_development_feedback=include_new,turns=len(queries),
                queries=[asdict(q) for q in queries],alternatives=records,base=parent,
                training=dict(tasks=len(engine.model.by_task),observations=len(engine.rows),
                              max_turn=engine.max_turn,discordant_families=labels),
                cache_loss_scenario=list(breaks),lowest_expected_net=plans["cache_aware"],
                lowest_worst_case_net=plans["stress"],isolated_turn_rank=plans_for_question,
                keep_for_deployment=parent,performance_rank_validated=False,
                recommendation="measure_only",paid_calls=0)


def show(out):
    print("보정된 정답 확률은 미확인 · 앱 기본값 유지 · 추정 단위는 토큰")
    lost=bool(out["cache_loss_scenario"])
    print("구성                신규+출력      신규      출력     캐시 읽기  호출   도구"+("  손실 시 합계" if lost else ""))
    for name,x in out["alternatives"].items():
        print(f"{name:18} {x['net']:9.0f} {x['fresh']:9.0f} {x['output']:8.0f}"
              f" {x['cache']:10.0f} {x['calls']:5} {x['tools']:6.1f}"
              +(f" {x['net_with_breaks']:10.0f}" if lost else ""))
    print("비용 최소 후보",out["lowest_expected_net"],"· 경계 민감도 고려",out["lowest_worst_case_net"])
    if out["turns"]>out["training"]["max_turn"]:
        print("실측한 학습 구간을 넘어선 탐색용 예측")
    if any(not x["min_similar_tasks"] for x in out["alternatives"].values()):
        print("동일 조건의 대조 기록이 없는 구성 포함")


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preset",choices=("reader","short","field"),default="reader")
    parser.add_argument("--turn",action="append",required=True,help="prompt_bytes,reads,file_bytes[,evidence]")
    parser.add_argument("--include-hw2",action="store_true")
    parser.add_argument("--lose-cache-on",action="append",type=int,default=[])
    parser.add_argument("--json",action="store_true")
    args = parser.parse_args()
    try:
        out = simulate(args.preset,[parse_turn(t,i) for i,t in enumerate(args.turn,1)],
                       args.include_hw2,args.lose_cache_on)
    except ValueError as e:
        parser.error(str(e))
    if args.json:
        print(json.dumps(f.compact(out),allow_nan=False,indent=2))
    else:
        show(out)
