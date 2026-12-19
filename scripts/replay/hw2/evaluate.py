"""Reproduce HW2 from signed-off plans, the numeric source archive and aggregate counters."""
from __future__ import annotations
import argparse
import json

if __package__:
    from . import (archive, forecast as f, world as w, score, prospective, quality,
                   backtest, transfer, phase, structural, online, session_eval)
else:
    import archive, forecast as f, world as w, score, prospective, quality
    import backtest, transfer, phase, structural, online, session_eval


def native_comparison(data,sessions):
    result = {}
    for panel in ("bbh","long"):
        decision = sessions["panels"][panel]["comparison"]
        chosen,base = [decision[k]["selected"] for k in ("cache_aware","base")]
        actual = session_eval.labels(data,panel,["cli",base,chosen])
        if any(len(actual[a])!=sessions["panels"][panel]["turns"] for a in ("cli",base,chosen)):
            raise ValueError("independent historical control mismatch")
        summaries = {a:score.totals(v) for a,v in actual.items()}
        result[panel] = dict(chosen=chosen,base=base,actual=summaries,
                             saved_vs_base=1-summaries[chosen]["net"]/summaries[base]["net"],
                             saved_vs_cli=1-summaries[chosen]["net"]/summaries["cli"]["net"],
                             included_first_request=True,one_intact_session_per_arm=True,
                             selection_uses_known_workload=True,prospective=False)
    return result


def compact_report(result):
    return dict(measured=result["observed"],
        models={k:dict(net=z["errors"]["net"],strict=z["errors"]["strict"],
                       net_rank=z["rank"]["net"],strict_rank=z["rank"]["strict"])
                for k,z in result["models"].items()},
        strategy={k:{p:z[p] for p in ("strict","value","net","saved","losses","strict_regret")}
                  for k,z in result["policies"].items()})


def compact_groups(analysis):
    groups = {}
    for g,x in analysis["groups"].items():
        groups[g]=dict(held=x["test_n"],included=x["scored_n"],train_groups=x["training_groups"],
          outcome=compact_report(x["result"]),
          parent_effect_error={k:{m:v[m] for m in ("net","strict","tools","calls")}
                               for k,v in x["transition"]["first"].items()})
    return dict(groups=groups,aggregate=analysis["aggregate"],excluded=analysis["excluded"])


def run():
    measured,lock = prospective.freeze_inputs()
    xfer,data = transfer.read_expected()
    rows = f.training_rows()
    if lock["training"]["primaryDigest"]!=f.training_id(rows):
        raise ValueError("frozen labels drifted")
    current = prospective.run(measured,lock,rows)
    raw = archive.ledger()
    session_result = session_eval.run(rows,raw,data,measured)
    transfer_result = transfer.evaluate(xfer,data)
    retro = {}
    for name,estimator in transfer.ESTIMATORS.items():
        x,cases = backtest.family_hidden(rows,estimator)
        retro[name]=dict(folds=compact_groups(x),hidden_design=backtest.double_holdout(rows,estimator),
                         fixed_utility_bbh=backtest.history_control(cases))
    scoreboards = native_comparison(data,session_result)
    online_models = {kind.__name__:online.run(rows,raw,data,kind)
                     for kind in (online.Calibration,online.Robust)}
    quality_diagnostic = dict(variation=quality.contrasts(rows),outside_primary=quality.probe(data))
    return f.compact(dict(prospective=current,retrospective=retro,transfer=transfer_result,
        session=session_result,online=online_models,quality=quality_diagnostic,
        native=scoreboards,promotion_allowed=False))


def compact_summary(full):
    p = full["prospective"]["frozen"]
    chosen = p["policies"]["joint"]
    ag = p["models"]["prediction"]
    s = full["session"]
    return dict(
        new_pilot=dict(design="four independent fresh synthetic tasks x four arms, no CLI here",
          execution=p["observed"],chosen={k:chosen[k] for k in ("net","strict","selected","saved")},
          same_choices_as_rule=chosen["selected"]==p["policies"]["explicit_read"]["selected"],
          prediction_wape=ag["errors"]["net"]["wape"],strict_rank=ag["rank"]["strict"],
          cost_rank=ag["rank"]["net"],quality_lead_established=False),
        family_cost_wape={k:v["folds"]["aggregate"]["models"]["prediction"]["errors"]["net"]["wape"]
                          for k,v in full["retrospective"].items()},
        transfer_cost_wape={k:v["metrics"]["net"]["wape"]
                            for k,v in full["transfer"]["panels"]["all"].items()},
        request_check=s["request_check"]["long"],whole_sessions=s["summary"],
        historical_control_only=full["native"],deployment="keep original settings")


def files(results):
    return {"prospective.json":results["prospective"],"groups.json":results["retrospective"],
            "transfer.json":results["transfer"],"sessions.json":results["session"],
            "diagnostics.json":dict(online=results["online"],quality=results["quality"]),
            "summary.json":compact_summary(results)}


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    group = p.add_mutually_exclusive_group()
    group.add_argument("--write",action="store_true",help="create files once")
    group.add_argument("--verify",action="store_true",help="byte-for-byte check")
    args = p.parse_args()
    out = run()
    if args.write or args.verify:
        for name,report in files(out).items():
            dest = f.RESULTS/name
            if args.write:
                f.write_new(dest,report)
            if dest.read_bytes()!=f.canonical(report):
                raise ValueError(name+" differs")
            print(name,f.digest(dest.read_bytes()))
    else:
        print(json.dumps(compact_summary(out),indent=2,allow_nan=False))
