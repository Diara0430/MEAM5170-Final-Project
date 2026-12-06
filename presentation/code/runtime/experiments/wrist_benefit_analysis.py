"""Fit on paired development interventions; evaluate the frozen selector on disjoint throws."""
import argparse
import csv
import json
from collections import Counter
from itertools import product
from pathlib import Path

import numpy as np
from scipy.stats import rankdata, spearmanr

from controllers.wrist_benefit import design, predict_gain, use_turn

PROFILES = ("normal","noisy","corrected")
METHODS = ("torque","finger","both")


def read_batch(batch, seeds, modes):
    trials = {}
    for profile in PROFILES:
        with Path("runs",batch+"_"+profile+".csv").open(encoding="utf-8") as f:
            for row in csv.DictReader(f):
                key = int(row["seed"]),int(row["case"]),row["profile"]
                mode = row["mode"]
                if row["profile"] != profile or mode in trials.setdefault(key,{}):
                    raise ValueError("Duplicate or misplaced run")
                check = int(row["held"]) and float(row["speed"])<=1 and float(row["accel"])<=4 and float(row["range_margin"])>=0 and float(row["force"])<=1.000001
                if bool(check) != bool(int(row["qualified"])):
                    raise ValueError("Qualification invariant failed")
                if int(row["delivered"]) and not float(row["requested"]):
                    raise ValueError("Unrequested turn")
                trials[key][mode] = row
    if set(trials)!=set(product(seeds,range(8),PROFILES)) or any(set(p)!=set(modes) for p in trials.values()):
        raise ValueError("Incomplete paired batch")
    return trials


def features(row):
    return (row["prediction"],float(row["margin"])) if row["prediction"] else None


def action(rule, row):
    return bool(float(row["available"]) and use_turn(features(row),rule))


def effect(trial, which):
    return int(trial["turn"][which])-int(trial["keep"][which])


def fit(trials, method):
    eligible = [p for p in trials.values() if p["keep"]["prediction"] and float(p["keep"]["available"])]
    if not eligible:
        raise ValueError("No actionable baseline forecasts in training")
    sample = [features(p["keep"]) for p in eligible]
    margins = [margin for _,margin in sample]
    center = float(np.median(margins))
    scale = max(.1,float(np.subtract(*np.percentile(margins,[75,25]))))
    x = np.stack([design(part,margin,center,scale,method) for part,margin in sample])
    y = np.array([[effect(p,m) for m in ("qualified","held")] for p in eligible])
    penalty = 8*np.eye(x.shape[1])
    penalty[0,0] = 0.
    coef = np.linalg.solve(x.T@x + penalty,x.T@y)
    return dict(method=method,median=center,scale=scale,coef=coef.tolist())


def labels(trials, chosen):
    selected = [p for key,p in trials.items() if chosen[key]]
    q = [effect(p,"qualified") for p in selected]
    h = [effect(p,"held") for p in selected]
    pos = sum(effect(p,"qualified")==1 for p in trials.values())
    neg = sum(effect(p,"qualified")==-1 for p in trials.values())
    return dict(total=len(trials),selected=len(q),all_rescues=pos,all_losses=neg,
                rescued=q.count(1),harmed=q.count(-1),tied=q.count(0),qualified_net=sum(q),
                hold_rescues=h.count(1),hold_losses=h.count(-1),held_net=sum(h))


def rank_auc(trials,rule):
    scores = [(predict_gain(features(p["keep"]),rule)[0],effect(p,"qualified"))
              for p in trials.values() if features(p["keep"]) and float(p["keep"]["available"])]
    def auc(rows, positive):
        if not rows:
            return None
        estimates,diffs = np.array(rows).T
        pos = diffs==positive
        n = int(pos.sum())
        if not n or n==len(rows):
            return None
        return float((rankdata(estimates)[pos].sum() - n*(n+1)/2)/(n*(len(rows)-n)))
    return dict(rescue_vs_rest=auc(scores,1),rescue_vs_loss=auc([v for v in scores if v[1]],1))


def train(trials):
    scores = {}
    for method in METHODS:
        decisions = {}
        for held_seed in sorted({k[0] for k in trials}):
            model = fit({k:p for k,p in trials.items() if k[0]!=held_seed},method)
            decisions.update({k:action(model,p["keep"]) for k,p in trials.items() if k[0]==held_seed})
        scores[method] = labels(trials,decisions)
    good = [m for m in METHODS if scores[m]["qualified_net"]>0 and scores[m]["held_net"]>=0]
    best = max(good,key=lambda m:(scores[m]["qualified_net"],-scores[m]["selected"],-METHODS.index(m))) if good else "both"
    bundle = {m:fit(trials,m) for m in METHODS}
    return bundle[best], dict(folds=scores,models=bundle,exploratory=not good,chosen=best)


def clustered(trials, mode, base, chosen=None):
    table = []
    for s,c in sorted({key[:2] for key in trials}):
        block = [trials[s,c,p] for p in PROFILES]
        table.append([np.mean([(int(r[mode][metric])-int(r[base][metric])) *
                               (chosen is None or chosen[s,c,profile]) for profile,r in zip(PROFILES,block)])
                      for metric in ("held","qualified")])
    diffs = np.array(table)
    rng = np.random.default_rng(517)
    draws = diffs[rng.integers(len(diffs),size=(10000,len(diffs)))].mean(axis=1)
    return {m:[float(100*diffs[:,i].mean()),*map(float,100*np.percentile(draws[:,i],[2.5,97.5]))]
            for i,m in enumerate(("held","qualified"))}


def diagnostics(trials):
    neutral = [p["keep"] for p in trials.values()]
    comparable = [r for r in neutral if features(r) and r["actual_parts"] and r["actual_margin"]]
    def pct(values,quantiles):
        return list(map(float,np.percentile(values,quantiles))) if len(values) else []
    expected = np.array([float(r["margin"]) for r in comparable])
    actual = np.array([float(r["actual_margin"]) for r in comparable])
    freq = Counter(r["actual_parts"] for r in comparable)
    return dict(comparable=len(comparable),features=sum(bool(features(r)) for r in neutral),
                exact=sum(r["prediction"]==r["actual_parts"] for r in comparable),
                any_overlap=sum(bool(set(r["prediction"].split("+")) & set(r["actual_parts"].split("+"))) for r in comparable),
                actual_mode_count=max(freq.values(),default=0),actual_mix=freq,
                predicted_mix=Counter(r["prediction"] for r in neutral if features(r)),
                reserve_actual_pct10_50_90=pct(actual,[10,50,90]),reserve_predicted_pct10_50_90=pct(expected,[10,50,90]),
                reserve_error_pct50_90=pct(np.abs(expected-actual),[50,90]),
                reserve_spearman=float(spearmanr(expected,actual).statistic) if len(set(expected))>1 and len(set(actual))>1 else None,
                cost_pct50_90=pct([float(r["feature_ms"]) for r in neutral if r["feature_ms"]],[50,90]))


def palm_ring_result(trials):
    chosen = {k:action({"method":"palm_ring"},p["keep"]) for k,p in trials.items()}
    result = labels(trials,chosen)
    result["selective_vs_keep"] = clustered(trials,"turn","keep",chosen)
    return result


def summary(trials, models=None, selector=None):
    rows = list(trials.values())
    modes = rows[0].keys()
    out = dict(n=len(rows),launches=len({k[:2] for k in trials}),diagnostics=diagnostics(trials))
    out["outcomes"] = {m:{field:sum(int(p[m][field]) for p in rows) for field in ("held","qualified","delivered","accepted")} for m in modes}
    actionable = {k:p for k,p in trials.items() if features(p["keep"]) and float(p["keep"]["available"])}
    out["contact_groups"] = {}
    for part in sorted({p["keep"]["prediction"] for p in actionable.values()}):
        matches = {k:p for k,p in actionable.items() if p["keep"]["prediction"]==part}
        out["contact_groups"][part] = labels(matches, dict.fromkeys(matches,True))
    if models:
        out["tested_rules"] = {}
        for name,rule in models.items():
            chosen = {k:action(rule,p["keep"]) for k,p in trials.items()}
            out["tested_rules"][name] = dict(**labels(trials,chosen),**rank_auc(trials,rule))
    if "select" in modes:
        out["palm_ring"] = palm_ring_result(trials)
        live = {k:bool(int(p["select"]["delivered"])) for k,p in trials.items()}
        out["live_labels"] = labels(trials,live)
        across_views = Counter()
        for seed,case in {k[:2] for k in trials}:
            diffs = [effect(trials[seed,case,p],"qualified") for p in PROFILES]
            if 1 in diffs and -1 in diffs:
                across_views["both_gain_and_loss"] += 1
            elif 1 in diffs:
                across_views["gain_without_loss"] += 1
            elif -1 in diffs:
                across_views["loss_without_gain"] += 1
            else:
                across_views["ties_only"] += 1
        out["per_throw_three_views"] = across_views
        comparable = {k:p for k,p in trials.items() if int(p["turn"]["delivered"]) and
                      all(features(p[m]) and float(p[m]["available"]) for m in ("keep","turn","select")) and
                      len({action(selector,p[m]) for m in ("keep","turn","select")})==1}
        out["matched_labels"] = labels(comparable,{k:live[k] for k in comparable})
        for m in ("keep","plain"):
            out["select_vs_"+m] = clustered(trials,"select",m)
        out["keep_vs_plain"] = clustered(trials,"keep","plain")
        out["per_profile"]={prof:{m:[sum(int(p[m][f]) for k,p in trials.items() if k[2]==prof)
                                      for f in ("held","qualified")] for m in modes} for prof in PROFILES}
    return out


def save_pairs(trials, rule, path):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = None
        for (seed,case,profile),pair in sorted(trials.items()):
            neutral = pair["keep"]
            x = features(neutral)
            score = predict_gain(x,rule) if x and rule["method"] != "palm_ring" else (None,None)
            row = dict(seed=seed,case=case,profile=profile,forecast_parts=neutral["prediction"],
                       forecast_reserve_Nm=neutral["margin"],decision_s=neutral["decision_s"],
                       action_angle_deg=neutral["available"],predicted_qualification_gain=score[0],
                       predicted_hold_gain=score[1],pick_from_neutral=int(action(rule,neutral)),
                       live_turn=int(pair["select"]["delivered"]),paired_turn_delivered=int(pair["turn"]["delivered"]),
                       keep_qualified=int(neutral["qualified"]),turn_qualified=int(pair["turn"]["qualified"]),
                       keep_held=int(neutral["held"]),turn_held=int(pair["turn"]["held"]),
                       qualification_difference=effect(pair,"qualified"),hold_difference=effect(pair,"held"))
            if writer is None:
                writer = csv.DictWriter(f,fieldnames=row)
                writer.writeheader()
            writer.writerow(row)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--batch",required=True)
    ap.add_argument("--seeds",nargs="+",type=int,required=True)
    ap.add_argument("--train",action="store_true")
    ap.add_argument("--fit",type=Path)
    ap.add_argument("--live-rule",type=Path,help="Alternative frozen rule actually used for the select arm")
    args = ap.parse_args()
    modes = ("turn","keep") if args.train else ("turn","keep","plain","select")
    trials = read_batch(args.batch,args.seeds,modes)
    if args.train:
        rule, training = train(trials)
        out = dict(**summary(trials),training=training)
        Path("runs",args.batch+"_rule.json").write_text(json.dumps(rule,indent=2))
    else:
        train_info = json.loads(args.fit.read_text())["training"]
        models = train_info["models"]
        rule = json.loads(args.live_rule.read_text()) if args.live_rule else models[train_info["chosen"]]
        out = summary(trials,models,rule)
        out["live_rule"] = rule["method"]
        save_pairs(trials,rule,Path("runs",args.batch+"_pairs.csv"))
    Path("runs",args.batch+"_summary.json").write_text(json.dumps(out,indent=2))
    print(json.dumps(out.get("training",{}).get("folds",out.get("live_labels",{}))))
    print(json.dumps(out["outcomes"]))
