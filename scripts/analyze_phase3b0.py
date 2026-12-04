"""Independent paired bootstrap on sealed rows and measured recovery costs."""
import argparse
import collections
import csv
import json
import math
import statistics
from pathlib import Path

import numpy as np

from analyze_phase3a import verify_seal
from review_audit_metadata import execution_metadata

ROOT = Path(__file__).resolve().parents[1]


def estimate(group, metric, *, primary=False):
    units = collections.defaultdict(list)
    for row in group:
        units[row["family_id"]].append(metric(row))
    vector = np.array([np.mean(units[key]) for key in sorted(units)])
    rng = np.random.default_rng(704311)
    draws = vector[rng.integers(len(vector), size=(20000,len(vector)))].mean(axis=1)
    def ci(alpha):
        return np.quantile(draws, [alpha/2,1-alpha/2]).tolist()
    return {"n":len(vector),"mean":float(vector.mean()),"sd":float(vector.std(ddof=1)) if len(vector)>1 else None,
            "ci95":ci(.05),"adjusted_ci":ci(.05/12) if primary else None}


def analyze(path):
    verify_seal(path)
    summary=json.loads((path/"summary.json").read_text())
    provenance=json.loads((path/"provenance.json").read_text())
    cfg=provenance["config"]
    split="confirmation" if summary["stage"]=="confirmation" else "discovery"
    rows=[json.loads(line) for line in (path/"raw.jsonl").read_text().splitlines()]
    assert len(rows)==summary["rows"]
    group=collections.defaultdict(list)
    keys=set()
    for row in rows:
        key=(row["case"],row["id"])
        assert key not in keys
        keys.add(key)
        group[row["case"]].append(row)
    effects=[]
    geom=[]
    for cell in cfg["cells"]:
        case=cell["name"]
        cohort=group[case]
        source=ROOT/cfg["data_root"]/f'{cell["task"]}-{split}.jsonl'
        identities={r["id"]:r["input_sha256"] for r in map(json.loads,source.read_text().splitlines()[:cell["count"]])}
        assert {r["id"]:r["input_sha256"] for r in cohort}==identities
        strategies=[s for s in cohort[0]["strategies"] if s not in {"full","full_null"}]
        pairs=[(s,"full") for s in strategies]+[("freeze","local_all")]
        if "full_null" in cohort[0]["strategies"]: pairs += [("full","full_null"),("full","none")]
        for strategy,baseline in pairs:
            metrics=["W1","W8","W32","W128","positions2-8","positions9-32","positions33-128"] if cell["task"]=="wiki" else ["correct","answer_probability"]
            for metric in metrics:
                def score(row, strategy):
                    if strategy=="none":
                        return 0.
                    value=row["strategies"][strategy]
                    scores=value.get("scores", value)
                    if metric.startswith("W"):
                        number=int(metric[1:])
                        values=scores["token_nll"][:number]
                        mean=float(np.mean(values))
                        assert len(values)==number and abs(mean-scores["windows"][str(number)]["nll"])<1e-5
                        return mean
                    if metric.startswith("positions"):
                        start,end=map(int,metric.removeprefix("positions").split("-"))
                        return float(np.mean(scores["token_nll"][start-1:end]))
                    return scores[metric]
                primary=summary["stage"]=="confirmation" and cell["task"]=="wiki" and metric=="W8" and (strategy,baseline) in {("local_all","full"),("freeze","local_all")}
                e=estimate(cohort,lambda r:score(r,strategy)-score(r,baseline),primary=primary)
                effects.append({"case":case,"task":cell["task"],"strategy":strategy,"baseline":baseline,
                                "metric":metric,**e})
        for r in cohort:
            if not r["decomposition"]:
                continue
            for layer,states in r["decomposition"].items():
                for state, vals in states.items():
                    assert vals["decomposition_max_abs_residual"]<=1e-9
                    square=vals["local_relative_l2"]**2+vals["cross_relative_l2"]**2+2*vals["cross_dot_over_reference_sq"]
                    assert np.isclose(square,vals["total_relative_l2"]**2,rtol=1e-7,atol=1e-12)
                    geom.append({"case":case,"id":r["id"],"layer":int(layer),"state":state,**vals,
                                 "strategy_delta_W8":r["strategies"]["local_all"]["scores"].get("windows",{}).get("8",{}).get("delta_nll"),
                                 "head_split":r["heads"][layer] if r["heads"] else None})
    interactions=[]
    if summary["stage"] == "confirmation":
        for label,left,right in (("gap_128_minus_32_at_w83","w83-g128","w83-g32"),
                                  ("w67_minus_w83_at_gap128","w67-g128","w83-g128")):
            partner={row["id"]:row for row in group[right]}
            assert set(partner)=={row["id"] for row in group[left]}
            for hypothesis,name,reference in (("H1","freeze","local_all"),("H2","local_all","full")):
                def delta(row):
                    return float(np.mean(np.array(row["strategies"][name]["scores"]["token_nll"][:8])
                                        -np.array(row["strategies"][reference]["scores"]["token_nll"][:8])))
                effect=estimate(group[left],lambda row:delta(row)-delta(partner[row["id"]]))
                interactions.append({"comparison":label,"hypothesis":hypothesis,**effect})
    return {"summary":summary,"effects":effects,"geometry":geom,"interactions":interactions,
            "source_commit":provenance["git_commit"]}


def cost(path):
    verify_seal(path)
    results=[]
    inputs=json.loads((path/"samples.json").read_text())
    def med(row,key):
        return statistics.median(v["phase"].get(key,{"wall_seconds":0})["wall_seconds"] for v in row["timed"])
    for row in inputs:
        visits=row["timed"]
        median=lambda key:statistics.median(v[key] for v in visits)
        g=row["gap"]
        full=next(r for r in inputs if r["gap"]==g and r["strategy"]=="full")
        freeze=next(r for r in inputs if r["gap"]==g and r["strategy"]=="freeze")
        naive_gain=med(full,"gap")-med(freeze,"gap")
        record=max(0,med(row,"gap")-med(freeze,"gap")) if row["strategy"] in {"freeze_log","local_token","local_chunk"} else 0
        switch=med(row,"switch_narrow")+med(row,"switch_full")
        recovery=med(row,"recovery")
        extra_copy=med(row,"checkpoint_copy")+med(row,"suffix_checkpoint_copy")
        results.append({"strategy":row["strategy"],"gap":g,
                        "request_wall":median("request_wall_seconds"),"gap_per_token":med(row,"gap")/g,
                        "recovery":recovery,"switch":switch,"record_proxy":record,
                        "copy":extra_copy,"input_sha256":row["input_sha256"],
                        "measured_net_vs_full":statistics.median(v["request_wall_seconds"] for v in full["timed"])-median("request_wall_seconds"),
                        "budget_net":naive_gain-record-switch-recovery-extra_copy if row["strategy"] not in {"full","contiguous"} else None,
                        "cache_bytes":median("physical_cache_bytes"),"token_bytes":median("input_token_buffer_bytes"),
                        "hidden_bytes":median("hidden_trace_bytes"),"peak_bytes":max(v["peak_bytes"] for v in visits)})
    return {"summary":json.loads((path/"summary.json").read_text()),"timings":results}


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--runs",nargs="+",required=True)
    p.add_argument("--cost",nargs="*",default=[])
    p.add_argument("--output",required=True)
    a=p.parse_args()
    output=ROOT/a.output
    output.mkdir(parents=True,exist_ok=False)
    experiments=[analyze(ROOT/n) for n in a.runs]
    timings=[cost(ROOT/n) for n in a.cost]
    evidence={"status":"PASS","analysis_execution":execution_metadata(__file__),
              "runs":experiments,"cost":timings}
    (output/"summary.json").write_text(json.dumps(evidence,indent=2,allow_nan=False)+"\n")
    with (output/"effects.csv").open("w",newline="") as stream:
        fields=["model","stage","case","task","strategy","baseline","metric","n","mean","sd","ci95","adjusted_ci"]
        writer=csv.DictWriter(stream,fieldnames=fields,lineterminator="\n")
        writer.writeheader()
        for item in experiments:
            for row in item["effects"]:
                writer.writerow({"model":item["summary"]["model"],"stage":item["summary"]["stage"],**row})
    print("PASS",[(m["summary"]["model"],m["summary"]["rows"]) for m in experiments])


if __name__=="__main__":
    main()
