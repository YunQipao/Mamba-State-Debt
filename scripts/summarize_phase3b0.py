"""Summarize held-out effects and plot measured recovery tradeoffs."""
import argparse
import hashlib
import json
import statistics
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from review_audit_metadata import execution_metadata


MODELS=("mamba2-130m","mamba2-370m")
CONDITIONS=("w83-g128","w67-g128","w83-g32")
LABELS=("83% / gap 128","67% / gap 128","83% / gap 32")


def find(run, case, strategy, baseline, metric):
    return next(e for e in run["effects"] if
                (e["case"],e["strategy"],e["baseline"],e["metric"])==(case,strategy,baseline,metric))


def evaluate(confirmation):
    decisions={}
    for h, strategy, baseline in (("H1","freeze","local_all"),("H2","local_all","full")):
        decisions[h]={}
        for case in CONDITIONS:
            rows={m:find(confirmation[m],case,strategy,baseline,"W8") for m in MODELS}
            cis=[row["adjusted_ci"] for row in rows.values()]
            if all(v[0]>.02 for v in cis):
                verdict="SUPPORTED"
            elif all(-.02<=v[0]<=v[1]<=.02 for v in cis):
                verdict="EQUIVALENT"
            else:
                verdict="INCONCLUSIVE_OR_SCOPE_LIMITED"
            decisions[h][case]={"models":rows,"verdict":verdict}
    return decisions


def plot_quality(decisions,out):
    fig,axes=plt.subplots(1,2,figsize=(9.6,3.8),layout="constrained")
    for h,ax in zip(("H1","H2"),axes):
        ax.axhspan(-.02,.02,facecolor="#eceff2")
        ax.axhline(0,color="#41464b",lw=1)
        for j,m in enumerate(MODELS):
            rows=[decisions[h][case]["models"][m] for case in CONDITIONS]
            v=np.array([r["mean"] for r in rows])
            bounds=np.array([r["adjusted_ci"] for r in rows])
            x=np.arange(len(rows))+(j-.5)*.12
            ax.errorbar(x,v,yerr=[v-bounds[:,0],bounds[:,1]-v],fmt="o",capsize=4,
                        color=("#2360a2","#bd5730")[j],label=m)
        ax.set_xticks(range(len(LABELS)),LABELS,rotation=12)
        ax.set_title(h+" • "+("Freeze − Local" if h=="H1" else "Local − Full"),loc="left")
        ax.set_ylabel("W8 paired ΔNLL (nats/token)")
        ax.spines[["top","right"]].set_visible(False)
    axes[-1].legend(frameon=False)
    fig.suptitle("Independent WikiText confirmation · adjusted 99.58% intervals")
    fig.savefig(out/"confirmation.png",dpi=190)
    plt.close(fig)


def plot_recovery_windows(confirmation,out):
    windows=("W1","W8","W32","W128")
    contrasts=(("Freeze − Local","freeze","local_all"),("Local − Full","local_all","full"),
               ("Freeze − Full","freeze","full"))
    trajectories={}
    fig,axes=plt.subplots(1,2,figsize=(9.6,3.8),layout="constrained")
    for model,ax in zip(MODELS,axes):
        ax.axhline(0,color="#84909a",lw=.8)
        trajectories[model]={}
        for (label,strategy,baseline),color in zip(contrasts,("#558066","#2360a2","#bd5730")):
            rows=[find(confirmation[model],"w83-g128",strategy,baseline,w) for w in windows]
            means=[row["mean"] for row in rows]
            limits=np.array([row["ci95"] for row in rows])
            ax.plot(windows,means,marker="o",color=color,label=label)
            ax.fill_between(windows,limits[:,0],limits[:,1],color=color,alpha=.10)
            trajectories[model][strategy+"-"+baseline]=rows
        ax.set_title(model,loc="left")
        ax.set_xlabel("Cumulative window after re-expansion")
        ax.set_ylabel("Paired ΔNLL (nats/token)")
        ax.spines[["top","right"]].set_visible(False)
    axes[-1].legend(frameon=False)
    fig.suptitle("83% / gap 128 · secondary trajectory summaries with 95% intervals")
    fig.savefig(out/"recovery-windows.png",dpi=190)
    plt.close(fig)
    return trajectories


def geometry(diag):
    result={}
    for model,run in diag.items():
        cases={}
        for case in sorted({e["case"] for e in run["geometry"]}):
            rows=[r for r in run["geometry"] if r["case"]==case]
            per_state={}
            for state in ("conv","ssm"):
                selected=[r for r in rows if r["state"]==state]
                if not selected:
                    continue
                max_layer=max(r["layer"] for r in selected)
                levels={}
                for level,index in (("first",0),("middle",(max_layer+1)//2),("tail",max_layer)):
                    rr=[r for r in selected if r["layer"]==index]
                    levels[level]={k:statistics.median(x[k] for x in rr) for k in (
                        "local_relative_l2","cross_relative_l2","total_relative_l2","cross_dot_over_reference_sq")}
                    if state=="ssm":
                        for head in ("active","paused"):
                            samples=[x["head_split"][head]["upstream"] for x in rr if head in x["head_split"]]
                            levels[level][head+"_upstream"]=statistics.median(samples) if samples else None
                per_state[state]=levels
            cases[case]=per_state
        result[model]=cases
    return result


def plot_pareto(data,diag,out):
    fig,axes=plt.subplots(1,2,figsize=(10.5,4.6),layout="constrained",sharey=True)
    mapping={"full":None,"freeze":"freeze","local_token":"local_all","local_chunk":"local_all",
             "full_gap_chunk":"full_gap_recompute","partial_full_suffix32":"partial_full_suffix32"}
    points={}
    names={"full":"Full","freeze":"Natural","local_token":"Serial local","local_chunk":"Chunk local",
           "full_gap_chunk":"Full-gap chunk","partial_full_suffix32":"Suffix-32"}
    for m,ax in zip(MODELS,axes):
        rows=[row for r in data["cost"] if r["summary"]["model"]==m
              for row in r["timings"] if row["gap"]==128 and row["strategy"] in mapping]
        points[m]=[]
        for row in rows:
            s=row["strategy"]
            value=(find(diag[m],"all-g128",mapping[s],"full","W8") if mapping[s] else
                   {"mean":0.,"ci95":[0.,0.]})
            points[m].append({**row,"quality":value})
        best_loss=float("inf")
        frontier=[]
        for row in sorted(points[m],key=lambda p:(p["request_wall"],p["quality"]["mean"])):
            loss=row["quality"]["mean"]
            row["on_mean_frontier"]=loss<best_loss
            if row["on_mean_frontier"]:
                best_loss=loss
                frontier.append(row)
        ax.plot([r["request_wall"] for r in frontier],[r["quality"]["mean"] for r in frontier],
                color="#3e876b",lw=1.3,alpha=.8)
        for r in points[m]:
            y=r["quality"]["mean"]
            marker_size=24+140*(min(r["recovery"],1)**.5)
            ax.scatter(r["request_wall"],y,s=marker_size,color="#3e876b" if r["on_mean_frontier"] else "#2360a2",
                       marker="D" if r["on_mean_frontier"] else "o",
                       alpha=.8,edgecolors="white",linewidth=.5)
            offsets={"full":(5,6),"freeze":(-5,9),"local_token":(-8,11),"local_chunk":(-4,-16),
                     "full_gap_chunk":(-4,12),"partial_full_suffix32":(5,-16)}
            ax.annotate(names[r["strategy"]],(r["request_wall"],y),xytext=offsets[r["strategy"]],
                        textcoords="offset points",ha="right" if offsets[r["strategy"]][0]<0 else "left",fontsize=8)
        ax.axhline(0,color="#9a9fa4",lw=.8)
        ax.set_title(m,loc="left")
        ax.set_xlabel("Median end-to-end request time (s)")
        ax.spines[["top","right"]].set_visible(False)
        ax.margins(.14,.24)
    axes[0].set_ylabel("Discovery W8 ΔNLL vs Full")
    fig.suptitle("128-token gap · marker size reflects recovery time")
    fig.savefig(out/"recovery-pareto.png",dpi=190)
    plt.close(fig)
    return points


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--analysis",required=True,type=Path)
    p.add_argument("--output",required=True,type=Path)
    a=p.parse_args()
    source=a.analysis.read_bytes()
    data=json.loads(source)
    confirmation={r["summary"]["model"]:r for r in data["runs"] if r["summary"]["stage"]=="confirmation"}
    diag={r["summary"]["model"]:r for r in data["runs"] if r["summary"]["stage"]=="diagnostics"}
    assert set(confirmation)==set(diag)==set(MODELS)
    results=evaluate(confirmation)
    a.output.mkdir(exist_ok=True,parents=True)
    plot_quality(results,a.output)
    trajectories=plot_recovery_windows(confirmation,a.output)
    points=plot_pareto(data,diag,a.output)
    artifact={"analysis_sha256":hashlib.sha256(source).hexdigest(),
              "summarizer_execution":execution_metadata(__file__,numpy_version=np.__version__,
                                                        matplotlib_version=matplotlib.__version__),
              "decisions":results,"geometry":geometry(diag),"pareto_points":points,
              "recovery_windows":trajectories,
              "confirmed_recall":{m:[e for e in r["effects"] if e["task"]=="recall"] for m,r in confirmation.items()},
              "width_gap_interactions":{m:r["interactions"] for m,r in confirmation.items()},
              "cost":data["cost"]}
    (a.output/"decision-evidence.json").write_text(json.dumps(artifact,indent=2,allow_nan=False)+"\n")
    print({h:{case:r["verdict"] for case,r in by_case.items()} for h,by_case in results.items()})


if __name__=="__main__":
    main()
