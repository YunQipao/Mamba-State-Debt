"""Independent CPU checks and paired document/family bootstrap for Phase 3A."""
import argparse
import collections
import csv
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from review_audit_metadata import execution_metadata

ROOT = Path(__file__).resolve().parents[1]
SEED = 832028
RESAMPLES = 20000


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_seal(path):
    manifest = read(path / "seal.json")["files"]
    observed = {p.relative_to(path).as_posix() for p in path.rglob("*") if p.is_file() and p.name != "seal.json"}
    assert observed == manifest.keys(), path
    for filename, record in manifest.items():
        assert sha(path / filename) == record["sha256"], (path, filename)


def paired(rows, metric):
    by_family = collections.defaultdict(list)
    for row in rows:
        by_family[row["family_id"]].append(metric(row))
    values = np.array([np.mean(by_family[k]) for k in sorted(by_family)])
    rng = np.random.default_rng(SEED)
    means = values[rng.integers(len(values), size=(RESAMPLES, len(values)))].mean(1)
    return {
        "units": len(values), "mean": float(values.mean()), "unit_sd": float(values.std(ddof=1)) if len(values) > 1 else None,
        "ci95": np.quantile(means, [0.025, 0.975]).tolist(),
        "ci98_75": np.quantile(means, [0.00625, 0.99375]).tolist(),
    }


def check_records(records, cohort, cfg, stage):
    seen = set()
    for row in records:
        source = cohort[row["id"]]
        assert row["family_id"] == source["family_id"] and row["input_sha256"] == source["input_sha256"]
        digest = hashlib.sha256(json.dumps(source["tokens"], separators=(",", ":")).encode()).hexdigest()
        assert digest == source["input_sha256"]
        if source["task"] == "recall" and "null_input_sha256" in row:
            assert row["null_input_sha256"] == source["null_sha256"]
        key = (row["id"], row["case"])
        assert key not in seen
        seen.add(key)
        assert row["cell"] in cfg["stages"][stage]
        assert row["cell"]["name"] == row["case"]
        assert set(row["cell"]["strategies"]).issubset(row["strategies"])
        strategies = row["strategies"]
        base = strategies["full"]["scores"]
        for name, strategy in strategies.items():
            scores = strategy if name == "full_null" else strategy["scores"]
            if row["task"] == "wiki":
                nll = np.asarray(scores["token_nll"])
                delta = nll - base["token_nll"]
                for window, stored in scores["windows"].items():
                    w = int(window)
                    assert abs(float(delta[:w].mean()) - stored["delta_nll"]) < 1e-5
                    assert abs(float(nll[:w].mean()) - stored["nll"]) < 1e-5
                    assert abs(float(np.mean(scores["token_kl"][:w])) - stored["kl_full_to_strategy"]) < 1e-5
            else:
                logits = np.array(scores["four_logits"])
                label = source["label_ids"][int(np.argmax(logits))]
                assert label == scores["prediction"]
                assert scores["correct"] == int(label == source["target_token"])
                assert abs(math.exp(-scores["answer_nll"]) - scores["answer_probability"]) < 2e-7
        if row["replay_shadow_parity"] is not None:
            assert row["replay_shadow_parity"]["pass"]
        for layer in (row["trace_decomposition"] or {}).values():
            for state in layer.values():
                assert state["decomposition_max_abs_residual"] < 1e-9
                expected = state["local_relative_l2"]**2 + state["cross_relative_l2"]**2 + 2*state["cross_dot_over_reference_sq"]
                assert np.isclose(state["total_relative_l2"]**2, expected, rtol=1e-8, atol=1e-12)
    required = set()
    for cell in cfg["stages"][stage]:
        matches = [row["id"] for row in cohort.values() if row["task"] == cell["task"]]
        required.update((identifier, cell["name"]) for identifier in matches[:cell["count"]])
    assert seen == required


def analyze(directory):
    verify_seal(directory)
    summary = read(directory / "summary.json")
    prov = read(directory / "provenance.json")
    cfg = prov["config"]
    stage = summary["stage"]
    split = "confirmation" if stage == "confirmation" else "discovery"
    data = ROOT / cfg["data_root"]
    verify_seal(data)
    cohort = {}
    for task in ("wiki", "recall"):
        path = data / f"{task}-{split}.jsonl"
        assert sha(path) == read(data/"summary.json")["manifest"][f"{task}-{split}"]["sha256"]
        for line in path.read_text().splitlines():
            r = json.loads(line)
            cohort[r["id"]] = r
    raw = directory / "raw.jsonl"
    assert sha(raw) == summary["raw_sha256"]
    records = [json.loads(line) for line in raw.read_text().splitlines()]
    assert len(records) == summary["rows"]
    check_records(records, cohort, cfg, stage)
    groups = collections.defaultdict(list)
    for record in records:
        groups[record["case"]].append(record)
    effects = []
    for name, rows in groups.items():
        task = rows[0]["task"]
        names = set(rows[0]["strategies"]) - {"full", "full_null"}
        contrasts = [(s, "full") for s in sorted(names)]
        if "local_all" in names and "freeze" in names:
            contrasts.append(("freeze", "local_all"))
        if "shadow" in names and "freeze" in names:
            contrasts.append(("freeze", "shadow"))
        for strategy, baseline in contrasts:
            if task == "wiki":
                post_effect = paired(rows, lambda r: np.mean(
                    np.array(r["strategies"][strategy]["scores"]["token_nll"][1:8])
                    - np.array(r["strategies"][baseline]["scores"]["token_nll"][1:8])
                ))
                effects.append({"case":name, "task":task, "strategy":strategy, "reference":baseline,
                                "metric":"delta_nll_positions_2_to_8", "window":None, **post_effect})
                for w in cfg["windows"]:
                    def value(r, s, w=w):
                        return r["strategies"][s]["scores"]["windows"][str(w)]["nll"]
                    result = paired(rows, lambda r: value(r, strategy) - value(r, baseline))
                    effects.append({"case":name, "task":task, "strategy":strategy, "reference":baseline, "metric":"delta_nll", "window":w, **result})
            else:
                for metric in ("correct", "answer_probability", "answer_nll"):
                    result = paired(rows, lambda r: r["strategies"][strategy]["scores"][metric] - r["strategies"][baseline]["scores"][metric])
                    effects.append({"case":name, "task":task, "strategy":strategy, "reference":baseline, "metric":metric, "window":None, **result})
        if task == "recall":
            effects.extend([
                {"case":name, "task":task, "strategy":"full", "reference":"none", "metric":"correct", "window":None,
                 **paired(rows, lambda r: r["strategies"]["full"]["scores"]["correct"])},
                {"case":name, "task":task, "strategy":"full", "reference":"full_null", "metric":"correct", "window":None,
                 **paired(rows, lambda r: r["strategies"]["full"]["scores"]["correct"] - r["strategies"]["full_null"]["correct"])},
            ])
    trajectories = {}
    for name, rows in groups.items():
        ds = [r["trace_decomposition"] for r in rows if r["trace_decomposition"] is not None]
        if ds:
            trajectories[name] = {}
            for i in ds[0]:
                trajectories[name][i] = {
                    state: {
                        key: float(np.median([layers[i][state][key] for layers in ds]))
                        for key in ("local_relative_l2", "cross_relative_l2", "total_relative_l2", "cross_dot_over_reference_sq")
                    } for state in ("conv", "ssm")
                }
    return {"summary":summary, "effects":effects, "trajectories":trajectories, "source_commit":prov["git_commit"]}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", nargs="+", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    path = ROOT / args.output
    path.mkdir(parents=True, exist_ok=False)
    analyses = [analyze(ROOT / name) for name in args.runs]
    result = {"status":"PASS", "bootstrap_seed":SEED, "resamples":RESAMPLES, "analyses":analyses,
              "audit_execution":execution_metadata(__file__, numpy_version=np.__version__),
              "run_seals":{name: sha(ROOT/name/"seal.json") for name in args.runs}}
    (path/"summary.json").write_text(json.dumps(result, indent=2, allow_nan=False)+"\n")
    with (path/"effects.csv").open("w", newline="") as stream:
        fields = ["model","stage","case","task","strategy","reference","metric","window","units","mean","unit_sd","low95","high95","low98_75","high98_75"]
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for analysis in analyses:
            for effect in analysis["effects"]:
                row = {field:effect[field] for field in fields if field in effect}
                row.update(model=analysis["summary"]["model"], stage=analysis["summary"]["stage"],
                           low95=effect["ci95"][0], high95=effect["ci95"][1],
                           low98_75=effect["ci98_75"][0], high98_75=effect["ci98_75"][1])
                writer.writerow(row)
    print("PASS", [(r["summary"]["stage"], r["summary"]["model"], r["summary"]["rows"]) for r in analyses])


if __name__ == "__main__":
    main()
