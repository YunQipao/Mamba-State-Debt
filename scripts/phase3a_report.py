"""Build scientific figures and the evidence-based Phase 3A decision from audited runs."""
import argparse
import json
import statistics
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
MODELS = ("mamba2-130m", "mamba2-370m")
COLORS = {"mamba2-130m": "#1f6093", "mamba2-370m": "#b55629"}


def read(path):
    return json.loads(path.read_text())


def effect(analysis, case, strategy, reference, metric, window=None):
    matches = [r for r in analysis["effects"] if
               (r["case"], r["strategy"], r["reference"], r["metric"], r["window"]) ==
               (case, strategy, reference, metric, window)]
    if len(matches) != 1:
        raise ValueError((case, strategy, reference, metric, window))
    return matches[0]


def intervals_direction(interval, threshold):
    return 1 if interval[0] > threshold else (-1 if interval[1] < -threshold else 0)


def verdict(models, name, threshold):
    registered = [m[name]["primary"]["ci98_75"] for m in models.values()]
    signs = [intervals_direction(ci, threshold) for ci in registered]
    if signs[0] and signs[0] == signs[1]:
        if name == "H1":
            extra = all(intervals_direction(m[name]["positions_2_to_8"]["ci95"], 0.0) == signs[0]
                        for m in models.values())
        else:
            extra = all(m[name]["geometric_gate"] for m in models.values())
        if extra:
            return "SUPPORTED"
    if all(-threshold <= ci[0] <= ci[1] <= threshold for ci in registered):
        return "UNSUPPORTED"
    return "PARTIAL"


def resource_accounting(root):
    intervals = []
    controllers = {}
    for queue in sorted(root.glob("queue-*")):
        path = queue / "queue.jsonl"
        if not path.exists():
            continue
        events = [json.loads(line) for line in path.read_text().splitlines()]
        starts = [e for e in events if e["event"] == "start"]
        exits = [e for e in events if e["event"] == "exit"]
        assert len(starts) == len(exits), path
        controllers[queue.name] = {
            "attempts": len(starts), "failures": sum(e["returncode"] != 0 for e in exits),
            "child_wall_seconds": sum(e["seconds"] for e in exits),
            "completed_idle_wait_seconds": sum(e["seconds"] for e in events if e["event"] == "available"),
        }
        intervals.extend((start["unix_time"], end["unix_time"]) for start, end in zip(starts, exits))
    telemetry_path = root / "gpu-telemetry.jsonl"
    samples = [json.loads(line) for line in telemetry_path.read_text().splitlines()] if telemetry_path.exists() else []
    coverage, active_equivalent, observed_memory = 0.0, 0.0, []
    for first, second in zip(samples, samples[1:]):
        duration = second["unix_time"] - first["unix_time"]
        start, finish = first["unix_time"], second["unix_time"]
        if not 0 < duration <= 3:
            continue
        if first.get("gpu_process_count") != 1 or second.get("gpu_process_count") != 1:
            continue
        if not any(a <= start <= finish <= b for a, b in intervals):
            continue
        coverage += duration
        active_equivalent += duration*(first["utilization_percent"] + second["utilization_percent"])/200.0
        observed_memory.extend((first["memory_used_mib"], second["memory_used_mib"]))
    return {
        "controllers": controllers,
        "total_child_wall_seconds": sum(c["child_wall_seconds"] for c in controllers.values()),
        "total_complete_wait_seconds": sum(c["completed_idle_wait_seconds"] for c in controllers.values()),
        "a0_wall_seconds_including_jit": read(root/"a0-v1/summary.json")["wall_seconds"],
        "telemetry_samples": len(samples), "single_process_gpu_sample_coverage_seconds": coverage,
        "gpu_active_equivalent_from_nvml_seconds": active_equivalent if coverage else None,
        "single_process_windows_observed_max_gpu_mib": max(observed_memory, default=None),
        "telemetry_scope": "Trapezoidal NVML utilization integral during covered queue-child intervals with exactly one compute process in adjacent samples, after A0 and part of H1. This is a sampled estimate, not exact per-kernel busy time or time for unobserved intervals.",
        "evidence_file_bytes": sum(p.stat().st_size for p in root.rglob("*") if p.is_file()),
    }


def plot_losses(confirm, output):
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.9), sharex=True, layout="constrained")
    windows = [1, 8, 32, 128]
    for ax, (strategy, reference, title) in zip(
        axes, [("freeze", "local_all", "H1  Freeze minus local replay"), ("local_all", "full", "H2  Local replay minus Full")],
    ):
        ax.axhline(0, color="#4c5159", lw=1)
        ax.axhspan(-0.02, 0.02, color="#e8ecf0", alpha=.75)
        for model in MODELS:
            points = [effect(confirm[model], "wiki-primary", strategy, reference, "delta_nll", w) for w in windows]
            mean = np.array([p["mean"] for p in points])
            interval = np.array([p["ci95"] for p in points])
            ax.errorbar(windows, mean, yerr=[mean-interval[:, 0], interval[:, 1]-mean], marker="o",
                        lw=1.8, capsize=3, label=model, color=COLORS[model])
        ax.set_xscale("log", base=2)
        ax.set_xticks(windows, [str(w) for w in windows])
        ax.set_xlabel("Restored full-width token window")
        ax.set_title(title, loc="left")
    axes[0].set_ylabel("Paired continuation ΔNLL (nats/token)")
    axes[1].legend(loc="best", frameon=False)
    fig.suptitle("Independent WikiText confirmation · 40 paired documents per model")
    fig.savefig(output/"phase3a-confirmation.png", dpi=200, facecolor="white")
    plt.close(fig)


def plot_geometry(confirm, output):
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.7), layout="constrained")
    for model, ax in zip(MODELS, axes):
        layer_stats = confirm[model]["trajectories"]["wiki-primary"]
        for key, label, color in [
            ("local_relative_l2", "Local history A−L", "#2365a8"),
            ("cross_relative_l2", "Upstream trajectory L−F", "#c85a2b"),
            ("total_relative_l2", "Total A−F", "#414751"),
        ]:
            values = [(int(i), v["ssm"][key]) for i, v in layer_stats.items()]
            ax.plot(*zip(*values), label=label, color=color, linewidth=1.8)
        ax.set_title(model, loc="left")
        ax.set_xlabel("Layer index (zero-based)")
    axes[0].set_ylabel("Median relative SSM L2, denominator ||F||")
    axes[1].legend(frameon=False)
    fig.suptitle("Recovery-boundary decomposition · 40 paired WikiText documents")
    fig.savefig(output/"phase3a-geometry.png", dpi=200, facecolor="white")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--analysis", required=True, type=Path)
    parser.add_argument("--evidence", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    result = read(args.analysis)
    assert result["status"] == "PASS"
    confirm = {a["summary"]["model"]:a for a in result["analyses"] if a["summary"]["stage"] == "confirmation"}
    assert sorted(confirm) == sorted(MODELS)
    details = {}
    for model in MODELS:
        analysis = confirm[model]
        full = effect(analysis, "recall-secondary", "full", "none", "correct")
        null_gain = effect(analysis, "recall-secondary", "full", "full_null", "correct")
        assert full["units"] == 48
        layers = analysis["trajectories"]["wiki-primary"]
        median_cross = statistics.median(v["ssm"]["cross_relative_l2"] for i, v in layers.items() if int(i) >= len(layers)//2)
        details[model] = {
            "H1": {
                "primary":effect(analysis, "wiki-primary", "freeze", "local_all", "delta_nll", 8),
                "positions_2_to_8":effect(analysis,"wiki-primary","freeze","local_all","delta_nll_positions_2_to_8"),
                "total":effect(analysis,"wiki-primary","freeze","full","delta_nll",8),
            },
            "H2": {
                "primary":effect(analysis, "wiki-primary", "local_all", "full", "delta_nll", 8),
                "lower_half_layer_median_cross_relative_l2":median_cross, "geometric_gate":median_cross > 0.002,
                "first_layer_cross_relative_l2":layers["0"]["ssm"]["cross_relative_l2"],
            },
            "recall": {
                "full":full, "full_minus_null":null_gain, "competence_gate":full["ci95"][0] > .30 and null_gain["ci95"][0] > .05,
                "H1_accuracy":effect(analysis,"recall-secondary","freeze","local_all","correct"),
                "H2_accuracy":effect(analysis,"recall-secondary","local_all","full","correct"),
                "H1_probability":effect(analysis,"recall-secondary","freeze","local_all","answer_probability"),
                "H2_probability":effect(analysis,"recall-secondary","local_all","full","answer_probability"),
            },
            "resources":analysis["summary"],
        }
        assert details[model]["H1"]["primary"]["units"] == details[model]["H2"]["primary"]["units"] == 40
    decisions = {name:verdict(details,name,.02) for name in ("H1","H2")}
    report = {"hypotheses":decisions, "models":details, "resources":resource_accounting(args.evidence)}
    (args.output/"phase3a-decision.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    plot_losses(confirm,args.output)
    plot_geometry(confirm,args.output)
    print(json.dumps(decisions))


if __name__ == "__main__":
    main()
