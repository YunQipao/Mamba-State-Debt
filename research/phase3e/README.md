# Phase 3E execution map

No push or full-paper experiment is authorized by this stage. Historical results are immutable.

- `PROTOCOL.md`, `TRAINING_PROTOCOL.md`, `CONFIRMATION_PROTOCOL.md`: prospective rules and amendments before predictions.
- `HEAD_MAPPING_AUDIT.json`: actual six Phase3D checkpoint Head identities and complete per-layer extraction recipes (130M/370M). StageD used uniform Gradient, not Anchor.
- `importance.py`: same post-norm readout-gate estimator for language/query; `derive_mappings.py` adds the essential language-only estimator control and nested recipes.
- `quality.py`, `ablations.py`, `interactions.py`, `schedule_quality.py`: exploratory physical selection, same-intervention causality, fixed layer pairs, actual physical F/L/A switching.
- `ghost_control.py`: explicitly limited GHOST diagonal-energy mechanism adaptation; state-axis and Head-axis results remain separate.
- `training_gate.py`, `train_static.py`: Native static-only accepted training path and equal-budget2×2. Does not authorize the failed functional dynamic path.
- `shared_layout.py`, `shared_gate.py`, `shared_performance.py`, `shared_dynamic.py`, `profile_views.py`: storage aliases, independent correctness, fresh-process measurements, charged dormant caches and diagnostic profiles.
- `bf16_gate.py`, `gradient_depth.py`: bounded diagnostics with original thresholds; failures do not authorize performance/training.
- `confirm.py`, `matmamba_confirm.py`: frozen independent comparisons, original tokenizer vs official MatMamba own tokenizer. No post-test tuning.

Raw data, checkpoints, telemetry, logs, original provenance and seals are private under `results/phase3e/` (ignored). PTB raw resource is under ignored `assets/data/phase3e/`; use fixed source commit and SHA in training-data summary, not an unpinned download.

Typical execution uses the existing independent project `.venv`, `PYTHONPATH=src`, `TRITON_F32_DEFAULT=ieee`, `STATE_DEBT_SCAN_PRECISION=fp64_cumsum`. The serial guard is `scripts/run_phase3b0_jobs.py --jobs research/phase3e/jobs-training.json --log-dir results/phase3e/queue-training-v2`, then `jobs-final.json`. The guard waits for an idle GPU and ends only its own process group on contention. A sealed matching run is skipped. Failed partials are retained, not silently overwritten. Do not launch two GPU queues concurrently.

Source, configuration, executing modules, model/input files and actual command are bound in each new provenance. Reconstruct tracked artifacts from the original Git commit when auditing earlier runs; comparing their source hashes only with the newest files is incorrect.

## Results and bounded decisions

Read [importance](IMPORTANCE_ANALYSIS.md), [equal-budget allocations](ALLOCATION_RESULTS.md), [training and memory](MEMORY_RECOVERY_RESULTS.md), [shared storage and timing](SHARED_LAYOUT_ANALYSIS.md), [numerical/data audit](NUMERICAL_VALIDATION.md) and [next-step conditions](NEXT_RESEARCH_PLAN.md). Overall PARTIAL; no permission to start the next phase.

`analysis.json` is copied exactly from the sealed `results/phase3e/analysis-v2/analysis.json`. It uses document/family paired bootstrap (10,000 draws) and frozen multiplicity rules. `figure_manifest.json` binds six scientific figures to the analysis and plotting source. Plots are descriptive; calibrated paired intervals and all negative results remain in JSON/report tables.

On a CPU with NumPy, run `python tests/test_phase3e_statistics.py` (5 checks), then, with the private evidence present, `python research/phase3e/report.py`. The report requires the completed original-Git/source/config/weights/input/seal audit `results/phase3e/integrity-v2.json`. Replot with `MPLCONFIGDIR=/tmp/state-debt-phase3e-mpl python research/phase3e/plot.py`; plotting records the current source Git, so a newly regenerated manifest changes intentionally. Do not overwrite sealed analysis-v2 or reuse confirmation for tuning. To rerun model experiments use each original provenance command/source commit in a separate output directory with identical input/weight hashes and the original dedicated CUDA environment.

Coverage limits: one training seed/model, 28 natural documents, one color-retrieval template, 64 LAMBADA samples, no quantized Full or independent-small deployment comparison. State-axis GHOST is a mechanism adaptation; SparseSSM/BASS official end-to-end reproductions were not run. FP32 static gates passed, BF16 narrow and full dynamic gradients did not. No new complex recovery or compatibility algorithm is claimed.
