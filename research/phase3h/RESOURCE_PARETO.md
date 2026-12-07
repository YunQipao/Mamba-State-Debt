# Phase 3H actual resources and Pareto boundary

Only the frozen joint-qualified sparfull-112 enters timing. Fixed130M weights, FP32, A100, resident calibration Tokens;128 prefill plus128 teacher-forced decode,9 repeats in one process per cell. Native and state-runtime Full receive the same applicable Graph optimization; compare against the faster Full, never Eager Full versus Graph compressed. Device Token-buffer copy, Python control and synchronization are measured. Tokenization, H2D upload, network and service scheduling are not. This is a fixed-Token request microbenchmark, not complete serving E2E.

## Measured time

|Batch|Engine|Mode|Request ms (SD)|TTFT ms|TPOT ms|Tokens/s|
|---:|---|---|---:|---:|---:|---:|
|1|sparfull-112|eager|2325.321 (11.940)|37.101|17.672|56.59|
|1|sparfull-112|graph|165.065 (12.921)|36.960|0.952|1050.64|
|16|sparfull-112|eager|2503.590 (4.836)|60.734|19.096|837.86|
|16|sparfull-112|graph|303.871 (8.737)|49.050|1.963|8151.46|
|32|sparfull-112|eager|2458.005 (6.577)|93.078|18.880|1694.91|
|32|sparfull-112|graph|408.636 (3.923)|92.540|2.452|13049.84|
|1|native|eager|2385.129 (15.449)|34.315|18.235|54.84|
|1|native|graph|157.805 (10.995)|34.167|0.923|1083.81|
|16|native|eager|2456.846 (13.574)|54.780|18.835|849.48|
|16|native|graph|291.797 (8.653)|43.809|1.905|8397.72|
|32|native|eager|2487.109 (44.937)|86.422|18.919|1691.40|
|32|native|graph|394.135 (4.224)|83.768|2.406|13299.12|
|1|state-full|eager|2194.495 (11.837)|33.872|16.760|59.67|
|1|state-full|graph|143.760 (12.001)|33.233|0.833|1199.78|
|16|state-full|eager|2366.533 (22.323)|58.073|17.942|891.74|
|16|state-full|graph|285.424 (8.168)|46.805|1.827|8755.56|
|32|state-full|eager|2311.285 (8.410)|88.992|17.603|1817.83|
|32|state-full|graph|391.531 (3.787)|88.764|2.349|13622.77|

## Repeat variability versus strongest Full

|Batch|Fastest Graph Full|Candidate request improvement|95% repeat CI|Cache bytes saved|Timing gate|
|---:|---|---:|---|---:|---|
|1|state-full|-14.82%|[-19.41,-11.82]%|2359296|False|
|16|state-full|-6.46%|[-6.97,-5.56]%|37748736|False|
|32|state-full|-4.37%|[-5.26,-3.47]%|75497472|False|

The paired repeat-index bootstrap estimates within-process repeat variability only. Baselines are separately loaded processes, not nine independent model/hardware replications. A latency-GO requires at least5% mean improvement, positive lower bound and non-worse relevant actual residency. No tested result establishes dynamic recovery or mixed-session capacity. No quantized Full or independent smaller-model deployment comparison was accepted this round, so no superiority over those controls is claimed.

## Actual resident storage and workspace

Model+tier counts unique underlying storage; Q is already included. Do not sum shared model/tier view bytes twice. Timing peak excludes freed diagnostic references; construction peak includes them. Eager is measured after Graph creation and retains its residency, not an Eager-only peak. Sampled NVML peak includes the whole worker and driver/device residency, not only PyTorch allocations.

|Batch|Engine|Model+tier MiB|Q included MiB|Conv+SSM MiB|Graph allocated delta MiB|Hot peak allocated MiB|Hot reserved MiB|First prefill ms|Capture ms|
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
|1|sparfull-112|493.704|1.312|16.406|16.443|546.827|604.000|7516.899|113.584|
|16|sparfull-112|493.704|1.312|262.500|19.321|935.617|1106.000|8133.168|130.050|
|32|sparfull-112|493.704|1.312|525.000|22.390|1351.249|1402.000|9270.696|108.894|
|1|native|492.056|0.000|18.656|16.443|544.722|604.000|7060.241|119.822|
|16|native|492.056|0.000|298.500|19.321|926.203|1090.000|7980.436|109.797|
|32|native|492.056|0.000|597.000|22.390|1333.116|1404.000|9700.231|125.108|
|1|state-full|492.391|0.000|18.656|16.443|546.890|604.000|6660.725|122.860|
|16|state-full|492.391|0.000|298.500|19.321|955.617|1082.000|7997.541|129.831|
|32|state-full|492.391|0.000|597.000|22.390|1394.092|1452.000|9199.952|171.828|

The nonuniform persistent cache is truly compact, not128-padding. Scan nevertheless allocates a transient128-state workspace and padded B/C; step uses actual layer ranks. First prefill and capture are separate cold-call components, not total model-load/first-process compilation. Queue wall includes all imports, compilation, gates, warmup and measurement. The static request has zero checkpoint/dormant/replay bytes; this does not imply dynamic requests are free of those costs. Shapes and all construction peaks remain in each raw summary.

## Historical recovery information costs

Main-history diagnostic median checkpoint clone0.434ms, Full-gap scan34.686ms, local replay29.200ms,952 distinct accepted inputs. These timers are copied into14 strategy/query rows per input; history-costs-v2 counts each once. They are not optimized ReplaySSM serving timings or standalone request latency. Dormant4.5MiB plus active14.15625MiB equals Full18.65625MiB. Exact local additionally needs Full checkpoint18.65625MiB and9-12.58594MiB actual layer-input logs; full-gap recompute uses that checkpoint plus1.0-1.39844KiB Token logs. Partial32 requires at least2.46094MiB recent layer inputs; the diagnostic actually retains full logs. Oracle generic zero fields are not a free-cost method. All branches return to Full-sized caches for Full queries. See PATH_INFORMATION_CONTRACT.md for exact information semantics.

## Budget and retained attempts

All recorded worker attempts: 29; exclusive process wall 8864.736s (2.462h), including failed attempts/CPU/compile time, below21600s. Nonzero exits 5; contention exits 0; budget timeouts 0. Guard waiting 164.795s includes mandatory safety grace periods, not solely external-resource waiting. Sampled peak 15779MiB over3925 samples. Early legacy telemetry is partial; no whole-stage GPU active-time or energy estimate is invented.
Raw H bytes at collection: 132315270 (audits/receipts added afterward may increase final synchronization bytes). Source and input hashes are sealed per run; resource aggregate SHA256 `0a5b2fd2d06c5c76c22714a956e482b4eab9cfc3db55212d8797f3a62323e1b9`.

The original Native-b1-v1 software failure remains an incomplete attempt, not a failed numerical speed result. Its provenance and forensic companion remain private; v2 explicitly imports the unchanged accepted assert_close. All valid completed cells and any rejected cells are retained. Controllers handoff gap is separately recorded, not GPU execution.

## Decision

Latency optimization/new recovery for this point: **NO-GO**. None of the tested batches met the frozen speed gate against equally optimized Full. Static persistent-cache engineering: **CONDITIONAL GO**, bounded to the actually measured12.06% Conv+SSM saving and task-specific joint quality; total residency, multi-session capacity and dynamic history costs are not implied. Ordinary new compression algorithms remain **NO-GO** because the fixed existing strong baseline already covers this quality/cache point. Mechanism evidence is evaluated separately.

### Stronger memory comparison and practical stop

Against Native Full specifically, the compact point has **higher measured hot peak allocated memory at every tested batch** (b1 546.827 vs544.722MiB; b16 935.617 vs926.203MiB; b32 1351.249 vs1333.116MiB), while Graph requests are also slower. Its lower peak versus the faster state-runtime Full does not establish an overall-memory advantage against all strong Full controls. Reserved memory differs slightly by allocator granularity, and whole-worker NVML includes construction/library residency; neither is silently substituted for hot allocation. Thus actual persistent-cache representation is verified, but this prototype has **NO-GO for a claimed joint latency/peak-memory deployment win**. A future paused-session capacity study remains only CONDITIONAL GO and must measure shared Q/workspace and actual session count, not multiply cache percentages into a serving claim.
