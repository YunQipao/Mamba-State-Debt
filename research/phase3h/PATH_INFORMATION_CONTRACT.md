# Actual computation and information contracts

The table records executed130M tensors and unique underlying storage, not a Head-count estimate. Model+tier excludes the separate diagnostic Full reference; process peaks include all references. Equal active cache does not imply equal weights, compute, quality or peak memory. All24-layer original Head IDs, kept D IDs, B/C groups and shapes remain in private case-contracts.json.

|Path|Model+tier MiB|Gap Conv+SSM MiB|in_proj(first layer)|out_proj|Norm width|SSM shape|
|---|---:|---:|---|---|---:|---|
|head-joint|782.584167|14.156250|[2962, 768]|[768, 1152]|1152|[1, 18, 64, 128]|
|stateonly-joint|492.392761|14.156250|[3352, 768]|[768, 1536]|1536|[1, 18, 64, 128]|
|head-gradient|782.584167|14.156250|[2962, 768]|[768, 1152]|1152|[1, 18, 64, 128]|
|stateonly-gradient|492.392761|14.156250|[3352, 768]|[768, 1536]|1536|[1, 18, 64, 128]|
|bass96|493.516113|14.156250|[3352, 768]|[768, 1536]|1536|[1, 24, 64, 96]|
|coordinate96|493.516113|14.156250|[3352, 768]|[768, 1536]|1536|[1, 24, 64, 96]|
|full-noD|492.393311|18.656250|[3352, 768]|[768, 1536]|1536|[1, 24, 64, 128]|

Every listed Conv cache is [1,1792,4] per layer and continues maintaining Full Conv history. Ordinary Head preserves Full x/Shared B/C Conv while reducing selected z/dt/SSM/readout/Norm features; it retains original Full weights for switching plus packed copies. It is not a static model deleting inactive Conv. State-only retains Full projections, D, Norm and output width while omitted SSM readouts are zero. The D control retains every SSM state and suppresses Gradient-unselected6/24 D Heads only. BASS/Coordinate transform B/C after Conv/SiLU; neither removes Full projections or Conv.

|Strategy|Information beyond active gap state|Cost and exactness limit|
|---|---|---|
|Zero / natural recovery|Fixed Q and mapping|Drops prefix complement and missing gap writes. Full query requires lifted Full-sized cache;14.16MiB is not whole-request occupancy.|
|Freeze / Decay Dormant|4.5MiB complement SSM, Q/decay|14.15625MiB active plus4.5MiB dormant equals Full18.65625MiB; no total-state saving.|
|Exact local replay|Full checkpoint18.65625MiB plus actual layer-input log9-12.5859375MiB|Logging actual inputs is possible, but replay performs extra Full local projections/Conv. Repaired outputs cannot rewrite fixed old inputs; exact local is not counterfactual Full history.|
|Full gap recompute|Clean Full checkpoint18.65625MiB plus1024-1432-byte Token log|Recompute all layers on actual Tokens. Native-gated Full reference is acquired by this same timed Full-gap calculation, not an invented extra independent repetition.|
|Partial32 zero start|At least2.4609375MiB recent35-Token per-layer input log, Q|3-Token Conv warmup, clear SSM, replay32. Approximate; actual diagnostic still retained whole traces, no low-residency ring prototype was measured.|
|Gap-writes-only / Full-cache Oracle|Local/Full caches and decayed prefix complement|Offline diagnosis, not deployable for free. Raw generic zero auxiliary fields are not complete cost measurements.|

Count Q, Full weights, restored caches, conversion copies and workspace separately. Historical original full bases use1.5MiB. Timer diagnostics are deduplicated by actual input in private history-costs-v2.json. These information contracts do not reproduce optimized ReplaySSM serving.
