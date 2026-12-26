# Measurements and methods

[Article](report.md) · [Serving](#serving) · [H100 MIG](#preparation) · [OpenFOAM](#solver) · [Flow fields](#flow-fields)

**Measured** means an observation from a team run. **Reference** means a result published by the organizers. **Derived** means arithmetic on those observations. **Estimate** marks an explicit model, not an instrument reading. The data files contain numerical extracts, not full machine images or original job logs. The [local analysis](../README.md#explore-the-work) runs without access to the clusters.

## Serving

[50 team runs and one reference](../ai/data/measurements.json) · [Request classification](../ai/analysis.py) · [Tests at the thresholds](../ai/test_ai.py) · [Benchmark rules](https://github.com/hpcac/2026-APAC-HPC-AI/blob/3d050964d1008b97fb6d0d7ec5160087cd6883d9/1.%20Qwen3%20AI%20Task%20Rules.md)

**Measured.** ASPIRE 2A+, two 8×H100 nodes. Qwen3-235B-A22B-Instruct-2507-FP8, SGLang, NIXL transfer. The reference and six detailed team runs reported BF16 KV storage. The client was AIPerf 0.12.0, streaming chat completions, closed loop, worker limit equal to concurrency, seed 2026, first-turn prefix cache busting. Target lengths were 4,000 input and 200 output tokens with zero configured spread. The six detailed exports recorded 3,986–3,987 input and 199–201 output tokens. We did not replace those lengths with the targets.

**Runtime.** The [organizers’ image notes](https://github.com/hpcac/2026-APAC-HPC-AI/blob/3d050964d1008b97fb6d0d7ec5160087cd6883d9/3.2%20Qwen3%20Application%20Notes%20-%20ASPIRE%202A%2B.md) identify SGLang `v0.5.17-cu129`. That’s the documented image tag, not an independent build verification. Two prefill workers (TP 4, EP 1 each) sent KV state across nodes to one decoder (TP 8, EP 8, DP 1). TP, EP and DP describe tensor, expert and data parallelism. The [launch profile](../profiles/data/ai-team-direct.json) sets UCX devices. The presented decoder logged NIXL initialization with the UCX backend, not bytes or time per link. All six traced decoders reported `num_reserved_decode_tokens=512`.

| Setting | [Organizer](../profiles/data/ai-btc-reference.json) | [Team, presented](../profiles/data/ai-team-direct.json) |
|---|---:|---:|
| Prefill workers × tensor parallel size | 2 × 4 | 2 × 4 |
| Decode workers × tensor parallel size | 2 × 4 | 1 × 8 |
| Expert parallel size on decode | 4 | 8 |
| Running-request cap per decode worker | 256 | 256 |
| Prefill chunk / batch limit (tokens) | 8,192 / 16,384 | 4,096 / 8,192 |
| Requests in flight | 32 | 38 |
| On time / total | 724 / 797 | 925 / 954 |
| Goodput (tokens/s) | 1,173.72 | 1,495.58 |

**Derived.** A request must have time to first token ≤3,000 ms **and** [average inter-token latency](https://github.com/ai-dynamo/aiperf/blob/v0.12.0/src/aiperf/metrics/types/inter_token_latency_metric.py) ≤20 ms. Errors stay in the denominator. At least 90% of requests must meet both limits. The presentation export’s [goodput](https://github.com/ai-dynamo/aiperf/blob/v0.12.0/src/aiperf/metrics/types/goodput_metric.py) was 7.4779005 requests/s. Multiplying by 200 gives 1,495.58 good output tokens/s. Its actual raw output was 1,542.45 tokens/s. We never multiply raw token throughput by the passing fraction to recover the official metric.

The client specified 60 s warmup, 120 s profiling and 30 s grace. The [observation window](https://github.com/ai-dynamo/aiperf/blob/v0.12.0/src/aiperf/metrics/metric_dicts.py) for the presented rate was 123.698 s. Dividing 925 by the nominal 120 s would incorrectly give 1,541.67 good tokens/s. The configured warmup duration does not imply equal warmup traffic: the presentation file has 86 warmup records, the later five runs 429–478 each. The later setup also exercised both prefill–decode paths before profiling. We exclude warmup records and cannot isolate how differences in initial state affected timing.

### All loads with the selected settings

**Measured.** Filter the [run file](../ai/data/measurements.json) to `chunk=4096`, `max_prefill=8192`, `decode_workers=1`, `decode_cap_per_worker=256`. These are the four recorded configuration fields used for grouping, not a guarantee of identical machine state. The table includes all 20 matches. Within a row, values follow ascending goodput, not run order. Rates below the 90% threshold remain visible.

| In flight | Runs ≥90% / total | Goodput per run (tokens/s) | On-time share, min–max |
|---:|---:|---|---:|
| 28 | 1/1 | 1,272 | 98.37% |
| 30 | 1/1 | 1,329 | 98.21% |
| 32 | 2/2 | 1,370 · 1,374 | 97.93–98.03% |
| 34 | 2/2 | 1,415 · 1,424 | 97.66–97.89% |
| 35 | 1/1 | 1,439 | 97.59% |
| 36 | 1/2 | 35 · 1,466 | 2.65–97.74% |
| 37 | 1/1 | 1,479 | 96.93% |
| **38** | **4/4** | **1,393 · 1,487 · 1,492 · 1,496** | **91.05–96.96%** |
| 39 | 1/2 | 1,256 · 1,454 | 80.60–92.80% |
| 40 | 0/3 | 1,227 · 1,274 · 1,349 | 77.62–85.19% |
| 44 | 0/1 | 654 | 39.59% |

At 36 the weaker run recorded 22/829 on time versus 907/928. Its mean first-token wait was actually shorter (870 vs 934 ms), but its mean token gap was longer (22.35 vs 19.08 ms). In the weaker export even the 5th percentile of the mean token gap was 21.36 ms, above the limit. In the stronger export the 95th percentile was 19.68 ms. See the [retained percentiles](../provenance.json). We’d compare decoder batch occupancy and time waiting for KV transfers to investigate that split. Two summaries alone can’t distinguish those explanations or recover the overlap between missed deadlines. The single observation at 37 falls inside the range at 38. We did not run a randomized search for an optimum.

Across **all** configurations, 40/50 exports passed the latency criterion. [Four additional attempts](../provenance.json) targeted 32 concurrent requests: the base setup, a 4,096-token chunk, a 128-request decode cap and an NVLS variant. All exited with status 1 without an export. We can identify the intended settings, not the effective runtime or a rate. None was scheduled at 38.

At 38 with a 4,096-token chunk, [the presented configuration](../profiles/data/ai-team-direct.json) and [the later launch](../profiles/data/ai-team-managed.json) have request traces. The other two observations have summaries: 918/954 and 865/950. At 44 the run shown in the table is aggregate-only. Three other observations at 44 used 8,192-token chunks and a 16,384-token batch limit; one also used a lower decode cap. All three missed the threshold. At 40, two of the three observations with those larger prefill settings passed.

**How close was the weakest pass?** At a fixed total of 950, the cutoff is 855. Ten more misses would put 865/950 exactly at 90%; eleven would fail it. Requests share batches and queues, and a completion triggers the next arrival. A binomial interval treating all 950 outcomes as independent would not tell us the chance that the next run passes. We report four observed passes, not a reliability estimate.

### Where requests missed

**Measured.** These six runs have 5,497 profiling records. Each row links to the individual timings. Columns for missed deadlines are disjoint. The first row is separate from the five-run sweep. None of these six profiling sets had an error, cancellation or overflow. The other 44 runs have only aggregate results in this repository.

| In flight / chunk | On time / total | Late start only | Slow stream only | Both | Good tokens/s |
|---|---:|---:|---:|---:|---:|
| [38 / 4,096, presented](../ai/data/presentation.jsonl) | 925/954 | 20 | 6 | 3 | 1,495.58 |
| [32 / 2,048](../ai/data/sweep-n32-chunk2048.jsonl) | 841/858 | 17 | 0 | 0 | 1,362.99 |
| [32 / 4,096](../ai/data/sweep-n32-chunk4096.jsonl) | 850/868 | 17 | 1 | 0 | 1,369.60 |
| [38 / 2,048](../ai/data/sweep-n38-chunk2048.jsonl) | 899/933 | 12 | 11 | 11 | 1,447.15 |
| [38 / 4,096, later run](../ai/data/sweep-n38-chunk4096.jsonl) | 922/954 | 20 | 9 | 3 | 1,492.01 |
| [38 / 8,192](../ai/data/sweep-n38-chunk8192.jsonl) | 875/930 | 18 | 32 | 5 | 1,409.55 |

[Latency scatter](figures/joint.png) · [Sweep tail distributions](figures/latency.png) · [All exports](figures/goodput.png) · [Worker placement](figures/deployment.png)

![Empirical cumulative distributions in the presented run, with one observation per request.](figures/presented.png)

For each group and delay, the curve counts requests **at or below** the delay divided by the group size. At three seconds, 15/38 opening requests and 916/916 later ones had started receiving tokens. At 20 ms, 35/38 and 910/916 respectively met the mean token gap limit. The three opening requests above 20 ms were also late, leaving 954 − (23 + 9 − 3) = 925 on time.

### Before the first completion

**Measured.** AIPerf recorded client request starts and ends. For each profiling row, `start_offset_ms` and `end_offset_ms` are the respective `request_start_ns` and `request_end_ns` minus the earliest profiling start in that run, divided by 1,000,000. We subtracted integer timestamps before conversion. Warmup is a separate phase. We retain export order in `index`; it is not launch order. In the presented run, eight of the first 38 profiling rows actually started after a request had already finished.

**Derived.** We split at the first completion, not the three-second deadline or a hand-picked time. In each file, keep `phase == "profiling"` and take the minimum `end_offset_ms`. Requests with `start_offset_ms` strictly below that minimum form the opening wave, and the rest are later starts. We did not prescribe its size. In all six files it equals the configured concurrency. The span is the last opening start minus the first. All times below are in milliseconds.

| Load / chunk | Span | First end | Next start | Late / opening | Late / later | Max later TTFT | Slow streams, opening / later |
|---|---:|---:|---:|---:|---:|---:|---:|
| 38 / 4,096, presented | 1.633 | 3,148.98 | 3,151.87 | 23/38 | 0/916 | 1,834.7 | 3 / 6 |
| 32 / 2,048 | 1.572 | 2,956.30 | 2,958.68 | 17/32 | 0/826 | 1,701.9 | 0 / 0 |
| 32 / 4,096 | 1.403 | 3,123.24 | 3,126.15 | 17/32 | 0/836 | 1,791.8 | 0 / 1 |
| 38 / 2,048 | 1.596 | 2,971.52 | 2,974.39 | 23/38 | 0/895 | 2,007.7 | 11 / 11 |
| 38 / 4,096, later run | 1.670 | 3,110.72 | 3,113.54 | 23/38 | 0/916 | 1,787.7 | 3 / 9 |
| 38 / 8,192 | 1.409 | 3,284.14 | 3,286.99 | 23/38 | 0/892 | 2,313.2 | 5 / 32 |

Sort `ttft_ms` within each opening group, not by request start or export order. In table order, the 15th/16th waits in ms were 2862.19/3029.17, 2969.94/3147.20, 2843.81/3009.10, 2966.81/3155.84, 2837.11/3002.90 and 2943.77/3249.75. The deadline falls between those two observations in every trace.

Late means TTFT >3,000 ms. Slow means request-average ITL >20 ms. All 22 opening slow streams were also late. All 59 later slow streams started on time. With 2,048-token chunks at 38, the union was 23 + 22 − 11 = **34** misses; at 4,096 it was 23 + 12 − 3 = **32**. We counted every profiling request in the original SLA and goodput. The two N=32 traces gained 6.61 good tokens/s going from 2,048 to 4,096, versus 44.86 at N=38. These are single contrasts; the four observations at N=38 and 4,096 alone span more than either difference.

![Client starts and decoder snapshots during the opening seconds of the presented run.](figures/opening.png)

**Two clocks.** The left panel uses client offsets. The right uses `#running-req` and `#transfer-req` from [decode logs](../ai/data/decode_samples.json), retaining every snapshot in the first ten whole-second labels starting with the second containing AIPerf’s export start. A label may repeat or include the tail of warmup. We do not interpolate or align two hosts to the millisecond. In the presented run the first sample shows 1 running and 37 in transfer; a sample six clock labels later shows 37 running and 1 in transfer. These counts are neither per-request stage times nor measurements of bytes transferred.

**Interpretation.** In that opening wave, median ITL was 15.96 ms for the 15 replies starting on time and 19.59 ms for the other 23. A growing decode batch is consistent with the rising band in the scatter. The logs cannot assign each reply to a batch or separate prefill queueing, computation, transfer and client overhead. Fifteen is an observed count under this workload, not a capacity estimate. Later requests may overlap the opening wave; they need not be in steady state. The 44 summary-only runs cannot establish whether this pattern extended to them.

**Prefill.** In the same ten clock labels, the two [worker logs](../ai/data/prefill_samples.json) first reported batches at labels 0 and 3 in the presented run. The first worker’s queue reached 34 in label 0. Across the six traces, only one worker logged batches in labels 0–2, with peak queue counts of 34, 29, 28, 35, 34 and 32 in table order. Worker 0 logged first in four runs, worker 1 in two. Silence in a log does not establish idleness or show which worker the router chose for each prompt. A batch can contain partial prompts; counting batches cannot recover prefill completions.

Run `python reproduce.py --out results` from the repository root. In `results/ai.json`, look under `request_audit` → run name → `timing`, `decode_samples` and `prefill_workers`. A missing queue observation is `null`, not zero. The [tests](../ai/test_ai.py) include out-of-order rows and a start exactly at the first completion.

**Related work.** [Zhong et al., DistServe, OSDI 2024](https://www.usenix.org/conference/osdi24/presentation/zhong-yinmin) study allocating resources to prefill and decode under separate latency constraints. Both deployments here already split the stages. Our comparison cannot estimate the benefit of splitting them or reproduce that paper’s results.

## Preparation

[Load records](../preparation/data/loads.json) · [Reservation pairs](../preparation/data/reservation.json) · [Timing arrays](../preparation/data/) · [Analysis](../preparation/analysis.py)

**Measured.** Phat ran these tests for the team before the competition. Three hosts, one H100 MIG 2g.20gb slice per host; client/router, prefill and decode on separate hosts. SGLang 0.5.10 with NIXL over TCP. The Qwen3-8B load test used two 100-request runs per concurrency. At 16, 24, 32 and 64 concurrent requests, the two-run median rates were 2.630, 2.757, 2.769 and 2.710 requests/s. Corresponding median first-token waits were 2.64, 4.96, 7.60 and 16.60 s. [Load plot](figures/load.png)

### Reserving room for later tokens

Only the decoder’s `--num-reserved-decode-tokens` changed, from 512 to 192. Prefill stayed at 512. Each worker used one slice (TP 1), an 8,192-token context and a static memory fraction of 0.9. Each trial used one warmup request, then 160 measured requests at concurrency 32 with 512 input and 128 output tokens. We compared three paired runs rather than treating 960 requests as independent repetitions.

**Precision on the 20 GB slice.** The [recorded settings](../provenance.json) were `dtype=auto`, `kv_cache_dtype=auto` and no explicit quantization. The decoder reported 15.28 GiB for weights and 2.01 GiB for a 14,609-token KV pool. That footprint is consistent with 16-bit storage but does not distinguish BF16 from FP16. We could not verify the resolved types. The FP8 model in the competition was a different checkpoint.

| Pair | Rate, 512 → 192 reserved (requests/s) | Rate change | Median first token (s) | p99 first token (s) |
|---|---|---:|---|---|
| 1 | 2.796 → 3.420 | +22.35% | 7.95 → 5.44 | 10.17 → 8.81 |
| 2 | 2.795 → 3.062 | +9.54% | 7.76 → 6.48 | 9.56 → 10.90 |
| 3 | 2.571 → 3.526 | +37.12% | 8.28 → 5.18 | 13.62 → 7.54 |

**Derived.** The rate change between group medians was +22.37%. Median first-token delay fell 31.50%. The median of the within-run median token intervals rose from 24.07 to 24.42 ms. These intervals pool tokens within each run, unlike the competition’s per-request averages. The [paired plots](figures/paired.png) retain the worse p99 in pair two.

**Estimate.** Divide the 14,609-token pool by `512 + reservation`. That gives 14.3 or 20.8 request equivalents, ignoring allocator state and other constraints. [SGLang’s admission check](https://github.com/sgl-project/sglang/blob/1519acf37c23f2189adb93f57ca9cd2db1bebf18/python/sglang/srt/disaggregation/decode.py#L651-L712) accounts for future generation separately from [physical allocation](https://github.com/sgl-project/sglang/blob/1519acf37c23f2189adb93f57ca9cd2db1bebf18/python/sglang/srt/disaggregation/decode.py#L800-L899). The queue peaks of 19 and 13 are sampled observations, not continuous maxima or exact occupancy. [Estimate vs queue samples](figures/admission.png)

One warmup failed and was replaced. An [incomplete 64-token trial](../preparation/data/interrupted.json) had no final throughput value. We cannot diagnose its cause from partial progress. Neither the 192-token setting nor the measured rate change transfers directly to the 235B task with its 200-token output target.

### Two controls that changed how we read the counters

**Placement.** At concurrency one, we [compared Qwen3.5-4B](../preparation/data/hybrid.json) on a single slice with the split deployment. For each length we took three prompt timings per run, subtracted the colocated median from the split median within each pair, then took the median across three pairs. The extra first-token delay grew from 143 ms at 128 input tokens to 781 ms at 8,000. This includes differences in hardware placement, routing and execution. It is not a measurement of transfer time. [Paired differences](figures/topology.png)

**Prefix reuse.** Three 100-request runs per pattern on Qwen3-8B. Exact prefixes, early mismatches and random prompts yielded median cached-token counter changes of 48,545, 665 and zero. Median rates were 2.628, 2.683 and 2.874 replies/s. A token counter is not a hit probability, and the highest counter didn’t predict the highest rate. We cannot infer that caching itself slowed service. The competition used prefix cache busting. [Counter observations](figures/prefix.png)

## Solver

[ASPIRE team runs](../hpc/data/aspire_runs.json) · [Organizer runs](../hpc/data/aspire_btc_baselines.json) · [Reference coefficients](../hpc/data/aspire_reference_checks.json) · [Solver analysis](../hpc/analysis.py)

**Measured.** OpenCFD OpenFOAM v2512, double precision, static DrivAer mesh, fixed solver iterations. The preparation sequence was decomposition, restoration of initial fields, default renumbering, `potentialFoam -initialiseUBCs`, `applyBoundaryLayer -ybl 0.0450244`, then `simpleFoam`. Timing uses the printed average wall time per step from step two, without trimming outliers. Queue and case preparation time are excluded.

### ASPIRE 2A: one comparison per node count

On the [specified AMD EPYC 7713 nodes](https://github.com/hpcac/2026-APAC-HPC-AI/blob/3d050964d1008b97fb6d0d7ec5160087cd6883d9/2.%20OpenFOAM%20HPC%20Task%20Rules.md), the [launcher](../profiles/data/hpc-aspire-scotch-4node.json) requested `--ppn 128 --depth 1 --cpu-bind depth`: 128 MPI ranks per node and one thread per rank. We used Scotch and `FI_VERBS_PREFER_XRC=0`. Reordering was off for the one-node profile, on for the others. The different step counts and settings make these separate within-scale comparisons, not an equal-work scaling test.

| Nodes / steps | Runs | Our best | Our median | Default | XRC off | SRX off |
|---|---:|---:|---:|---:|---:|---:|
| 1 / 40 | 10 | 13.649 | 14.591 | 14.049 | — | — |
| 2 / 80 | 6 | 6.827 | 6.885 | 7.196 | 6.826 | 7.196 |
| 4 / 150 | 4 | 3.118 | 3.235 | 3.576 | 3.245 | 3.211 |

**Reference.** All values are seconds per step. The final three columns are individual full chains from the [ASPIRE application notes](https://github.com/hpcac/2026-APAC-HPC-AI/blob/b4df52907f5bbb9152ef6ae902c925fc79d54417/4.3%20OpenFOAM%20Application%20Notes%20-%20ASPIRE-2A.md). SRX off means `FI_OFI_RXM_USE_SRX=0`. A dash means no corresponding result here. The [common four-node Scotch baseline](https://github.com/hpcac/2026-APAC-HPC-AI/blob/b4df52907f5bbb9152ef6ae902c925fc79d54417/5.%20Common%20Baselines.md) was the default. The same notes give a wider 3.191–3.576 s range for default four-node Scotch jobs including solver-only runs. We did not pool them with full chains.

**Derived.** Time change = `100 × (team / reference − 1)`, calculated before rounding. The four team times in seconds were 3.229437, 3.253391, 3.117693 and 3.240210. Their median is 3.234824. Compared with default, XRC off and SRX off, that gives −9.54%, −0.31% and +0.75%. The minimum versus default gives −12.82%. A percentage reduction in time is not the same as a percentage increase in speed.

![The four ASPIRE 2A times, their median and the three four-node reference settings.](figures/references.png)

The [timing plot](figures/solver.png) uses the three profiles containing the fastest presented run at each scale (10 + 6 + 4 runs). The remaining ten observations fall into five profiles, all with rank reordering on. The separate `selected_for_scale` flag in [the data](../hpc/data/aspire_runs.json) tracks a different comparison: reordering on at every scale, including the extra one-node run. The launch options describe requested placement, not measured NUMA locality.

| Nodes | Profile (all with reordering on) | Runs | Median s/step |
|---:|---|---:|---:|
| 1 | XRC off | 1 | 14.412 |
| 4 | XRC and SRX off | 4 | 3.252 |
| 4 | XRC and registration monitor off | 3 | 3.275 |
| 4 | SRX off | 1 | 3.393 |
| 4 | SRX and registration monitor off | 1 | 3.317 |

Registration monitor off means `FI_MR_CACHE_MONITOR=disabled`. Where n = 1 the entry is the sole observation. The extra one-node run lacks a batch coefficient check; 29 runs have one. The 13-column comparison covers the three presented runs, not all 30. It checks values as printed, not binary identity of the entire solution.

### Core binding on Gadi

Gadi’s `normalsr` nodes use Intel Xeon Platinum 8470Q CPUs. The [four-node launch](../profiles/data/hpc-gadi-stock-4node.json) placed 104 ranks on each node. Core binding restricts each rank to a CPU core. The reports describe placement at launch, not where memory pages lived or whether a rank stalled later.

**One ordered binding comparison.** We ran 416 ranks on four nodes for 150 steps with no binding, then with core binding in the same allocation. Solver launch reports covered all ranks. The averages were 2.99198 and 2.07729 s/step: **30.57% less time relative to unbound**. Core binding was already our baseline. This was one screening pair, not a randomized estimate of its benefit.

The [per-step times](../hpc/data/gadi_runs.json) tell a less uniform story. The medians were 2.230 and 2.079 s. At step 13 the unbound run took 51.719 s against 2.058 s bound. That one difference accounts for 36.44% of the 136.29 s total gap over steps 2–150. We kept every measured step. We cannot separate launch order, transient stalls and placement effects. See `gadi_basic.binding_contrast_node4` in `results/hpc.json`; index zero in `wall_seconds_from_step_2` is step 2.

### Gadi: partition and coarse pressure solve

**Derived.** The [partition](../hpc/data/gadi_partition.json) has 65,334,765 cells. Count each of the 2,307 rank pairs once for the total interface size, but charge its faces to both endpoints for per-rank loads. The four blocks of 104 consecutive ranks come from process placement reports. The cross-host fraction is 300,065 / 2,690,403 = 11.15%. The per-rank excess is `100 × (maximum / mean − 1)`. Neither the [partition plot](figures/partition.png) nor the [coarse groups](figures/ranks.png) show measured network traffic.

**Measured.** We compared [stock GAMG](../hpc/data/gadi_runs.json) with [processor agglomeration](../hpc/data/gamg_runs.json) using `masterCoarsest` and `nProcessorsPerMaster 104`. We checked matching decomposition, ranks, field order and solver iteration counts, then checked that the smaller groups appeared in the solver output. The [implementation](https://gitlab.com/openfoam/core/openfoam/-/blob/87ed40d256d22ea38fcc648dfc82a22162427b18/src/OpenFOAM/matrices/lduMatrix/solvers/GAMG/GAMGProcAgglomerations/masterCoarsestGAMGProcAgglomeration/masterCoarsestGAMGProcAgglomeration.C#L139-214) groups contiguous ranks; the observed masters at four nodes were 0, 104, 208 and 312.

| Nodes | Stock s/step | Modified s/step | Endpoint drag difference | Largest difference (step) |
|---|---:|---:|---:|---:|
| 1 | 8.49706 | 8.53799 | 0.000016% | 0.001105% (2) |
| 2 | 4.19178 | 4.24330 | 0.001415% | 0.001415% (80) |
| 4 | 2.07729 | 2.08204 | 0.015640% | 0.019582% (148) |

At each step, drag difference = `100 × abs(Cd_modified − Cd_stock) / abs(Cd_stock)`. [Rule F3](https://github.com/hpcac/2026-APAC-HPC-AI/blob/3d050964d1008b97fb6d0d7ec5160087cd6883d9/2.%20OpenFOAM%20HPC%20Task%20Rules.md) tests the endpoints. The [270-step history](figures/drag.png) is an additional check, not 270 independent repeats. Separate allocations, extra logging and use of subsets of a larger allocation for the smaller modified runs limit the timing comparison.

## Flow fields

[Sampled data and coordinates](../visualization/data/) · [Field definitions](../visualization/data/metadata.json) · [Reader and renderer](../visualization/analysis.py)

**Measured in simulation.** One Gadi node, 104 ranks, SIMPLE iteration 150. The solver ran in double precision; the exported samples are Float32. This is a separate steady solution, not a time sequence, a convergence study or a field from the timed four-node job. The nominal road height is z = −0.3176 m, so the z = 0.55 m cut is about 0.868 m above it.

![Pressure coefficient on the exterior body of the car.](figures/surface_pressure.png)

*The front surface shows a higher pressure coefficient around the nose. Compare the [underside](figures/underbody.png) with the same colour limits. Surface lighting affects appearance; use numerical samples for quantitative work.*

![Speed and projected velocity directions in the vertical centre plane.](figures/airflow.png)

*The arrows have equal length. They indicate direction projected into the x–z plane, omitting the lateral component. They are not streamlines. Speed uses all three components.*

![Horizontal slice of speed, showing the wake downstream of the car.](figures/wake.png)

*Top view. The body is an orientation overlay; the surrounding field is a single horizontal sample. Blank areas are not zero-speed measurements.*

### Check the two points in the article

The [speed crop](figures/wake_speed.png) and [signed crop](figures/wake_sign.png) share the same camera. For two illustrative vertices in the vertical cut, this reads the actual values from the [array file](../visualization/data/plane_centreline_y0.npz) rather than inferring them from colour. Run from the repository root with NumPy installed.

```python
import numpy as np

with np.load('visualization/data/plane_centreline_y0.npz') as field:
    ids = [39244, 36395]
    points = field['points'][ids]
    velocity = field['velocity'][ids].astype(float)
    for xyz, u in zip(points, velocity):
        print(f'x={xyz[0]:.5f}, z={xyz[2]:.5f}, speed={np.linalg.norm(u):.2f}, Ux={u[0]:+.2f}')
```

Both points are at z ≈ 0.40115 m. They are 0.1875 m apart along x. The streamwise component changes from −4.41 to +6.02 m/s. Two points show a difference in direction, not the shape of the entire separation region.

### Cover image

[Original centre-plane view](figures/centreline.png) · [Landscape cover](figures/cover.png)

The cover is a crop of our speed field at y = 0 m, SIMPLE iteration 150. Thin curves join equal speeds at 13 levels from 4.29 to 55.71 m/s. They do not trace particle paths. The silhouette and the area below the road are outside the sampled fluid. They are not zero-velocity readings. The print, feed and landscape crops use the same field, preserving its proportions and colour scale.

### What can be regenerated

`--figures` regenerates 16 analytical plots. `--planes` regenerates the [vertical](figures/plane_centreline_y0.png) and [horizontal](figures/plane_horizontal_z055.png) sections with shared scales (speed 0–65 m/s, pressure coefficient −2 to 1). For kinematic pressure `p`, we use `Cp = p / (0.5 × 38.889²)` with zero reference pressure. The renderer averages vertex values per polygon. The clipping report counts vertices across the whole plane, not screen pixels. On the vertical cut 477 of 140,823 point values exceed Cp = 1.

Nine more images come from our original renders. Five are the [surface mesh](figures/surface_mesh.png), front and underside pressure views, centre-plane vectors and horizontal wake shown above. Four are viewport crops: the cover field, the [combined view](figures/drivaer.png) and both rear views. The original speed scale is 0–60 m/s; surface Cp is −2 to 1 except in the combined view (−2.7 to 1.1). The car surface has 5,229,313 exported faces. We include the two plane arrays, not the entire car mesh or a 3D fluid volume.

**Attribution.** Mark Wasserman and Sergey Lesnik, [Mesh files for the 1st OpenFOAM HPC Challenge (OHC-1), v2](https://doi.org/10.5281/zenodo.15012221), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Changes: team simulation, surface and plane sampling, field conversion, rendering and cropping. We increased contrast only in the whole-car mesh overview, which encodes no pressure or velocity. [Reuse terms](../LICENSE).

**Reading and organization.** The separation of worked examples from their evidence was inspired by [TranNhiem’s FoundationScale](https://github.com/TranNhiem/FoundationScale/tree/a8689d787e24d8d256450e49b19a60650432400e) and its [coverage principles](https://github.com/TranNhiem/FoundationScale/blob/a8689d787e24d8d256450e49b19a60650432400e/docs/DESIGN_PRINCIPLES.md). It was not the runtime for these experiments.
