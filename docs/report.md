# Beyond the fastest run

Tuning Qwen and OpenFOAM at APAC HPC-AI 2026

*Ninh Hoang Tai Phat and Tran Hai Dong · VNUHCM-Saigon Scalers · Finalist team, 9th APAC HPC-AI Competition*

[Serving data](evidence.md#serving) · [MIG trials](evidence.md#preparation) · [Solver runs](evidence.md#solver) · [Flow gallery](evidence.md#flow-fields)

## The run we ruled out

*Part I · Serving Qwen3 on H100 GPUs*

Our Qwen server peaked at 1,652 tokens a second. We ruled that run out. Of the 1,033 requests, only 409 got a reply that met both latency limits.

Our team, VNUHCM-Saigon Scalers, reached the finals of the [9th APAC HPC-AI Competition](https://www.hpcadvisorycouncil.com/events/2026/APAC-AI-HPC/). We had two problems with different definitions of fast: serve more replies on time and shorten each step of a 65-million-cell airflow simulation without changing the calculation.

*Where we ran: H100 MIG for practice, ASPIRE 2A+ for Qwen on 16 H100s, ASPIRE 2A for CPU timings, and Gadi for flow images and MPI experiments. The organizers’ seven training sessions covered InfiniBand and RDMA, UCX, UCC, NCCL, MPI, profiling, multi-node OpenFOAM, split Qwen serving and job submission on the NSCC and NCI systems.*

For Qwen3-235B, the [rules](https://github.com/hpcac/2026-APAC-HPC-AI/blob/3d050964d1008b97fb6d0d7ec5160087cd6883d9/1.%20Qwen3%20AI%20Task%20Rules.md) gave each reply three seconds to start. After that, tokens had to arrive no more than 20 milliseconds apart on average. At least 90% of requests had to meet both limits. To calculate *goodput*, we took the rate of on-time replies reported by AIPerf and multiplied it by the target reply length, 200 tokens.

![Raw output versus goodput for 50 runs, and a closer look at the runs with higher goodput.](figures/goodput.png)

*Each mark is a run. The right panel changes the horizontal axis to concurrency. Both panels include multiple configurations. The diamond is the organizers’ reference.*

At peak throughput we had 44 requests in flight. The average gap between tokens was 20.003 ms. That looks close enough to 20 to be a rounding error. But the limit applied to each reply separately. Goodput came to just **654 tokens a second**.

Was 44 always that bad? Three other runs at 44 used a different prefill configuration. Between 81.2% and 83.3% of requests made both deadlines. Still short of 90%, but a long way from 39.6%. To choose a load, we needed a narrower comparison.

Of the 50 team runs in the plot, 40 cleared the latency target. Four more attempts, all scheduled for 32 requests in flight, ended without an export. We have no rate for them.

## Why we picked 38

On ASPIRE 2A+, two four-GPU workers read the prompts (*prefill*) for Qwen3-235B-A22B-Instruct-2507-FP8. They sent the attention state over NIXL to one eight-GPU worker on the second node, which generated the replies (*decode*).

The competition fixed the client: it replaced each completed request immediately. We could choose concurrency, not pace the arrivals. These are the deciding loads from [20 runs](evidence.md#all-loads-with-the-selected-settings) with one decoder capped at 256 requests, 4,096-token prefill chunks and an 8,192-token batch limit.

| In flight | Runs meeting target | Goodput (tokens/s) |
|---:|---:|---:|
| 36 | 1 of 2 | 35 · 1,466 |
| 37 | 1 of 1 | 1,479 |
| **38** | **4 of 4** | **1,393 · 1,487 · 1,492 · 1,496** |
| 39 | 1 of 2 | 1,256 · 1,454 |
| 40 | 0 of 3 | 1,227 · 1,274 · 1,349 |
| 44 | 0 of 1 | 654 |

At 38, all four runs passed. The weakest had **865 of 950** replies on time, just ten above the required 855. At 39 the outcome split. Other settings passed at 40. Even at 36, one run hit 97.74% and another just 2.65%. We only have summaries for those two.

We presented 925/954. A [later run](evidence.md#where-requests-missed) got 922/954. They logged 86 and 478 warmup requests respectively, excluded from both totals. We chose 38 because it worked across those observations, not because it was a guaranteed safe limit.

![Cumulative share of replies by first-token wait and mean token gap in the presented run, split at the first completion.](figures/presented.png)

*The run we presented, split into requests launched before the first completion and all later starts. Each curve shows the share at or below a given delay. All 23 late starts came from the opening group. Nine replies streamed too slowly, three of them also late.*

### Where the difference came from

The [reference](https://github.com/hpcac/2026-APAC-HPC-AI/blob/b4df52907f5bbb9152ef6ae902c925fc79d54417/5.%20Common%20Baselines.md) used two four-GPU decoders at 32 in flight: 6.46 replies/s, 90.84% on time. We saw 7.71 and 96.96%. Goodput rose from **1,173.72 to 1,495.58 tokens/s**. Load and batching changed too, so we can’t credit the 27.42% gap to the decoder alone. These are serving measurements, not official scores or model-accuracy results.

## The same 23 late starts

With 38 requests in flight, we saw 23 late starts again at each of three prefill chunk sizes. At 32, both runs had 17. Why did exactly **15 opening requests** get their first token on time in every run?

![Opening requests and later starts at three prefill chunk sizes on ASPIRE 2A+.](figures/joint.png)

*Orange diamonds are requests started before the first completion. Green dots started later. The shaded area meets both deadlines.*

The [timestamps](evidence.md#before-the-first-completion) put the misses in the opening wave. After warmup, AIPerf launched 38 requests over 1.63 ms in the run we presented. The 39th started over three seconds later. In each of the six traces, just 15 opening requests got a token in time.

![Client first-token waits and decoder snapshots in the opening seconds of the presented run.](figures/opening.png)

*The decoder logged 1 running request, then as many as 37. Its clock shows whole seconds. We can’t match a particular dot on the left to a batch on the right.*

Sort the opening requests by first-token wait. Across the six runs, the 15th took 2.84–2.97 s and the 16th took 3.003–3.250 s. In the closest case the 16th missed by just 2.9 ms.

In the presented run, one prefill worker logged 34 requests waiting before the other logged its first batch of the window. The growing decode batch could explain the rising orange band. But the client clock includes queueing, computation and transfer. Fifteen describes where the deadline fell, not a measured limit of either worker.

Across six traces, **all 126 first-token misses** came from the 216 opening requests. None of the 5,281 later starts missed that limit, but 59 streamed too slowly. At 38, the three chunk sizes gave 11, 9 and 32 later slow streams respectively. Each setting had one run in this sweep. We kept the opening wave in every score.

## The queue on a 20 GB GPU slice

Could a shorter queue make the server faster without speeding up a single reply? Before the competition we explored that question on three machines, each with a 20 GB H100 slice. One ran the client and router, one read prompts and one generated replies. Here the model was Qwen3-8B.

![Completion rate and median first-token wait at increasing concurrency.](figures/load.png)

*Two runs per load, 100 requests per run. The lines connect the medians.*

Going from 24 to 32 requests in flight bought 0.4% more throughput. The median wait for the first token rose from 4.96 to 7.60 seconds. The decode queue peaked at 19 requests instead of 11. We kept the load at 32 for the next test because that made the waiting easy to see.

Before accepting a request, [SGLang’s scheduler](https://github.com/sgl-project/sglang/blob/1519acf37c23f2189adb93f57ca9cd2db1bebf18/python/sglang/srt/disaggregation/decode.py#L651-L712) budgets room for future tokens. We compared 512 reserved tokens with 192 on the decoder. Each trial served 160 requests with 512 input and 128 output tokens.

![Throughput, median delay and 99th-percentile delay with 512 or 192 tokens reserved.](figures/paired.png)

*Each line joins a pair of trials. In the orange pair the median wait fell, but the 99th percentile rose from 9.56 to 10.90 seconds.*

Across the [three pairs](evidence.md#reserving-room-for-later-tokens), the median rate rose from 2.80 to 3.42 replies/s. The queue still reached 13. The median gap between tokens rose from 24.07 to 24.42 ms. More replies got through without faster streams.

We took that distinction to ASPIRE, not the setting. The 235B task called for 200 output tokens, more than 192. All six traced runs kept the reservation at 512.

## Airflow around the DrivAer car

*Part II · OpenFOAM on CPU clusters*

Our best four-node run on ASPIRE 2A took 3.118 seconds per step. What did those seconds buy? OpenFOAM v2512 updated the steady flow around a car across 65 million cells. Air enters at 38.889 m/s. To see the fields, we sampled a separate run on Gadi at step 150, using 104 processes on one node.

![Surface pressure on the DrivAer geometry and speed on one horizontal plane through the wake.](figures/drivaer.png)

*Colour scales: pressure coefficient on the car, −2.7 to 1.1 (dimensionless); air speed on the horizontal plane, 0–60 m/s. Dark blue on the plane marks the slow wake.*

The surface underneath the car is hard to see from that angle. Looking up at it also illustrates a distinction that matters when reading a flow image.

![Low-angle view of pressure coefficient on the underside of the car.](figures/underbody.png)

*Underside pressure coefficient, from −2 (blue) to 1 (red). This view uses a narrower scale. It shows pressure on the solid surface, not air speed under the car.*

To see moving air we sampled the fluid on two planes. The images are different views of one solution, not a sequence in time.

*We rendered the flow and the cover from a simulation using Mark Wasserman and Sergey Lesnik’s [OHC-1 mesh, v2](https://doi.org/10.5281/zenodo.15012221) ([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)). The cover curves join equal speeds on the centre plane.*

## Which way is the air moving?

Look at the dark patch just behind the car. Low speed could mean air moving slowly downstream or air moving back towards the vehicle. The colour in a speed plot can’t tell the two apart.

![Speed magnitude on the vertical centre plane near the back of the car.](figures/wake_speed.png)

*Centre-plane speed, 0–60 m/s. The nose is off to the left. Dark blue is slow; pale green is close to the incoming 38.889 m/s.*

![The same crop with negative streamwise velocity in orange.](figures/wake_sign.png)

*Same camera, same solution. Orange marks streamwise velocity below 0 m/s. It does not identify a vortex by itself.*

We picked two sample points at the same height to illustrate the difference. At x = 4.406 m, the speed was **7.21 m/s**, with a streamwise component of **−4.41 m/s**. Less than 19 cm farther downstream, at x = 4.594 m, the speed was **6.63 m/s**, but the streamwise component was **+6.02 m/s**.

That sign change disappears when we reduce a velocity vector to its magnitude. These are [two local samples](evidence.md#check-the-two-points-in-the-article), not an estimate of the length of the recirculation region.

## Four runs, three reference times

On ASPIRE 2A, we ran 512 MPI processes across four CPU nodes. We used Scotch to partition the mesh, enabled rank reordering and turned off XRC, an InfiniBand transport option. The [task](https://github.com/hpcac/2026-APAC-HPC-AI/blob/3d050964d1008b97fb6d0d7ec5160087cd6883d9/2.%20OpenFOAM%20HPC%20Task%20Rules.md) specified 150 steps. The solver reports the average wall time per step starting at step two.

We measured **3.229437, 3.253391, 3.117693 and 3.240210 seconds** per step. Our fastest run took 12.82% less time than the default Scotch reference of 3.575991 seconds. But the [ASPIRE application notes](https://github.com/hpcac/2026-APAC-HPC-AI/blob/b4df52907f5bbb9152ef6ae902c925fc79d54417/4.3%20OpenFOAM%20Application%20Notes%20-%20ASPIRE-2A.md) include two other full runs on the same decomposition. We calculated differences before rounding.

![Run times relative to the default Scotch reference at each node count.](figures/solver.png)

*Blue dots are our solves, orange marks are medians and diamonds show the XRC-off reference. Compare within each row: step counts differ, and rank reordering was off at one node and on at two and four.*

Our median, 3.235 seconds, took **9.54% less time** than the default. With XRC off, the organizers measured 3.245 seconds. Our advantage shrank to **0.31%**. With shared receive contexts (SRX) disabled instead, they measured 3.211 seconds. Our median took **0.75% more time** than that.

The ten-millisecond gap against XRC off is small beside the 136 ms range of our four runs. At one node our median took **3.86% longer** than the [default](evidence.md#solver). At two it took **0.86% longer** than the XRC-off reference. We couldn’t isolate the effect of one MPI option from those comparisons.

### Did the answer change?

For the three ASPIRE runs we presented, we compared every printed value in the force coefficient files against the matching Scotch references. All 13 columns, including the step index, matched across 40, 80 and 150 rows. That checks the reported forces and moments, not every cell in the flow field.

## Dividing the mesh on Gadi

A process needs values from neighbouring processes to update cells on a shared boundary. We looked at the mesh decomposition from a separate four-node run on Gadi to see how evenly those boundaries were distributed.

![Surface mesh of the vehicle and a close view of its exported faces.](figures/surface_mesh.png)

*The inset shows faces on the car. The processor interfaces counted below cut through the fluid mesh, not the bodywork.*

Scotch balanced cell counts closely across 416 MPI processes. The rank with the most cells had just **1.14% more than average**. But the highest count of faces shared with neighbours was **89.12% above average**.

![Cells versus processor faces on each rank and a map of neighbouring ranks.](figures/partition.png)

*Each point on the right is one neighbouring pair. A pair with ten shared faces gets the same one dot as a pair with ten thousand.*

Of 2,690,403 shared faces, 300,065 (11.15%) crossed a machine boundary. To test whether ranks with more shared faces hold others up, we’d compare MPI wait times with local computation on each rank in the same solver steps.

### What changed when we pinned the ranks?

On four Gadi nodes we ran 416 ranks unbound, then pinned each rank to a core. Averages fell from 2.992 to 2.077 s/step. The medians were closer: 2.230 and 2.079 s. [Step 13](evidence.md#core-binding-on-gadi) alone took 51.719 versus 2.058 s, accounting for **36.44% of the total gap**. We kept every timed step. One pair in fixed order can’t tell us whether pinning prevented that stall.

## Giving the coarse grid to fewer processes

OpenFOAM’s pressure solver works through a sequence of coarser grids. Each time the grid gets smaller, there’s less arithmetic left for each process. We wondered whether the solver could save time by involving fewer processes at the coarsest level.

We tried [processor agglomeration](https://gitlab.com/openfoam/core/openfoam/-/blob/87ed40d256d22ea38fcc648dfc82a22162427b18/src/OpenFOAM/matrices/lduMatrix/solvers/GAMG/GAMGProcAgglomerations/masterCoarsestGAMGProcAgglomeration/masterCoarsestGAMGProcAgglomeration.C#L139-214) on Gadi. On four nodes the solver grouped the 416 ranks into sets of 104. Four ranks took the coarsest work. The solver now had to gather data onto those ranks and return the results.

![Relative drag coefficient differences between processor agglomeration and stock GAMG.](figures/drag.png)

*The vertical scales differ. Each percentage below a plot is the change in time per step, not the change in drag.*

The biggest difference in the drag coefficient was 0.0196%, at step 148. All three endpoints met the 0.5% tolerance. But the four-node time went from 2.077 to 2.082 seconds per step. The smaller runs didn’t improve either.

We had one pair per scale on separate allocations, with extra logging in the modified runs. Five milliseconds was too little to call a slowdown. We kept the stock solver.

### What the fastest run hid

At 44 requests in flight, a mean token gap of 20.003 ms hid how many replies missed the limit. At 32 and 38, the six runs with timestamps showed us where to look for late starts: the opening wave. Next time we’d record which batch served each request.

On Gadi, step 13 mattered more to the binding comparison than any other step. We’d alternate the settings on the same nodes with identical logging. On ASPIRE, we didn’t even need another run to change the conclusion. We just needed to put the other two reference times beside ours.

