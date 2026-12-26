[![Beyond the fastest run — Tuning Qwen and OpenFOAM at APAC HPC-AI 2026. Air-speed contours around the DrivAer car.](docs/figures/cover.png)](docs/report.md)

**Ninh Hoang Tai Phat and Tran Hai Dong** · VNUHCM-Saigon Scalers · Finalist team, 9th APAC HPC-AI Competition

[Read the article](docs/report.md) · [Article PDF](docs/report.pdf) · [Team slides (PDF)](docs/presentation.pdf) · [Measurements and methods](docs/evidence.md) · [About the cover](docs/evidence.md#cover-image)

Our highest-throughput Qwen run kept fewer than four in ten replies on time. Our fastest OpenFOAM run took 12.82% less time per step than the default reference. Neither number told us what to expect the next time we ran the same workload.

## What we measured

**[Qwen3-235B on ASPIRE 2A+](docs/report.md#why-we-picked-38).** At least 90% of replies had to start within 3 seconds and average at most 20 ms between tokens. With 38 requests in flight, four exports sharing the same recorded settings all cleared that bar. **Goodput ranged from 1,393 to 1,496 tokens/s.** Two include request timings, two only summaries. At 36, one run fell to just 2.65% on time. [Why we chose 38 without calling it a safe limit.](docs/evidence.md#all-loads-with-the-selected-settings)

**[The first few seconds](docs/evidence.md#before-the-first-completion).** We have client timestamps for six runs. All 126 first-token misses came from requests already in flight before the first completion of each run. None of the 5,281 later requests missed that deadline, though 59 streamed too slowly.

**[OpenFOAM on ASPIRE 2A](docs/report.md#four-runs-three-reference-times).** On four CPU nodes, our best run took **3.118 s/step**. The median of four runs was **3.235**. That’s 9.54% less time than the default Scotch reference, but only 0.31% less than the reference with the same XRC setting. A third reference beat our median. [Compare the settings.](docs/evidence.md#solver)

**[Core binding on Gadi](docs/evidence.md#core-binding-on-gadi).** One step accounted for 36.44% of the time gap between two runs. We kept it in the average and compared medians as well.

**[H100 MIG before the competition](docs/report.md#the-queue-on-a-20-gb-gpu-slice).** Phat tested what happened when a small Qwen server reserved less room for future tokens. All three pairs completed more replies per second. In one pair the slowest replies still started later. [Inspect the paired measurements.](docs/evidence.md#preparation)

These are team measurements, not scores or a ranking. The serving results cover latency and throughput; they do not establish the separate model-accuracy requirement.

## Explore the work

The slides show the runs we presented, including our best OpenFOAM times. The article compares those results with repeat runs and other baselines. This 14-slide edition omits machine names, job IDs and the submission directory map.

[Flow gallery](docs/evidence.md#flow-fields) · [50 serving exports](ai/data/measurements.json) · [GPU layout](profiles/data/ai-team-direct.json) · [CPU runs](hpc/data/aspire_runs.json) · [Competition rules](https://github.com/hpcac/2026-APAC-HPC-AI/tree/3d050964d1008b97fb6d0d7ec5160087cd6883d9)

Of the 50 exports, 40 met the latency target. [Four more attempts](docs/evidence.md#serving) at 32 concurrent requests ended without a benchmark export and have no measured rate.

<details>
<summary>Recompute the numbers and plots locally</summary>

Python 3.12 is enough for the numerical analysis. This works from the included measurements and does not launch a cluster job.

```sh
python reproduce.py --out results
```

For the plots, two sampled flow sections and tests, use a fresh environment. We rendered the published figures with Python 3.12, Matplotlib 3.10.8 and NumPy 2.2.6. Other versions or fonts can change the images. To match those package versions, add `matplotlib==3.10.8 numpy==2.2.6` to the install command.

```sh
python -m pip install -r requirements.txt
python reproduce.py --out results --figures --planes
python -m unittest discover
```

The [methods page](docs/evidence.md) maps results to input files and separates regenerated plots from original renders. To rebuild the article from the checked-in Markdown and PNGs, run `python docs/build_report.py` with Pandoc and Typst installed. Pass `--repo-url` followed by the public GitHub repository URL to link the PDF footer and methods references to that repository.

The cover and four-page reading sample use the [centre-plane render](docs/figures/centreline.png). For the print typography, use Baskerville Old Face, Georgia and Franklin Gothic Book. If unavailable, Typst uses the fallback fonts specified in `docs/cover.typ`.

```sh
typst compile --ppi 144 docs/landscape.typ docs/figures/cover.png
typst compile docs/feed.typ results/reading-sample.pdf
typst compile --ppi 90 docs/feed.typ 'results/feed-{p}.png'
```

</details>

**Topics:** `llm-serving` `sglang` `goodput` `openfoam` `cfd` `mpi` `performance-engineering`

DrivAer images and sampled fields derived from our simulation using Mark Wasserman and Sergey Lesnik’s [OHC-1 mesh, v2](https://doi.org/10.5281/zenodo.15012221) ([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)).

**[Reuse and attribution](LICENSE).** MIT for our software; [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) for our article, plots, renders, reading sample and original data. The team presentation is excluded. Third-party material, including organizer references and logos, retains its own terms.
