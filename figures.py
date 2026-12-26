"""Render the retained observations. No fitted densities or synthetic benchmark samples."""

from html import escape
from io import StringIO
import json
from pathlib import Path

from matplotlib import rc_context
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle

from ai.analysis import ITL_MS, MIN_FRACTION, TTFT_MS

ROOT = Path(__file__).resolve().parent
INK, QUIET, GRID = "#181d25", "#404856", "#dce1e8"
SEA, BLUE, FIRE = "#157668", "#215cba", "#c34b12"
PAPER, MINT = "#ffffff", "#eaf5f2"
PAIRS = (BLUE, FIRE, SEA)


def chart():
    return Figure(figsize=(11, 6.25), dpi=160, facecolor=PAPER)


def panel(fig, rect, title, grid="y"):
    ax = fig.add_axes(rect, facecolor="none")
    ax.set_title(title, loc="left", pad=12, color=INK, weight="bold", fontsize=14)
    ax.spines[:].set_visible(False)
    ax.tick_params(colors=QUIET, labelsize=12, length=0, pad=6)
    ax.set_axisbelow(True)
    ax.grid(axis=grid, color=GRID, linewidth=0.8)
    return ax


def export(fig, out, name, title, description):
    # The article supplies the context; only the standalone page needs its own headline.
    crop = dict(bbox_inches="tight", pad_inches=0.14)
    fig.savefig(out / f"{name}.png", metadata={"Title": title, "Description": description}, **crop)
    # Keep paths for labels so the offline vector file has the same line breaks on every OS.
    buf = StringIO()
    fig.savefig(buf, format="svg", metadata={"Date": None, "Creator": "Saigon Scalers"}, **crop)
    svg = buf.getvalue().split("<svg ", 1)[1]
    attributes, body = svg.split(">", 1)
    body = body.split("</metadata>", 1)[-1]
    html = f'''<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>{escape(title)}</title><style>:root{{--paper:{PAPER}}}body{{margin:24px auto;padding:0 16px;max-width:1080px;color:{INK};font:17px/1.55 system-ui;background:var(--paper)}}h1{{font-size:1.45em}}main{{overflow-x:auto}}svg{{display:block;min-width:850px;width:100%;height:auto}}</style></head>
<body><h1>{escape(title)}</h1><main><svg {attributes} role="img" aria-labelledby="{name}-title {name}-desc"><title id="{name}-title">{escape(title)}</title><desc id="{name}-desc">{escape(description)}</desc>{body}</main><p>{escape(description)}</p></body></html>'''
    (out / f"{name}.html").write_text(html, encoding="utf-8", newline="\n")
    fig.clear()


def load(prep, out):
    closed = prep["loads"]["closed_loop"]
    groups = closed["by_concurrency"]
    ticks = sorted(map(int, groups))
    fig = chart()
    for i, (key, label, col, scale) in enumerate(
        [
            ("request_throughput_per_s", "Requests completed per second", SEA, 1),
            ("ttft_p50_ms", "Median time to first token (s)", FIRE, 1000),
        ]
    ):
        ax = panel(fig, [0.072 + 0.477 * i, 0.20, 0.39, 0.455], label)
        vals = [groups[str(n)][key] for n in ticks]
        ax.set(xlim=(-2, 69), xticks=ticks, xlabel="Concurrent requests")
        for n, row in zip(ticks, vals):
            points = [v / scale for v in row["points"]]
            ax.vlines(n, min(points), max(points), lw=1.5, color=col)
            ax.scatter(
                [n] * len(points), points, facecolors=PAPER, edgecolors=col, s=34, lw=1.5, zorder=4
            )
        mid = [r["median"] / scale for r in vals]
        ax.plot(ticks, mid, color=col, lw=2.4, zorder=3)
        ax.set_ylim(0, max(r["max"] / scale for r in vals) * 1.13)
        for n in (32, 64):
            val = mid[ticks.index(n)]
            ax.annotate(
                f"{val:.2f}",
                (n, val),
                xytext=(-7 if n == 64 else 0, 15),
                textcoords="offset points",
                ha="center",
                weight="bold",
                color=col,
            )
    export(
        fig,
        out,
        "load",
        "Qwen3-8B under load on H100 MIG",
        "Each point is a 100-request run. Lines join the medians of two runs at each load.",
    )


def reservation(prep, out):
    groups = prep["reservation"]["comparisons"]
    fig = chart()
    for i, (key, title, scale) in enumerate(
        [
            ("request_throughput_per_s", "Throughput (req/s)", 1),
            ("ttft_p50_ms", "First token · p50 (s)", 1000),
            ("ttft_p99_ms", "First token · p99 (s)", 1000),
        ]
    ):
        g = groups[key]
        ax = panel(fig, [0.082 + 0.314 * i, 0.23, 0.213, 0.41], title)
        for j, (a, b, c) in enumerate(
            zip(g["reserved_512_points"], g["reserved_192_points"], PAIRS, strict=True), 1
        ):
            ax.plot([0, 1], [a / scale, b / scale], marker=["o", "s", "D"][j - 1], color=c, ms=6, lw=2)
        ax.set(xticks=[0, 1], xticklabels=["512", "192"], xlim=(-0.15, 1.15), xlabel="Reserved tokens")
        ax.margins(y=0.15)
    fig.legend(
        fig.axes[0].lines,
        ["Pair 1", "Pair 2", "Pair 3"],
        loc="upper center",
        bbox_to_anchor=(0.5, 0.762),
        frameon=False,
        ncol=3,
    )
    export(
        fig,
        out,
        "paired",
        "Reserving fewer tokens on H100 MIG",
        "Each line joins two Qwen3-8B trials with 32 requests in flight and 160 replies per trial.",
    )


def hybrid(prep, out):
    runs = prep["hybrid"]["by_length"]
    fig = chart()
    ax = panel(fig, [0.145, 0.195, 0.754, 0.48], "Extra first-token latency (ms)", grid="x")
    lengths = sorted(runs, key=int)
    for i, length in enumerate(lengths):
        d = runs[length]
        a = d["paired_differences_ms"]
        mid = d["paired_difference_median_ms"]
        ax.hlines(i, min(a), max(a), color=BLUE, lw=1.4)
        ax.scatter(a, [i - 0.22, i - 0.09, i + 0.04], s=38, color=BLUE, zorder=3)
        ax.scatter(mid, i + 0.21, marker="D", color=FIRE, s=62, edgecolor=PAPER, zorder=4)
        ax.text(max(a) + 26, i, f"{mid:.1f}", va="center", color=FIRE, weight="bold", fontsize=11)
    ax.set(
        yticks=range(len(lengths)),
        yticklabels=[f"{int(length):,} tokens" for length in lengths],
        ylim=(len(lengths) - 0.5, -0.5),
        xlim=(0, 990),
        xlabel="PD minus colocated (ms)",
    )
    export(
        fig,
        out,
        "topology",
        "Splitting Qwen3.5-4B across two MIG slices",
        "At one request in flight, the split server took longer to start each reply. Dots show paired differences in median delay. Diamonds show the median difference at each length.",
    )


def cache(prep, out):
    data = prep["loads"]["prefix"]["by_variant"]
    fig = chart()
    for i, (key, title) in enumerate(
        [
            ("cached_token_delta_median", "Cached tokens per run"),
            ("request_throughput_per_s", "Requests per second"),
            ("ttft_p50_ms", "Median first token (s)"),
        ]
    ):
        ax = panel(fig, [0.144 + 0.29 * i, 0.225, 0.223, 0.406], title, "x")
        for j, variant in enumerate(("exact_prefix", "early_miss", "random_custom")):
            group = data[variant][key]
            scale = 1000 if i == 2 else 1
            values = [x / scale for x in group["points"]]
            ax.hlines(j, min(values), max(values), color=GRID, lw=2)
            ax.scatter(values, [j - 0.24, j - 0.10, j + 0.04], color=BLUE, s=30)
            ax.scatter(
                group["median"] / scale,
                j + 0.22,
                marker="D",
                color=FIRE,
                edgecolor=PAPER,
                s=56,
                zorder=3,
            )
            if i == 0:
                ax.text(
                    max(values) + 3500,
                    j,
                    f"{group['median']:,.0f}",
                    va="center",
                    fontsize=10,
                    weight="bold",
                    color=INK,
                )
        if i == 0:
            ax.set(
                xlim=(-4500, 69500),
                xticks=[0, 20000, 40000, 60000],
                xticklabels=["0", "20k", "40k", "60k"],
            )
        ax.set(
            yticks=range(3),
            yticklabels=["Exact prefix", "Early miss", "Random"] if not i else [],
            ylim=(2.5, -0.5),
        )
    export(
        fig,
        out,
        "prefix",
        "Reusing prompt prefixes on Qwen3-8B",
        "Three trials of 100 requests per input pattern. Diamonds mark medians. The cache counter counts tokens, not requests.",
    )


def mapping(profiles, out):
    fig = chart()
    for x, name, title in [
        (0.05, "ai-btc-reference", "Organizer reference"),
        (0.54, "ai-team-direct", "Our configuration"),
    ]:
        p = profiles["profiles"][name]["summary"]
        a = fig.add_axes([x, 0.15, 0.41, 0.5])
        a.set(xlim=(0, 8), ylim=(0, 5))
        a.axis("off")
        a.text(0, 4.79, title, fontsize=14, color=INK, weight="bold")
        for mode, y, col in [("prefill", 3.07, BLUE), ("decode", 1.12, SEA)]:
            topo = p["topology"]
            count = topo[mode + "_worker_count"]
            width = topo[mode + "_tensor_parallel_sizes"][0]
            ep = f"   /   EP{topo['decode_expert_parallel_sizes'][0]}" if mode == "decode" else ""
            a.text(
                0,
                y + 1.02,
                f"Node {1 if mode == 'prefill' else 2}   {mode}     {count} × TP{width}{ep}",
                color=col,
                weight="bold",
                fontsize=11,
            )
            for j in range(count):
                a.add_patch(
                    Rectangle(
                        (width * j + 0.04, y),
                        width - 0.08,
                        0.77,
                        facecolor="none",
                        edgecolor=col,
                        lw=1.6,
                    )
                )
                for n in range(width * j, width * (j + 1)):
                    a.add_patch(Rectangle((n + 0.13, y + 0.1), 0.74, 0.57, fc=col, alpha=0.13))
                    a.text(n + 0.5, y + 0.39, str(n), ha="center", va="center", fontsize=10, color=col)
        pch = p["prefill_effective"]["chunked_prefill_size"]
        n = p["benchmark"]["concurrency"]
        a.text(0, 0.28, f"Chunk {pch:,} tokens    /    Concurrency {n}", fontsize=11, color=INK)
    export(
        fig,
        out,
        "deployment",
        "Qwen3-235B on two H100 nodes",
        "Each number is a GPU. The outline groups GPUs assigned to a worker. TP and EP denote tensor and expert parallelism.",
    )


def serving(ai, out):
    runs = list(ai["runs"].values())
    top = ai["runs"]["presentation"]
    ref = ai["organizer_reference"]
    fastest = max(runs, key=lambda r: r["raw_output_tokens_s"])
    fig = chart()
    for i, (key, title, xlab) in enumerate(
        [
            ("raw_output_tokens_s", "All runs", "Raw output tokens/s"),
            ("concurrency", "Runs above 1,150 good tokens/s", "Concurrent requests"),
        ]
    ):
        ax = panel(fig, [0.1 + 0.469 * i, 0.204, 0.366, 0.44], title)
        for ok, c, m, label in [
            (True, SEA, "o", "Meets latency target"),
            (False, FIRE, "x", "Below target"),
        ]:
            rows = [
                r for r in runs if r["meets_latency_sla"] == ok and (not i or r["good_tokens_s"] >= 1150)
            ]
            ax.scatter(
                [r[key] for r in rows],
                [r["good_tokens_s"] for r in rows],
                color=c,
                marker=m,
                s=42,
                label=label,
                alpha=0.8,
            )
        ax.scatter(
            ref[key], ref["good_tokens_s"], marker="D", s=62, color=BLUE, label="Organizer", zorder=4
        )
        ax.scatter(
            top[key],
            top["good_tokens_s"],
            marker="o",
            s=115,
            fc="none",
            ec=INK,
            lw=1.7,
            label=f"Presented (N={top['concurrency']})",
            zorder=5,
        )
        ax.set(
            xlabel=xlab,
            ylabel="Goodput (tokens/s)" if not i else "",
            ylim=(1150, 1550) if i else (0, 1650),
        )
        if i:
            ax.set_xticks([28, 32, 36, 40, 44])
            ax.set_xlim(27, 45)
            ax.annotate(
                f"{top['good_tokens_s']:,.2f}",
                (top[key], top["good_tokens_s"]),
                xytext=(13, 5),
                textcoords="offset points",
                color=INK,
                weight="bold",
            )
        else:
            lowest = min(runs, key=lambda r: r["fraction"])
            ax.annotate(
                f"N={lowest['concurrency']} · {lowest['fraction']:.2%} on time",
                (lowest[key], lowest["good_tokens_s"]),
                xytext=(12, 9),
                textcoords="offset points",
                color=FIRE,
            )
            ax.annotate(
                f"{fastest['raw_output_tokens_s']:,.0f} raw, {fastest['fraction']:.1%} on time",
                (fastest[key], fastest["good_tokens_s"]),
                xytext=(-18, -23),
                ha="right",
                textcoords="offset points",
                color=FIRE,
                arrowprops={"arrowstyle": "-", "color": FIRE},
            )
    fig.legend(
        *fig.axes[0].get_legend_handles_labels(),
        loc="upper center",
        bbox_to_anchor=(0.5, 0.785),
        ncol=4,
        frameon=False,
        fontsize=10,
    )
    export(
        fig,
        out,
        "goodput",
        "Qwen3-235B throughput and goodput",
        f"Of {len(runs)} runs, {sum(r['meets_latency_sla'] for r in runs)} met both deadlines on at least {MIN_FRACTION:.0%} of requests. The diamond is the organizer reference.",
    )


def opening(ai, out):
    audit = ai["request_audit"]["presentation"]
    cutoff = audit["timing"]["first_end_ms"]
    with (ROOT / "ai/data/presentation.jsonl").open(encoding="utf-8") as source:
        groups = {True: [], False: []}
        for line in source:
            r = json.loads(line)
            if r["phase"] == "profiling":
                start = r["start_offset_ms"]
                groups[start < cutoff].append((start / 1000, r["ttft_ms"] / 1000, r["itl_ms"]))
    presented_distribution(groups, out)
    fig = chart()
    ax = panel(fig, [0.083, 0.23, 0.374, 0.40], "Client · first-token wait (s)")
    for initial, color, marker in [(False, SEA, "o"), (True, FIRE, "D")]:
        xs, ys = zip(*[(s, y) for s, y, _ in groups[initial] if s < 10])
        ax.scatter(xs, ys, c=color, marker=marker, s=17, linewidths=0)
    ax.axhline(TTFT_MS / 1000, ls="--", lw=1, color=QUIET)
    ax.text(9.85, 3.18, "3 s limit", ha="right", color=QUIET)
    ax.set(
        xlim=(-0.35, 10),
        ylim=(0, 6.8),
        xticks=range(0, 11, 2),
        xlabel="Request start (s from first start)",
    )
    ax = panel(fig, [0.57, 0.23, 0.374, 0.40], "Decoder · requests per snapshot")
    records = audit["decode_samples"]
    for key, color, marker in [("running", BLUE, "o"), ("transfer", QUIET, "x")]:
        ax.scatter(
            [r["second"] for r in records],
            [r[key] for r in records],
            color=color,
            marker=marker,
            s=36,
            label=key.capitalize(),
        )
    ax.set(
        xlim=(-0.5, 9.5),
        ylim=(-2, 40),
        xticks=range(10),
        xlabel="Log second (relative to export start label)",
    )
    ax.legend(frameon=False, fontsize=10, loc="center right", handletextpad=0.1)
    export(
        fig,
        out,
        "opening",
        "The first seconds of the presented run",
        "Orange diamonds mark the opening requests; green dots are later starts. The decoder logged running and transfer counts by whole second, not by client request.",
    )


def presented_distribution(groups, out):
    fig = chart()
    for i, (title, limit, left, right) in enumerate(
        [("First token (s)", TTFT_MS / 1000, 0, 7), ("Mean token gap (ms)", ITL_MS, 13, 22)]
    ):
        ax = panel(fig, [0.088 + 0.469 * i, 0.24, 0.39, 0.335], title)
        ax.axvline(limit, ls="--", lw=1.2, color=QUIET)
        for initial, color, label in [(True, FIRE, "Opening"), (False, SEA, "Later")]:
            delays = sorted(row[i + 1] for row in groups[initial])
            n = len(delays)
            ax.step(
                [left, *delays, right],
                [0, *(j / n for j in range(1, n + 1)), 1],
                where="post",
                lw=2,
                color=color,
                label=f"{label} (n = {n})",
            )
            share = sum(delay <= limit for delay in delays) / n
            ax.plot(limit, share, marker="o", ms=6, color=color, markeredgecolor=PAPER)
        ax.set(xlim=(left, right), ylim=(-0.025, 1.045))
        ax.set_yticks([0, 0.25, 0.5, 0.75, 1], ["0%", "25%", "50%", "75%", "100%"])
        ax.set_xticks(range(0, 8) if not i else range(14, 23, 2))
    fig.legend(
        *fig.axes[0].get_legend_handles_labels(),
        loc="upper center",
        bbox_to_anchor=(0.5, 0.755),
        ncol=2,
        frameon=False,
    )
    export(
        fig,
        out,
        "presented",
        "Delay distributions in the presented run",
        "Each step shows the fraction of its group at or below that delay. Dots mark the fractions meeting each deadline separately, not the joint pass rate.",
    )


def latency(ai, out):
    runs = sorted(
        (r for k, r in ai["runs"].items() if k.startswith("sweep-n38-")), key=lambda r: r["chunk"]
    )
    samples = []
    for r in runs:
        with (ROOT / "ai/data" / f"{r['name']}.jsonl").open(encoding="utf-8") as source:
            rows = [
                x
                for line in source
                if (x := json.loads(line))["phase"] == "profiling" and x["status"] == "ok"
            ]
        samples.append((r, rows))
    fig = chart()
    for i, (r, rows) in enumerate(samples):
        ax = panel(
            fig,
            [0.078 + i * 0.31, 0.255, 0.258, 0.387],
            f"{r['chunk']:,} tokens · {r['fraction']:.1%} on time",
        )
        ax.add_patch(Rectangle((0, 12), TTFT_MS / 1000, ITL_MS - 12, fc=MINT, zorder=0))
        ax.axvline(TTFT_MS / 1000, ls="--", color=QUIET, lw=1)
        ax.axhline(ITL_MS, ls="--", color=QUIET, lw=1)
        cutoff = ai["request_audit"][r["name"]]["timing"]["first_end_ms"]
        for initial, c, alpha in ((False, SEA, 0.42), (True, FIRE, 0.9)):
            sub = [x for x in rows if (x["start_offset_ms"] < cutoff) == initial]
            ax.scatter(
                [x["ttft_ms"] / 1000 for x in sub],
                [x["itl_ms"] for x in sub],
                color=c,
                s=20 if initial else 9,
                alpha=alpha,
                lw=0,
                marker="D" if initial else "o",
                zorder=3,
            )
        ax.set(
            xlim=(0, 7.5),
            ylim=(12, 21.35),
            xticks=[0, 1, 2, 3, 4, 5, 6, 7],
            yticks=[12, 14, 16, 18, 20],
            xlabel="Time to first token (s)",
        )
        if i == 0:
            ax.set_ylabel("Mean token gap (ms)")
        counts = ai["request_audit"][r["name"]]["outcomes"]
        ax.text(
            0,
            -0.43,
            f"{counts['ttft_only'] + counts['both']} late starts   /   {counts['itl_only'] + counts['both']} slow decodes",
            transform=ax.transAxes,
            fontsize=10,
            weight="bold",
            color=FIRE,
        )
    export(
        fig,
        out,
        "joint",
        "Prefill chunk size and reply latency",
        "At concurrency 38, orange diamonds mark requests started before the first completion and green dots mark later starts. The shaded region meets both limits.",
    )
    fig = chart()
    for i, (key, unit, label, limit) in enumerate(
        [
            ("ttft_ms", 1000, "First token (s)", TTFT_MS / 1000),
            ("itl_ms", 1, "Mean token gap (ms)", ITL_MS),
        ]
    ):
        ax = panel(fig, [0.095 + 0.46 * i, 0.2, 0.37, 0.445], label)
        ax.axvline(limit, ls="--", color=QUIET, lw=1.2)
        for (r, rows), c, ls in zip(samples, (BLUE, SEA, FIRE), ("-", "--", "-."), strict=True):
            x = sorted(v[key] / unit for v in rows)
            n = len(x)
            ax.step(
                [0 if not i else 12] + x,
                [(n - k) / n for k in range(n + 1)],
                where="post",
                lw=2,
                ls=ls,
                color=c,
                label=f"{r['chunk']:,} tokens   (n = {n})",
            )
        ax.set(yscale="log", ylim=(0.0009, 1.15), xlim=(12, 21) if i else (0, 7.4))
        ax.set_yticks([0.001, 0.01, 0.1, 1], ["0.1%", "1%", "10%", "100%"])
        ax.minorticks_off()
    fig.legend(
        *fig.axes[0].get_legend_handles_labels(),
        loc="upper center",
        bbox_to_anchor=(0.5, 0.785),
        ncol=3,
        frameon=False,
        fontsize=10,
    )
    export(
        fig,
        out,
        "latency",
        "Slow replies at three chunk sizes",
        "Each curve shows the share of requests slower than the value on the horizontal axis. Dashed vertical lines mark the deadlines.",
    )


def references(hpc, out):
    data = hpc["aspire"]
    group = data["profiles"][data["presentation_fastest_scales"]["4"]["profile"]]
    times = [r["average_s"] for r in data["runs"] if r["profile"] == group["profile"]]
    mid = group["median_s"]
    fig = Figure(figsize=(8, 4.5), dpi=160, facecolor=PAPER)
    ax = panel(fig, [0.24, 0.19, 0.59, 0.63], "Seconds per step · lower is faster", "x")
    ax.axvline(mid, color=SEA, lw=1.3, ls="--")
    ax.hlines(0, min(times), max(times), lw=1.5, color=BLUE)
    ax.scatter(times, [0] * len(times), s=46, c=BLUE, zorder=3)
    ax.scatter(mid, 0, marker="|", c=SEA, s=330, lw=3, zorder=4)
    refs = [
        data["btc_baselines"][f"scotch_{key}"]["4"]["average_s"]
        for key in ("default", "xrc_disabled", "srx_disabled")
    ]
    ax.scatter(refs, [1, 2, 3], s=60, color=INK, marker="D", zorder=3)
    for i, value in enumerate([mid, *refs]):
        ax.text(
            1.03,
            i,
            f"{value:.3f}",
            va="center",
            transform=ax.get_yaxis_transform(),
            weight="bold",
            fontsize=14,
            color=INK if i else SEA,
        )
    ax.set(
        yticks=range(4),
        yticklabels=["Our median", "Default", "XRC off", "SRX off"],
        xlim=(3.08, 3.62),
        ylim=(3.5, -0.5),
        xticks=[3.1, 3.2, 3.3, 3.4, 3.5, 3.6],
    )
    ax.tick_params(labelsize=14)
    export(
        fig,
        out,
        "references",
        "Four-node OpenFOAM timings on ASPIRE 2A",
        "Four blue dots show the team runs and the dashed line marks their median. Each diamond is one organizer reference at 512 ranks and 150 steps.",
    )


def solver(hpc, out):
    data = hpc["aspire"]
    fig = chart()
    ax = panel(fig, [0.173, 0.193, 0.58, 0.495], "Time relative to the published reference (%)", "x")
    ax.axvline(0, ls="--", color=QUIET, lw=1)
    ax.axvspan(-14, 0, color=MINT, zorder=0)
    labels = []
    for i, n in enumerate(["1", "2", "4"]):
        grp = data["profiles"][data["presentation_fastest_scales"][n]["profile"]]
        base = data["btc_baselines"]["scotch_default"][n]["average_s"]
        vals = sorted(
            100 * (r["average_s"] / base - 1) for r in data["runs"] if r["profile"] == grp["profile"]
        )
        mid = 100 * (grp["median_s"] / base - 1)
        lanes = []
        for x in vals:
            y = next(
                y
                for y in (0, -0.125, 0.125, -0.25, 0.25)
                if all(abs(x - p) > 0.59 or q != y for p, q in lanes)
            )
            lanes.append((x, y))
            ax.scatter(x, i + y, s=70, color=BLUE, ec=PAPER, lw=0.9, zorder=3)
        ax.vlines(mid, i - 0.29, i + 0.29, color=FIRE, lw=3, zorder=5)
        alt = data["btc_baselines"]["scotch_xrc_disabled"].get(n)
        if alt:
            xrc = alt["average_s"]
            offset = 100 * (xrc / base - 1)
            ax.scatter(offset, i + 0.32, marker="D", color=SEA, s=40, zorder=6)
            ax.text(
                offset + 0.55,
                i + 0.32,
                f"{100 * (grp['median_s'] / xrc - 1):+.2f}% vs XRC off",
                fontsize=10,
                bbox={"facecolor": PAPER, "edgecolor": "none", "pad": 1},
                va="center",
                color=SEA,
            )
        labels.append(f"{n} node{'s' if n != '1' else ''}\n{grp['steps']} steps")
        for j, value in enumerate([vals[0], mid]):
            ax.text(
                1.04 + 0.184 * j,
                i,
                f"{value:+.2f}%",
                transform=ax.get_yaxis_transform(),
                va="center",
                color=[BLUE, FIRE][j],
                weight="bold",
            )
    ax.set(
        ylim=(2.5, -0.47),
        xlim=(-14, 9),
        yticks=[0, 1, 2],
        yticklabels=labels,
        xticks=[-12, -8, -4, 0, 4, 8],
    )
    for j, k in enumerate(["Fastest", "Median"]):
        ax.text(1.04 + 0.184 * j, 1.058, k, transform=ax.transAxes, weight="bold", color=INK)
    export(
        fig,
        out,
        "solver",
        "Time per OpenFOAM step on ASPIRE 2A",
        "Zero marks the default Scotch reference. Each dot is a run, orange ticks mark medians, and diamonds show the organizer’s results with XRC off.",
    )


def drift(hpc, out):
    fig = chart()
    fig.text(
        0.085,
        0.77,
        "Absolute change in drag coefficient relative to stock GAMG (%)",
        fontsize=14,
        weight="bold",
    )
    for i, p in enumerate(hpc["gamg"]["comparisons"]):
        ys = p["cd_deviations_pct"]
        step = p["max_history_step"]
        n = p["nodes"]
        ax = panel(
            fig,
            [0.085 + 0.309 * i, 0.263, 0.238, 0.377],
            f"{n} node{'s' if n != 1 else ''}   /   {p['ranks']} ranks",
        )
        xs = range(1, len(ys) + 1)
        ax.fill_between(xs, ys, color=MINT)
        ax.plot(xs, ys, color=SEA, lw=1.6)
        peak = max(ys)
        ax.scatter(step, peak, s=42, color=FIRE, zorder=4)
        ax.annotate(
            f"{peak:.5f}% at {step}",
            (step, peak),
            xytext=(0, 11),
            textcoords="offset points",
            ha="left" if step < len(ys) / 2 else "right",
            weight="bold",
            color=FIRE,
            fontsize=10,
        )
        ax.set(
            ylim=(0, peak * 1.3),
            xlim=(0, len(ys) * 1.03),
            xlabel="SIMPLE step",
            xticks=[1, len(ys) // 2, len(ys)],
        )
        ax.ticklabel_format(style="plain", axis="y")
        ax.locator_params(axis="y", nbins=4)
        ax.text(
            0,
            -0.45,
            f"Time per step   {p['time_relative_difference_percent']:+.3f}%",
            transform=ax.transAxes,
            weight="bold",
            fontsize=11,
            color=INK,
        )
    export(
        fig,
        out,
        "drag",
        "Drag and runtime on Gadi",
        "Each panel compares one run with processor agglomeration to one stock run. The vertical scales differ.",
    )


def admission(prep, out):
    fig = chart()
    row = prep["reservation"]["runs"][0]
    pool = row["server"]["max_total_num_tokens"]
    length = row["workload"]["input_len"]
    ax = panel(fig, [0.086, 0.21, 0.374, 0.43], f"Static budget: {pool:,} tokens")
    xs = range(0, 641)
    ax.plot(xs, [pool / (length + x) for x in xs], lw=2.2, color=BLUE)
    for r in (192, 512):
        est = pool / (length + r)
        ax.scatter(r, est, color=FIRE, zorder=3, s=48)
        ax.annotate(
            f"{est:.1f}", (r, est), xytext=(9, 8), textcoords="offset points", color=FIRE, weight="bold"
        )
    ax.set(
        xlabel="Reserved tokens per request",
        xticks=[0, 192, 384, 512, 640],
        ylabel="Estimated request equivalents",
        ylim=(0, 32),
    )
    ax = panel(fig, [0.573, 0.21, 0.37, 0.43], "Peak decode preallocation queue")
    for i, r in enumerate((512, 192)):
        vals = prep["reservation"]["by_reserved_decode_tokens"][str(r)]["queue_peak_requests"]["points"]
        ax.scatter([i - 0.075, i, i + 0.075], vals, s=68, color=SEA)
        ax.text(i, max(vals) + 2, f"{max(vals):g} waiting", ha="center", weight="bold", color=SEA)
    ax.set(
        xlabel="Reserved tokens per request",
        ylabel="Requests",
        xticks=[0, 1],
        xticklabels=["512", "192"],
        xlim=(-0.45, 1.45),
        ylim=(0, 25),
    )
    export(
        fig,
        out,
        "admission",
        "A smaller allowance for future tokens",
        "The blue curve divides the token budget by prompt length plus reservation, ignoring other constraints. The queue peaks on the right are measured.",
    )


def partition(hpc, out):
    mesh = hpc["gadi_basic"]["partition"]
    width = mesh["ranks_per_host"]
    n = len(mesh["cells_by_rank"])
    fig = chart()
    ax = panel(fig, [0.095, 0.225, 0.34, 0.41], "Cells and processor faces per rank")
    ax.scatter(
        [x / 1000 for x in mesh["cells_by_rank"]],
        [x / 1000 for x in mesh["faces_by_rank"]],
        s=13,
        color=BLUE,
        alpha=0.55,
        lw=0,
    )
    ax.set(xlabel="Cells (thousands)", ylabel="Processor faces (thousands)")
    ax = panel(
        fig,
        [0.58, 0.225, 0.34, 0.41],
        f"{mesh['cross_host_fraction']:.2%} of faces cross nodes",
    )
    for external, color in [(False, BLUE), (True, FIRE)]:
        rows = [(a, b) for a, b, _ in mesh["shared_faces"] if (a // width != b // width) == external]
        if rows:
            ax.scatter(*zip(*rows), s=4, lw=0, alpha=0.7, color=color)
    ticks = list(range(0, n, width)) + [n - 1]
    ax.set(
        xlim=(-4, n + 4),
        ylim=(-4, n + 4),
        xticks=ticks,
        yticks=ticks,
        xlabel="Lower rank ID",
        ylabel="Higher rank ID",
    )
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.text(0.43, 0.19, "Same host", color=BLUE, transform=ax.transAxes, weight="bold")
    ax.text(0.43, 0.08, "Different hosts", color=FIRE, transform=ax.transAxes, weight="bold")
    export(
        fig,
        out,
        "partition",
        "Scotch decomposition on four Gadi nodes",
        f"Each point at left is a rank. At right each point is one neighbouring pair. Each node hosts {width} consecutive ranks.",
    )


def grouping(hpc, out):
    p = next(c for c in hpc["gamg"]["comparisons"] if c["nodes"] == 4)
    masters = p["activation"]["masters_observed"]
    (size,) = p["activation"]["group_sizes_observed"]
    fig = chart()
    ax = fig.add_axes([0.053, 0.175, 0.894, 0.48])
    ax.axis("off")
    ax.set(xlim=(0, 4), ylim=(0, 10))
    for i, master in enumerate(masters):
        x = i + 0.065
        ax.text(x, 9.3, f"Ranks {i * size}–{(i + 1) * size - 1}", weight="bold", color=INK, fontsize=12)
        others = [r for r in range(i * size, (i + 1) * size) if r != master]

        def coords(r):
            return (x + (r % size % 13) * 0.067, 8 - (r % size // 13) * 0.72)

        ax.scatter(*zip(*(coords(r) for r in others)), s=24, color=BLUE, alpha=0.56, linewidth=0)
        ax.scatter(*coords(master), s=72, color=FIRE, marker="D")
        ax.text(x, 1.3, f"Master {master}", color=FIRE, weight="bold", fontsize=12)
    export(
        fig,
        out,
        "ranks",
        "Coarse-grid groups on Gadi",
        f"Diamonds mark the {len(masters)} group masters among {p['ranks']} ranks. The diagram follows rank order, not the shape of the mesh.",
    )


def draw(results, out):
    with rc_context(
        {
            "font.family": ["Segoe UI", "DejaVu Sans"],
            "axes.labelcolor": QUIET,
            "axes.labelpad": 8,
            "font.size": 12,
            "text.color": INK,
            "svg.hashsalt": "saigon-scalers",
        }
    ):
        load(results["preparation"], out)
        admission(results["preparation"], out)
        partition(results["hpc"], out)
        grouping(results["hpc"], out)
        reservation(results["preparation"], out)
        hybrid(results["preparation"], out)
        cache(results["preparation"], out)
        mapping(results["profiles"], out)
        serving(results["ai"], out)
        opening(results["ai"], out)
        latency(results["ai"], out)
        solver(results["hpc"], out)
        references(results["hpc"], out)
        drift(results["hpc"], out)
