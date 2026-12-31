"""Make the three study panels from signed scores and adjusted contrasts."""

from pathlib import Path

import numpy as np
import pandas as pd

from .design import BANDS, COMPONENTS, CONDITIONS
from .correspondence import load_fits

COLORS = ("#269c81", "#e17c46", "#768abd", "#c55d9e")


def stars(p):
    return "***" if p < 0.001 else "**" if p < 0.01 else "*" if p <= 0.05 else ""


def _panel(ax, groups, contrasts, label, rng, show_ylabel):
    boxes = ax.boxplot(
        groups,
        patch_artist=True,
        widths=0.64,
        showfliers=False,
        medianprops={"color": "#182238", "linewidth": 1.4},
        boxprops={"edgecolor": "#35415b"},
        whiskerprops={"color": "#35415b"},
        capprops={"color": "#35415b"},
    )
    for i, (box, color, values) in enumerate(zip(boxes["boxes"], COLORS, groups, strict=True)):
        box.set_facecolor(color)
        box.set_alpha(0.67)
        ax.scatter(
            rng.uniform(i + 0.9, i + 1.1, len(values)),
            values,
            s=11,
            color="#15223a",
            edgecolors="white",
            linewidth=0.25,
            alpha=0.8,
            zorder=3,
        )
    labels = [s.replace("+", "+\n") for s in CONDITIONS.values()]
    ax.set_xticks(range(1, 5), labels, fontsize=8)
    ax.set_title(label.title(), loc="left", weight="bold", pad=6, fontsize=12)
    if show_ylabel:
        ax.set_ylabel("Mean component score")
    ax.ticklabel_format(axis="y", style="sci", scilimits=(-2, 2), useMathText=True)
    ax.yaxis.get_offset_text().set_fontsize(8)
    ax.tick_params(axis="y", labelsize=8)
    ax.grid(axis="y", lw=0.5, color="#d9e0ed")
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    lo, hi = np.min(np.concatenate(groups)), np.max(np.concatenate(groups))
    extent = hi - lo or 1
    positions = {name: i for i, name in enumerate(CONDITIONS.values(), 1)}
    levels = []
    hits = [
        (positions[t.condition_a], positions[t.condition_b], stars(t.p_adj))
        for t in contrasts.itertuples()
        if stars(t.p_adj)
    ]
    for a, b, mark in sorted(hits, key=lambda v: v[1] - v[0]):
        level = next(
            (
                i
                for i, intervals in enumerate(levels)
                if all(x > b or y < a for x, y in intervals)
            ),
            len(levels),
        )
        if level == len(levels):
            levels.append([])
        levels[level].append((a, b))
        h = hi + (0.075 + 0.13 * level) * extent
        ax.plot(
            [a, a, b, b], [h - 0.02 * extent, h, h, h - 0.02 * extent], color="#172641", lw=0.85
        )
        ax.text((a + b) / 2, h, mark, ha="center", va="bottom", fontsize=10, weight="bold")
    ax.set_ylim(lo - 0.065 * extent, hi + (0.10 + 0.13 * len(levels)) * extent)


def render(features: Path, models: Path, output: Path, *, demo=False, historical=False):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    output.mkdir(exist_ok=True, parents=True)
    scores = pd.read_csv(features / "scores.csv", dtype={"subject": str})
    contrasts = pd.read_csv(models / "full" / "contrasts.csv")
    records = load_fits(features)
    rng = np.random.default_rng(14)
    for index, component in enumerate(COMPONENTS):
        maps = [p.mean(axis=0)[:, index].reshape(50, 30) for _, _, p in records.values()]
        limit = max(np.max(np.abs(x)) for x in maps)
        fig = plt.figure(figsize=(13.8, 10), layout="constrained")
        grid = fig.add_gridspec(3, 1, height_ratios=[0.85, 1, 1], hspace=0.06)
        top = grid[0].subgridspec(1, 4)
        axs = []
        for i, (name, m) in enumerate(zip(CONDITIONS.values(), maps, strict=True)):
            ax = fig.add_subplot(top[0, i])
            axs.append(ax)
            img = ax.imshow(
                m,
                aspect="auto",
                origin="lower",
                cmap="RdBu_r",
                extent=(-0.05, 2.95, 0.5, 50.5),
                vmin=-limit,
                vmax=limit,
                interpolation="nearest",
            )
            ax.axvline(1, ls="--", lw=1.2, color="#25304a")
            ax.set_title(name, color=COLORS[i], weight="bold")
            ax.set_xticks([0, 1, 2, 2.9], ["0", "1", "2", "2.9"])
            ax.set_xlabel("Trial time (s)")
            if i == 0:
                ax.set_ylabel("Frequency (Hz)")
        fig.colorbar(img, ax=axs, label="Component score", shrink=0.82, pad=0.01)
        for row, bands in enumerate((list(BANDS)[:3], list(BANDS)[3:]), 1):
            bottom = grid[row].subgridspec(1, len(bands))
            for col, band in enumerate(bands):
                sub = scores[(scores.component == component) & (scores.frequency == band)]
                groups = [
                    sub.loc[sub.condition == c, "mean_power"].to_numpy() for c in CONDITIONS
                ]
                tests = contrasts[
                    (contrasts.component == component) & (contrasts.frequency == band)
                ]
                _panel(fig.add_subplot(bottom[0, col]), groups, tests, band, rng, col == 0)
        prefix = "Synthetic example   /   " if demo else ""
        if historical:
            prefix += "Historical replay   /   "
        fig.suptitle(
            f"{prefix}Group MCCA   ·   Component {index+1}", fontsize=16, weight="bold"
        )
        fig.supxlabel(
            "Dashed line = plucking cue      •      Points = participant means      •      "
            "BH-adjusted p across 90 contrasts     * ≤ .05     ** < .01     *** < .001",
            fontsize=10,
        )
        fig.savefig(output / f"figure_{index+5}.png", dpi=300, facecolor="white")
        plt.close(fig)
