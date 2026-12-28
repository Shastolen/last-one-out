"""Result plots. Kept deliberately plain: two charts, no dashboard."""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

RANDOM = "#c66b4b"
TEMPORAL = "#2f5d62"
TEXT = "#222222"
GRID = "#dddddd"

DISPLAY = {
    "popularity": "Popularity",
    "itemknn": "Item-kNN",
    "puresvd": "PureSVD",
    "als": "ALS",
}


def _clean(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#888888")
    ax.tick_params(colors=TEXT, labelsize=9)
    ax.yaxis.grid(True, color=GRID, linewidth=0.7)
    ax.set_axisbelow(True)


def plot_protocol_gap(summary, out_path):
    order = ["popularity", "itemknn", "puresvd", "als"]
    df = summary.set_index("model").loc[order].reset_index()
    x = np.arange(len(df))
    width = 0.36

    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.8))
    panels = [
        ("HR@10", "hr_random", "hr_random_lo", "hr_random_hi", "hr_temporal", "hr_temporal_lo", "hr_temporal_hi"),
        ("NDCG@10", "ndcg_random", "ndcg_random_lo", "ndcg_random_hi", "ndcg_temporal", "ndcg_temporal_lo", "ndcg_temporal_hi"),
    ]
    for ax, (label, rk, rlo, rhi, tk, tlo, thi) in zip(axes, panels):
        r, t = df[rk].to_numpy(), df[tk].to_numpy()
        r_err = np.vstack([r - df[rlo].to_numpy(), df[rhi].to_numpy() - r])
        t_err = np.vstack([t - df[tlo].to_numpy(), df[thi].to_numpy() - t])
        ax.bar(x - width / 2, r, width, color=RANDOM, label="random leave-one-out",
               yerr=r_err, capsize=3, error_kw={"ecolor": "#555555", "lw": 0.9})
        ax.bar(x + width / 2, t, width, color=TEMPORAL, label="temporal leave-one-out",
               yerr=t_err, capsize=3, error_kw={"ecolor": "#555555", "lw": 0.9})
        for xi, val, hi in zip(x - width / 2, r, df[rhi].to_numpy()):
            ax.text(xi, hi + 0.004, f"{val:.3f}", ha="center", va="bottom", fontsize=7.5, color=TEXT)
        for xi, val, hi in zip(x + width / 2, t, df[thi].to_numpy()):
            ax.text(xi, hi + 0.004, f"{val:.3f}", ha="center", va="bottom", fontsize=7.5, color=TEXT)
        ax.set_xticks(x)
        ax.set_xticklabels([DISPLAY[m] for m in df["model"]], fontsize=9)
        ax.set_ylabel(label, fontsize=10)
        ax.set_ylim(0, max(df[rhi].max(), df[thi].max()) * 1.22)
        _clean(ax)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, frameon=False,
               fontsize=9, bbox_to_anchor=(0.5, 1.03))
    fig.text(0.5, -0.015,
             "Bars: mean over 5 seeds. Error bars: 95% bootstrap CI over users (n = 6,037).",
             ha="center", fontsize=7.5, color="#666666")
    fig.tight_layout(rect=(0, 0.03, 1, 0.94))
    fig.savefig(out_path, dpi=170, bbox_inches="tight")
    plt.close(fig)


def plot_popularity_matched(matched, out_path):
    order = ["popularity", "itemknn", "puresvd", "als"]
    df = matched.set_index("model").loc[order].reset_index()
    x = np.arange(len(df))
    width = 0.36

    fig, ax = plt.subplots(figsize=(7.2, 3.8))
    r, t = df["hr_random"].to_numpy(), df["hr_temporal"].to_numpy()
    ax.bar(x - width / 2, r, width, color=RANDOM, label="random leave-one-out")
    ax.bar(x + width / 2, t, width, color=TEMPORAL, label="temporal leave-one-out")
    for xi, val in zip(x - width / 2, r):
        ax.text(xi, val + 0.004, f"{val:.3f}", ha="center", va="bottom", fontsize=8, color=TEXT)
    for xi, val in zip(x + width / 2, t):
        ax.text(xi, val + 0.004, f"{val:.3f}", ha="center", va="bottom", fontsize=8, color=TEXT)

    ax.set_xticks(x)
    ax.set_xticklabels([DISPLAY[m] for m in df["model"]], fontsize=9)
    ax.set_ylabel("HR@10", fontsize=10)
    ax.set_ylim(0, max(r.max(), t.max()) * 1.22)
    ax.legend(frameon=False, fontsize=8.5, loc="upper left")
    _clean(ax)
    fig.text(
        0.5,
        -0.02,
        "Held-out items in the most popular quartile only (83% of random holdouts, 71% of temporal). Mean over 5 seeds.",
        ha="center",
        fontsize=7.5,
        color="#666666",
    )
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(out_path, dpi=170, bbox_inches="tight")
    plt.close(fig)
