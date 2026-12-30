"""Figures (static PNG, English labels so no extra fonts are needed)."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from . import CONDITIONS, LABELS, condition_label  # noqa: E402

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"

plt.rcParams.update({"axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.spines.top": False, "axes.spines.right": False, "font.size": 10,
                     "axes.titlesize": 10, "axes.titlecolor": INK})

ORDER = ["decay_pct", "firmness_g", "vitamin_c_mg100g", "off_flavor", "color_a"]


def plot_evaluation_gap(rows, path):
    """rows: DataFrame with columns target, setting, r2 (three settings)."""
    settings = list(dict.fromkeys(rows.setting))
    colours = [BLUE, ORANGE, AQUA]
    fig, ax = plt.subplots(figsize=(8, 4.2))
    y = np.arange(len(ORDER))[::-1]
    for i, (s, c) in enumerate(zip(settings, colours)):
        sub = rows[rows.setting == s].set_index("target").reindex(ORDER)
        ax.scatter(sub.r2.clip(lower=-0.1), y + (1 - i) * 0.22, s=60, color=c, edgecolor="white", lw=2,
                   zorder=3, label=s)
        for yy, v in zip(y + (1 - i) * 0.22, sub.r2):
            ax.text(max(v, -0.1) + 0.03, yy, f"{v:.2f}", va="center", fontsize=8, color=INK2)
    ax.set_yticks(y, [LABELS[t] for t in ORDER])
    ax.set_xlim(-0.1, 1.15)
    ax.axvline(0, color=INK2, lw=0.8)
    ax.grid(axis="x", color=GRID)
    ax.set_xlabel("R² (1 = perfect, 0 = no better than the average)")
    fig.suptitle("Same random forest, three ways to score it (Kim 1998 data)", x=0.01, ha="left", color=INK)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=1, frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_condition_fits(kim, curves, path):
    """curves: {model name: {target: DataFrame(storage_days, o2_pct, co2_pct, pred)}} (max 2 models)."""
    targets = ["firmness_g", "decay_pct"]
    fig, axes = plt.subplots(len(targets), len(CONDITIONS), figsize=(15, 5.4), sharex=True, sharey="row")
    colours = [BLUE, ORANGE]
    for r, t in enumerate(targets):
        for c, (o2, co2) in enumerate(CONDITIONS):
            ax = axes[r, c]
            for (name, by_t), col in zip(curves.items(), colours):
                d = by_t[t]
                d = d[(d.o2_pct == o2) & (d.co2_pct == co2)]
                ax.plot(d.storage_days, d.pred, color=col, lw=2, label=name)
            pts = kim[((kim.o2_pct == o2) & (kim.co2_pct == co2)) | (kim.storage_days == 0)]
            ax.scatter(pts.storage_days, pts[t], s=40, color=INK, edgecolor="white", lw=1.5, zorder=3,
                       label="Measured (Kim 1998)")
            ax.grid(color=GRID)
            if r == 0:
                ax.set_title(condition_label(o2, co2))
            if c == 0:
                ax.set_ylabel(LABELS[t])
            if r == len(targets) - 1:
                ax.set_xlabel("Days at 2 °C")
    axes[0, 0].legend(loc="lower left", fontsize=8, frameon=False)
    fig.suptitle("Each condition predicted without its own data (leave one condition out)", x=0.01, ha="left",
                 color=INK)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_pooled(pool, model, path):
    """Firmness retention by study and temperature with one shared kinetic model."""
    panels = [("Kim1998", 2.0, "Kim 1998 'Yeobong', 2 °C"), ("Nunes2002", 4.0, "Nunes 2002 'Chandler', 4 °C"),
              ("Nunes2002", 10.0, "Nunes 2002 'Chandler', 10 °C")]
    groups = [("Air", BLUE, lambda d: d.co2_pct == 0, 21, 0),
              ("CO2 10-15 %", ORANGE, lambda d: (d.co2_pct >= 10) & (d.co2_pct < 20), 5, 15),
              ("CO2 20 %", AQUA, lambda d: d.co2_pct >= 20, 3, 20)]
    fig, axes = plt.subplots(1, 3, figsize=(12.5, 4.3), sharey=True)
    for ax, (study, T, title) in zip(axes, panels):
        sub = pool[(pool.study == study) & (pool.temperature_c == T)]
        for lab, col, sel, o2, co2 in groups:
            s = sub[sel(sub)]
            if s.empty:
                continue
            cold, warm = s[s.days_at_20c == 0], s[s.days_at_20c > 0]
            ax.scatter(cold.total_days, cold.retention * 100, s=42, color=col, edgecolor="white", lw=1.5, zorder=3)
            ax.scatter(warm.total_days, warm.retention * 100, s=42, color=col, marker="D", edgecolor="white",
                       lw=1.5, zorder=3)
            days = np.linspace(0, sub.total_days.max(), 60)
            X = pd.DataFrame({"temperature_c": T, "cold_days": days, "days_at_20c": 0.0, "o2_pct": o2, "co2_pct": co2})
            ax.plot(days, model.predict(X) * 100, color=col, lw=2, label=lab)
        ax.set_title(title, loc="left")
        ax.grid(color=GRID)
    axes[0].set_ylabel("Firmness kept (% of day 0)")
    axes[0].legend(fontsize=8, frameon=False, loc="lower left", title="Lines: shared kinetic model", title_fontsize=8)
    fig.supxlabel("Days in storage (diamonds: sampled after one extra day at 20 °C)", fontsize=9, color=INK2)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
