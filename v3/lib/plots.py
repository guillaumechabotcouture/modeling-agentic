"""Colorblind-safe publication plotting style and clean multi-panel figure helpers.

Optional utilities for Stage 2a/2b figures; enforces clean typography, subtle gridlines,
despined axes, readable font sizes, and non-overlapping legends.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

import numpy as np

# Okabe-Ito colorblind-safe palette
OKABE_ITO: tuple[str, ...] = (
    "#0072B2",  # blue
    "#D55E00",  # vermilion
    "#009E73",  # bluish green
    "#E69F00",  # orange
    "#CC79A7",  # reddish purple
    "#56B4E9",  # sky blue
    "#111111",  # near-black
    "#7F7F7F",  # neutral grey
)


def apply_pub_style() -> None:
    """Configure clean matplotlib defaults suitable for journal-quality PDF/PNG figures."""
    import matplotlib as mpl

    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "axes.labelsize": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#444444",
        "axes.linewidth": 0.8,
        "axes.grid": True,
        "grid.color": "#E2E6EC",
        "grid.linewidth": 0.6,
        "grid.alpha": 0.8,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "legend.fontsize": 8.5,
        "legend.frameon": True,
        "legend.facecolor": "white",
        "legend.framealpha": 0.9,
        "legend.edgecolor": "#CCCCCC",
        "figure.facecolor": "white",
        "savefig.facecolor": "white",
        "savefig.dpi": 200,
    })


def save_pub_fig(fig: Any, path: str | Path, *, dpi: int = 200) -> Path:
    """Save figure with tight bounding box and close cleanly."""
    import matplotlib.pyplot as plt

    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(out), dpi=dpi, bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)
    return out


def plot_calibration_panel(
    ax: Any,
    periods: Sequence[Any],
    observed: Sequence[float] | np.ndarray,
    modeled: Sequence[float] | np.ndarray,
    ci_low: Sequence[float] | np.ndarray,
    ci_high: Sequence[float] | np.ndarray,
    *,
    splits: Sequence[str] | None = None,
    title: str = "",
    ylabel: str = "",
    xlabel: str = "Period",
    color: str = OKABE_ITO[0],
) -> None:
    """Render a clean calibration + holdout panel with shaded 95% PI and train/holdout divider."""
    x = np.arange(len(periods), dtype=float)
    obs = np.asarray(observed, dtype=float)
    mod = np.asarray(modeled, dtype=float)
    lo = np.asarray(ci_low, dtype=float)
    hi = np.asarray(ci_high, dtype=float)

    ax.fill_between(x, lo, hi, color=color, alpha=0.20, label="Model 95% PI")
    ax.plot(x, mod, color=color, linewidth=2.0, label="Model median")

    if splits is not None:
        is_ho = np.array([str(s).lower() in ("holdout", "test", "validation", "oos") for s in splits])
        is_tr = ~is_ho
        if np.any(is_tr):
            ax.scatter(x[is_tr], obs[is_tr], color="#111111", s=26, zorder=4, label="Observed (train)")
        if np.any(is_ho):
            ax.scatter(
                x[is_ho], obs[is_ho], facecolors="white", edgecolors="#111111", linewidths=1.3, s=30, zorder=5,
                label="Observed (holdout)",
            )
            # Shade each actual contiguous holdout span (never shading training rows in between)
            in_span = False
            span_start = 0
            for idx_h, flag in enumerate(is_ho):
                if flag and not in_span:
                    span_start = idx_h
                    in_span = True
                    if idx_h > 0:
                        ax.axvline(idx_h - 0.5, color="#666666", linestyle="--", linewidth=1.0)
                elif not flag and in_span:
                    ax.axvspan(span_start - 0.5, idx_h - 0.5, color="#FDEBD0", alpha=0.25, zorder=0)
                    in_span = False
            if in_span:
                ax.axvspan(span_start - 0.5, x[-1] + 0.5, color="#FDEBD0", alpha=0.25, zorder=0)
    else:
        ax.scatter(x, obs, color="#111111", s=26, zorder=4, label="Observed")

    if len(periods) <= 12:
        ax.set_xticks(x)
        ax.set_xticklabels([str(p) for p in periods])
    else:
        step = max(1, len(periods) // 8)
        ax.set_xticks(x[::step])
        ax.set_xticklabels([str(periods[i]) for i in range(0, len(periods), step)])

    if title:
        ax.set_title(title)
    if ylabel:
        ax.set_ylabel(ylabel)
    if xlabel:
        ax.set_xlabel(xlabel)


def plot_ce_plane_and_ceac(
    psa_summary: dict[str, Any],
    *,
    out_path: str | Path,
    title: str = "Cost-Effectiveness Plane and Acceptability Curves",
    cost_label: str = "Incremental Cost",
    effect_label: str = "Incremental Effectiveness",
    wtp_label: str = "Willingness-to-Pay Threshold",
) -> Path:
    """Render a side-by-side Cost-Effectiveness plane (with frontier + 95% crosshairs) and CEAC."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    apply_pub_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 5.0))

    inc = psa_summary["increments_vs_ref"]
    frontier = psa_summary["frontier"]
    ref_name = psa_summary["reference_strategy"]
    strat_names = list(inc.keys())
    cmap = {nm: OKABE_ITO[i % len(OKABE_ITO)] for i, nm in enumerate(strat_names)}

    # Left panel: CE plane with 95% UI crosshairs
    for nm in strat_names:
        rec = inc[nm]
        mx = rec["mean_inc_effect"]
        my = rec["mean_inc_cost"]
        x_lo, x_hi = rec["inc_effect_95ui"]
        y_lo, y_hi = rec["inc_cost_95ui"]
        col = "#111111" if nm == ref_name else cmap[nm]
        marker = "s" if nm == ref_name else "o"
        if nm != ref_name:
            ax1.plot([x_lo, x_hi], [my, my], color="#BBBBBB", linewidth=1.0, zorder=1)
            ax1.plot([mx, mx], [y_lo, y_hi], color="#BBBBBB", linewidth=1.0, zorder=1)
        ax1.scatter([mx], [my], color=col, s=64, marker=marker, zorder=3, label=nm)

    # Frontier dashed line
    ref_c = next(r["cost"] for r in frontier if r["strategy"] == ref_name)
    ref_e = next(r["effect"] for r in frontier if r["strategy"] == ref_name)
    f_pts = [(r["effect"] - ref_e, r["cost"] - ref_c) for r in frontier if r["status"] == "frontier"]
    if len(f_pts) >= 2:
        f_pts.sort(key=lambda t: (t[0], t[1]))
        ax1.plot([p[0] for p in f_pts], [p[1] for p in f_pts], "--", color="#555555", linewidth=1.2, label="Frontier")
    ax1.axhline(0.0, color="#888888", linewidth=0.7)
    ax1.axvline(0.0, color="#888888", linewidth=0.7)
    ax1.set_title("Cost-effectiveness plane (mean, 95% UI)")
    ax1.set_xlabel(effect_label)
    ax1.set_ylabel(cost_label)
    ax1.legend(loc="best")

    # Right panel: CEAC
    ceac = psa_summary.get("ceac") or []
    wtps = [row["wtp"] for row in ceac]
    if not wtps:
        raise ValueError("psa_summary['ceac'] must contain at least one WTP threshold")
    for nm in strat_names:
        probs = [row["p_optimal"][nm] for row in ceac]
        if probs and max(probs) >= 0.01:
            col = "#111111" if nm == ref_name else cmap[nm]
            ax2.plot(wtps, probs, color=col, linewidth=2.0, label=nm)
    ax2.set_ylim(-0.02, 1.05)
    ax2.set_title("Cost-effectiveness acceptability curves")
    ax2.set_xlabel(wtp_label)
    ax2.set_ylabel("Probability optimal")
    ax2.legend(loc="best")

    fig.suptitle(title, fontsize=12.5, fontweight="bold", y=1.02)
    fig.tight_layout()
    return save_pub_fig(fig, out_path)
