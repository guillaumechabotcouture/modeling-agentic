"""Colorblind-safe publication plotting style and clean multi-panel figure helpers.

Optional utilities for Stage 2a/2b figures; enforces clean typography, subtle gridlines,
despined axes, readable font sizes, and non-overlapping legends.
"""
from __future__ import annotations

from pathlib import Path
import re
from typing import Any, Mapping, Sequence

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


_UNIT_SUFFIXES: tuple[tuple[str, str], ...] = (
    (r"_pct$", " (%)"),
    (r"_percent$", " (%)"),
    (r"_usd$", " (US$)"),
    (r"_days$", " (days)"),
    (r"_months$", " (months)"),
    (r"_years$", " (years)"),
    (r"_or$", " (OR)"),
    (r"_rr$", " (RR)"),
    (r"_rate$", " rate"),
    (r"_ratio$", " ratio"),
)
_ACRONYMS: set[str] = {"ci", "pi", "ui", "ceac", "ceaf", "evpi", "nmb", "icer", "daly", "qaly", "wtp", "who", "dhs", "rct", "psa", "ess", "od", "or", "rr", "ve", "wape", "mape", "rmse"}


def humanize_label(slug: str) -> str:
    """Convert raw snake_case metric/benchmark identifiers into clean plain-English chart labels."""
    s = str(slug or "").strip()
    if not s:
        return ""
    suffix = ""
    low = s.lower()
    for pat, repl in _UNIT_SUFFIXES:
        if re.search(pat, low):
            s = re.sub(pat, "", s, flags=re.I)
            suffix = repl
            break
    tokens = [t for t in re.split(r"[_\s]+", s) if t]
    out_words: list[str] = []
    for i, tok in enumerate(tokens):
        tl = tok.lower()
        if tl in _ACRONYMS:
            out_words.append(tl.upper())
        elif re.fullmatch(r"\d+[a-z]+", tl):
            out_words.append(tok)
        elif i == 0:
            out_words.append(tok.capitalize())
        else:
            out_words.append(tok.lower())
    return (" ".join(out_words) + suffix).strip()


def plot_benchmark_forest(
    benchmarks: Sequence[Mapping[str, Any]],
    *,
    out_path: str | Path,
    title: str = "External Biological & Empirical Benchmark Verification",
) -> Path:
    """Render a clean, plain-English forest plot of model vs target benchmark ratios (zero snake_case)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    apply_pub_style()
    rows = [b for b in benchmarks if isinstance(b, Mapping)]
    if not rows:
        raise ValueError("plot_benchmark_forest requires at least one benchmark record")

    fig_h = max(3.6, 0.42 * len(rows) + 1.4)
    fig, ax = plt.subplots(figsize=(9.2, fig_h))
    y_pos = np.arange(len(rows), dtype=float)
    labels: list[str] = []
    for idx, b in enumerate(rows):
        raw_name = str(b.get("label") or b.get("name") or f"Benchmark {idx + 1}")
        kind = str(b.get("kind") or b.get("role") or "").strip().lower()
        tag = " [Independent]" if "indep" in kind else (" [Anchored]" if "anchor" in kind else "")
        labels.append(humanize_label(raw_name) + tag)

        target = float(b.get("target") or 1.0)
        mod = float(b.get("modeled") if b.get("modeled") is not None else b.get("engine", target))
        ci = b.get("target_ci") or b.get("ci") or b.get("tolerance")
        denom = abs(target) if abs(target) > 1e-12 else 1.0
        ratio = mod / denom
        passed = bool(b.get("passed", True))
        if isinstance(ci, (list, tuple)) and len(ci) == 2:
            lo_r, hi_r = float(ci[0]) / denom, float(ci[1]) / denom
            ax.plot([min(lo_r, hi_r), max(lo_r, hi_r)], [idx, idx], color="#CBD5E1", linewidth=6.0, solid_capstyle="round", zorder=1)
        ax.scatter(
            [ratio], [idx],
            color=OKABE_ITO[2] if passed else OKABE_ITO[1],
            marker="o" if passed else "X",
            s=58 if passed else 74,
            zorder=3,
        )

    ax.axvline(1.0, color="#334155", linestyle="--", linewidth=1.1, zorder=2)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels)
    ax.invert_yaxis()
    ax.set_xlabel("Model / Published Target Ratio (1.0 = exact match; grey bar = published 95% CI)")
    ax.set_title(title)
    fig.tight_layout()
    return save_pub_fig(fig, out_path)


def plot_prior_posterior_contraction(
    ident_params: Mapping[str, Mapping[str, Any]],
    *,
    out_path: str | Path,
    title: str = "Parameter Identifiability (Prior-to-Posterior Variance Contraction)",
) -> Path:
    """Render a clean horizontal bar chart of variance contraction (%) with status coloring."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    apply_pub_style()
    items = [(str(k), v) for k, v in ident_params.items() if isinstance(v, Mapping)]
    if not items:
        raise ValueError("plot_prior_posterior_contraction requires non-empty ident_params")
    items.sort(key=lambda kv: float(kv[1].get("contraction_pct") or kv[1].get("sd_contraction_pct") or 0.0), reverse=True)

    fig_h = max(3.4, 0.42 * len(items) + 1.4)
    fig, ax = plt.subplots(figsize=(8.6, fig_h))
    y_pos = np.arange(len(items), dtype=float)
    labels = [humanize_label(k) for k, _ in items]
    vals = [float(v.get("contraction_pct") or v.get("sd_contraction_pct") or 0.0) for _, v in items]
    colors = []
    for _, v in items:
        cls = str(v.get("classification") or v.get("status") or "").lower()
        if "constrain" in cls:
            colors.append(OKABE_ITO[2])
        elif "prior" in cls:
            colors.append(OKABE_ITO[1])
        else:
            colors.append(OKABE_ITO[3])

    ax.barh(y_pos, vals, color=colors, alpha=0.88, height=0.62)
    ax.axvline(20.0, color="#D55E00", linestyle=":", linewidth=1.0)
    ax.axvline(50.0, color="#009E73", linestyle="--", linewidth=1.0)
    for i, val in enumerate(vals):
        ax.text(min(val + 1.5, 96.0), i, f"{val:.0f}%", va="center", fontsize=8.5, color="#1E293B")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels)
    ax.invert_yaxis()
    ax.set_xlim(0.0, 108.0)
    ax.set_xlabel("Variance Contraction from Prior to Posterior (%)")
    ax.set_title(title)
    fig.tight_layout()
    return save_pub_fig(fig, out_path)
