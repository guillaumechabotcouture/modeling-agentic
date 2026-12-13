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
OKABE_ITO: tuple[str, ...] = ("#0072B2", "#D55E00", "#009E73", "#E69F00", "#CC79A7", "#56B4E9", "#111111", "#7F7F7F")


def apply_pub_style() -> None:
    """Configure clean matplotlib defaults suitable for journal-quality PDF/PNG figures."""
    import matplotlib as mpl
    mpl.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"], "font.size": 10,
        "axes.titlesize": 11, "axes.titleweight": "bold", "axes.labelsize": 10, "axes.spines.top": False,
        "axes.spines.right": False, "axes.edgecolor": "#444444", "axes.linewidth": 0.8, "axes.grid": True,
        "grid.color": "#E2E6EC", "grid.linewidth": 0.6, "grid.alpha": 0.8, "xtick.labelsize": 9, "ytick.labelsize": 9,
        "legend.fontsize": 8.5, "legend.frameon": True, "legend.facecolor": "white", "legend.framealpha": 0.9,
        "legend.edgecolor": "#CCCCCC", "figure.facecolor": "white", "savefig.facecolor": "white", "savefig.dpi": 200,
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
    (r"_pct$", " (%)"), (r"_percent$", " (%)"), (r"_usd$", " (US$)"), (r"_days$", " (days)"),
    (r"_months$", " (months)"), (r"_years$", " (years)"), (r"_or$", " (OR)"), (r"_rr$", " (RR)"),
    (r"_rate$", " rate"), (r"_ratio$", " ratio"),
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


_STATE_PALETTE = (("#EEF4FA", "#1E3A5F"), ("#EEF8F4", "#0F5C47"), ("#FFF6EB", "#8C4A08"), ("#F6EFF7", "#6B2D5C"), ("#F1F5F9", "#334155"))
_LEVER_PALETTE = (("#D55E00", "#FFF3EB"), ("#009E73", "#ECFDF5"), ("#0072B2", "#EFF6FF"), ("#CC79A7", "#FDF2F8"), ("#E69F00", "#FFFBEB"))


def _parse_edge_target(target: Any) -> tuple[str, str] | None:
    if isinstance(target, tuple) and len(target) == 2:
        return str(target[0]).strip(), str(target[1]).strip()
    if isinstance(target, str) and (m := re.match(r"^\s*([^\s→>]+?)\s*(?:-->|->|→|=>)\s*([^\s→>]+?)\s*$", target)):
        return m.group(1).strip(), m.group(2).strip()
    return None


def _topo_layers(state_ids: list[str], edges: list[tuple[str, str]]) -> dict[str, int]:
    order = {sid: i for i, sid in enumerate(state_ids)}
    adj = {sid: [] for sid in state_ids}
    for u, v in edges:
        if u in order and v in order and u != v and v not in adj[u]:
            adj[u].append(v)
    mark, dag, depth = {s: 0 for s in state_ids}, {s: [] for s in state_ids}, {s: 0 for s in state_ids}

    def _dfs(u: str) -> None:
        mark[u] = 1
        for v in sorted(adj[u], key=order.__getitem__):
            if mark[v] != 1:
                dag[u].append(v)
                if mark[v] == 0:
                    _dfs(v)
        mark[u] = 2

    for sid in state_ids:
        if mark[sid] == 0:
            _dfs(sid)
    for _ in state_ids:
        for u, vs in dag.items():
            for v in vs:
                depth[v] = max(depth[v], depth[u] + 1)
    return depth


def draw_compartment_schematic(
    states: Sequence[str | Mapping[str, Any]], transitions: Sequence[Sequence[Any] | Mapping[str, Any]],
    interventions: Sequence[str | Mapping[str, Any]] | None = None, *, out_path: str | Path,
    title: str = "Model Structure & Policy Levers", subtitle: str | None = None,
    extra_formats: Sequence[str] | None = None, dpi: int = 200,
) -> Path:
    """Render a thread-safe pure-matplotlib Fig. 1 compartment & policy-lever schematic."""
    import textwrap
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

    _lbl = lambda r: humanize_label(s) if ("_" in (s := str(r or "").strip()) and s.islower()) else s
    norm_s, seen, g_idx = [], set(), {}
    for idx, item in enumerate(states or []):
        m = item if isinstance(item, Mapping) else {"id": str(item)}
        sid = str(m.get("id") or m.get("key") or m.get("name") or f"S{idx + 1}").strip()
        if sid and sid not in seen:
            seen.add(sid); gk = str(m.get("group") or "__default__"); g_idx.setdefault(gk, len(g_idx))
            col = m.get("layer") if m.get("layer") is not None else m.get("col")
            pos = tuple(float(c) for c in m["pos"]) if isinstance(m.get("pos"), (list, tuple)) and len(m["pos"]) == 2 else None
            norm_s.append({"id": sid, "label": str(m.get("label") or "").strip() or _lbl(sid), "sub": str(m.get("sublabel") or m.get("description") or "").strip(), "g": g_idx[gk], "row": m.get("row"), "col": col, "color": str(m.get("color") or m.get("facecolor") or "") or None, "pos": pos})
    if not norm_s:
        raise ValueError("draw_compartment_schematic requires at least one valid state")
    s_by_id, norm_t = {s["id"]: s for s in norm_s}, []
    for t in transitions or []:
        if isinstance(t, Mapping):
            src, dst, lbl, style, rad = str(t.get("from") or t.get("source") or t.get("src") or "").strip(), str(t.get("to") or t.get("target") or t.get("dst") or "").strip(), str(t.get("label") or t.get("rate") or "").strip(), str(t.get("style") or "").lower(), t.get("rad")
        elif isinstance(t, Sequence) and not isinstance(t, (str, bytes)) and len(t) >= 2:
            src, dst, lbl, style, rad = str(t[0]).strip(), str(t[1]).strip(), str(t[2]).strip() if len(t) > 2 and t[2] else "", "", None
        else:
            continue
        if src in s_by_id and dst in s_by_id:
            norm_t.append({"src": src, "dst": dst, "label": lbl, "style": style, "rad": float(rad) if isinstance(rad, (int, float)) and not isinstance(rad, bool) else None})

    layers, dx, dy, bw, bh = _topo_layers([s["id"] for s in norm_s], [(t["src"], t["dst"]) for t in norm_t]), 2.85, 1.75, 1.65, 0.88
    by_col: dict[int, list[dict[str, Any]]] = {}
    for s in norm_s:
        s["col"] = int(s["col"]) if isinstance(s["col"], (int, float)) and not isinstance(s["col"], bool) else layers[s["id"]]
        by_col.setdefault(s["col"], []).append(s)
    has_rows = any(isinstance(s["row"], (int, float)) and not isinstance(s["row"], bool) for s in norm_s)
    coords = {s["id"]: s["pos"] or (c * dx, -float(s["row"]) * dy if (has_rows and s["row"] is not None) else (((len(ns) - 1) / 2.0 - j) * dy if not has_rows else -j * dy)) for c, ns in sorted(by_col.items()) for j, s in enumerate(ns)}

    norm_i, lg_idx = [], {}
    for idx, iv in enumerate(interventions or []):
        m = iv if isinstance(iv, Mapping) else {"name": str(iv)}
        has_pl = "targets" in m and m.get("targets") is not None
        rt = m.get("targets") if has_pl else m.get("target")
        tlist = [] if rt is None else (list(rt) if isinstance(rt, list) else ([rt] if (isinstance(rt, tuple) and not has_pl and len(rt) == 2 and all(isinstance(x, str) for x in rt)) else (list(rt) if isinstance(rt, tuple) else [rt])))
        gk = str(m.get("group") or f"__iv{idx}"); lg_idx.setdefault(gk, len(lg_idx))
        ec, fc = _LEVER_PALETTE[lg_idx[gk] % len(_LEVER_PALETTE)]
        norm_i.append({"name": _lbl(str(m.get("name") or m.get("label") or f"Lever {idx + 1}")), "targets": tlist, "effect": str(m.get("effect") or m.get("mechanism") or "").strip(), "ec": str(m.get("color") or ec), "fc": fc})

    fig = Figure(figsize=(10.0, 5.6), facecolor="white"); FigureCanvasAgg(fig)
    ax = fig.add_subplot(1, 1, 1); ax.set_facecolor("white"); ax.axis("off")

    for s in norm_s:
        cx, cy = coords[s["id"]]; fc, ec = _STATE_PALETTE[s["g"] % len(_STATE_PALETTE)]
        ax.add_patch(FancyBboxPatch((cx - bw / 2 + 0.04, cy - bh / 2 - 0.05), bw, bh, boxstyle="round,pad=0.05,rounding_size=0.14", facecolor="#CBD5E1", edgecolor="none", alpha=0.45, zorder=1))
        ax.add_patch(FancyBboxPatch((cx - bw / 2, cy - bh / 2), bw, bh, boxstyle="round,pad=0.05,rounding_size=0.14", facecolor=s["color"] or fc, edgecolor=ec, linewidth=1.6, zorder=3))
        ax.text(cx, cy + (0.13 if s["sub"] else 0.0), textwrap.fill(s["label"], 16), ha="center", va="center", fontsize=9.5, fontweight="bold", color="#0F172A", zorder=4)
        if s["sub"]:
            ax.text(cx, cy - 0.21, textwrap.fill(s["sub"], 20), ha="center", va="center", fontsize=7.5, color="#475569", zorder=4)

    edges, mids, by_lbl, has_fb = {(t["src"], t["dst"]) for t in norm_t}, {}, {}, False
    tgt_pairs = {p for iv in norm_i for tk in iv["targets"] if (p := _parse_edge_target(tk))}
    tgt_lbls = {tk.strip().lower() for iv in norm_i for tk in iv["targets"] if isinstance(tk, str) and not _parse_edge_target(tk)}
    pill = dict(boxstyle="round,pad=0.15", facecolor="white", edgecolor="none", alpha=0.92)
    for t in norm_t:
        src, dst, lbl, (x1, y1), (x2, y2) = t["src"], t["dst"], t["label"], coords[t["src"]], coords[t["dst"]]
        if src == dst:
            mid = (x1, y1 + bh / 2 + 0.55); mids[(src, dst)] = mid
            ax.add_patch(FancyArrowPatch((x1 - 0.25, y1 + bh / 2 + 0.06), (x1 + 0.25, y1 + bh / 2 + 0.06), connectionstyle="arc3,rad=-1.35", arrowstyle="-|>,head_length=6,head_width=3.5", color="#334155", linewidth=1.4, linestyle="--" if t["style"] == "dashed" else "-", zorder=2))
            if lbl:
                by_lbl[lbl.lower()] = mid; ax.text(mid[0], mid[1] + 0.14, lbl, ha="center", va="center", fontsize=8.2, color="#1E293B", bbox=pill, zorder=5)
            continue
        is_bi, is_back = (dst, src) in edges, x2 < x1 - 1e-6; has_fb = has_fb or is_back
        col_gap = abs(s_by_id[dst]["col"] - s_by_id[src]["col"])
        hits = not is_back and not is_bi and col_gap > 1 and any(abs(x1 + u * (x2 - x1) - ox) <= bw / 2 + 0.18 and abs(y1 + u * (y2 - y1) - oy) <= bh / 2 + 0.18 for oid, (ox, oy) in coords.items() if oid not in (src, dst) for u in np.linspace(0.1, 0.9, 15))
        is_skip = (hits or (abs(y2 - y1) < 1e-6 and col_gap > 1)) and not is_bi
        rad = t["rad"] if t["rad"] is not None else (-0.20 if is_bi else (-float(np.clip(1.6 / max(1.0, abs(x1 - x2)), 0.30, 0.52)) if is_back else (-0.28 if is_skip else 0.0)))
        s0 = min((0.5 * bw + 0.05) / abs(x2 - x1) if abs(x2 - x1) > 1e-9 else 1e9, (0.5 * bh + 0.05) / abs(y2 - y1) if abs(y2 - y1) > 1e-9 else 1e9)
        p0 = (x1, y1 - bh / 2 - 0.06) if (is_back and not is_bi) else ((x1 + 0.15, y1 + bh / 2 + 0.06) if is_skip else (x1 + s0 * (x2 - x1), y1 + s0 * (y2 - y1)))
        p2 = (x2, y2 - bh / 2 - 0.06) if (is_back and not is_bi) else ((x2 - 0.15, y2 + bh / 2 + 0.06) if is_skip else (x2 - s0 * (x2 - x1), y2 - s0 * (y2 - y1)))
        ax.add_patch(FancyArrowPatch(p0, p2, connectionstyle=f"arc3,rad={rad:.3f}", arrowstyle="-|>,head_length=6.5,head_width=3.8", color="#64748B" if is_back else "#1E293B", linewidth=1.55, linestyle="--" if (t["style"] == "dashed" or (is_back and t["style"] != "solid")) else "-", zorder=2))
        mid = (0.5 * (p0[0] + p2[0]) + 0.5 * rad * (p2[1] - p0[1]), 0.5 * (p0[1] + p2[1]) - 0.5 * rad * (p2[0] - p0[0])); mids[(src, dst)] = mid
        if lbl:
            by_lbl[lbl.lower()] = mid; tgt = (src, dst) in tgt_pairs or lbl.lower() in tgt_lbls
            dy_off = -0.02 if is_back else ((-0.24 if y2 < y1 - 0.1 else 0.24) if tgt else ((0.20 if y2 >= y1 - 0.1 else -0.22) if abs(rad) < 1e-6 else (0.14 if rad < 0 else -0.14)))
            ax.text(mid[0], mid[1] + dy_off, lbl, ha="center", va="center", fontsize=8.3, color="#0F172A", bbox=pill, zorder=5)

    xs_all, ys_all = [p[0] for p in coords.values()], [p[1] for p in coords.values()]
    min_x, max_x = min(xs_all), max(xs_all)
    max_fy, min_fy = max([max(ys_all) + bh / 2] + [m[1] + 0.34 for m in mids.values()]), min([min(ys_all) - bh / 2] + [m[1] - 0.32 for m in mids.values()])
    y_int, ibw, ibh = max_fy + 1.15, 2.05, 0.80
    if norm_i:
        _res = lambda tk: ((mids[p][0], mids[p][1], "t") if ((p := _parse_edge_target(tk)) and p in mids) else ((coords[st][0], coords[st][1] + bh / 2 + 0.06, "s") if (st := str(tk).strip()) in coords else ((by_lbl[st.lower()][0], by_lbl[st.lower()][1], "t") if st.lower() in by_lbl else None)))
        res_i = sorted([(iv, pts := [p for tk in iv["targets"] if (p := _res(tk))], float(np.mean([p[0] for p in pts])) if pts else min_x + idx * dx) for idx, iv in enumerate(norm_i)], key=lambda r: r[2])
        ixs = [r[2] for r in res_i]
        if len(ixs) > 1:
            mean0, gap = float(np.mean(ixs)), ibw + 0.38
            for _ in range(10):
                for j in range(1, len(ixs)):
                    if ixs[j] - ixs[j - 1] < gap:
                        midx = 0.5 * (ixs[j - 1] + ixs[j]); ixs[j - 1], ixs[j] = midx - 0.5 * gap, midx + 0.5 * gap
            ixs = [x + 0.35 * (mean0 - float(np.mean(ixs))) for x in ixs]
            for j in range(1, len(ixs)):
                ixs[j] = max(ixs[j], ixs[j - 1] + gap)
        for (iv, pts, _), ix in zip(res_i, ixs):
            ax.add_patch(FancyBboxPatch((ix - ibw / 2, y_int - ibh / 2), ibw, ibh, boxstyle="round,pad=0.05,rounding_size=0.18", facecolor=iv["fc"], edgecolor=iv["ec"], linewidth=1.7, zorder=6))
            ax.text(ix, y_int + (0.14 if iv["effect"] else 0.0), textwrap.fill(iv["name"], 23), ha="center", va="center", fontsize=8.5, fontweight="bold", color=iv["ec"], zorder=7)
            if iv["effect"]:
                ax.text(ix, y_int - 0.21, textwrap.fill(iv["effect"], 27), ha="center", va="center", fontsize=7.4, color="#334155", zorder=7)
            for tx, ty, kind in pts:
                ax.add_patch(FancyArrowPatch((ix, y_int - ibh / 2 - 0.05), (tx, ty), connectionstyle=f"arc3,rad={(-0.10 if tx - ix > 0.6 else (0.10 if tx - ix < -0.6 else 0.0)):.2f}", arrowstyle="-|>,head_length=5.8,head_width=3.4", color=iv["ec"], linewidth=1.55, linestyle="--", alpha=0.92, zorder=4))
                if kind == "t":
                    ax.scatter([tx], [ty], s=36, facecolor=iv["ec"], edgecolor="white", linewidths=1.0, zorder=6)
        min_x, max_x = min(min_x, min(ixs) - ibw / 2), max(max_x, max(ixs) + ibw / 2)

    pad_x, y_top, y_bot = bw / 2 + 0.65, (y_int + ibh / 2 + 0.55) if norm_i else (max_fy + 0.55), min_fy - 0.70
    fig.set_size_inches(max(8.4, min(15.5, (max_x - min_x + 2 * pad_x) * 0.90 + 1.0)), max(4.6, min(10.5, (y_top - y_bot) * 0.90 + 1.2)))
    ax.set_xlim(min_x - pad_x, max_x + pad_x); ax.set_ylim(y_bot, y_top); ax.set_aspect("equal", adjustable="box")
    if subtitle:
        fig.suptitle(title, fontsize=12.5, fontweight="bold", color="#0F172A", y=0.99); ax.set_title(subtitle, fontsize=9.5, color="#475569", pad=8)
    else:
        ax.set_title(title, fontsize=12.2, fontweight="bold", color="#0F172A", pad=10)
    cues = ["Solid arrows: primary flows"] + (["Dashed grey: feedback flows"] if has_fb else []) + (["Colored badges: policy levers"] if norm_i else [])
    ax.text(0.5, 0.01, "   |   ".join(cues), transform=ax.transAxes, ha="center", va="bottom", fontsize=8.0, color="#64748B", style="italic")
    fig.tight_layout()
    out = Path(out_path); out.parent.mkdir(parents=True, exist_ok=True)
    for fmt in (extra_formats or ()):
        if (ext := str(fmt).strip().lstrip(".").lower()) and f".{ext}" != out.suffix.lower():
            fig.savefig(str(out.with_suffix(f".{ext}")), dpi=dpi, bbox_inches="tight", pad_inches=0.15, facecolor="white")
    fig.savefig(str(out), dpi=dpi, bbox_inches="tight", pad_inches=0.15, facecolor="white"); fig.clear()
    return out


plot_model_policy_schematic = draw_compartment_schematic
