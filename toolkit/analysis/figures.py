#!/usr/bin/env python3
"""The harness figures, drawn from a run's saved artifacts only (design: docs/design/v2-figures.md).

    python -m toolkit.analysis.figures render <run_dir> --out <dir> [--labels <yaml>] [--theme dark]
    python -m toolkit.analysis.figures compare <run_dir> <run_dir> ... --out <dir> [--names A,B]
    python3 toolkit/analysis/figures.py --self-test

`render(run_dir)` (the harness, after the analysis) writes `<run_dir>/figures/<name>.png` (180 dpi) and `.svg`, a
`.csv` table view, and the `scripts/figure_validator.py` provenance sidecar (sources relative to the run dir,
`produced_by: harness`). With `out_dir` it writes there instead and never touches the run dir. Each figure is
produced only when its inputs exist; otherwise its `not_produced` entry gives the reason (fail closed, never a silent
skip).

Every axis uses figure_style.fmt (no offset notation); labels come from the spec's presentation.labels (or --labels),
else a readable fallback with a definition line. Nothing here names a disease, component or unit.
"""
from __future__ import annotations

import argparse
import csv
import datetime
import hashlib
import json
import math
import os
import sys
import textwrap

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
from toolkit.analysis import figure_style as FS  # noqa: E402

PRODUCER = "toolkit/analysis/figures.py"
# The figure set in three tiers (owner, 2026-11-02). Tiers 1 and 2 are drawn for every run; tier 3 depends on the
# question: DECISION_SETS maps the spec's deliverable.kind to its decision figures (one declared table; an unknown
# kind gets a not-produced entry, fail closed).
TIERS = {
    "data_model": ("data_coverage", "unit_attributes", "parameters", "calibration_fit", "design_coverage",
                   "sensitivity", "calibration_region", "calibration_top_pairs", "calibration_optical_depth",
                   "calibration_unit_fit", "calibration_residuals", "calibration_transmission",
                   "calibration_bound_share", "calibration_waves", "burden_validation"),
    "simulation": ("timeline", "trajectories", "burn_in", "seasonality", "stochastic_noise"),
}
DECISION_SETS = {
    "package_per_unit": ("headline", "allocation_map", "stability_map", "burden_map", "dollars", "frontier",
                         "cost_per_outcome", "decision_tests", "comparison"),
    "cost_effectiveness": ("ce_frontier", "ce_plane", "ceac", "price_grid", "threshold_price", "evpi", "switching"),
}
TIER_OF = {n: k for k, v in TIERS.items() for n in v}
TIER_OF.update({n: "decision" for v in DECISION_SETS.values() for n in v})
TIER_OF["ce_by_package"] = "decision"
TIER_OF["price_surface"] = "decision"
TIER_OF["budget_frontier"] = "decision"


def deliverable_kind(spec: dict):
    """The spec's deliverable.kind, or None when it declares none (no default: the decision set must be explicit)."""
    k = ((spec or {}).get("deliverable") or {}).get("kind")
    return str(k) if k else None


def tiers_for(spec: dict) -> dict:
    kind = deliverable_kind(spec)
    dec = list(DECISION_SETS.get(kind, ()))
    ce = (spec or {}).get("cost_effectiveness")
    if kind == "package_per_unit" and isinstance(ce, dict):
        dec.append("ce_by_package")
    if isinstance(ce, dict):
        from toolkit.spec import cea as CEASPEC
        if CEASPEC.effective_price_surfaces(ce):
            dec.append("price_surface")
        if ce.get("budget_envelopes") or ce.get("reporting_horizons"):
            dec.append("budget_frontier")
    return dict(TIERS, decision=tuple(dec))


ORDER = TIERS["data_model"] + TIERS["simulation"] + tuple(n for v in DECISION_SETS.values() for n in v
                                                         if n not in TIERS["data_model"] + TIERS["simulation"]) + (
    "ce_by_package", "price_surface", "budget_frontier",
)
TITLE_MAX = 95
CAPTION_MAX = 230          # two lines of the report's caption width


class Missing(Exception):
    """A figure's input is absent; the message is its not-produced reason."""


class PresentationRefused(ValueError):
    """A declared presentation input (boundaries, crosswalk) that is refused: it stops the render (fail closed) and
    is never recorded as one figure's own failure."""


def _hash_file(path: str) -> str:
    if not os.path.exists(path):
        return ""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _provenance_path(png_path: str) -> str:
    return png_path + ".provenance.json"


def validate_figure(png_path: str,
                    source_data_paths: list[str] | None = None,
                    expected_annotations: list[str] | None = None,
                    expected_n_data_points: int | None = None,
                    run_dir: str | None = None) -> None:
    """Record figure provenance sidecar under `run_dir` with no link followed."""
    if not os.path.exists(png_path):
        raise FileNotFoundError(
            f"validate_figure called for {png_path}, which does not exist."
        )
    source_data_paths = source_data_paths or []
    expected_annotations = expected_annotations or []
    source_hashes = {p: _hash_file(p) for p in source_data_paths}
    sidecar = {
        "png_path": os.path.abspath(png_path),
        "generator_script": os.path.abspath(__file__),
        "source_hashes": source_hashes,
        "expected_annotations": list(expected_annotations),
        "expected_n_data_points": expected_n_data_points,
        "written_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
    }
    _publish(_provenance_path(png_path), json.dumps(sidecar, indent=2, sort_keys=True), run_dir)


def resolve_source(run_dir: str, src) -> tuple[str | None, str]:
    """(absolute path, "") of a figure source recorded relative to the run dir, or (None, why) when the recorded path
    is not a string or points outside the run dir. A legacy absolute path inside the run dir is accepted as is."""
    if not isinstance(src, str) or not src:
        return None, f"source {src!r} is not a path"
    root = os.path.realpath(run_dir)
    p = os.path.realpath(src if os.path.isabs(src) else os.path.join(run_dir, src))
    if os.path.commonpath([root, p]) != root:
        return None, f"source {src} is outside the run dir"
    return p, ""


# --------------------------------------------------------------------------- run data
class RunData:
    """Lazy reader of one run's artifacts; records which sources each figure used."""

    def __init__(self, run_dir: str, labels_overlay: dict | None = None, figure_data: dict | None = None,
                 trajectories: dict | None = None):
        import yaml
        self.dir = os.path.abspath(run_dir)
        self._yaml = yaml
        self._cache = {}
        self.used: list[str] = []
        sp = os.path.join(self.dir, "decision_spec.yaml")
        if not os.path.exists(sp):
            raise Missing("no decision_spec.yaml in the run dir")
        self.spec = yaml.safe_load(open(sp, encoding="utf-8"))
        self.override = {"figure_data": figure_data, "trajectories": trajectories}
        eng = self.opt("engine") or {}
        self.pres = load_presentation(self.dir, labels_overlay, self.spec, eng)
        self.labels = FS.Labels(self.spec, card=eng.get("card"), params=eng.get("parameters"),
                                overlay=self.pres["labels"])
        self._geo = None
        du = self.spec["decision_units"]
        self.uid, self.region_col = du["id"], du.get("region")
        with open(os.path.join(self.dir, du["csv"]), newline="", encoding="utf-8") as f:
            self.units = list(csv.DictReader(f))
        self.by_id = {str(u[self.uid]): u for u in self.units}
        self.ids = [str(u[self.uid]) for u in self.units]
        from toolkit.alloc import costs as acosts
        self.pk = acosts.packages(self.spec["options"])
        self.components = list(self.spec["options"]["components"])
        self.primary = ((self.spec.get("objective") or {}).get("outcome")
                        or ((self.spec.get("cost_effectiveness") or {}).get("health_measure") or {}).get("kind", "health"))
        self.comparator = self.spec["comparator"]["package"]

    def _load(self, rel):
        if rel not in self._cache:
            p = os.path.join(self.dir, rel)
            self._cache[rel] = self._yaml.safe_load(open(p, encoding="utf-8")) if os.path.exists(p) else None
        return self._cache[rel]

    def art(self, kind: str) -> dict:
        if self.override.get(kind) is not None:
            return self.override[kind]
        doc = self._load(os.path.join("analysis", f"{kind}.yaml"))
        if doc is None:
            raise Missing(f"needs analysis/{kind}.yaml, which this run does not have")
        rel = os.path.join("analysis", f"{kind}.yaml")
        if rel not in self.used:
            self.used.append(rel)
        return doc["data"]

    def presentation_record(self) -> list[dict]:
        """The presentation files this run's figures read, with their sha: the labels file(s) and, once maps are
        drawn, the boundary and crosswalk files."""
        return list(self.pres["files"]) + (list(self._geo.get("files") or []) if self._geo else [])

    @property
    def geo(self):
        """Unit polygons from the presentation file's boundaries (None without one); loaded once, fail closed."""
        if self.pres.get("boundaries") is None:
            return None
        if self._geo is None:
            try:
                self._geo = load_boundaries(self.pres["boundaries"], self.ids, self.region, self.dir)
            except Exception as e:  # noqa: BLE001 -- the loader's own refusals (ValueError) and any other error
                # reading the declared file: both stop the render (Codex r1)
                raise PresentationRefused(str(e) if isinstance(e, ValueError) else f"{type(e).__name__}: {e}") from e
        return self._geo

    def use(self, rel: str):
        """Record a source file this figure read (besides the analysis artifacts)."""
        if rel not in self.used:
            self.used.append(rel)

    def doc(self, kind):
        """The whole artifact document (envelope included), or None."""
        return self._load(os.path.join("analysis", f"{kind}.yaml"))

    def opt(self, kind):
        try:
            return self.art(kind)
        except Missing:
            return None

    def report(self) -> dict:
        doc = self._load("uncertainty_report.yaml")
        if doc is None:
            raise Missing("needs uncertainty_report.yaml (per-unit package counts over the draws)")
        if "uncertainty_report.yaml" not in self.used:
            self.used.append("uncertainty_report.yaml")
        return doc

    def region(self, i) -> str:
        return str(self.by_id[i].get(self.region_col, "")) if self.region_col else ""

    def regions(self) -> list[str]:
        return sorted({self.region(i) for i in self.ids})

    def plan(self) -> dict:
        return {str(k): v for k, v in self.art("point")["plan"].items()}

    def coords(self):
        """{unit: (lon, lat)} from decision_units.coordinates or lat/lon columns; None when either is missing."""
        c = self.spec["decision_units"].get("coordinates") or {}
        cols = {k.lower(): k for k in (self.units[0] if self.units else {})}
        lat = c.get("lat") or next((cols[k] for k in ("lat", "latitude") if k in cols), None)
        lon = c.get("lon") or next((cols[k] for k in ("lon", "lng", "long", "longitude") if k in cols), None)
        if not lat or not lon:
            return None
        try:
            return {i: (float(self.by_id[i][lon]), float(self.by_id[i][lat])) for i in self.ids}
        except (KeyError, ValueError):
            return None

    def unit_order(self) -> tuple[list[str], str]:
        """Units in display order within a region, and what the order is."""
        fd = self.opt("figure_data")
        if fd and fd.get("burden"):
            b = fd["burden"]
            return sorted(self.ids, key=lambda i: -(b.get(i, {}).get("per_person") or 0)), \
                "comparator burden per person, highest first"
        return sorted(self.ids, key=lambda i: (len(i), i)), self.spec["decision_units"]["id"]

    def window(self):
        return [float(x) for x in self.spec["objective"]["horizon"]]


# --------------------------------------------------------------------------- drawing helpers
def _fig(t, w, h):
    import matplotlib.pyplot as plt
    fig = plt.figure(figsize=(w, h))
    fig.patch.set_facecolor(t["surface"])
    return fig


def _sing(label: str) -> str:
    return label[:-1] if label.endswith("s") and not label.endswith("ss") else label


def _legend_handles(t, items):
    from matplotlib.lines import Line2D
    return [Line2D([0], [0], marker="o", ls="", markerfacecolor=c, markeredgecolor=c, markersize=7, label=lab)
            for lab, c in items]


def _part_path(part):
    """A polygon part (closed rings: the outer one, then its holes, oppositely wound) as one compound path, so the
    fill leaves the holes empty."""
    import numpy as np
    from matplotlib.path import Path
    verts, codes = [], []
    for ring in part:
        verts.append(np.asarray(ring, float))
        codes += [Path.MOVETO] + [Path.LINETO] * (len(ring) - 2) + [Path.CLOSEPOLY]
    return Path(np.vstack(verts), codes)


def _unit_layout(R, ax, t, colors: dict, layout: str, order: list[str], size=None, edge=None, labels=True):
    """Draw every unit: as its polygon (layout 'boundaries', context features in grey, region outlines heavier), as a
    dot at its coordinates ('map'), or in a by-region strip (rows = regions)."""
    ax.set_facecolor(t["surface"])
    if layout == "boundaries":
        import numpy as np
        from matplotlib.collections import LineCollection, PatchCollection
        from matplotlib.patches import PathPatch
        B = R.geo
        if B["context"]:
            ax.add_collection(PatchCollection([PathPatch(_part_path(p)) for p in B["context"]], facecolors=t["band"],
                                              edgecolors=t["surface"], linewidths=0.3, zorder=1))
        parts, cols = [], []
        for i in order:
            for part in B["units"].get(i, []):
                parts.append(part)
                cols.append(colors[i])
        ax.add_collection(PatchCollection([PathPatch(_part_path(p)) for p in parts], facecolors=cols,
                                          edgecolors=t["surface"], linewidths=0.25, zorder=2))
        if B["outline"]:
            ax.add_collection(LineCollection(B["outline"], colors=t["ink2"], linewidths=0.7, zorder=3))
        rings = [r for p in parts + B["context"] for r in p]
        allp = np.vstack(rings) if rings else np.zeros((1, 2))
        ax.set_xlim(allp[:, 0].min(), allp[:, 0].max())
        ax.set_ylim(allp[:, 1].min(), allp[:, 1].max())
        lat = float(np.mean(allp[:, 1]))
        ax.set_aspect(1 / max(math.cos(math.radians(lat)), 0.2) if -90 <= lat <= 90 else 1.0)
        ax.set_xticks([])
        ax.set_yticks([])
        for s in ax.spines.values():
            s.set_visible(False)
        return
    if layout == "map":
        xy = R.coords()
        ids = order
        ax.scatter([xy[i][0] for i in ids], [xy[i][1] for i in ids], c=[colors[i] for i in ids],
                   s=size or 22, edgecolors=edge or t["surface"], linewidths=0.6, zorder=3)
        ax.set_aspect("equal", adjustable="datalim")
        ax.set_xticks([])
        ax.set_yticks([])
        for s in ax.spines.values():
            s.set_visible(False)
        return
    regs = R.regions()
    by = {r: [i for i in order if R.region(i) == r] for r in regs}
    nmax = max(len(v) for v in by.values())
    s = size or max(9, min(40, 2600 / max(nmax, 1) ** 1.25))
    for y, r in enumerate(regs[::-1]):
        xs = list(range(len(by[r])))
        ax.scatter(xs, [y] * len(xs), c=[colors[i] for i in by[r]], s=s, edgecolors=edge or t["surface"],
                   linewidths=0.5, zorder=3)
    ax.set_yticks(range(len(regs)))
    ax.set_yticklabels([f"{r} ({len(by[r])})" for r in regs[::-1]], fontsize=7.5)
    ax.set_xlim(-1, nmax)
    ax.set_ylim(-0.7, len(regs) - 0.3)
    ax.set_xticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.tick_params(length=0, colors=t["ink2"], labelleft=labels)


def _layout(R):
    if R.geo:
        return "boundaries", "units on their boundaries"
    return ("map", "units at their coordinates") if R.coords() else \
        ("strip", f"one row per {R.labels.region_title().lower()}, one dot per unit")


def _publish(path: str, data, root: str) -> None:
    """Publish under the trusted root (the run dir in the harness, the operator's --out offline): atomic, no link
    followed (lib.safe_io)."""
    from toolkit.analysis.artifacts import _safe_io
    _safe_io().publish(path, data, root)


def _finite(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def _axis_max(vals, floor: float = 1e-9) -> float:
    """An axis's upper end from its values: the largest finite one, never below `floor` (no NaN, infinite or
    zero-span limit)."""
    return max([float(v) for v in vals if v is not None and math.isfinite(float(v))] + [floor])


def _prop_max(vals) -> float:
    """The upper end of a proportion axis: 6% above the largest value, never above 1; 0.001 when no value is above
    0 (never a zero span)."""
    top = _axis_max(vals, 0.0)
    return min(top * 1.06, 1.0) if top > 0 else 1e-3


FIG_ENDS = (".png", ".svg", ".png.provenance.json", ".csv")      # what render publishes for one figure


def _file_sigs(dest: str, name: str, ends=FIG_ENDS) -> dict:
    """Each of a figure's files as it is now (inode, mtime, size; None when absent; "unknown" when it cannot be
    examined), no link followed: taken before an attempt so that `_discard` can tell what the attempt published."""
    out = {}
    for end in ends:
        try:
            st = os.lstat(os.path.join(dest, name + end))
            out[end] = (st.st_ino, st.st_mtime_ns, st.st_size)
        except (FileNotFoundError, NotADirectoryError):
            out[end] = None
        except OSError:
            out[end] = "unknown"
    return out


def _discard(dest: str, name: str, root: str, before: dict) -> None:
    """Remove what a figure that failed part way published in this attempt (no link followed), so no file of a
    figure the index does not list is left; best effort. `before`: `_file_sigs` taken before the attempt. A file
    that was already there and that the attempt did not replace is never removed (Codex r3), nor one whose state
    before or after the attempt could not be examined (Codex r4)."""
    from toolkit.analysis.artifacts import _safe_io
    now = _file_sigs(dest, name, tuple(before))
    for end, sig in now.items():
        if sig is None or sig == before[end] or "unknown" in (sig, before[end]):
            continue
        try:
            _safe_io().remove_nofollow(root, os.path.relpath(os.path.join(dest, name + end), root))
        except (OSError, ValueError):
            pass


def _previous_figures(run_dir: str) -> set:
    """The figures the run's previous harness render published (analysis/figures.yaml, each with its files at
    figures/<name>.*): only their files are retired when that figure is not drawn now, so no other file is touched."""
    import yaml
    try:
        doc = yaml.safe_load(open(os.path.join(run_dir, "analysis", "figures.yaml"))) or {}
        return {str(f["figure"]) for f in (doc.get("data") or {}).get("figures") or []
                if isinstance(f, dict) and f.get("figure") and f.get("path") == os.path.join("figures", f"{f['figure']}.png")}
    except (OSError, yaml.YAMLError, AttributeError, TypeError, KeyError):
        return set()


RENDER_FAILED = "figure_render_failed"


def render_findings(not_produced) -> list[dict]:
    """One finding per figure that failed while it was drawn or saved (`render_failed` in its not-produced record):
    figure_render_failed:<figure>. By the tier its record carries (TIER_OF; owner decision on #293, 2026-11-20): a
    decision figure is HIGH and not declarable, so it blocks acceptance; a diagnostic or trace figure (the other
    tiers of TIERS) is MEDIUM and declarable; a record with no tier, or one this module does not know, is treated
    as a decision figure (fail closed). A figure without its inputs is not a finding. The contract check
    (toolkit/analysis/contract.py) reads these from the manifest-hashed analysis/figures.yaml."""
    out = []
    for x in not_produced or []:
        if not (isinstance(x, dict) and x.get("render_failed")):
            continue
        tier = x.get("tier")
        minor = isinstance(tier, str) and tier in TIERS        # TIERS holds the non-decision tiers only
        out.append({"kind": RENDER_FAILED, "severity": "MEDIUM" if minor else "HIGH", "stage": "ANALYZE",
                    "key": str(x.get("figure")),
                    "claim": f"figure {x.get('figure')} ({tier} tier) was not produced: {x.get('reason')}",
                    "scope_declarable": minor, "source": PRODUCER})
    return out


def _fig_bytes(fig, fmt: str, **kw) -> bytes:
    """The figure rendered into memory (it is then published, never saved by path)."""
    import io
    buf = io.BytesIO()
    fig.savefig(buf, format=fmt, **kw)
    return buf.getvalue()


def _write_csv(path, rows: list[dict], root: str):
    import io
    if not rows:
        rows = [{"note": "no rows"}]
    keys = []
    for r in rows:
        keys += [k for k in r if k not in keys]
    f = io.StringIO(newline="")
    w = csv.DictWriter(f, fieldnames=keys)
    w.writeheader()
    for r in rows:
        w.writerow(r)
    _publish(path, f.getvalue(), root)


# --------------------------------------------------------------------------- figures
def _top(fig, inches=0.62):
    """The axes top (figure fraction) that leaves `inches` for the title."""
    return 1 - inches / fig.get_figheight()


def _comp_colors(R, t) -> dict:
    """One categorical slot per component the plan uses, in the spec's component order, contiguous from slot 1 (so
    a stack of them shows only validated adjacent pairs); the same mapping in every figure of the run. Components past
    the eighth share one neutral "other" colour (never a ninth hue)."""
    mix = (R.opt("point") or {}).get("mix") or {}
    used = [c for c in R.components if mix.get(c, 0) > 0] or list(R.components)
    return {c: (t["cat"][n] if n < FS.MAX_CATEGORIES else t["ink2"]) for n, c in enumerate(used)}


def spec_differences(Rs) -> list[str]:
    """What differs between the runs' specs where it bears on the headline (window, delivery, envelope, comparator,
    uncertainty sources and level, engine mappings and choice, package definitions), in words."""
    def get(R, path):
        x = R.spec
        for k in path:
            x = (x or {}).get(k) if isinstance(x, dict) else None
        return x
    checks = [(("objective", "horizon"), "outcome window"), (("objective", "delivery"), "delivery period"),
              (("constraints", "envelope_usd"), "envelope"), (("constraints", "fixed_costs_usd"), "fixed costs"),
              (("comparator", "package"), "comparator"), (("uncertainty", "sources"), "uncertainty sources"),
              (("uncertainty", "level"), "interval level"),
              (("options", "engine_map"), "component engine mappings"),
              (("decision_units", "engine_attributes"), "engine unit attributes"),
              (("analysis", "decision_tests"), "decision tests")]
    out = []
    for path, name in checks:
        vals = [json.dumps(get(R, path), sort_keys=True, default=str) for R in Rs]
        if len(set(vals)) > 1:
            out.append(name)
    defs = {}
    for R in Rs:
        for k, cs in R.pk.items():
            defs.setdefault(k, set()).add(tuple(sorted(cs)))
    if any(len(v) > 1 for v in defs.values()):
        out.append("package definitions")
    engs = {json.dumps((R.opt("engine") or {}).get("card", {}).get("version")) for R in Rs}
    if len(engs) > 1:
        out.append("engine version")
    return out


def _spec_threshold(R) -> tuple[float, str]:
    """The share of units whose package must change for a test to count as changing the plan: the spec's
    analysis.share_threshold, else thresholds.yaml."""
    v = (R.spec.get("analysis") or {}).get("share_threshold")
    if v is not None:
        return float(v), "spec analysis.share_threshold"
    import yaml
    return float(yaml.safe_load(open(os.path.join(ROOT, "toolkit", "analysis", "thresholds.yaml")))
                 ["decision_tests"]["share_threshold"]), "thresholds.yaml"


def _bound_attributes(R) -> list[dict]:
    """The spec's engine attributes as bound: {attribute, kind: column|columns|value, columns, value, source}."""
    out = []
    for a, m in ((R.spec.get("decision_units") or {}).get("engine_attributes") or {}).items():
        m = m or {}
        if "value" in m:
            out.append({"attribute": a, "kind": "value", "columns": [], "value": m["value"], "source": m.get("source")})
        elif "column" in m:
            out.append({"attribute": a, "kind": "column", "columns": [m["column"]], "split": m.get("split")})
        elif "columns" in m:
            cols = m["columns"]
            out.append({"attribute": a, "kind": "columns", "columns": list(cols.values()) if isinstance(cols, dict)
                        else list(cols), "keys": list(cols) if isinstance(cols, dict) else None})
    cal = R.spec.get("calibration") or {}
    if cal.get("attribute"):
        out.append({"attribute": cal["attribute"], "kind": "calibrated", "columns": [], "source": "calibration"})
    return out


def _num_or_none(v):
    try:
        x = float(v)
        return x if math.isfinite(x) else None
    except (TypeError, ValueError):
        return None


def _x_format(ax, values) -> None:
    """Compact numbers on x, except calendar years, which keep their digits."""
    vals = [v for v in values if v is not None]
    if vals and 1800 <= min(vals) and max(vals) <= 2200:
        from matplotlib.ticker import FuncFormatter, MaxNLocator
        ax.xaxis.set_major_locator(MaxNLocator(nbins=4, steps=[1, 2, 5, 10]))
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _p: f"{v:g}"))
    else:
        FS.set_axis_format(ax, "x")
        ax.locator_params(axis="x", nbins=4)


def _clip(s: str, n: int) -> str:
    return s if len(s) <= n else s[:n - 1] + "…"


def fig_data_coverage(R, t):
    import yaml
    regs = R.regions()
    pops = (R.spec.get("decision_units") or {}).get("populations") or {}
    popcols = [pm["column"] for pm in pops.values() if isinstance(pm, dict) and pm.get("column")]
    pop = {i: sum(_num_or_none(R.by_id[i].get(c)) or 0.0 for c in popcols) for i in R.ids}
    attrs = _bound_attributes(R)
    der_p = os.path.join(R.dir, "data", "derivations.yaml")
    ders = (yaml.safe_load(open(der_p)) or {}).get("derivations") or [] if os.path.exists(der_p) else []
    if ders:
        R.use("data/derivations.yaml")
    inputs = []
    for dv in ders:
        cols = dv.get("columns") or {}
        for inp in dv.get("inputs") or []:
            inputs.append({"input": inp, "derivation": dv.get("id"), "used": len((cols.get("uses") or {}).get(inp) or []),
                           "ignored": len((cols.get("ignores") or {}).get(inp) or {})})
    rows = []
    for r in regs:
        ids = [i for i in R.ids if R.region(i) == r]
        rows.append({"region": r, "units": len(ids), "population": sum(pop[i] for i in ids)})
    miss_total = 0
    for a in attrs:
        cells = [R.by_id[i].get(c) for i in R.ids for c in a["columns"]]
        miss = sum(1 for v in cells if v is None or str(v).strip() == "" or str(v).lower() == "nan")
        miss_total += miss
        binding = ("from " + ", ".join(a["columns"][:3]) + (f" … ({len(a['columns'])} columns)"
                                                             if len(a["columns"]) > 3 else "")
                   if a["columns"] else (f"set to {a.get('value')}" if a["kind"] == "value"
                                         else "calibrated by the run"))
        rows.append({"attribute": a["attribute"], "binding": ",".join(a["columns"]) if a["columns"] else binding,
                     "shown": binding, "source": a.get("source") or "", "missing_cells": miss,
                     "cells": len(cells)})
    rows += inputs
    U = R.labels.unit_title()
    RT = R.labels.region_title()
    na = len(attrs)
    H = 0.6 + 0.24 * len(regs) + 0.5 + 0.2 * na + 0.5 + (0.22 * len(inputs) + 0.3 if inputs else 0) + 0.4
    fig = _fig(t, 7.8, H)
    y = H - 0.65
    h1 = 0.24 * len(regs)
    a1 = fig.add_axes([0.24, (y - h1) / H, 0.62, h1 / H])
    FS.style(a1, t, grid="x")
    pv = [x["population"] for x in rows[:len(regs)]]
    a1.barh(range(len(regs))[::-1], pv, height=0.6, color=t["cat"][0])
    for k, x in enumerate(rows[:len(regs)][::-1]):
        a1.text(x["population"], k, f"  {x['units']} {U}", va="center", fontsize=7, color=t["ink2"])
    a1.set_yticks(range(len(regs)))
    a1.set_yticklabels(regs[::-1], fontsize=7.5)
    a1.set_xlim(0, max(pv + [1]) * 1.2)
    FS.set_axis_format(a1, "x", "count")
    a1.set_title(f"population and {U} by {RT.lower()}", fontsize=8.5, loc="left", color=t["ink"])
    y -= h1 + 0.75
    h2 = 0.2 * na
    a2 = fig.add_axes([0.02, (y - h2) / H, 0.96, max(h2, 0.2) / H])
    a2.axis("off")
    a2.set_title("engine attributes as bound by the spec (units-table column, or a value with its source)", fontsize=8.5,
                 loc="left", color=t["ink"])
    for k, x in enumerate([r for r in rows if "attribute" in r]):
        yy = 1 - (k + 0.5) / max(na, 1)
        a2.text(0.0, yy, x["attribute"], fontsize=7.5, color=t["ink"], va="center", transform=a2.transAxes)
        a2.text(0.22, yy, _clip(str(x["shown"]), 62), fontsize=7.5,
                color=t["ink2"], va="center", transform=a2.transAxes)
        miss = (f"{x['missing_cells']} of {x['cells']} cells missing" if x["cells"]
                else ("source: " + _clip(os.path.basename(str(x["source"]).split(" ")[0]), 34) if x["source"]
                      and x["source"] != "calibration" else "from the calibration targets"))
        a2.text(0.72, yy, miss, fontsize=7.5, color=t["ink"] if x["missing_cells"] else t["ink2"], va="center",
                transform=a2.transAxes)
    if inputs:
        y -= h2 + 0.75
        h3 = 0.22 * len(inputs)
        a3 = fig.add_axes([0.42, (y - h3) / H, 0.5, h3 / H])
        FS.style(a3, t, grid="x")
        ys = range(len(inputs))[::-1]
        a3.barh([v + 0.18 for v in ys], [x["used"] for x in inputs], height=0.34, color=t["cat"][0], label="used")
        a3.barh([v - 0.18 for v in ys], [x["ignored"] for x in inputs], height=0.34, color=t["cat"][1],
                label="ignored (with a reason)")
        a3.set_yticks(list(ys))
        a3.set_yticklabels([_clip(os.path.basename(x["input"]), 42) for x in inputs],
                           fontsize=7)
        FS.set_axis_format(a3, "x", "count")
        a3.legend(loc="lower right", fontsize=7)
        a3.set_title("staged inputs, through the derivation, to the units table: columns per input", fontsize=8.5, loc="left",
                     color=t["ink"])
    cs = R.spec.get("calibration") or {}
    meas = []
    if cs.get("target_frame"):
        meas.append("calibration target frame declared")
    if cs.get("target_uncertainty"):
        meas.append("target error model declared")
    title = (f"{len(R.ids)} {U} in {len(regs)} {RT.lower()}s; {na} engine attributes bound, "
             f"{miss_total} missing cells" + (f"; {len(inputs)} staged inputs" if inputs else ""))
    cap = ("Units and population by region, how each engine attribute is bound, and the columns each staged input "
           "contributes to the units table (data/derivations.yaml)"
           + (f"; {', '.join(meas)}." if meas else "; no measurement model declared.")
           + ("" if inputs else " No derivation record in the run dir."))
    return fig, title, cap, rows, "data coverage and provenance"


def fig_unit_attributes(R, t):
    import numpy as np
    attrs = [a for a in _bound_attributes(R) if a["kind"] in ("column", "columns")]
    if not attrs:
        raise Missing("the spec binds no engine attribute to units-table columns")
    card = (R.opt("engine") or {}).get("card") or {}
    vr = card.get("valid_ranges") or {}
    regs = R.regions()
    panels = []
    for a in attrs:
        if a["kind"] == "columns" and len(a["columns"]) == 12 and not a.get("keys"):
            panels.append(("profile", a["attribute"], a["columns"], None))
        elif a["kind"] == "columns":
            for k, c in zip(a.get("keys") or a["columns"], a["columns"]):
                panels.append(("scalar", f"{a['attribute']}: {k}", [c], None))
        else:
            panels.append(("scalar", a["attribute"], a["columns"], a.get("split")))
    ncol = 3
    nrow = math.ceil(len(panels) / ncol)
    ph = 0.17 * len(regs) + 0.7
    fig = _fig(t, 8.2, ph * nrow + 0.9)
    gs = fig.add_gridspec(nrow, ncol, left=0.1, right=0.98, top=_top(fig, 0.7),
                          bottom=max(0.08, 0.48 / fig.get_figheight()), hspace=0.65, wspace=0.14)
    rows, outside = [], 0
    for n, (kind, name, cols, split) in enumerate(panels):
        ax = fig.add_subplot(gs[n // ncol, n % ncol])
        FS.style(ax, t, grid="x")
        if kind == "profile":
            M = np.array([[_num_or_none(R.by_id[i].get(c)) or np.nan for c in cols] for i in R.ids])
            for row in M:
                ax.plot(range(1, 13), row, color=t["neutral"], lw=0.6)
            ax.plot(range(1, 13), np.nanmedian(M, axis=0), color=t["cat"][0], lw=2)
            ax.set_xticks([1, 4, 7, 10])
            ax.set_xlabel("month (median in colour)", fontsize=7)
            FS.set_axis_format(ax, "y")
            rows += [{"attribute": name, "unit": i, **{c: v for c, v in zip(cols, M[k])}} for k, i in enumerate(R.ids)]
        else:
            lo_hi = vr.get(name.split(":")[0])
            for yv, r in enumerate(regs[::-1]):
                vals = []
                for i in R.ids:
                    if R.region(i) != r:
                        continue
                    raw = R.by_id[i].get(cols[0])
                    vs = [_num_or_none(x) for x in str(raw).split(split)] if split else [_num_or_none(raw)]
                    vals += [v for v in vs if v is not None]
                    rows += [{"attribute": name, "unit": i, "region": r, "value": v} for v in vs]
                bad = [v for v in vals if lo_hi and not (lo_hi[0] <= v <= lo_hi[1])]
                outside += len(bad)
                ax.scatter(vals, [yv] * len(vals), s=7, color=t["cat"][0], edgecolors=t["surface"], linewidths=0.3,
                           zorder=3)
                if bad:
                    ax.scatter(bad, [yv] * len(bad), s=30, facecolors="none", edgecolors=t["ink"], linewidths=1,
                               zorder=4)
            ax.set_yticks(range(len(regs)))
            ax.set_yticklabels(regs[::-1] if n % ncol == 0 else [], fontsize=6.5)
            _x_format(ax, [r["value"] for r in rows if r.get("attribute") == name and r.get("value") is not None])
        ax.tick_params(labelsize=6.5)
        ax.set_title(_clip(name, 34), fontsize=8, loc="left", color=t["ink"])
    vals_bound = [a for a in _bound_attributes(R) if a["kind"] == "value"]
    title = (f"{len(attrs)} unit attributes across {len(R.ids)} {R.labels.unit_title()}; {outside} outside the "
             f"engine's valid ranges")
    cap = ("Each bound attribute by region (dots: units; ringed: outside the engine card's valid range); monthly "
           "profiles as thin lines with the median." + (f" Set by value: {', '.join(a['attribute'] for a in vals_bound)}."
                                                       if vals_bound else ""))
    return fig, title, cap, rows, "unit attribute distributions"


def fig_parameters(R, t):
    eng = R.opt("engine") or {}
    params = eng.get("parameters") or []
    if not params:
        raise Missing("needs the engine parameters (analysis/engine.yaml)")
    rep = {}
    try:
        rep = R.report()
    except Missing:
        pass
    drawn = {x["name"]: x for x in rep.get("parameters_drawn") or [] if isinstance(x, dict) and x.get("name")}
    cal_theta = (R.opt("calibration") or {}).get("theta") or {}
    sv = eng.get("spec_values") or {}       # values the signed spec sets (toolkit/spec/engine_parameters.py)
    rows = []
    for p in params:
        name = p["name"]
        d = drawn.get(name) or {}
        s = sv.get(name) if isinstance(sv.get(name), dict) else None
        if s is not None:
            kind = "spec value"
        elif d.get("source_kind") in ("priors", "prior"):          # toolkit/spec/priors.py plan(): "priors"
            kind = "prior"
        elif name in cal_theta or d.get("source_kind") == "calibration":
            kind = "calibrated"
        else:
            kind = p.get("kind") or "fixed"
        rng = d.get("range") if d.get("range") else (s.get("card_range") if s is not None else None) \
            or [p.get("lo"), p.get("hi")]
        lo, hi = (_num_or_none(rng[0]), _num_or_none(rng[1])) if rng else (None, None)
        val = _num_or_none(s["value"] if s is not None else cal_theta.get(name, p.get("value")))
        row = {"name": name, "label": R.labels.parameter(name), "kind": kind, "value": val, "lo": lo, "hi": hi,
               "units": p.get("units") or "", "dist": d.get("dist") or "", "drawn": bool(d),
               "source": textwrap.shorten(str((s or {}).get("source") or d.get("source") or p.get("source") or ""), 90,
                                          placeholder="…")}
        if s is not None:      # the shown range spans the card's range, the draw range, the spec and card values
            card = _num_or_none(s.get("card_value"))
            cr = s.get("card_range") or [None, None]
            clo, chi = _num_or_none(cr[0]), _num_or_none(cr[1])
            dlo, dhi = (lo, hi) if d.get("range") else (None, None)
            ends = [x for x in (clo, chi, dlo, dhi, val, card) if x is not None]
            row.update(lo=min(ends) if ends else None, hi=max(ends) if ends else None, card_value=card,
                       card_lo=clo, card_hi=chi, **({"draw_lo": dlo, "draw_hi": dhi} if dlo is not None else {}))
        rows.append(row)
    ranged = [r for r in rows if r["lo"] is not None and r["hi"] is not None and r["hi"] > r["lo"] and
              r["value"] is not None]
    if not ranged:
        raise Missing("no engine parameter declares a range")
    kinds = ["spec value", "fitted", "prior", "calibrated", "fixed", "scenario"]
    present = [k for k in kinds if any(r["kind"] == k for r in ranged)] + \
        sorted({r["kind"] for r in ranged} - set(kinds))
    col = {k: (t["cat"][n] if n < FS.MAX_SCATTER_CATEGORIES else t["ink2"]) for n, k in enumerate(present)}
    ranged.sort(key=lambda r: (present.index(r["kind"]), r["name"]))
    fig = _fig(t, 7.8, 0.32 * len(ranged) + 1.5)
    h = fig.get_figheight()
    ax = fig.add_axes([0.42, 0.75 / h, 0.5, _top(fig, 0.6) - 0.75 / h])
    FS.style(ax, t, grid="x")
    edge = 0
    markers = {"fitted": "o", "prior": "D", "calibrated": "s", "spec value": "*"}
    for y, r in enumerate(ranged[::-1]):
        pos = (r["value"] - r["lo"]) / (r["hi"] - r["lo"])
        edge += pos <= 0.02 or pos >= 0.98
        ax.plot([0, 1], [y, y], color=t["neutral"], lw=3, solid_capstyle="round", zorder=1)
        if r["kind"] == "spec value" and r.get("card_lo") is not None and r.get("card_hi") is not None:
            ax.plot([(r["card_lo"] - r["lo"]) / (r["hi"] - r["lo"]), (r["card_hi"] - r["lo"]) / (r["hi"] - r["lo"])],
                    [y, y], color=t["ink2"], lw=1.2, solid_capstyle="butt", zorder=2)        # the card's own range
        if r["kind"] == "spec value" and r.get("draw_lo") is not None and r.get("draw_hi") is not None:
            ax.plot([(r["draw_lo"] - r["lo"]) / (r["hi"] - r["lo"]), (r["draw_hi"] - r["lo"]) / (r["hi"] - r["lo"])],
                    [y, y], color=col[r["kind"]], lw=3, alpha=0.45, solid_capstyle="butt", zorder=2)   # its draw range
        if r["kind"] == "spec value" and r.get("card_value") is not None:
            ax.scatter([(r["card_value"] - r["lo"]) / (r["hi"] - r["lo"])], [y], s=34, marker="o", facecolors="none",
                       edgecolors=col[r["kind"]], linewidths=1.2, zorder=3)                 # the card value replaced
        ax.scatter([pos], [y], s=60 if r["kind"] == "spec value" else 36, marker=markers.get(r["kind"], "o"),
                   color=col[r["kind"]], edgecolors=t["surface"], linewidths=1, zorder=4)
    ax.set_yticks(range(len(ranged)))
    ax.set_yticklabels([f"{r['label']}  {FS.fmt(r['value'])} {r['units']}".rstrip()
                        + (f"  spec value (card {FS.fmt(r['card_value'])})" if r["kind"] == "spec value" else "")
                        + f"  ({FS.fmt(r['lo'])}–{FS.fmt(r['hi'])})" for r in ranged[::-1]], fontsize=7)
    ax.set_xlim(-0.05, 1.05)
    ax.set_xticks([0, 0.5, 1])
    ax.set_xticklabels(["low end", "middle", "high end"], fontsize=7)
    from matplotlib.lines import Line2D
    hand = [Line2D([0], [0], marker=markers.get(k, "o"), ls="", color=col[k], label=k) for k in present]
    if "spec value" in present:
        hand.append(Line2D([0], [0], marker="o", ls="", markerfacecolor="none", color=col["spec value"],
                           label="card value"))
    fig.legend(handles=hand, loc="lower left", bbox_to_anchor=(0.42, 0.0), ncol=len(hand), fontsize=7.5)
    cnt = {k: sum(r["kind"] == k for r in ranged) for k in present}
    title = (f"{len(ranged)} of {len(rows)} parameters have ranges (" + ", ".join(f"{v} {k}" for k, v in cnt.items())
             + f"); {edge} at a range edge")
    cap = (f"Each parameter's value within its range (fitted: engine fit; prior: drawn from the spec's prior; "
           f"calibrated: the run's calibration"
           + ("; spec value: set by the signed spec, with the engine card value it replaces as an open circle, the "
              "card's own range as a thin line and, when it is drawn, its own uncertainty range as a coloured band"
              if "spec value" in present else "")
           + f"). {len(rows) - len(ranged)} parameters without a range are fixed "
           f"values (table view lists all with their sources).")
    return fig, title, cap, rows, "parameters: priors, fitted and calibrated values with their ranges"


def fig_design_coverage(R, t):
    import numpy as np
    dp = os.path.join(R.dir, "analysis", "batch", "design.json")
    if not os.path.exists(dp):
        raise Missing("needs analysis/batch/design.json (the emulator path's design)")
    R.use("analysis/batch/design.json")
    design = json.load(open(dp))
    pts = design.get("points") or []
    if not pts:
        raise Missing("the design has no points")
    cal = R.opt("calibration") or {}
    uz = {i: (v or {}).get("z") for i, v in (cal.get("units") or {}).items()}
    from toolkit.analysis import features as FT        # F6 S2-4: columns or encoded engine unit attributes
    from toolkit.spec.schema import Spec
    feats = [FT.name(f) for f in FT.declared(R.spec)]
    fspec = Spec(R.spec, "")

    def fval(u, k):
        try:
            return _num_or_none(FT.vector(fspec, R.by_id[u])[k]) if u in R.by_id else None
        except (ValueError, TypeError, KeyError):
            return None
    names = sorted({k for p in pts for k in (p.get("theta") or {})})
    panels = [("z", "calibrated attribute (design scale)")] + [("f", f) for f in feats] + [("p", n) for n in names]
    ncol = 3
    nrow = math.ceil(len(panels) / ncol)
    fig = _fig(t, 8.0, 1.05 * nrow + 1.2)
    gs = fig.add_gridspec(nrow, ncol, left=0.08, right=0.99, top=_top(fig, 0.7), bottom=0.13, hspace=0.9, wspace=0.12)
    rows = []
    dunits = [str(p.get("unit_id")) for p in pts]
    hold = [bool(p.get("holdout")) for p in pts]
    for n, (kind, name) in enumerate(panels):
        ax = fig.add_subplot(gs[n // ncol, n % ncol])
        FS.style(ax, t, grid="x")
        if kind == "z":
            dv = [p.get("z") for p in pts]
            uv = [v for v in uz.values() if v is not None]
            label_u = "units (fitted)"
        elif kind == "f":
            dv = [fval(u, feats.index(name)) for u in dunits]
            uv = [fval(i, feats.index(name)) for i in R.ids]
            label_u = "units"
        else:
            dv = [(p.get("theta") or {}).get(name) for p in pts]
            uv = []
            label_u = ""
        if uv:
            ax.scatter([v for v in uv if v is not None], [1] * len([v for v in uv if v is not None]), s=8,
                       color=t["neutral"], zorder=2)
        ax.scatter([v for v, h in zip(dv, hold) if v is not None and not h], [0] * sum(1 for v, h in zip(dv, hold)
                                                                                     if v is not None and not h),
                   s=6, color=t["cat"][0], alpha=0.7, linewidths=0, zorder=3)
        ax.scatter([v for v, h in zip(dv, hold) if v is not None and h], [0] * sum(1 for v, h in zip(dv, hold)
                                                                                 if v is not None and h),
                   s=16, facecolors="none", edgecolors=t["cat"][1], linewidths=1, zorder=3)
        ax.set_yticks([0, 1] if uv else [0])
        ax.set_yticklabels((["design", label_u] if uv else ["design"]) if n % ncol == 0 else ([""] * (2 if uv else 1)),
                           fontsize=7)
        ax.set_ylim(-0.6, 1.6)
        _x_format(ax, [v for v in dv + uv if v is not None])
        ax.tick_params(labelsize=6.5)
        ax.set_title(_clip(name, 34), fontsize=8, loc="left", color=t["ink"])
        dv_ok = [v for v in dv if v is not None]
        uv_ok = [v for v in uv if v is not None]
        out = [v for v in uv_ok if dv_ok and not (min(dv_ok) <= v <= max(dv_ok))]
        rows.append({"dimension": name, "design_min": min(dv_ok) if dv_ok else None,
                     "design_max": max(dv_ok) if dv_ok else None, "units_outside_design_range": len(out),
                     "units": len(uv_ok)})
    from matplotlib.lines import Line2D
    fig.legend(handles=[Line2D([0], [0], marker="o", ls="", color=t["cat"][0], label="design point"),
                        Line2D([0], [0], marker="o", ls="", markerfacecolor="none", markeredgecolor=t["cat"][1],
                               label="held out"),
                        Line2D([0], [0], marker="o", ls="", color=t["neutral"], label="units")],
               loc="lower left", bbox_to_anchor=(0.08, 0.0), ncol=3, fontsize=7.5)
    n_out = sum(r["units_outside_design_range"] for r in rows)
    title = f"Design covers the units: {n_out} unit values fall outside the design range across {len(rows)} dimensions"
    cap = (f"{len(pts)} design points ({sum(hold)} held out) against the units, per emulator input: the calibrated "
           f"attribute, the unit features and the drawn parameters.")
    return fig, title, cap, rows, "design and emulator coverage"


def fig_burn_in(R, t):
    tr = R.opt("trajectories") or {}
    if tr.get("burn_in"):
        raise Missing("burn-in series present but no renderer yet")
    raise Missing("needs a series over the burn-in: run_series (engine hooks contract figures-hooks/1) starts at "
                  "horizon.start, after the burn-in, and the run dir holds no equilibration evidence")


def _monthly_profile_attribute(R):
    for a in _bound_attributes(R):
        if a["kind"] == "columns" and len(a["columns"]) == 12 and not a.get("keys"):
            return a
    return None


def _trajectories_current(R):
    tr = R.opt("trajectories")
    if not tr or tr.get("status") != "ok":
        raise Missing("needs trajectory runs (python -m toolkit.analysis.trajectories run <run_dir>)"
                      + (f": {tr.get('reason')}" if tr and tr.get("reason") else ""))
    doc = R.doc("trajectories") or {}
    from toolkit.analysis.artifacts import sha256
    stale = [rel for rel, h in (doc.get("inputs") or {}).items() if sha256(os.path.join(R.dir, rel)) != h]
    if stale:
        raise Missing(f"the trajectories are stale: {', '.join(stale)} changed after they were computed; rerun "
                      "python -m toolkit.analysis.trajectories run <run_dir>")
    run_eng = (R.doc("point") or {}).get("engine")
    if run_eng and tr.get("analysis_engine") != run_eng:
        raise Missing(f"the trajectories are stale: they were computed against the analysis of engine "
                      f"{(tr.get('analysis_engine') or {}).get('name')} (card "
                      f"{str((tr.get('analysis_engine') or {}).get('card_sha256', ''))[:12]}), this run's is "
                      f"{run_eng.get('name')} (card {str(run_eng.get('card_sha256', ''))[:12]})")
    te = tr.get("engine") or {}
    from toolkit.analysis.trajectories import analysis_identity
    be, where = analysis_identity(R.dir)
    if be is None:
        raise Missing("the trajectories' engine identity cannot be verified: the run records no analysis engine "
                      "identity (analysis/point.yaml engine_identity) and has no batch rows")
    diff = [k for k in ("name", "version", "code_sha256", "params_sha256", "config_sha256") if te.get(k) != be.get(k)]
    if diff:
        raise Missing(f"the trajectories are stale: their engine identity differs from the analysis's ({where}) in "
                      f"{', '.join(d.replace('_sha256', '') for d in diff)} (code {str(te.get('code_sha256', ''))[:12]} "
                      f"vs {str(be.get('code_sha256', ''))[:12]})")
    return tr


def trajectory_checks(R, tr) -> list[dict]:
    """The harness checks paired with the trajectory figure (a later dynamics-review gate reads them)."""
    import numpy as np
    out = []
    d0, d1 = tr["delivery"]
    ser = tr["series"]
    panels = {"total": ser["total"], **(ser.get("regions") or {})}
    worst = 0.0
    for p, s in panels.items():
        for m in tr["metrics"]:
            c, pl = np.asarray(s["arms"]["comparator"][m]), np.asarray(s["arms"]["plan"][m])
            pre = np.asarray(s["t"]) < d0 - 1e-9
            if pre.any():
                scale = max(float(np.max(np.abs(c[pre]))), 1e-12)
                worst = max(worst, float(np.max(np.abs(c[pre] - pl[pre]))) / scale)
    out.append({"check": "plan_equals_comparator_before_delivery", "value": worst,
                "status": "pass" if worst <= 1e-9 else "flag", "detail": "largest relative difference before delivery"})
    cm = tr.get("calibration_metric")
    win = (R.spec.get("calibration") or {}).get("window")
    if cm in tr["metrics"] and win:
        flags, n = [], 0
        for p, s in panels.items():
            tg = s.get("target") or {}
            if tg.get("value") is None:
                continue
            v = _window_mean(s["t"], s["arms"]["comparator"][cm], float(win[0]), float(win[1]),
                             end=float(tr["window"][1]))
            if v != v:              # NaN: no step overlaps the calibration window
                continue
            n += 1
            if not tg["lo"] <= v <= tg["hi"]:
                flags.append(p)
        out.append({"check": "pre_intervention_vs_target", "value": len(flags), "panels": n,
                    "status": "pass" if not flags else "flag",
                    "detail": f"modelled comparator over the calibration window outside the target interval in "
                              f"{len(flags)} of {n} panels" + (f": {', '.join(flags[:5])}" if flags else "")})
    w1 = tr["window"][1]
    if d1 < w1 - 1e-9:
        s = ser["total"]
        tt = np.asarray(s["t"])
        i0, i1 = int(np.searchsorted(tt, d1) - 1), int(np.searchsorted(tt, d1))
        if 0 <= i0 < i1 < len(tt):
            jumps = {m: float((s["arms"]["plan"][m][i1] - s["arms"]["plan"][m][i0])
                              / max(abs(s["arms"]["plan"][m][i0]), 1e-12)) for m in tr["metrics"]}
            out.append({"check": "end_of_delivery_step", "value": jumps, "status": "info",
                        "detail": "relative step in the plan's series across the end of delivery (month before vs "
                                  "after)"})
    return out


def fig_seasonality(R, t):
    import numpy as np
    tr = _trajectories_current(R)
    a = _monthly_profile_attribute(R)
    if a is None:
        raise Missing("no engine attribute is a monthly profile (12 units-table columns) to check the modelled "
                      "season against")
    m = next((k for k in tr["metrics"] if (tr["metric_info"].get(k) or {}).get("aggregate") == "rate"),
             tr["metrics"][0])
    ser = tr["series"]
    panels = ["total"] + sorted(ser.get("regions") or {})
    ncol = 4
    nrow = math.ceil(len(panels) / ncol)
    fig = _fig(t, 8.0, 1.5 * nrow + 1.0)
    gs = fig.add_gridspec(nrow, ncol, left=0.06, right=0.99, top=_top(fig, 0.75), bottom=0.1, hspace=0.8, wspace=0.25)
    rows, shifts = [], []
    d0 = tr["delivery"][0]
    for n, p in enumerate(panels):
        s = ser["total"] if p == "total" else ser["regions"][p]
        ids = s.get("units") or []
        prof = np.nanmean([[_num_or_none(R.by_id[i].get(c)) or np.nan for c in a["columns"]] for i in ids], axis=0)
        tt = np.asarray(s["t"])
        v = np.asarray(s["arms"]["comparator"][m])
        sel = tt < d0 - 1e-9 if (tt < d0 - 1e-9).sum() >= 12 else np.ones_like(tt, bool)
        mon = np.array([int(round((x % 1) * 12)) % 12 for x in tt[sel]])
        mod = np.array([np.mean(v[sel][mon == k]) if (mon == k).any() else np.nan for k in range(12)])
        prof_n, mod_n = prof / np.nanmean(prof), mod / np.nanmean(mod)
        ax = fig.add_subplot(gs[n // ncol, n % ncol])
        FS.style(ax, t, grid="y")
        ax.plot(range(1, 13), prof_n, color=t["muted"], lw=1.4)
        ax.plot(range(1, 13), mod_n, color=t["cat"][0], lw=1.6)
        ax.set_xticks([1, 4, 7, 10])
        ax.tick_params(labelsize=6.5)
        FS.set_axis_format(ax, "y")
        pk_in, pk_mod = int(np.nanargmax(prof_n)) + 1, int(np.nanargmax(mod_n)) + 1
        lag = (pk_mod - pk_in) % 12
        shifts.append(lag)
        ax.set_title(f"{'Sample' if p == 'total' else p}: lag {lag} mo", fontsize=7.5, loc="left", color=t["ink"])
        rows.append({"panel": p, "input_peak_month": pk_in, "model_peak_month": pk_mod, "lag_months": lag,
                     **{f"input_m{k + 1:02d}": prof_n[k] for k in range(12)},
                     **{f"model_m{k + 1:02d}": mod_n[k] for k in range(12)}})
    from matplotlib.lines import Line2D
    fig.legend(handles=[Line2D([0], [0], color=t["muted"], lw=1.4, label=f"input profile ({a['attribute']})"),
                        Line2D([0], [0], color=t["cat"][0], lw=1.6,
                               label=f"modelled {tr['metric_info'].get(m, {}).get('label', m)}, comparator")],
               loc="lower left", bbox_to_anchor=(0.06, 0.0), ncol=2, fontsize=7.5)
    med = sorted(shifts)[len(shifts) // 2]
    title = f"Modelled seasonal peak lags the input profile by a median of {med} months"
    cap = ("Input monthly profile and the modelled comparator series by calendar month, each scaled to its mean, in "
           "the purposive trajectory sample (before delivery where a full year is available).")
    return fig, title, cap, rows, "seasonality check (diagnostic)"


def fig_stochastic_noise(R, t):
    import numpy as np
    tr = _trajectories_current(R)
    se = tr.get("seed_effects") or {}
    if not se:
        raise Missing("the trajectory step recorded no per-seed effects (rerun the trajectory step)")
    m = next((k for k in tr["metrics"] if (tr["metric_info"].get(k) or {}).get("aggregate") == "rate"),
             tr["metrics"][0])
    units = sorted(se, key=lambda i: np.mean(se[i][m]))
    fig = _fig(t, 7.6, 0.22 * len(units) + 1.4)
    h = fig.get_figheight()
    ax = fig.add_axes([0.2, 0.6 / h, 0.75, _top(fig, 0.55) - 0.6 / h])
    FS.style(ax, t, grid="x")
    rows, rel = [], []
    for y, i in enumerate(units):
        v = np.asarray(se[i][m], float)
        ax.scatter(v, [y] * len(v), s=12, color=t["cat"][0], alpha=0.8, zorder=3)
        ax.plot([v.mean()] * 2, [y - 0.3, y + 0.3], color=t["ink"], lw=1.4, zorder=4)
        if len(v) > 1 and abs(v.mean()) > 0:
            rel.append(float(np.std(v, ddof=1) / abs(v.mean())))
        rows.append({"unit": i, "region": R.region(i) if i in R.by_id else "", "mean": float(v.mean()),
                     "sd": float(np.std(v, ddof=1)) if len(v) > 1 else None, **{f"seed_{k}": x for k, x in enumerate(v)}})
    ax.set_yticks(range(len(units)))
    ax.set_yticklabels([f"{R.region(i) if i in R.by_id else ''} {i}" for i in units], fontsize=6.5)
    FS.set_axis_format(ax, "x")
    lab = tr["metric_info"].get(m, {}).get("label", m)
    agg = (tr["metric_info"].get(m) or {}).get("aggregate")
    unit_txt = ("averted per person-year (mean rate over the outcome window)" if agg == "rate" else
                "comparator minus plan (mean over the outcome window)")
    ax.set_xlabel(f"{lab} {unit_txt}, by seed (bar: mean)", fontsize=8)
    med = sorted(rel)[len(rel) // 2] if rel else None
    title = (f"Seed-to-seed spread is {FS.fmt(med, 'percent')} of the mean effect (median over {len(rel)} sampled units)"
             if med is not None else "Seed-to-seed spread of the effect in the sampled units")
    cap = (f"Comparator minus plan, {lab}" + (" as a mean rate per person-year" if agg == "rate" else
                                                " as a mean level") + ", over the outcome window for each seed of "
           f"the trajectory step "
           f"({tr.get('seeds')} seeds) in the purposive sample: what one simulation's Monte Carlo noise looks like.")
    return fig, title, cap, rows, "stochastic noise (diagnostic)"


def fig_decision_tests(R, t):
    dt = R.art("decision_tests")
    tests = dt.get("tests") or []
    if not tests:
        raise Missing("the run declares no decision tests")
    fig = _fig(t, 7.8, 0.36 * len(tests) + 1.4)
    h = fig.get_figheight()
    ax = fig.add_axes([0.36, 0.7 / h, 0.42, _top(fig, 0.6) - 0.7 / h])
    FS.style(ax, t, grid="x")
    rows, k = [], 0
    mx = max([float(x.get("share_pct") or 0) for x in tests] + [float(x.get("threshold_pct") or 0) for x in tests] + [1])
    for y, x in enumerate(tests[::-1]):
        sh, th, v = x.get("share_pct"), x.get("threshold_pct"), x.get("verdict")
        if v == "NOT_RUN" or sh is None:
            ax.text(0, y, " not run", va="center", fontsize=7.5, color=t["ink2"])
        else:
            ax.barh(y, float(sh) / 100, height=0.5, color=t["cat"][0] if v == "CHANGES_PLAN" else t["neutral"])
            if float(sh) == 0:
                ax.text(0, y, " no unit changes", va="center", fontsize=7.5, color=t["ink2"])
        if th is not None:
            ax.plot([float(th) / 100] * 2, [y - 0.35, y + 0.35], color=t["ink"], lw=1.2)
        if v == "CHANGES_PLAN":
            k += 1
            on = [c for c in x.get("triggered_by") or [] if c != "share"]      # F6 S1-5: say when not on the share
            ax.text(1.02, y, "changes the plan" + (f" ({', '.join(on)})" if on else ""),
                    transform=ax.get_yaxis_transform(), va="center", fontsize=7.5, color=t["ink"])
        rows.append({"test": x.get("test_id"), "verdict": v, "share_pct": sh, "threshold_pct": th,
                     "regret_pct": x.get("regret_pct"), "dollars_moved_pct": x.get("dollars_moved_pct"),
                     "population_changed": x.get("population_changed"),
                     "triggered_by": ";".join(x.get("triggered_by") or []), "statement": x.get("statement")})
    ax.set_yticks(range(len(tests)))
    texts = {str(d.get("id")): str(d.get("text") or "") for d in
             ((R.spec.get("analysis") or {}).get("decision_tests") or []) if isinstance(d, dict)}

    def name(x):
        tid = str(x.get("test_id"))
        if tid.startswith("prior_range_"):
            return f"prior range: {R.labels.parameter(tid[len('prior_range_'):])}"
        return f"{tid}: {_clip(texts[tid], 44)}" if texts.get(tid) else tid
    ax.set_yticklabels([name(x) for x in tests[::-1]], fontsize=7.5)
    ax.set_xlim(0, mx / 100 * 1.15)
    FS.set_axis_format(ax, "x", "percent")
    ax.set_xlabel(f"share of {R.labels.unit_title()} whose package changes (tick: the test's threshold)", fontsize=8)
    n_run = sum(1 for x in tests if x.get("verdict") in ("CHANGES_PLAN", "NO_CHANGE"))
    title = f"{k} of {n_run} decision tests change the plan" + (
        f"; {len(tests) - n_run} not run" if len(tests) > n_run else "")
    cap = ("Each decision test re-solves the plan under its alternative and counts the units that change package; "
           "filled bars change the plan, on the share or (named at right) on regret or dollars moved between "
           "components; the table gives all three.")
    return fig, title, cap, rows, "decision tests: does the plan change?"


def fig_burden_validation(R, t):
    """F6 S2-5: each external reference against the model, as the ratio model / reference value (log axis): the grey
    bar is the reference interval, the dot and line the model value and its interval, the ticks a ratio tolerance."""
    bv = R.art("burden_validation")
    refs = bv.get("references") or []
    if not refs:
        raise Missing("analysis/burden_validation.yaml has no references")
    from matplotlib.ticker import NullFormatter
    fig = _fig(t, 7.8, 0.36 * len(refs) + 1.5)
    h = fig.get_figheight()
    ax = fig.add_axes([0.34, 0.75 / h, 0.5, _top(fig, 0.6) - 0.75 / h])
    FS.style(ax, t, grid="x")
    rows, xs, rats = [], [1.0], []
    names = (("point", "model"), ("low", "model low"), ("high", "model high"))
    for r in refs[::-1]:        # ratios first: a zero endpoint (ratio 0) is drawn at the axis floor, never dropped
        v, m = float(r["value"]), r.get("model") or {}
        rat = (lambda x: None if x is None or v <= 0 else float(x) / v)  # noqa: E731
        e = {k: rat(m.get(k)) for k, _ in names}
        e.update(rl=rat(r["lower"]), rh=rat(r["upper"]))
        rats.append(e)
        xs += [x for x in list(e.values()) + list((r.get("tolerance") or {}).get("ratio_band") or ()) if x]
    floor = min(xs) / 3.0
    for y, (r, e) in enumerate(zip(refs[::-1], rats)):
        v, m = float(r["value"]), r.get("model") or {}
        at = lambda x: floor if x == 0 else x  # noqa: E731
        zero = [lab for k, lab in names if e[k] == 0] + [lab for k, lab in (("rl", "reference lower"),
                                                                          ("rh", "reference upper")) if e[k] == 0]
        if v <= 0:
            ax.text(floor, y, f"0 reference value; model {FS.fmt(m.get('point'))}", va="center", fontsize=7,
                    color=t["ink2"])
        if e["rl"] is not None and e["rh"] is not None:
            ax.barh(y, at(e["rh"]) - at(e["rl"]), left=at(e["rl"]), height=0.5, color=t["neutral"])
        if e["point"] is not None:
            ax.plot([at(e["low"] if e["low"] is not None else e["point"]),
                     at(e["high"] if e["high"] is not None else e["point"])], [y, y], color=t["ink"], lw=1.2)
            ax.plot([at(e["point"])], [y], "<" if e["point"] == 0 else "o", ms=5,
                    color=t["cat"][1] if r["status"] == "outside" else t["cat"][0])
        if zero:
            ax.text(floor, y + 0.28, "0 (" + ", ".join(zero) + ": at the axis floor)", fontsize=6.5, color=t["ink2"])
        b = (r.get("tolerance") or {}).get("ratio_band")
        for x in b or []:
            ax.plot([x, x], [y - 0.3, y + 0.3], color=t["ink2"], lw=1)
        ax.text(1.02, y, r["status"] + (" (report only)" if r.get("role") == "report_only" else ""),
                transform=ax.get_yaxis_transform(), va="center", fontsize=7.5, color=t["ink"])
        rows.append({"reference": r["id"], "group": r["group"], "age_band": r.get("age_band") or "all",
                     "outcome": r["outcome"], "year": r["year"], "kind": r["kind"], "model": m.get("point"),
                     "model_low": m.get("low"), "model_high": m.get("high"), "value": v, "lower": r["lower"],
                     "upper": r["upper"], "ratio": r.get("ratio"), "status": r["status"], "source": r["source"],
                     "shown_as": ("; ".join(f"{z} 0 at the axis floor" for z in zero)
                                  + ("; reference value 0: no ratio" if v <= 0 else "")) or None})
    ax.axvline(1.0, color=t["ink2"], lw=0.8)
    ax.set_xscale("log")
    ax.set_xlim(floor / 1.5, max(xs) * 1.5)
    FS.set_axis_format(ax, "x", "number")
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_yticks(range(len(refs)))
    ax.set_yticklabels([_clip(f"{r['id']}: {r['outcome']}, {r['group']}" + (f", {r['age_band']}" if r.get("age_band")
                                                                          else ""), 40) for r in refs[::-1]], fontsize=7.5)
    ax.set_xlabel("model / reference value (log scale; 1 = equal)", fontsize=8)
    sm = bv.get("summary") or {}
    w0, w1 = bv.get("window") or ["?", "?"]
    title = (f"Burden against external estimates: {sm.get('within', 0)} within, {sm.get('outside', 0)} outside"
             + (f", {sm['information']} reported (information)" if sm.get("information") else ""))
    cap = (f"The {bv.get('arm')} arm's annual mean over {w0}-{w1} divided by each reference value; grey bar: the "
           "reference interval; line: the model interval (draws, or the point value for an age band); ticks: the "
           "ratio tolerance; zero endpoints sit at the axis floor, labelled.")
    return fig, title, cap, rows, "absolute burden against external estimates"


def fig_comparison(R, t):
    raise Missing("drawn across runs: python -m toolkit.analysis.figures compare <run_dir> <run_dir> ... --out <dir>")


def contact_sheets(res: dict, dest: str, run_dir: str, harness: bool) -> dict:
    """One overview PNG per tier: a grid of the tier's figures with their titles."""
    from PIL import Image, ImageDraw
    out = {}
    for tier in ("data_model", "simulation", "decision"):
        ents = [f for f in res["figures"] if f.get("tier") == tier]
        if not ents:
            continue
        thumbs = []
        for f in ents:
            p = f["path"] if os.path.isabs(f["path"]) else os.path.join(run_dir, f["path"])
            im = Image.open(p).convert("RGB")
            im.thumbnail((620, 520))
            thumbs.append(im)
        ncol = 3 if len(thumbs) > 2 else len(thumbs)
        cw, ch = 640, max(im.height for im in thumbs) + 20
        nrow = math.ceil(len(thumbs) / ncol)
        sheet = Image.new("RGB", (cw * ncol, ch * nrow + 40), FS.THEMES["light"]["surface"])
        dr = ImageDraw.Draw(sheet)
        dr.text((10, 10), f"{tier.replace('_', ' and ').replace('data and model', 'data and model')}: "
                          f"{len(thumbs)} figures", fill=FS.THEMES["light"]["ink"])
        for n, im in enumerate(thumbs):
            sheet.paste(im, ((n % ncol) * cw + 10, (n // ncol) * ch + 40))
        path = os.path.join(dest, f"overview_{tier}.png")
        import io
        buf = io.BytesIO()
        sheet.save(buf, format="PNG", dpi=(FS.DPI, FS.DPI))
        _publish(path, buf.getvalue(), run_dir if harness else dest)
        out[tier] = os.path.relpath(path, run_dir) if harness else path
    return out


def load_presentation(run_dir: str, extra=None, spec: dict | None = None, engine_art: dict | None = None) -> dict:
    """The unsigned presentation files (owner, 2026-11-02): presentation.yaml (or labels.yaml) in the run dir, then
    `extra` (a path given with --labels, or a labels mapping), each overriding the one before id by id. A file holds
    `labels:` (display names) and/or `boundaries:` ({path, feature_id, crosswalk: {path, unit_id, feature_id},
    credit}). Malformed files and ids the spec does not have fail closed (ValueError naming the file). Returns
    {labels, boundaries, files: [{path, sha256}]}; labels never change a number, so the files are not in the spec."""
    import yaml
    from toolkit.analysis.artifacts import sha256
    from toolkit.spec import schema
    keys = set(schema.PRESENTATION_LABELS + schema.PRESENTATION_TITLES)
    eng = engine_art or {}
    pnames = [p.get("name") for p in eng.get("parameters") or [] if isinstance(p, dict)]
    found = [n for n in ("presentation.yaml", "labels.yaml") if os.path.exists(os.path.join(run_dir, n))]
    if len(found) > 1:
        raise ValueError(f"{run_dir}: both presentation.yaml and labels.yaml; keep one presentation file")
    srcs = [(os.path.join(run_dir, n), n) for n in found]
    if isinstance(extra, str):
        srcs.append((os.path.abspath(os.path.expanduser(extra)), os.path.abspath(os.path.expanduser(extra))))
    labels, bnd, files = {}, None, []
    for path, shown in srcs:
        try:
            doc = yaml.safe_load(open(path, encoding="utf-8"))
        except (OSError, yaml.YAMLError) as e:
            raise ValueError(f"{shown}: unreadable presentation file: {e}") from e
        doc = {} if doc is None else doc
        if not isinstance(doc, dict):
            raise ValueError(f"{shown}: a mapping with labels and/or boundaries")
        if doc and set(doc) <= keys:                      # a bare labels mapping
            doc = {"labels": doc}
        unknown = sorted(set(doc) - {"labels", "boundaries"})
        if unknown:
            raise ValueError(f"{shown}: unknown keys {unknown} (known: labels, boundaries)")
        lab = doc.get("labels") if doc.get("labels") is not None else {}
        probs = schema.labels_problems(spec or {}, lab, pnames, eng.get("card"))
        if probs:
            raise ValueError(f"{shown}: {'; '.join(probs)}")
        for k, v in lab.items():
            if isinstance(v, dict):
                labels.setdefault(k, {}).update(v)
            else:
                labels[k] = v
        if doc.get("boundaries") is not None:
            bnd = _boundaries_config(doc["boundaries"], os.path.dirname(path), shown)
        files.append({"path": shown, "sha256": sha256(path), "kind": "presentation"})
    if isinstance(extra, dict):
        for k, v in extra.items():
            if isinstance(v, dict):
                labels.setdefault(k, {}).update(v)
            else:
                labels[k] = v
    return {"labels": labels, "boundaries": bnd, "files": files}


def _boundaries_config(b, base: str, shown: str) -> dict:
    """The presentation file's boundaries block: toolkit/spec/geometry.py's parser, the one for figures and the
    input geometry check (keys path, feature_id, crosswalk {path, unit_id, feature_id}, credit; `crosswalk.union` is
    refused: unions are not supported)."""
    from toolkit.spec import geometry as GEO
    return GEO.boundaries_config(b, base, shown)


def _record_path(p: str, run_dir: str | None) -> str:
    """A dependency's path for provenance: relative to the run when it lies inside it (so a moved run checks
    clean), absolute otherwise."""
    if run_dir:
        rp, rd = os.path.realpath(p), os.path.realpath(run_dir)
        if os.path.commonpath([rp, rd]) == rd:
            return os.path.relpath(rp, rd)
    return os.path.abspath(p)


def _part_rings(part) -> list:
    """One polygon part ([outer ring, hole, ...], open rings of (lon, lat)) as closed numpy rings, the outer ring
    counter-clockwise and each hole clockwise, so a filled path leaves the holes empty under either fill rule."""
    import numpy as np
    out = []
    for k, ring in enumerate(part):
        r = np.asarray(ring + [ring[0]], float)
        signed = float(np.sum(r[:-1, 0] * r[1:, 1] - r[1:, 0] * r[:-1, 1]))
        if (signed > 0) != (k == 0):
            r = r[::-1]
        out.append(r)
    return out


def load_boundaries(cfg: dict, unit_ids: list[str], region_of, run_dir: str | None = None) -> dict:
    """Polygons per unit, read with toolkit/spec/geometry.py (the one loader: EPSG:4326 / CRS84 only, Polygon and
    MultiPolygon with holes, unique feature ids, degenerate rings refused) and matched to the units through the
    crosswalk or directly by the feature property (geometry.resolve_targets: a unit mapped to more than one feature,
    and a feature mapped to two units, are refused; unions are not supported). Every refusal raises ValueError naming the affected
    ids. A feature with no polygon leaves its unit unmatched. Returns {units: {id: [part]}, context: [part],
    unmatched, outline, features, context_features, files: [{path, sha256, kind}]}, where a part is a list of
    closed rings (outer first, then holes) for a compound path."""
    from toolkit.analysis.artifacts import sha256
    from toolkit.spec import geometry as GEO
    import numpy as np
    feats = GEO.read_features(cfg)
    files = [{"path": _record_path(cfg["path"], run_dir), "sha256": sha256(cfg["path"]), "kind": "boundaries"}]
    xw = None
    if cfg.get("crosswalk"):
        c = cfg["crosswalk"]
        xw = GEO.read_crosswalk(c)
        files.append({"path": _record_path(c["path"], run_dir), "sha256": sha256(c["path"]), "kind": "crosswalk"})
    targets = GEO.resolve_targets(xw, [str(i) for i in unit_ids],
                                  (cfg.get("crosswalk") or {}).get("shown") or cfg["shown"])
    units, unmatched, used = {}, [], set()
    for i in unit_ids:
        fl = targets.get(str(i), [])
        if fl and all(feats.get(f) for f in fl):
            units[i] = [_part_rings(p) for f in fl for p in feats[f]]
            used.update(fl)
        else:
            unmatched.append(i)
            used.update(f for f in fl if feats.get(f))
    context = [_part_rings(p) for fid, ps in feats.items() if fid not in used for p in ps]
    # region outlines: polygon edges (outer rings and holes) not shared with another unit of the same region
    seg_n = {}
    for i, parts in units.items():
        r = region_of(i)
        for part in parts:
            for ring in part:
                q = np.round(ring, 5)
                for a, b in zip(q[:-1], q[1:]):
                    key = (r, tuple(sorted([tuple(a), tuple(b)])))
                    seg_n[key] = seg_n.get(key, 0) + 1
    outline = [list(k[1]) for k, n in seg_n.items() if n == 1]
    return {"units": units, "context": context, "unmatched": unmatched, "outline": outline,
            "features": len(feats), "context_features": sum(1 for fid, ps in feats.items() if ps and fid not in used),
            "files": files}


def _map_extra(R, layout: str) -> dict:
    """What a unit-layout figure records: its layout and, on boundaries, the unmatched units, the credit and the
    context features (a note the renderer appends to the caption untruncated)."""
    if layout != "boundaries":
        return {"layout": layout}
    B, cfg = R.geo, R.pres["boundaries"]
    um = B["unmatched"]
    note = (f" Not on the map (no boundary): {', '.join(um[:12])}" + (f" and {len(um) - 12} more" if len(um) > 12
                                                                      else "") + "." if um else "")
    return {"layout": "boundaries", "unmatched": list(um), "credit": cfg.get("credit"),
            "context_features": B["context_features"], "caption_note": note}


def compare(run_dirs: list[str], out_dir: str, names: list[str] | None = None, labels_overlay: dict | None = None,
            theme: str = "light") -> dict:
    """The headline with its interval, and the component and package counts, side by side across runs of one project
    (same units, components and objective outcome; each run's deliverable kind must declare the comparison; anything
    else is refused). Packages are matched by their component sets; spec differences that bear on the headline are
    named in the caption. The output dir must lie outside every source run; the figure's provenance lists every
    run's sources, the presentation files and the tier."""
    if len(run_dirs) < 2:
        raise ValueError("compare needs at least two run dirs")
    if len(run_dirs) > FS.MAX_CATEGORIES:
        raise ValueError(f"compare takes at most {FS.MAX_CATEGORIES} runs")
    od = os.path.realpath(out_dir)
    for d in run_dirs:
        rd = os.path.realpath(d)
        if os.path.commonpath([od, rd]) == rd:
            raise ValueError(f"--out {out_dir} is inside the source run {d}; write the comparison elsewhere")
    t = FS.setup(theme)
    Rs = [RunData(d, labels_overlay) for d in run_dirs]
    for R in Rs:
        kind = deliverable_kind(R.spec)
        if not kind or "comparison" not in DECISION_SETS.get(kind, ()):
            raise ValueError(f"{R.dir}: deliverable kind {kind} declares no comparison figure (DECISION_SETS)")
    return _compare_draw(Rs, run_dirs, out_dir, names, t)


def fig_headline(R, t):
    pt, uq = R.art("point"), R.art("uncertainty")
    outs = [R.primary] + [o for o in (R.spec.get("outcomes_reported") or []) if o != R.primary]
    outs = [o for o in outs if o in (uq.get("fixed_plan") or {}) and o in pt["averted"]]
    if not outs:
        raise Missing("the uncertainty artifact has no fixed-plan interval")
    lvl = float(uq["fixed_plan"][outs[0]].get("level", 0.95))
    fig = _fig(t, 7.2, 0.6 * len(outs) + 1.15)
    h = fig.get_figheight()
    gs = fig.add_gridspec(len(outs), 1, left=0.2, right=0.78, top=_top(fig, 0.55), bottom=0.62 / h, hspace=1.2)
    rows = []
    for k, o in enumerate(outs):
        ax = fig.add_subplot(gs[k, 0])
        FS.style(ax, t, grid="x")
        q, p = uq["fixed_plan"][o], float(pt["averted"][o])
        ax.plot([q["ci_low"], q["ci_high"]], [0, 0], color=t["cat"][0], lw=2.4, solid_capstyle="round", zorder=2)
        ax.plot([q["median"]] * 2, [-0.32, 0.32], color=t["ink2"], lw=1.4, zorder=3)
        ax.scatter([p], [0], s=46, color=t["cat"][0], edgecolors=t["surface"], linewidths=1.5, zorder=4)
        span = q["ci_high"] - q["ci_low"]
        lo, hi = min(q["ci_low"], p), max(q["ci_high"], p)
        ax.set_xlim(lo - 0.6 * span, hi + 0.6 * span)
        ax.set_ylim(-1, 1)
        ax.set_yticks([0])
        ax.set_yticklabels([f"{R.labels.outcome(o)} averted"], fontsize=9, color=t["ink"])
        FS.set_axis_format(ax, "x")
        ax.locator_params(axis="x", nbins=5)
        ax.text(1.02, 0.5, f"{FS.fmt(p)}  ({FS.fmt(q['ci_low'])}–{FS.fmt(q['ci_high'])})", transform=ax.transAxes,
                va="center", fontsize=8.5, color=t["ink"])
        rows.append({"outcome": o, "label": R.labels.outcome(o), "point": p, "median": q["median"],
                     "ci_low": q["ci_low"], "ci_high": q["ci_high"], "level": lvl, "draws": uq.get("draws")})
    from matplotlib.lines import Line2D
    fig.legend(handles=[Line2D([0], [0], marker="o", ls="", color=t["cat"][0], label="point estimate (the plan)"),
                        Line2D([0], [0], marker="|", ls="", color=t["ink2"], markersize=9, label="median of draws"),
                        Line2D([0], [0], color=t["cat"][0], lw=2.4, label=f"{lvl:.0%} uncertainty interval")],
               loc="lower left", bbox_to_anchor=(0.2, 0.0), ncol=3, fontsize=7.5)
    o0 = rows[0]
    title = (f"{FS.fmt(o0['point'])} {o0['label']} averted by the plan ({lvl:.0%} UI {FS.fmt(o0['ci_low'])}–"
             f"{FS.fmt(o0['ci_high'])})")
    covers = ", ".join(str(c).replace("_", " ") for c in uq.get("covers") or [])
    excl = ", ".join(str((e or {}).get("kind", e)).replace("_", " ") for e in uq.get("excludes") or [])
    cap = (f"Point plan's outcomes averted against the comparator: point estimate, median and {lvl:.0%} interval over "
           f"{uq.get('draws')} draws of {covers or 'the declared sources'}" + (f"; not covered: {excl}." if excl else "."))
    return fig, title, cap, rows, "the headline outcomes and their uncertainty intervals"


def _alloc_colors(R, plan):
    present = [k for k in R.pk if k in set(plan.values())]
    return present


def fig_allocation(R, t):
    plan = R.plan()
    layout, how = _layout(R)
    order, ordered_by = R.unit_order()
    present = _alloc_colors(R, plan)
    U = R.labels.unit_title()
    N = len(R.ids)
    rows = [{"unit": i, "region": R.region(i), "package": plan[i], "package_label": R.labels.package(R.pk[plan[i]])}
            for i in order]
    n_none = sum(plan[i] == R.comparator for i in R.ids)
    coloured = [k for k in present if k != R.comparator]
    if len(coloured) <= FS.MAX_SCATTER_CATEGORIES:
        col = {k: t["cat"][n] for n, k in enumerate(coloured)}
        col[R.comparator] = t["neutral"]
        fig = _fig(t, 7.6, 0.3 * len(R.regions()) + 1.9 if layout == "strip" else 6.5)
        h = fig.get_figheight()
        ax = fig.add_axes([0.2, 0.62 / h, 0.78, _top(fig) - 0.62 / h])
        _unit_layout(R, ax, t, {i: col[plan[i]] for i in R.ids}, layout, order)
        cnt = {k: sum(plan[i] == k for i in R.ids) for k in present}
        fig.legend(handles=_legend_handles(t, [(f"{R.labels.package(R.pk[k])} ({cnt[k]})", col[k]) for k in present]),
                   loc="lower left", bbox_to_anchor=(0.2, 0.0), ncol=3, fontsize=7.5)
        top = max(cnt, key=cnt.get)
        title = f"Most common package: {R.labels.package(R.pk[top])}, in {cnt[top]} of {N} {U}"
        mode = "by package"
    else:
        comps = R.components
        ncol = 2 if len(comps) <= 4 else 3
        nrow = math.ceil(len(comps) / ncol)
        ph = 0.19 * len(R.regions()) + 0.45 if layout == "strip" else 2.8
        fig = _fig(t, 3.1 * ncol + 1.1, ph * nrow + 0.75)
        gs = fig.add_gridspec(nrow, ncol, left=0.02 if layout == "boundaries" else 0.12, right=0.995, top=_top(fig, 0.75), bottom=0.02,
                              hspace=0.22, wspace=0.04)
        cnt = {}
        for n, c in enumerate(comps):
            ax = fig.add_subplot(gs[n // ncol, n % ncol])
            has = {i: c in R.pk[plan[i]] for i in R.ids}
            cnt[c] = sum(has.values())
            _unit_layout(R, ax, t, {i: (t["cat"][0] if has[i] else t["neutral"]) for i in R.ids}, layout, order,
                         labels=(n % ncol == 0))
            ax.set_title(f"{R.labels.component(c)}: {cnt[c]} {U}", fontsize=8.5, color=t["ink"], loc="left", pad=3)
        top = max(cnt, key=cnt.get)
        title = (f"{R.labels.component(top)} reach {cnt[top]} of {N} {U}; {len(present)} packages in all"
                 + (f", {n_none} {U} get none" if n_none else ""))
        mode = "small multiples by component"
    defs = R.labels.legend_lines()
    cap = (f"Recommended package per unit ({how}; within a row, ordered by {ordered_by})"
           + (". Filled dot: the unit gets the component" if mode.startswith("small") else "")
           + (f". Ids: {'; '.join(defs)}" if defs else "") + ".")
    return fig, title, cap, rows, f"where each package goes ({mode})", _map_extra(R, layout)


def _binned(t, vals, edges, fmtk):
    ramp = t["ramp"]
    def color(v):
        for n in range(len(edges) - 1):
            if v < edges[n + 1] or n == len(edges) - 2:
                return ramp[min(n, len(ramp) - 1)]
        return ramp[-1]
    labels = [f"{FS.fmt(edges[n], fmtk)}–{FS.fmt(edges[n + 1], fmtk)}" for n in range(len(edges) - 1)]
    return color, labels


def fig_stability(R, t):
    plan = R.plan()
    cat = R.report().get("categorical_outputs") or {}
    share, comp_keep = {}, {c: {} for c in R.components}
    for i in R.ids:
        e = cat.get(f"package:{i}")
        if not e or not e.get("n"):
            raise Missing(f"uncertainty_report.yaml has no package counts for unit {i}")
        counts, n = e.get("counts") or {}, float(e["n"])
        share[i] = float(counts.get(plan[i], 0)) / n
        for c in R.components:
            mine = c in R.pk[plan[i]]
            comp_keep[c][i] = sum(v for k, v in counts.items() if (c in R.pk.get(k, ())) == mine) / n
    edges = [0.0, 0.5, 0.7, 0.9, 1.0]
    color, labs = _binned(t, list(share.values()), edges, "percent")
    layout, how = _layout(R)
    order, ordered_by = R.unit_order()
    U = R.labels.unit_title()
    comps = [c for c in R.components if any(c in R.pk[plan[i]] for i in R.ids)
             or any(v < 1.0 for v in comp_keep[c].values())]
    panels = [("package", "whole package", share)] + [(c, R.labels.component(c), comp_keep[c]) for c in comps]
    ncol = 1 if len(panels) == 1 else (2 if len(panels) <= 4 else 3)
    nrow = math.ceil(len(panels) / ncol)
    ph = 0.19 * len(R.regions()) + 0.45 if layout == "strip" else 2.8
    fig = _fig(t, 3.1 * ncol + 1.1, ph * nrow + 1.25)
    h = fig.get_figheight()
    gs = fig.add_gridspec(nrow, ncol, left=0.02 if layout == "boundaries" else 0.12, right=0.995, top=_top(fig, 0.75),
                          bottom=0.55 / h, hspace=0.22,
                          wspace=0.06)
    for n, (key, name, vals) in enumerate(panels):
        ax = fig.add_subplot(gs[n // ncol, n % ncol])
        _unit_layout(R, ax, t, {i: color(vals[i]) for i in R.ids}, layout, order, labels=(n % ncol == 0))
        n90 = sum(v >= 0.9 for v in vals.values())
        ax.set_title(f"{name}: {n90} {U} at 90% or more", fontsize=8.5, color=t["ink"], loc="left", pad=3)
    fig.legend(handles=_legend_handles(t, list(zip(labs, t["ramp"]))), loc="lower left", bbox_to_anchor=(0.12, 0.0),
               ncol=4, fontsize=7.5, title="share of draws in which the re-optimised plan keeps the unit's choice",
               title_fontsize=7.5)
    n90 = sum(v >= 0.9 for v in share.values())
    ck = {c: sum(v >= 0.9 for v in comp_keep[c].values()) for c in comps}
    least = min(ck, key=ck.get) if ck else None
    title = (f"{n90} of {len(share)} {U} keep their whole package in 90% of draws; "
             f"{R.labels.component(least)} only {ck[least]}" if least else
             f"{n90} of {len(share)} {U} keep their whole package in 90% of draws")
    nd = next(iter(cat.values())).get("n")
    cap = (f"Share of {nd} draws in which the re-optimised plan keeps the unit's choice: the whole package (first "
           f"panel) and each component's yes/no; {how}, ordered by {ordered_by}.")
    rows = [{"unit": i, "region": R.region(i), "package": plan[i], "share_keeping_package": share[i],
             **{f"share_keeping_{c}": comp_keep[c][i] for c in comps}} for i in order]
    return fig, title, cap, rows, "assignment stability over the uncertainty draws (package and components)", _map_extra(R, layout)


def fig_burden(R, t):
    fd = R.art("figure_data")
    b = fd.get("burden") or {}
    vals = {i: (b.get(i) or {}).get("per_person") for i in R.ids}
    if any(v is None for v in vals.values()):
        raise Missing("figure_data has no burden for every unit")
    scale = 1000.0 if max(vals.values()) < 10 else 1.0
    v = {i: x * scale for i, x in vals.items()}
    import numpy as np
    edges = list(np.quantile(list(v.values()), [0, 0.25, 0.5, 0.75, 1.0]))
    color, labs = _binned(t, list(v.values()), edges, "number")
    layout, how = _layout(R)
    order, ordered_by = R.unit_order()
    fig = _fig(t, 7.6, 0.3 * len(R.regions()) + 1.9 if layout == "strip" else 6.5)
    h = fig.get_figheight()
    ax = fig.add_axes([0.2, 0.66 / h, 0.78, _top(fig) - 0.66 / h])
    _unit_layout(R, ax, t, {i: color(v[i]) for i in R.ids}, layout, order)
    w0, w1 = R.window()
    per = "per 1,000 people" if scale == 1000 else "per person"
    olab = R.labels.outcome(R.primary)
    fig.legend(handles=_legend_handles(t, list(zip(labs, t["ramp"]))), loc="lower left", bbox_to_anchor=(0.2, 0.0),
               ncol=4, fontsize=7.5, title=f"{olab} {per} over {w0:g}–{w1:g} without the plan (quartiles)",
               title_fontsize=7.5)
    hi = max(R.regions(), key=lambda r: np.mean([v[i] for i in R.ids if R.region(i) == r]))
    title = (f"Burden without the plan: {FS.fmt(min(v.values()))}–{FS.fmt(max(v.values()))} {olab} {per}; "
             f"highest mean in {hi}")
    cap = (f"{olab} {per} over {w0:g}–{w1:g} under the comparator ({R.spec['comparator'].get('text', R.comparator)}); "
           f"{how}, ordered by {ordered_by}.")
    rows = [{"unit": i, "region": R.region(i), f"{R.primary}_{per.replace(' ', '_').replace(',', '')}": v[i]}
            for i in order]
    return fig, title, cap, rows, "comparator burden per person", _map_extra(R, layout)


def fig_calibration(R, t):
    import numpy as np
    cal = R.art("calibration")
    cs = R.spec.get("calibration") or {}
    method = cal.get("method", cs.get("method"))
    if method == "none":
        raise Missing("the spec has no calibration (method none)")
    rows = []
    lg = lambda p: np.log(p / (1 - p))  # noqa: E731
    il = lambda x: 1 / (1 + np.exp(-x))  # noqa: E731
    regs = R.regions()
    RT = R.labels.region_title()
    diag = cal.get("diagnostics") or {}
    n_cl = int(diag.get("clamped_units") or 0)
    if method == "emulator_inversion":
        tc = cs["target_column"]
        tgt = {i: float(R.by_id[i][tc]) for i in R.ids}
        fd = R.opt("figure_data") or {}
        mod_src = ((fd.get("calibration") or {}).get("units")) or {}
        have_mod = all(i in mod_src and mod_src[i].get("modelled") is not None for i in R.ids)
        sd = float((cs.get("target_uncertainty") or {}).get("region_sd_logit") or 0.0)
        e_rmse = ((R.opt("emulator") or {}).get("accuracy") or {}).get("cal_logit_rmse")
        metric = R.labels.metric(cs.get("metric", "metric"))
        m = _prop_max(tgt.values())

        def targets_panel(ax):
            for yv, r in enumerate(regs[::-1]):
                v = np.array([tgt[i] for i in R.ids if R.region(i) == r])
                if sd > 0 and len(v):
                    lo = float(np.mean(il(lg(np.clip(v, 1e-6, 1 - 1e-6)) - 1.96 * sd)))
                    hi = float(np.mean(il(lg(np.clip(v, 1e-6, 1 - 1e-6)) + 1.96 * sd)))
                    ax.plot([lo, hi], [yv, yv], color=t["cat"][1], lw=5, alpha=0.35, solid_capstyle="round", zorder=1)
                ax.scatter(v, [yv] * len(v), s=10, color=t["cat"][0], edgecolors=t["surface"], linewidths=0.4,
                           zorder=3)
            ax.set_yticks(range(len(regs)))
            ax.set_yticklabels(regs[::-1], fontsize=7.5)
            ax.set_xlim(0, m)
            FS.set_axis_format(ax, "x", "percent")
            ax.set_xlabel(f"target {metric} per unit" + (f"; bar: shift of the {RT.lower()}'s targets by its 95% "
                                                         "common-mode error" if sd > 0 else ""), fontsize=8)
        if have_mod:
            mod = {i: float(mod_src[i]["modelled"]) for i in R.ids}
            res = {i: float(lg(np.clip(mod[i], 1e-9, 1 - 1e-9)) - lg(np.clip(tgt[i], 1e-9, 1 - 1e-9))) for i in R.ids}
            fig = _fig(t, 7.8, 4.6)
            h = fig.get_figheight()
            a1 = fig.add_axes([0.085, 0.6 / h, 0.37, _top(fig, 0.95) - 0.6 / h])
            a2 = fig.add_axes([0.62, 0.6 / h, 0.36, _top(fig, 0.95) - 0.6 / h])
            FS.style(a1, t, grid="both")
            FS.style(a2, t, grid="x")
            x = np.array([tgt[i] for i in R.ids])
            y = np.array([mod[i] for i in R.ids])
            m = _prop_max([x.max(), y.max()])
            # the logit is undefined at 0 and 1; the lower end is 1e-4, or a quarter of a shorter axis (Codex r2)
            gx = np.linspace(max(m / 400, min(1e-4, m / 4)), min(m, 1 - 1e-6), 200)
            if e_rmse:
                a1.fill_between(gx, il(lg(gx) - 1.96 * e_rmse), il(lg(gx) + 1.96 * e_rmse), color=t["band"], lw=0,
                                zorder=0, label="emulator held-out error (95%)")
                a1.legend(loc="upper left", fontsize=7)
            a1.plot([0, m], [0, m], color=t["ink2"], lw=0.8, zorder=2)
            a1.scatter(x, y, s=12, color=t["cat"][0], edgecolors=t["surface"], linewidths=0.5, zorder=3)
            a1.set_xlim(0, m)
            a1.set_ylim(0, m)
            FS.set_axis_format(a1, "x", "percent")
            FS.set_axis_format(a1, "y", "percent")
            a1.set_xlabel(f"target {metric}", fontsize=8)
            a1.set_ylabel("model at the fitted attribute", fontsize=8)
            if sd > 0:
                a2.axvspan(-1.96 * sd, 1.96 * sd, color=t["band"], lw=0, zorder=0)
            for yv, r in enumerate(regs[::-1]):
                v = [res[i] for i in R.ids if R.region(i) == r]
                a2.scatter(v, [yv] * len(v), s=10, color=t["cat"][0], edgecolors=t["surface"], linewidths=0.4,
                           zorder=3)
            a2.axvline(0, color=t["ink2"], lw=0.8)
            a2.set_yticks(range(len(regs)))
            a2.set_yticklabels(regs[::-1], fontsize=7.5)
            lim = max(1.96 * sd * 1.2, max(abs(v) for v in res.values()) * 1.2, 0.05)
            a2.set_xlim(-lim, lim)
            FS.set_axis_format(a2, "x", "signed")
            a2.set_xlabel("model minus target, logit scale" + (" (band: 95% target error)" if sd > 0 else ""),
                          fontsize=8)
            worst = max(abs(v) for v in res.values())
            title = (f"Calibration: largest residual {worst:.2g} logit over {len(R.ids)} targets"
                     + (f"; {n_cl} clamped at the attribute range" if n_cl else "; none clamped"))
            cap = (f"Left: target {metric} against the model at each unit's fitted attribute, 1:1 line"
                   + (f"; band: emulator held-out error ({FS.fmt(e_rmse)} logit RMSE)" if e_rmse else "")
                   + f". Right: residuals by {RT.lower()}" + (f"; band: target error (sd {FS.fmt(sd)} logit)." if sd > 0
                                                              else "."))
            panels = ["fit", "residuals"]
            rows = [{"unit": i, "region": R.region(i), "target": tgt[i], "modelled": mod[i], "residual_logit": res[i]}
                    for i in R.ids]
        else:
            fig = _fig(t, 7.8, 0.28 * len(regs) + 1.4)
            h = fig.get_figheight()
            ax = fig.add_axes([0.2, 0.6 / h, 0.76, _top(fig, 0.6) - 0.6 / h])
            FS.style(ax, t, grid="x")
            targets_panel(ax)
            rmax = diag.get("target_logit_residual_max")
            title = f"Calibration targets by {RT.lower()} with their error; per-unit model values not stored"
            cap = (f"Target {metric} per unit by {RT.lower()}. The fit panel is withheld: this run did not store the "
                   f"model's value per unit" + (f"; its recorded largest residual is {rmax:.1g} logit" if rmax is not None
                                                else "") + (f"; {n_cl} units clamped." if n_cl else "."))
            panels = ["targets"]
            rows = [{"unit": i, "region": R.region(i), "target": tgt[i]} for i in R.ids]
    else:
        fit = diag.get("fit") or []
        if not fit:
            raise Missing(f"calibration method {method} recorded no fit rows")
        fig = _fig(t, 7.8, 4.6)
        h = fig.get_figheight()
        a1 = fig.add_axes([0.085, 0.6 / h, 0.37, _top(fig, 0.95) - 0.6 / h])
        a2 = fig.add_axes([0.62, 0.6 / h, 0.36, _top(fig, 0.95) - 0.6 / h])
        FS.style(a1, t, grid="both")
        FS.style(a2, t, grid="x")
        x = np.array([float(r["observed"]) for r in fit])
        y = np.array([float(r["expected"]) for r in fit])
        a1.scatter(x, y, s=12, color=t["cat"][0], edgecolors=t["surface"], linewidths=0.5, zorder=3)
        m = float(max(x.max(), y.max())) * 1.05
        a1.plot([0, m], [0, m], color=t["ink2"], lw=0.8)
        FS.set_axis_format(a1, "x")
        FS.set_axis_format(a1, "y")
        a1.set_xlabel("observed", fontsize=8)
        a1.set_ylabel("model expected", fontsize=8)
        pr = []
        for yv, r in enumerate(regs[::-1]):
            # a variance recorded as null (not only an absent one) falls back to the expected value
            v = [(float(f["expected"]) - float(f["observed"]))
                 / math.sqrt(max(float(f["expected"] if f.get("variance") is None else f["variance"]), 1e-9))
                 for f in fit if str(f.get("unit")) in R.by_id and R.region(str(f["unit"])) == r]
            pr += v
            a2.scatter(v, [yv] * len(v), s=10, color=t["cat"][0], zorder=3)
        a2.axvline(0, color=t["ink2"], lw=0.8)
        a2.axvspan(-2, 2, color=t["band"], lw=0, zorder=0)
        a2.set_yticks(range(len(regs)))
        a2.set_yticklabels(regs[::-1], fontsize=7.5)
        FS.set_axis_format(a2, "x", "signed")
        a2.set_xlabel("Pearson residual (band: ±2)", fontsize=8)
        rows = [dict(r) for r in fit]
        out2 = sum(abs(v) > 2 for v in pr)
        title = f"{len(fit)} calibration targets; {out2} Pearson residuals beyond ±2"
        cap = (f"Calibration ({method}): observed against model expected, 1:1 line; right, Pearson residuals by "
               f"{RT.lower()}.")
        panels = ["fit", "residuals"]
    return fig, title, cap, rows, "calibration fit", {"panels": panels}


def fig_frontier(R, t):
    fd = R.art("figure_data")
    fr = fd["frontier"]
    xs, ys = _frontier_xy(fr, R.primary)
    if len(xs) < 2:
        raise Missing("the frontier has fewer than two solved envelopes")
    pt = R.art("point")
    if pt.get("plan_rule"):      # hb1 fix 11 (Codex r1 P1-8): the curve is the point-value policy, not this plan's
        raise Missing("the frontier re-solves the plan at the point values; the delivered plan is the expected-value "
                      "plan over the uncertainty draws (deliverable.plan), so the curve would describe another decision")
    olab = R.labels.outcome(R.primary)
    fig = _fig(t, 7.2, 4.2)
    h = fig.get_figheight()
    ax = fig.add_axes([0.1, 0.55 / h, 0.86, _top(fig, 0.6) - 0.55 / h])
    FS.style(ax, t, grid="both")
    fixed = float(fr.get("fixed_costs_usd") or 0.0)
    ax.plot(xs, ys, color=t["cat"][0], lw=2, zorder=2)
    ax.scatter(xs, ys, s=22, color=t["cat"][0], edgecolors=t["surface"], linewidths=1.2, zorder=3)
    env = fr["envelope_usd"]
    ax.axvline(env, color=t["muted"], lw=0.9, zorder=1)
    ax.text(env, 1.0, " declared envelope", transform=ax.get_xaxis_transform(), va="top", fontsize=7.5,
            color=t["ink2"])
    if fixed:
        ax.axvspan(0, fixed, color=t["band"], lw=0, zorder=0)
        ax.text(fixed / 2, 0.03, f"fixed\n{FS.fmt(fixed, 'money')}", transform=ax.get_xaxis_transform(),
                ha="center", fontsize=7, color=t["ink2"])
    got = float(pt["averted"][R.primary])
    ax.scatter([env], [got], s=70, color=t["cat"][1], edgecolors=t["surface"], linewidths=1.8, zorder=4)
    ax.annotate(f"plan: {FS.fmt(got)} {olab}", (env, got), xytext=(8, -16), textcoords="offset points",
                fontsize=8, color=t["ink"])
    ax.set_xlim(0, max(xs + [env]) * 1.04)
    ax.set_ylim(0, max(ys + [got]) * 1.1)
    FS.set_axis_format(ax, "x", "money")
    FS.set_axis_format(ax, "y")
    ax.set_xlabel("envelope (fixed costs included)", fontsize=8)
    dfac = float(fr.get("discount_factor") or 1.0)
    ax.set_ylabel(f"{olab} averted" + (" (undiscounted)" if abs(dfac - 1) > 1e-12 else ""), fontsize=8)
    mg = fr.get("marginal") or {}
    avg = pt["cost_allocated"] / max(got, 1e-12)
    if mg.get("usd_per_outcome"):
        title = (f"At the envelope, the next {_sing(olab)} averted costs {FS.fmt(mg['usd_per_outcome'], 'money')} "
                 f"(average {FS.fmt(avg, 'money')}, fixed costs excluded)")
    else:
        title = f"{olab} averted rises from {FS.fmt(ys[0])} to {FS.fmt(ys[-1])} across the envelopes solved"
    notes = []
    if fr.get("infeasible"):
        notes.append("infeasible at " + ", ".join(f"{x['fraction']:.0%}" for x in fr["infeasible"]))
    if fr.get("excluded"):
        notes.append("left out (model corrections bear on the plan) at "
                     + ", ".join(f"{x['fraction']:.0%}" for x in fr["excluded"]))
    if fr.get("skipped"):
        notes.append("below the fixed costs at " + ", ".join(f"{x['fraction']:.0%}" for x in fr["skipped"]))
    cap = (f"The plan re-solved by the run's own solver and emulator at fractions of the declared envelope, fixed costs "
           f"held; marginal over 90–110%." + (f" Not drawn: {'; '.join(notes)}." if notes else ""))
    rows = [{"fraction": p["fraction"], "envelope_usd": p["envelope_usd"], "averted": p["averted"][R.primary],
             "objective": p["objective"], "cost": p["cost"],
             **{f"units_{k}": v for k, v in (p.get("packages") or {}).items()}} for p in fr["points"]]
    rows += [{"fraction": x["fraction"], "status": k} for k in ("infeasible", "excluded", "skipped")
             for x in fr.get(k) or []]
    if mg:
        rows.append({"marginal_usd_per_outcome": mg.get("usd_per_outcome"), "average_usd_per_outcome": avg})
    return fig, title, cap, rows, "efficiency frontier: outcome averted against budget"


def fig_dollars(R, t):
    dl = R.art("figure_data")["dollars"]
    col = _comp_colors(R, t)
    bc = dl.get("by_component") or {}
    comps = [c for c in list(R.components) + [c for c in bc if c not in R.components] if bc.get(c, 0) > 0]
    fixed = sum((dl.get("fixed_costs_usd") or {}).values())
    env = float(dl["envelope_usd"])
    tot = float(dl.get("allocated_usd") or sum(bc.values()))
    unspent = max(env - fixed - tot, 0.0)
    regs = sorted(dl.get("by_region") or {}, key=lambda r: -sum(dl["by_region"][r].values()))
    RT = R.labels.region_title()
    ncol = len(comps) + 1
    fig = _fig(t, 7.9, (0.26 * len(regs) + 3.1) if comps else 2.2)
    h = fig.get_figheight()
    top = _top(fig, 0.45)
    a1 = fig.add_axes([0.17, top - 0.42 / h, 0.8, 0.38 / h])
    FS.style(a1, t, grid="x")
    left = 0.0
    if fixed:
        a1.barh(0, fixed, left=0, height=0.8, color=t["neutral"], edgecolor=t["surface"], linewidth=2)
        a1.text(fixed / 2, 0, f"fixed {FS.fmt(fixed, 'money')}", ha="center", va="center", fontsize=7,
                color=t["ink"])
        left = fixed
    for c in comps:
        v = bc[c]
        a1.barh(0, v, left=left, height=0.8, color=col.get(c, t["ink2"]), edgecolor=t["surface"], linewidth=2)
        left += v
    if unspent > 0:
        a1.barh(0, unspent, left=left, height=0.8, color=t["surface"], edgecolor=t["axis"], linewidth=1)
        if unspent > 0.06 * env:                     # label only a segment wide enough for it (else: the table)
            a1.text(left + unspent / 2, 0, f"unspent {FS.fmt(unspent, 'money')}", ha="center", va="center",
                    fontsize=7, color=t["ink2"])
    a1.axvline(env, color=t["ink"], lw=1.2)
    a1.text(env, 0.75, f"envelope {FS.fmt(env, 'money')} ", ha="right", va="bottom", fontsize=7.5, color=t["ink"],
            transform=a1.get_xaxis_transform())
    a1.set_yticks([0])
    a1.set_yticklabels(["whole plan"], fontsize=8)
    a1.set_ylim(-0.5, 1.4)
    a1.set_xlim(0, _axis_max([env, left]) * 1.01)
    FS.set_axis_format(a1, "x", "money")
    import matplotlib.patches as mp
    if comps:
        fig.legend(handles=[mp.Patch(color=col.get(c, t["ink2"]),
                                     label=f"{R.labels.component(c)} {FS.fmt(bc[c], 'money')}") for c in comps],
                   loc="upper left", bbox_to_anchor=(0.17, top - 0.72 / h), ncol=min(3, len(comps)), fontsize=7.5)
        gs = fig.add_gridspec(1, ncol, left=0.17, right=0.97, top=top - 1.75 / h, bottom=0.35 / h, wspace=0.12)
        vmax = max(max(dl["by_region"][r].get(c, 0.0) for r in regs) for c in comps) if regs else 1.0
        for k, c in enumerate(comps + ["__total"]):
            ax = fig.add_subplot(gs[0, k])
            FS.style(ax, t, grid="x")
            if c == "__total":
                vals = [sum(dl["by_region"][r].values()) for r in regs]
                ax.barh(range(len(regs))[::-1], vals, height=0.62, color=t["ink2"])
                ax.set_xlim(0, max(vals + [1e-9]) * 1.15)
                ax.set_title("all components", fontsize=8, loc="left", color=t["ink"])
            else:
                vals = [dl["by_region"][r].get(c, 0.0) for r in regs]
                ax.barh(range(len(regs))[::-1], vals, height=0.62, color=col.get(c, t["ink2"]))
                ax.set_xlim(0, max(vmax, 1e-9) * 1.1)
                ax.set_title(textwrap.fill(R.labels.component(c), 16), fontsize=8, loc="left", color=t["ink"])
            ax.set_yticks(range(len(regs)))
            ax.set_yticklabels(regs[::-1] if k == 0 else [], fontsize=7.5)
            ax.set_ylim(-0.6, len(regs) - 0.4)
            FS.set_axis_format(ax, "x", "money")
            ax.locator_params(axis="x", nbins=2)
            ax.tick_params(labelsize=6.5)
        topc = max(comps, key=lambda c: bc[c])
        used = (f"The plan uses {FS.fmt((tot + fixed) / env, 'percent')} of the {FS.fmt(env, 'money')} envelope"
                if env > 0 else f"The plan costs {FS.fmt(tot + fixed, 'money')} against a zero envelope")
        title = f"{used}; {R.labels.component(topc)} take {FS.fmt(bc[topc] / tot, 'percent')} of allocated dollars"
        if unspent > 0.005 * env:
            title = (f"{FS.fmt(unspent, 'money')} of the {FS.fmt(env, 'money')} envelope is unspent; "
                     f"{R.labels.component(topc)} take {FS.fmt(bc[topc] / tot, 'percent')} of allocated dollars")
    else:
        title = (f"The plan spends nothing beyond fixed costs: {FS.fmt(fixed, 'money')} fixed, "
                 f"{FS.fmt(unspent, 'money')} unspent of {FS.fmt(env, 'money')}")
    cap = (f"Top: the envelope split into fixed costs, the plan's dollars by component and any unspent funds. Bottom: "
           f"allocated dollars by {RT.lower()} and component (same scale per component column; fixed costs not split)."
           if comps else "The envelope split into fixed costs and unspent funds; the plan allocates nothing.")
    rows = [{"region": r, **{c: dl["by_region"][r].get(c, 0.0) for c in comps or R.components}} for r in regs] + \
        [{"region": "ALL", **{c: bc.get(c, 0.0) for c in comps or R.components}, "fixed": fixed, "unspent": unspent,
          "envelope": env}]
    return fig, title, cap, rows, "dollars by component and region against the envelope"


def fig_cost_per_outcome(R, t):
    fd = R.art("figure_data")
    olab = R.labels.outcome(R.primary)
    U = R.labels.unit_title()
    allp = {k: v for k, v in fd["by_package"].items() if k != R.comparator}

    def status(v):
        if v.get("averted", 0) < 0:
            return "harmful"
        if not v.get("averted"):
            return "undefined"
        return "free" if float(v.get("cost") or 0) <= 0 else "cost"
    st = {k: status(v) for k, v in allp.items()}
    shown = sorted([k for k in allp if st[k] in ("cost", "free")], key=lambda k: allp[k]["cost"] / allp[k]["averted"])
    other = [k for k in allp if st[k] not in ("cost", "free")]
    if not shown and not other:
        raise Missing("the plan gives no unit a package")
    rep = fd.get("replay") or {}
    lvl = float(rep.get("level") or (R.opt("uncertainty") or {}).get("interval", {}).get("level") or 0.95)
    inc = {c: v for c, v in (fd.get("component_increment") or {}).items()     # a cost per outcome that is finite
           if v.get("outcome_per_usd") and _finite(1.0 / v["outcome_per_usd"])}
    nrow = len(shown) + len(other)
    # the component panel is given the room of two rows at least: with one row beside three or more package rows its
    # height came out negative (Codex r4). Unchanged with no component row, or with two or more.
    n2 = max(len(inc), 2) if inc else 0
    fig = _fig(t, 7.6, 0.3 * max(nrow + n2, 4) + 2.2)    # a floor: one package and one component still lay out
    h = fig.get_figheight()
    top = _top(fig, 0.6)
    avail = top - 0.55 / h - 0.75 / h
    h1 = avail * (nrow + 0.6) / (nrow + n2 + 1.2)
    a1 = fig.add_axes([0.38, top - 0.25 / h - h1, 0.5, h1])
    FS.style(a1, t, grid="x")
    vals, have_ci, withheld, not_drawn = [1e-9], False, [], 0
    order = shown + other
    for y, k in enumerate(order[::-1]):
        v = allp[k]
        if st[k] in ("cost", "free"):
            x = v["cost"] / v["averted"]
            ci = v.get("usd_per_outcome_interval")
            if ci and all(_finite(ci.get(e)) for e in ("ci_low", "ci_high")):
                have_ci = True
                a1.plot([ci["ci_low"], ci["ci_high"]], [y, y], color=t["cat"][0], lw=2, solid_capstyle="round",
                        zorder=2)
                vals += [ci["ci_low"], ci["ci_high"]]
            elif ci:                                 # an end that is not a finite number: no line (the table has it)
                not_drawn += 1
            elif v.get("interval_withheld"):
                withheld.append((k, v["interval_withheld"]))
            a1.scatter([x], [y], s=34, color=t["cat"][0], edgecolors=t["surface"], linewidths=1.2, zorder=3)
            if st[k] == "free":
                a1.text(x, y, "  free", va="center", fontsize=7, color=t["ink2"])
            vals.append(x)
        else:
            msg = (f"harms: {FS.fmt(-v['averted'])} more {olab}" if st[k] == "harmful" else f"no {olab} averted")
            a1.text(0, y, " " + msg, va="center", fontsize=7.5, color=t["ink2"])
        a1.text(1.02, y, f"{v['units']}", transform=a1.get_yaxis_transform(), va="center", fontsize=7.5,
                color=t["ink2"])
    a1.text(1.02, nrow - 0.3, U, transform=a1.get_yaxis_transform(), fontsize=7.5, color=t["ink2"])
    a1.set_yticks(range(nrow))
    a1.set_yticklabels([R.labels.package(R.pk[k]) for k in order[::-1]], fontsize=7.5)
    a1.set_xlim(0, _axis_max(vals) * 1.08)
    a1.set_ylim(-0.6, nrow - 0.4)
    FS.set_axis_format(a1, "x", "money")
    a1.set_title(f"$ per {_sing(olab)} averted, by package" + (f" (line: {lvl:.0%} UI)" if have_ci else ""),
                 fontsize=8.5, loc="left", color=t["ink"])
    if inc:
        h2 = avail - h1 - 0.5 / h
        a2 = fig.add_axes([0.38, 0.55 / h, 0.5, h2])
        FS.style(a2, t, grid="x")
        cs = sorted(inc, key=lambda c: inc[c]["outcome_per_usd"])
        usd = [1.0 / inc[c]["outcome_per_usd"] for c in cs]
        a2.scatter(usd, range(len(cs))[::-1], s=34, color=t["cat"][0], edgecolors=t["surface"], linewidths=1.2)
        for y, c in zip(range(len(cs))[::-1], cs):
            a2.text(1.02, y, f"{inc[c]['units']}", transform=a2.get_yaxis_transform(), va="center", fontsize=7.5,
                    color=t["ink2"])
        a2.text(1.02, len(cs) - 0.3, U, transform=a2.get_yaxis_transform(), fontsize=7.5, color=t["ink2"])
        a2.set_yticks(range(len(cs))[::-1])
        a2.set_yticklabels([R.labels.component(c) for c in cs], fontsize=7.5)
        a2.set_xlim(0, _axis_max(vals + usd) * 1.08)
        a2.set_ylim(-0.6, len(cs) - 0.4)
        FS.set_axis_format(a2, "x", "money")
        a2.set_title(f"$ per {_sing(olab)} averted by adding each component (point estimate)", fontsize=8.5,
                     loc="left", color=t["ink"])
    if shown:
        lo, hi = shown[0], shown[-1]
        title = (f"Cost per {_sing(olab)} averted: {FS.fmt(allp[lo]['cost'] / allp[lo]['averted'], 'money')} to "
                 f"{FS.fmt(allp[hi]['cost'] / allp[hi]['averted'], 'money')} across {len(shown)} packages"
                 + (f"; {len(other)} avert none" if other else ""))
    else:
        title = f"No package in the plan averts {olab}"
    wh = ""
    if withheld:
        sh = [w.get("share_draws_nonpositive") for _k, w in withheld if w.get("share_draws_nonpositive") is not None]
        wh = (f" {len(withheld)} intervals withheld: {withheld[0][1].get('reason')}"
              + (f" (up to {FS.fmt(max(sh), 'percent')} of draws)" if sh else "") + ".")
    cap = (f"Top: each package's cost over its {olab} averted in the {U} that get it, with the {lvl:.0%} interval over "
           f"the uncertainty draws.{wh} Bottom: each component against the same package without it.")
    rows = [{"package": k, "label": R.labels.package(R.pk[k]), "status": st[k],
             **{x: allp[k].get(x) for x in ("units", "cost", "averted", "usd_per_outcome")},
             "ci_low": (allp[k].get("usd_per_outcome_interval") or {}).get("ci_low"),
             "ci_high": (allp[k].get("usd_per_outcome_interval") or {}).get("ci_high"),
             "interval_withheld": (allp[k].get("interval_withheld") or {}).get("reason"),
             "share_draws_nonpositive": (allp[k].get("interval_withheld") or {}).get("share_draws_nonpositive")}
            for k in order] + \
        [{"component": c, "label": R.labels.component(c), "usd_per_outcome_added": 1.0 / v["outcome_per_usd"],
          "units": v["units"], "units_without_counterpart": v.get("units_without_counterpart"),
          "units_with_corrections": v.get("units_with_corrections")} for c, v in inc.items()]
    # a caption note: render adds it after cutting the caption at CAPTION_MAX, so the count is always published and
    # the caption itself reads as before (Codex r4, r5)
    extra = {"caption_note": f" {not_drawn} interval{'' if not_drawn == 1 else 's'} not drawn: an end is not a "
                             "finite number."} if not_drawn else {}
    return fig, title, cap, rows, "cost per outcome averted by package and by component", extra


def fig_sensitivity(R, t):
    se = R.art("sensitivity")
    rows_in = [r for r in se.get("rows") or [] if r.get("low") and r.get("high")]
    if not rows_in:
        raise Missing("the sensitivity artifact has no rows")
    base = float(se["objective_point"])
    dts = (R.opt("decision_tests") or {}).get("tests") or []
    by_test = {x["test_id"]: x for x in dts}
    spec_thr, spec_src = _spec_threshold(R)
    out = []
    for r in rows_in:
        lo, hi = r["low"]["point_plan_objective"] - base, r["high"]["point_plan_objective"] - base
        tst = by_test.get(f"prior_range_{r['name']}")
        if tst and tst.get("verdict") in ("CHANGES_PLAN", "NO_CHANGE") and tst.get("share_pct") is not None:
            # one calculation: the prior-range decision test's verdict, share and threshold
            share = float(tst["share_pct"]) / 100.0
            thr = float(tst["threshold_pct"]) / 100.0 if tst.get("threshold_pct") is not None else spec_thr
            changes, by = tst["verdict"] == "CHANGES_PLAN", f"decision test {tst['test_id']}"
        else:
            share = max(float(r["low"].get("share_units_changed") or 0), float(r["high"].get("share_units_changed")
                                                                             or 0))
            thr, changes, by = spec_thr, None, f"sensitivity re-optimisation ({spec_src})"
            changes = share > thr
            if "decision_changes" in r["low"]:      # F6 S1-5: each end's own criteria (share, regret, dollars)
                changes = bool(r["low"]["decision_changes"] or r["high"].get("decision_changes"))
        trig = (tst.get("triggered_by") if tst and by.startswith("decision test") else
                [k for k in ("infeasible", "share", "regret", "dollars")
                 if any(k in (r[e].get("triggered_by") or []) for e in ("low", "high"))]) or (["share"] if changes else [])
        out.append({"name": r["name"], "label": R.labels.parameter(r["name"]), "units": R.labels.parameter_units(r["name"]),
                    "point": r.get("point"), "low": r["low"]["value"], "high": r["high"]["value"], "d_low": lo,
                    "d_high": hi, "changes_plan": bool(changes), "share_units_changed": share, "threshold": thr,
                    "basis": r.get("basis"), "by": by, "triggered_by": ";".join(trig) if changes else ""})
    out.sort(key=lambda x: -max(abs(x["d_low"]), abs(x["d_high"])))
    fig = _fig(t, 7.8, 0.46 * len(out) + 1.45)
    h = fig.get_figheight()
    ax = fig.add_axes([0.33, 0.85 / h, 0.45, _top(fig, 0.55) - 0.85 / h])
    FS.style(ax, t, grid="x")
    U = R.labels.unit_title()
    for y, r in enumerate(out[::-1]):
        ax.barh(y + 0.17, r["d_low"], height=0.3, color=t["cat"][0], zorder=2)
        ax.barh(y - 0.17, r["d_high"], height=0.3, color=t["cat"][1], zorder=2)
        if r["changes_plan"]:
            ax.scatter([1.04], [y], marker="D", s=24, color=t["ink"], transform=ax.get_yaxis_transform(),
                       clip_on=False, zorder=4)
            on = [c for c in r["triggered_by"].split(";") if c and c != "share"]
            ax.text(1.075, y, f"changes the plan\n({FS.fmt(r['share_units_changed'], 'percent')} of {U}"
                    + (f"; {', '.join(on)}" if on else "") + ")",
                    transform=ax.get_yaxis_transform(), va="center", fontsize=7, color=t["ink"], linespacing=1.1)
    ax.axvline(0, color=t["ink2"], lw=0.9, zorder=3)
    labels = []
    for r in out[::-1]:
        u = f" {r['units']}" if r["units"] else ""
        labels.append(f"{r['label']}\n{FS.fmt(r['low'])}–{FS.fmt(r['high'])}{u} (base {FS.fmt(r['point'])})")
    ax.set_yticks(range(len(out)))
    ax.set_yticklabels(labels, fontsize=7.5)
    m = max(max(abs(r["d_low"]), abs(r["d_high"])) for r in out) * 1.12
    ax.set_xlim(-m, m)
    FS.set_axis_format(ax, "x", "signed")
    olab = R.labels.outcome(se.get("outcome") or R.primary)
    dfac = float((R.opt("point") or {}).get("discount_factor") or 1.0)
    ax.set_xlabel(f"change in the plan's objective ({'discounted ' if abs(dfac - 1) > 1e-12 else ''}{olab} averted)",
                  fontsize=8)
    import matplotlib.patches as mp
    fig.legend(handles=[mp.Patch(color=t["cat"][0], label="low end of the range"),
                        mp.Patch(color=t["cat"][1], label="high end of the range")],
               loc="lower left", bbox_to_anchor=(0.33, 0.0), ncol=2, fontsize=7.5)
    k = sum(r["changes_plan"] for r in out)
    title = f"{k} of {len(out)} tested ranges change the plan; {out[0]['label']} moves {olab} averted most"
    if len(title) > TITLE_MAX:
        title = f"{k} of {len(out)} tested ranges change the plan"
    thrs = sorted({r["threshold"] for r in out})
    cap = (f"One at a time, each parameter at the ends of its tested range; change in the point plan's objective "
           f"(base {FS.fmt(base)}). Diamond: the plan changes, per the prior-range decision test where one exists: more "
           "than " + (f"{FS.fmt(thrs[0], 'percent')}" if len(thrs) == 1 else "the threshold")
           + f" of {U} change package, or (named beside it) regret, dollars moved or a point plan that is no longer "
           "feasible (table: share, threshold, criterion, source).")
    return fig, title, cap, out, "one-at-a-time sensitivity with plan changes marked"


def fig_timeline(R, t):
    fd = R.art("figure_data")
    sch = fd.get("schedule") or {}
    if sch.get("status") != "ok":
        raise Missing(f"needs the engine's schedule hook: {sch.get('reason', 'no schedule recorded')}")
    regs = sorted(sch["regions"])
    comps = sorted({e["component"] for r in regs for e in sch["regions"][r]["events"]})
    nc = max(len(comps), 1)
    fig = _fig(t, 7.8, 0.22 * len(regs) * nc + 1.7)
    h = fig.get_figheight()
    ax = fig.add_axes([0.24, 0.75 / h, 0.66, _top(fig, 0.8) - 0.75 / h])
    FS.style(ax, t, grid="x")
    d0, d1 = sch["delivery"]
    w0, w1 = sch["window"]
    ax.axvspan(d0, d1, color=t["band"], lw=0, zorder=0)
    ax.text((d0 + d1) / 2, 0.005, "delivery period", transform=ax.get_xaxis_transform(), ha="center",
            va="bottom", fontsize=7, color=t["ink2"])
    ax.annotate("", (w0, 1.035), (w1, 1.035), xycoords=("data", "axes fraction"),
                arrowprops={"arrowstyle": "|-|", "color": t["ink2"], "lw": 0.9, "shrinkA": 0, "shrinkB": 0})
    ax.text(w1, 1.035, " outcome window", transform=ax.get_xaxis_transform(), va="center", fontsize=7,
            color=t["ink2"])
    rows, ylabels = [], []
    kinds = {"history": dict(facecolors="none", edgecolors=t["ink2"]),
             "decision": dict(facecolors=t["cat"][0], edgecolors=t["cat"][0]),
             "routine": dict(facecolors="none", edgecolors=t["cat"][1])}
    y = 0
    for r in regs[::-1]:
        reg = sch["regions"][r]
        for c in comps[::-1]:
            for e in [e for e in reg["events"] if e["component"] == c]:
                frac = e["units"] / max(reg["units"], 1)
                if e.get("t1") is not None:
                    ax.plot([e["t0"], e["t1"]], [y, y], color=kinds[e["kind"]]["edgecolors"], lw=3,
                            alpha=0.3 + 0.7 * frac, solid_capstyle="butt")
                else:
                    ax.scatter([e["t0"]], [y], marker="o", s=14 + 30 * frac, linewidths=1.1, zorder=3,
                               **kinds[e["kind"]])
                rows.append({"region": r, **e, "region_units": reg["units"]})
            ylabels.append(f"{r}: {R.labels.readable(c)}" if c == comps[0] else R.labels.readable(c))
            y += 1
        ax.axhline(y - 0.5, color=t["grid"], lw=0.8)
    ax.set_yticks(range(y))
    ax.set_yticklabels(ylabels, fontsize=7)
    ax.set_ylim(-0.6, y - 0.4)
    ax.set_xlim(sch["start"] - 0.3, w1 + 0.3)
    from matplotlib.ticker import FuncFormatter, MultipleLocator
    ax.xaxis.set_major_locator(MultipleLocator(1))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _p: f"{v:.0f}"))
    from matplotlib.lines import Line2D
    hs = [Line2D([0], [0], marker="o", ls="", markerfacecolor="none", markeredgecolor=t["ink2"],
                 label="before delivery (every arm)"),
          Line2D([0], [0], marker="o", ls="", color=t["cat"][0], label="funded by the decision"),
          Line2D([0], [0], marker="o", ls="", markerfacecolor="none", markeredgecolor=t["cat"][1],
                 label="routine, not funded")]
    fig.legend(handles=hs, loc="lower left", bbox_to_anchor=(0.24, 0.0), ncol=3, fontsize=7.5)
    title = f"The decision delivers in {d0:g}–{d1:g}; outcomes are counted over {w0:g}–{w1:g}"
    cap = ("What is delivered when, per region and engine component, from the engine's own schedule; marker size "
           "and line opacity grow with the share of the region's units reached (counts in the table view).")
    return fig, title, cap, rows, "delivery timeline by region"


def fig_trajectories(R, t):
    tr = _trajectories_current(R)
    ser = tr["series"]
    metrics = tr["metrics"]
    sample = tr.get("sample") or {}
    n_units = sum(len(v) for v in sample.values())
    panels = ["total"] + sorted(ser.get("regions") or {})
    ncol = 4
    nrow = math.ceil(len(panels) / ncol)
    fig = _fig(t, 8.0, 1.55 * nrow * len(metrics) + 1.0)
    gs = fig.add_gridspec(nrow * len(metrics), ncol, left=0.07, right=0.99, top=1 - 0.75 / fig.get_figheight(),
                          bottom=0.06, hspace=0.75, wspace=0.28)
    d0, d1 = tr["delivery"]
    rows = []
    for mi, m in enumerate(metrics):
        meta = tr["metric_info"].get(m, {})
        for n, p in enumerate(panels):
            s = ser["total"] if p == "total" else ser["regions"][p]
            ax = fig.add_subplot(gs[mi * nrow + n // ncol, n % ncol])
            FS.style(ax, t, grid="y")
            ax.axvspan(d0, d1, color=t["band"], lw=0, zorder=0)
            ax.plot(s["t"], s["arms"]["comparator"][m], color=t["muted"], lw=1.4, label="comparator")
            ax.plot(s["t"], s["arms"]["plan"][m], color=t["cat"][0], lw=1.6, label="plan")
            tg = (s.get("target") or {}) if m == tr.get("calibration_metric") else {}
            if tg.get("value") is not None:
                ax.errorbar([tg["t"]], [tg["value"]], yerr=[[tg["value"] - tg["lo"]], [tg["hi"] - tg["value"]]],
                            fmt="o", color=t["ink"], ms=3.5, lw=1, capsize=0, zorder=4)
            k_units = len(s.get("units") or [])
            name = f"Purposive sample, {k_units} units" if p == "total" else f"{p}: {k_units} sampled units"
            ax.set_title(name + (f" ({meta.get('label', m)})" if n == 0 else ""), fontsize=7.5, loc="left",
                         color=t["ink"])
            FS.set_axis_format(ax, "y", "percent" if meta.get("units") == "share" else "number")
            ax.set_ylim(0, None)
            ax.tick_params(labelsize=6.5)
            for k in range(len(s["t"])):
                rows.append({"metric": m, "panel": p, "t": s["t"][k], "comparator": s["arms"]["comparator"][m][k],
                             "plan": s["arms"]["plan"][m][k]})
    from matplotlib.lines import Line2D
    lvl = next((s.get("target", {}).get("level") for s in [ser["total"]] if s.get("target")), None) or 0.95
    fig.legend(handles=[Line2D([0], [0], color=t["muted"], lw=1.4, label="comparator"),
                        Line2D([0], [0], color=t["cat"][0], lw=1.6, label="plan"),
                        Line2D([0], [0], marker="o", ls="", color=t["ink"], label=f"target ({lvl:.0%} interval)")],
               loc="upper right", bbox_to_anchor=(0.99, 1 - 0.2 / fig.get_figheight()), ncol=3, fontsize=7.5)
    title = (f"Modelled {' and '.join(tr['metric_info'].get(m, {}).get('label', m) for m in metrics)} in a purposive "
             f"sample: comparator and plan")
    cap = (f"A purposive sample of {n_units} units ({tr.get('per_region')} per region at the lowest, median and highest "
           f"comparator burden; {tr.get('seeds')} seeds), population-weighted within the sample: not a regional "
           f"estimate. Shaded: delivery period {d0:g}–{d1:g}.")
    return fig, title, cap, rows, "modelled trajectories in a purposive sample (diagnostic)", \
        {"checks": trajectory_checks(R, tr)}


def _frontier_xy(fr: dict, primary: str) -> tuple[list, list]:
    """The frontier's plotted points: solved envelopes only, on outcome averted."""
    pts = fr.get("points") or []
    return [float(p["envelope_usd"]) for p in pts], [float(p["averted"][primary]) for p in pts]


def _window_mean(t, v, w0: float, w1: float, step: float = 1 / 12, end: float | None = None) -> float:
    """Mean of a step series over the half-open window [w0, w1), each step weighted by its overlap."""
    from toolkit.engines.hooks import window_mean
    return window_mean(t, v, w0, w1, end=end, step=step)


def presentation_findings(run_dir: str, sidecar: dict) -> list[str]:
    """Files of a figure's presentation record (labels, boundaries, crosswalk) that changed since it was drawn: a
    path relative to the run dir or absolute; a missing or changed file is a finding (the contract check reads these
    beside the source hashes)."""
    from toolkit.analysis.artifacts import sha256
    out = []
    for e in (sidecar or {}).get("presentation") or []:
        if not isinstance(e, dict) or not e.get("path"):
            out.append(f"malformed presentation record {e!r}")
            continue
        pth = os.path.expanduser(str(e["path"]))
        pth = pth if os.path.isabs(pth) else os.path.join(e.get("run") or run_dir, pth)
        got = sha256(pth)
        if got is None:
            out.append(f"{e['path']} ({e.get('kind', 'presentation')}) is missing")
        elif got != e.get("sha256"):
            out.append(f"{e['path']} ({e.get('kind', 'presentation')}) changed after the figure was drawn")
    return out


FUNCS = {"data_coverage": fig_data_coverage, "unit_attributes": fig_unit_attributes, "parameters": fig_parameters,
         "design_coverage": fig_design_coverage, "burn_in": fig_burn_in, "seasonality": fig_seasonality,
         "stochastic_noise": fig_stochastic_noise, "decision_tests": fig_decision_tests, "comparison": fig_comparison,
         "headline": fig_headline, "allocation_map": fig_allocation, "stability_map": fig_stability,
         "burden_map": fig_burden, "calibration_fit": fig_calibration, "frontier": fig_frontier,
         "dollars": fig_dollars, "cost_per_outcome": fig_cost_per_outcome, "sensitivity": fig_sensitivity,
         "timeline": fig_timeline, "trajectories": fig_trajectories,
         "burden_validation": fig_burden_validation}


def _joint_figure(name):
    """A joint calibration figure (toolkit/calibration/figures.py) from analysis/joint_calibration.yaml."""
    def f(R, t):
        from toolkit.calibration import figures as CF
        if (R.spec.get("calibration") or {}).get("joint") is None:
            raise Missing("the spec has no joint calibration (calibration.joint)")
        fd = R.art("joint_calibration").get("figure_data")
        try:
            fig, title, cap, rows = CF.draw(name, fd, t, getattr(R.labels, "overlay", None))
        except CF.NoData as e:
            raise Missing(str(e))
        return fig, title, cap, rows, "the joint calibration's compatible region and fit (" + name + ")"
    return f


FUNCS.update({n: _joint_figure(n) for n in ("calibration_region", "calibration_top_pairs", "calibration_optical_depth",
                                            "calibration_unit_fit", "calibration_residuals",
                                            "calibration_transmission", "calibration_bound_share",
                                            "calibration_waves")})


# --------------------------------------------------------------------------- Cost-effectiveness figures (§8)
def _cea_art(R):
    doc = R.art("cost_effectiveness")
    if not isinstance(doc, dict) or not doc.get("perspectives"):
        raise Missing("analysis/cost_effectiveness.yaml absent or has no perspectives")
    first_p = next(iter(doc["perspectives"]))
    return doc, first_p, doc["perspectives"][first_p]


def _cea_fig(t, w, h, *, left: float = 0.12, right: float = 0.96, bottom: float | None = None):
    fig = _fig(t, w, h)
    fh = fig.get_figheight()
    bot = (0.58 / fh) if bottom is None else bottom
    ax = fig.add_axes([left, bot, max(0.25, right - left), max(0.25, _top(fig, 0.62) - bot)])
    FS.style(ax, t, grid="both")
    return fig, ax


def _cea_health_unit(R) -> str:
    hm = ((R.spec.get("cost_effectiveness") or {}).get("health_measure") or {}) if isinstance(R.spec, dict) else {}
    if not hm:
        doc_ce = R.opt("cost_effectiveness") or {}
        if isinstance(doc_ce, dict):
            hm = doc_ce.get("health_measure") or {}
    kind = str(hm.get("kind") or "").strip().lower()
    if kind in ("qaly", "qalys"):
        return "QALYs"
    if kind in ("daly", "dalys"):
        return "DALYs"
    return "health units"


_CEA_EXTRA_COLORS = (
    "#1b9e77", "#d95f02", "#7570b3", "#e7298a",
    "#66a61e", "#e6ab02", "#a6761d", "#4d4d4d",
)
_CEA_MARKERS = ("o", "s", "^", "D", "v", "P", "X", "*")
_CEA_LINESTYLES = ("-", "--", "-.", ":")


def _cea_strategy_styles(names: list[str], t: dict) -> dict[str, dict]:
    """Deterministic, distinct (color, marker, linestyle) per strategy consistent across all CEA figures."""
    base = list(t.get("cat") or [])
    palette = list(base)
    seen_c = {c.lower() for c in palette if isinstance(c, str)}
    for c in _CEA_EXTRA_COLORS:
        if c.lower() not in seen_c:
            palette.append(c)
            seen_c.add(c.lower())
    n_pal = max(len(palette), 1)
    out: dict[str, dict] = {}
    for idx, name in enumerate(names):
        color = palette[idx % n_pal]
        tier = idx // n_pal
        marker = _CEA_MARKERS[idx % len(_CEA_MARKERS)] if len(names) > len(base) else "o"
        ls = _CEA_LINESTYLES[(tier + (idx // max(len(base), 1))) % len(_CEA_LINESTYLES)]
        # Ensure every strategy gets a unique (color, marker) and unique (color, ls) when N > len(base)
        if len(names) > n_pal:
            marker = _CEA_MARKERS[(idx % len(_CEA_MARKERS))]
            ls = _CEA_LINESTYLES[(tier % len(_CEA_LINESTYLES))]
        out[str(name)] = {"color": color, "marker": marker, "linestyle": ls, "index": idx + 1}
    return out


def _group_coincident_pts(pts: list[tuple[str, float, float]], x_span: float, y_span: float) -> list[tuple[list[str], float, float]]:
    """Group coincident coordinates into one entry so stacked/identical strategies never overlap."""
    grouped: list[tuple[list[str], float, float]] = []
    for label, x, y in sorted(pts, key=lambda item: (item[1], item[2], item[0])):
        hit = None
        for idx_g, (_lbs, gx, gy) in enumerate(grouped):
            if abs(x - gx) <= 1e-6 * x_span and abs(y - gy) <= 1e-6 * y_span:
                hit = idx_g
                break
        if hit is not None:
            grouped[hit][0].append(label)
        else:
            grouped.append(([label], x, y))
    return grouped


def _place_scatter_labels(
    ax,
    pts: list[tuple[str, float, float]],
    t,
    *,
    include_origin: bool = False,
    badge_mode: bool = False,
) -> list[tuple[str, list[str]]]:
    """Place scatter annotations strictly inside axes bounds with leader lines pointing to each exact (x, y).

    Returns `[(tag, [strategy_names...]), ...]` for optional numbered legend keys when `badge_mode=True`.
    """
    pts_ok = [(str(lb), float(x), float(y)) for lb, x, y in pts if _finite(x) and _finite(y)]
    if not pts_ok:
        return []
    xs = [p[1] for p in pts_ok] + ([0.0] if include_origin else [])
    ys = [p[2] for p in pts_ok] + ([0.0] if include_origin else [])
    x_lo, x_hi = min(xs), max(xs)
    y_lo, y_hi = min(ys), max(ys)
    x_span = (x_hi - x_lo) if x_hi > x_lo else max(abs(x_hi), 1.0)
    y_span = (y_hi - y_lo) if y_hi > y_lo else max(abs(y_hi), 1.0)
    pad_r = 0.16 if badge_mode else 0.28
    ax.set_xlim(x_lo - 0.14 * x_span, x_hi + pad_r * x_span)
    ax.set_ylim(y_lo - 0.16 * y_span, y_hi + 0.18 * y_span)
    cur_x0, cur_x1 = ax.get_xlim()
    cur_y0, cur_y1 = ax.get_ylim()
    rx = max(cur_x1 - cur_x0, 1e-12)
    ry = max(cur_y1 - cur_y0, 1e-12)

    grouped = _group_coincident_pts(pts_ok, x_span, y_span)
    all_norm_pts = [((gx - cur_x0) / rx, (gy - cur_y0) / ry) for _lbs, gx, gy in grouped]
    placed_boxes: list[tuple[float, float, float, float]] = []
    key_entries: list[tuple[str, list[str]]] = []

    # Candidate offsets in axes-fraction coordinates around each point (near ring -> wider rings)
    cand_offsets: list[tuple[float, float]] = []
    for rad_x, rad_y in ((0.045, 0.055), (0.085, 0.095), (0.135, 0.145), (0.195, 0.205), (0.265, 0.265)):
        cand_offsets.extend([
            (rad_x, rad_y), (rad_x, -rad_y), (-rad_x, rad_y), (-rad_x, -rad_y),
            (0.0, rad_y), (0.0, -rad_y), (rad_x, 0.0), (-rad_x, 0.0),
            (rad_x * 0.6, rad_y * 1.25), (-rad_x * 0.6, rad_y * 1.25),
            (rad_x * 0.6, -rad_y * 1.25), (-rad_x * 0.6, -rad_y * 1.25),
        ])

    for g_idx, (labels_g, x, y) in enumerate(grouped):
        tag = f"[{g_idx + 1}]"
        key_entries.append((tag, list(labels_g)))
        if badge_mode:
            text_lbl = tag
            w_est = 0.055 + 0.012 * len(tag)
            h_est = 0.062
        else:
            raw_lbl = ", ".join(labels_g)
            text_lbl = _clip(raw_lbl, 34)
            w_est = min(0.46, 0.013 * len(text_lbl) + 0.04)
            h_est = 0.068

        nx = (x - cur_x0) / rx
        ny = (y - cur_y0) / ry

        best_score = float("inf")
        best_pos = (min(max(nx + 0.04, 0.03), 0.97 - w_est), min(max(ny + 0.04, 0.06), 0.94))
        best_ha = "left"

        for ox, oy in cand_offsets:
            tx = nx + ox
            ty = ny + oy
            ha = "right" if ox < -1e-6 else ("center" if abs(ox) <= 1e-6 else "left")
            if ha == "left":
                bx0, bx1 = tx, tx + w_est
            elif ha == "right":
                bx0, bx1 = tx - w_est, tx
            else:
                bx0, bx1 = tx - 0.5 * w_est, tx + 0.5 * w_est
            by0, by1 = ty - 0.5 * h_est, ty + 0.5 * h_est

            # Strictly penalize any box extending outside [0.02, 0.98] x [0.04, 0.96]
            out_pen = 0.0
            if bx0 < 0.02:
                out_pen += (0.02 - bx0) * 500.0
            if bx1 > 0.98:
                out_pen += (bx1 - 0.98) * 500.0
            if by0 < 0.04:
                out_pen += (0.04 - by0) * 500.0
            if by1 > 0.96:
                out_pen += (by1 - 0.96) * 500.0

            # Overlap penalty against previously placed label boxes
            box_pen = 0.0
            for px0, px1, py0, py1 in placed_boxes:
                ov_x = max(0.0, min(bx1, px1) - max(bx0, px0))
                ov_y = max(0.0, min(by1, py1) - max(by0, py0))
                if ov_x > 0.0 and ov_y > 0.0:
                    box_pen += 200.0 + 400.0 * ov_x * ov_y

            # Overlap penalty against all data markers (avoid landing on another point!)
            pt_pen = 0.0
            for mx, my in all_norm_pts:
                if (bx0 - 0.015) <= mx <= (bx1 + 0.015) and (by0 - 0.015) <= my <= (by1 + 0.015):
                    pt_pen += 60.0

            dist_pen = (ox * ox + oy * oy) * 12.0
            score = out_pen + box_pen + pt_pen + dist_pen
            if score < best_score:
                best_score = score
                best_pos = (tx, ty)
                best_ha = ha
                if out_pen == 0.0 and box_pen == 0.0 and pt_pen == 0.0:
                    break

        tx, ty = best_pos
        # Final strict clamp into axes bounds so text never clips at figure edges
        if best_ha == "left":
            tx = min(max(tx, 0.02), max(0.02, 0.98 - w_est))
            bx0, bx1 = tx, tx + w_est
        elif best_ha == "right":
            tx = min(max(tx, min(0.98, 0.02 + w_est)), 0.98)
            bx0, bx1 = tx - w_est, tx
        else:
            tx = min(max(tx, 0.02 + 0.5 * w_est), max(0.02 + 0.5 * w_est, 0.98 - 0.5 * w_est))
            bx0, bx1 = tx - 0.5 * w_est, tx + 0.5 * w_est
        ty = min(max(ty, 0.04 + 0.5 * h_est), 0.96 - 0.5 * h_est)
        by0, by1 = ty - 0.5 * h_est, ty + 0.5 * h_est
        placed_boxes.append((bx0, bx1, by0, by1))

        ax.annotate(
            text_lbl,
            xy=(x, y),
            xycoords="data",
            xytext=(tx, ty),
            textcoords="axes fraction",
            ha=best_ha,
            va="center",
            fontsize=7.5 if not badge_mode else 7.8,
            fontweight="bold" if badge_mode else "normal",
            color=t["ink"],
            bbox={"boxstyle": "round,pad=0.15", "facecolor": t["surface"], "edgecolor": "none", "alpha": 0.85},
            arrowprops={"arrowstyle": "-", "color": t["muted"], "lw": 0.8, "shrinkA": 1.5, "shrinkB": 3.5},
            zorder=6,
            clip_on=False,
        )
    return key_entries


def _cea_frontier(R, t):
    doc, p, pdoc = _cea_art(R)
    st = pdoc.get("strategies") or {}
    fr = list(pdoc.get("frontier") or [])
    if len(st) < 2:
        raise Missing("cost_effectiveness artifact has fewer than 2 strategies")
    hunit = _cea_health_unit(R)
    strat_names = list(st.keys())
    styles = _cea_strategy_styles(strat_names, t)
    use_badges = len(strat_names) >= 6
    fig, ax = _cea_fig(t, 9.8 if use_badges else 7.8, 5.0 if use_badges else 4.6,
                       left=0.11 if use_badges else 0.14, right=0.58 if use_badges else 0.96)
    if fr:
        ax.plot([float(st[s]["health"]) for s in fr], [float(st[s]["cost"]) for s in fr],
                color=t["cat"][0], lw=2.0, zorder=3, label="Efficiency frontier")
    for s in strat_names:
        r = st[s]
        sy = styles[s]
        is_fr = s in fr
        ax.scatter([float(r["health"])], [float(r["cost"])],
                   color=sy["color"], marker=sy["marker"],
                   s=64 if is_fr else 48,
                   edgecolors=t["ink"] if is_fr else t["surface"],
                   linewidths=1.1 if is_fr else 0.6, zorder=4)
    key_entries = _place_scatter_labels(
        ax, [(s, float(r["health"]), float(r["cost"])) for s, r in st.items()], t,
        badge_mode=use_badges,
    )
    ax.set_xlabel(f"Incremental health gained vs reference ({hunit})")
    ax.set_ylabel("Discounted cost")
    FS.set_axis_format(ax, "x")
    FS.set_axis_format(ax, "y", "money")
    if use_badges:
        from matplotlib.lines import Line2D
        handles = []
        if fr:
            handles.append(Line2D([0], [0], color=t["cat"][0], lw=2.0, label="Efficiency frontier"))
        for tag, lbs in key_entries:
            sy = styles[lbs[0]]
            suffix = " (identical)" if len(lbs) > 1 else ""
            lbl_txt = f"{tag} {' = '.join(lbs)}{suffix}"
            lbl_wrap = textwrap.fill(lbl_txt, width=42, subsequent_indent="    ",
                                     break_long_words=False, break_on_hyphens=False)
            handles.append(Line2D([0], [0], marker=sy["marker"], color="none",
                                  markerfacecolor=sy["color"], markeredgecolor=t["surface"],
                                  markersize=6.5, label=lbl_wrap))
        ax.legend(handles=handles, frameon=False, fontsize=7.2, loc="upper left",
                  bbox_to_anchor=(1.02, 1.0), borderaxespad=0.0, handletextpad=0.4, labelspacing=0.45)
    elif fr:
        ax.legend(frameon=True, framealpha=0.85, edgecolor="none", fontsize=8, loc="best")
    rows = [{"strategy": s, "cost": r["cost"], "health": r["health"], "status": r["status"], "icer": r.get("icer")}
            for s, r in st.items()]
    return fig, f"Cost-effectiveness frontier ({p})", f"Discounted cost against health gained ({p}, {hunit}); frontier: {', '.join(fr)}.", rows, "cost-effectiveness frontier"


def _cea_plane(R, t):
    doc, p, pdoc = _cea_art(R)
    st = pdoc.get("strategies") or {}
    uq = pdoc.get("uncertainty") or {}
    if not st:
        raise Missing("no strategies in cost_effectiveness artifact")
    hunit = _cea_health_unit(R)
    strat_names = list(st.keys())
    styles = _cea_strategy_styles(strat_names, t)
    use_badges = len(strat_names) >= 6
    fig, ax = _cea_fig(t, 9.8 if use_badges else 8.6, 5.0 if use_badges else 4.6,
                       left=0.11 if use_badges else 0.13, right=0.58 if use_badges else 0.68)
    ax.axhline(0.0, color=t["grid"], lw=1.0)
    ax.axvline(0.0, color=t["grid"], lw=1.0)
    rows = []
    pts = []
    for s, r in st.items():
        de, dc = float(r.get("delta_health_vs_ref", 0.0)), float(r.get("delta_cost_vs_ref", 0.0))
        sy = styles[s]
        ax.scatter([de], [dc], s=58, color=sy["color"], marker=sy["marker"],
                   edgecolors=t["surface"], linewidths=0.7, zorder=4, label=s)
        pts.append((s, de, dc))
        qs = (uq.get("quadrant_share") or {}).get(s) or {}
        rows.append({"strategy": s, "delta_health": de, "delta_cost": dc, **qs})
    key_entries = _place_scatter_labels(ax, pts, t, include_origin=True, badge_mode=use_badges)
    ax.set_xlabel(f"Incremental health (Δ{hunit} vs reference)")
    ax.set_ylabel("Incremental cost (ΔC vs reference)")
    FS.set_axis_format(ax, "x")
    FS.set_axis_format(ax, "y", "money")
    if use_badges:
        from matplotlib.lines import Line2D
        handles = []
        for tag, lbs in key_entries:
            sy = styles[lbs[0]]
            suffix = " (identical)" if len(lbs) > 1 else ""
            lbl_txt = f"{tag} {' = '.join(lbs)}{suffix}"
            lbl_wrap = textwrap.fill(lbl_txt, width=42, subsequent_indent="    ",
                                     break_long_words=False, break_on_hyphens=False)
            handles.append(Line2D([0], [0], marker=sy["marker"], color="none",
                                  markerfacecolor=sy["color"], markeredgecolor=t["surface"],
                                  markersize=6.5, label=lbl_wrap))
        ax.legend(handles=handles, frameon=False, fontsize=7.2, loc="upper left",
                  bbox_to_anchor=(1.02, 1.0), borderaxespad=0.0, handletextpad=0.4, labelspacing=0.45)
    else:
        ax.legend(frameon=False, fontsize=7.5, loc="upper left", bbox_to_anchor=(1.02, 1.0), borderaxespad=0.0)
    return fig, f"Cost-effectiveness plane ({p})", f"Incremental cost vs incremental health ({hunit}) against reference ({p}).", rows, "cost-effectiveness plane"


def _cea_ceac(R, t):
    doc, p, pdoc = _cea_art(R)
    ceac = pdoc.get("ceac") or {}
    lams = ceac.get("lambda") or []
    shares = ceac.get("share") or {}
    if not lams or not shares:
        raise Missing("no CEAC draws recorded in cost_effectiveness artifact")
    strat_names = list((pdoc.get("strategies") or shares).keys())
    for s in shares:
        if s not in strat_names:
            strat_names.append(s)
    styles = _cea_strategy_styles(strat_names, t)
    wide = len(shares) >= 5
    fig, ax = _cea_fig(t, 9.2 if wide else 6.8, 4.6 if wide else 4.4,
                       left=0.10 if wide else 0.12, right=0.62 if wide else 0.96)
    for s, vals in shares.items():
        sy = styles[s]
        ax.plot(lams, [100.0 * float(v) for v in vals], color=sy["color"], ls=sy["linestyle"],
                lw=1.9, alpha=0.92, label=textwrap.fill(str(s), width=34) if wide else str(s))
    for tid, td in (pdoc.get("thresholds") or {}).items():
        ax.axvline(float(td["lambda"]), color=t["muted"], ls="--", lw=1.0)
    ax.set_xlabel("Threshold λ (cost per unit health)")
    ax.set_ylabel("Probability cost-effective (%)")
    ax.set_ylim(-2, 102)
    FS.set_axis_format(ax, "x", "money")
    FS.set_axis_format(ax, "y")
    if wide:
        ax.legend(frameon=False, fontsize=7.3, loc="upper left", bbox_to_anchor=(1.02, 1.0), borderaxespad=0.0)
    else:
        ax.legend(frameon=False, fontsize=8)
    rows = [{"lambda": lams[j], **{s: shares[s][j] for s in shares}} for j in range(len(lams))]
    return fig, f"Cost-effectiveness acceptability curves ({p})", f"Share of draws with highest NMB across threshold λ ({p}).", rows, "CEAC and frontier"


def _cea_price_grid(R, t):
    doc, p, pdoc = _cea_art(R)
    prices = pdoc.get("prices") or {}
    if not prices:
        raise Missing("no price grids declared in cost_effectiveness artifact")
    pid = next(iter(prices))
    cells = prices[pid].get("cells") or []
    if not cells:
        raise Missing(f"price grid {pid} has no evaluated cells")
    fig, ax = _cea_fig(t, 6.6, 4.0)
    xs = [float(c["price"]) for c in cells]
    ys = [float(c["margin"]) for c in cells]
    ax.plot(xs, ys, marker="o", color=t["cat"][0], lw=2.0)
    ax.axhline(0.0, color=t["muted"], ls="--", lw=1.0)
    ax.set_xlabel(f"Evaluated price ({pid})")
    ax.set_ylabel("NMB margin vs best alternative")
    FS.set_axis_format(ax, "x", "money")
    FS.set_axis_format(ax, "y", "money")
    rows = [{"price": c["price"], "chosen": c["chosen"], "margin": c["margin"]} for c in cells]
    return fig, f"Evaluated price grid ({pid})", f"Net monetary benefit margin across evaluated prices for {pid}.", rows, "evaluated price grid"


def _cea_threshold_price(R, t):
    doc, p, pdoc = _cea_art(R)
    prices = pdoc.get("prices") or {}
    if not prices:
        raise Missing("no threshold prices declared in cost_effectiveness artifact")
    pid = next(iter(prices))
    th_map = prices[pid].get("threshold") or {}
    th_defs = pdoc.get("thresholds") or {}
    pts = [(float(th_defs[tid]["lambda"]), tr) for tid, tr in th_map.items() if tid in th_defs]
    if not pts:
        raise Missing(f"no threshold-price evaluations for {pid}")
    fig, ax = _cea_fig(t, 6.8, 4.2, left=0.14)
    cells = prices[pid].get("cells") or []
    grid_ps = [float(c["price"]) for c in cells if c.get("price") is not None]
    rows = []
    finite_pts: list[tuple[float, float]] = []
    out_of_range: list[tuple[float, str]] = []
    for lam, tr in sorted(pts):
        v = tr.get("value")
        st_lbl = str(tr.get("status") or "")
        if v is not None and _finite(v):
            finite_pts.append((lam, float(v)))
            ax.scatter([lam], [float(v)], color=t["cat"][0], s=55, zorder=4)
        else:
            out_of_range.append((lam, st_lbl))
        rows.append({"lambda": lam, "status": st_lbl, "threshold_price": v})
    lams = [lam for lam, _ in sorted(pts)]
    lam_lo, lam_hi = min(lams), max(lams)
    lam_pad = 0.15 * (lam_hi - lam_lo) if lam_hi > lam_lo else max(0.2 * abs(lam_lo), 1.0)
    ax.set_xlim(lam_lo - lam_pad, lam_hi + lam_pad)
    if grid_ps:
        p_lo, p_hi = min(grid_ps), max(grid_ps)
        ax.axhspan(p_lo, p_hi, color=t["muted"], alpha=0.10, zorder=1, label="Evaluated price grid")
        if finite_pts:
            y_lo = min(p_lo, *(y for _, y in finite_pts))
            y_hi = max(p_hi, *(y for _, y in finite_pts))
        else:
            y_lo, y_hi = p_lo, p_hi
        y_span = (y_hi - y_lo) if y_hi > y_lo else max(abs(y_hi), 1.0)
        ax.set_ylim(y_lo - 0.15 * y_span, y_hi + 0.18 * y_span)
        for lam, st_lbl in out_of_range:
            up = "ABOVE" in st_lbl.upper()
            ym = p_hi if up else p_lo
            ax.scatter([lam], [ym], marker="^" if up else "v", s=65, color=t["cat"][1], zorder=4)
            ax.annotate(st_lbl or "NO_THRESHOLD", (lam, ym), textcoords="offset points",
                        xytext=(0, 7 if up else -11), ha="center", fontsize=7.5, color=t["ink"])
    elif not finite_pts:
        ax.set_ylim(0.0, 1.0)
    if not finite_pts:
        statuses = ", ".join(sorted({st for _, st in out_of_range if st})) or "NO_THRESHOLD"
        rng_txt = f"tested price range [{min(grid_ps):g}, {max(grid_ps):g}]" if grid_ps else "tested price grid"
        ax.text(0.5, 0.52, f"No interior threshold price found ({statuses})\nacross {rng_txt}",
                transform=ax.transAxes, ha="center", va="center", fontsize=8.5, color=t["ink"],
                bbox={"boxstyle": "round,pad=0.4", "facecolor": t["surface"], "edgecolor": t["grid"], "alpha": 0.92})
    hunit = _cea_health_unit(R)
    ax.set_xlabel(f"Threshold λ (cost per {hunit[:-1] if hunit.endswith('s') else hunit})")
    ax.set_ylabel(f"Threshold price ({pid})")
    FS.set_axis_format(ax, "x", "money")
    FS.set_axis_format(ax, "y", "money")
    return fig, f"Threshold price ({pid})", f"Computed threshold prices at declared λ values for {pid}.", rows, "threshold price by lambda"


def _cea_evpi(R, t):
    doc, p, pdoc = _cea_art(R)
    ths = pdoc.get("thresholds") or {}
    pts = [(float(td["lambda"]), float(td["evpi"]), float(td.get("evpi_per_person", 0.0)))
           for td in ths.values() if td.get("evpi") is not None]
    if not pts:
        raise Missing("no EVPI values recorded in cost_effectiveness artifact")
    pts.sort()
    fig, ax = _cea_fig(t, 6.6, 4.0)
    ax.plot([x[0] for x in pts], [x[1] for x in pts], marker="o", color=t["cat"][0], lw=2.0)
    ax.set_xlabel("Threshold λ")
    ax.set_ylabel("Total EVPI")
    FS.set_axis_format(ax, "x", "money")
    FS.set_axis_format(ax, "y", "money")
    rows = [{"lambda": lam, "evpi": ev, "evpi_per_person": pp} for lam, ev, pp in pts]
    return fig, f"Expected value of perfect information ({p})", f"EVPI at declared decision thresholds ({p}).", rows, "EVPI across thresholds"


def _cea_switching(R, t):
    doc, p, pdoc = _cea_art(R)
    sw = [r for r in (doc.get("switching") or []) if isinstance(r.get("range"), list) and len(r["range"]) == 2]
    if not sw:
        raise Missing("no ranged switching tests recorded in cost_effectiveness artifact")
    ylabels = [
        f"{_clip(str(r['input']), 32)} [{float(r['range'][0]):g}, {float(r['range'][1]):g}]"
        for r in sw
    ]
    max_lbl = max((len(lb) for lb in ylabels), default=16)
    left_m = min(0.48, max(0.26, 0.0082 * max_lbl + 0.06))
    fig, ax = _cea_fig(t, 7.6, max(3.6, 0.58 * len(sw) + 1.6), left=left_m, right=0.95)
    rows = []
    any_flip = False
    for idx, r in enumerate(sw):
        lo, hi = sorted((float(r["range"][0]), float(r["range"][1])))
        span = hi - lo
        if span > 0:
            ax.plot([0.0, 1.0], [idx, idx], color=t["muted"], lw=4.5, solid_capstyle="round", zorder=2)
            ax.scatter([0.0, 1.0], [idx, idx], color=t["muted"], s=18, zorder=3)
        else:
            ax.scatter([0.5], [idx], color=t["muted"], s=26, zorder=3)
        flips: list[tuple[float, float]] = []
        for tid, tr in (r.get("thresholds") or {}).items():
            if tr.get("flip_lo") is not None and tr.get("flip_hi") is not None:
                flo, fhi = sorted((float(tr["flip_lo"]), float(tr["flip_hi"])))
                flips.append((flo, fhi))
                if span > 0:
                    u0 = max(0.0, min(1.0, (flo - lo) / span))
                    u1 = max(0.0, min(1.0, (fhi - lo) / span))
                    ax.plot([u0, u1], [idx, idx], color=t["cat"][0], lw=7.0, solid_capstyle="butt", zorder=4)
                    ax.scatter([u0, u1], [idx, idx], color=t["cat"][0], s=32, zorder=5)
                else:
                    ax.scatter([0.5], [idx], color=t["cat"][0], s=44, zorder=5)
                any_flip = True
        if flips:
            flo, fhi = flips[0]
            mid_u = max(0.05, min(0.95, ((0.5 * (flo + fhi) - lo) / span) if span > 0 else 0.5))
            ax.annotate(f"flip: {flo:g}–{fhi:g}", (mid_u, idx), textcoords="offset points",
                        xytext=(0, 8), ha="center", fontsize=7.5, color=t["cat"][0], fontweight="bold")
        rows.append({"test_id": r["test_id"], "input": r["input"], "lo": lo, "hi": hi,
                     "flip_lo": flips[0][0] if flips else None, "flip_hi": flips[0][1] if flips else None})
    ax.set_xlim(-0.04, 1.04)
    ax.set_xticks([0.0, 0.25, 0.5, 0.75, 1.0])
    ax.set_xticklabels(["0% (low)", "25%", "50%", "75%", "100% (high)"], fontsize=8)
    ax.set_yticks(range(len(sw)))
    ax.set_yticklabels(ylabels, fontsize=7.5)
    ax.set_ylim(-0.6, len(sw) - 0.35)
    ax.set_xlabel("Normalised position within each input's tested range"
                  + (" (switching bracket highlighted)" if any_flip else " (no switching bracket in tested ranges)"))
    return fig, "Switching-value tests", "Normalised tested ranges ([low, high] per row) with switching brackets highlighted.", rows, "CEA switching tests"


def _cea_by_package(R, t):
    doc, p, pdoc = _cea_art(R)
    plan_doc = doc.get("plan") or {}
    by_pkg = plan_doc.get("by_package") or {}
    if not by_pkg:
        raise Missing("no allocation add-on by_package summary in cost_effectiveness artifact")
    hunit = _cea_health_unit(R)
    fig, ax = _cea_fig(t, 7.2, 4.5, left=0.14)
    rows = []
    pts = []
    for idx, (pk, r) in enumerate(by_pkg.items()):
        de, dc = float(r["delta_health"]), float(r["delta_cost"])
        ax.scatter([de], [dc], s=60, color=t["cat"][idx % len(t["cat"])], zorder=4)
        pts.append((pk, de, dc))
        rows.append({"package": pk, "units": r["units"], "delta_cost": dc, "delta_health": de, "status": r["status"]})
    _place_scatter_labels(ax, pts, t, include_origin=True)
    ax.set_xlabel(f"Incremental health gained vs comparator ({hunit})")
    ax.set_ylabel("Incremental discounted cost vs comparator")
    FS.set_axis_format(ax, "x")
    FS.set_axis_format(ax, "y", "money")
    return fig, "Cost-effectiveness by package in plan", f"Incremental discounted cost against health gained ({hunit}) per allocated package.", rows, "CEA by package"


def _grid_edges(vals: list[float]):
    """Compute monotone cell edges for pcolormesh from a sorted list of >=2 grid coordinates."""
    import numpy as np
    arr = np.asarray(vals, dtype=float)
    if len(arr) < 2:
        v = float(arr[0]) if len(arr) == 1 else 0.0
        return np.array([v - 0.5, v + 0.5], dtype=float)
    mids = 0.5 * (arr[:-1] + arr[1:])
    lo = arr[0] - 0.5 * (arr[1] - arr[0])
    hi = arr[-1] + 0.5 * (arr[-1] - arr[-2])
    return np.concatenate([[lo], mids, [hi]])


def _cea_price_surface(R, t):
    import matplotlib.patches as mpatches
    from matplotlib.colors import ListedColormap
    import matplotlib.pyplot as plt
    import numpy as np

    doc, p, pdoc = _cea_art(R)
    surfs = pdoc.get("price_surfaces") or {}
    if not surfs:
        raise Missing("no 2D price_surfaces declared in cost_effectiveness artifact")
    sid, sdoc = next(iter(surfs.items()))
    th_map = sdoc.get("thresholds") or {}
    if not th_map:
        raise Missing(f"price surface {sid!r} has no threshold evaluations")
    th_items = list(th_map.items())[:3]
    xg = [float(v) for v in sdoc["x_grid"]]
    yg = [float(v) for v in sdoc["y_grid"]]
    xe = _grid_edges(xg)
    ye = _grid_edges(yg)
    all_strats = list(dict.fromkeys(
        s for _, td in th_items for row in td["chosen_grid"] for s in row
    ))
    s_idx = {s: i for i, s in enumerate(all_strats)}
    styles = _cea_strategy_styles(all_strats, t)
    colors = [styles[s]["color"] for s in all_strats] or [t["cat"][0]]
    cmap = ListedColormap(colors)

    n_panels = len(th_items)
    fig_w = 6.0 + 3.0 * n_panels
    fig, axes = plt.subplots(1, n_panels, figsize=(fig_w, 4.8), squeeze=False, sharey=True)
    fig.patch.set_facecolor(t["surface"])
    fig.subplots_adjust(left=0.09, right=0.68 if n_panels == 1 else 0.80, bottom=0.14, top=0.84, wspace=0.12)

    xb = sdoc.get("x_base_price")
    yb = sdoc.get("y_base_price")
    rows: list[dict] = []
    for k, (tid, td) in enumerate(th_items):
        ax = axes[0, k]
        FS.style(ax, t, grid="")
        grid = td["chosen_grid"]
        mat = np.array([[s_idx[s] for s in row] for row in grid], dtype=float)
        ax.pcolormesh(xe, ye, mat, cmap=cmap, vmin=-0.5, vmax=max(len(all_strats) - 0.5, 0.5),
                      shading="flat", edgecolors="none")
        if xb is not None and yb is not None and xe[0] <= float(xb) <= xe[-1] and ye[0] <= float(yb) <= ye[-1]:
            ax.axvline(float(xb), color="#111111", lw=0.9, ls="--", alpha=0.75)
            ax.axhline(float(yb), color="#111111", lw=0.9, ls="--", alpha=0.75)
            ax.scatter([float(xb)], [float(yb)], marker="*", s=80, color="#ffffff",
                       edgecolor="#111111", linewidth=0.9, zorder=5)
        lam = td.get("lambda")
        ax.set_title(f"{tid}" + (f" (${float(lam):,.0f})" if isinstance(lam, (int, float)) else ""), fontsize=9.5, pad=6)
        ax.set_xlabel(f"{sdoc['x_price']} (unit price)", fontsize=8.5)
        FS.set_axis_format(ax, "x", "money")
        if k == 0:
            ax.set_ylabel(f"{sdoc['y_price']} (unit price)", fontsize=8.5)
            FS.set_axis_format(ax, "y", "money")
        ax.tick_params(labelsize=8)
        for iy in range(len(yg)):
            for ix in range(len(xg)):
                rows.append({"surface": sid, "threshold": tid, "x": xg[ix], "y": yg[iy], "chosen": grid[iy][ix]})

    handles = [mpatches.Patch(color=colors[i], label=_clip(str(s), 30)) for i, s in enumerate(all_strats)]
    if xb is not None and yb is not None:
        handles.append(plt.Line2D([], [], marker="*", ls="--", color="#111111", markerfacecolor="#ffffff",
                                  markersize=8, lw=0.9, label=f"Base ({float(xb):g}, {float(yb):g})"))
    axes[0, -1].legend(handles=handles, title="Optimal strategy", title_fontsize=8,
                       frameon=True, framealpha=0.92, edgecolor=t["grid"], fontsize=7.5,
                       loc="upper left", bbox_to_anchor=(1.03, 1.0))
    t_lbl = ", ".join(tid for tid, _ in th_items)
    return (
        fig,
        f"Optimal strategy over {sdoc['x_price']} vs {sdoc['y_price']} ({t_lbl})",
        f"NMB-optimal strategy across true 2D price coordinates under the {p} perspective.",
        rows,
        "2D price surface",
    )


def _cea_budget_frontier(R, t):
    import numpy as np

    doc, p, pdoc = _cea_art(R)
    be = doc.get("budget_envelopes")
    if isinstance(be, dict) and (be.get("envelopes") or {}):
        envs = sorted(be["envelopes"].values(), key=lambda e: float(e["usd"]))
        caps = [float(e["usd"]) for e in envs]
        strats = list(dict.fromkeys(s for e in envs for s in (e.get("strategies") or {})))
        styles = _cea_strategy_styles(strats, t)
        fig, ax = _cea_fig(t, 8.8, 4.8, left=0.11, right=0.72)
        rows: list[dict] = []
        for s in strats:
            st = styles[s]
            xs_ok, ys_ok = [], []
            for e in envs:
                srow = (e.get("strategies") or {}).get(s) or {}
                cap_v = float(e["usd"])
                sp_v = srow.get("spend")
                feas_v = srow.get("feasible_at_cap")
                if feas_v is None:
                    feas_v = (sp_v is None) or (float(sp_v) <= cap_v * 1.01 + 1e-6)
                yv = float(srow.get("delta_health_vs_ref", 0.0))
                rows.append({"envelope": e["id"], "cap_usd": cap_v, "strategy": s,
                             "scale": srow.get("scale"), "spend": sp_v,
                             "feasible_at_cap": bool(feas_v),
                             "delta_health_vs_ref": yv if feas_v else None,
                             "mode": srow.get("scaling_mode")})
                if feas_v:
                    xs_ok.append(cap_v)
                    ys_ok.append(yv)
            if xs_ok:
                ax.plot(xs_ok, ys_ok, color=st["color"], marker=st["marker"], linestyle=st["linestyle"],
                        lw=1.8, markersize=6, label=_clip(s, 30))
        for e in envs:
            ax.axvline(float(e["usd"]), color=t["grid"], lw=0.8, ls=":", zorder=1)
        ax.set_xlabel(f"Budget envelope ({be.get('basis')}, {be.get('period')}, USD)")
        ax.set_ylabel("Health gained vs reference")
        FS.set_axis_format(ax, "x", "money")
        FS.set_axis_format(ax, "y")
        ax.legend(title="Strategy", title_fontsize=8, frameon=True, framealpha=0.92,
                  edgecolor=t["grid"], fontsize=7.5, loc="upper left", bbox_to_anchor=(1.02, 1.0))
        return (
            fig,
            f"Budget-constrained strategy comparison ({be.get('horizon_id')})",
            f"Health gained vs reference across {len(envs)} budget cap(s) ({be.get('basis')}, {be.get('period')}).",
            rows,
            "budget frontier",
        )
    horizons = doc.get("horizons") or {}
    if not horizons:
        raise Missing("no budget_envelopes or reporting_horizons in cost_effectiveness artifact")
    # Multi-horizon comparison bar chart: net annual fiscal cost across primary + secondary horizons
    h_keys = ["primary"] + list(horizons.keys())
    bi_p = (pdoc.get("budget_impact") or {}).get("by_strategy") or {}
    ref = str((pdoc.get("budget_impact") or {}).get("reference") or "")
    strats = [s for s in bi_p if s != ref]
    if not strats:
        raise Missing("no non-reference strategies for multi-horizon comparison")
    fig, ax = _cea_fig(t, 8.8, 4.8, left=0.11, right=0.72)
    x = np.arange(len(strats), dtype=float)
    w = 0.72 / max(len(h_keys), 1)
    rows = []
    for hi, hk in enumerate(h_keys):
        bi_map = bi_p if hk == "primary" else (((horizons[hk].get("perspectives") or {}).get(p) or {}).get("budget_impact") or {}).get("by_strategy") or {}
        vals = [float((bi_map.get(s) or {}).get("net_annual_vs_ref", 0.0)) for s in strats]
        ax.bar(x + (hi - 0.5 * (len(h_keys) - 1)) * w, vals, width=w * 0.9,
               color=t["cat"][hi % len(t["cat"])], label=hk)
        for s, v in zip(strats, vals):
            rows.append({"horizon": hk, "strategy": s, "net_annual_vs_ref": v})
    ax.axhline(0.0, color=t["ink"], lw=0.7)
    ax.set_xticks(x)
    ax.set_xticklabels([_clip(s, 18) for s in strats], fontsize=8, rotation=15 if len(strats) > 4 else 0)
    ax.set_ylabel("Net annual fiscal impact vs ref (USD)")
    FS.set_axis_format(ax, "y", "money")
    ax.legend(title="Horizon", title_fontsize=8, frameon=True, framealpha=0.92,
              edgecolor=t["grid"], fontsize=7.5, loc="upper left", bbox_to_anchor=(1.02, 1.0))
    return (
        fig,
        f"Multi-horizon net annual fiscal impact ({p})",
        f"Comparison of undiscounted net annual fiscal impact across horizons {h_keys}.",
        rows,
        "multi-horizon fiscal",
    )


FUNCS.update({
    "ce_frontier": _cea_frontier,
    "ce_plane": _cea_plane,
    "ceac": _cea_ceac,
    "price_grid": _cea_price_grid,
    "threshold_price": _cea_threshold_price,
    "evpi": _cea_evpi,
    "switching": _cea_switching,
    "ce_by_package": _cea_by_package,
    "price_surface": _cea_price_surface,
    "budget_frontier": _cea_budget_frontier,
})


# --------------------------------------------------------------------------- rendering
def _offset_free(fig) -> bool:
    fig.canvas.draw()
    return all(not a.xaxis.get_offset_text().get_text() and not a.yaxis.get_offset_text().get_text()
               for a in fig.axes)


def _save(fig, out_dir, name, run_dir, sources, harness: bool, t, presentation=None) -> dict:
    """Publish the PNG, SVG and provenance with no link followed, under the trusted root: the run dir in the harness,
    the operator's --out (outside the run, checked by render) offline."""
    import matplotlib.pyplot as plt
    root = run_dir if harness else out_dir
    if not harness:
        os.makedirs(out_dir, exist_ok=True)          # the operator's --out, outside the run
    png = os.path.join(out_dir, f"{name}.png")
    svg = os.path.join(out_dir, f"{name}.svg")
    _publish(png, _fig_bytes(fig, "png", dpi=FS.DPI, facecolor=t["surface"]), root)
    _publish(svg, _fig_bytes(fig, "svg", facecolor=t["surface"]), root)
    plt.close(fig)
    validate_figure(png, source_data_paths=[os.path.join(run_dir, s) for s in sources], run_dir=root)
    sp = png + ".provenance.json"
    from toolkit.analysis.artifacts import _safe_io
    sio = _safe_io()
    fd, rel = sio.anchored(sp, root)
    try:
        sc = json.loads(sio.read_nofollow(fd, rel)[0])
    finally:
        os.close(fd)
    sc.update(produced_by="harness" if harness else "harness_rerender", producer=PRODUCER,
              paths_relative_to="run_dir", png_path=os.path.relpath(png, run_dir) if harness else png,
              source_hashes={os.path.relpath(p, run_dir): h for p, h in (sc.get("source_hashes") or {}).items()})
    if not harness:
        sc["run_dir"] = run_dir
    sc["presentation"] = list(presentation or [])        # the unsigned labels/boundaries files used, with their sha
    _publish(sp, json.dumps(sc, indent=2, sort_keys=True), root)
    return {"png": png, "svg": svg}


def _check_out_outside(run_dir: str, out_dir: str) -> None:
    """An offline --out must lie outside the run dir (the run's artifacts are not modified); checked before anything
    is created or written."""
    if os.path.commonpath([os.path.realpath(out_dir), os.path.realpath(run_dir)]) == os.path.realpath(run_dir):
        raise ValueError("--out must be outside the run dir (the run's artifacts are not modified)")


def render(run_dir: str, out_dir: str | None = None, labels_overlay: dict | None = None,
           figure_data: dict | None = None, trajectories: dict | None = None, theme: str = "light",
           only=None, write_index: bool | None = None) -> dict:
    """Draw every figure that has its inputs. Returns {"figures": [entry], "not_produced": [{figure, reason}]}; with
    `out_dir` (offline) also writes <out_dir>/figures.yaml. Entries: path (run-relative in the harness), svg, table,
    title, caption, shows, sources, offset_free."""
    run_dir = os.path.abspath(run_dir)
    harness = out_dir is None
    dest = os.path.join(run_dir, "figures") if harness else os.path.abspath(out_dir)
    if not harness:
        _check_out_outside(run_dir, dest)
    t = FS.setup(theme)
    figs, notp = [], []
    try:
        R = RunData(run_dir, labels_overlay, figure_data, trajectories)
    except Missing as e:
        return {"figures": [], "not_produced": [{"figure": n, "reason": str(e)} for n in ORDER]}
    tiers = tiers_for(R.spec)
    names = [n for k in ("data_model", "simulation", "decision") for n in tiers[k]]
    if not tiers["decision"] and (not only or any(TIER_OF.get(n) == "decision" for n in only)):
        kind = deliverable_kind(R.spec)
        notp.append({"figure": "decision_figures", "tier": "decision",
                     "reason": (f"no decision figure set declared for kind {kind} (toolkit/analysis/figures.py "
                                f"DECISION_SETS)" if kind else "the spec declares no deliverable.kind; decision "
                                "figures are chosen by it (DECISION_SETS), with no default")})
    import matplotlib.pyplot as plt

    def one(name):
        got = FUNCS[name](R, t)
        fig, title, cap, rows, shows = got[:5]
        extra = got[5] if len(got) > 5 else {}
        if len(title) > TITLE_MAX:
            title = title[:TITLE_MAX - 1].rsplit(" ", 1)[0] + "…"
        FS.title(fig, title, t)
        if extra.get("credit"):
            fig.text(0.995, 0.004, extra["credit"], ha="right", va="bottom", fontsize=6.5, color=t["ink2"])
        clean = _offset_free(fig)
        sources = list(R.used) + (["decision_spec.yaml", os.path.relpath(os.path.join(run_dir, R.spec["decision_units"]["csv"]), run_dir)])
        sources = [s for s in sources if os.path.exists(os.path.join(run_dir, s))]
        files = _save(fig, dest, name, run_dir, sources, harness, t, R.presentation_record())
        table = os.path.join(dest, f"{name}.csv")
        _write_csv(table, rows, run_dir if harness else dest)
        cap = cap if len(cap) <= CAPTION_MAX else cap[:CAPTION_MAX - 1].rsplit(" ", 1)[0] + "…"
        cap += extra.pop("caption_note", "")
        rel = (lambda p: os.path.relpath(p, run_dir)) if harness else (lambda p: p)
        return dict({"figure": name, "path": rel(files["png"]), "svg": rel(files["svg"]), "table": rel(table),
                     "title": title, "caption": cap, "shows": shows, "sources": sources, "offset_free": clean,
                     "theme": theme, "tier": TIER_OF[name],
                     "group": "decision" if TIER_OF[name] == "decision" else "diagnostics",
                     "presentation": R.presentation_record()}, **extra)
    prev_drawn = _previous_figures(run_dir) if harness else set()
    for name in [n for n in names if not only or n in only]:
        R.used = []
        opened, before = set(plt.get_fignums()), _file_sigs(dest, name)
        try:
            figs.append(one(name))
        except Missing as e:
            notp.append({"figure": name, "reason": str(e), "tier": TIER_OF[name]})
            if harness and name in prev_drawn:    # hb1 fix 11 (Codex r2/r3 of #343): an earlier render's files of
                _discard(dest, name, run_dir, {end: None for end in FIG_ENDS})   # a figure not drawn now are retired
        except PresentationRefused:
            raise                       # a refused declared input is not one figure's failure: fail closed, as before
        except Exception as e:  # noqa: BLE001 -- v2 autonomy 1C-a: one figure's failure (its draw, title, save,
            # validation or table) is its own: recorded with the error, a finding by its tier (render_findings), and
            # the other figures are still drawn; it never ends the analysis
            _discard(dest, name, run_dir if harness else dest, before)
            notp.append({"figure": name, "reason": f"render failed: {type(e).__name__}: {e}"[:500],
                         "tier": TIER_OF[name], "render_failed": True})
        finally:
            for num in set(plt.get_fignums()) - opened:      # whatever this figure opened, drawn or not, is closed
                plt.close(num)
    res = {"figures": figs, "not_produced": notp, "tiers": {k: list(v) for k, v in tiers_for(R.spec).items()},
           "groups": {"decision": list(tiers_for(R.spec)["decision"]),
                      "diagnostics": [n for k in ("data_model", "simulation") for n in tiers_for(R.spec)[k]]}}
    try:
        res["overviews"] = contact_sheets(res, dest, run_dir, harness) if figs else {}
    except Exception as e:  # noqa: BLE001 - an overview is a convenience; its failure is recorded, not fatal
        res["overviews"] = {"error": f"{type(e).__name__}: {e}"}
    try:
        manifest = build_figure_manifest(res, run_dir, dest, harness, deliverable=deliverable_kind(R.spec))
        res["figure_manifest"] = manifest
        manifest_path = os.path.join(run_dir, "analysis", "figure_manifest.json") if harness else os.path.join(dest, "figure_manifest.json")
        if not harness:
            os.makedirs(dest, exist_ok=True)
        _publish(manifest_path, json.dumps(manifest, indent=2, sort_keys=True) + "\n", run_dir if harness else dest)
    except Exception as e:  # noqa: BLE001 -- figure manifest is advisory; never abort figure rendering
        res["figure_manifest"] = {"error": f"{type(e).__name__}: {e}"}
    if not harness or write_index:
        import yaml
        if not harness:
            os.makedirs(dest, exist_ok=True)
        _publish(os.path.join(dest, "figures.yaml"),
                 yaml.safe_dump({"run_dir": run_dir, "producer": PRODUCER, **res}, sort_keys=False, width=120),
                 run_dir if harness else dest)
    return res


def build_figure_manifest(
    res: dict,
    run_dir: str,
    dest: str,
    harness: bool,
    *,
    deliverable: str | None = None,
) -> dict:
    """Build a 3-tier (`data_model`, `simulation`, `decision`) figure manifest indexing every rendered PNG,
    its SVG/CSV/provenance sidecars, dimensions, caption, and SHA-256 digest for multimodal visual critique
    and sidebar gallery clients."""
    by_tier: dict[str, list[dict]] = {"data_model": [], "simulation": [], "decision": []}
    for f in res.get("figures") or []:
        tier = str(f.get("tier") or "data_model")
        if tier not in by_tier:
            by_tier[tier] = []
        rel_png = str(f.get("path") or "")
        abs_png = (
            os.path.join(run_dir, rel_png)
            if (harness and not os.path.isabs(rel_png))
            else os.path.abspath(rel_png)
        )
        w = h = None
        try:
            from PIL import Image
            with Image.open(abs_png) as im:
                w, h = int(im.width), int(im.height)
        except Exception:  # noqa: BLE001
            pass
        prov_abs = _provenance_path(abs_png)
        prov_rel = (os.path.relpath(prov_abs, run_dir) if harness else prov_abs) if os.path.exists(prov_abs) else None
        by_tier[tier].append({
            "figure": f.get("figure"),
            "tier": tier,
            "path": rel_png,
            "svg": f.get("svg"),
            "table": f.get("table"),
            "provenance": prov_rel,
            "title": f.get("title"),
            "caption": f.get("caption"),
            "shows": f.get("shows"),
            "sources": list(f.get("sources") or []),
            "offset_free": bool(f.get("offset_free", False)),
            "sha256": _hash_file(abs_png) if os.path.isfile(abs_png) else "",
            **({"width": w, "height": h} if w and h else {}),
        })
    overviews = res.get("overviews") if isinstance(res.get("overviews"), dict) else {}
    return {
        "schema": "figure_manifest/1",
        "producer": PRODUCER,
        "deliverable_kind": deliverable,
        "counts": {
            "total": sum(len(v) for v in by_tier.values()),
            **{k: len(v) for k, v in by_tier.items()},
        },
        "tiers": by_tier,
        "overviews": {k: v for k, v in overviews.items() if k in ("data_model", "simulation", "decision")},
        "not_produced": list(res.get("not_produced") or []),
    }


# --------------------------------------------------------------------------- comparison
def _run_name(d):
    b = os.path.basename(os.path.normpath(d))
    return os.path.basename(os.path.dirname(os.path.normpath(d))) if b[:4].isdigit() else b


def _compare_draw(Rs, run_dirs, out_dir, names, t) -> dict:
    """compare()'s figure, table, index and provenance (the checks are in compare)."""
    names = names or [_run_name(d) for d in run_dirs]
    if len(names) != len(Rs):
        raise ValueError("give one name per run")
    r0 = Rs[0]
    for R in Rs[1:]:
        if set(R.ids) != set(r0.ids) or R.primary != r0.primary or R.components != r0.components:
            raise ValueError(f"{R.dir}: not the same project (units, components or objective outcome differ)")
    pts = [R.art("point") for R in Rs]
    uqs = [R.art("uncertainty") for R in Rs]
    diffs = spec_differences(Rs)
    L = r0.labels
    olab = L.outcome(r0.primary)
    U = L.unit_title()
    comps = [c for c in r0.components if any(p["mix"].get(c, 0) for p in pts)]
    # packages reconciled by component set across runs (names may mean different sets in different specs)
    keyed = []
    for R, p in zip(Rs, pts):
        cnt = {}
        for name, n in (p.get("packages") or {}).items():
            cs = tuple(sorted(R.pk.get(name, ())))
            cnt[cs] = cnt.get(cs, 0) + n
        keyed.append(cnt)
    sets = sorted({cs for c in keyed for cs in c}, key=lambda cs: -sum(c.get(cs, 0) for c in keyed))
    levels = [float(u["fixed_plan"][r0.primary].get("level", 0.95)) for u in uqs]
    lvl_txt = f"{levels[0]:.0%}" if len(set(levels)) == 1 else "/".join(f"{x:.0%}" for x in levels)
    nr = len(Rs)
    row_h = 0.16 * nr + 0.12
    h1, h2, h3 = 0.36 * nr + 0.25, row_h * len(comps), row_h * len(sets)
    H = h1 + h2 + h3 + 0.6 + 3 * 0.5 + 0.35
    fig = _fig(t, 7.8, H)
    y = H - 0.6 - 0.3
    a1 = fig.add_axes([0.36, (y - h1) / H, 0.44, h1 / H])
    y -= h1 + 0.6
    a2 = fig.add_axes([0.36, (y - h2) / H, 0.6, h2 / H])
    y -= h2 + 0.6
    a3 = fig.add_axes([0.36, (y - h3) / H, 0.6, h3 / H])
    for a in (a1, a2, a3):
        FS.style(a, t, grid="x")
    rows = []
    for j, (n, p, u) in enumerate(zip(names, pts, uqs)):
        yy = nr - 1 - j
        q = u["fixed_plan"][r0.primary]
        c = t["cat"][j]
        a1.plot([q["ci_low"], q["ci_high"]], [yy, yy], color=c, lw=2.4, solid_capstyle="round")
        a1.scatter([p["averted"][r0.primary]], [yy], s=44, color=c, edgecolors=t["surface"], linewidths=1.4, zorder=3)
        a1.text(1.02, yy, f"{FS.fmt(p['averted'][r0.primary])} ({FS.fmt(q['ci_low'])}–{FS.fmt(q['ci_high'])})",
                transform=a1.get_yaxis_transform(), va="center", fontsize=7.5)
        rows.append({"run": n, "point": p["averted"][r0.primary], "ci_low": q["ci_low"], "ci_high": q["ci_high"],
                     "level": q.get("level", 0.95), "cost": p["cost_allocated"],
                     "window": json.dumps(Rs[j].spec["objective"]["horizon"]),
                     **{f"units_{c_}": p["mix"].get(c_, 0) for c_ in comps},
                     **{f"package_{'+'.join(cs) or 'none'}": keyed[j].get(cs, 0) for cs in sets}})
    a1.set_yticks(range(nr))
    a1.set_yticklabels(names[::-1], fontsize=8)
    a1.set_ylim(-0.6, nr - 0.4)
    FS.set_axis_format(a1, "x")
    a1.set_title(f"{olab} averted, point and {lvl_txt} UI", fontsize=8.5, loc="left", color=t["ink"])
    bh = 0.8 / nr
    for ax, keys, get, lab in ((a2, comps, lambda j, k: pts[j]["mix"].get(k, 0), L.component),
                               (a3, sets, lambda j, k: keyed[j].get(k, 0),
                                lambda k: textwrap.shorten(L.package(k), 44, placeholder="…"))):
        for j in range(nr):
            ys = [len(keys) - 1 - yk + ((nr - 1) / 2 - j) * bh for yk in range(len(keys))]
            ax.barh(ys, [get(j, k) for k in keys], height=bh * 0.9, color=t["cat"][j], label=names[j])
        ax.set_yticks(range(len(keys)))
        ax.set_yticklabels([lab(k) for k in keys][::-1], fontsize=7.5)
        ax.set_ylim(-0.6, len(keys) - 0.4)
        FS.set_axis_format(ax, "x", "count")
    a2.set_title(f"{U} per component", fontsize=8.5, loc="left", color=t["ink"])
    a3.set_title(f"{U} per package (matched by components)", fontsize=8.5, loc="left", color=t["ink"])
    a2.legend(loc="lower right", fontsize=7.5)
    d = [p["averted"][r0.primary] for p in pts]
    title = (f"{olab} averted: " + " vs ".join(f"{FS.fmt(x)} ({n})" for x, n in zip(d, names)))
    if diffs:
        title += f"; specs differ in {diffs[0]}" + (" and more" if len(diffs) > 1 else "")
    if len(title) > TITLE_MAX:
        title = title[:TITLE_MAX - 1].rsplit(" ", 1)[0] + "…"
    FS.title(fig, title, t)
    os.makedirs(out_dir, exist_ok=True)
    png, svg = os.path.join(out_dir, "comparison.png"), os.path.join(out_dir, "comparison.svg")
    clean = _offset_free(fig)
    _publish(png, _fig_bytes(fig, "png", dpi=FS.DPI, facecolor=t["surface"]), out_dir)   # the operator's --out
    _publish(svg, _fig_bytes(fig, "svg", facecolor=t["surface"]), out_dir)
    import matplotlib.pyplot as plt
    plt.close(fig)
    _write_csv(os.path.join(out_dir, "comparison.csv"), rows, out_dir)
    # provenance: every run's sources (absolute: the runs differ), the presentation files, the tier
    srcs = [os.path.join(R.dir, rel) for R in Rs for rel in ("decision_spec.yaml", os.path.join("analysis", "point.yaml"),
                                                             os.path.join("analysis", "uncertainty.yaml"),
                                                             os.path.join("analysis", "engine.yaml"),
                                                             os.path.relpath(os.path.join(R.dir, R.spec["decision_units"]
                                                                                          ["csv"]), R.dir))
            if os.path.exists(os.path.join(R.dir, rel))]
    srcs += [p if os.path.isabs(p) else os.path.join(R.dir, p) for R in Rs
             for p in (os.path.expanduser(str(e["path"])) for e in R.presentation_record())]
    validate_figure(png, source_data_paths=srcs, run_dir=out_dir)
    sp = png + ".provenance.json"
    sc = json.load(open(sp))
    pres = [dict(e, run=R.dir) for R in Rs for e in R.presentation_record()]
    sc.update(produced_by="harness_compare", producer=PRODUCER, tier="decision", runs=[R.dir for R in Rs],
              presentation=pres, paths_relative_to="absolute")
    _publish(sp, json.dumps(sc, indent=2, sort_keys=True), out_dir)
    cap = (f"Each run's point plan: headline with its {lvl_txt} UI over that run's declared sources, and its units per "
           f"component and per package (packages matched by their components)."
           + (" The package definitions differ between the runs; packages are matched by their components."
              if "package definitions" in diffs else "")
           + (f" The specs differ in: {', '.join(diffs)}." if diffs else
              " The specs agree on window, envelope, comparator, sources and package definitions."))
    entry = {"figure": "comparison", "path": png, "svg": svg, "table": os.path.join(out_dir, "comparison.csv"),
             "title": title, "caption": cap, "runs": [os.path.abspath(d) for d in run_dirs], "names": names,
             "spec_differences": diffs, "offset_free": clean, "group": "decision", "tier": "decision",
             "provenance": sp, "presentation": pres}
    import yaml
    _publish(os.path.join(out_dir, "figures.yaml"),
             yaml.safe_dump({"producer": PRODUCER, "figures": [entry], "not_produced": []}, sort_keys=False, width=120),
             out_dir)
    return entry


# --------------------------------------------------------------------------- CLI
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m toolkit.analysis.figures")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("render", help="re-render a run's figures from its saved artifacts into --out")
    r.add_argument("run_dir")
    r.add_argument("--out", required=True)
    r.add_argument("--labels", help="an unsigned presentation file: labels and/or boundaries (overrides the run "
                                    "dir's presentation.yaml id by id)")
    r.add_argument("--only", help="comma-separated figure names")
    r.add_argument("--figure-data", help="a figure_data YAML (its data block)")
    r.add_argument("--trajectories", help="a trajectories YAML (analysis/trajectories.yaml format)")
    r.add_argument("--theme", default="light", choices=sorted(FS.THEMES))
    c = sub.add_parser("compare", help="headline and counts side by side across runs")
    c.add_argument("run_dirs", nargs="+")
    c.add_argument("--out", required=True)
    c.add_argument("--names", help="comma-separated run names")
    c.add_argument("--labels")
    c.add_argument("--theme", default="light", choices=sorted(FS.THEMES))
    a = ap.parse_args(argv)
    import yaml
    ov = a.labels or None                       # a presentation file path; RunData loads and checks it
    if a.cmd == "compare":
        e = compare(a.run_dirs, a.out, a.names.split(",") if a.names else None, ov, a.theme)
        print(json.dumps({"comparison": e["path"]}))
        return 0
    _check_out_outside(a.run_dir, a.out)         # before --out is created or published into
    fd = yaml.safe_load(open(a.figure_data))["data"] if a.figure_data else None
    tj = yaml.safe_load(open(a.trajectories))["data"] if a.trajectories else None
    res = render(a.run_dir, a.out, ov, fd, tj, theme=a.theme, only=a.only.split(",") if a.only else None)
    print(json.dumps({"produced": [f["figure"] for f in res["figures"]], "not_produced": res["not_produced"]}, indent=1))
    return 0


# --------------------------------------------------------------------------- self-test (synthetic toy run dir)
def toy_run(d: str, n: int = 24, regions: int = 3, coords: bool = False, labels: bool = True,
            many_packages: bool = False, with_figure_data: bool = True, with_report: bool = True,
            schedule: bool = False) -> str:
    """A synthetic run dir with toy numbers (no engine, no licensed data): the spec, units and every artifact the
    figures read."""
    import random
    import yaml
    rnd = random.Random(3)
    os.makedirs(os.path.join(d, "analysis"), exist_ok=True)
    comps = ["ca", "cb", "cc", "cd"] if many_packages else ["ca", "cb"]
    hdr = "uid,zone,pop" + (",lat,lon" if coords else "") + ",tgt\n"
    with open(os.path.join(d, "units.csv"), "w") as f:
        f.write(hdr)
        for i in range(n):
            f.write(f"u{i},Z{i % regions},{1000 + 37 * i}" + (f",{5 + i * 0.1:.2f},{3 + (i % 5) * 0.4:.2f}" if coords
                                                              else "") + f",{0.1 + 0.3 * (i % 7) / 7:.4f}\n")
    spec = {"schema_version": 1, "question": "toy", "decision_maker": "toy", "decision_date": 2026,
            "engine": {"ref": "toolkit.engines.contract:ToyEngine"},
            "horizon": {"start": 0, "stop": 3},
            "decision_units": {"csv": "units.csv", "id": "uid", "region": "zone",
                               "populations": {"all": {"column": "pop", "age_groups": ["all"]}}},
            "options": {"populations": {"total": "pop"}, "components": {c: {} for c in comps},
                        "packages": {"generate": True}, "engine_map": {c: {c: 1} for c in comps},
                        "cost_items": [{"id": f"i_{c}", "component": c, "value": 1.0, "basis": "per_person"}
                                       for c in comps]},
            "objective": {"outcome": "dalys", "horizon": [1, 3], "discounting": "none"},
            "constraints": {"envelope_usd": 50000, "fixed_costs_usd": {"floor": 5000}},
            "comparator": {"package": "none", "text": "no package"}, "outcomes_reported": ["dalys", "cases"],
            "calibration": {"method": "emulator_inversion", "attribute": "x", "target_column": "tgt", "metric": "prev",
                            "target_uncertainty": {"region_sd_logit": 0.15}},
            "deliverable": {"headline": {"name": "total", "outcome": "dalys"}}}
    yaml.safe_dump(spec, open(os.path.join(d, "decision_spec.yaml"), "w"), sort_keys=False)
    if labels:      # display names live in the unsigned presentation file beside the spec (owner, 2026-11-02)
        yaml.safe_dump({"labels": {"components": {"ca": "Alpha service", "cb": "Beta service"},
                                   "parameters": {"p_eff": "Effect size"},
                                   "outcomes": {"dalys": "DALYs", "cases": "Cases"}}},
                       open(os.path.join(d, "presentation.yaml"), "w"), sort_keys=False)
    from toolkit.alloc import costs as acosts
    pk = acosts.packages(spec["options"])
    names = [k for k in pk if k != "none"]
    ids = [f"u{i}" for i in range(n)]
    plan = {u: (names[i % len(names)] if i % 9 else "none") for i, u in enumerate(ids)}

    def art(kind, data):
        yaml.safe_dump({"schema": f"analysis.{kind}/1", "produced_by": "harness", "data": data},
                       open(os.path.join(d, "analysis", f"{kind}.yaml"), "w"), sort_keys=False)
    cnt = {}
    for v in plan.values():
        cnt[v] = cnt.get(v, 0) + 1
    mix = {c: sum(c in pk[v] for v in plan.values()) for c in comps}
    art("point", {"plan": plan, "packages": cnt, "mix": dict(mix, no_package=cnt.get("none", 0)),
                  "averted": {"dalys": 1.234e7, "cases": 5.6e7}, "cost_allocated": 44000.0,
                  "solver": {"objective": 1.234e7, "status": "optimal"}})
    art("uncertainty", {"draws": 16, "seed": 1, "covers": ["engine_parameters", "calibration"], "excludes": [],
                        "label": "95% UI over engine parameters, calibration",
                        "fixed_plan": {"dalys": {"median": 1.25e7, "ci_low": 1.15e7, "ci_high": 1.36e7, "level": 0.95},
                                       "cases": {"median": 5.7e7, "ci_low": 5.1e7, "ci_high": 6.2e7, "level": 0.95}}})
    if with_report:
        cat = {f"package:{u}": {"counts": {plan[u]: 8 + (i % 9), "none": 8 - (i % 9)}, "n": 16} for i, u in
               enumerate(ids)}
        yaml.safe_dump({"categorical_outputs": cat}, open(os.path.join(d, "uncertainty_report.yaml"), "w"))
    rows = []
    for k, (nm, pt, lo, hi) in enumerate((("p_eff", 0.5, 0.3, 0.7), ("p_dur", 600.0, 480.0, 860.0),
                                          ("p_cost", 1.0, 0.8, 1.2))):
        rows.append({"name": nm, "kind": "parameter", "basis": "declared prior range", "point": pt,
                     "low": {"value": lo, "point_plan_objective": 1.234e7 - (3 - k) * 4e5, "share_units_changed": 0.02 * k},
                     "high": {"value": hi, "point_plan_objective": 1.234e7 + (3 - k) * 3e5, "share_units_changed": 0.05 * k}})
    art("sensitivity", {"rows": rows, "objective_point": 1.234e7, "outcome": "dalys"})
    art("engine", {"card": {"name": "toy"}, "parameters": [{"name": "p_eff", "units": "share"},
                                                           {"name": "p_dur", "units": "days"}]})
    art("decision_tests", {"tests": [{"test_id": "prior_range_p_eff", "verdict": "CHANGES_PLAN", "threshold_pct": 10.0,
                                      "share_pct": 30.0, "status": "run", "statement": "toy"},
                                     {"test_id": "prior_range_p_dur", "verdict": "NO_CHANGE", "threshold_pct": 10.0,
                                      "share_pct": 5.0, "status": "run", "statement": "toy"}]})
    art("calibration", {"method": "emulator_inversion", "units": {u: {"z": 0.0} for u in ids},
                        "diagnostics": {"target_logit_residual_max": 7e-5}})
    art("emulator", {"accuracy": {"cal_logit_rmse": 0.13}})
    if with_figure_data:
        regs = sorted({f"Z{i % regions}" for i in range(n)})
        art("figure_data", {
            "primary": "dalys",
            "frontier": {"envelope_usd": 50000, "fixed_costs_usd": 5000, "marginal": {"outcome_per_usd": 120.0,
                                                                                      "usd_per_outcome": 1 / 120.0},
                         "points": [{"fraction": f, "envelope_usd": 50000 * f, "objective": 1.234e7 * (1 - (1 - f) ** 2 if f <= 1 else 1 + 0.05 * (f - 1)),
                                     "cost": 45000 * f} for f in (0.25, 0.5, 0.75, 0.9, 1.0, 1.1, 1.25, 1.5)]},
            "dollars": {"envelope_usd": 50000, "fixed_costs_usd": {"floor": 5000}, "allocated_usd": 44000.0,
                        "by_component": {c: 44000.0 / len(comps) for c in comps},
                        "by_region": {r: {c: 44000.0 / len(comps) / regions for c in comps} for r in regs}},
            "by_package": {k: {"units": v, "cost": 1000.0 * v, "averted": 2.0e5 * v * (1 + 0.1 * len(k)),
                               "usd_per_outcome": 1000.0 / (2.0e5 * (1 + 0.1 * len(k))),
                               "usd_per_outcome_interval": {"ci_low": 0.004, "ci_high": 0.006, "median": 0.005}}
                           for k, v in cnt.items() if k != "none"},
            "replay": {"reproduced": True},
            "component_increment": {c: {"units": 3, "averted": 1e5, "cost": 100.0 * (1 + j), "outcome_per_usd": 1e3 / (1 + j)}
                                    for j, c in enumerate(comps)},
            "burden": {u: {"per_person": 0.002 * (1 + i % 5), "population": 1000} for i, u in enumerate(ids)},
            "calibration": None,
            "schedule": ({"status": "ok", "delivery": [1.0, 2.0], "window": [1.0, 3.0], "start": 0.0,
                          "regions": {r: {"units": n // regions, "events": [
                              {"component": "ca", "label": "past round", "kind": "history", "t0": 0.25, "t1": None,
                               "units": n // regions},
                              {"component": "ca", "label": "round", "kind": "decision", "t0": 1.25, "t1": None,
                               "units": 2},
                              {"component": "cb", "label": "season", "kind": "decision", "t0": 1.5, "t1": 1.8,
                               "units": 1},
                              {"component": "cb", "label": "routine season", "kind": "routine", "t0": 2.5, "t1": 2.8,
                               "units": n // regions}]} for r in regs}}
                         if schedule else
                         {"status": "not_offered",
                          "reason": "engine toy v1 does not offer schedule() (toolkit/engines/hooks.py)"})})
        fdp = os.path.join(d, "analysis", "figure_data.yaml")
        doc = yaml.safe_load(open(fdp))
        for pt in doc["data"]["frontier"]["points"]:
            pt["averted"] = {"dalys": pt["objective"]}
        yaml.safe_dump(doc, open(fdp, "w"), sort_keys=False)
    # tier-1 inputs: bound engine attributes (one column, one monthly profile), the emulator design, parameter
    # ranges and kinds, the drawn priors, and a derivation record
    import math as _m
    up = os.path.join(d, "units.csv")
    lines = open(up).read().splitlines()
    out = [lines[0] + ",cov," + ",".join(f"m{k:02d}" for k in range(1, 13))]
    for i, line in enumerate(lines[1:]):
        prof = [1 + 0.8 * _m.sin(2 * _m.pi * (k + i % 3) / 12) for k in range(12)]
        out.append(line + f",{0.2 + 0.6 * ((i * 5) % n) / n:.3f}," + ",".join(f"{v:.3f}" for v in prof))
    open(up, "w").write("\n".join(out) + "\n")
    sp = yaml.safe_load(open(os.path.join(d, "decision_spec.yaml")))
    sp["decision_units"]["engine_attributes"] = {"access": {"column": "cov"},
                                                 "profile": {"columns": [f"m{k:02d}" for k in range(1, 13)]},
                                                 "level": {"value": 0.5, "source": "toy assumption"}}
    sp["analysis"] = dict(sp.get("analysis") or {}, emulator={"features": ["cov"]})
    sp["deliverable"]["kind"] = "package_per_unit"
    yaml.safe_dump(sp, open(os.path.join(d, "decision_spec.yaml"), "w"), sort_keys=False)
    os.makedirs(os.path.join(d, "analysis", "batch"), exist_ok=True)
    pts = [{"point": k, "unit_id": f"u{(k * 7) % n}", "z": -1.5 + 3.0 * k / 39, "seed": 1000 + k,
            "theta": {"p_eff": 0.3 + 0.4 * ((k * 3) % 40) / 39, "p_dur": 480 + 380 * ((k * 11) % 40) / 39},
            "holdout": k % 10 == 0} for k in range(40)]
    json.dump({"points": pts, "fitted_names": ["p_eff"], "prior_names": ["p_dur"], "packages": list(pk)},
              open(os.path.join(d, "analysis", "batch", "design.json"), "w"))
    eng = yaml.safe_load(open(os.path.join(d, "analysis", "engine.yaml")))
    eng["data"]["parameters"] = [
        {"name": "p_eff", "value": 0.5, "kind": "fitted", "units": "share", "lo": 0.3, "hi": 0.7, "source": "fitted"},
        {"name": "p_dur", "value": 600.0, "kind": "fixed", "units": "days", "lo": 480.0, "hi": 860.0,
         "source": "a published review"},
        {"name": "p_cost", "value": 1.0, "kind": "scenario", "units": "", "lo": None, "hi": None, "source": "toy"}]
    yaml.safe_dump(eng, open(os.path.join(d, "analysis", "engine.yaml"), "w"), sort_keys=False)
    calp = os.path.join(d, "analysis", "calibration.yaml")
    cal = yaml.safe_load(open(calp))
    cal["data"]["units"] = {f"u{i}": {"z": -1.0 + 2.0 * i / n, "clamped": i == 5} for i in range(n)}
    yaml.safe_dump(cal, open(calp, "w"), sort_keys=False)
    rp = os.path.join(d, "uncertainty_report.yaml")
    rep = yaml.safe_load(open(rp)) if os.path.exists(rp) else {}
    rep["parameters_drawn"] = [{"name": "p_dur", "source_kind": "priors", "dist": "uniform", "range": [480.0, 860.0],
                                "source": "a published review"},
                               {"name": "p_eff", "source_kind": "engine_parameters", "dist": "uniform",
                                "range": [0.3, 0.7], "source": "fitted"}]
    yaml.safe_dump(rep, open(rp, "w"))
    os.makedirs(os.path.join(d, "data"), exist_ok=True)
    yaml.safe_dump({"derivations": [{"id": "units", "script": "data/derive/units.py",
                                     "inputs": ["data/inputs/a.csv", "data/inputs/b.csv"], "outputs": ["units.csv"],
                                     "columns": {"uses": {"data/inputs/a.csv": ["uid", "pop"],
                                                          "data/inputs/b.csv": ["cov", "m*"]},
                                                 "ignores": {"data/inputs/a.csv": {"area": "not used"}}}}]},
                   open(os.path.join(d, "data", "derivations.yaml"), "w"), sort_keys=False)
    return d


def _self_test_isolation(ok, base):
    """v2 autonomy 1C-a (items 4.1-4.5): one figure's failure is its own (not produced, a MEDIUM finding, its figure
    closed); the calibration, dollars and cost-per-outcome figures draw at the edge values that stopped them."""
    import warnings
    import matplotlib.pyplot as plt
    d = toy_run(os.path.join(base, "run_iso"))
    t = FS.setup("light")

    def attempt(f):
        try:
            return f(), None
        except Exception as e:  # noqa: BLE001 -- a failing case, not a crash of the self-test
            return None, f"{type(e).__name__}: {e}"

    def boom(R, t_):
        _fig(t_, 4, 3)                  # a figure left open by a draw that then fails
        raise ZeroDivisionError("planted")
    orig = FUNCS["dollars"]
    plt.close("all")
    FUNCS["dollars"] = boom
    try:
        res, err = attempt(lambda: render(d, os.path.join(base, "iso_a")))
    finally:
        FUNCS["dollars"] = orig
    notp = {x["figure"]: x for x in (res or {}).get("not_produced", [])}
    made = {f["figure"] for f in (res or {}).get("figures", [])}
    ok(err is None and notp.get("dollars", {}).get("render_failed") is True
       and "ZeroDivisionError" in notp["dollars"]["reason"] and {"headline", "frontier", "cost_per_outcome"} <= made
       and not notp.get("trajectories", {}).get("render_failed"),
       f"FG_ISOLATE a figure whose draw fails is not produced, with the error; the others are drawn ({err}, "
       f"{sorted(made)})")
    ok(err is None and plt.get_fignums() == [], f"FG_ISOLATE_b no figure stays open after a failed draw "
                                                 f"({plt.get_fignums()})")
    plt.close("all")
    fnd, e2 = attempt(lambda: render_findings((res or {}).get("not_produced", [])))
    ok(e2 is None and [(x["kind"], x["key"], x["severity"], x["scope_declarable"]) for x in fnd]
       == [("figure_render_failed", "dollars", "HIGH", False)] and TIER_OF["dollars"] == "decision",
       f"FG_ISOLATE_c a failed decision figure is one HIGH, non-declarable finding figure_render_failed:<figure>; "
       f"a figure without its inputs is none ({e2}, {fnd})")
    # owner decision on #293 (2026-11-20): by the figure's tier. Decision tier: HIGH, not declarable (it blocks
    # acceptance); the diagnostic and trace tiers: MEDIUM, declarable; a tier that is absent or unknown: as decision
    recs = [{"figure": n, "tier": TIER_OF[n], "reason": "x", "render_failed": True} for n in ORDER]
    fnd, e3 = attempt(lambda: {x["key"]: (x["severity"], x["scope_declarable"]) for x in render_findings(recs)})
    want = {n: (("HIGH", False) if TIER_OF[n] == "decision" else ("MEDIUM", True)) for n in ORDER}
    ok(e3 is None and fnd == want and len(set(want.values())) == 2,
       f"FG_TIER every figure's failure is HIGH and non-declarable in the decision tier, MEDIUM and declarable in "
       f"the others ({e3}, {sorted((k, v) for k, v in (fnd or {}).items() if v != want.get(k))})")
    odd = [{"figure": "a", "reason": "x", "render_failed": True},
           {"figure": "b", "tier": "no_such_tier", "reason": "x", "render_failed": True},
           {"figure": "c", "tier": None, "reason": "x", "render_failed": True}]
    fnd, e4 = attempt(lambda: [(x["severity"], x["scope_declarable"]) for x in render_findings(odd)])
    ok(e4 is None and fnd == [("HIGH", False)] * 3,
       f"FG_TIER_UNKNOWN a failed figure whose record names no tier, or one this module does not know, is HIGH and "
       f"non-declarable (fail closed) ({e4}, {fnd})")
    g = globals()
    orig_csv = g["_write_csv"]

    def bad_csv(path, rows, root):
        if os.path.basename(path) == "frontier.csv":
            raise OSError("planted")
        return orig_csv(path, rows, root)
    g["_write_csv"] = bad_csv
    out_b = os.path.join(base, "iso_b")
    try:
        res, err = attempt(lambda: render(d, out_b))
    finally:
        g["_write_csv"] = orig_csv
    notp = {x["figure"]: x for x in (res or {}).get("not_produced", [])}
    left = sorted(f for f in os.listdir(out_b) if f.startswith("frontier.")) if os.path.isdir(out_b) else None
    ok(err is None and notp.get("frontier", {}).get("render_failed") is True
       and "frontier" not in {f["figure"] for f in res["figures"]} and plt.get_fignums() == [] and left == [],
       f"FG_ISOLATE_d a failure while saving is the figure's own: not listed, no file of it left ({err}, {left})")
    plt.close("all")

    def drawn(R, f=fig_calibration):
        """(error, the first axis's upper x limit): the draw with every warning an error."""
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            got, err_ = attempt(lambda: f(R, t))
        hi = got[0].axes[0].get_xlim()[1] if got else None
        plt.close("all")
        return err_, hi
    R = RunData(d)
    for u in R.units:
        u["tgt"] = "0.97"
    e_a, hi_a = drawn(R)
    R.override["figure_data"] = dict(R.art("figure_data"), calibration={"units": {i: {"modelled": 0.96} for i in R.ids}})
    e_b, hi_b = drawn(R)
    ok(e_a is None and e_b is None and hi_a <= 1.0 and hi_b <= 1.0,
       f"FG_HIGH_PREV calibration targets near 1 draw with no invalid value and an axis that ends at 1 ({e_a}, {e_b}, "
       f"{hi_a}, {hi_b})")
    # Codex r2: with very low proportions the emulator-error band still spans the plotted values
    from matplotlib.collections import PolyCollection
    R = RunData(d)
    for u in R.units:
        u["tgt"] = "0.00005"
    R.override["figure_data"] = dict(R.art("figure_data"), calibration={"units": {i: {"modelled": 0.00005}
                                                                                  for i in R.ids}})
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        got_l, e_l = attempt(lambda: fig_calibration(R, t))
    bx = [float(x) for c in (got_l[0].axes[0].collections if got_l else []) if isinstance(c, PolyCollection)
          for pth in c.get_paths() for x in pth.vertices[:, 0]]
    hi_l = got_l[0].axes[0].get_xlim()[1] if got_l else None
    plt.close("all")
    ok(e_l is None and bx and min(bx) < 0.00005 < max(bx) <= hi_l,
       f"FG_LOW_PROP_BAND with targets far below 1e-4 the emulator-error band spans the plotted values inside the "
       f"axis ({e_l}, band {min(bx) if bx else None}-{max(bx) if bx else None}, axis end {hi_l})")
    R = RunData(d)
    R._cache[os.path.join("analysis", "calibration.yaml")] = {"data": {"method": "likelihood", "diagnostics": {
        "fit": [{"unit": i, "observed": 3.0, "expected": 2.5, "variance": None} for i in R.ids]}}}
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        got_v, e_v = attempt(lambda: fig_calibration(R, t))
    res_v = sorted({round(float(x), 6) for c in got_v[0].axes[1].collections for x in c.get_offsets()[:, 0]}) \
        if got_v else None
    plt.close("all")
    ok(e_v is None and res_v == [round(-0.5 / math.sqrt(2.5), 6)],
       f"FG_VARIANCE_NONE a fit row whose variance is recorded as null uses its expected value: every Pearson "
       f"residual is (2.5 - 3) / sqrt(2.5) ({e_v}, {res_v})")
    # Codex r1: a low proportion keeps its own axis (the floor is for a zero range only)
    lo_p, e_p = attempt(lambda: (_prop_max([0.0001, 0.00005]), _prop_max([0.0, 0.0]), _prop_max([0.5]),
                                 _prop_max([0.99])))
    ok(e_p is None and abs(lo_p[0] - 0.000106) < 1e-12 and lo_p[1] > 0 and abs(lo_p[2] - 0.53) < 1e-12
       and lo_p[3] == 1.0, f"FG_PROP_AXIS a proportion axis ends 6% above its largest value, at 1 at most, and "
                           f"above 0 when every value is 0 ({e_p}, {lo_p})")
    # Codex r1: a declared boundary input the loader cannot read at all (any error, not only its own refusals)
    # still stops the render
    R = RunData(d)
    R.pres = dict(R.pres, boundaries={"path": "planted.geojson"})

    def bad_loader(*a, **k):
        raise AttributeError("planted")
    g["load_boundaries"], orig_lb = bad_loader, g["load_boundaries"]
    try:
        _, e_g = attempt(lambda: R.geo)
    finally:
        g["load_boundaries"] = orig_lb
    ok(str(e_g).startswith("PresentationRefused"),
       f"FG_BOUNDARY_ANY_ERROR a boundary input that fails to load with any error is a refused presentation input, "
       f"never one figure's failure ({e_g})")
    R = RunData(d)
    fd = R.art("figure_data")
    R.override["figure_data"] = dict(fd, dollars=dict(fd["dollars"], envelope_usd=0.0))
    e_d, _ = drawn(R, fig_dollars)
    ok(e_d is None, f"FG_ZERO_ENVELOPE the dollars figure draws with a zero envelope ({e_d})")
    bp = {k: dict(v) for k, v in fd["by_package"].items()}
    k0 = sorted(bp)[0]
    bp[k0]["usd_per_outcome_interval"] = {"ci_low": 0.004, "ci_high": float("inf")}
    R.override["figure_data"] = dict(fd, by_package=bp)
    e_c, hi_c = drawn(R, fig_cost_per_outcome)
    ok(e_c is None and hi_c is not None and math.isfinite(hi_c),
       f"FG_AXIS_FINITE cost per outcome keeps a finite axis when an interval end is not finite ({e_c}, {hi_c})")
    # Codex r3: an interval that is not drawn is told apart from one the analysis withheld; a component whose cost
    # per outcome is not finite has no row
    R = RunData(toy_run(os.path.join(base, "run_iso4"), many_packages=True))     # four components: three rows stay
    fd = R.art("figure_data")
    bp = {k: dict(v) for k, v in fd["by_package"].items()}
    k0, k1 = sorted(bp)[:2]
    bp[k0]["usd_per_outcome_interval"] = {"ci_low": 0.004, "ci_high": float("inf")}
    bp[k1].pop("usd_per_outcome_interval", None)
    long_reason = "planted reason " + "that runs on " * 8
    bp[k1]["interval_withheld"] = {"reason": long_reason, "share_draws_nonpositive": 0.25}
    ci_ = dict(fd["component_increment"])
    c0 = sorted(ci_)[0]
    ci_[c0] = dict(ci_[c0], outcome_per_usd=1e-310)
    R.override["figure_data"] = dict(fd, by_package=bp, component_increment=ci_)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        got_m, e_m = attempt(lambda: fig_cost_per_outcome(R, t))
    cap_m = got_m[2] if got_m else ""
    drawn_c = sorted(x.get_text() for x in got_m[0].axes[1].get_yticklabels()) \
        if got_m and len(got_m[0].axes) > 1 else None
    rows_c = sorted(r["component"] for r in got_m[3] if "component" in r) if got_m else None
    plt.close("all")
    # Codex r4, r5: as published. render cuts a caption at CAPTION_MAX; the count not drawn is a caption note, added
    # after the cut, and the withheld count stays where it was
    pub, e_p2 = attempt(lambda: render(R.dir, os.path.join(base, "iso_m"), figure_data=R.override["figure_data"],
                                       only=["cost_per_outcome"]))
    cap_p = pub["figures"][0]["caption"] if pub and pub["figures"] else ""
    ok(e_m is None and e_p2 is None and " 1 intervals withheld: planted reason" in cap_m
       and "not drawn" not in cap_m and len(cap_m) > CAPTION_MAX
       and cap_p.endswith("… 1 interval not drawn: an end is not a finite number."),
       f"FG_WITHHELD_MIXED the caption counts a withheld interval and one not drawn for a non-finite end apart; "
       f"the latter is in the published caption whatever its length ({e_m}, {e_p2}, {cap_p!r})")
    keep_c = sorted(c for c in ci_ if c != c0)
    ok(e_m is None and rows_c == keep_c and drawn_c == sorted(R.labels.component(c) for c in keep_c),
       f"FG_COMPONENT_FINITE a component whose cost per outcome is not finite has no row in the plot or the table; "
       f"the others keep theirs ({e_m}, plot {drawn_c}, table {rows_c}, planted {c0})")
    # Codex r4: one component row beside three or more package rows still lays out (a decision figure)
    R = RunData(d)
    fd = R.art("figure_data")
    ci1 = dict(fd["component_increment"])
    ci1[sorted(ci1)[0]] = dict(ci1[sorted(ci1)[0]], outcome_per_usd=1e-310)
    R.override["figure_data"] = dict(fd, component_increment=ci1)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        got_1, e_1 = attempt(lambda: fig_cost_per_outcome(R, t))
    lab_1 = [x.get_text() for x in got_1[0].axes[1].get_yticklabels()] if got_1 and len(got_1[0].axes) > 1 else None
    h_1 = got_1[0].axes[1].get_position().height if lab_1 else None
    plt.close("all")
    ok(e_1 is None and len(fd["by_package"]) >= 3 and lab_1 == [R.labels.component(sorted(ci1)[1])] and h_1 > 0,
       f"FG_ONE_COMPONENT cost per outcome draws its one component row, in a panel of positive height, beside "
       f"{len(fd['by_package'])} package rows ({e_1}, {lab_1}, {h_1})")
    # Codex r4: a file whose state before the attempt could not be read is never taken for the attempt's own
    out_u = os.path.join(base, "iso_u")
    os.makedirs(out_u)
    with open(os.path.join(out_u, "x.png"), "w") as fh:
        fh.write("kept\n")
    orig_lstat = os.lstat

    def no_lstat(*a, **k):
        raise PermissionError("planted")
    os.lstat = no_lstat
    try:
        before_u, e_u = attempt(lambda: _file_sigs(out_u, "x", (".png",)))
    finally:
        os.lstat = orig_lstat
    _, e_u2 = attempt(lambda: _discard(out_u, "x", out_u, before_u))
    ok(e_u is None and e_u2 is None and os.path.exists(os.path.join(out_u, "x.png")),
       f"FG_DISCARD_UNREADABLE a file that could not be examined before the attempt is not removed, and the "
       f"clean-up raises nothing ({e_u}, {e_u2})")
    # Codex r3: a figure that fails removes only what its own attempt published, never a file already there
    out_c = os.path.join(base, "iso_c")
    os.makedirs(out_c)
    for end in (".png", ".svg", ".csv", ".png.provenance.json"):
        with open(os.path.join(out_c, "frontier" + end), "w") as fh:
            fh.write("kept\n")
    orig_save = g["_save"]

    def bad_save(fig, out_dir, name, *a, **k):
        if name == "frontier":
            raise OSError("planted: refused before any write")
        return orig_save(fig, out_dir, name, *a, **k)
    g["_save"] = bad_save
    try:
        res, err = attempt(lambda: render(d, out_c, only=["frontier", "dollars"]))
    finally:
        g["_save"] = orig_save
    kept = sorted(f for f in os.listdir(out_c) if f.startswith("frontier.")
                  and open(os.path.join(out_c, f)).read() == "kept\n")
    ok(err is None and [x["figure"] for x in res["not_produced"] if x.get("render_failed")] == ["frontier"]
       and len(kept) == 4,
       f"FG_DISCARD_OWN a figure that fails before it writes leaves the files already at its paths ({err}, {kept})")
    plt.close("all")


def _self_test() -> int:
    import hashlib
    import subprocess
    import tempfile
    import yaml
    fails = []

    def ok(c, m):
        print(("PASS " if c else "FAIL ") + m)
        if not c:
            fails.append(m)

    def tree_hash(d):
        h = hashlib.sha256()
        for root, _ds, fs in sorted(os.walk(d)):
            for f in sorted(fs):
                h.update(open(os.path.join(root, f), "rb").read())
        return h.hexdigest()

    with tempfile.TemporaryDirectory() as base:
        d = toy_run(os.path.join(base, "run1"))
        res = render(d)
        got = {f["figure"] for f in res["figures"]} | {x["figure"] for x in res["not_produced"]}
        want_f1 = {n for v in tiers_for(yaml.safe_load(open(os.path.join(d, "decision_spec.yaml"), encoding="utf-8"))).values() for n in v}
        ok(got == want_f1 and all(x["reason"] for x in res["not_produced"]),
           f"F1 every figure is produced or has a not-produced reason: {sorted(f['figure'] for f in res['figures'])} / "
           f"{[(x['figure'], x['reason'][:40]) for x in res['not_produced']]}")
        want = {"headline", "allocation_map", "stability_map", "burden_map", "calibration_fit", "frontier", "dollars",
                "cost_per_outcome", "sensitivity"}
        ok(want <= {f["figure"] for f in res["figures"]}, "F1b the toy run has the inputs of nine figures")
        np_ = {x["figure"]: x["reason"] for x in res["not_produced"]}
        ok("needs trajectory runs" in np_.get("trajectories", "") and "schedule" in np_.get("timeline", ""),
           f"F1c trajectories and timeline say why they are not produced: {np_}")
        ok(all(f["offset_free"] for f in res["figures"]), "F2 no figure shows offset notation")
        from matplotlib.ticker import FuncFormatter
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots()
        ax.plot([1.30e7, 1.32e7], [0, 1])
        FS.set_axis_format(ax, "x")
        ok(isinstance(ax.xaxis.get_major_formatter(), FuncFormatter) and FS.offset_free(ax),
           "F2b the tick formatter is figure_style.fmt")
        plt.close(fig)
        sens = open(os.path.join(d, "figures", "sensitivity.csv")).read()
        cpo = open(os.path.join(d, "figures", "cost_per_outcome.csv")).read()
        ok("Effect size" in sens and "Alpha service" in cpo and "Beta service" in cpo,
           "F3 labels come from the spec's presentation block")
        srows = list(csv.DictReader(open(os.path.join(d, "figures", "sensitivity.csv"))))
        ch = {r["name"]: r["changes_plan"] for r in srows}
        ok(ch == {"p_eff": "True", "p_dur": "False", "p_cost": "False"} and srows[0]["name"] == "p_eff",
           f"F4 plan-change markers follow the decision tests (else the share threshold); rows sorted by effect: {ch}")
        ents = {f["figure"]: f for f in res["figures"]}
        ok(all(len(f["caption"]) <= CAPTION_MAX and "\n" not in f["caption"] and len(f["title"]) <= TITLE_MAX
               for f in res["figures"]), "F5 titles are short and captions fit in two lines")
        ok(all(os.path.exists(os.path.join(d, f["path"])) and os.path.exists(os.path.join(d, f["svg"]))
               and os.path.exists(os.path.join(d, f["path"]) + ".provenance.json") for f in res["figures"]),
           "F6 PNG, SVG and the provenance sidecar per figure")
        from PIL import Image
        im = Image.open(os.path.join(d, ents["headline"]["path"]))
        dpi = round(im.info.get("dpi", (0, 0))[0])
        ok(150 <= dpi <= 200, f"F6b PNG resolution {dpi} dpi")
        sc = json.load(open(os.path.join(d, ents["frontier"]["path"]) + ".provenance.json"))
        ok(sc["produced_by"] == "harness" and "analysis/figure_data.yaml" in sc["source_hashes"],
           "F6c the sidecar records the figure's sources relative to the run dir")
        ok("by package" in ents["allocation_map"]["shows"] and "one row per" in ents["allocation_map"]["caption"],
           "F7 without coordinates the allocation map falls back to the by-region dot strip")
        d2 = toy_run(os.path.join(base, "run2"), coords=True, many_packages=True, labels=False)
        res2 = render(d2)
        e2 = {f["figure"]: f for f in res2["figures"]}
        ok("units at their coordinates" in e2["allocation_map"]["caption"]
           and "small multiples by component" in e2["allocation_map"]["shows"],
           "F8 with coordinates it is a map; with more than three packages, small multiples per component")
        ok("ca: engine ca = 1" in e2["allocation_map"]["caption"],
           "F9 without labels, ids get a readable name and a definition line")
        # offline render: the run dir is not modified, and the CLI works
        before = tree_hash(d)
        out = os.path.join(base, "out1")
        r = subprocess.run([sys.executable, "-m", "toolkit.analysis.figures", "render", d, "--out", out],
                           cwd=ROOT, capture_output=True, text=True)
        ok(r.returncode == 0 and os.path.exists(os.path.join(out, "figures.yaml")) and tree_hash(d) == before,
           f"F10 render CLI writes to --out and leaves the run dir unchanged {r.stderr[-300:]}")
        try:
            render(d, os.path.join(d, "x"))
            ok(False, "F10b --out inside the run dir is refused")
        except ValueError:
            ok(True, "F10b --out inside the run dir is refused")
        # fail closed on missing inputs
        d3 = toy_run(os.path.join(base, "run3"), with_figure_data=False, with_report=False)
        res3 = render(d3, os.path.join(base, "out3"))
        np3 = {x["figure"]: x["reason"] for x in res3["not_produced"]}
        ok({"frontier", "dollars", "cost_per_outcome", "burden_map", "stability_map", "timeline"} <= set(np3)
           and "figure_data.yaml" in np3["frontier"] and "uncertainty_report" in np3["stability_map"],
           f"F11 missing inputs give not-produced entries with the reason: {np3}")
        os.remove(os.path.join(d3, "analysis", "point.yaml"))
        res4 = render(d3, os.path.join(base, "out4"))
        ok(not any(f["figure"] == "headline" for f in res4["figures"]) and
           "point.yaml" in {x["figure"]: x["reason"] for x in res4["not_produced"]}["headline"],
           "F11b a run without its point artifact draws no headline and says why")
        # compare CLI
        d4 = toy_run(os.path.join(base, "run4"))
        pt = yaml.safe_load(open(os.path.join(d4, "analysis", "point.yaml")))
        pt["data"]["averted"]["dalys"] = 1.1e7
        yaml.safe_dump(pt, open(os.path.join(d4, "analysis", "point.yaml"), "w"))
        outc = os.path.join(base, "cmp")
        r = subprocess.run([sys.executable, "-m", "toolkit.analysis.figures", "compare", d, d4, "--out", outc,
                            "--names", "A,B"], cwd=ROOT, capture_output=True, text=True)
        idx = yaml.safe_load(open(os.path.join(outc, "figures.yaml"))) if r.returncode == 0 else {}
        ok(r.returncode == 0 and os.path.exists(os.path.join(outc, "comparison.png"))
           and "12.3M (A) vs 11M (B)" in idx["figures"][0]["title"] and idx["figures"][0]["offset_free"],
           f"F12 compare CLI renders the headline and counts across runs: {r.stderr[-300:]}")
        try:
            compare([d, d2], os.path.join(base, "cmp2"))
            ok(False, "F13 compare refuses runs of different projects")
        except ValueError as e:
            ok("not the same project" in str(e), "F13 compare refuses runs of different projects")
        d5 = toy_run(os.path.join(base, "run5"), schedule=True)
        res5 = render(d5, os.path.join(base, "out5"))
        tl = [f for f in res5["figures"] if f["figure"] == "timeline"]
        trows = list(csv.DictReader(open(tl[0]["table"]))) if tl else []
        ok(tl and "delivers in 1–2" in tl[0]["title"] and {r["kind"] for r in trows} == {"history", "decision",
                                                                                          "routine"},
           "F15 with the engine's schedule, the timeline shows history, decision and routine deliveries per region")
        resd = render(d, os.path.join(base, "dark"), theme="dark")
        ok(len(resd["figures"]) == len(res["figures"]), "F14 the dark theme renders the same set")

        # ---------------- Codex r1
        def edit(dd, kind, fn, rel=None):
            pth = os.path.join(dd, rel or os.path.join("analysis", f"{kind}.yaml"))
            doc = yaml.safe_load(open(pth))
            fn(doc["data"] if "data" in doc else doc)
            yaml.safe_dump(doc, open(pth, "w"), sort_keys=False)

        def one(dd, name, out):
            r = render(dd, os.path.join(base, out), only=[name])
            e = {f["figure"]: f for f in r["figures"]}.get(name)
            return e, {x["figure"]: x["reason"] for x in r["not_produced"]}.get(name)
        # P1-1: no fabricated fit; the title follows the actual residuals and clamping
        e, _ = one(d, "calibration_fit", "c1")
        ok(e and e.get("panels") == ["targets"] and "exactly" not in e["title"] and "reproduces" not in e["title"],
           f"F16 without modelled values the fit panel is withheld and nothing claims a fit: {e and e['title']}")
        dc = toy_run(os.path.join(base, "runc"))
        ids = [f"u{i}" for i in range(24)]
        edit(dc, "figure_data", lambda x: x.update(calibration={"metric": "prev", "units": {
            u: {"target": 0.1 + 0.3 * (i % 7) / 7, "modelled": 0.1 + 0.3 * (i % 7) / 7 + (0.05 if i == 3 else 0.0)}
            for i, u in enumerate(ids)}}))
        edit(dc, "calibration", lambda x: x["diagnostics"].update(clamped_units=2))
        e, _ = one(dc, "calibration_fit", "c2")
        ok(e and e.get("panels") == ["fit", "residuals"] and "2 clamped" in e["title"] and "exactly" not in e["title"],
           f"F16b with modelled values the title states the largest residual and the clamped units: {e and e['title']}")
        # P1-4 and P2-8: the frontier plots solved points only, on outcome averted
        df = toy_run(os.path.join(base, "runf"))
        edit(df, "figure_data", lambda x: (x["frontier"].update(infeasible=[{"fraction": 0.25, "reason": "infeasible"}]),
                                           [pt.update(averted={"dalys": pt["objective"]}, objective=2 * pt["objective"])
                                            for pt in x["frontier"]["points"]]))
        fdd = yaml.safe_load(open(os.path.join(df, "analysis", "figure_data.yaml")))["data"]
        xs, ys = _frontier_xy(fdd["frontier"], "dalys")
        ok(len(xs) == len(fdd["frontier"]["points"]) and 0.0 not in ys
           and ys == [pt["averted"]["dalys"] for pt in fdd["frontier"]["points"]],
           "F17 the frontier draws only solved points (no unsolved origin), on outcome averted (F20)")
        e, _ = one(df, "frontier", "f1")
        ok(e and "infeasible" in e["caption"], f"F17b infeasible envelopes are named in the caption: {e and e['caption']}")
        # P1-5: a plan that spends nothing
        dz = toy_run(os.path.join(base, "runz"))
        edit(dz, "figure_data", lambda x: x["dollars"].update(allocated_usd=0.0, by_component={"ca": 0.0, "cb": 0.0},
                                                               by_region={r: {"ca": 0.0, "cb": 0.0} for r in
                                                                          ("Z0", "Z1", "Z2")}))
        e, why = one(dz, "dollars", "z1")
        ok(e and "unspent" in e["title"], f"F18 a zero-spend plan draws fixed costs and unspent funds: {e or why}")
        # P1-7: stale trajectories are not plotted
        dt = toy_run(os.path.join(base, "runt"))
        tj = {"schema": "analysis.trajectories/1", "inputs": {"analysis/point.yaml": "0" * 64}, "data": {
            "status": "ok", "engine": {"name": "toy"}, "sample": {"Z0": ["u0"]}, "per_region": 1, "seeds": 1,
            "metrics": ["prev"], "metric_info": {"prev": {"label": "prevalence", "units": "share"}},
            "delivery": [1.0, 2.0], "window": [1.0, 3.0], "calibration_metric": "prev",
            "series": {"total": {"t": [0.0, 1.0], "arms": {"comparator": {"prev": [0.5, 0.5]},
                                                            "plan": {"prev": [0.5, 0.4]}}, "target": {}},
                       "regions": {}}}}
        yaml.safe_dump(tj, open(os.path.join(dt, "analysis", "trajectories.yaml"), "w"))
        e, why = one(dt, "trajectories", "t1")
        ok(e is None and why and "stale" in why, f"F19 trajectories computed from other inputs are not plotted: {why}")
        # P2-11: every component counts in the dollars summary
        d9 = toy_run(os.path.join(base, "run9"), labels=False)     # its components are replaced below
        comps9 = [f"k{j}" for j in range(9)]
        edit(d9, "figure_data", lambda x: x["dollars"].update(
            allocated_usd=900.0, by_component={c: 100.0 for c in comps9},
            by_region={r: {c: 100.0 / 3 for c in comps9} for r in ("Z0", "Z1", "Z2")}))
        sp9 = yaml.safe_load(open(os.path.join(d9, "decision_spec.yaml")))
        sp9["options"]["components"] = {c: {} for c in comps9}
        yaml.safe_dump(sp9, open(os.path.join(d9, "decision_spec.yaml"), "w"), sort_keys=False)
        edit(d9, "point", lambda x: x.update(mix={c: 3 for c in comps9}))
        e, why = one(d9, "dollars", "d9")
        rows9 = list(csv.DictReader(open(e["table"]))) if e else []
        allrow = [r for r in rows9 if r.get("region") == "ALL"]
        ok(e and allrow and all(float(allrow[0][c]) == 100.0 for c in comps9) and "11%" in e["title"],
           f"F21 the dollars summary covers all nine components: {e and e['title']} {why}")
        # P2-12: free, harmful and undefined packages are shown, not dropped
        dp = toy_run(os.path.join(base, "runp"))

        def pk_edit(x):
            ks = sorted(x["by_package"])
            x["by_package"][ks[0]].update(cost=0.0, usd_per_outcome=0.0)
            x["by_package"][ks[1]].update(averted=-5.0, usd_per_outcome=None, usd_per_outcome_interval=None)
            x["by_package"][ks[2]].update(averted=0.0, usd_per_outcome=None, usd_per_outcome_interval=None)
        edit(dp, "figure_data", pk_edit)
        e, why = one(dp, "cost_per_outcome", "p1")
        st = {r.get("status") for r in csv.DictReader(open(e["table"]))} if e else set()
        ok(e and {"free", "harmful", "undefined"} <= st, f"F22 free, harmful and undefined packages are shown: {st} {why}")
        # P2-13: verdict, share and threshold from one calculation
        ds = toy_run(os.path.join(base, "runs"))
        edit(ds, "decision_tests", lambda x: x["tests"][0].update(share_pct=30.0, threshold_pct=25.0))
        sps = yaml.safe_load(open(os.path.join(ds, "decision_spec.yaml")))
        sps["analysis"] = {"share_threshold": 0.04}
        yaml.safe_dump(sps, open(os.path.join(ds, "decision_spec.yaml"), "w"), sort_keys=False)
        e, _ = one(ds, "sensitivity", "s1")
        sr = {r["name"]: r for r in csv.DictReader(open(e["table"]))}
        ok(float(sr["p_eff"]["share_units_changed"]) == 0.30 and float(sr["p_eff"]["threshold"]) == 0.25
           and float(sr["p_cost"]["threshold"]) == 0.04 and sr["p_cost"]["changes_plan"] == "True",
           f"F23 each marker's verdict, share and threshold come from one source: "
           f"{[(k, v['share_units_changed'], v['threshold'], v['changes_plan']) for k, v in sr.items()]}")
        # P2-14: package definitions that differ across runs are reconciled and disclosed
        dk = toy_run(os.path.join(base, "runk"))
        spk = yaml.safe_load(open(os.path.join(dk, "decision_spec.yaml")))
        spk["options"]["packages"] = {"none": [], "ca": ["cb"], "cb": ["ca"], "ca+cb": ["ca", "cb"]}
        yaml.safe_dump(spk, open(os.path.join(dk, "decision_spec.yaml"), "w"), sort_keys=False)
        ek = compare([d, dk], os.path.join(base, "cmpk"), names=["A", "K"])
        ok("package definitions differ" in ek["caption"], f"F24 differing package definitions are disclosed: {ek['caption']}")
        # P2-15: the stored interval level, not a hardcoded 95%
        dl = toy_run(os.path.join(base, "runl"))
        edit(dl, "uncertainty", lambda x: [v.update(level=0.9) for v in x["fixed_plan"].values()])
        edit(dl, "figure_data", lambda x: x["replay"].update(level=0.9))
        rl = render(dl, os.path.join(base, "l1"), only=["headline", "cost_per_outcome"])
        el = {f["figure"]: f for f in rl["figures"]}
        el2 = compare([dl, dl], os.path.join(base, "cmpl"), names=["X", "Y"])
        ok("90% UI" in el["headline"]["title"] and "90%" in el["cost_per_outcome"]["caption"]
           and "95%" not in el["cost_per_outcome"]["caption"] and "90%" in el2["caption"] and "95%" not in el2["caption"],
           "F25 interval levels come from the stored artifacts")
        # ---------------- owner: three tiers (data and model, simulation, decision)
        rt = render(d, os.path.join(base, "tiers"))
        idx_t = yaml.safe_load(open(os.path.join(base, "tiers", "figures.yaml")))
        ent_t = {f["figure"]: f for f in rt["figures"]}
        np_t = {x["figure"]: x for x in rt["not_produced"]}
        ok(all(f.get("tier") in ("data_model", "simulation", "decision") for f in rt["figures"])
           and all(x.get("tier") in ("data_model", "simulation", "decision") for x in rt["not_produced"])
           and set(idx_t.get("tiers") or {}) == {"data_model", "simulation", "decision"},
           "TT1 every figure and not-produced entry records its tier; figures.yaml lists the three tiers")
        want1 = {"data_coverage", "unit_attributes", "parameters", "calibration_fit", "design_coverage"}
        ok(want1 <= {n for n, f in ent_t.items() if f["tier"] == "data_model"},
           f"TT2 tier 1 (data and model) is drawn from the run's own inputs: "
           f"{sorted(n for n, f in ent_t.items() if f['tier'] == 'data_model')} / "
           f"{ {k: v['reason'][:60] for k, v in np_t.items() if v['tier'] == 'data_model'} }")
        cov = list(csv.DictReader(open(ent_t["data_coverage"]["table"]))) if "data_coverage" in ent_t else []
        ok(any(r.get("attribute") == "profile" and "m01" in (r.get("binding") or "") for r in cov)
           and any(r.get("input") == "data/inputs/b.csv" for r in cov),
           "TT2b data coverage lists each bound attribute's binding and each staged input's columns")
        pr = list(csv.DictReader(open(ent_t["parameters"]["table"]))) if "parameters" in ent_t else []
        ok({r["name"]: r["kind"] for r in pr if r.get("name")}.items() >= {"p_eff": "fitted", "p_dur": "prior"}.items(),
           f"TT2c parameters show fitted against prior-drawn values with their ranges: {pr[:3]}")
        # a spec-declared engine parameter value (toolkit/spec/engine_parameters.py): shown as "spec value", with
        # the card value it replaces marked, even when the card gives the parameter no range
        import shutil
        dsv = os.path.join(base, "run_spec_value")
        shutil.copytree(d, dsv)
        edit(dsv, "engine", lambda x: x.update(spec_values={"p_cost": {
            "value": 2.0, "units": "", "card_value": 1.0, "card_range": None, "outside_card_range": False,
            "source": "toy source", "reason": "toy reason", "uncertainty": "held fixed at the spec value"}}))
        rsv = render(dsv, os.path.join(base, "spec_value"), only=["parameters"])
        esv = {f["figure"]: f for f in rsv["figures"]}.get("parameters") or {}
        prs = {x["name"]: x for x in csv.DictReader(open(esv["table"]))} if esv else {}
        ok(prs.get("p_cost", {}).get("kind") == "spec value" and float(prs["p_cost"]["value"]) == 2.0
           and float(prs["p_cost"]["card_value"]) == 1.0 and "spec value" in esv.get("caption", "")
           and prs.get("p_eff", {}).get("kind") == "fitted",
           f"TT2e a spec value is shown as such, with the card value it replaces: {prs.get('p_cost')}")
        # review round 2 (R2-5): a spec value drawn over its own range keeps that range apart from the card's
        edit(dsv, "engine", lambda x: x.update(spec_values={"p_dur": {
            "value": 300.0, "units": "days", "card_value": 600.0, "card_range": [480.0, 860.0],
            "outside_card_range": True, "source": "toy source", "reason": "toy reason",
            "uncertainty": "drawn over [250, 350] (uniform)"}}))
        edit(dsv, None, lambda x: x.update(parameters_drawn=[
            {"name": "p_dur", "source_kind": "priors", "dist": "uniform", "range": [250.0, 350.0], "source": "toy"}]),
             rel="uncertainty_report.yaml")
        rsv = render(dsv, os.path.join(base, "spec_value2"), only=["parameters"])
        esv = {f["figure"]: f for f in rsv["figures"]}.get("parameters") or {}
        prs = {x["name"]: x for x in csv.DictReader(open(esv["table"]))} if esv else {}
        pd_ = prs.get("p_dur", {})
        ok(pd_.get("kind") == "spec value" and pd_.get("card_lo") == "480.0" and pd_.get("card_hi") == "860.0"
           and pd_.get("draw_lo") == "250.0" and pd_.get("draw_hi") == "350.0",
           f"TT2f the card range and the spec value's own uncertainty range are kept apart: {pd_}")
        dsg = ent_t.get("design_coverage") or {}
        ok(dsg and "40 design points" in dsg.get("caption", ""), f"TT2d design coverage counts the design points: {dsg}")
        sim = {"timeline", "trajectories", "burn_in", "seasonality", "stochastic_noise"}
        ok(sim <= {n for n, x in np_t.items() if x["tier"] == "simulation"}
           and "run_series" in np_t["burn_in"]["reason"] and "trajectory" in np_t["stochastic_noise"]["reason"],
           f"TT3 tier 2 figures without their inputs are not produced, each with its reason: "
           f"{ {k: np_t[k]['reason'][:50] for k in sim if k in np_t} }")
        ok("decision_tests" in ent_t and ent_t["decision_tests"]["tier"] == "decision"
           and "1 of 2" in ent_t["decision_tests"]["title"],
           f"TT4 the decision tests are a decision figure: {ent_t.get('decision_tests', {}).get('title')}")
        ov = idx_t.get("overviews") or {}
        ok(all(os.path.exists(ov.get(k, "")) for k in ("data_model", "decision")),
           f"TT5 one overview contact sheet per tier with figures: {ov}")
        du = toy_run(os.path.join(base, "runu"))
        spu = yaml.safe_load(open(os.path.join(du, "decision_spec.yaml")))
        spu["deliverable"]["kind"] = "threshold_rule"
        yaml.safe_dump(spu, open(os.path.join(du, "decision_spec.yaml"), "w"), sort_keys=False)
        ru = render(du, os.path.join(base, "unk"))
        npu = [x for x in ru["not_produced"] if x["tier"] == "decision"]
        ok(not [f for f in ru["figures"] if f["tier"] == "decision"] and npu
           and "no decision figure set declared for kind threshold_rule" in npu[0]["reason"],
           f"TT6 an undeclared deliverable kind gets no decision figures and says why: {npu}")
        # ---------------- owner: unsigned presentation file (labels, boundaries)
        sc = json.load(open(os.path.join(d, ents["sensitivity"]["path"]) + ".provenance.json"))
        ok((sc.get("presentation") or [{}])[0].get("path") == "presentation.yaml"
           and len((sc.get("presentation") or [{}])[0].get("sha256") or "") == 64,
           f"PL1 each figure's provenance records the presentation file and its sha: {sc.get('presentation')}")
        dm = toy_run(os.path.join(base, "runm"))
        open(os.path.join(dm, "presentation.yaml"), "w").write("labels: [not, a, mapping]\n")
        try:
            render(dm, os.path.join(base, "m1"))
            ok(False, "PL2 a malformed presentation file fails closed")
        except ValueError as e:
            ok("presentation.yaml" in str(e), f"PL2 a malformed presentation file fails closed: {e}")
        open(os.path.join(dm, "presentation.yaml"), "w").write("labels:\n  components: {zz: Zed}\n")
        try:
            render(dm, os.path.join(base, "m2"))
            ok(False, "PL2b labels for ids the spec does not have fail closed")
        except ValueError as e:
            ok("zz" in str(e), f"PL2b labels for ids the spec does not have fail closed: {e}")
        ovp = os.path.join(base, "over.yaml")
        yaml.safe_dump({"labels": {"components": {"ca": "Overlay A"}}}, open(ovp, "w"))
        r = subprocess.run([sys.executable, "-m", "toolkit.analysis.figures", "render", d, "--out",
                            os.path.join(base, "ov"), "--labels", ovp, "--only", "cost_per_outcome"],
                           cwd=ROOT, capture_output=True, text=True)
        cpo2 = open(os.path.join(base, "ov", "cost_per_outcome.csv")).read() if r.returncode == 0 else ""
        ok("Overlay A" in cpo2 and "Beta service" in cpo2,
           f"PL3 a --labels file overrides the run dir's presentation file, id by id: {r.stderr[-200:]}")

        # boundaries: GeoJSON polygons matched to units directly or through a crosswalk
        def geo(dd, ids, extra=2, key="code"):
            feats = []
            for k, u in enumerate(ids + [f"ctx{j}" for j in range(extra)]):
                x0, y0 = (k % 6) * 1.0, (k // 6) * 1.0
                ring = [[x0, y0], [x0 + 1, y0], [x0 + 1, y0 + 1], [x0, y0 + 1], [x0, y0]]
                gtype, coords = (("MultiPolygon", [[ring]]) if k % 2 else ("Polygon", [ring]))
                feats.append({"type": "Feature", "properties": {key: f"S-{u}"},
                              "geometry": {"type": gtype, "coordinates": coords}})
            json.dump({"type": "FeatureCollection", "features": feats}, open(os.path.join(dd, "b.geojson"), "w"))
        db = toy_run(os.path.join(base, "runb"))
        uids = [f"u{i}" for i in range(24)]
        geo(db, uids)
        with open(os.path.join(db, "xw.csv"), "w") as fh:
            fh.write("uid,code\n" + "".join(f"{u},S-{u}\n" for u in uids[1:]))      # u0 has no polygon
        pres = yaml.safe_load(open(os.path.join(db, "presentation.yaml")))
        pres["boundaries"] = {"path": "b.geojson", "feature_id": "code", "credit": "Boundaries: toy (CC0)",
                              "crosswalk": {"path": "xw.csv", "unit_id": "uid", "feature_id": "code"}}
        yaml.safe_dump(pres, open(os.path.join(db, "presentation.yaml"), "w"))
        rb = render(db, os.path.join(base, "bmap"), only=["allocation_map", "stability_map", "burden_map"])
        eb = {f["figure"]: f for f in rb["figures"]}
        ok(set(eb) == {"allocation_map", "stability_map", "burden_map"}
           and all(f.get("layout") == "boundaries" and f.get("unmatched") == ["u0"]
                   and "u0" in f["caption"] and f.get("credit") == "Boundaries: toy (CC0)" for f in eb.values())
           and all(f.get("context_features") == 3 for f in eb.values()),     # 2 context + the one u0 is not mapped to
           f"BD1 with a boundary file and crosswalk the maps draw polygons, list unmatched units, credit the source and "
           f"draw context features: {[(k, v.get('layout'), v.get('unmatched'), v.get('context_features')) for k, v in eb.items()]}")
        db2 = toy_run(os.path.join(base, "runb2"))
        geo(db2, uids, key="uid_prop")
        sp2 = yaml.safe_load(open(os.path.join(db2, "presentation.yaml")))
        lines = open(os.path.join(db2, "units.csv")).read().splitlines()
        open(os.path.join(db2, "units.csv"), "w").write("\n".join([lines[0]] + [ln.replace(f"{ln.split(',')[0]},",
                                                                                         f"S-{ln.split(',')[0]},", 1)
                                                                             for ln in lines[1:]]) + "\n")
        edit(db2, "point", lambda x: x.update(plan={f"S-{k}": v for k, v in x["plan"].items()}))
        sp2["boundaries"] = {"path": "b.geojson", "feature_id": "uid_prop"}
        yaml.safe_dump(sp2, open(os.path.join(db2, "presentation.yaml"), "w"))
        e2b, why = one(db2, "allocation_map", "bmap2")
        ok(e2b and e2b.get("layout") == "boundaries" and e2b.get("unmatched") == [],
           f"BD2 without a crosswalk the unit id matches the feature property directly: {e2b and e2b.get('unmatched')} {why}")
        open(os.path.join(db, "b.geojson"), "w").write("{\"type\": \"FeatureCollection\", \"features\": [{}]}")
        try:
            render(db, os.path.join(base, "bmap3"), only=["allocation_map"])
            ok(False, "BD3 a malformed boundary file fails closed")
        except ValueError as e:
            ok("b.geojson" in str(e), f"BD3 a malformed boundary file fails closed: {e}")
        # ---------------- Codex r2
        def bnd_run(name, xw_rows=None, feats=None, crs=None, union=False):
            dd = toy_run(os.path.join(base, name))
            geo(dd, uids)
            if feats is not None or crs is not None:
                g = json.load(open(os.path.join(dd, "b.geojson")))
                if feats is not None:
                    feats(g["features"])
                if crs is not None:
                    g["crs"] = {"type": "name", "properties": {"name": crs}}
                json.dump(g, open(os.path.join(dd, "b.geojson"), "w"))
            bd = {"path": "b.geojson", "feature_id": "code"}
            if xw_rows is not None:
                with open(os.path.join(dd, "xw.csv"), "w") as fh:
                    fh.write("uid,code\n" + "".join(f"{u},{c}\n" for u, c in xw_rows))
                bd["crosswalk"] = dict({"path": "xw.csv", "unit_id": "uid", "feature_id": "code"},
                                       **({"union": True} if union else {}))
            pr = yaml.safe_load(open(os.path.join(dd, "presentation.yaml")))
            pr["boundaries"] = bd
            yaml.safe_dump(pr, open(os.path.join(dd, "presentation.yaml"), "w"))
            return dd
        base_rows = [(u, f"S-{u}") for u in uids]
        for label, rows, needle in (
                ("BD4 a unit mapped to two features is refused, naming the unit (P1-1)",
                 base_rows + [("u1", "S-u2")], "u1"),
                ("BD4b two units mapped to one feature are refused, naming both (P1-1)",
                 [r for r in base_rows if r[0] != "u2"] + [("u2", "S-u1")], "u2")):
            dd = bnd_run("bx" + label[2:4].strip(), rows)
            try:
                render(dd, os.path.join(base, "bx" + label[:4].strip()), only=["burden_map"])
                ok(False, label)
            except ValueError as e:
                ok(needle in str(e) and "u1" in str(e), f"{label}: {e}")
        dd = bnd_run("bxu", [r for r in base_rows if r[0] != "u2"] + [("u1", "S-u2")], union=True)
        try:
            render(dd, os.path.join(base, "bxu_o"), only=["burden_map"])
            ok(False, "BD4c a declared crosswalk.union is refused: unions are not supported (focused check of #131)")
        except ValueError as e:
            ok("not supported" in str(e), f"BD4c a declared crosswalk.union is refused: unions are not supported "
                                         f"(focused check of #131): {e}")
        dd = bnd_run("bxe", base_rows, feats=lambda fs: fs[3].update(geometry={"type": "MultiPolygon",
                                                                              "coordinates": []}))
        ee, why = one(dd, "burden_map", "bxe_o")
        ok(ee and "u3" in ee.get("unmatched", []), f"BD5 a unit whose feature is an empty MultiPolygon is unmatched: "
                                                 f"{ee and ee.get('unmatched')} {why}")
        for label, kw, needle in (("BD6 a projected CRS is refused (P2-9)", {"crs": "EPSG:3857"}, "CRS"),
                                  ("BD6b coordinates outside the geographic range are refused",
                                   {"feats": lambda fs: fs[0]["geometry"].update(coordinates=[[[5e5, 4e6], [5e5 + 1, 4e6],
                                                                                              [5e5 + 1, 4e6 + 1],
                                                                                              [5e5, 4e6]]],
                                                                                 type="Polygon")}, "geographic")):
            dd = bnd_run("bxc" + label[3:5].strip(), base_rows, **kw)
            try:
                render(dd, os.path.join(base, "bxc_o" + label[3:5].strip()), only=["burden_map"])
                ok(False, label)
            except ValueError as e:
                ok(needle in str(e), f"{label}: {e}")
        dd = bnd_run("bxg", base_rows, crs="urn:ogc:def:crs:OGC:1.3:CRS84")
        eg, why = one(dd, "burden_map", "bxg_o")
        ok(eg is not None, f"BD6c CRS84 is accepted: {why}")
        # BD7 (one loader, #131): figures read boundaries with toolkit/spec/geometry.py; a hole is cut out of the fill
        dd = bnd_run("bxh", base_rows, feats=lambda fs: fs[4]["geometry"].update(
            type="Polygon", coordinates=[[[4, 0], [5, 0], [5, 1], [4, 1], [4, 0]],
                                         [[4.25, 0.25], [4.75, 0.25], [4.75, 0.75], [4.25, 0.75], [4.25, 0.25]]]))
        from toolkit.spec import geometry as _GEO
        cfg = _GEO.presentation_boundaries(dd)[0]
        B7 = load_boundaries(cfg, uids, lambda i: "r", dd)
        part = B7["units"]["u4"][0]
        import matplotlib.pyplot as _plt
        from matplotlib.collections import PatchCollection as _PC
        from matplotlib.patches import PathPatch as _PP
        f7, a7 = _plt.subplots(figsize=(1, 1), dpi=100)
        a7.add_collection(_PC([_PP(_part_path(part))], facecolors=["black"], edgecolors="none"))
        a7.set_xlim(4, 5)
        a7.set_ylim(0, 1)
        a7.axis("off")
        f7.subplots_adjust(0, 0, 1, 1)
        f7.canvas.draw()
        px = __import__("numpy").asarray(f7.canvas.buffer_rgba())
        _plt.close(f7)
        eh, why = one(dd, "burden_map", "bxh_o")
        ok(len(part) == 2 and min(px[50, 50][:3]) > 200 and max(px[90, 10][:3]) < 30   # hole: background; fill: black
           and eh is not None,
           f"BD7 a polygon's hole is kept and cut out of its fill; the map renders ({len(part)} rings) {why}")
        # P1-5: every tested range is kept; a plan-changing range is never dropped
        dr = toy_run(os.path.join(base, "runr"))

        def many(x):
            x["rows"] = [{"name": f"q{k:02d}", "kind": "parameter", "basis": "declared prior range", "point": 1.0,
                          "low": {"value": 0.9, "point_plan_objective": 1.234e7 - (16 - k) * 1e5,
                                  "share_units_changed": 0.5 if k == 15 else 0.0},
                          "high": {"value": 1.1, "point_plan_objective": 1.234e7 + (16 - k) * 1e5,
                                   "share_units_changed": 0.0}} for k in range(16)]
        edit(dr, "sensitivity", many)
        er, _ = one(dr, "sensitivity", "r1")
        srows = list(csv.DictReader(open(er["table"]))) if er else []
        ok(len(srows) == 16 and {r["name"]: r["changes_plan"] for r in srows}.get("q15") == "True",
           f"F28 all 16 ranges are kept, including the only plan-changing one with the smallest effect: {len(srows)}")
        # P2-6: an explicit deliverable kind is required, and compare() applies the gate
        dk2 = toy_run(os.path.join(base, "runk2"))
        spk2 = yaml.safe_load(open(os.path.join(dk2, "decision_spec.yaml")))
        spk2["deliverable"].pop("kind", None)
        yaml.safe_dump(spk2, open(os.path.join(dk2, "decision_spec.yaml"), "w"), sort_keys=False)
        rk2 = render(dk2, os.path.join(base, "k2o"))
        nk2 = [x for x in rk2["not_produced"] if x["tier"] == "decision"]
        ok(not [f for f in rk2["figures"] if f["tier"] == "decision"] and nk2
           and "deliverable.kind" in nk2[0]["reason"],
           f"F29 a spec without deliverable.kind gets no decision figures and says why: {nk2[:1]}")
        try:
            compare([du, du], os.path.join(base, "cmpu"))
            ok(False, "F30 compare refuses a kind with no declared comparison")
        except ValueError as e:
            ok("threshold_rule" in str(e), f"F30 compare refuses a kind with no declared comparison: {e}")
        try:
            compare([d, d4], os.path.join(d4, "analysis", "cmp"))
            ok(False, "F33 compare refuses an output dir inside a source run (P2-14)")
        except ValueError as e:
            ok("inside" in str(e), f"F33 compare refuses an output dir inside a source run: {e}")
        # P2-15: the comparison carries provenance from every run, the presentation record and the tier
        scc = json.load(open(os.path.join(outc, "comparison.png.provenance.json"))) \
            if os.path.exists(os.path.join(outc, "comparison.png.provenance.json")) else {}
        srcs = list((scc.get("source_hashes") or {}))
        ok(any(os.path.join("run1", "analysis", "point.yaml") in x for x in srcs)
           and any(os.path.join("run4", "analysis", "point.yaml") in x for x in srcs)
           and scc.get("tier") == "decision" and scc.get("presentation") is not None,
           f"F34 the comparison's provenance lists every run's sources, the presentation files and the tier: {srcs[:4]}")
        # P2-7: the presentation, boundary and crosswalk files are in each figure's checked provenance
        scb = json.load(open(os.path.join(base, "bmap", "burden_map.png.provenance.json")))
        kinds_b = {x.get("kind") for x in scb.get("presentation") or []}
        ok(kinds_b >= {"presentation", "boundaries", "crosswalk"},
           f"F31 map provenance records the presentation, boundary and crosswalk files: {kinds_b}")
        open(os.path.join(db, "xw.csv"), "a").write("\n")
        ok(presentation_findings(db, scb) and any("xw.csv" in f for f in presentation_findings(db, scb)),
           "F31b a changed crosswalk is found when the figure's provenance is checked")
        # ---- Codex r3 P2: in-run boundary and crosswalk files are recorded relative to the run (a moved run checks
        # clean); external files stay absolute
        d35 = bnd_run("bx35", base_rows)
        r35 = render(d35, os.path.join(base, "bmap35"), only=["burden_map"])
        sc35 = json.load(open(os.path.join(base, "bmap35", "burden_map.png.provenance.json"))) if r35["figures"] else {}
        bpaths = {x.get("kind"): x.get("path") for x in sc35.get("presentation") or []}
        ok(bpaths.get("boundaries") == "b.geojson" and bpaths.get("crosswalk") == "xw.csv",
           f"F35 in-run boundary and crosswalk files are recorded relative to the run: {bpaths}")
        moved35 = d35 + "_moved"
        os.rename(d35, moved35)
        try:
            fm = presentation_findings(moved35, sc35)
        finally:
            os.rename(moved35, d35)
        ok(sc35 and fm == [], f"F35b a moved run's in-run presentation files check clean: {fm}")
        # ---- Codex r3 P2: the comparison hashes every consumed input; its presentation records resolve per run
        scc = json.load(open(os.path.join(outc, "comparison.png.provenance.json")))
        srcs = list((scc.get("source_hashes") or {}))
        ok(all(any(os.path.join(r, *rel) in x for x in srcs) for r in ("run1", "run4")
               for rel in (("analysis", "engine.yaml"), ("presentation.yaml",))),
           f"F36 the comparison's sources include each run's engine artifact and presentation file: {srcs}")
        ok(all(x.get("run") for x in scc.get("presentation") or []) and presentation_findings(outc, scc) == [],
           "F36b the comparison's presentation records carry their run and check clean")
        pres1 = os.path.join(d, "presentation.yaml")
        keep_p1 = open(pres1).read()
        open(pres1, "a").write("# edited\n")
        try:
            f36 = presentation_findings(outc, scc)
        finally:
            open(pres1, "w").write(keep_p1)
        ok(any("presentation.yaml" in x for x in f36),
           f"F36c a changed presentation file of a compared run is found, resolved against its run: {f36}")
        # P2-12: a window mean over monthly steps uses the half-open window and weights partial steps
        tg = [k / 12 for k in range(24)]
        vg = [float(k) for k in range(24)]
        wm = _window_mean(tg, vg, 0.125, 0.375)        # 1.5 to 4.5 months: half of step 1, steps 2-3, half of step 4
        ok(abs(wm - (0.5 * 1 + 2 + 3 + 0.5 * 4) / 3.0) < 1e-9, f"F32 the window mean weights partial steps: {wm}")
        # design: decision figures and modeller diagnostics are grouped in figures.yaml
        idx = yaml.safe_load(open(os.path.join(out, "figures.yaml")))
        grp = idx.get("groups") or {}
        ok(set(grp.get("decision", [])) >= {"allocation_map", "dollars", "stability_map", "frontier"}
           and set(grp.get("diagnostics", [])) >= {"calibration_fit", "sensitivity", "trajectories"}
           and all(f.get("group") in ("decision", "diagnostics") for f in idx["figures"]),
           f"F27 figures.yaml separates decision figures from modeller diagnostics: {grp}")
        _self_test_isolation(ok, base)
        # F_CEA1: cost_effectiveness decision figure set renders cleanly from analysis/cost_effectiveness.yaml
        d_cea = os.path.join(base, "cea_run")
        os.makedirs(os.path.join(d_cea, "analysis"), exist_ok=True)
        open(os.path.join(d_cea, "units.csv"), "w").write("id,pop,x\nu1,1000,0.1\n")
        yaml.safe_dump({
            "schema_version": 1, "deliverable": {"kind": "cost_effectiveness"},
            "decision_units": {"csv": "units.csv", "id": "id"},
            "options": {"components": {"a": {}}, "packages": {"none": [], "pkg_a": ["a"]}},
            "comparator": {"package": "none"},
        }, open(os.path.join(d_cea, "decision_spec.yaml"), "w"))
        yaml.safe_dump({"schema": "analysis.cost_effectiveness/1", "data": {
            "perspectives": {"health_system": {
                "strategies": {
                    "none": {"cost": 0.0, "health": 0.0, "delta_cost_vs_ref": 0.0, "delta_health_vs_ref": 0.0, "status": "reference", "icer": None},
                    "pkg_a": {"cost": 1000.0, "health": 5.0, "delta_cost_vs_ref": 1000.0, "delta_health_vs_ref": 5.0, "status": "icer", "icer": 200.0},
                },
                "frontier": ["none", "pkg_a"],
                "thresholds": {"t1": {"lambda": 500.0, "chosen": "pkg_a", "evpi": 25.0, "evpi_per_person": 0.025}},
                "uncertainty": {"draws": 100, "status": "computed", "quadrant_share": {"pkg_a": {"ne": 0.9, "se": 0.1, "sw": 0.0, "nw": 0.0}}},
                "ceac": {"lambda": [0.0, 200.0, 500.0], "share": {"none": [1.0, 0.5, 0.1], "pkg_a": [0.0, 0.5, 0.9]}, "ceaf": ["none", "pkg_a", "pkg_a"]},
                "prices": {"p_a": {"cells": [{"price": 5.0, "chosen": "pkg_a", "margin": 200.0}, {"price": 20.0, "chosen": "none", "margin": -100.0}],
                                   "threshold": {"t1": {"status": "threshold", "value": 15.0}}}},
            }},
            "health_measure": {"kind": "dalys", "events": {}},
            "switching": [{"test_id": "hw_cases", "input": "health_weight:cases", "range": [0.05, 0.15],
                           "thresholds": {"t1": {"verdict": "flips", "flip_lo": 0.09, "flip_hi": 0.10}}}],
        }}, open(os.path.join(d_cea, "analysis", "cost_effectiveness.yaml"), "w"))
        out_cea = os.path.join(base, "cea_figs")
        r_cea = render(d_cea, out_cea, only=list(DECISION_SETS["cost_effectiveness"]))
        drawn_cea = {f["figure"] for f in r_cea["figures"]}
        ok(drawn_cea == set(DECISION_SETS["cost_effectiveness"]) and all(f["offset_free"] for f in r_cea["figures"]),
           f"F_CEA1 all 7 cost_effectiveness decision figures render offset-free ({sorted(drawn_cea)}, notp={r_cea['not_produced']})")
        fm_cea = json.load(open(os.path.join(out_cea, "figure_manifest.json")))
        ok(fm_cea.get("schema") == "figure_manifest/1" and fm_cea["counts"]["decision"] == 7
           and all(e.get("sha256") and e.get("width", 0) > 0 for e in fm_cea["tiers"]["decision"])
           and os.path.isfile(os.path.join(d, "analysis", "figure_manifest.json")),
           f"F_MANIFEST1 tiered figure_manifest.json written with sha256/dimensions ({fm_cea['counts']})")
        # F_PR17: visual-critique fixes (below-range threshold_price, normalized switching, legend-in-canvas surface, spaceless _clip)
        t_pr17 = FS.theme()
        long_fn = "long_spaceless_surveillance_panel_2024_table.csv"
        clipped_fn = _clip(long_fn, 28)
        d_pr17 = os.path.join(base, "cea_pr17")
        os.makedirs(os.path.join(d_pr17, "analysis"), exist_ok=True)
        open(os.path.join(d_pr17, "units.csv"), "w").write("id,pop,x\nu1,1000,0.1\n")
        yaml.safe_dump({
            "schema_version": 1, "deliverable": {"kind": "cost_effectiveness"},
            "decision_units": {"csv": "units.csv", "id": "id"},
            "options": {"components": {"a": {}, "b": {}}, "packages": {"none": [], "pkg_a": ["a"], "pkg_b": ["b"]}},
            "comparator": {"package": "none"},
        }, open(os.path.join(d_pr17, "decision_spec.yaml"), "w"))
        yaml.safe_dump({"schema": "analysis.cost_effectiveness/1", "data": {
            "perspectives": {"health_system": {
                "strategies": {
                    "none": {"cost": 0.0, "health": 0.0, "delta_cost_vs_ref": 0.0, "delta_health_vs_ref": 0.0, "status": "reference", "icer": None},
                    "pkg_a": {"cost": 1000.0, "health": 5.0, "delta_cost_vs_ref": 1000.0, "delta_health_vs_ref": 5.0, "status": "icer", "icer": 200.0},
                    "pkg_b": {"cost": 1050.0, "health": 5.1, "delta_cost_vs_ref": 1050.0, "delta_health_vs_ref": 5.1, "status": "icer", "icer": 500.0},
                },
                "frontier": ["none", "pkg_a", "pkg_b"],
                "thresholds": {"t1": {"lambda": 500.0, "chosen": "pkg_a"}},
                "prices": {"p_a": {"cells": [{"price": 100.0, "chosen": "none", "margin": -50.0}, {"price": 500.0, "chosen": "none", "margin": -450.0}],
                                   "threshold": {"t1": {"status": "below_range", "value": None}}}},
                "price_surfaces": {"s1": {"x_price": "p_a", "y_price": "p_b", "x_grid": [10.0, 20.0], "y_grid": [5.0, 15.0],
                                          "thresholds": {"t1": {"chosen_grid": [["pkg_a", "none"], ["pkg_b", "pkg_a"]]}}}},
            }},
            "health_measure": {"kind": "qalys", "events": {}},
            "switching": [
                {"test_id": "hw", "input": "health_weight:cases", "range": [0.05, 0.15],
                 "thresholds": {"t1": {"verdict": "flips", "flip_lo": 0.09, "flip_hi": 0.11}}},
                {"test_id": "cost_prog", "input": "cost:program_setup_usd", "range": [0.0, 500000.0],
                 "thresholds": {"t1": {"verdict": "no_flip"}}},
                {"test_id": "zero_span", "input": "fixed:point_val", "range": [10.0, 10.0],
                 "thresholds": {"t1": {"verdict": "flips", "flip_lo": 10.0, "flip_hi": 10.0}}},
            ],
        }}, open(os.path.join(d_pr17, "analysis", "cost_effectiveness.yaml"), "w"))
        R17 = RunData(d_pr17)
        fig_tp = _cea_threshold_price(R17, t_pr17)[0]
        tp_texts = " ".join(tx.get_text() for ax in fig_tp.axes for tx in ax.texts)
        tp_ylim = fig_tp.axes[0].get_ylim()
        plt.close(fig_tp)
        fig_sw = _cea_switching(R17, t_pr17)[0]
        sw_xlim = fig_sw.axes[0].get_xlim()
        sw_yticks = [lb.get_text() for lb in fig_sw.axes[0].get_yticklabels()]
        plt.close(fig_sw)
        fig_fr = _cea_frontier(R17, t_pr17)[0]
        fr_xlab = fig_fr.axes[0].get_xlabel()
        plt.close(fig_fr)
        fig_pl = _cea_plane(R17, t_pr17)[0]
        pl_xlim, pl_ylim = fig_pl.axes[0].get_xlim(), fig_pl.axes[0].get_ylim()
        plt.close(fig_pl)
        fig_ps = _cea_price_surface(R17, t_pr17)[0]
        ps_ax_right = fig_ps.axes[0].get_position().x1
        plt.close(fig_ps)
        ok(
            len(clipped_fn) == 28 and clipped_fn.startswith("long_spaceless_") and clipped_fn.endswith("…")
            and "below_range" in tp_texts.lower() and tp_ylim[0] <= 100.0 and tp_ylim[1] >= 500.0
            and -0.1 <= sw_xlim[0] <= 0.0 and 1.0 <= sw_xlim[1] <= 1.15 and any("[" in y for y in sw_yticks)
            and "QALYs" in fr_xlab
            and pl_xlim[0] <= 0.0 <= pl_xlim[1] and pl_ylim[0] <= 0.0 <= pl_ylim[1]
            and ps_ax_right <= 0.70,
            f"F_PR17 visual fixes verified (clip={clipped_fn!r}, tp_ylim={tp_ylim}, sw_xlim={sw_xlim}, fr_xlab={fr_xlab!r}, pl_origin={(pl_xlim, pl_ylim)}, ps_x1={ps_ax_right:.2f})",
        )

    # F_PR19 (PR 19 geometry guard): 10-strategy clustered CEA fixture with a coincident pair and long names.
    # Renders onto FigureCanvasAgg and asserts: leader lines on every annotation, zero text clipping outside
    # canvas bounds, distinct (color, marker) & (color, linestyle) across all 10 strategies, and "(identical)" marking.
    with tempfile.TemporaryDirectory() as d_pr19:
        from matplotlib.backends.backend_agg import FigureCanvasAgg
        os.makedirs(os.path.join(d_pr19, "analysis"), exist_ok=True)
        t_pr19 = FS.theme()
        strat10 = {}
        ceac_shares10 = {}
        coords10 = [
            ("reference_baseline_arm", 0.0, 0.0),
            ("strategy_alpha_universal_scaleup", 12000.0, 4.0e7),
            ("strategy_beta_targeted_subgroup", 12500.0, 4.1e7),
            ("strategy_gamma_clustered_option", 12800.0, 4.2e7),
            ("strategy_delta_identical_primary", 25000.0, 9.0e7),
            ("strategy_epsilon_identical_clone", 25000.0, 9.0e7),
            ("strategy_zeta_high_intensity_a", 41000.0, 1.5e8),
            ("strategy_eta_high_intensity_b", 42000.0, 1.6e8),
            ("strategy_theta_near_right_edge", 58000.0, 2.3e8),
            ("strategy_iota_frontier_endpoint_long_name", 60000.0, 2.4e8),
        ]
        for idx10, (sname, hv, cv) in enumerate(coords10):
            strat10[sname] = {
                "health": hv, "cost": cv, "status": "frontier" if idx10 in (0, 1, 9) else "dominated",
                "delta_health_vs_ref": hv, "delta_cost_vs_ref": cv,
            }
            ceac_shares10[sname] = [1.0 if idx10 == 0 else 0.0, 0.5 if idx10 in (4, 5) else 0.0, 1.0 if idx10 == 9 else 0.0]
        open(os.path.join(d_pr19, "units.csv"), "w").write("id,pop,x\nu1,1000,0.1\n")
        yaml.safe_dump({
            "schema_version": 1, "deliverable": {"kind": "cost_effectiveness"},
            "decision_units": {"csv": "units.csv", "id": "id"},
            "options": {"components": {"a": {}}, "packages": {s: [] for s, _, _ in coords10}},
            "comparator": {"package": "reference_baseline_arm"},
            "cost_effectiveness": {"health_measure": {"kind": "dalys"}},
        }, open(os.path.join(d_pr19, "decision_spec.yaml"), "w"))
        yaml.safe_dump({"data": {
            "perspectives": {"health_system": {
                "strategies": strat10,
                "frontier": ["reference_baseline_arm", "strategy_alpha_universal_scaleup", "strategy_iota_frontier_endpoint_long_name"],
                "thresholds": {"t1": {"lambda": 5000.0, "chosen": "strategy_iota_frontier_endpoint_long_name"}},
                "ceac": {"lambda": [0.0, 5000.0, 20000.0], "share": ceac_shares10},
            }},
            "health_measure": {"kind": "dalys", "events": {}},
        }}, open(os.path.join(d_pr19, "analysis", "cost_effectiveness.yaml"), "w"))
        R19 = RunData(d_pr19)
        styles10 = _cea_strategy_styles([s for s, _, _ in coords10], t_pr19)
        uniq_cm = {(v["color"], v["marker"]) for v in styles10.values()}
        uniq_cl = {(v["color"], v["linestyle"]) for v in styles10.values()}

        def _check_fig_geom(fig):
            FigureCanvasAgg(fig)
            fig.canvas.draw()
            ren = fig.canvas.get_renderer()
            fw, fh = fig.bbox.width, fig.bbox.height
            ax0 = fig.axes[0]
            anns = [tx for tx in ax0.texts if hasattr(tx, "arrow_patch")]
            all_arrowed = bool(anns) and all(a.arrow_patch is not None for a in anns)
            clipped = []
            for a in anns:
                bb = a.get_window_extent(ren)
                if bb.x0 < -2.0 or bb.x1 > fw + 2.0 or bb.y0 < -2.0 or bb.y1 > fh + 2.0:
                    clipped.append((a.get_text(), (round(bb.x0, 1), round(bb.x1, 1), round(fw, 1))))
            leg = ax0.get_legend()
            leg_txt = " ".join(tx.get_text() for tx in (leg.get_texts() if leg else []))
            leg_clipped = False
            if leg is not None:
                lbb = leg.get_window_extent(ren)
                leg_clipped = (lbb.x1 > fw + 6.0) or (lbb.y0 < -6.0)
            return all_arrowed, clipped, leg_txt, leg_clipped, len(anns)

        f19_fr = _cea_frontier(R19, t_pr19)[0]
        fr_arr, fr_clip, fr_leg, fr_lclip, fr_n = _check_fig_geom(f19_fr)
        plt.close(f19_fr)
        f19_pl = _cea_plane(R19, t_pr19)[0]
        pl_arr, pl_clip, pl_leg, pl_lclip, pl_n = _check_fig_geom(f19_pl)
        plt.close(f19_pl)
        f19_cc = _cea_ceac(R19, t_pr19)[0]
        cc_nlines = len([ln for ln in f19_cc.axes[0].lines if ln.get_label() and not ln.get_label().startswith("_")])
        plt.close(f19_cc)
        ok(
            len(uniq_cm) == 10 and len(uniq_cl) == 10
            and fr_n == 9 and pl_n == 9  # 10 strategies with 1 identical pair -> 9 grouped markers
            and fr_arr and pl_arr
            and not fr_clip and not pl_clip and not fr_lclip and not pl_lclip
            and "(identical)" in fr_leg and "(identical)" in pl_leg
            and "strategy_iota_frontier_endpoint_long_name" in fr_leg
            and cc_nlines == 10,
            f"F_PR19 10-strategy CEA geometry guard (uniq_cm={len(uniq_cm)}, uniq_cl={len(uniq_cl)}, "
            f"fr_n={fr_n}, pl_n={pl_n}, arr={(fr_arr, pl_arr)}, clip={(fr_clip, pl_clip)}, lclip={(fr_lclip, pl_lclip)})",
        )

        # F_PR20: true-coordinate multi-threshold 2D price_surface (with base crosshair) + budget_frontier
        ce_p20 = {
            "perspectives": {
                "health_system": {
                    "strategies": {},
                    "price_surfaces": {
                        "p1_x_p2": {
                            "x_price": "price_a", "y_price": "price_b",
                            "x_base_price": 30.0, "y_base_price": 50.0,
                            "x_grid": [10.0, 30.0, 100.0], "y_grid": [20.0, 50.0, 200.0],
                            "thresholds": {
                                "low": {"lambda": 1000.0, "chosen_grid": [["s1", "s1", "s2"], ["s1", "s2", "s2"], ["s2", "s2", "none"]]},
                                "high": {"lambda": 5000.0, "chosen_grid": [["s1", "s1", "s1"], ["s1", "s1", "s2"], ["s1", "s2", "s2"]]},
                            },
                        },
                    },
                },
            },
            "budget_envelopes": {
                "basis": "gross_program", "period": "annual", "horizon_id": "fiscal_10yr",
                "envelopes": {
                    "cap_75m": {"id": "cap_75m", "usd": 75e6, "strategies": {"s1": {"scale": 0.5, "spend": 75e6, "delta_health_vs_ref": 1200.0, "scaling_mode": "mechanistic_brentq"}, "s2": {"scale": 1.0, "spend": 60e6, "delta_health_vs_ref": 900.0, "scaling_mode": "full_scale_fits"}}},
                    "cap_150m": {"id": "cap_150m", "usd": 150e6, "strategies": {"s1": {"scale": 1.0, "spend": 140e6, "delta_health_vs_ref": 2300.0, "scaling_mode": "full_scale_fits"}, "s2": {"scale": 1.0, "spend": 60e6, "delta_health_vs_ref": 900.0, "scaling_mode": "full_scale_fits"}}},
                },
            },
        }
        R20 = type("R20", (), {"art": lambda self, k: ce_p20 if k == "cost_effectiveness" else None})()
        f20_ps, _, _, rows20_ps, _ = _cea_price_surface(R20, t_pr19)
        f20_bf, _, _, rows20_bf, _ = _cea_budget_frontier(R20, t_pr19)
        ps_axes = len(f20_ps.axes)
        ps_xlim = f20_ps.axes[0].get_xlim()
        bf_lines = len([ln for ln in f20_bf.axes[0].lines if ln.get_label() and not ln.get_label().startswith("_")])
        plt.close(f20_ps)
        plt.close(f20_bf)
        ok(
            ps_axes == 2 and ps_xlim[1] > 50.0 and len(rows20_ps) == 18
            and bf_lines == 2 and len(rows20_bf) == 4,
            f"F_PR20 multi-threshold true-coord price_surface + budget_frontier (axes={ps_axes}, xlim={ps_xlim}, rows_ps={len(rows20_ps)}, bf_lines={bf_lines})",
        )
    print("OK: all self-test cases passed." if not fails else f"FAILED: {len(fails)} case(s)")
    return 1 if fails else 0


if __name__ == "__main__":
    if "--self-test" in sys.argv:
        sys.exit(_self_test())
    sys.exit(main())
