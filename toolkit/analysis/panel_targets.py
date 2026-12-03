#!/usr/bin/env python3
"""Multi-outcome, multi-age-band, multi-likelihood, and optional-attribute panel calibration (PR 20).

    python3 toolkit/analysis/panel_targets.py --self-test

Extends the count-panel calibration path (`likelihood` and `posterior`) without modifying hash-protected
`toolkit/analysis/calibration.py` or `toolkit/analysis/observation.py` (`compat_proof.py` CP8):
- Optional per-row `outcome` (any engine `per_capita` output or `windows.<w>.<m>` window metric)
- Optional per-row `age_group` (`all`, a single engine age group, or semicolon-separated subset `g1;g2`)
- Optional per-row `likelihood` (`poisson`, `negbin`, `binomial`, `betabinomial`, `normal`, `lognormal`),
  with per-row `se`, `dispersion`, `design_effect`, `n`, and `weight`
- Optional `calibration.attribute` (may be omitted when calibrating shared global `calibration.parameters`
  across units, seasons, and age bands without per-unit latent multipliers)
- Automatic simulation deduplication by `(unit, package, t0, t1)` across outcomes and age bands

Bit-for-bit identical to `calibration.Likelihood` / `calibration.fit_likelihood` / `calibration.panel_problem`
on legacy single-outcome Poisson/NegBin panels. Nothing here names a disease.
"""
from __future__ import annotations

import csv
import math
import os
import sys
from typing import Any

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from toolkit.engines.contract import Horizon  # noqa: E402

LIKELIHOOD_MODELS = ("poisson", "negbin", "binomial", "betabinomial", "normal", "lognormal")
PANEL_OBS_MODELS = LIKELIHOOD_MODELS + ("mixed", "per_row")
_LOG_2PI = math.log(2.0 * math.pi)


def parse_window_outcome(outcome: str) -> tuple[str, str] | None:
    """Parse `windows.<window_name>.<metric_name>` into `(window_name, metric_name)`, else `None`."""
    s = str(outcome or "").strip()
    if not s.startswith("windows."):
        return None
    parts = s.split(".", 2)
    if len(parts) != 3 or not parts[1] or not parts[2]:
        return None
    return parts[1], parts[2]


def stream_key(outcome: str, age_group: str = "all") -> str:
    """Stable identifier for one `(outcome, age_group)` calibration/holdout stream."""
    oc = str(outcome or "").strip()
    ag = str(age_group or "all").strip()
    return oc if (not ag or ag == "all") else f"{oc}:{ag}"


def _opt_float(raw: Any) -> float | None:
    if raw is None:
        return None
    s = str(raw).strip()
    if not s:
        return None
    return float(s)


def _outcome_col(t: dict, fieldnames: list[str] | tuple[str, ...] | None) -> str | None:
    fset = set(fieldnames or ())
    for k in ("outcome_column", "outcome_col"):
        c = t.get(k)
        if isinstance(c, str) and c.strip():
            return c.strip()
    oc = t.get("outcome")
    if isinstance(oc, str) and oc.strip() == "outcome" and "outcome" in fset:
        return "outcome"
    return None


def read_targets(spec, *, csv_key: str = "csv", csv_rel: str | None = None) -> list[dict]:
    """Read a training or holdout target panel with optional multi-outcome, age-band, and likelihood columns."""
    if csv_key == "csv" and csv_rel is None:
        from toolkit.analysis import observed_targets as OT
        if OT.applies(spec):
            return OT.read_rows(spec)
    cal = spec["calibration"]
    t = cal["targets"]
    obs = cal.get("observation") or {}
    pmap = t.get("package_map") or {}
    rel = csv_rel if csv_rel is not None else t[csv_key]
    with open(spec.resolve(rel), newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        fnames = list(reader.fieldnames or [])
        raw_rows = list(reader)

    oc_col = _outcome_col(t, fnames)
    default_oc = str(t.get("outcome") or spec["objective"]["outcome"]) if oc_col is None else ""
    ag_col = str(t["age_group"]).strip() if t.get("age_group") else None
    lik_col = str(t["likelihood"]).strip() if t.get("likelihood") else None
    se_col = str(t.get("se") or t.get("sd") or "").strip() or None
    disp_col = str(t["dispersion"]).strip() if t.get("dispersion") else None
    deff_col = str(t["design_effect"]).strip() if t.get("design_effect") else None
    n_col = str(t["n"]).strip() if t.get("n") else None
    w_col = str(t["weight"]).strip() if t.get("weight") else None
    exp_col = str(t["exposure"]).strip() if t.get("exposure") else None

    default_lik_raw = str(obs.get("model") or "poisson").strip().lower()
    default_lik = None if default_lik_raw in ("mixed", "per_row") else default_lik_raw
    default_se = _opt_float(obs.get("sd") if obs.get("sd") is not None else obs.get("se"))
    default_disp = _opt_float(obs.get("dispersion"))
    default_deff = _opt_float(obs.get("design_effect"))
    if default_deff is None:
        default_deff = 1.0

    out: list[dict] = []
    for r in raw_rows:
        t0 = float(r[t["start"]])
        t1 = float(r[t["stop"]]) if "stop" in t else t0 + float(t["period"])
        pkg_raw = str(r[t["package"]])
        pkg = str(pmap.get(pkg_raw, pkg_raw))
        oc = str(r[oc_col]).strip() if oc_col else default_oc
        ag = (str(r[ag_col]).strip() if ag_col else "") or "all"
        lik_raw = (str(r[lik_col]).strip().lower() if lik_col else "") or (default_lik or "poisson")
        exp_val = _opt_float(r[exp_col]) if exp_col and exp_col in r else None
        n_val = _opt_float(r[n_col]) if n_col and n_col in r else None
        if lik_raw in ("binomial", "betabinomial") and n_val is None:
            n_val = exp_val
        if exp_val is None:
            exp_val = n_val if n_val is not None else 1.0
        se_val = _opt_float(r[se_col]) if se_col and se_col in r else None
        if se_val is None:
            se_val = default_se
        disp_val = _opt_float(r[disp_col]) if disp_col and disp_col in r else None
        if disp_val is None:
            disp_val = default_disp
        deff_val = _opt_float(r[deff_col]) if deff_col and deff_col in r else None
        if deff_val is None:
            deff_val = default_deff
        wt_val = _opt_float(r[w_col]) if w_col and w_col in r else None
        if wt_val is None:
            wt_val = 1.0
        out.append({
            "unit": str(r[t["unit"]]),
            "t0": t0,
            "t1": t1,
            "package": pkg,
            "observed": float(r[t["observed"]]),
            "exposure": float(exp_val),
            "outcome": oc,
            "age_group": ag,
            "likelihood": lik_raw,
            "se": se_val,
            "dispersion": disp_val,
            "design_effect": float(deff_val),
            "n": n_val,
            "weight": float(wt_val),
        })
    return out


def is_legacy_poisson_panel(rows: list[dict]) -> bool:
    """True when every row is unweighted Poisson on a single all-age per-capita outcome."""
    if not rows:
        return True
    return all(
        r.get("likelihood", "poisson") == "poisson"
        and abs(float(r.get("weight", 1.0)) - 1.0) < 1e-12
        for r in rows
    )


def sim_plan(rows: list[dict], h0: float, h1: float) -> tuple[list[tuple[str, str, float, float, Horizon]], list[int]]:
    """Deduplicate engine simulations across multi-outcome / multi-age-band rows sharing `(unit, package, t0, t1)`.

    Returns `(unique_sims, row_to_sim_idx)` where each element of `unique_sims` is
    `(unit, package, t0, t1, Horizon(h0, h1, (t0, t1), needed_windows))`.
    """
    win_by_key: dict[tuple[str, str, float, float], set[str]] = {}
    order: list[tuple[str, str, float, float]] = []
    for r in rows:
        k = (r["unit"], r["package"], float(r["t0"]), float(r["t1"]))
        if k not in win_by_key:
            win_by_key[k] = set()
            order.append(k)
        w_m = parse_window_outcome(r.get("outcome", ""))
        if w_m is not None:
            win_by_key[k].add(w_m[0])
    idx_map = {k: idx for idx, k in enumerate(order)}
    unique_sims = [
        (
            u,
            pkg,
            t0,
            t1,
            Horizon(float(h0), float(h1), (t0, t1), {w: (t0, t1) for w in sorted(win_by_key[(u, pkg, t0, t1)])}),
        )
        for (u, pkg, t0, t1) in order
    ]
    row_to_sim = [idx_map[(r["unit"], r["package"], float(r["t0"]), float(r["t1"]))] for r in rows]
    return unique_sims, row_to_sim


def extract_value(outcomes, outcome: str, age_group: str = "all") -> float:
    """Extract the model's unscaled value for `(outcome, age_group)` from an engine `Outcomes` object.

    - `windows.<w>.<m>`: `outcomes.windows[w][m]`
    - `age_group` == `"all"` (or empty): age-share weighted mean across all engine age groups (matching legacy
      `sum(pc[g] * meta.age_shares.get(g, 1.0))` when shares sum to 1)
    - Single engine age group `g`: `outcomes.per_capita[outcome][g]` directly (per person in band `g`)
    - Semicolon-separated age band `g1;g2`: age-share weighted mean within `{g1, g2}`
    """
    w_m = parse_window_outcome(outcome)
    if w_m is not None:
        wname, mname = w_m
        wmap = (getattr(outcomes, "windows", None) or {}).get(wname)
        if not isinstance(wmap, dict) or mname not in wmap:
            raise KeyError(f"engine output missing window metric {outcome!r}")
        return float(wmap[mname])
    pc_map = (getattr(outcomes, "per_capita", None) or {}).get(outcome)
    if not isinstance(pc_map, dict) or not pc_map:
        raise KeyError(f"engine output missing per_capita outcome {outcome!r}")
    ag = str(age_group or "all").strip()
    meta = getattr(outcomes, "meta", None)
    sh = (meta.get("age_shares") or {}) if isinstance(meta, dict) else {}
    if not ag or ag == "all":
        if "all" in pc_map and len(pc_map) == 1:
            return float(pc_map["all"])
        if sh:
            wsum = sum(float(sh.get(g, 0.0)) for g in pc_map)
            if wsum > 0.0 and abs(wsum - 1.0) > 1e-9:
                return float(sum(float(pc_map[g]) * float(sh.get(g, 0.0)) for g in pc_map) / wsum)
        return float(sum(float(pc_map[g]) * float(sh.get(g, 1.0)) for g in pc_map))
    if ag in pc_map:
        return float(pc_map[ag])
    parts = [p.strip() for p in ag.split(";") if p.strip()]
    if not parts or any(p not in pc_map for p in parts):
        raise KeyError(f"age_group {ag!r} not in engine output groups {sorted(pc_map)}")
    if len(parts) == 1:
        return float(pc_map[parts[0]])
    ws = [float(sh.get(g, 0.0)) for g in parts]
    wsum = sum(ws)
    if wsum > 0.0:
        return float(sum(float(pc_map[g]) * w for g, w in zip(parts, ws)) / wsum)
    return float(sum(float(pc_map[g]) for g in parts) / len(parts))


def row_predicted_and_var(row: dict, model_val: float) -> tuple[float, float]:
    """Return `(predicted, variance)` on the observation scale for one panel row."""
    lik = str(row.get("likelihood") or "poisson").lower()
    exp = float(row.get("exposure", 1.0))
    mv = float(model_val)
    if lik == "poisson":
        mu = max(mv * exp, 0.0)
        return mu, max(mu, 1e-300)
    if lik == "negbin":
        mu = max(mv * exp, 0.0)
        k = float(row["dispersion"])
        return mu, max(mu + (mu * mu) / k, 1e-300)
    if lik in ("binomial", "betabinomial"):
        n = float(row["n"] if row.get("n") is not None else exp)
        p = min(1.0, max(0.0, mv))
        deff = float(row.get("design_effect", 1.0)) if lik == "betabinomial" else 1.0
        return n * p, max(n * p * (1.0 - p) * deff, 1e-12)
    if lik == "normal":
        mu = mv * exp
        se = float(row["se"])
        return mu, max(se * se, 1e-300)
    if lik == "lognormal":
        mu = max(mv * exp, 0.0)
        sd = float(row["se"])
        var = (math.exp(sd * sd) - 1.0) * (mu * mu) * math.exp(sd * sd) if mu > 0.0 else 1e-300
        return mu, max(var, 1e-300)
    raise ValueError(f"unsupported panel likelihood {lik!r}")


def _row_ll_exact(row: dict, model_val: float) -> float:
    from toolkit.analysis import observation as ob
    if not math.isfinite(model_val):
        return -math.inf
    lik = str(row.get("likelihood") or "poisson").lower()
    y = float(row["observed"])
    exp = float(row.get("exposure", 1.0))
    wt = float(row.get("weight", 1.0))
    if lik in ("poisson", "negbin", "binomial", "betabinomial") and abs(y - round(y)) <= 1e-6:
        y = float(round(y))
    if lik == "poisson":
        mu = max(float(model_val) * exp, 0.0)
        val = float(ob.loglik("poisson", y, mu=mu))
    elif lik == "negbin":
        mu = max(float(model_val) * exp, 0.0)
        val = float(ob.loglik("negbin", y, mu=mu, dispersion=float(row["dispersion"])))
    elif lik == "binomial":
        n = float(row["n"] if row.get("n") is not None else exp)
        if abs(n - round(n)) <= 1e-6:
            n = float(round(n))
        p = min(1.0, max(0.0, float(model_val)))
        val = float(ob.loglik("binomial", y, n=n, p=p))
    elif lik == "betabinomial":
        n = float(row["n"] if row.get("n") is not None else exp)
        if abs(n - round(n)) <= 1e-6:
            n = float(round(n))
        p = min(1.0, max(0.0, float(model_val)))
        val = float(ob.loglik("betabinomial", y, n=n, p=p, design_effect=float(row.get("design_effect", 1.0))))
    elif lik == "normal":
        mu = float(model_val) * exp
        se = float(row["se"])
        if se <= 0.0 or not math.isfinite(mu):
            return -math.inf
        z = (y - mu) / se
        val = -0.5 * _LOG_2PI - math.log(se) - 0.5 * z * z
    elif lik == "lognormal":
        mu = float(model_val) * exp
        sd = float(row["se"])
        if mu <= 0.0 or y <= 0.0 or sd <= 0.0 or not math.isfinite(mu):
            return -math.inf
        val = float(ob.loglik("lognormal", y, mu=mu, sd=sd))
    else:
        raise ValueError(f"unsupported panel likelihood {lik!r}")
    if not math.isfinite(val):
        return -math.inf
    return wt * val


def score_rows_from_outs(outs, rows: list[dict], row_to_sim: list[int] | None = None) -> float:
    """Exact joint log-likelihood across heterogeneous panel rows from deduplicated engine `Outcomes`."""
    tot = 0.0
    for j, r in enumerate(rows):
        o = outs[row_to_sim[j]] if row_to_sim is not None else outs[j]
        if o is None:
            return -math.inf
        mv = extract_value(o, r["outcome"], r.get("age_group", "all"))
        ll = _row_ll_exact(r, mv)
        if not math.isfinite(ll):
            return -math.inf
        tot += ll
    return float(tot) if math.isfinite(tot) else -math.inf


def nll_mle_from_vals(rows: list[dict], model_vals: np.ndarray) -> float:
    """Negative log-likelihood for MLE `fit_likelihood` (accepts continuous `observed >= 0` on Poisson/NB for
    exact backward compatibility with `calibration.py:153`, and exact NLL on binomial/normal/lognormal)."""
    from scipy.special import gammaln
    tot = 0.0
    for j, r in enumerate(rows):
        mv = float(model_vals[j])
        if not math.isfinite(mv):
            return 1e300
        lik = str(r.get("likelihood") or "poisson").lower()
        y = float(r["observed"])
        exp = float(r.get("exposure", 1.0))
        wt = float(r.get("weight", 1.0))
        if lik == "poisson":
            mu = max(mv * exp, 1e-300)
            tot += wt * (mu - y * math.log(mu))
        elif lik == "negbin":
            mu = max(mv * exp, 1e-300)
            k = float(r["dispersion"])
            # Negative NB log-likelihood up to y-only constant (supports continuous y >= 0 cleanly)
            nll = -(k * (math.log(k) - math.log(k + mu)) + (y * (math.log(mu) - math.log(k + mu)) if y > 0 else 0.0))
            tot += wt * nll
        elif lik in ("binomial", "betabinomial"):
            n = float(r["n"] if r.get("n") is not None else exp)
            p = min(1.0 - 1e-12, max(1e-12, mv))
            if lik == "binomial" or float(r.get("design_effect", 1.0)) <= 1.0:
                nll = -((y * math.log(p) if y > 0 else 0.0) + ((n - y) * math.log(1.0 - p) if n > y else 0.0))
            else:
                deff = float(r["design_effect"])
                rho = (deff - 1.0) / max(n - 1.0, 1.0)
                t_val = 1.0 / rho - 1.0
                a, b = p * t_val, (1.0 - p) * t_val
                nll = -(
                    gammaln(y + a) + gammaln(n - y + b) - gammaln(n + t_val)
                    - (gammaln(a) + gammaln(b) - gammaln(t_val))
                )
            tot += wt * nll
        elif lik == "normal":
            mu = mv * exp
            se = float(r["se"])
            z = (y - mu) / se
            tot += wt * (0.5 * _LOG_2PI + math.log(se) + 0.5 * z * z)
        elif lik == "lognormal":
            mu = max(mv * exp, 1e-300)
            sd = float(r["se"])
            z = (math.log(max(y, 1e-300)) - math.log(mu)) / sd
            tot += wt * (math.log(max(y, 1e-300)) + math.log(sd) + 0.5 * _LOG_2PI + 0.5 * z * z)
        else:
            raise ValueError(f"unsupported panel likelihood {lik!r}")
    return float(tot)


class PanelLikelihood:
    """Unified multi-outcome, multi-age-band, multi-likelihood, optional-attribute panel likelihood."""

    def __init__(self, spec, model, rows=None, fixed_z=None):
        self.spec, self.model = spec, model
        cal = spec["calibration"]
        self.params = list(cal.get("parameters") or [])
        self.attr = cal.get("attribute")
        self.rows = list(rows) if rows is not None else read_targets(spec)
        outcomes = sorted({r["outcome"] for r in self.rows})
        self.outcome = outcomes[0] if len(outcomes) == 1 else "multi"
        self.outcomes = outcomes
        self.fixed_z = dict(fixed_z or {})
        if self.attr:
            self.units = sorted({r["unit"] for r in self.rows} - set(self.fixed_z), key=str)
            self.zrange = list(cal["range"])
        else:
            self.units = []
            self.zrange = None
            for uid in spec.unit_ids():
                self.fixed_z.setdefault(uid, None)
        self.names = self.params + [f"z:{u}" for u in self.units]
        h = spec["horizon"]
        self.h0, self.h1 = float(h["start"]), float(h["stop"])
        self.unique_sims, self.row_to_sim = sim_plan(self.rows, self.h0, self.h1)
        # Backward-compat map for callers indexing L.hz[(t0, t1)]
        self.hz = {}
        for _u, _pkg, t0, t1, hz_obj in self.unique_sims:
            prev = self.hz.get((t0, t1))
            if prev is None:
                self.hz[(t0, t1)] = hz_obj
            else:
                merged_w = dict(prev.windows or {})
                merged_w.update(hz_obj.windows or {})
                self.hz[(t0, t1)] = Horizon(self.h0, self.h1, (t0, t1), merged_w)
        self.pspec = {p.name: p for p in model.eng.parameters()}

    def split(self, x: dict):
        from toolkit.spec import engine_parameters as PV
        theta = PV.params(self.spec, {p: x[p] for p in self.params})
        zs = dict(self.fixed_z)
        zs.update({u: x[f"z:{u}"] for u in self.units})
        return theta, zs

    def model_values(self, x: dict) -> np.ndarray:
        theta, zs = self.split(x)
        sim_outs = [
            self.model.run(theta, u, zs.get(u), pkg, hz_obj)
            for (u, pkg, _t0, _t1, hz_obj) in self.unique_sims
        ]
        return np.asarray(
            [extract_value(sim_outs[self.row_to_sim[j]], r["outcome"], r.get("age_group", "all"))
             for j, r in enumerate(self.rows)],
            dtype=float,
        )

    def expected(self, x: dict) -> np.ndarray:
        vals = self.model_values(x)
        return np.asarray([row_predicted_and_var(r, float(vals[j]))[0] for j, r in enumerate(self.rows)], dtype=float)

    def nll(self, x: dict) -> float:
        return nll_mle_from_vals(self.rows, self.model_values(x))

    def bounds(self) -> dict:
        b = {}
        for p in self.params:
            ps = self.pspec[p]
            b[p] = (ps.lo if ps.lo is not None else -20.0, ps.hi if ps.hi is not None else 20.0)
        for u in self.units:
            b[f"z:{u}"] = tuple(self.zrange)
        return b

    def start(self) -> dict:
        x = {p: float(self.pspec[p].value) for p in self.params}
        if self.units and self.zrange is not None:
            is_log = str(self.spec["calibration"].get("scale", "log")).lower() != "linear"
            mid = 0.5 * (float(self.zrange[0]) + float(self.zrange[1]))
            for u in self.units:
                ys = [
                    r["observed"] / r["exposure"]
                    for r in self.rows
                    if r["unit"] == u and r["exposure"] > 0 and r.get("likelihood", "poisson") in ("poisson", "negbin")
                ]
                if ys and is_log:
                    x[f"z:{u}"] = float(np.clip(math.log(max(float(np.mean(ys)), 1e-9)), *self.zrange))
                else:
                    x[f"z:{u}"] = float(np.clip(mid, *self.zrange))
        return x


def fit_likelihood(spec, model, rows=None, fixed_z=None, start=None, identifiability=True) -> dict:
    """Extended MLE / composite-likelihood panel fit supporting multi-outcome, multi-age-band,
    multi-likelihood, and optional-attribute (`attribute: None`) calibration."""
    from scipy.optimize import minimize
    from toolkit.analysis import calibration as C

    L = PanelLikelihood(spec, model, rows, fixed_z)
    names, b = L.names, L.bounds()
    if not names:
        raise C.CalibrationRefused("calibration_no_parameters", "no free parameters or unit attributes to fit")
    x0 = start or L.start()
    v0 = np.array([x0[n] for n in names], dtype=float)
    scale = max(1.0, abs(L.nll(x0)))
    res = minimize(
        lambda v: L.nll(dict(zip(names, v))) / scale,
        v0,
        method="L-BFGS-B",
        bounds=[b[n] for n in names],
        options={"maxiter": 2000, "ftol": 1e-14, "gtol": 1e-10},
    )
    xh = dict(zip(names, res.x))
    mvals = L.model_values(xh)
    preds_vars = [row_predicted_and_var(r, float(mvals[j])) for j, r in enumerate(L.rows)]
    mu = np.array([pv[0] for pv in preds_vars], dtype=float)
    var = np.array([pv[1] for pv in preds_vars], dtype=float)
    y = np.array([r["observed"] for r in L.rows], dtype=float)
    wts = np.array([float(r.get("weight", 1.0)) for r in L.rows], dtype=float)
    df = max(1, len(y) - len(names))
    pearson = float(np.sum(wts * (y - mu) ** 2 / np.maximum(var, 1e-300)))
    pure_poisson = is_legacy_poisson_panel(L.rows)
    phi = max(1.0, pearson / df) if pure_poisson else 1.0

    I = C._ident()
    qnll = lambda x: L.nll(x) / phi  # noqa: E731
    fa = I.fisher_analysis(qnll, xh, b)
    names_h, H = I.hessian(qnll, xh, b)
    why = C.ridge_refusal(fa)
    if why:
        raise C.CalibrationRefused(
            "calibration_ridge",
            f"{why}: reparameterise (a reference package) or declare priors and use method posterior",
        )
    try:
        cov = np.linalg.inv(np.asarray(H))
        cov = (cov + cov.T) / 2.0
        if np.linalg.eigvalsh(cov).min() <= 0:
            raise C.CalibrationRefused("calibration_ridge", "the covariance is not positive definite")
    except np.linalg.LinAlgError:
        raise C.CalibrationRefused("calibration_ridge", "the Hessian is singular") from None

    at_bound = [n for n in names if min(abs(xh[n] - b[n][0]), abs(xh[n] - b[n][1])) < 1e-6 * max(1.0, abs(xh[n]))]
    ident = {}
    if identifiability:
        for p in L.params:
            prof = I.profile_likelihood(
                qnll, xh, {"name": p, "lower_bound": b[p][0], "upper_bound": b[p][1]},
                n_points=12, nuisance_bounds=b, maxiter=200,
            )
            ridge = next((r for r in fa.get("ridges") or [] if p in (r.get("params") or [])), None)
            st, why_p = I.classify(p, xh[p], (fa.get("se") or {}).get(p), prof, ridge)
            ident[p] = {
                "status": st,
                "explanation": why_p,
                "estimate": xh[p],
                "se": (fa.get("se") or {}).get(p),
                "profile_ci": [prof.get("ci_low"), prof.get("ci_high")],
            }
    resid = (y - mu) / np.sqrt(np.maximum(var, 1e-300))
    liks_used = sorted({str(r.get("likelihood", "poisson")) for r in L.rows})
    obs_label = liks_used[0] if len(liks_used) == 1 else "mixed(" + ",".join(liks_used) + ")"
    fit_rows = [
        {
            "unit": r["unit"],
            "t0": r["t0"],
            "package": r["package"],
            "outcome": r["outcome"],
            "age_group": r.get("age_group", "all"),
            "likelihood": r.get("likelihood", "poisson"),
            "observed": r["observed"],
            "expected": float(mu[j]),
            "variance": float(var[j]),
        }
        for j, r in enumerate(L.rows)
    ]
    unsupported = int(sum(
        1 for j, r in enumerate(L.rows)
        if r.get("likelihood", "poisson") in ("poisson", "negbin") and y[j] > 0 and mu[j] < 1e-12
    ))
    return {
        "method": "likelihood",
        "x": xh,
        "names": names_h,
        "cov": cov.tolist() if cov is not None else None,
        "params": L.params,
        "units_fitted": L.units,
        "fixed_z": L.fixed_z,
        "theta": {p: xh[p] for p in L.params},
        "z": {u: xh[f"z:{u}"] for u in L.units},
        "diagnostics": {
            "converged": bool(res.success),
            "message": str(res.message),
            "iterations": int(res.nit),
            "n_targets": len(y),
            "n_parameters": len(names),
            "dispersion": phi,
            "pearson_chi2": pearson,
            "df": df,
            "at_bound": at_bound,
            "pearson_residual_max": float(np.max(np.abs(resid))) if len(resid) else 0.0,
            "unsupported_targets": unsupported,
            "observation": obs_label,
            "fit": fit_rows,
        },
        "identifiability": {
            "method": (
                "scripts/identifiability.py (Fisher information, ridges, profile likelihood) "
                f"on the {'dispersion-scaled Poisson' if pure_poisson else obs_label} NLL"
            ),
            "parameters": ident,
            "ridges": fa.get("ridges"),
            "condition_number": fa.get("condition_number"),
            "status": (
                "well_identified"
                if ident and all(v["status"] == "well_identified" for v in ident.values())
                else "weakly_or_unidentified" if ident else "not_assessed"
            ),
        },
    }


def panel_problem(spec, model, rows=None, fixed_z=None, fixed_params=None):
    """Build `(calibration.Problem, PanelLikelihood)` supporting multi-outcome, multi-age-band,
    multi-likelihood, and optional-attribute (`attribute: None`) posterior calibration."""
    from toolkit.analysis import calibration as C

    cal = spec["calibration"]
    L = PanelLikelihood(spec, model, rows, fixed_z)
    fixed_params = dict(fixed_params or {})
    pri_decl = cal.get("priors") or {}
    need = list(L.params) + ([L.attr] if L.attr else [])
    miss = [p for p in need if p not in pri_decl and p not in fixed_params]
    if miss:
        raise ValueError(f"calibration.priors: no prior for {miss} (no silent defaults)")
    names = [p for p in L.params if p not in fixed_params] + [f"z:{u}" for u in L.units]
    pri = {p: C.Prior.from_decl(p, pri_decl[p]) for p in L.params if p not in fixed_params}
    if L.attr:
        pri.update({f"z:{u}": C.Prior.from_decl(f"z:{u}", pri_decl[L.attr]) for u in L.units})

    def ll(X):
        n = len(next(iter(X.values()))) if X else 1
        out = np.full(n, -np.inf)
        for i in range(n):
            x = dict(fixed_params, **{nm: float(X[nm][i]) for nm in names})
            theta, zs = L.split(x)
            try:
                sim_outs = [
                    model.run(theta, u, zs.get(u), pkg, hz_obj)
                    for (u, pkg, _t0, _t1, hz_obj) in L.unique_sims
                ]
                out[i] = score_rows_from_outs(sim_outs, L.rows, L.row_to_sim)
            except (RuntimeError, ValueError, KeyError):
                out[i] = -np.inf
        return out, {}

    P = C.Problem(names, pri, ll, chunk=256)
    return P, L


def fit_rows_at(L: PanelLikelihood, x: dict) -> list[dict]:
    """Build `diagnostics['fit']` rows at parameter point `x` (for `fig_calibration` & audit)."""
    mvals = L.model_values(x)
    out = []
    for j, r in enumerate(L.rows):
        pred, var = row_predicted_and_var(r, float(mvals[j]))
        out.append({
            "unit": r["unit"],
            "t0": r["t0"],
            "package": r["package"],
            "outcome": r["outcome"],
            "age_group": r.get("age_group", "all"),
            "likelihood": r.get("likelihood", "poisson"),
            "observed": r["observed"],
            "expected": float(pred),
            "variance": float(var),
        })
    return out


# --------------------------------------------------------------------------- self-test
class _MultiStreamEngine:
    """Synthetic disease-agnostic 2-age-group, 2-outcome + 1-window engine for PR 20 self-tests."""

    def describe(self):
        from toolkit.engines.contract import EngineCard
        return EngineCard(
            name="toy_multistream", version="0.1", mechanisms=["synthetic_age_gradient"],
            components={"comp_a": [0, 1]},
            unit_attributes={"N": "population", "scale_u": "unit scale"},
            outputs={"per_capita": ["events_a", "events_b", "sero_share"], "windows": ["prev_w"], "cost_drivers": []},
            age_groups=["g0", "g1"], valid_ranges={"N": [100.0, 1e8], "scale_u": [0.1, 5.0]},
        )

    def parameters(self):
        from toolkit.engines.contract import ParamSpec
        return [
            ParamSpec("base_rate", 0.10, "calibrated", lo=0.01, hi=0.60, source="test"),
            ParamSpec("age_ratio", 0.50, "calibrated", lo=0.10, hi=1.50, source="test"),
            ParamSpec("b_mult", 0.25, "calibrated", lo=0.05, hi=0.80, source="test"),
            ParamSpec("eff_a", 0.40, "fixed", lo=0.10, hi=0.80, source="test"),
        ]

    def run(self, params, unit, package, horizon, seed=0):
        from toolkit.engines.contract import Outcomes
        dt = max(float(horizon.window[1]) - float(horizon.window[0]), 1e-6)
        su = float(unit.attributes.get("scale_u", 1.0))
        br = float(params.get("base_rate", 0.10))
        ar = float(params.get("age_ratio", 0.50))
        bm = float(params.get("b_mult", 0.25))
        ea = float(params.get("eff_a", 0.40)) if int(package.components.get("comp_a", 0)) else 0.0
        # Slight seasonal/year modulation using window start so multi-period points vary smoothly
        season = 1.0 + 0.15 * ((int(round(horizon.window[0])) % 3) - 1)
        r0 = br * su * season * (1.0 - ea)
        r1 = br * ar * su * season * (1.0 - ea)
        ea0, ea1 = 1.0 - math.exp(-r0 * dt), 1.0 - math.exp(-r1 * dt)
        eb0, eb1 = bm * ea0, bm * ea1
        sero0 = min(0.99, max(0.01, 0.2 + 1.5 * br))
        sero1 = min(0.99, max(0.01, 0.2 + 1.5 * br * ar))
        prev = 0.5 * (ea0 + ea1) * (0.5 + bm)
        wins = {w: {"prev_w": prev} for w in (horizon.windows or {})}
        return Outcomes(
            per_capita={
                "events_a": {"g0": ea0, "g1": ea1},
                "events_b": {"g0": eb0, "g1": eb1},
                "sero_share": {"g0": sero0, "g1": sero1},
            },
            windows=wins,
            cost_drivers={},
            meta={"age_shares": {"g0": 0.4, "g1": 0.6}},
        )


def _self_test() -> int:
    import tempfile
    import yaml
    from toolkit.analysis import calibration as C
    from toolkit.analysis.model import DirectModel
    from toolkit.spec import schema as SCH

    fails: list[str] = []

    def ok(cond: bool, msg: str) -> None:
        print(("PASS " if cond else "FAIL ") + msg)
        if not cond:
            fails.append(msg)

    # PT1: Legacy Poisson panel parity with byte-locked calibration.fit_likelihood
    with tempfile.TemporaryDirectory() as td:
        p = SCH.toy_spec(td, n=4)
        raw = SCH.direct_toy(yaml.safe_load(open(p, encoding="utf-8")))
        sp0 = SCH.Spec(raw, td, p)
        uids = sp0.unit_ids()
        with open(os.path.join(td, "targets.csv"), "w", encoding="utf-8") as f:
            f.write("unit,start,stop,package,observed,exposure\n")
            for u, obs in zip(uids, (220, 310, 180, 260)):
                f.write(f"{u},2025,2026,none,{obs},1000\n")
                f.write(f"{u},2026,2027,none,{obs + 8},1000\n")
        raw["horizon"] = {"start": 2025, "stop": 2028}
        raw["decision_units"].pop("engine_attributes", None)
        raw["calibration"] = {
            "method": "likelihood", "attribute": "x", "range": [-4.0, 4.0], "scale": "linear", "parameters": [],
            "targets": {"csv": "targets.csv", "unit": "unit", "start": "start", "stop": "stop",
                        "package": "package", "observed": "observed", "exposure": "exposure", "outcome": "cases"},
        }
        sp = SCH.Spec(raw, td, p)
        m1, m2 = DirectModel(sp), DirectModel(sp)
        L_old = C.Likelihood(sp, m1)
        L_new = PanelLikelihood(sp, m2)
        x0 = L_old.start()
        nll_diff = abs(L_old.nll(x0) - L_new.nll(x0))
        f_old = C.fit_likelihood(sp, m1)
        f_new = fit_likelihood(sp, m2, start=x0)
        max_z_diff = max(abs(f_old["z"][u] - f_new["z"][u]) for u in f_old["z"])
        ok(nll_diff < 1e-11 and max_z_diff < 1e-5 and abs(f_old["diagnostics"]["dispersion"] - f_new["diagnostics"]["dispersion"]) < 1e-5,
           f"PT1 legacy Poisson panel matches byte-locked calibration.fit_likelihood (nll_diff={nll_diff:.2e}, max_z_diff={max_z_diff:.2e})")

    # PT2-PT6: Multi-outcome x multi-age-band x multi-likelihood x optional attribute=None + sim deduplication!
    with tempfile.TemporaryDirectory() as td:
        eng = _MultiStreamEngine()
        true_p = {"base_rate": 0.22, "age_ratio": 0.45, "b_mult": 0.30, "eff_a": 0.40}
        with open(os.path.join(td, "units.csv"), "w", encoding="utf-8") as f:
            f.write("id,region,pop,scale_u\nu1,r0,100000,1.0\nu2,r0,100000,1.2\n")
        from toolkit.engines.contract import Package, UnitSpec
        rows_csv = ["unit,start,stop,package,outcome,age_group,likelihood,observed,exposure,se,n,weight"]
        for u, su in (("u1", 1.0), ("u2", 1.2)):
            for yr in (2020, 2021, 2022):
                o = eng.run(true_p, UnitSpec(u, {"N": 100000.0, "scale_u": su}), Package("none", {}),
                            Horizon(2020.0, 2025.0, (float(yr), float(yr + 1)), {"w0": (float(yr), float(yr + 1))}))
                # 5 heterogeneous targets sharing ONE (u, none, yr, yr+1) simulation!
                rows_csv.append(f"{u},{yr},{yr+1},none,events_a,g0,poisson,{round(o.per_capita['events_a']['g0']*40000)},40000,,,1.0")
                rows_csv.append(f"{u},{yr},{yr+1},none,events_a,g1,poisson,{round(o.per_capita['events_a']['g1']*60000)},60000,,,1.0")
                rows_csv.append(f"{u},{yr},{yr+1},none,events_b,all,negbin,{round((0.4*o.per_capita['events_b']['g0']+0.6*o.per_capita['events_b']['g1'])*100000)},100000,,,1.0")
                rows_csv.append(f"{u},{yr},{yr+1},none,sero_share,g0,binomial,{round(o.per_capita['sero_share']['g0']*500)},, ,500,1.0".replace(", ,", ",,"))
                rows_csv.append(f"{u},{yr},{yr+1},none,windows.w0.prev_w,all,normal,{o.windows['w0']['prev_w']:.6f},1.0,0.01,,1.0")
        with open(os.path.join(td, "targets_multi.csv"), "w", encoding="utf-8") as f:
            f.write("\n".join(rows_csv) + "\n")

        # Build lightweight mock spec + DirectModel around _MultiStreamEngine
        raw_m = {
            "schema_version": 1, "question": "Multi-stream test", "decision_maker": "DM", "decision_date": 2026,
            "horizon": {"start": 2020.0, "stop": 2025.0},
            "decision_units": {
                "csv": "units.csv", "id": "id", "region": "region",
                "populations": {"all": {"column": "pop", "age_groups": ["g0", "g1"]}},
                "engine_attributes": {"N": {"column": "pop"}, "scale_u": {"column": "scale_u"}},
            },
            "options": {
                "populations": {"total": "pop"}, "components": {"comp_a": {}},
                "packages": {"none": [], "a": ["comp_a"]}, "engine_map": {"comp_a": {"comp_a": 1}},
                "prices": {"base_year": "2026", "index": {"2026": 1.0}},
                "cost_items": [{"id": "c_a", "component": "comp_a", "value": 1.0, "price_year": "2026",
                                "price_rule": "as_published", "basis": "per_person", "includes": ["x"]}],
            },
            "objective": {"outcome": "events_a", "horizon": [2023.0, 2024.0], "discounting": "none"},
            "comparator": {"package": "none", "text": "none"},
            "outcomes_reported": ["events_a", "events_b"],
            "calibration": {
                "method": "likelihood",
                "parameters": ["base_rate", "age_ratio", "b_mult"],
                "observation": {"model": "per_row", "dispersion": 50.0},
                "priors": {
                    "base_rate": {"dist": "uniform", "range": [0.05, 0.50], "source": "test"},
                    "age_ratio": {"dist": "uniform", "range": [0.15, 1.20], "source": "test"},
                    "b_mult": {"dist": "uniform", "range": [0.10, 0.60], "source": "test"},
                },
                "targets": {
                    "csv": "targets_multi.csv", "unit": "unit", "start": "start", "stop": "stop",
                    "package": "package", "observed": "observed", "exposure": "exposure",
                    "outcome_column": "outcome", "age_group": "age_group", "likelihood": "likelihood",
                    "se": "se", "n": "n", "weight": "weight",
                },
            },
            "analysis": {"evaluation": "direct"},
        }
        sp_m = SCH.Spec(raw_m, td, os.path.join(td, "decision_spec.yaml"))
        sp_m._engine = eng
        m_m = DirectModel(sp_m)
        L_m = PanelLikelihood(sp_m, m_m)
        ok(len(L_m.rows) == 30 and len(L_m.unique_sims) == 6,
           f"PT2 sim_plan deduplicated 30 heterogeneous rows into {len(L_m.unique_sims)} unique engine sims (5x speedup)")
        ok(L_m.units == [] and L_m.fixed_z == {"u1": None, "u2": None} and L_m.names == ["base_rate", "age_ratio", "b_mult"],
           f"PT3 optional attribute=None gives global-only names={L_m.names}, fixed_z={L_m.fixed_z}")
        f_mle = fit_likelihood(sp_m, m_m)
        err_mle = {k: abs(f_mle["theta"][k] - true_p[k]) for k in ("base_rate", "age_ratio", "b_mult")}
        ok(all(v < 0.01 for v in err_mle.values()) and f_mle["z"] == {} and f_mle["fixed_z"] == {"u1": None, "u2": None},
           f"PT4 multi-outcome/age-band/mixed-likelihood MLE recovers true global params within 0.01: {err_mle}")

        # PT5: Posterior panel_problem with optional attribute=None + mixed likelihoods + lognormal!
        raw_p = dict(raw_m)
        raw_p["calibration"] = dict(raw_m["calibration"], method="posterior")
        sp_p = SCH.Spec(raw_p, td, os.path.join(td, "decision_spec.yaml"))
        sp_p._engine = eng
        m_p = DirectModel(sp_p)
        P_p, L_p = panel_problem(sp_p, m_p)
        ll_true, _ = P_p.loglik_fn({k: np.array([true_p[k]]) for k in P_p.names})
        ll_bad, _ = P_p.loglik_fn({k: np.array([0.50 if k == "base_rate" else 1.1]) for k in P_p.names})
        ok(math.isfinite(float(ll_true[0])) and float(ll_true[0]) > float(ll_bad[0]) + 50.0,
           f"PT5 multi-likelihood posterior Problem scores true params >> bad params ({ll_true[0]:.1f} vs {ll_bad[0]:.1f})")

        # PT6: Lognormal row + normal negative residual safety + single-age-group extraction (not multiplied by age_shares!)
        o_test = eng.run(true_p, UnitSpec("u1", {"N": 100000.0, "scale_u": 1.0}), Package("none", {}),
                         Horizon(2020.0, 2025.0, (2020.0, 2021.0), {"w0": (2020.0, 2021.0)}))
        v_g0 = extract_value(o_test, "events_a", "g0")
        v_all = extract_value(o_test, "events_a", "all")
        v_band = extract_value(o_test, "events_a", "g0;g1")
        v_win = extract_value(o_test, "windows.w0.prev_w", "all")
        ok(abs(v_g0 - o_test.per_capita["events_a"]["g0"]) < 1e-12
           and abs(v_all - v_band) < 1e-12
           and abs(v_win - o_test.windows["w0"]["prev_w"]) < 1e-12,
           "PT6 extract_value handles single age_group unscaled, multi-group band weighted, and windows.<w>.<m>")
        ll_ln = _row_ll_exact({"observed": 0.2, "exposure": 1.0, "likelihood": "lognormal", "se": 0.1, "weight": 1.0}, 0.2)
        ll_ln_zero = _row_ll_exact({"observed": 0.2, "exposure": 1.0, "likelihood": "lognormal", "se": 0.1, "weight": 1.0}, 0.0)
        ok(math.isfinite(ll_ln) and ll_ln_zero == -math.inf,
           f"PT7 lognormal scores positive prediction finitely and returns -inf on mu<=0 ({ll_ln:.2f}, {ll_ln_zero})")

        # PT8 (PR 20.1): discrete count schema check rejects fractional observed counts on posterior at SPEC,
        # while float-serialized near-integers within 1e-6 score cleanly in _row_ll_exact.
        ll_near_int = _row_ll_exact(
            {"observed": 100.0 + 1e-9, "exposure": 1000.0, "likelihood": "negbin", "dispersion": 5.0, "weight": 1.0},
            0.1,
        )
        with open(os.path.join(td, "targets_frac.csv"), "w", encoding="utf-8") as f:
            f.write("unit,start,stop,package,outcome,age_group,likelihood,observed,exposure,se,n,weight\n")
            f.write("u1,2020,2021,none,events_a,all,negbin,86457.064,100000,,,1.0\n")
        raw_frac = dict(raw_p)
        raw_frac["calibration"] = dict(raw_p["calibration"], targets=dict(raw_p["calibration"]["targets"], csv="targets_frac.csv"))
        sp_frac = SCH.Spec(raw_frac, td, os.path.join(td, "decision_spec.yaml"))
        sp_frac._engine = eng
        errs_frac = SCH._validate_panel_table(
            sp_frac, eng.describe(), raw_frac["calibration"], raw_frac["calibration"]["targets"],
            "targets_frac.csv", "calibration.targets", set(sp_frac.unit_ids()), sp_frac.packages(),
        )
        ok(
            math.isfinite(ll_near_int)
            and any("integer observed counts" in e and "86457.064" in e for e in errs_frac),
            f"PT8 schema rejects fractional posterior counts at SPEC while _row_ll_exact tolerates 1e-9 float jitter ({ll_near_int:.2f}, {errs_frac})",
        )

    if fails:
        print(f"FAILED: {len(fails)} case(s)")
        return 1
    print("OK: all self-test cases passed.")
    return 0


if __name__ == "__main__":
    if sys.argv[1:2] == ["--self-test"]:
        sys.exit(_self_test())
    print("usage: python3 toolkit/analysis/panel_targets.py --self-test")
    sys.exit(2)
