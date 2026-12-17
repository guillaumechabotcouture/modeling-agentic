"""Posterior draws sampling, collinearity diagnostics, model source code browser, and policy quantities."""
from __future__ import annotations

import csv
import json
import math
import random
import re
from collections import defaultdict
from pathlib import Path
from typing import Any

from v3._dashboard.common import (
    _HOLDOUT_DATA_FILE_RE,
    _SEALED_EXCLUDED_MODEL_SCRIPT_RE,
    _SPLIT_COL_NAMES,
    _as_list,
    _canon_hyp_key,
    _clean_metric_scalar,
    _confine_regular_file,
    _contains_holdout_disclosure,
    _first_not_none,
    _is_allowed_preholdout_split,
    _is_confined_dir,
    _is_holdout_hyp_key,
    _is_sealed_forbidden_key,
    _is_secret_filename,
    _mask_secrets,
    _match_key_ci,
    _read_bounded_bytes,
    _round_sig,
    _safe_json,
    _safe_json_any,
    _scrub_sealed_json_tree,
    _to_float,
)

def _pure_python_collinear_pairs(
    cols: list[str],
    values: dict[str, list[float | None]],
    *,
    min_abs_r: float = 0.70,
    max_pairs: int = 12,
) -> list[dict[str, Any]]:
    """Pure-stdlib Pearson correlation scan over columnar draw arrays (zero NumPy required)."""
    d = len(cols)
    if d < 2:
        return []
    pairs: list[dict[str, Any]] = []
    for i in range(d):
        xi = values.get(cols[i]) or []
        for j in range(i + 1, d):
            xj = values.get(cols[j]) or []
            n_pair = min(len(xi), len(xj))
            xs: list[float] = []
            ys: list[float] = []
            for k in range(n_pair):
                a, b = xi[k], xj[k]
                if a is not None and b is not None and math.isfinite(a) and math.isfinite(b):
                    xs.append(a)
                    ys.append(b)
            n_ok = len(xs)
            if n_ok < 8:
                continue
            mx = sum(xs) / float(n_ok)
            my = sum(ys) / float(n_ok)
            sxx = sum((a - mx) * (a - mx) for a in xs)
            syy = sum((b - my) * (b - my) for b in ys)
            if sxx <= 1e-18 or syy <= 1e-18:
                continue
            r = sum((a - mx) * (b - my) for a, b in zip(xs, ys)) / math.sqrt(sxx * syy)
            if math.isfinite(r) and abs(r) >= min_abs_r:
                pairs.append({"p1": cols[i], "p2": cols[j], "r": round(r, 3)})
    pairs.sort(key=lambda item: -abs(float(item["r"])))
    return pairs[:max_pairs]


def _weighted_quantile_summary(pairs: list[tuple[float, float]]) -> dict[str, float | None] | None:
    """Compute weighted mean, SD, and quantiles (q025, q25, median, q75, q975) from `(value, weight)` pairs."""
    clean = [(v, w) for v, w in pairs if math.isfinite(v) and math.isfinite(w) and w > 0.0]
    if not clean:
        return None
    w_tot = sum(w for _, w in clean)
    if w_tot <= 0.0:
        return None
    mu = sum(v * w for v, w in clean) / w_tot
    var = sum(w * (v - mu) * (v - mu) for v, w in clean) / w_tot
    sd = math.sqrt(max(0.0, var))
    clean.sort(key=lambda vw: vw[0])

    def _q(prob: float) -> float:
        acc = 0.0
        for v, w in clean:
            acc += w / w_tot
            if acc >= prob:
                return v
        return clean[-1][0]

    return {
        "post_mean": _round_sig(mu, 6),
        "post_sd": _round_sig(sd, 6),
        "post_q025": _round_sig(_q(0.025), 6),
        "post_q25": _round_sig(_q(0.25), 6),
        "post_median": _round_sig(_q(0.50), 6),
        "post_q75": _round_sig(_q(0.75), 6),
        "post_q975": _round_sig(_q(0.975), 6),
    }


def _load_draws_csv_sample(
    path: Path,
    *,
    allow_holdout: bool = False,
    max_draws: int = 300,
    max_cols: int = 24,
) -> dict[str, Any] | None:
    """Stream an entire output/posterior_draws*.csv (<=16 MiB) with split filtering, weight awareness & chain-stratified reservoir sampling."""
    try:
        if not path.is_file() or path.is_symlink() or path.stat().st_size > 16 * 1024 * 1024:
            return None
        with path.open(encoding="utf-8", errors="replace") as fh:
            rd = csv.reader(fh)
            hdr = [str(c).strip() for c in next(rd, [])]
            if not hdr:
                return None

            split_idx = next((i for i, h in enumerate(hdr) if h.lower() in _SPLIT_COL_NAMES), None)
            chain_idx = next(
                (i for i, h in enumerate(hdr) if h.lower() in ("chain", "chain_id", "walker", "walker_id", "cloud", "group", "group_id")),
                None,
            )
            weight_idx = next((i for i, h in enumerate(hdr) if h.lower() in ("weight", "weights", "w")), None)
            logw_idx = next((i for i, h in enumerate(hdr) if h.lower() in ("log_weight", "log_weights", "logw", "log_w")), None)
            has_weights = (weight_idx is not None) or (logw_idx is not None)

            skip_cols = {
                "draw", "draw_id", "sample", "index", "idx",
                "weight", "weights", "w", "log_weight", "log_weights", "logw", "log_w",
                "loglik", "log_lik", "lp",
                "chain", "chain_id", "walker", "walker_id", "cloud", "group", "group_id",
                "split", "hypothesis", "model",
            }
            cand_indices = [i for i, h in enumerate(hdr) if h and h.lower() not in skip_cols][: max_cols + 8]
            if not cand_indices:
                return None

            rng = random.Random(20260418)
            n_total = 0

            # Weighted mode: keep up to 25,000 rows via uniform reservoir (unbiased relative weights) so exact
            # weighted stats and deterministic systematic resampling reflect true posterior mass.
            weighted_pool: list[tuple[list[float | None], int | None, float]] = []
            weighted_cap = 25000

            # Unweighted mode: per-chain Algorithm-R reservoirs across the COMPLETE file (never truncated at 5k).
            res_by_chain: dict[int | None, list[list[float | None]]] = defaultdict(list)
            seen_by_chain: dict[int | None, int] = defaultdict(int)
            per_chain_cap = max(max_draws, 400)
            max_chain_buckets = 32

            for row in rd:
                if not allow_holdout and split_idx is not None:
                    sp_val = str(row[split_idx]) if split_idx < len(row) else ""
                    if not _is_allowed_preholdout_split(sp_val):
                        continue

                w_raw: float = 1.0
                if has_weights:
                    if weight_idx is not None:
                        wv = _to_float(row[weight_idx]) if weight_idx < len(row) else None
                        if wv is None or wv < 0.0:
                            continue
                        w_raw = wv
                    elif logw_idx is not None:
                        lwv = _to_float(row[logw_idx]) if logw_idx < len(row) else None
                        if lwv is None:
                            continue
                        w_raw = lwv

                ch_val: int | None = None
                if chain_idx is not None and chain_idx < len(row):
                    cv = _to_float(row[chain_idx])
                    if cv is not None:
                        ch_val = int(round(cv))

                vals_row = [_to_float(row[j]) if j < len(row) else None for j in cand_indices]
                n_total += 1

                if has_weights:
                    if len(weighted_pool) < weighted_cap:
                        weighted_pool.append((vals_row, ch_val, w_raw))
                    else:
                        j_rep = rng.randrange(n_total)
                        if j_rep < weighted_cap:
                            weighted_pool[j_rep] = (vals_row, ch_val, w_raw)
                else:
                    bucket = ch_val if (ch_val is not None and (ch_val in seen_by_chain or len(seen_by_chain) < max_chain_buckets)) else None
                    seen_by_chain[bucket] += 1
                    cnt_b = seen_by_chain[bucket]
                    buf = res_by_chain[bucket]
                    if len(buf) < per_chain_cap:
                        buf.append(vals_row)
                    else:
                        j_rep = rng.randrange(cnt_b)
                        if j_rep < per_chain_cap:
                            buf[j_rep] = vals_row
    except (OSError, csv.Error):
        return None

    if n_total == 0:
        return None

    sampled_rows: list[list[float | None]] = []
    sampled_chains: list[int | None] = []
    stats_source: list[tuple[list[float | None], float]] = []

    if has_weights:
        if not weighted_pool:
            return None
        if weight_idx is not None:
            raw_ws = [item[2] for item in weighted_pool]
            w_sum = sum(raw_ws)
            if w_sum <= 0.0:
                return None
            norm_ws = [w / w_sum for w in raw_ws]
        else:
            lws = [item[2] for item in weighted_pool]
            lmax = max(lws)
            exps = [math.exp(max(-700.0, lw - lmax)) for lw in lws]
            w_sum = sum(exps)
            if w_sum <= 0.0:
                return None
            norm_ws = [e / w_sum for e in exps]

        stats_source = [(item[0], w) for item, w in zip(weighted_pool, norm_ws)]

        # Deterministic weighted systematic resampling for corner plots & correlation scans
        m_out = min(max_draws, len(weighted_pool))
        cdf = 0.0
        idx_p = 0
        n_pool = len(weighted_pool)
        cdf = norm_ws[0]
        for k in range(m_out):
            u_k = (0.5 + float(k)) / float(m_out)
            while idx_p < n_pool - 1 and cdf < u_k:
                idx_p += 1
                cdf += norm_ws[idx_p]
            sampled_rows.append(weighted_pool[idx_p][0])
            sampled_chains.append(weighted_pool[idx_p][1])
    else:
        buckets = sorted(res_by_chain.keys(), key=lambda b: (b is None, b if b is not None else 0))
        tot_seen = sum(seen_by_chain[b] for b in buckets)
        if tot_seen <= 0:
            return None
        for b in buckets:
            buf = res_by_chain[b]
            if not buf:
                continue
            w_each = float(seen_by_chain[b]) / float(len(buf))
            for r_vals in buf:
                stats_source.append((r_vals, w_each))

        # Proportional stratified allocation across all seen chains (ensuring every chain is represented)
        quotas: dict[int | None, int] = {}
        rem_target = min(max_draws, tot_seen)
        for b in buckets:
            avail = len(res_by_chain[b])
            q = max(1, int(round(rem_target * float(seen_by_chain[b]) / float(tot_seen)))) if rem_target >= len(buckets) else 0
            quotas[b] = min(avail, q)
        # Adjust quotas cleanly to match rem_target without starving any chain
        while sum(quotas.values()) > rem_target:
            cand_b = max(buckets, key=lambda b: quotas[b])
            if quotas[cand_b] <= 1 and len(buckets) <= rem_target:
                break
            quotas[cand_b] -= 1
        while sum(quotas.values()) < rem_target:
            growable = [b for b in buckets if quotas[b] < len(res_by_chain[b])]
            if not growable:
                break
            best_b = max(growable, key=lambda b: seen_by_chain[b] / max(1, quotas[b]))
            quotas[best_b] += 1

        for b in buckets:
            q = quotas[b]
            if q <= 0:
                continue
            buf = res_by_chain[b]
            if len(buf) <= q:
                chosen = buf
            else:
                step = float(len(buf) - 1) / float(q - 1) if q > 1 else 0.0
                chosen = [buf[int(round(i * step))] for i in range(q)]
            for r_vals in chosen:
                sampled_rows.append(r_vals)
                sampled_chains.append(b)

    if not sampled_rows:
        return None

    keep_cols: list[str] = []
    values: dict[str, list[float | None]] = {}
    column_stats: dict[str, dict[str, float | None]] = {}
    for pos, j in enumerate(cand_indices):
        if len(keep_cols) >= max_cols:
            break
        col_name = hdr[j]
        vals = [r[pos] for r in sampled_rows]
        fin_vals = [v for v in vals if v is not None]
        if len(fin_vals) < max(2, int(0.5 * len(sampled_rows))):
            continue
        keep_cols.append(col_name)
        values[col_name] = [_round_sig(v, 6) for v in vals]
        stat = _weighted_quantile_summary([(r_vals[pos], w) for r_vals, w in stats_source if r_vals[pos] is not None])
        if stat is not None:
            column_stats[col_name] = stat

    if not keep_cols:
        return None
    out: dict[str, Any] = {
        "n": len(sampled_rows),
        "n_total": n_total,
        "columns": keep_cols,
        "values": values,
        "source_file": path.name,
        "weighted": bool(has_weights),
        "column_stats": column_stats,
    }
    if chain_idx is not None and all(c is not None for c in sampled_chains):
        ch_ints = [int(c) for c in sampled_chains if c is not None]
        if len(set(ch_ints)) >= 2:
            out["chain"] = ch_ints
    return out


def _sanitize_draws_block(draws: Any) -> dict[str, Any]:
    """Validate and normalize an untrusted draws block from JSON or CSV without ever raising."""
    empty: dict[str, Any] = {"n": 0, "columns": [], "values": {}}
    if not isinstance(draws, dict):
        return empty
    raw_cols = draws.get("columns")
    raw_vals = draws.get("values")
    if not isinstance(raw_cols, list) or not isinstance(raw_vals, dict):
        return empty
    raw_n = draws.get("n")
    hint_n: int | None = None
    if isinstance(raw_n, (int, float)) and not isinstance(raw_n, bool) and math.isfinite(float(raw_n)):
        hint_n = max(0, int(raw_n))

    clean_cols: list[str] = []
    clean_vals: dict[str, list[float | None]] = {}
    lengths: list[int] = []
    for c in raw_cols[:24]:
        cn = str(c).strip()
        arr = raw_vals.get(cn)
        if not cn or not isinstance(arr, list) or not arr:
            continue
        parsed = [_round_sig(_to_float(v), 6) for v in arr[:600]]
        if not any(v is not None for v in parsed):
            continue
        clean_cols.append(cn)
        clean_vals[cn] = parsed
        lengths.append(len(parsed))
    if not clean_cols:
        return empty
    n_clean = min(lengths)
    if hint_n is not None and hint_n > 0:
        n_clean = min(n_clean, hint_n)
    if n_clean <= 0:
        return empty
    for cn in clean_cols:
        clean_vals[cn] = clean_vals[cn][:n_clean]

    out: dict[str, Any] = {
        "n": n_clean,
        "columns": clean_cols,
        "values": clean_vals,
    }
    if isinstance(draws.get("n_total"), (int, float)) and not isinstance(draws.get("n_total"), bool):
        out["n_total"] = int(draws["n_total"])
    if isinstance(draws.get("source_file"), str):
        out["source_file"] = draws["source_file"][:120]
    if draws.get("weighted") is True:
        out["weighted"] = True
    for id_key in ("chain", "group", "walker"):
        arr_id = draws.get(id_key)
        if isinstance(arr_id, list) and len(arr_id) >= n_clean:
            parsed_ids: list[int] = []
            ok_ids = True
            for v in arr_id[:n_clean]:
                fv = _to_float(v)
                if fv is None:
                    ok_ids = False
                    break
                parsed_ids.append(int(round(fv)))
            if ok_ids and len(set(parsed_ids)) >= 2:
                out[id_key] = parsed_ids
    return out


def _extract_posterior_diagnostics(
    app_dir: Path,
    cal: dict[str, Any],
    *,
    allow_holdout: bool,
) -> dict[str, Any]:
    """Extract per-parameter posteriors, R-hat/ESS/Tail-ESS/MCSE, chain agreement & thinned draws.

    Priority (merged per canonical hypothesis so partial sidecars never hide sibling hypotheses):
      1. Phase-2 sidecar `output/posterior_diagnostics.json` (rich Vehtari diagnostics + chains + draws)
      2. Fallback for ALL existing runs: `calibration.json` (`identifiability`, `hypotheses`, `convergence`,
         `fitted_parameters`) + `output/posterior_draws_summary.json` + confined non-holdout
         `output/posterior_draws*.csv` (<=300 rows x <=24 numeric columns).
    """
    out_dir = app_dir / "output"
    hyps: dict[str, dict[str, Any]] = {}
    seen_canon: set[str] = set()

    raw_ens = cal.get("ensemble_stacking")
    raw_ens_w = raw_ens.get("weights") if isinstance(raw_ens, dict) else None
    ens_w: dict[str, Any] = raw_ens_w if isinstance(raw_ens_w, dict) else {}

    def _parse_rhat(raw_v: Any, explicit_inf: bool = False) -> tuple[float | None, bool]:
        if explicit_inf:
            return 999.0, True
        if isinstance(raw_v, str) and raw_v.strip().lower() in ("inf", "+inf", "infinity", "+infinity"):
            return 999.0, True
        if isinstance(raw_v, float) and math.isinf(raw_v) and raw_v > 0:
            return 999.0, True
        fv = _to_float(raw_v)
        if fv is None:
            return None, False
        if fv >= 999.0:
            return 999.0, True
        return round(fv, 4), False

    def _finalize_hyp(
        label: str,
        *,
        source: str,
        sampler: str,
        ess: float | None,
        rhat_max: float | None,
        rhat_max_inf: bool,
        pareto_k: float | None,
        stacking_weight: float | None,
        degenerate: bool,
        stopped_reason: str,
        params_map: dict[str, dict[str, Any]],
        chain_agree: list[dict[str, Any]],
        draws: dict[str, Any] | None,
        collinear: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        param_list: list[dict[str, Any]] = []
        n_bad_rhat = n_low_ess = n_low_tess = n_boundary = 0
        any_param_rhat_inf = False
        for pname, pm in params_map.items():
            if not isinstance(pm, dict):
                continue
            rhat, rhat_inf_p = _parse_rhat(pm.get("rhat"), bool(pm.get("rhat_inf")))
            if rhat_inf_p:
                any_param_rhat_inf = True
            ess_p = _to_float(pm.get("ess"))
            tess_p = _to_float(pm.get("tail_ess"))
            mcse_p = _round_sig(_to_float(pm.get("mcse")), 6)
            bm = _to_float(pm.get("boundary_mass"))
            vc = _to_float(pm.get("variance_contraction"))
            ci95 = pm.get("post_95ci") if isinstance(pm.get("post_95ci"), (list, tuple)) and len(pm["post_95ci"]) == 2 else None
            po_q025 = _round_sig(_to_float(_first_not_none(pm.get("post_q025"), ci95[0] if ci95 else None)), 6)
            po_q975 = _round_sig(_to_float(_first_not_none(pm.get("post_q975"), ci95[1] if ci95 else None)), 6)
            po_med = _round_sig(_to_float(_first_not_none(pm.get("post_median"), pm.get("post_mean"))), 6)
            po_mean = _round_sig(_to_float(_first_not_none(pm.get("post_mean"), po_med)), 6)
            po_sd = _round_sig(_to_float(pm.get("post_sd")), 6)
            pr_mean = _round_sig(_to_float(pm.get("prior_mean")), 6)
            pr_sd = _round_sig(_to_float(pm.get("prior_sd")), 6)
            lo = _round_sig(_to_float(pm.get("lo")), 6)
            hi = _round_sig(_to_float(pm.get("hi")), 6)
            pr_q025 = _to_float(pm.get("prior_q025"))
            pr_q975 = _to_float(pm.get("prior_q975"))
            prior_approx = False
            if (pr_q025 is None or pr_q975 is None) and pr_mean is not None and pr_sd is not None and pr_sd > 0.0:
                pr_q025 = pr_mean - 1.96 * pr_sd
                pr_q975 = pr_mean + 1.96 * pr_sd
                if lo is not None:
                    pr_q025 = max(lo, pr_q025)
                if hi is not None:
                    pr_q975 = min(hi, pr_q975)
                prior_approx = True

            if rhat_inf_p or (rhat is not None and rhat > 1.05):
                n_bad_rhat += 1
            if ess_p is not None and ess_p < 200.0:
                n_low_ess += 1
            if tess_p is not None and tess_p < 100.0:
                n_low_tess += 1
            if bm is not None and bm >= 0.10:
                n_boundary += 1

            param_list.append({
                "name": str(pname),
                "prior_mean": pr_mean,
                "prior_sd": pr_sd,
                "prior_q025": _round_sig(pr_q025, 6),
                "prior_q975": _round_sig(pr_q975, 6),
                "prior_approx": prior_approx,
                "lo": lo,
                "hi": hi,
                "post_mean": po_mean,
                "post_median": po_med,
                "post_sd": po_sd,
                "post_q025": po_q025,
                "post_q25": _round_sig(_to_float(pm.get("post_q25")), 6),
                "post_q75": _round_sig(_to_float(pm.get("post_q75")), 6),
                "post_q975": po_q975,
                "variance_contraction": vc,
                "boundary_mass": bm,
                "rhat": rhat,
                "rhat_inf": rhat_inf_p,
                "ess": round(ess_p, 1) if ess_p is not None else None,
                "tail_ess": round(tess_p, 1) if tess_p is not None else None,
                "mcse": mcse_p,
                "identifiability": str(pm.get("identifiability") or ""),
                "source": _mask_secrets(str(pm.get("source") or ""))[:140],
            })

        draws_clean = _sanitize_draws_block(draws)
        if collinear is None and draws_clean["n"] >= 8:
            collinear = _pure_python_collinear_pairs(draws_clean["columns"], draws_clean["values"], min_abs_r=0.70, max_pairs=12)
        collinear_list = [
            c for c in (collinear or [])
            if isinstance(c, dict) and c.get("p1") and c.get("p2") and _to_float(c.get("r")) is not None
        ]
        n_flag_ch = sum(1 for c in chain_agree if isinstance(c, dict) and c.get("flagged"))
        is_rhat_max_inf = bool(rhat_max_inf or any_param_rhat_inf or (rhat_max is not None and rhat_max >= 999.0))
        if is_rhat_max_inf and n_bad_rhat == 0:
            n_bad_rhat = 1

        return {
            "label": label,
            "source": source,
            "sampler": sampler,
            "ess": ess,
            "rhat_max": 999.0 if is_rhat_max_inf else rhat_max,
            "rhat_max_inf": is_rhat_max_inf,
            "pareto_k": pareto_k,
            "stacking_weight": stacking_weight,
            "degenerate": bool(degenerate),
            "stopped_reason": _mask_secrets(str(stopped_reason or ""))[:240],
            "parameters": param_list,
            "collinear_pairs": collinear_list,
            "chain_loglik_agreement": chain_agree,
            "draws": draws_clean,
            "flags_summary": {
                "n_params": len(param_list),
                "n_bad_rhat": n_bad_rhat,
                "n_low_ess": n_low_ess,
                "n_low_tail_ess": n_low_tess,
                "n_boundary": n_boundary,
                "n_collinear": len(collinear_list),
                "n_flagged_chains": n_flag_ch,
                "degenerate": bool(degenerate),
            },
        }

    # 1. Preferred Phase-2 sidecar: output/posterior_diagnostics.json (size-capped at 16 MiB)
    pd_p = _confine_regular_file(out_dir, "posterior_diagnostics.json") if out_dir.is_dir() else None
    if pd_p is not None:
        try:
            if pd_p.stat().st_size > 16 * 1024 * 1024:
                pd_p = None
        except OSError:
            pd_p = None
    if pd_p is not None:
        raw_pd = _safe_json(pd_p)
        raw_hyps = (
            raw_pd.get("hypotheses")
            if isinstance(raw_pd.get("hypotheses"), dict)
            else ({str(raw_pd.get("label") or "H1"): raw_pd} if isinstance(raw_pd.get("parameters"), dict) else {})
        )
        for hkey, hdata in raw_hyps.items():
            if not isinstance(hdata, dict):
                continue
            hk_str = str(hkey).strip()
            if not hk_str or (not allow_holdout and _is_holdout_hyp_key(hk_str)):
                continue
            params_d = hdata.get("parameters") if isinstance(hdata.get("parameters"), dict) else {}
            is_degen = bool(hdata.get("degenerate"))
            if not params_d and not is_degen:
                continue
            ck = _canon_hyp_key(hk_str)
            if ck in seen_canon:
                continue
            seen_canon.add(ck)
            rm_val, rm_inf = _parse_rhat(hdata.get("rhat_max"), bool(hdata.get("rhat_max_inf")))
            hyps[hk_str] = _finalize_hyp(
                hk_str,
                source="output/posterior_diagnostics.json",
                sampler=str(hdata.get("sampler") or ""),
                ess=_to_float(hdata.get("ess")),
                rhat_max=rm_val,
                rhat_max_inf=rm_inf,
                pareto_k=_to_float(hdata.get("pareto_k")),
                stacking_weight=_to_float(_match_key_ci(ens_w, hk_str)),
                degenerate=is_degen,
                stopped_reason=str(hdata.get("stopped_reason") or ""),
                params_map=params_d,
                chain_agree=[c for c in (hdata.get("chain_loglik_agreement") or []) if isinstance(c, dict)] if isinstance(hdata.get("chain_loglik_agreement"), list) else [],
                draws=hdata.get("draws") if isinstance(hdata.get("draws"), dict) else None,
                collinear=hdata.get("collinear_pairs") if isinstance(hdata.get("collinear_pairs"), list) else None,
            )

    # 2. Fallback / supplement from calibration.json + posterior_draws_summary.json + posterior_draws*.csv
    # Runs even when a partial sidecar exists, merging only hypotheses not yet covered by the sidecar.
    draw_csvs: dict[str, dict[str, Any]] = {}
    if out_dir.is_dir() and not out_dir.is_symlink():
        for fp in sorted(out_dir.glob("posterior_draws*.csv")):
            if not fp.is_file() or fp.is_symlink():
                continue
            nl = fp.name.lower()
            if "fold" in nl:
                continue
            if not allow_holdout and _HOLDOUT_DATA_FILE_RE.search(fp.name):
                continue
            if len(draw_csvs) >= 6:
                break
            stem = fp.stem.removeprefix("posterior_draws").lstrip("_") or "H1"
            if not allow_holdout and _is_holdout_hyp_key(stem):
                continue
            if _canon_hyp_key(stem) in seen_canon:
                continue
            sample = _load_draws_csv_sample(fp, allow_holdout=allow_holdout)
            if sample is not None:
                draw_csvs[stem] = sample

    cal_hyps = cal.get("hypotheses") if isinstance(cal.get("hypotheses"), dict) else {}
    cal_conv = cal.get("convergence") if isinstance(cal.get("convergence"), dict) else {}
    cal_ident = cal.get("identifiability") if isinstance(cal.get("identifiability"), dict) else {}
    cal_fp = cal.get("fitted_parameters") if isinstance(cal.get("fitted_parameters"), dict) else {}
    pds_p = _confine_regular_file(out_dir, "posterior_draws_summary.json") if out_dir.is_dir() else None
    pds = _safe_json(pds_p) if pds_p is not None else {}

    # Collect unique canonical hypothesis keys (preventing H1/hyp_1 duplication and filtering holdout keys)
    hyp_keys: list[str] = []
    seen_fallback_canon: set[str] = set(seen_canon)
    pds_hyps = {k: v for k, v in pds.items() if isinstance(v, dict) and ("names" in v or "posterior_median" in v)}
    for src_d in (cal_hyps, cal_fp, pds_hyps, draw_csvs):
        for k in src_d:
            ks = str(k).strip()
            if not ks or (not allow_holdout and _is_holdout_hyp_key(ks)):
                continue
            ck = _canon_hyp_key(ks)
            if ck not in seen_fallback_canon:
                seen_fallback_canon.add(ck)
                hyp_keys.append(ks)
    if not hyp_keys and not hyps and isinstance(cal_ident.get("parameters"), dict):
        id_h = str(cal_ident.get("hypothesis") or "H1").strip()
        if allow_holdout or not _is_holdout_hyp_key(id_h):
            hyp_keys.append(id_h)

    ident_primary_h = str(cal_ident.get("hypothesis") or "")
    ident_by_h = cal_ident.get("by_hypothesis") if isinstance(cal_ident.get("by_hypothesis"), dict) else {}
    total_hyps_est = len(hyps) + len(hyp_keys)

    for hk in hyp_keys:
        raw_hm = _match_key_ci(cal_hyps, hk)
        h_meta: dict[str, Any] = raw_hm if isinstance(raw_hm, dict) else {}
        raw_cm = _match_key_ci(cal_conv, hk)
        c_meta: dict[str, Any] = raw_cm if isinstance(raw_cm, dict) else {}
        raw_fm = _match_key_ci(cal_fp, hk)
        fp_meta: dict[str, Any] = raw_fm if isinstance(raw_fm, dict) else {}
        raw_pm = _match_key_ci(pds, hk) if isinstance(pds, dict) else None
        pds_meta: dict[str, Any] | None = raw_pm if isinstance(raw_pm, dict) else None
        raw_dd = _match_key_ci(draw_csvs, hk)
        draws_d: dict[str, Any] | None = raw_dd if isinstance(raw_dd, dict) else None
        if draws_d is None and len(draw_csvs) == 1 and total_hyps_est == 1:
            draws_d = next(iter(draw_csvs.values()))

        # Resolve identifiability parameter map for this hypothesis
        ident_params: dict[str, Any] = {}
        sub_id = _match_key_ci(ident_by_h, hk)
        if isinstance(sub_id, dict) and isinstance(sub_id.get("parameters"), dict):
            ident_params = sub_id["parameters"]
        elif (
            (allow_holdout or not _is_holdout_hyp_key(ident_primary_h))
            and (
                not ident_primary_h
                or _canon_hyp_key(ident_primary_h) == _canon_hyp_key(hk)
                or total_hyps_est == 1
            )
            and isinstance(cal_ident.get("parameters"), dict)
        ):
            ident_params = cal_ident["parameters"]

        rhat_map = (h_meta.get("rhat_by_param") if isinstance(h_meta.get("rhat_by_param"), dict) else None) or (
            c_meta.get("rhat_by_param") if isinstance(c_meta.get("rhat_by_param"), dict) else {}
        )
        ess_map = (h_meta.get("ess_by_param") if isinstance(h_meta.get("ess_by_param"), dict) else None) or (
            c_meta.get("ess_by_param") if isinstance(c_meta.get("ess_by_param"), dict) else {}
        )
        tess_map = h_meta.get("tail_ess_by_param") if isinstance(h_meta.get("tail_ess_by_param"), dict) else {}
        mcse_map = h_meta.get("mcse_by_param") if isinstance(h_meta.get("mcse_by_param"), dict) else {}

        merged_params: dict[str, dict[str, Any]] = {}
        for pn, pm in ident_params.items():
            if isinstance(pm, dict):
                merged_params[str(pn)] = dict(pm)

        # Supplement from fitted_parameters
        for pn, pv in fp_meta.items():
            ent = merged_params.setdefault(str(pn), {})
            if isinstance(pv, dict):
                for k_src, k_dst in (("median", "post_median"), ("mean", "post_mean"), ("sd", "post_sd"), ("q025", "post_q025"), ("q975", "post_q975"), ("ci_low", "post_q025"), ("ci_high", "post_q975")):
                    if ent.get(k_dst) is None and pv.get(k_src) is not None:
                        ent[k_dst] = pv[k_src]
            else:
                v = _to_float(pv)
                if v is not None and ent.get("post_median") is None:
                    ent["post_median"] = v

        # Supplement from posterior_draws_summary.json
        if isinstance(pds_meta, dict):
            p_meds = pds_meta.get("posterior_median") if isinstance(pds_meta.get("posterior_median"), dict) else {}
            p_q025 = pds_meta.get("q025") if isinstance(pds_meta.get("q025"), dict) else {}
            p_q975 = pds_meta.get("q975") if isinstance(pds_meta.get("q975"), dict) else {}
            p_names = pds_meta.get("names") if isinstance(pds_meta.get("names"), list) else list(p_meds.keys())
            for pn in p_names:
                ent = merged_params.setdefault(str(pn), {})
                if ent.get("post_median") is None and pn in p_meds:
                    ent["post_median"] = p_meds[pn]
                if ent.get("post_q025") is None and pn in p_q025:
                    ent["post_q025"] = p_q025[pn]
                if ent.get("post_q975") is None and pn in p_q975:
                    ent["post_q975"] = p_q975[pn]

        # Supplement quantiles directly from posterior_draws*.csv (using weighted stats when CSV has weights!)
        if isinstance(draws_d, dict):
            col_stats = draws_d.get("column_stats") if isinstance(draws_d.get("column_stats"), dict) else {}
            for pn, st in col_stats.items():
                if not isinstance(st, dict):
                    continue
                ent = merged_params.setdefault(str(pn), {})
                for k_s in ("post_median", "post_mean", "post_sd", "post_q25", "post_q75"):
                    if ent.get(k_s) is None and st.get(k_s) is not None:
                        ent[k_s] = st[k_s]
                if ent.get("post_q025") is None and not ent.get("post_95ci"):
                    ent["post_q025"] = st.get("post_q025")
                    ent["post_q975"] = st.get("post_q975")

        # Attach per-param diagnostics where recorded
        for pn, ent in merged_params.items():
            if ent.get("rhat") is None and pn in rhat_map:
                ent["rhat"] = rhat_map[pn]
            if ent.get("ess") is None and pn in ess_map:
                ent["ess"] = ess_map[pn]
            if ent.get("tail_ess") is None and pn in tess_map:
                ent["tail_ess"] = tess_map[pn]
            if ent.get("mcse") is None and pn in mcse_map:
                ent["mcse"] = mcse_map[pn]

        is_degen = bool(h_meta.get("degenerate") or c_meta.get("degenerate"))
        if not merged_params and not draws_d and not is_degen:
            continue

        src_tags = ["calibration.json"]
        if draws_d is not None:
            src_tags.append(str(draws_d.get("source_file") or "posterior_draws.csv"))
        rm_raw = _first_not_none(h_meta.get("rhat_max"), c_meta.get("rhat_max"), cal.get("rhat_max") if total_hyps_est == 1 else None)
        rm_val, rm_inf = _parse_rhat(rm_raw, bool(h_meta.get("rhat_max_inf") or c_meta.get("rhat_max_inf")))
        raw_ca = h_meta.get("chain_loglik_agreement")
        ca_list = [c for c in raw_ca if isinstance(c, dict)] if isinstance(raw_ca, list) else []
        hyps[hk] = _finalize_hyp(
            hk,
            source=" + ".join(src_tags),
            sampler=str((cal.get("sampler") or {}).get("method") if isinstance(cal.get("sampler"), dict) else (cal.get("sampler") or "")),
            ess=_to_float(_first_not_none(h_meta.get("ess"), c_meta.get("ess"), cal.get("ess") if total_hyps_est == 1 else None)),
            rhat_max=rm_val,
            rhat_max_inf=rm_inf,
            pareto_k=_to_float(_first_not_none(h_meta.get("pareto_k"), cal.get("pareto_k") if total_hyps_est == 1 else None)),
            stacking_weight=_to_float(_first_not_none(h_meta.get("stacking_weight"), _match_key_ci(ens_w, hk))),
            degenerate=is_degen,
            stopped_reason=str(h_meta.get("stopped_reason") or c_meta.get("stopped_reason") or ""),
            params_map=merged_params,
            chain_agree=ca_list,
            draws=draws_d,
        )

    tot_flags = sum(
        (
            h["flags_summary"]["n_bad_rhat"]
            + h["flags_summary"]["n_low_ess"]
            + h["flags_summary"]["n_low_tail_ess"]
            + h["flags_summary"]["n_boundary"]
            + h["flags_summary"]["n_flagged_chains"]
            + (1 if h.get("degenerate") else 0)
        )
        for h in hyps.values()
    )
    return {
        "present": bool(hyps),
        "hypothesis_order": list(hyps.keys()),
        "hypotheses": hyps,
        "total_flags": tot_flags,
    }


def _extract_model_sources(app_dir: Path, *, allow_holdout: bool) -> dict[str, Any]:
    """Read-only, confined, secret-scrubbed model & contract source files for the Model Source tab."""
    max_files = 14
    max_bytes = 20 * 1024
    files_out: list[dict[str, Any]] = []
    excluded_sealed = 0

    def _add_file(rel: str, kind: str) -> None:
        if len(files_out) >= max_files:
            return
        fp = _confine_regular_file(app_dir, rel)
        if fp is None:
            return
        if _is_secret_filename(fp.name.lower()):
            return
        try:
            raw_chunk, total_size, truncated = _read_bounded_bytes(fp, max_bytes)
        except OSError:
            return
        text = _mask_secrets(raw_chunk.decode("utf-8", errors="replace"))
        files_out.append({
            "path": rel,
            "kind": kind,
            "size_kb": round(total_size / 1024.0, 1),
            "n_lines": text.count("\n") + (1 if text and not text.endswith("\n") else 0),
            "truncated": truncated,
            "content": text,
        })

    yaml_rels = ["decision_contract.yaml", "intervention_contract.yaml"]
    if allow_holdout:
        yaml_rels.extend(["output/model_spec.yaml", "model_spec.yaml"])
    else:
        for ms_rel in ("output/model_spec.yaml", "model_spec.yaml"):
            if _confine_regular_file(app_dir, ms_rel) is not None:
                excluded_sealed += 1
    for rel in yaml_rels:
        if any(f["path"] == rel for f in files_out):
            continue
        _add_file(rel, "yaml")

    model_dir = app_dir / "model"
    if _is_confined_dir(app_dir, model_dir):
        for p in sorted(model_dir.rglob("*.py")):
            if len(files_out) >= max_files:
                break
            if not p.is_file() or p.is_symlink():
                continue
            rel = p.relative_to(app_dir).as_posix()
            rel_parts_low = [pt.lower() for pt in p.relative_to(model_dir).parts]
            if "__pycache__" in rel or "_bak" in rel or not _is_confined_dir(model_dir, p.parent):
                continue
            if any(_is_secret_filename(pt) for pt in rel_parts_low):
                continue
            if not allow_holdout and _SEALED_EXCLUDED_MODEL_SCRIPT_RE.search(rel):
                excluded_sealed += 1
                continue
            _add_file(rel, "py")

    return {
        "present": bool(files_out),
        "files": files_out,
        "excluded_while_sealed": excluded_sealed,
    }


def _extract_policy_quantities(app_dir: Path, *, allow_holdout: bool) -> dict[str, Any]:
    """Extract unlocked policy answer, scenario comparisons, PSA summary & publication brief.

    Strictly withheld whenever the holdout seal is active (`not allow_holdout`).
    """
    if not allow_holdout:
        return {"present": False, "redacted_while_sealed": True}

    out_dir = app_dir / "output"
    if not out_dir.is_dir() or out_dir.is_symlink():
        return {"present": False, "redacted_while_sealed": False}

    # 1. answer.json
    answer_summary: dict[str, Any] = {}
    ans_p = _confine_regular_file(out_dir, "answer.json")
    if ans_p is not None:
        ans = _safe_json(ans_p)
        if ans:
            scalars: dict[str, Any] = {}
            for k, v in ans.items():
                if k in ("recommended_strategy", "recommended_strategy_description", "decision_readiness", "headline_recommendation", "executive_summary", "status", "verdict"):
                    if isinstance(v, (str, int, float, bool)):
                        answer_summary[k] = _mask_secrets(str(v))[:400] if isinstance(v, str) else v
                elif isinstance(v, (int, float, bool)):
                    scalars[str(k)] = _clean_metric_scalar(v)
            answer_summary["scalars"] = scalars
            sw = ans.get("stacking_weights")
            if isinstance(sw, dict):
                answer_summary["stacking_weights"] = {str(k): _to_float(v) for k, v in sw.items()}
            cavs = ans.get("caveats") or ans.get("limitations") or ans.get("key_uncertainties")
            if isinstance(cavs, list):
                answer_summary["caveats"] = [_mask_secrets(str(x))[:220] for x in cavs[:8]]

    # 2. scenarios.csv
    scenarios_block: dict[str, Any] = {"rows": [], "metrics": [], "perspectives": [], "scenarios": []}
    sc_p = _confine_regular_file(out_dir, "scenarios.csv")
    if sc_p is not None:
        try:
            with sc_p.open(encoding="utf-8", errors="replace") as fh:
                rd = csv.DictReader(fh)
                rows_sc: list[dict[str, Any]] = []
                seen_m: list[str] = []
                seen_p: list[str] = []
                seen_s: list[str] = []
                for idx_r, r in enumerate(rd):
                    if idx_r >= 400:
                        break
                    sc = str(r.get("scenario") or r.get("strategy") or "").strip()
                    met = str(r.get("metric") or r.get("outcome") or "").strip()
                    pers = str(r.get("perspective") or "all").strip()
                    pt = _to_float(_first_not_none(r.get("point"), r.get("value"), r.get("median"), r.get("mean")))
                    lo = _to_float(_first_not_none(r.get("ci_low"), r.get("q025"), r.get("lower")))
                    hi = _to_float(_first_not_none(r.get("ci_high"), r.get("q975"), r.get("upper")))
                    if not sc or not met or pt is None:
                        continue
                    if met not in seen_m:
                        seen_m.append(met)
                    if pers not in seen_p:
                        seen_p.append(pers)
                    if sc not in seen_s:
                        seen_s.append(sc)
                    rows_sc.append({
                        "scenario": sc,
                        "metric": met,
                        "perspective": pers,
                        "point": _round_sig(pt, 6),
                        "ci_low": _round_sig(lo, 6),
                        "ci_high": _round_sig(hi, 6),
                        "horizon": str(r.get("horizon") or "").strip(),
                        "units": str(r.get("units") or "").strip(),
                    })
                scenarios_block = {"rows": rows_sc, "metrics": seen_m, "perspectives": seen_p, "scenarios": seen_s}
        except (OSError, csv.Error):
            pass

    # 3. sensitivity.json
    sens_summary: dict[str, Any] = {}
    sens_p = _confine_regular_file(out_dir, "sensitivity.json")
    if sens_p is not None:
        sens = _safe_json(sens_p)
        if sens:
            if isinstance(sens.get("psa_design"), dict):
                sens_summary["psa_design"] = {
                    str(k): _clean_metric_scalar(v)
                    for k, v in list(sens["psa_design"].items())[:12]
                    if _clean_metric_scalar(v) is not None
                }
            for k in ("evpi", "n_psa_draws", "n_draws", "willingness_to_pay", "wtp_threshold", "dominant_strategy", "optimal_strategy"):
                if k in sens and _clean_metric_scalar(sens[k]) is not None:
                    sens_summary[k] = _clean_metric_scalar(sens[k])
            if isinstance(sens.get("strategies"), dict):
                sens_summary["n_strategies"] = len(sens["strategies"])
            elif isinstance(sens.get("strategies"), list):
                sens_summary["n_strategies"] = len(sens["strategies"])

    # 4. publication_brief.md
    brief_md = ""
    brief_trunc = False
    br_p = _confine_regular_file(out_dir, "publication_brief.md")
    if br_p is not None:
        try:
            raw_b, _, brief_trunc = _read_bounded_bytes(br_p, 24 * 1024)
            brief_md = _mask_secrets(raw_b.decode("utf-8", errors="replace"))
        except OSError:
            pass

    present = bool(answer_summary or scenarios_block["rows"] or sens_summary or brief_md)
    return {
        "present": present,
        "redacted_while_sealed": False,
        "answer": answer_summary,
        "scenarios": scenarios_block,
        "sensitivity": sens_summary,
        "brief_md": brief_md,
        "brief_truncated": brief_trunc,
    }

