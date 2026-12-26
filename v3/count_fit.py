"""Layer-1 domain-free sparse low-count training adequacy scoring (#632).

Applies ONLY on `split == "train"` to non-negative integer count series whose
mean count per cell is strictly below 2.0 (overall and per non-zero stratum)
with strictly adjacent discrete periods and at least 5 consecutive-period
blocks (from strata with >=2 blocks) of ~4 expected events, plus positive
CRPS skill over an all-zero baseline (`scaled_crps < 1.0`). Dense (mean >= 2),
continuous, negative, incomplete/gapped, degenerate-interval, or short
(<5 block) series return None so standard point-median WAPE is 100% unchanged.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

from v3.host_data import period_cmp_key, step_period

SPARSE_MEAN_MAX = 2.0
TARGET_EVENTS_PER_BLOCK = 4.0
MIN_SPARSE_BLOCKS = 5
_INT_TOL = 1e-9


def gini_half(vals):
    """Exact centered O(N log N) half Gini mean difference 0.5 * E|X - X'|."""
    m = vals.size
    if m <= 1:
        return 0.0
    xs = np.sort(vals)
    return float(np.dot(2.0 * np.arange(m, dtype=float) - (m - 1), xs - xs[0])) / (m * m)


def _extract_sparse_rows(obs_map, pred_groups, col, has_stratum):
    by_stratum = {}
    has_spread = False
    total_y = 0.0
    for key, y in obs_map.items():
        yv = float(y)
        if key not in pred_groups or yv < 0.0 or not yv.is_integer():
            return None
        samples = pred_groups[key][col].to_numpy(dtype=float)
        if not samples.size or not np.isfinite(samples).all():
            return None
        lo, hi, pm = samples.min(), samples.max(), float(samples.mean())
        st = key[1] if has_stratum else None
        if lo < 0.0 or not math.isfinite(pm) or (has_stratum and pd.isna(st)):
            return None
        has_spread = has_spread or (hi - lo > _INT_TOL)
        by_stratum.setdefault(st, []).append((key[0], yv, pm))
        total_y += yv
    return by_stratum if has_spread and 0.0 < total_y < SPARSE_MEAN_MAX * len(obs_map) else None


def _score_stratum_blocks(entries):
    ordered = sorted(entries, key=lambda item: period_cmp_key(item[0]))
    for a, b in zip(ordered, ordered[1:]):
        if (nxt := step_period(a[0])) is None or period_cmp_key(nxt) != period_cmp_key(b[0]):
            return None
    ys = [y for _, y, _ in ordered]
    n, s_obs = len(ys), sum(ys)
    if (s_mean := s_obs / n) >= SPARSE_MEAN_MAX:
        return None
    clim_s = n * gini_half(np.array(ys))
    diffs = [pm - y for _, y, pm in ordered]
    bsz = round(TARGET_EVENTS_PER_BLOCK / s_mean) if s_obs else n + 1
    if (nb := n // bsz) < 2:
        return sum(map(abs, diffs)), s_obs, 0, clim_s
    return sum(abs(sum(diffs[i * bsz : (None if i == nb - 1 else (i + 1) * bsz)])) for i in range(nb)), s_obs, nb, clim_s


def sparse_count_target_totals(obs_map, pred_groups, col, has_stratum):
    """Return `(block_abs_err, block_obs_sum, n_blocks, clim_crps_sum)` for eligible sparse counts, else None."""
    if (by_stratum := _extract_sparse_rows(obs_map, pred_groups, col, has_stratum)) is None:
        return None
    tot_e = tot_o = tot_b = tot_c = 0
    for entries in by_stratum.values():
        if (res := _score_stratum_blocks(entries)) is None:
            return None
        tot_e += res[0]
        tot_o += res[1]
        tot_b += res[2]
        tot_c += res[3]
    return (tot_e, tot_o, tot_b, tot_c) if tot_b >= MIN_SPARSE_BLOCKS and math.isfinite(tot_e + tot_o) else None


def _adjusted_wapes(per_target, sparse, fit_rows, units_mixed, policy):
    stats = {}
    for r in fit_rows:
        y = r["observed"]
        a = stats.setdefault(r["metric"], [0.0, 0.0, 0, 0, 0])
        a[0] += abs(r["modeled"] - y)
        a[1] += abs(y)
        nd = r["ci_high"] - r["ci_low"] > _INT_TOL and r["ci_low"] <= y <= r["ci_high"]
        a[4] += nd
        if y > 0.0:
            a[2] += nd
            a[3] += 1
    adj_e = raw_o = worst_w = 0.0
    any_sub = False
    for c, t in per_target.items():
        re, ro, hit, pos, ahit = stats.get(c, (0, 0, 0, 0, 0))
        raw_o += ro
        if (sp := sparse.get(c)) and pos and min(ahit / t["n_rows"], hit / pos) >= policy.holdout_coverage_min:
            adj_e += sp[0]
            worst_w = max(worst_w, sp[1])
            any_sub = True
        else:
            adj_e += re
            if ro and t["wape"] is not None:
                worst_w = max(worst_w, t["wape"])
    if not any_sub or not math.isfinite(adj_e + raw_o):
        return None
    adj_p = None if units_mixed else adj_e / raw_o
    return (adj_p, worst_w) if max(worst_w, adj_p or 0.0) <= policy.train_wape_max else None


def sparse_train_gate_wapes(split, pred_groups, obs_ctx, score_state, policy):
    """Attach `sparse_block_wape` on train targets and return `(pooled_wape, eq_wape)` for train gating."""
    head7, tail14 = score_state
    pooled_w, eq_w, per_target = head7[1], head7[2], head7[6]
    if split != "train":
        return pooled_w, eq_w
    obs_df, raw_pred_df, keys, obs_lookup_fn = obs_ctx
    sparse = {}
    for col, t_sum in per_target.items():
        obs_map, o_viols = obs_lookup_fn(obs_df, keys, col, "train")
        if o_viols or not (len(obs_df) == len(obs_map) == t_sum["n_rows"]) or (raw_pred_df[col] < 0).any():
            continue
        if (sp := sparse_count_target_totals(obs_map, pred_groups, col, len(keys) > 1)) is None:
            continue
        t_sum["sparse_block_wape"] = (blk_wape := sp[0] / sp[1])
        if blk_wape <= policy.train_wape_max and t_sum["scaled_crps"] < min(1.0, sp[3] / sp[1] + policy.persistence_skill_tol):
            sparse[col] = (sp[0], blk_wape)
    cands = [w for w in (pooled_w, eq_w) if w is not None]
    if not sparse or not all(math.isfinite(w) for w in cands) or max(cands) <= policy.train_wape_max:
        return pooled_w, eq_w
    return _adjusted_wapes(per_target, sparse, tail14[5], tail14[8], policy) or (pooled_w, eq_w)
