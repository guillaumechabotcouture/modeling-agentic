"""Layer-1 ordered posterior convergence, importance-weight, and surrogate auditor.

Imports only Layer-0 modules (v3.error_codes, v3.schema) and v3.posterior_io
plus numpy/scipy. Re-exports save_posterior_netcdf. Zero domain literals.
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
from scipy import stats

from v3.error_codes import CheckState, FailureCode, PolicyThresholds, Violation
from v3.posterior_io import (
    bulk_ess,
    decode_str,
    effective_bulk_ess,
    is_constant_array,
    is_strict_bool_array,
    load_netcdf_bundle,
    load_npz_bundle,
    parse_pos_int_stat,
    save_posterior_netcdf,
    split_rhat_rank_normalized,
    unwrap_padded_scalar,
)
from v3.schema import HypothesisRef, ManifestV2

__all__ = [
    "artifact_max_rhat",
    "audit_posterior_artifact",
    "bulk_ess",
    "compute_bundle_max_rhat",
    "save_posterior_netcdf",
    "split_rhat_rank_normalized",
]

_ALLOWED_FIDELITY_STATUS = frozenset({"verified_ok", "verified_warn", "ok"})


def _fail(code, subj, detail, obs=None, lim=None):
    return Violation(code, CheckState.FAIL, subj, observed=obs, limit=lim, detail=detail)


def _fin(val):
    return float(val) if math.isfinite(val) else None


def _safe_flat(x):
    try:
        return np.asarray(x, dtype=float).ravel()
    except (TypeError, ValueError):
        return None


def _strict_bool_all_true(raw):
    arr = unwrap_padded_scalar(raw)
    return is_strict_bool_array(raw) and bool(all(bool(x) for x in arr))


def estimate_pareto_k(log_weights: np.ndarray) -> float:
    """Estimate Pareto-k tail index from importance log-weights."""
    fin = log_weights[np.isfinite(log_weights)]
    if fin.size < 10 or float(np.ptp(fin)) <= 1e-12:
        return 0.0
    w_sorted = np.sort(np.exp(fin - float(fin.max())))
    m = min(w_sorted.size // 5, max(10, int(3.0 * math.sqrt(w_sorted.size))))
    if m < 10 or m >= w_sorted.size:
        return 0.0
    excess = w_sorted[-m:] - float(w_sorted[-m - 1])
    if float(excess.max()) <= 1e-15:
        return 0.0
    try:
        return float(stats.genpareto.fit(excess, floc=0.0)[0])
    except Exception:
        return float("nan")


def worst_rhat(arr: np.ndarray, rep_id: np.ndarray | None) -> float:
    """Compute worst split-R-hat across all chains, within replicates, and across replicate means."""
    vals = [split_rhat_rank_normalized(arr)]
    if rep_id is not None and len(rep_id) == arr.shape[0]:
        means = []
        for rv in np.unique(rep_id):
            sub = arr[rep_id == rv]
            if sub.shape[0] >= 2:
                vals.append(split_rhat_rank_normalized(sub))
            means.append(sub.mean(axis=0))
        if len(means) >= 2:
            vals.append(split_rhat_rank_normalized(np.vstack(means)))
    return float("inf") if any(not math.isfinite(v) for v in vals) else max(vals)


def cross_rep_rhat(arr: np.ndarray, rep: np.ndarray) -> float:
    """Compute cross-replicate split-R-hat for either (n_rep, n_draw) or (1, n_total) weighted arrays."""
    if arr.shape[0] == rep.size and arr.shape[0] >= 2:
        return worst_rhat(arr, rep)
    if arr.shape[0] == 1 and arr.shape[1] == rep.size:
        groups = [arr[0, rep == rv] for rv in np.unique(rep)]
        mlen = min(g.size for g in groups)
        return split_rhat_rank_normalized(np.vstack([g[:mlen] for g in groups])) if mlen >= 4 else float("nan")
    return float("nan")


# ---------------------------------------------------------------------------
# Parameter, Provenance, MCMC, Weighted SMC/ABC, and Surrogate Audits
# ---------------------------------------------------------------------------


def _audit_provenance(bundle, spec, *, check_chain_order):
    viols = []
    if bundle.bad_dims:
        viols.append(_fail(FailureCode.SCHEMA_VALIDATION_ERROR, spec.id, f"invalid posterior dims: {bundle.bad_dims}"))
    if check_chain_order and "draws_ordered" in bundle.sample_stats:
        if not _strict_bool_all_true(bundle.sample_stats["draws_ordered"]):
            viols.append(_fail(FailureCode.PERMUTED_OR_SHUFFLED_DRAWS, spec.id, "draws_ordered must be strict True"))
    if bundle.draw_coords is None:
        if spec.inference_kind == "mcmc":
            viols.append(
                Violation(FailureCode.UNVERIFIED_REQUIRED_INVARIANT, CheckState.UNVERIFIED, spec.id, detail="MCMC missing draw coord")
            )
    else:
        dc = np.asarray(bundle.draw_coords)
        if dc.ndim != 1 or dc.size == 0 or not np.issubdtype(dc.dtype, np.number):
            viols.append(_fail(FailureCode.PERMUTED_OR_SHUFFLED_DRAWS, spec.id, "invalid draw coordinate array"))
        else:
            dcf = dc.astype(float)
            if not np.isfinite(dcf).all() or (dcf.size >= 2 and not bool(np.all(np.diff(dcf) > 0.0))):
                viols.append(_fail(FailureCode.PERMUTED_OR_SHUFFLED_DRAWS, spec.id, "non-monotonic or duplicate draw coords"))
    return viols


def _expand_param(name, arr):
    if arr.ndim == 2:
        return [(name, arr)]
    flat = arr.reshape(arr.shape[0], arr.shape[1], -1)
    return [(f"{name}[{j}]", flat[:, :, j]) for j in range(flat.shape[2])]


def _audit_param_components(p, raw, spec, valid):
    viols = []
    for comp_name, arr in _expand_param(p.name, raw):
        c_subj = f"{spec.id}:{comp_name}"
        if not np.isfinite(arr).all():
            viols.append(_fail(FailureCode.NONFINITE_OUTPUT, c_subj, "non-finite draws"))
            continue
        if is_constant_array(arr):
            viols.append(_fail(FailureCode.PARAMETER_ORDER_OR_BOUND_FAIL, c_subj, "constant/frozen param", 0.0))
            continue
        lo, hi = float(arr.min()), float(arr.max())
        if p.lower is not None and lo < p.lower - 1e-12:
            viols.append(_fail(FailureCode.PARAMETER_ORDER_OR_BOUND_FAIL, c_subj, "below lower bound", lo, p.lower))
        if p.upper is not None and hi > p.upper + 1e-12:
            viols.append(_fail(FailureCode.PARAMETER_ORDER_OR_BOUND_FAIL, c_subj, "above upper bound", hi, p.upper))
        valid[comp_name] = arr
    return viols


def _audit_params(bundle, spec, manifest):
    cal_params = [
        p for p in manifest.parameters
        if p.role == "calibrated" and (p.hypothesis_ids is None or spec.id in p.hypothesis_ids)
    ]
    if not cal_params:
        return [Violation(FailureCode.UNVERIFIED_REQUIRED_INVARIANT, CheckState.UNVERIFIED, spec.id, detail="no calibrated params")], {}
    viols, valid = [], {}
    for p in cal_params:
        subj = f"{spec.id}:{p.name}"
        if p.name in bundle.bad_params:
            viols.append(_fail(FailureCode.SCHEMA_VALIDATION_ERROR, subj, "non-numeric calibrated param"))
        elif p.name not in bundle.posterior:
            viols.append(_fail(FailureCode.PARAMETER_ORDER_OR_BOUND_FAIL, subj, "missing calibrated param"))
        elif spec.inference_kind == "mcmc" and not bundle.has_chain_dim.get(p.name, False):
            viols.append(_fail(FailureCode.PERMUTED_OR_SHUFFLED_DRAWS, subj, "MCMC posterior missing chain dim"))
        elif bundle.posterior[p.name].ndim < 2 or bundle.posterior[p.name].size == 0:
            viols.append(_fail(FailureCode.SCHEMA_VALIDATION_ERROR, subj, f"malformed shape {bundle.posterior[p.name].shape}"))
        else:
            viols.extend(_audit_param_components(p, bundle.posterior[p.name], spec, valid))
    return viols, valid


def _check_rep_and_draw_lens(valid, bundle, spec):
    viols = []
    dc = np.asarray(bundle.draw_coords) if bundle.draw_coords is not None else None
    rep = np.asarray(bundle.replicate_id) if bundle.replicate_id is not None else None
    if rep is not None and (rep.ndim != 1 or np.unique(rep).size < 2):
        viols.append(_fail(FailureCode.SCHEMA_VALIDATION_ERROR, spec.id, "replicate_id must be 1-D with >= 2 replicates"))
    for name, arr in valid.items():
        if dc is not None and dc.ndim == 1 and arr.shape[1] != dc.size:
            viols.append(_fail(FailureCode.SCHEMA_VALIDATION_ERROR, f"{spec.id}:{name}", f"draw len {arr.shape[1]} != coord {dc.size}"))
        if rep is not None and rep.ndim == 1 and arr.shape[0] != rep.size:
            msg = f"chain len {arr.shape[0]} != replicate_id {rep.size}"
            viols.append(_fail(FailureCode.SCHEMA_VALIDATION_ERROR, f"{spec.id}:{name}", msg))
    return viols


def _audit_mcmc(valid, bundle, spec, policy, is_deep):
    if not valid:
        return []
    viols = _check_rep_and_draw_lens(valid, bundle, spec)
    ess_floor = policy.ess_min(is_deep=is_deep)
    valid_rep = None if viols else bundle.replicate_id
    for name, arr in valid.items():
        subj = f"{spec.id}:{name}"
        if arr.shape[0] < 2:
            viols.append(_fail(FailureCode.POSTERIOR_RHAT_FAIL, subj, "MCMC requires >= 2 chains", float(arr.shape[0]), 2.0))
            continue
        rhat = worst_rhat(arr, valid_rep)
        if not math.isfinite(rhat) or rhat > policy.rhat_max:
            viols.append(_fail(FailureCode.POSTERIOR_RHAT_FAIL, subj, "split-R-hat > limit", _fin(rhat), policy.rhat_max))
        ess_v = effective_bulk_ess(arr, valid_rep)
        if not math.isfinite(ess_v) or ess_v + 1e-9 < ess_floor:
            viols.append(_fail(FailureCode.POSTERIOR_ESS_FAIL, subj, "bulk ESS < floor", _fin(ess_v), ess_floor))
    return viols


def _check_weighted_unique(bundle, valid, w, spec, min_u):
    if not valid:
        return []
    mat = np.column_stack([a.ravel() for a in valid.values()])
    pos = mat[w > 0.0]
    n_u = int(len(np.unique(pos, axis=0))) if len(pos) else 0
    for k in ("n_unique_accepted", "n_accepted"):
        if k in bundle.sample_stats:
            u_arr = _safe_flat(unwrap_padded_scalar(bundle.sample_stats[k]))
            if u_arr is None or u_arr.size == 0 or not np.isfinite(u_arr).all():
                return [_fail(FailureCode.SCHEMA_VALIDATION_ERROR, spec.id, f"invalid {k}")]
            n_u = min(n_u, int(u_arr.min()))
    if n_u < min_u:
        return [_fail(FailureCode.POSTERIOR_ESS_FAIL, spec.id, "unique particles < min", float(n_u), float(min_u))]
    return []


def _check_pareto(bundle, lw, spec, policy):
    if "pareto_k" in bundle.sample_stats:
        pk_arr = _safe_flat(unwrap_padded_scalar(bundle.sample_stats["pareto_k"]))
        if pk_arr is None or pk_arr.size == 0:
            return [_fail(FailureCode.SCHEMA_VALIDATION_ERROR, spec.id, "invalid pareto_k")]
        pk = float(pk_arr.max()) if np.isfinite(pk_arr).all() else float("nan")
    else:
        pk = estimate_pareto_k(lw)
    if not math.isfinite(pk) or pk > policy.pareto_k_max:
        return [_fail(FailureCode.POSTERIOR_ESS_FAIL, spec.id, "Pareto-k > limit", _fin(pk), policy.pareto_k_max)]
    return []


def _check_weighted_ancestors(bundle, spec, min_u):
    if "n_unique_ancestors" not in bundle.sample_stats:
        return []
    anc = _safe_flat(unwrap_padded_scalar(bundle.sample_stats["n_unique_ancestors"]))
    if anc is None or anc.size == 0 or not np.isfinite(anc).all():
        return [_fail(FailureCode.SCHEMA_VALIDATION_ERROR, spec.id, "invalid n_unique_ancestors")]
    floor, obs = float(max(20, min_u // 4)), float(anc.min())
    return [_fail(FailureCode.POSTERIOR_ESS_FAIL, spec.id, "unique ancestors < floor", obs, floor)] if obs < floor else []


def _check_rep_rhats(valid, rep, spec, policy):
    viols = []
    for name, arr in valid.items():
        if arr.shape[0] != rep.size and not (arr.shape[0] == 1 and arr.shape[1] == rep.size):
            viols.append(_fail(FailureCode.SCHEMA_VALIDATION_ERROR, f"{spec.id}:{name}", "replicate_id length mismatch"))
            continue
        rhat = cross_rep_rhat(arr, rep)
        if not math.isfinite(rhat) or rhat > policy.rhat_max:
            viols.append(
                _fail(FailureCode.POSTERIOR_RHAT_FAIL, f"{spec.id}:{name}", "cross-rep R-hat > limit", _fin(rhat), policy.rhat_max)
            )
    return viols


def _parse_ind_runs(bundle, spec, need_rep, s_msg):
    if "independent_runs" not in bundle.sample_stats:
        return False, None, []
    n_runs = parse_pos_int_stat(bundle.sample_stats["independent_runs"])
    if n_runs is None:
        return True, None, [_fail(FailureCode.SCHEMA_VALIDATION_ERROR, spec.id, "invalid independent_runs")]
    if n_runs < 2 and need_rep:
        return True, n_runs, [_fail(FailureCode.POSTERIOR_RHAT_FAIL, spec.id, s_msg, float(n_runs), 2.0)]
    return True, n_runs, []


def _check_weighted_replication(bundle, valid, spec, policy, is_deep):
    multi_row = any(a.shape[0] >= 2 for a in valid.values())
    need_rep = is_deep and spec.inference_kind in ("abc_smc", "smc") and multi_row
    s_msg = "sliced single population cannot satisfy multi-run replication"
    has_ind, n_runs, viols = _parse_ind_runs(bundle, spec, need_rep, s_msg)
    if bundle.replicate_id is None:
        if need_rep and not has_ind:
            m = "missing replication provenance for deep multi-row weighted posterior"
            viols.append(_fail(FailureCode.POSTERIOR_RHAT_FAIL, spec.id, m))
            return viols
        if multi_row and n_runs is not None and n_runs >= 2:
            if any(a.shape[0] != n_runs for a in valid.values()):
                viols.append(_fail(FailureCode.POSTERIOR_RHAT_FAIL, spec.id, f"independent_runs ({n_runs}) != row count"))
                return viols
            viols.extend(_check_rep_rhats(valid, np.arange(n_runs), spec, policy))
        return viols
    rep = np.asarray(bundle.replicate_id)
    if rep.ndim != 1:
        return viols + [_fail(FailureCode.SCHEMA_VALIDATION_ERROR, spec.id, "replicate_id must be 1-D")]
    n_uniq = int(np.unique(rep).size)
    if n_runs is not None and n_runs != n_uniq:
        c_msg = f"contradictory independent_runs ({n_runs}) vs replicate_id ({n_uniq} unique)"
        viols.append(_fail(FailureCode.POSTERIOR_RHAT_FAIL, spec.id, c_msg, float(n_runs), float(n_uniq)))
    if n_uniq < 2:
        use_rhat = multi_row or (n_runs is not None and n_runs >= 2)
        code = FailureCode.POSTERIOR_RHAT_FAIL if use_rhat else FailureCode.SCHEMA_VALIDATION_ERROR
        return viols + [_fail(code, spec.id, s_msg if multi_row else "replicate_id requires >= 2", float(n_uniq), 2.0)]
    return viols + _check_rep_rhats(valid, rep, spec, policy)


def _audit_weighted(bundle, valid, spec, policy, is_deep):
    lw_raw = bundle.sample_stats.get("log_weight")
    if lw_raw is None:
        return [_fail(FailureCode.POSTERIOR_ESS_FAIL, spec.id, "missing log_weight")]
    lw = _safe_flat(lw_raw)
    if lw is None or lw.size == 0:
        return [_fail(FailureCode.SCHEMA_VALIDATION_ERROR, spec.id, "non-numeric or empty log_weight")]
    if valid:
        sizes = {a.size for a in valid.values()}
        if len(sizes) > 1 or lw.size != next(iter(sizes)):
            return [_fail(FailureCode.SCHEMA_VALIDATION_ERROR, spec.id, f"unequal particle lengths {sorted(sizes)} vs lw {lw.size}")]
    if np.any(np.isnan(lw) | np.isposinf(lw)) or not np.isfinite(lw).any():
        return [_fail(FailureCode.NONFINITE_OUTPUT, spec.id, "invalid log_weight")]
    w = np.exp(lw - float(lw.max()))
    w /= float(w.sum())
    ess_floor = policy.ess_min(is_deep=is_deep)
    kish = float(1.0 / np.sum(w * w))
    viols = []
    if kish + 1e-9 < ess_floor:
        viols.append(_fail(FailureCode.POSTERIOR_ESS_FAIL, spec.id, "Kish ESS < floor", kish, ess_floor))
    viols.extend(_check_pareto(bundle, lw, spec, policy))
    min_u = policy.min_abc_accepted if spec.inference_kind == "abc_smc" else int(math.ceil(ess_floor))
    viols.extend(_check_weighted_unique(bundle, valid, w, spec, min_u))
    viols.extend(_check_weighted_ancestors(bundle, spec, min_u))
    viols.extend(_check_weighted_replication(bundle, valid, spec, policy, is_deep))
    return viols


def _surrogate_ll_count(audit):
    if "true_ll" not in audit or "surrogate_ll" not in audit:
        return None, False
    t_ll, s_ll = _safe_flat(audit["true_ll"]), _safe_flat(audit["surrogate_ll"])
    if t_ll is None or s_ll is None or t_ll.shape != s_ll.shape:
        return 0, True
    if not (np.isfinite(t_ll).all() and np.isfinite(s_ll).all()):
        return min(t_ll.size, s_ll.size), True
    return min(t_ll.size, s_ll.size), False


def _audit_surrogate_ll(audit, spec, policy):
    ll_cnt, bad_ll = _surrogate_ll_count(audit)
    n_ver = 0 if ll_cnt is None else ll_cnt
    if "n_verified" in audit:
        nv = _safe_flat(unwrap_padded_scalar(audit["n_verified"]))
        nv_val = int(nv.min()) if (nv is not None and nv.size and np.isfinite(nv).all()) else 0
        n_ver = nv_val if ll_cnt is None else min(n_ver, nv_val)
    for k in ("blowups", "n_blowups"):
        if k in audit:
            b_arr = _safe_flat(unwrap_padded_scalar(audit[k]))
            if b_arr is None or b_arr.size == 0 or not np.isfinite(b_arr).all() or float(b_arr.max()) > 0.0:
                bad_ll = True
    if bad_ll or n_ver < policy.min_surrogate_verified:
        lim = float(policy.min_surrogate_verified)
        return [_fail(FailureCode.SURROGATE_FIDELITY_FAIL, spec.id, "insufficient/non-finite surrogate evals", float(n_ver), lim)]
    return []


def _check_surr_bound(audit, key, spec, limit, msg):
    arr = _safe_flat(unwrap_padded_scalar(audit[key]))
    if arr is None or arr.size == 0 or not np.isfinite(arr).all() or float(arr.max()) > limit:
        obs = _fin(float(arr.max())) if (arr is not None and arr.size and np.isfinite(arr).all()) else None
        return [_fail(FailureCode.SURROGATE_FIDELITY_FAIL, spec.id, msg, obs, limit)]
    return []


def _audit_surrogate(bundle, spec, policy):
    audit, lim = bundle.surrogate_audit, float(policy.min_surrogate_verified)
    if not audit:
        return [_fail(FailureCode.SURROGATE_FIDELITY_FAIL, spec.id, "missing surrogate_audit", 0.0, lim)]
    viols = []
    exact_mh_ok = False
    if "exact_mh" in audit:
        if not is_strict_bool_array(audit["exact_mh"]):
            viols.append(_fail(FailureCode.SURROGATE_FIDELITY_FAIL, spec.id, "exact_mh must be strict bool"))
        else:
            exact_mh_ok = spec.inference_kind == "mcmc" and _strict_bool_all_true(audit["exact_mh"])
    if "independent_fresh_seed" in audit:
        if not _strict_bool_all_true(audit["independent_fresh_seed"]):
            viols.append(_fail(FailureCode.SURROGATE_FIDELITY_FAIL, spec.id, "independent_fresh_seed must be strict True"))
    elif not exact_mh_ok:
        viols.append(_fail(FailureCode.SURROGATE_FIDELITY_FAIL, spec.id, "independent_fresh_seed must be strict True"))
    if "fidelity_status" not in audit:
        viols.append(_fail(FailureCode.SURROGATE_FIDELITY_FAIL, spec.id, "missing fidelity_status"))
    else:
        statuses = [decode_str(x).strip().lower() for x in unwrap_padded_scalar(audit["fidelity_status"])]
        if not statuses or any(s not in _ALLOWED_FIDELITY_STATUS for s in statuses):
            viols.append(_fail(FailureCode.SURROGATE_FIDELITY_FAIL, spec.id, f"invalid fidelity_status: {statuses}"))
    if "true_blowup_pct" not in audit:
        viols.append(_fail(FailureCode.SURROGATE_FIDELITY_FAIL, spec.id, "missing true_blowup_pct"))
    else:
        viols.extend(_check_surr_bound(audit, "true_blowup_pct", spec, policy.surrogate_blowup_max_pct, "blowup_pct > limit"))
    viols.extend(_audit_surrogate_ll(audit, spec, policy))
    return viols


def _has_uniform_weights(lw_raw):
    lw = _safe_flat(lw_raw)
    return lw is not None and lw.size > 0 and np.isfinite(lw).all() and float(np.ptp(lw)) <= 1e-12


def _audit_sampling(bundle, valid, spec, policy, is_deep, has_chains):
    if spec.inference_kind == "mcmc":
        return _audit_mcmc(valid, bundle, spec, policy, is_deep)
    if spec.inference_kind in ("smc", "abc_smc"):
        return _audit_weighted(bundle, valid, spec, policy, is_deep)
    if "log_weight" in bundle.sample_stats:
        out = _audit_weighted(bundle, valid, spec, policy, is_deep)
        if has_chains and _has_uniform_weights(bundle.sample_stats["log_weight"]):
            out.extend(_audit_mcmc(valid, bundle, spec, policy, is_deep))
        return out
    if has_chains:
        return _audit_mcmc(valid, bundle, spec, policy, is_deep)
    return _audit_weighted(bundle, valid, spec, policy, is_deep)


def _chain_mode_rhat(valid, bundle) -> float:
    rep = np.asarray(bundle.replicate_id) if bundle.replicate_id is not None else None
    ok_rep = (
        rep is not None
        and rep.ndim == 1
        and np.unique(rep).size >= 2
        and all(a.shape[0] == rep.size for a in valid.values())
    )
    use_rep = rep if ok_rep else None
    vals = [worst_rhat(a, use_rep) if a.shape[0] >= 2 else float("inf") for a in valid.values()]
    return float("inf") if any(not math.isfinite(v) for v in vals) else max(vals)


def _rep_mode_rhat(valid, rep_raw) -> float | None:
    rep = np.asarray(rep_raw)
    if rep.ndim != 1 or np.unique(rep).size < 2:
        return None
    vals = [
        cross_rep_rhat(a, rep) for a in valid.values()
        if a.shape[0] == rep.size or (a.shape[0] == 1 and a.shape[1] == rep.size)
    ]
    if not vals:
        return None
    return float("inf") if any(not math.isfinite(v) for v in vals) else max(vals)


def compute_bundle_max_rhat(bundle, manifest: ManifestV2, spec: HypothesisRef) -> float | None:
    """Compute max split-R-hat across calibrated parameters (inf if non-finite, None if R-hat N/A)."""
    _, valid = _audit_params(bundle, spec, manifest)
    if not valid:
        return None
    has_chains = all(a.shape[0] >= 2 for a in valid.values()) and bundle.draw_coords is not None
    chain_mode = spec.inference_kind == "mcmc" or (
        spec.inference_kind == "surrogate_smc"
        and has_chains
        and ("log_weight" not in bundle.sample_stats or _has_uniform_weights(bundle.sample_stats["log_weight"]))
    )
    if chain_mode:
        return _chain_mode_rhat(valid, bundle)
    if bundle.replicate_id is not None:
        return _rep_mode_rhat(valid, bundle.replicate_id)
    if "independent_runs" in bundle.sample_stats:
        n_runs = parse_pos_int_stat(bundle.sample_stats["independent_runs"])
        if n_runs is not None and n_runs >= 2 and all(a.shape[0] == n_runs for a in valid.values()):
            return _rep_mode_rhat(valid, np.arange(n_runs))
    return None


def artifact_max_rhat(path: str | Path, *, spec: HypothesisRef, manifest: ManifestV2) -> tuple[float | None, bool]:
    """Return JSON-safe (finite max_rhat or None, rhat_nonfinite) for an .nc or .npz posterior artifact."""
    artifact = Path(path)
    if not artifact.is_file():
        return None, True
    declared = frozenset(p.name for p in manifest.parameters)
    try:
        bundle = load_npz_bundle(artifact, declared) if artifact.suffix == ".npz" else load_netcdf_bundle(artifact)
        mr = compute_bundle_max_rhat(bundle, manifest, spec)
    except Exception:
        return None, True
    if mr is None:
        return None, False
    if not math.isfinite(mr):
        return None, True
    return float(mr), False


def audit_posterior_artifact(
    path: str | Path,
    *,
    spec: HypothesisRef,
    manifest: ManifestV2,
    policy: PolicyThresholds,
    is_deep: bool = True,
) -> list[Violation]:
    """Audit an ArviZ .nc or structured .npz posterior artifact directly."""
    artifact = Path(path)
    if not artifact.is_file():
        return [_fail(FailureCode.SCHEMA_VALIDATION_ERROR, spec.id, f"artifact not found: {artifact}")]
    declared = frozenset(p.name for p in manifest.parameters)
    try:
        bundle = load_npz_bundle(artifact, declared) if artifact.suffix == ".npz" else load_netcdf_bundle(artifact)
    except Exception as exc:
        return [_fail(FailureCode.SCHEMA_VALIDATION_ERROR, spec.id, f"unreadable posterior artifact: {exc}")]
    p_viols, valid = _audit_params(bundle, spec, manifest)
    has_chains = bool(valid) and all(a.shape[0] >= 2 for a in valid.values()) and bundle.draw_coords is not None
    check_order = spec.inference_kind == "mcmc" or (
        spec.inference_kind == "surrogate_smc"
        and has_chains
        and ("log_weight" not in bundle.sample_stats or _has_uniform_weights(bundle.sample_stats["log_weight"]))
    )
    viols = _audit_provenance(bundle, spec, check_chain_order=check_order) + p_viols
    viols.extend(_audit_sampling(bundle, valid, spec, policy, is_deep, has_chains))
    if spec.effective_uses_surrogate or bool(bundle.surrogate_audit):
        viols.extend(_audit_surrogate(bundle, spec, policy))
    return viols
