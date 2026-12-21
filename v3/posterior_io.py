"""Layer-1 resilient posterior artifact loaders (.nc / .npz), NetCDF writer, and convergence stats.

Stdlib + numpy/scipy + optional xarray/arviz only; zero v3.* imports; zero domain literals.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
from scipy import stats

_STAT_KEYS = frozenset({
    "log_weight", "pareto_k", "n_unique_accepted", "n_accepted",
    "draws_ordered", "n_unique_ancestors", "independent_runs",
})


def decode_str(val: Any) -> str:
    """Decode bytes/np.bytes_ to UTF-8 str cleanly."""
    return val.decode("utf-8", errors="replace") if isinstance(val, (bytes, np.bytes_)) else str(val)


def is_strict_bool_array(raw: Any) -> bool:
    """Return True iff unwrapped scalar/array contains only strict Python/NumPy bools."""
    arr = unwrap_padded_scalar(raw)
    if arr.size == 0:
        return False
    return arr.dtype == np.bool_ or (arr.dtype == object and all(isinstance(x, (bool, np.bool_)) for x in arr))


def parse_pos_int_stat(raw: Any) -> int | None:
    """Parse a positive integer scalar stat (rejecting bools, NaN/Inf, floats with fractional part, or < 1)."""
    arr = unwrap_padded_scalar(raw)
    if arr.size == 0 or arr.dtype == np.bool_:
        return None
    if arr.dtype == object and any(isinstance(x, (bool, np.bool_)) for x in arr):
        return None
    try:
        vals = np.asarray(arr, dtype=float).ravel()
    except (TypeError, ValueError):
        return None
    if vals.size == 0 or not np.isfinite(vals).all() or float(vals.min()) < 1.0 or not bool(np.all(vals == np.floor(vals))):
        return None
    return int(vals.min())


def unwrap_padded_scalar(raw: Any) -> np.ndarray:
    """Unwrap az.from_dict NaN/None-padded scalar arrays when exactly 1 unique value exists."""
    arr = np.asarray(raw).ravel()
    if arr.size <= 1:
        return arr
    if arr.dtype == object:
        rem = [x for x in arr if x is not None and not (isinstance(x, (float, np.floating)) and math.isnan(float(x)))]
        if 0 < len(rem) < arr.size and all(x == rem[0] for x in rem):
            return np.array([rem[0]], dtype=object)
        return arr
    if np.issubdtype(arr.dtype, np.floating):
        rem = arr[~np.isnan(arr)]
        if 0 < rem.size < arr.size and np.isfinite(rem).all() and bool((rem == rem[0]).all()):
            return rem[:1]
    return arr


def _build_group_ds(mapping, cd_shape=None, extra_coords=None):
    import xarray as xr

    data_vars = {}
    for k, val in mapping.items():
        arr = np.asarray(val)
        if arr.ndim == 0:
            data_vars[k] = ((), arr)
        elif cd_shape is not None and arr.ndim >= 2 and arr.shape[:2] == cd_shape:
            extra = tuple(f"{k}_dim_{i}" for i in range(arr.ndim - 2))
            data_vars[k] = (("chain", "draw", *extra), arr)
        else:
            data_vars[k] = (tuple(f"{k}_dim_{i}" for i in range(arr.ndim)), arr)
    coords = dict(extra_coords or {})
    if cd_shape is not None:
        coords.setdefault("chain", np.arange(cd_shape[0]))
        coords.setdefault("draw", np.arange(cd_shape[1]))
    return xr.Dataset(data_vars, coords=coords)


def _reconcile_rep_ids(candidates: Sequence[Any]) -> tuple[np.ndarray | None, bool]:
    """Return (canonical_rep_id, conflict) across multiple replicate_id metadata sources."""
    arrs = [
        np.asarray(c[1] if isinstance(c, tuple) and len(c) == 2 and isinstance(c[0], str) else c)
        for c in candidates if c is not None
    ]
    if not arrs:
        return None, False
    ref = arrs[0]
    if any(ref.shape != o.shape or not np.array_equal(ref, o) for o in arrs[1:]):
        return None, True
    return ref, False


def save_posterior_netcdf(
    path: str | Path,
    *,
    posterior: Mapping[str, np.ndarray],
    sample_stats: Mapping[str, Any] | None = None,
    surrogate_audit: Mapping[str, Any] | None = None,
    operational_prior: Mapping[str, np.ndarray] | None = None,
    coords: Mapping[str, Any] | None = None,
    replicate_id: np.ndarray | Sequence[int] | None = None,
) -> Path:
    """Write a canonical h5netcdf DataTree without az.from_dict scalar NaN-padding."""
    import xarray as xr

    first = np.asarray(next(iter(posterior.values())))
    cd_shape = first.shape[:2] if first.ndim >= 2 else None
    p_coords = dict(coords or {})
    ss_rep = sample_stats.get("replicate_id") if isinstance(sample_stats, Mapping) else None
    rep_merged, conflict = _reconcile_rep_ids((p_coords.get("replicate_id"), replicate_id, ss_rep))
    if conflict:
        raise ValueError("conflicting replicate_id metadata across coords/replicate_id/sample_stats")
    if rep_merged is not None and "replicate_id" not in p_coords:
        rep_arr = np.asarray(rep_merged, dtype=int)
        if cd_shape is not None and rep_arr.ndim == 1 and rep_arr.size == cd_shape[0]:
            p_coords["replicate_id"] = ("chain", rep_arr)
        else:
            p_coords["replicate_id"] = rep_arr
    groups: dict[str, Any] = {"posterior": _build_group_ds(posterior, cd_shape, p_coords)}
    if sample_stats:
        groups["sample_stats"] = _build_group_ds(sample_stats, cd_shape)
    if surrogate_audit:
        groups["surrogate_audit"] = _build_group_ds(surrogate_audit)
    if operational_prior:
        groups["operational_prior"] = _build_group_ds(operational_prior, cd_shape)
    out = Path(path)
    xr.DataTree.from_dict(groups).to_netcdf(out, engine="h5netcdf")
    return out


@dataclass(frozen=True)
class PosteriorBundle:
    """Normalized in-memory representation of an audited .nc or .npz posterior artifact."""

    posterior: dict[str, np.ndarray]
    has_chain_dim: dict[str, bool]
    bad_dims: tuple[str, ...] = ()
    bad_params: frozenset[str] = frozenset()
    replicate_id: np.ndarray | None = None
    draw_coords: np.ndarray | None = None
    sample_stats: dict[str, np.ndarray] = field(default_factory=dict)
    surrogate_audit: dict[str, np.ndarray] = field(default_factory=dict)


def _align_da(da):
    dims = tuple(da.dims)
    if "chain" in dims and "draw" in dims:
        return da.transpose("chain", "draw", *(d for d in dims if d not in ("chain", "draw")))
    if "draw" in dims or "particle" in dims:
        lead = "draw" if "draw" in dims else "particle"
        return da.transpose(lead, *(d for d in dims if d != lead))
    return da


def _ds_dict(ds):
    if ds is None:
        return {}
    out = {str(k): np.asarray((_align_da(ds[k]) if str(k) == "log_weight" else ds[k]).values) for k in ds.data_vars}
    for ak, av in ds.attrs.items():
        if str(ak) not in out:
            out[str(ak)] = np.asarray(av)
    return out


def _extract_post_ds(post_ds):
    post, has_chain, bad_dims = {}, {}, []
    rep, draw_c = None, None
    if post_ds is None:
        return post, has_chain, (), rep, draw_c
    rep_c = np.asarray(post_ds.coords["replicate_id"].values) if "replicate_id" in post_ds.coords else None
    rep_v = np.asarray(post_ds["replicate_id"].values) if "replicate_id" in post_ds.data_vars else None
    rep, rep_bad = _reconcile_rep_ids((rep_c, rep_v))
    if rep_bad:
        bad_dims.append("conflicting replicate_id")
    if "draw" in post_ds.coords:
        draw_c = np.asarray(post_ds.coords["draw"].values)
    for name in post_ds.data_vars:
        key = str(name)
        if key == "replicate_id":
            continue
        dims = tuple(post_ds[name].dims)
        if "chain" in dims and "draw" in dims:
            post[key], has_chain[key] = np.asarray(_align_da(post_ds[name]).values, dtype=float), True
        elif "draw" in dims or "particle" in dims:
            post[key], has_chain[key] = np.asarray(_align_da(post_ds[name]).values, dtype=float)[np.newaxis, ...], False
        else:
            bad_dims.append(f"{key}:{dims}")
    return post, has_chain, tuple(bad_dims), rep, draw_c


def _merge_bundle_rep(bad, rep, s_dict, s_ds=None):
    cands = [rep, s_dict.get("replicate_id")]
    for attr in ("coords", "attrs"):
        src = getattr(s_ds, attr, ()) if s_ds is not None else ()
        if "replicate_id" in src:
            v = src["replicate_id"]
            cands.append(np.asarray(getattr(v, "values", v)))
    merged, conflict = _reconcile_rep_ids(cands)
    return (bad + ("conflicting replicate_id",), None) if conflict else (bad, merged)


def load_netcdf_bundle(path: Path) -> PosteriorBundle:
    """Load a NetCDF InferenceData/DataTree artifact via xarray (h5netcdf) or ArviZ."""
    try:
        import xarray as xr

        with xr.open_datatree(path, engine="h5netcdf") as dt:
            ch = dt.children
            p_ds = dt["posterior"].dataset if "posterior" in ch else None
            s_ds = dt["sample_stats"].dataset if "sample_stats" in ch else None
            a_ds = dt["surrogate_audit"].dataset if "surrogate_audit" in ch else None
            post, hc, bad, rep, dc = _extract_post_ds(p_ds)
            s_dict = _ds_dict(s_ds)
            bad, rep = _merge_bundle_rep(bad, rep, s_dict, s_ds)
            return PosteriorBundle(post, hc, bad, frozenset(), rep, dc, s_dict, _ds_dict(a_ds))
    except ImportError:
        import arviz as az

        idata = az.from_netcdf(path)
        s_ds = getattr(idata, "sample_stats", None)
        post, hc, bad, rep, dc = _extract_post_ds(getattr(idata, "posterior", None))
        s_dict = _ds_dict(s_ds)
        bad, rep = _merge_bundle_rep(bad, rep, s_dict, s_ds)
        return PosteriorBundle(
            post, hc, bad, frozenset(), rep, dc, s_dict, _ds_dict(getattr(idata, "surrogate_audit", None))
        )


def _unpack_npz_tensor(data, post, has_chain):
    names_key = next((k for k in ("param_names", "params") if k in data.files), None)
    if names_key is None:
        return set()
    names = [decode_str(n) for n in np.asarray(data[names_key]).ravel()]
    t_key = next((k for k in ("chains", "draws", "posterior") if k in data.files and np.asarray(data[k]).ndim == 3), None)
    if t_key is None:
        return {names_key}
    tensor = np.asarray(data[t_key], dtype=float)
    if tensor.shape[2] == len(names):
        for idx, pname in enumerate(names):
            post[pname], has_chain[pname] = tensor[:, :, idx], True
    return {names_key, t_key}


def load_npz_bundle(path: Path, declared_params: frozenset[str]) -> PosteriorBundle:
    """Load a structured .npz posterior bundle, skipping non-numeric metadata keys."""
    post, has_chain, s_stats, s_audit, bad_p = {}, {}, {}, {}, set()
    rep, dc = None, None
    with np.load(path, allow_pickle=False) as data:
        consumed = _unpack_npz_tensor(data, post, has_chain)
        for key in data.files:
            if key in consumed:
                continue
            val = np.asarray(data[key])
            if key == "replicate_id":
                rep = val
            elif key in ("draw", "draw_coords"):
                dc = val
            elif key.startswith("sample_stats/") or key in _STAT_KEYS:
                s_stats[key.split("/", 1)[-1]] = val
            elif key.startswith("surrogate_audit/"):
                s_audit[key.split("/", 1)[1]] = val
            else:
                name = key.split("/", 1)[-1]
                if val.dtype.kind in ("U", "S", "O") and name not in declared_params:
                    continue
                try:
                    arr = np.asarray(val, dtype=float)
                except (TypeError, ValueError):
                    bad_p.add(name)
                    continue
                post[name], has_chain[name] = (arr.reshape(1, -1), False) if arr.ndim == 1 else (arr, True)
    return PosteriorBundle(post, has_chain, (), frozenset(bad_p), rep, dc, s_stats, s_audit)


# ---------------------------------------------------------------------------
# Pure NumPy/SciPy Vehtari (2021) split-R-hat, bulk ESS, and Pareto-k
# ---------------------------------------------------------------------------


def is_constant_array(arr: np.ndarray) -> bool:
    """Return True if array is empty or numerically constant within 1e-12 relative range."""
    if arr.size == 0:
        return True
    return float(np.ptp(arr)) <= 1e-12 * max(1.0, float(np.max(np.abs(arr))))


def _split_chains(arr: np.ndarray) -> np.ndarray:
    half = arr.shape[1] // 2
    return np.concatenate([arr[:, :half], arr[:, arr.shape[1] - half :]], axis=0)


def _rank_norm(split: np.ndarray) -> np.ndarray:
    ranks = stats.rankdata(split.ravel(), method="average").reshape(split.shape)
    return stats.norm.ppf((ranks - 0.375) / (split.size + 0.25))


def _var_stats(z: np.ndarray) -> tuple[float, float, float]:
    s_len = z.shape[1]
    within = float(np.mean(np.var(z, axis=1, ddof=1)))
    between = float(s_len * np.var(z.mean(axis=1), ddof=1))
    return within, between, ((s_len - 1.0) / s_len) * within + (between / s_len)


def _rhat_core(z: np.ndarray) -> float:
    within, between, var_plus = _var_stats(z)
    if within <= 0.0:
        return 1.0 if between <= 0.0 else float("inf")
    return math.sqrt(var_plus / within)


def split_rhat_rank_normalized(chains_draws: np.ndarray) -> float:
    """Compute Vehtari (2021) rank-normalized split-R-hat (max of bulk and folded)."""
    arr = np.asarray(chains_draws, dtype=float)
    if arr.ndim != 2 or arr.shape[0] < 2 or arr.shape[1] < 4 or not np.isfinite(arr).all() or is_constant_array(arr):
        return float("nan")
    split = _split_chains(arr)
    folded = _split_chains(np.abs(arr - float(np.median(arr))))
    return max(_rhat_core(_rank_norm(split)), _rhat_core(_rank_norm(folded)))


def _geyer_tau(rho: np.ndarray, total: float) -> float:
    pair_sum, prev, k_stop = 0.0, float("inf"), 0
    for k in range(len(rho) // 2):
        pair = float(rho[2 * k] + rho[2 * k + 1])
        if pair < 0.0:
            break
        prev = min(prev, pair)
        pair_sum += prev
        k_stop = k + 1
    tau = -1.0 + 2.0 * pair_sum
    if 2 * k_stop < len(rho) and float(rho[2 * k_stop]) > 0.0:
        tau += float(rho[2 * k_stop])
    return max(1.0 / max(1.0, math.log10(max(total, 10.0))), tau)


def bulk_ess(chains_draws: np.ndarray) -> float:
    """Compute Vehtari (2021) rank-normalized bulk ESS via FFT autocovariance."""
    arr = np.asarray(chains_draws, dtype=float)
    arr = arr.reshape(1, -1) if arr.ndim == 1 else arr
    if arr.ndim != 2 or arr.shape[0] < 1 or arr.shape[1] < 4 or not np.isfinite(arr).all() or is_constant_array(arr):
        return 0.0
    split = _split_chains(arr)
    n_chains, s_len = split.shape
    z = _rank_norm(split)
    within, _, var_plus = _var_stats(z)
    if within <= 0.0 or var_plus <= 0.0:
        return 0.0
    c = z - z.mean(axis=1, keepdims=True)
    n_fft = 1 << (2 * s_len - 1).bit_length()
    fft_v = np.fft.rfft(c, n=n_fft, axis=1)
    acov = np.fft.irfft(fft_v * np.conj(fft_v), n=n_fft, axis=1)[:, :s_len] / float(s_len)
    rho = 1.0 - (within - np.mean(acov, axis=0)) / var_plus
    rho[0] = 1.0
    total = float(n_chains * s_len)
    return float(total / _geyer_tau(rho, total))


def _rep_var_ratio(mat: np.ndarray, rep_id: np.ndarray, uniq: np.ndarray) -> float | None:
    means = np.vstack([mat[rep_id == rv].mean(axis=0) for rv in uniq])
    vm = float(np.var(means))
    return float(np.var(mat)) / vm if vm > 1e-30 else None


def _rep_block_lag_rho(fft_v: np.ndarray, s_len: int, null_sq: float) -> float:
    """Compute mean excess all-lag circular cross-correlation over ALL walker pairs in bounded-memory blocks."""
    w_n, blk, tot_exc, tot_pairs = fft_v.shape[0], 16, 0.0, 0
    denom = max(1e-9, 1.0 - null_sq)
    for i0 in range(0, w_n, blk):
        a = fft_v[i0:i0 + blk]
        for j0 in range(i0, w_n, blk):
            b = fft_v[j0:j0 + blk]
            xc = np.fft.irfft(a[:, None, :] * np.conj(b[None, :, :]), n=s_len, axis=-1)
            rm = np.max(np.abs(xc), axis=-1)
            vals = rm[np.triu_indices(rm.shape[0], k=1)] if i0 == j0 else rm.ravel()
            exc = np.maximum(0.0, (vals * vals) - null_sq) / denom
            tot_exc += float(np.sum(np.sqrt(np.clip(exc, 0.0, 1.0))))
            tot_pairs += int(vals.size)
    return tot_exc / float(max(tot_pairs, 1))


def _lag_eff_walkers(mat: np.ndarray, rep_id: np.ndarray, uniq: np.ndarray) -> float:
    """Estimate Kish effective independent walkers per replicate via blockwise all-lag circular cross-correlation."""
    s_len = mat.shape[1]
    null_sq = min(0.95, (2.0 * math.log(max(s_len, 4)) + 4.0) / float(s_len))
    effs: list[float] = []
    for rv in uniq:
        sub = mat[rep_id == rv]
        w_n = sub.shape[0]
        if w_n < 2:
            effs.append(float(w_n))
            continue
        c = sub - sub.mean(axis=1, keepdims=True)
        norms = np.sqrt(np.sum(c * c, axis=1))
        if np.any(norms <= 1e-30):
            return 1.0
        fft_v = np.fft.rfft(c / norms[:, None], n=s_len, axis=1)
        rho_eff = _rep_block_lag_rho(fft_v, s_len, null_sq)
        effs.append(float(w_n) / (1.0 + float(w_n - 1) * rho_eff))
    return min(effs)


def _rep_batch_ess(mat: np.ndarray, rep_id: np.ndarray, uniq: np.ndarray) -> float:
    """Flegal-Jones replicate batch-means ESS (threshold-free; catches weak widespread delayed dependence)."""
    s_len = mat.shape[1]
    if s_len < 16:
        return float("inf")
    var_x = float(np.var(mat))
    if var_x <= 1e-30:
        return 0.0
    means = np.vstack([mat[rep_id == rv].mean(axis=0) for rv in uniq])
    best = float("inf")
    for b_cnt in (4, 8):
        b_len = s_len // b_cnt
        if b_len < 4:
            continue
        trim = means[:, :b_cnt * b_len].reshape(means.shape[0], b_cnt, b_len).mean(axis=2).ravel()
        vb = float(np.var(trim, ddof=1))
        if vb > 1e-30:
            best = min(best, (float(means.shape[0] * s_len) / float(b_len)) * (var_x / vb))
    return best


def _rep_eff_walkers(mats: tuple[np.ndarray, ...], rep_id: np.ndarray, uniq: np.ndarray, min_c: int) -> float | None:
    ratios = [_rep_var_ratio(m, rep_id, uniq) for m in mats]
    if any(r is None or not math.isfinite(r) for r in ratios):
        return None
    w_lag = min(_lag_eff_walkers(m, rep_id, uniq) for m in mats[1:])
    w_eff = min(float(min_c), w_lag, *(float(r) for r in ratios if r is not None))
    return w_eff if math.isfinite(w_eff) else 0.0


def _unique_perm_cap(arr: np.ndarray, w_ess: float) -> float:
    """Cap ESS when high-distinctness continuous chains are exact permutations of identical trajectories."""
    n_ch, s_len = arr.shape
    if s_len < 16 or float(np.median([np.unique(r).size for r in arr])) < 0.5 * float(s_len):
        return float("inf")
    n_dist = int(np.unique(np.sort(arr, axis=1), axis=0).shape[0])
    return float("inf") if n_dist >= n_ch else min((w_ess / float(n_ch)) * float(n_dist), float(n_dist * s_len))


def _unclustered_lag_cap(arr: np.ndarray, mats: tuple[np.ndarray, ...], w_ess: float) -> float:
    """Guard against duplicated, shifted, or independently permuted chains regardless of replicate_id."""
    n_ch = arr.shape[0]
    if n_ch < 2:
        return w_ess
    z0, u0 = np.zeros(n_ch, dtype=int), np.array([0], dtype=int)
    w_lag = min(_lag_eff_walkers(m, z0, u0) for m in mats[1:])
    if not math.isfinite(w_lag) or w_lag <= 0.0:
        return 0.0
    capped = min(w_ess, (w_ess / float(n_ch)) * w_lag)
    lag_cap = min(capped, w_lag * float(arr.shape[1])) if w_lag < 0.9 * float(n_ch) else capped
    return min(lag_cap, _unique_perm_cap(arr, w_ess))


def effective_bulk_ess(chains_draws: np.ndarray, rep_id: np.ndarray | None = None) -> float:
    """Compute dependence-aware bulk ESS using global & grouped lag caps, batch means, and variance ratios."""
    arr = np.asarray(chains_draws, dtype=float)
    w_ess = bulk_ess(arr)
    if not math.isfinite(w_ess) or w_ess <= 0.0:
        return 0.0
    if arr.ndim != 2:
        return w_ess
    folded_raw = np.abs(arr - float(np.median(arr)))
    mats: tuple[np.ndarray, ...] = (arr, _rank_norm(arr))
    if not is_constant_array(folded_raw):
        mats = (*mats, _rank_norm(folded_raw))
    g_cap = _unclustered_lag_cap(arr, mats, w_ess)
    if rep_id is None or len(rep_id) != arr.shape[0]:
        return g_cap
    uniq = np.unique(rep_id)
    counts = [int(np.sum(rep_id == rv)) for rv in uniq]
    if max(counts) < 2:
        return g_cap if uniq.size >= 2 else 0.0
    r_ess = min(bulk_ess(np.vstack([m[rep_id == rv].mean(axis=0) for rv in uniq])) for m in mats)
    if not math.isfinite(r_ess) or r_ess <= 0.0:
        return 0.0
    if uniq.size < 2:
        return float(min(g_cap, r_ess))
    b_ess = min(_rep_batch_ess(m, rep_id, uniq) for m in mats)
    w_eff = _rep_eff_walkers(mats, rep_id, uniq, min(counts))
    if w_eff is None:
        return float(min(g_cap, r_ess, b_ess))
    if w_eff <= 0.0:
        return 0.0
    w_avg = float(arr.shape[0]) / float(uniq.size)
    return float(min(g_cap, b_ess, w_eff * r_ess, (w_ess / w_avg) * w_eff))
