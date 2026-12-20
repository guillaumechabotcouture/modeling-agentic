"""Layer-1 resilient posterior artifact loaders (.nc / .npz) and canonical NetCDF writer.

Stdlib + numpy + optional xarray/arviz only; zero domain literals.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping

import numpy as np

_STAT_KEYS = frozenset({"log_weight", "pareto_k", "n_unique_accepted", "n_accepted", "draws_ordered"})


def decode_str(val: Any) -> str:
    """Decode bytes/np.bytes_ to UTF-8 str cleanly."""
    return val.decode("utf-8", errors="replace") if isinstance(val, (bytes, np.bytes_)) else str(val)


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


def save_posterior_netcdf(
    path: str | Path,
    *,
    posterior: Mapping[str, np.ndarray],
    sample_stats: Mapping[str, Any] | None = None,
    surrogate_audit: Mapping[str, Any] | None = None,
    operational_prior: Mapping[str, np.ndarray] | None = None,
    coords: Mapping[str, Any] | None = None,
) -> Path:
    """Write a canonical h5netcdf DataTree without az.from_dict scalar NaN-padding."""
    import xarray as xr

    first = np.asarray(next(iter(posterior.values())))
    cd_shape = first.shape[:2] if first.ndim >= 2 else None
    groups: dict[str, Any] = {"posterior": _build_group_ds(posterior, cd_shape, coords)}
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
    if "replicate_id" in post_ds.coords:
        rep = np.asarray(post_ds.coords["replicate_id"].values)
    elif "replicate_id" in post_ds.data_vars:
        rep = np.asarray(post_ds["replicate_id"].values)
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


def load_netcdf_bundle(path: Path) -> PosteriorBundle:
    """Load a NetCDF InferenceData/DataTree artifact via xarray (h5netcdf) or ArviZ."""
    try:
        import xarray as xr

        with xr.open_datatree(path, engine="h5netcdf") as dt:
            ch = dt.children
            p_ds = dt["posterior"].ds if "posterior" in ch else None
            s_ds = dt["sample_stats"].ds if "sample_stats" in ch else None
            a_ds = dt["surrogate_audit"].ds if "surrogate_audit" in ch else None
            post, hc, bad, rep, dc = _extract_post_ds(p_ds)
            return PosteriorBundle(post, hc, bad, frozenset(), rep, dc, _ds_dict(s_ds), _ds_dict(a_ds))
    except ImportError:
        import arviz as az

        idata = az.from_netcdf(path)
        post, hc, bad, rep, dc = _extract_post_ds(getattr(idata, "posterior", None))
        return PosteriorBundle(
            post, hc, bad, frozenset(), rep, dc,
            _ds_dict(getattr(idata, "sample_stats", None)),
            _ds_dict(getattr(idata, "surrogate_audit", None)),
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
