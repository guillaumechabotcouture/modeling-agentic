"""Layer-2 cleanroom subprocess proxy, bundle digest, atomic I/O, and posterior draw staging.

Defense-in-depth cleanroom isolation: primary holdout isolation is physical (vault data never
enters the visible workspace or cleanroom filesystem); a closure-bound CPython audit hook,
`O_NOFOLLOW` IPC reads, read-only model staging, and sanitized env vars add runtime tripwires.
Imports only Layer-0/1 modules plus stdlib/numpy/pandas. Zero domain literals.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import pickle
import shutil
import stat
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from v3.decide import StudyDecision
from v3.error_codes import CheckState, ClaimTier, FailureCode, PolicyThresholds, StudyVerdict, Violation
from v3.eval_protocol import ProbeOverrides
from v3.host_data import HostData
from v3.posterior_audit import artifact_max_rhat, audit_posterior_artifact
from v3.posterior_io import load_netcdf_bundle, load_npz_bundle
from v3.schema import HypothesisRef, ManifestV2, ReviewFinding, SchemaError

__all__ = [
    "CleanroomError",
    "CleanroomForecastProxy",
    "CleanroomPermissionError",
    "audit_all_posteriors",
    "compute_bundle_digest",
    "decision_from_dict",
    "decision_to_dict",
    "load_ensemble_draws",
    "load_hyp_posterior_cols",
    "read_text_nofollow",
    "viol_from_dict",
    "viol_to_dict",
    "write_json_atomic",
    "write_text_atomic",
]

_REPO_ROOT = Path(__file__).resolve().parents[1]

_SITECUSTOMIZE_SRC = """\
import json
import os
import sys
import threading

def _install_cleanroom_guard():
    cfg_path = os.environ.get("DMB_CLEANROOM_CONFIG")
    if not cfg_path:
        return
    with open(cfg_path, "r", encoding="utf-8") as fh:
        cfg = json.load(fh)
    forb = tuple(cfg.get("forbidden_roots", ()))
    ro_roots = tuple(cfg.get("readonly_roots", ()))
    block_net = bool(cfg.get("block_network", True))
    block_sub = bool(cfg.get("block_subprocess", True))
    local = threading.local()

    # Bind stdlib callables in closure so monkeypatching os.path cannot defeat checks.
    _abspath = os.path.abspath
    _realpath = os.path.realpath
    _fspath = os.fspath
    _fsdecode = os.fsdecode
    _sep = os.sep

    net_events = frozenset({
        "socket.connect", "socket.getaddrinfo", "socket.gethostbyname",
        "socket.sendto", "socket.sendmsg", "socket.bind",
        "http.client.connect", "http.client.send", "urllib.Request",
    })
    sub_events = frozenset({
        "subprocess.Popen", "os.system", "os.posix_spawn", "os.exec",
        "os.fork", "os.forkpty", "pty.spawn",
    })
    read_path_events = frozenset({
        "os.listdir", "os.scandir", "os.stat", "os.lstat",
        "os.chdir", "glob.glob", "glob.glob/2",
    })
    write_path_events = frozenset({
        "os.remove", "os.unlink", "os.rmdir", "os.mkdir", "os.makedirs",
        "os.rename", "os.replace", "os.truncate", "os.chmod", "os.symlink",
        "os.link", "shutil.rmtree", "shutil.move", "shutil.copyfile",
        "shutil.copytree",
    })
    w_flags = (
        getattr(os, "O_WRONLY", 0)
        | getattr(os, "O_RDWR", 0)
        | getattr(os, "O_CREAT", 0)
        | getattr(os, "O_TRUNC", 0)
        | getattr(os, "O_APPEND", 0)
    )

    def _coerce_raw(raw):
        if raw is None or isinstance(raw, int):
            return None
        if type(raw) is str:
            return raw if raw else None
        if type(raw) is bytes:
            return raw if raw else None
        try:
            conv = _fspath(raw)
        except TypeError:
            return None
        if isinstance(conv, str):
            return str(conv) if conv else None
        if isinstance(conv, bytes):
            return bytes(conv) if conv else None
        return None

    def _norm_checked(raw_prim):
        if raw_prim is None:
            return None
        text = _fsdecode(raw_prim)
        if not text:
            return None
        local.busy = True
        try:
            return (_abspath(text), _realpath(text))
        finally:
            local.busy = False

    def _hit(pair, roots):
        if pair is None or not roots:
            return False
        for cand in pair:
            for root in roots:
                if cand == root or cand.startswith(root + _sep):
                    return True
        return False

    def _is_write_open(args):
        mode = args[1] if len(args) > 1 else None
        if isinstance(mode, str) and any(ch in mode for ch in ("w", "a", "x", "+")):
            return True
        flags = args[2] if len(args) > 2 else 0
        return isinstance(flags, int) and bool(flags & w_flags)

    def _audit_hook(event, args):
        if getattr(local, "busy", False):
            return
        if block_net and event in net_events:
            raise PermissionError(f"cleanroom_blocked:{event}:network_disabled")
        if block_sub and event in sub_events:
            raise PermissionError(f"cleanroom_blocked:{event}:subprocess_disabled")
        if event == "open" and args:
            raw0 = _coerce_raw(args[0])
            pair = _norm_checked(raw0)
            if _hit(pair, forb):
                raise PermissionError("cleanroom_blocked:open:forbidden_root")
            if _is_write_open(args) and _hit(pair, ro_roots):
                raise PermissionError("cleanroom_blocked:open:readonly_root")
        elif event in read_path_events and args:
            raw0 = _coerce_raw(args[0])
            if _hit(_norm_checked(raw0), forb):
                raise PermissionError(f"cleanroom_blocked:{event}:forbidden_root")
        elif event in write_path_events and args:
            coerced = [_coerce_raw(raw) for raw in args[:2]]
            for raw_p in coerced:
                pair = _norm_checked(raw_p)
                if _hit(pair, forb):
                    raise PermissionError(f"cleanroom_blocked:{event}:forbidden_root")
                if _hit(pair, ro_roots):
                    raise PermissionError(f"cleanroom_blocked:{event}:readonly_root")

    sys._dmb_cleanroom_active = True
    sys.addaudithook(_audit_hook)

_install_cleanroom_guard()
del _install_cleanroom_guard
"""

_WORKER_SRC = """\
import importlib
import json
import pickle
import sys
from pathlib import Path

from v3.eval_protocol import ProbeOverrides
from v3.schema import SchemaError


def _write_json(path, payload):
    Path(path).write_text(json.dumps(payload), encoding="utf-8")


def _col_spec(pd, series):
    if isinstance(series.dtype, pd.PeriodDtype):
        freq = pd.PeriodIndex(series).freqstr
        return {"kind": "period", "freq": freq}, [None if pd.isna(v) else int(v.ordinal) for v in series]
    if pd.api.types.is_datetime64_any_dtype(series.dtype):
        tz = str(series.dt.tz) if getattr(series.dt, "tz", None) is not None else None
        return {"kind": "datetime", "tz": tz}, [None if pd.isna(v) else int(v.value) for v in series]
    if pd.api.types.is_bool_dtype(series.dtype):
        return {"kind": "bool"}, [None if pd.isna(v) else bool(v) for v in series]
    if pd.api.types.is_integer_dtype(series.dtype):
        nullable = bool(isinstance(series.dtype, pd.api.extensions.ExtensionDtype))
        return {"kind": "int", "nullable": nullable}, [None if pd.isna(v) else int(v) for v in series]
    if pd.api.types.is_float_dtype(series.dtype):
        return {"kind": "float"}, [None if pd.isna(v) else repr(float(v)) for v in series]
    return {"kind": "str"}, [None if pd.isna(v) else str(v) for v in series]


def _save_frame(pd, df, ipc_dir):
    cols = [str(c) for c in df.columns]
    if len(set(cols)) != len(cols):
        raise SchemaError("forecast_batch returned duplicate column names")
    specs = {}
    data = {}
    for col in df.columns:
        spec, vals = _col_spec(pd, df[col])
        specs[str(col)] = spec
        data[str(col)] = vals
    _write_json(ipc_dir / "result_frame.json", {"columns": cols, "rows": int(len(df)), "specs": specs, "data": data})


def main():
    mode = sys.argv[1]
    ipc_dir = Path(sys.argv[2])
    resp_path = ipc_dir / "response.json"
    try:
        if not getattr(sys, "_dmb_cleanroom_active", False):
            raise RuntimeError("cleanroom audit guard not active")
        mod = importlib.import_module("model.interface")
        fb = getattr(mod, "forecast_batch", None)
        f1 = getattr(mod, "forecast", None)
        if not callable(fb) and not callable(f1):
            raise SchemaError("model/interface.py must define callable forecast_batch or forecast")
        if mode == "smoke":
            _write_json(resp_path, {"ok": True, "has_forecast_batch": callable(fb), "has_forecast": callable(f1)})
            return 0
        import pandas as pd

        with open(ipc_dir / "request.pkl", "rb") as fh:
            req = pickle.load(fh)
        ovr_raw = req["overrides"]
        ovr = ProbeOverrides(**ovr_raw) if isinstance(ovr_raw, dict) else ovr_raw
        if callable(fb):
            runner = fb
        else:
            from v3.eval_protocol import make_batch_adapter

            runner = make_batch_adapter(f1).forecast_batch
        res = runner(
            req["draws"],
            req["data"],
            origin=req["origin"],
            horizon=req["horizon"],
            scenarios=req["scenarios"],
            seeds=req["seeds"],
            overrides=ovr,
        )
        if not isinstance(res, pd.DataFrame):
            raise SchemaError(f"forecast_batch must return DataFrame, got {type(res).__name__}")
        _save_frame(pd, res, ipc_dir)
        _write_json(resp_path, {"ok": True, "rows": int(len(res))})
        return 0
    except Exception as exc:
        msg = str(exc)
        if isinstance(exc, PermissionError) or "cleanroom_blocked:" in msg:
            code, etype = "HOLDOUT_EXPOSURE_BREACH", "PermissionError"
        elif isinstance(exc, SchemaError):
            code, etype = "SCHEMA_VALIDATION_ERROR", type(exc).__name__
        else:
            code, etype = "CLEANROOM_REPLAY_MISMATCH", type(exc).__name__
        _write_json(resp_path, {"ok": False, "error_type": etype, "failure_code": code, "message": msg})
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
"""


class CleanroomError(RuntimeError):
    """Typed cleanroom execution failure mapped to a closed FailureCode."""

    def __init__(self, failure_code: FailureCode, detail: str, *, stderr: str = "") -> None:
        super().__init__(detail)
        self.failure_code = failure_code
        self.detail = detail
        self.stderr = stderr


class CleanroomPermissionError(PermissionError, CleanroomError):
    """Raised when the cleanroom audit hook hard-blocks forbidden file or socket access."""

    def __init__(self, failure_code: FailureCode, detail: str, *, stderr: str = "") -> None:
        PermissionError.__init__(self, detail)
        self.failure_code = failure_code
        self.detail = detail
        self.stderr = stderr


# ---------------------------------------------------------------------------
# Atomic & Symlink-Safe I/O, Bundle Digest, Posterior Audit & Draw Extraction
# ---------------------------------------------------------------------------


def read_text_nofollow(path: Path) -> str:
    """Read a regular UTF-8 file without following symlinks (O_NOFOLLOW + S_ISREG)."""
    if path.is_symlink():
        raise CleanroomError(FailureCode.HOLDOUT_EXPOSURE_BREACH, f"Refusing symlink IPC file: {path.name}")
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
    try:
        fd = os.open(str(path), flags)
    except OSError as exc:
        raise CleanroomError(FailureCode.HOLDOUT_EXPOSURE_BREACH, f"Refusing unreadable/symlink file {path.name}: {exc}") from exc
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise CleanroomError(FailureCode.HOLDOUT_EXPOSURE_BREACH, f"Refusing non-regular file: {path.name}")
        with os.fdopen(fd, "r", encoding="utf-8") as fh:
            fd = -1
            return fh.read()
    finally:
        if fd >= 0:
            os.close(fd)


def write_text_atomic(path: Path, text: str) -> None:
    """Atomically write UTF-8 text via temp file + fsync + os.replace."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_name, path)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def write_json_atomic(path: Path, payload: Any) -> None:
    """Atomically write sorted pretty JSON."""
    write_text_atomic(path, json.dumps(payload, indent=2, sort_keys=True) + "\n")


def viol_to_dict(v: Violation) -> dict[str, Any]:
    """Serialize a Violation to a JSON-safe dict."""
    obs = float(v.observed) if (v.observed is not None and math.isfinite(float(v.observed))) else None
    lim = float(v.limit) if (v.limit is not None and math.isfinite(float(v.limit))) else None
    return {
        "code": v.code.value, "state": v.state.value, "subject": v.subject,
        "observed": obs, "limit": lim, "affected_claims": list(v.affected_claims), "detail": v.detail,
    }


def viol_from_dict(raw: Mapping[str, Any]) -> Violation:
    """Deserialize a Violation from a JSON dict."""
    return Violation(
        FailureCode(str(raw["code"])), CheckState(str(raw["state"])), str(raw["subject"]),
        raw.get("observed"), raw.get("limit"), tuple(str(x) for x in raw.get("affected_claims", ())),
        str(raw.get("detail", "")),
    )


def decision_to_dict(dec: StudyDecision) -> dict[str, Any]:
    """Serialize a StudyDecision to a JSON-safe dict."""
    return {
        "verdict": dec.verdict.value, "stage2a_unlock_allowed": bool(dec.stage2a_unlock_allowed),
        "claim_tiers": {k: v.value for k, v in dec.claim_tiers.items()},
        "blocking_violations": [viol_to_dict(v) for v in dec.blocking_violations],
        "restricting_violations": [viol_to_dict(v) for v in dec.restricting_violations],
        "open_pivotal_findings": [f.to_dict() for f in dec.open_pivotal_findings],
        "reasons": list(dec.reasons),
    }


def decision_from_dict(raw: Mapping[str, Any]) -> StudyDecision:
    """Deserialize a StudyDecision from a JSON dict."""
    return StudyDecision(
        StudyVerdict(str(raw["verdict"])), bool(raw["stage2a_unlock_allowed"]),
        {str(k): ClaimTier(str(v)) for k, v in dict(raw.get("claim_tiers", {})).items()},
        tuple(viol_from_dict(v) for v in raw.get("blocking_violations", ())),
        tuple(viol_from_dict(v) for v in raw.get("restricting_violations", ())),
        tuple(ReviewFinding.from_dict(f) for f in raw.get("open_pivotal_findings", ())),
        tuple(str(r) for r in raw.get("reasons", ())),
    )


def _safe_inside(app_root: Path, raw_path: str | Path, label: str) -> Path:
    p = Path(raw_path)
    cand = p if p.is_absolute() else (app_root / p)
    if cand.is_symlink() and not cand.resolve().is_relative_to(app_root):
        raise SchemaError(f"{label} symlink escapes app_dir: {cand}")
    resolved = cand.resolve()
    if not resolved.is_relative_to(app_root):
        raise SchemaError(f"{label} escapes app_dir: {raw_path}")
    return resolved


def _collect_model_files(app_root: Path) -> list[Path]:
    """Collect EVERY non-bytecode regular file under model/ (identical inventory for digest & staging)."""
    model_dir = app_root / "model"
    if not model_dir.exists() or not model_dir.is_dir():
        return []
    if model_dir.is_symlink() and not model_dir.resolve().is_relative_to(app_root):
        raise SchemaError(f"model directory symlink escapes app_dir: {model_dir}")
    files: list[Path] = []
    for root, dirs, names in os.walk(model_dir, followlinks=False):
        dirs[:] = [d for d in sorted(dirs) if d != "__pycache__"]
        root_p = Path(root)
        for name in sorted(names):
            if name.endswith((".pyc", ".pyo")):
                continue
            fp = _safe_inside(app_root, root_p / name, f"model_file({name})")
            if fp.is_file():
                files.append(fp)
    return files


def _collect_active_posterior_files(app_root: Path, manifest: ManifestV2) -> dict[str, Path]:
    found: dict[str, Path] = {}
    for hyp in manifest.active_hypotheses:
        p_main = _safe_inside(app_root, hyp.posterior_path, f"posterior_path({hyp.id})")
        if not p_main.is_file():
            raise SchemaError(f"Active posterior file not found for {hyp.id}: {hyp.posterior_path}")
        found[p_main.relative_to(app_root).as_posix()] = p_main
        for f_name, f_path in sorted(hyp.fold_posteriors.items()):
            p_fold = _safe_inside(app_root, f_path, f"fold_posterior({hyp.id}:{f_name})")
            if not p_fold.is_file():
                raise SchemaError(f"Active fold posterior not found for {hyp.id}:{f_name}: {f_path}")
            found[p_fold.relative_to(app_root).as_posix()] = p_fold
    return found


def compute_bundle_digest(app_dir: str | Path) -> str:
    """Compute deterministic SHA-256 over all staged model/** files, output/manifest.yaml, and active posteriors."""
    app_root = Path(app_dir).resolve()
    manifest_path = app_root / "output" / "manifest.yaml"
    manifest = ManifestV2.from_yaml_file(manifest_path)
    targets: dict[str, Path] = {"output/manifest.yaml": manifest_path.resolve()}
    for m_file in _collect_model_files(app_root):
        targets[m_file.relative_to(app_root).as_posix()] = m_file
    targets.update(_collect_active_posterior_files(app_root, manifest))
    hasher = hashlib.sha256()
    for rel_key in sorted(targets):
        data = targets[rel_key].read_bytes()
        hasher.update(rel_key.encode("utf-8") + b"\x00" + str(len(data)).encode("ascii") + b"\x00" + data + b"\x00")
    return f"sha256:{hasher.hexdigest()}"


def audit_all_posteriors(
    app_root: Path,
    manifest: ManifestV2,
    policy: PolicyThresholds,
    is_deep: bool,
) -> tuple[list[Violation], dict[str, Any]]:
    """Audit every active posterior_path and fold_posteriors entry in manifest."""
    viols: list[Violation] = []
    hyp_summary: dict[str, Any] = {}
    finite_rhats: list[float] = []
    any_nonfin = False
    for hyp in manifest.active_hypotheses:
        h_viols: list[Violation] = []
        h_rhat, h_nonfin = None, False
        try:
            p_main = _safe_inside(app_root, hyp.posterior_path, f"posterior_path({hyp.id})")
            h_viols.extend(audit_posterior_artifact(p_main, spec=hyp, manifest=manifest, policy=policy, is_deep=is_deep))
            h_rhat, h_nonfin = artifact_max_rhat(p_main, spec=hyp, manifest=manifest)
        except SchemaError as exc:
            h_viols.append(Violation(FailureCode.FROZEN_INTEGRITY_VIOLATION, CheckState.FAIL, hyp.id, detail=str(exc)))
        any_nonfin = any_nonfin or h_nonfin
        if h_rhat is not None:
            finite_rhats.append(h_rhat)
        fold_res: dict[str, int] = {}
        for f_name, f_path in sorted(hyp.fold_posteriors.items()):
            try:
                p_fold = _safe_inside(app_root, f_path, f"fold_posterior({hyp.id}:{f_name})")
                f_v = audit_posterior_artifact(p_fold, spec=hyp, manifest=manifest, policy=policy, is_deep=is_deep)
            except SchemaError as exc:
                f_v = [Violation(FailureCode.FROZEN_INTEGRITY_VIOLATION, CheckState.FAIL, f"{hyp.id}:{f_name}", detail=str(exc))]
            fold_res[f_name] = len(f_v)
            h_viols.extend(f_v)
        hyp_summary[hyp.id] = {
            "passed": len(h_viols) == 0, "n_violations": len(h_viols),
            "folds": fold_res, "max_rhat": h_rhat, "rhat_nonfinite": h_nonfin,
        }
        viols.extend(h_viols)
    top_rhat = None if (any_nonfin or not finite_rhats) else max(finite_rhats)
    return viols, {
        "all_passed": len(viols) == 0, "max_rhat": top_rhat,
        "rhat_nonfinite": any_nonfin, "hypotheses": hyp_summary,
    }


def _load_operational_prior_nc(path: Path) -> dict[str, np.ndarray]:
    if path.suffix != ".nc":
        return {}
    import xarray as xr

    with xr.open_datatree(path, engine="h5netcdf") as tree:
        if "operational_prior" not in tree.children:
            return {}
        ds = tree["operational_prior"].dataset
        if ds is None or len(ds.data_vars) == 0:
            return {}
        out: dict[str, np.ndarray] = {}
        for k in ds.data_vars:
            da = ds[k]
            dims = list(da.dims)
            if "chain" in dims and "draw" in dims:
                rest = [d for d in dims if d not in ("chain", "draw")]
                da = da.transpose("chain", "draw", *rest)
            out[str(k)] = np.asarray(da.values, dtype=float)
        return out


def _load_operational_prior_npz(path: Path, declared_ops: frozenset[str]) -> dict[str, np.ndarray]:
    if path.suffix != ".npz" or not declared_ops:
        return {}
    out: dict[str, np.ndarray] = {}
    with np.load(path, allow_pickle=False) as z:
        for name in declared_ops:
            for key in (f"operational_prior/{name}", name):
                if key in z.files:
                    out[name] = np.asarray(z[key], dtype=float)
                    break
    return out


def _flatten_param_cols(mapping: Mapping[str, np.ndarray]) -> tuple[dict[str, np.ndarray], int]:
    cols: dict[str, np.ndarray] = {}
    n_rows = 0
    for name, raw in mapping.items():
        arr = np.asarray(raw, dtype=float)
        if arr.ndim == 0:
            continue
        if arr.ndim <= 2:
            flat = arr.reshape(-1)
            n_rows = max(n_rows, flat.size)
            cols[name] = flat
        else:
            lead = arr.shape[0] * arr.shape[1]
            tail = int(np.prod(arr.shape[2:]))
            mat = arr.reshape(lead, tail)
            n_rows = max(n_rows, lead)
            for j in range(tail):
                cols[f"{name}[{j}]"] = mat[:, j]
    return cols, n_rows


def _sample_indices(n_total: int, k: int, sample_stats: Mapping[str, np.ndarray]) -> np.ndarray:
    k_use = max(1, min(int(k), int(n_total)))
    lw_raw = sample_stats.get("log_weight")
    if lw_raw is None:
        return np.linspace(0, n_total - 1, k_use, dtype=int)
    lw = np.asarray(lw_raw, dtype=float).ravel()
    if lw.size != n_total:
        raise SchemaError(f"sample_stats.log_weight length {lw.size} != n_draws {n_total}")
    if np.any(np.isnan(lw) | np.isposinf(lw)):
        raise SchemaError("sample_stats.log_weight contains NaN or +inf")
    fin_mask = np.isfinite(lw)
    if not np.any(fin_mask):
        raise SchemaError("sample_stats.log_weight has zero finite entries")
    # Uniform shortcut ONLY when EVERY particle has finite equal log weight (no -inf zero-prob particles!).
    if bool(np.all(fin_mask)) and float(np.ptp(lw)) <= 1e-12:
        return np.linspace(0, n_total - 1, k_use, dtype=int)
    max_lw = float(np.max(lw[fin_mask]))
    w = np.where(fin_mask, np.exp(np.where(fin_mask, lw - max_lw, -np.inf)), 0.0)
    w_sum = float(w.sum())
    if not (math.isfinite(w_sum) and w_sum > 0.0):
        raise SchemaError("Normalized posterior weights sum to zero or non-finite")
    cdf = np.cumsum(w / w_sum)
    u = (np.arange(k_use, dtype=float) + 0.5) / float(k_use)
    idx = np.clip(np.searchsorted(cdf, u, side="right"), 0, n_total - 1).astype(int)
    # Guarantee zero-probability particles are never selected due to floating-point boundary ties
    pos_idx = np.flatnonzero(w > 0.0)
    return np.where(w[idx] > 0.0, idx, pos_idx[-1]).astype(int)


def _allocate_counts(weights: Sequence[float], budget: int) -> list[int]:
    """Exact-budget largest-remainder (Hamilton) integer allocation matching hypothesis weights."""
    n = len(weights)
    if n == 0:
        return []
    total = max(n, int(budget))
    w_arr = np.asarray(weights, dtype=float)
    w_norm = w_arr / float(w_arr.sum())
    raw = w_norm * float(total)
    counts = np.maximum(1, np.floor(raw).astype(int))
    diff = int(total - int(counts.sum()))
    if diff > 0:
        rem = raw - np.floor(raw)
        for i in np.argsort(-rem)[:diff]:
            counts[int(i)] += 1
    elif diff < 0:
        for _ in range(-diff):
            cands = np.flatnonzero(counts > 1)
            if cands.size == 0:
                break
            worst = cands[int(np.argmin(raw[cands] - counts[cands]))]
            counts[int(worst)] -= 1
    return [int(c) for c in counts]


def load_hyp_posterior_cols(
    app_root: Path,
    hyp: HypothesisRef,
    manifest: ManifestV2,
    *,
    artifact_override: str | None = None,
) -> tuple[dict[str, np.ndarray], int, Mapping[str, Any]]:
    """Load complete flattened posterior parameter arrays and sample_stats for one hypothesis."""
    rel_path = artifact_override if artifact_override is not None else hyp.posterior_path
    artifact = _safe_inside(app_root, rel_path, f"posterior_path({hyp.id})")
    declared_all = frozenset(p.name for p in manifest.parameters)
    bundle = load_npz_bundle(artifact, declared_all) if artifact.suffix == ".npz" else load_netcdf_bundle(artifact)
    cols, n_rows = _flatten_param_cols(bundle.posterior)
    return cols, n_rows, bundle.sample_stats


def _extract_hyp_draws(
    app_root: Path,
    hyp: HypothesisRef,
    manifest: ManifestV2,
    k_draws: int,
    *,
    artifact_override: str | None = None,
) -> pd.DataFrame:
    rel_path = artifact_override if artifact_override is not None else hyp.posterior_path
    artifact = _safe_inside(app_root, rel_path, f"posterior_path({hyp.id})")
    declared_ops = frozenset(p.name for p in manifest.parameters if p.role == "operational_psa")
    cols, n_rows, sample_stats = load_hyp_posterior_cols(app_root, hyp, manifest, artifact_override=artifact_override)
    if n_rows == 0:
        raise SchemaError(f"No posterior draws found in {rel_path}")
    op_raw = (
        _load_operational_prior_nc(artifact)
        if artifact.suffix == ".nc"
        else _load_operational_prior_npz(artifact, declared_ops)
    )
    op_cols, _ = _flatten_param_cols(op_raw)
    for k, vec in op_cols.items():
        if vec.size != n_rows:
            raise SchemaError(f"operational_prior[{k}] length {vec.size} != posterior draws {n_rows}")
        if k not in cols:
            cols[k] = vec
    for k, vec in cols.items():
        if vec.size != n_rows:
            raise SchemaError(f"Parameter '{k}' length {vec.size} != posterior draws {n_rows}")
    req_params = [
        p.name for p in manifest.parameters
        if p.role in ("calibrated", "operational_psa") and (not p.hypothesis_ids or hyp.id in p.hypothesis_ids)
    ]
    missing = [nm for nm in req_params if nm not in cols and not any(c.startswith(f"{nm}[") for c in cols)]
    if missing:
        raise SchemaError(f"Missing required parameter draws for {hyp.id}: {missing}")
    idx = _sample_indices(n_rows, k_draws, sample_stats)
    return pd.DataFrame({k: v[idx] for k, v in sorted(cols.items())})


def load_ensemble_draws(
    app_root: Path,
    manifest: ManifestV2,
    max_draws: int,
    *,
    fold_key: str | None = None,
) -> pd.DataFrame:
    """Load deterministic exact-budget representative draws across active hypotheses (or named fold)."""
    hyps = manifest.active_hypotheses
    if not hyps:
        return pd.DataFrame()
    counts = _allocate_counts([h.weight for h in hyps], max_draws)
    multi = len(hyps) > 1
    frames: list[pd.DataFrame] = []
    for hyp, k_i in zip(hyps, counts):
        art_override = None
        if fold_key is not None:
            if fold_key not in hyp.fold_posteriors:
                raise SchemaError(f"Hypothesis {hyp.id} missing fold_posteriors[{fold_key!r}]")
            art_override = hyp.fold_posteriors[fold_key]
        df = _extract_hyp_draws(app_root, hyp, manifest, k_i, artifact_override=art_override)
        if multi:
            if "hypothesis_id" in df.columns:
                raise SchemaError("Reserved column 'hypothesis_id' conflicts with model parameter name")
            df["hypothesis_id"] = hyp.id
        frames.append(df)
    return pd.concat(frames, ignore_index=True)


# ---------------------------------------------------------------------------
# Cleanroom Staging, Environment, Safe JSON IPC, & Subprocess Proxy
# ---------------------------------------------------------------------------


def _expand_root_variants(paths: Sequence[str | Path]) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()
    for raw in paths:
        s_raw = str(raw)
        for cand in (os.path.abspath(s_raw), os.path.realpath(s_raw)):
            if cand and cand not in seen:
                seen.add(cand)
                out.append(cand)
    return out


def _is_under_any(path: str, roots: Sequence[str]) -> bool:
    return any(path == r or path.startswith(r + os.sep) for r in roots)


def _stage_model_tree(app_dir: Path, staged_ws: Path) -> Path:
    app_real = app_dir.resolve()
    src_model = app_dir / "model"
    if not src_model.exists() or not src_model.is_dir():
        raise SchemaError(f"Missing model directory: {src_model}")
    if src_model.is_symlink() and not src_model.resolve().is_relative_to(app_real):
        raise SchemaError(f"Model directory symlink escapes app_dir: {src_model}")
    dst_model = staged_ws / "model"
    dst_model.mkdir(parents=True, exist_ok=True)
    for src_f in _collect_model_files(app_real):
        rel = src_f.relative_to(src_model.resolve())
        dst_f = dst_model / rel
        dst_f.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src_f, dst_f)
        os.chmod(dst_f, stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)
    return dst_model


def _make_tree_writable(path: Path) -> None:
    """Restore owner permissions for cleanup while NEVER following symlinks."""
    if not path.exists() or path.is_symlink():
        return
    for root, dirs, files in os.walk(path, topdown=True, followlinks=False):
        dirs[:] = [d for d in dirs if not os.path.islink(os.path.join(root, d))]
        if not os.path.islink(root):
            try:
                os.chmod(root, 0o700)
            except OSError:
                pass
        for name in files:
            full = os.path.join(root, name)
            if os.path.islink(full):
                continue
            try:
                os.chmod(full, 0o600)
            except OSError:
                pass


def _build_pythonpath(hook_dir: Path, staged_ws: Path, blocked_roots: Sequence[str]) -> str:
    entries: list[str] = [str(hook_dir), str(staged_ws), str(_REPO_ROOT)]
    raw_extra = list(os.environ.get("PYTHONPATH", "").split(os.pathsep)) + list(sys.path)
    seen = set(entries)
    for item in raw_extra:
        if not item:
            continue
        n_abs, n_real = os.path.abspath(item), os.path.realpath(item)
        if _is_under_any(n_abs, blocked_roots) or _is_under_any(n_real, blocked_roots):
            continue
        if n_abs not in seen and os.path.isdir(n_abs):
            seen.add(n_abs)
            entries.append(n_abs)
    return os.pathsep.join(entries)


def _build_clean_env(
    tmp_root: Path,
    hook_dir: Path,
    staged_ws: Path,
    guard_cfg: Path,
    blocked_roots: Sequence[str],
) -> dict[str, str]:
    sub_home, sub_tmp = tmp_root / "home", tmp_root / "tmp"
    numba_dir, mpl_dir = tmp_root / "numba_cache", tmp_root / "mpl_config"
    for d in (sub_home, sub_tmp, numba_dir, mpl_dir):
        d.mkdir(parents=True, exist_ok=True)
    return {
        "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
        "HOME": str(sub_home),
        "TMPDIR": str(sub_tmp),
        "TEMP": str(sub_tmp),
        "TMP": str(sub_tmp),
        "NUMBA_CACHE_DIR": str(numba_dir),
        "MPLCONFIGDIR": str(mpl_dir),
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONNOUSERSITE": "1",
        "DMB_CLEANROOM": "1",
        "DMB_CLEANROOM_CONFIG": str(guard_cfg),
        "PYTHONPATH": _build_pythonpath(hook_dir, staged_ws, blocked_roots),
        "OPENBLAS_NUM_THREADS": "1",
        "OMP_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
    }


def _decode_col(vals: list[Any], spec: Mapping[str, Any]) -> Any:
    kind = str(spec.get("kind", "str"))
    if kind == "float":
        return pd.Series([np.nan if v is None else float(v) for v in vals], dtype=float)
    if kind == "int":
        if bool(spec.get("nullable")) or any(v is None for v in vals):
            return pd.Series(vals, dtype="Int64")
        return pd.Series(vals, dtype=np.int64)
    if kind == "bool":
        dtype = "boolean" if any(v is None for v in vals) else bool
        return pd.Series(vals, dtype=dtype)
    if kind == "datetime":
        idx = pd.to_datetime(pd.Series(vals, dtype="Int64"), unit="ns", utc=bool(spec.get("tz")))
        tz = spec.get("tz")
        return idx.dt.tz_convert(tz) if tz else idx
    if kind == "period":
        freq = str(spec["freq"])
        if any(v is None for v in vals):
            return pd.Series([pd.NaT if v is None else pd.Period.from_ordinal(int(v), freq=freq) for v in vals])
        return pd.PeriodIndex.from_ordinals(np.asarray(vals, dtype=np.int64), freq=freq)
    return pd.Series(vals, dtype=object)


def _load_frame_safe(ipc_dir: Path, expected_rows: int) -> pd.DataFrame:
    payload = json.loads(read_text_nofollow(ipc_dir / "result_frame.json"))
    cols = list(payload["columns"])
    n_rows = int(payload["rows"])
    if n_rows != int(expected_rows):
        raise CleanroomError(
            FailureCode.CLEANROOM_REPLAY_MISMATCH, f"IPC row mismatch: {n_rows} != {expected_rows}"
        )
    if n_rows == 0:
        return pd.DataFrame(columns=cols)
    specs, data = dict(payload["specs"]), dict(payload["data"])
    out_cols: dict[str, Any] = {}
    for col in cols:
        if col not in data or len(data[col]) != n_rows:
            raise CleanroomError(FailureCode.CLEANROOM_REPLAY_MISMATCH, f"IPC column '{col}' length mismatch")
        out_cols[col] = _decode_col(data[col], specs.get(col, {"kind": "str"}))
    return pd.DataFrame(out_cols)


def _raise_worker_error(resp: dict[str, Any], stderr: str) -> None:
    msg = str(resp.get("message") or stderr.strip() or "cleanroom execution failed")
    try:
        code = FailureCode(str(resp.get("failure_code") or "CLEANROOM_REPLAY_MISMATCH"))
    except ValueError:
        code = FailureCode.CLEANROOM_REPLAY_MISMATCH
    if resp.get("error_type") == "PermissionError" or "cleanroom_blocked:" in msg:
        raise CleanroomPermissionError(code, msg, stderr=stderr)
    raise CleanroomError(code, msg, stderr=stderr)


def _prepare_cleanroom_workspace(
    tmp_dir: Path,
    app_dir: Path,
    forbidden_roots: tuple[str, ...],
    req_payload: dict[str, Any] | None,
) -> tuple[Path, Path, Path, dict[str, str]]:
    staged_ws, hook_dir, ipc_dir = tmp_dir / "workspace", tmp_dir / "hook", tmp_dir / "ipc"
    for d in (staged_ws, hook_dir, ipc_dir):
        d.mkdir(parents=True, exist_ok=True)
    staged_model = _stage_model_tree(app_dir, staged_ws)
    (hook_dir / "sitecustomize.py").write_text(_SITECUSTOMIZE_SRC, encoding="utf-8")
    worker_py = ipc_dir / "worker.py"
    worker_py.write_text(_WORKER_SRC, encoding="utf-8")
    guard_cfg = hook_dir / "guard.json"
    guard_cfg.write_text(
        json.dumps(
            {
                "forbidden_roots": list(forbidden_roots),
                "readonly_roots": _expand_root_variants([app_dir, staged_model, hook_dir]),
                "block_network": True,
                "block_subprocess": True,
            }
        ),
        encoding="utf-8",
    )
    if req_payload is not None:
        with open(ipc_dir / "request.pkl", "wb") as fh:
            pickle.dump(req_payload, fh, protocol=4)
    blocked_py = list(forbidden_roots) + _expand_root_variants([app_dir])
    env = _build_clean_env(tmp_dir, hook_dir, staged_ws, guard_cfg, blocked_py)
    return staged_ws, ipc_dir, worker_py, env


def _parse_worker_result(
    proc: subprocess.CompletedProcess[str],
    ipc_dir: Path,
    mode: str,
) -> tuple[dict[str, Any], pd.DataFrame | None]:
    resp_path = ipc_dir / "response.json"
    if not resp_path.exists() and not resp_path.is_symlink():
        err_txt = (proc.stderr or proc.stdout or "").strip()
        if "cleanroom_blocked:" in err_txt or "PermissionError" in err_txt:
            raise CleanroomPermissionError(FailureCode.HOLDOUT_EXPOSURE_BREACH, err_txt, stderr=proc.stderr)
        msg = f"cleanroom exited {proc.returncode} without response: {err_txt}"
        raise CleanroomError(FailureCode.CLEANROOM_REPLAY_MISMATCH, msg, stderr=proc.stderr)
    resp = json.loads(read_text_nofollow(resp_path))
    if not resp.get("ok"):
        _raise_worker_error(resp, proc.stderr)
    if proc.returncode != 0:
        msg = f"cleanroom exited non-zero ({proc.returncode}) despite ok response"
        raise CleanroomError(FailureCode.CLEANROOM_REPLAY_MISMATCH, msg, stderr=proc.stderr)
    frame = _load_frame_safe(ipc_dir, int(resp.get("rows", 0))) if mode == "forecast" else None
    return resp, frame


class CleanroomForecastProxy:
    """AgentModel proxy executing model/interface.py inside an isolated subprocess."""

    def __init__(
        self,
        app_dir: str | Path,
        *,
        forbidden_roots: Sequence[str | Path] = (),
        timeout_s: int = 120,
        python_executable: str | None = None,
    ) -> None:
        self.app_dir = Path(app_dir).resolve()
        self.forbidden_roots = tuple(_expand_root_variants(forbidden_roots))
        self.timeout_s = max(1, int(timeout_s))
        self.python_executable = python_executable or sys.executable

    def _run_subprocess(
        self,
        mode: str,
        req_payload: dict[str, Any] | None,
    ) -> tuple[dict[str, Any], pd.DataFrame | None]:
        tmp_dir = Path(tempfile.mkdtemp(prefix="dmb_cleanroom_"))
        try:
            staged_ws, ipc_dir, worker_py, env = _prepare_cleanroom_workspace(
                tmp_dir, self.app_dir, self.forbidden_roots, req_payload
            )
            try:
                proc = subprocess.run(
                    [self.python_executable, str(worker_py), mode, str(ipc_dir)],
                    cwd=str(staged_ws),
                    env=env,
                    capture_output=True,
                    text=True,
                    timeout=self.timeout_s,
                    close_fds=True,
                    check=False,
                )
            except subprocess.TimeoutExpired as exc:
                msg = f"cleanroom subprocess timed out after {self.timeout_s}s"
                raise CleanroomError(FailureCode.CLEANROOM_REPLAY_MISMATCH, msg, stderr=str(exc.stderr or "")) from exc
            return _parse_worker_result(proc, ipc_dir, mode)
        finally:
            _make_tree_writable(tmp_dir)
            shutil.rmtree(tmp_dir, ignore_errors=True)

    def smoke_check(self) -> dict[str, Any]:
        """Verify model/interface.py imports cleanly inside cleanroom and exposes forecast entrypoint."""
        resp, _ = self._run_subprocess("smoke", None)
        return resp

    def forecast_batch(
        self,
        draws: pd.DataFrame,
        data: HostData,
        *,
        origin: Any,
        horizon: int,
        scenarios: Sequence[str],
        seeds: Sequence[int],
        overrides: ProbeOverrides | None = None,
    ) -> pd.DataFrame:
        """Execute model/interface.py forecast_batch inside an isolated cleanroom subprocess."""
        ovr_wire = (
            {
                "lever_scale": overrides.lever_scale,
                "effect_scale": overrides.effect_scale,
                "unit_price_mult": overrides.unit_price_mult,
                "dt_scale": overrides.dt_scale,
            }
            if overrides is not None
            else None
        )
        payload = {
            "draws": draws,
            "data": data,
            "origin": origin,
            "horizon": horizon,
            "scenarios": tuple(scenarios),
            "seeds": tuple(int(s) for s in seeds),
            "overrides": ovr_wire,
        }
        _, frame = self._run_subprocess("forecast", payload)
        if frame is None:
            raise CleanroomError(FailureCode.SCHEMA_VALIDATION_ERROR, "cleanroom returned no DataFrame")
        return frame
