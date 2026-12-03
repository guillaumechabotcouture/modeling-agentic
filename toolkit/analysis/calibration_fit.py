#!/usr/bin/env python3
"""In-sample calibration fit and out-of-sample holdout validation (disease-agnostic).

    python3 toolkit/analysis/calibration_fit.py --self-test

Evaluates a calibrated model (`calibration.method` in `likelihood` | `posterior` on a count/rate
panel) at its fitted `(theta0, z0)` across every training target row (`calibration.targets.csv`)
and every optional out-of-sample holdout row (`calibration.targets.holdout_csv`), writes
`analysis/calibration_fit.csv`, and emits typed summary metrics, claims, and markdown sections
for `results.md` and `report.md`. Does not modify hash-protected `toolkit/analysis/calibration.py`.
"""
from __future__ import annotations

import csv
import io
import math
import os
import sys

import numpy as np
import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from toolkit.analysis.artifacts import _safe_io  # noqa: E402
from toolkit.engines.contract import Horizon  # noqa: E402

PRODUCER = "toolkit/analysis/calibration_fit.py"
CSV_REL = "analysis/calibration_fit.csv"
ARTIFACT_REL = "analysis/calibration_fit.yaml"


def _read_panel(spec, csv_rel: str) -> list[dict]:
    from toolkit.analysis import panel_targets as PT
    return PT.read_targets(spec, csv_rel=csv_rel)


def _safe_stream_id(skey: str) -> str:
    import re
    return re.sub(r"[^A-Za-z0-9_]+", "_", str(skey)).strip("_") or "stream"


def _predict_rows(A, z0: dict, rows: list[dict], split: str) -> list[dict]:
    from toolkit.analysis import panel_targets as PT
    if not rows:
        return []
    h = A.spec["horizon"]
    h0, h1 = float(h["start"]), float(h["stop"])
    unique_sims, row_to_sim = PT.sim_plan(rows, h0, h1)
    outs = [
        A.model.run(A.theta0, u, z0.get(u), pkg, hz_obj)
        for (u, pkg, _t0, _t1, hz_obj) in unique_sims
    ]
    out: list[dict] = []
    for j, r in enumerate(rows):
        mv = PT.extract_value(outs[row_to_sim[j]], r["outcome"], r.get("age_group", "all"))
        pred, var = PT.row_predicted_and_var(r, mv)
        obs = float(r["observed"])
        resid = pred - obs
        rel_err = (abs(resid) / abs(obs)) if abs(obs) > 1e-12 else None
        std_resid = (resid / math.sqrt(var)) if (var > 0.0 and math.isfinite(var)) else None
        out.append({
            "split": split,
            "unit": r["unit"],
            "start": r["t0"],
            "stop": r["t1"],
            "package": r["package"],
            "observed": obs,
            "exposure": float(r["exposure"]),
            "predicted": float(pred),
            "residual": float(resid),
            "rel_err": rel_err,
            "outcome": str(r["outcome"]),
            "age_group": str(r.get("age_group", "all")),
            "likelihood": str(r.get("likelihood", "poisson")),
            "se": r.get("se"),
            "weight": float(r.get("weight", 1.0)),
            "std_resid": std_resid,
        })
    return out


def _metrics(rows: list[dict]) -> dict:
    if not rows:
        return {"n_rows": 0}
    obs = np.array([r["observed"] for r in rows], dtype=float)
    pred = np.array([r["predicted"] for r in rows], dtype=float)
    err = pred - obs
    abs_sum = float(np.sum(np.abs(obs)))
    obs_sum = float(np.sum(obs))
    pred_sum = float(np.sum(pred))
    wape = float(np.sum(np.abs(err)) / abs_sum) if abs_sum > 1e-12 else None
    is_count = all(str(r.get("likelihood", "poisson")) in ("poisson", "negbin") for r in rows)
    exp_poisson_wape = (
        float(np.sum(np.sqrt(2.0 * np.maximum(pred, 0.0) / math.pi)) / abs_sum)
        if (abs_sum > 1e-12 and is_count) else None
    )
    nz = np.abs(obs) > 1e-12
    mape = float(np.mean(np.abs(err[nz]) / np.abs(obs[nz]))) if np.any(nz) else None
    rmse = float(math.sqrt(float(np.mean(err ** 2))))
    mae = float(np.mean(np.abs(err)))
    bias = float(pred_sum / obs_sum) if abs(obs_sum) > 1e-12 else None
    ss_tot = float(np.sum((obs - np.mean(obs)) ** 2))
    r2 = float(1.0 - float(np.sum(err ** 2)) / ss_tot) if ss_tot > 1e-12 and len(rows) >= 2 else None
    pearson_r: float | None = None
    obs_std_tol = 1e-9 * max(float(np.mean(np.abs(obs))), 1.0)
    pred_std_tol = 1e-9 * max(float(np.mean(np.abs(pred))), 1.0)
    if len(rows) >= 2 and float(np.std(obs)) > obs_std_tol and float(np.std(pred)) > pred_std_tol:
        r_val = float(np.corrcoef(obs, pred)[0, 1])
        if math.isfinite(r_val):
            pearson_r = r_val
    return {
        "n_rows": int(len(rows)),
        "obs_total": obs_sum,
        "pred_total": pred_sum,
        "wape": wape,
        "mape": mape,
        "expected_poisson_wape": exp_poisson_wape,
        "rmse": rmse,
        "mae": mae,
        "bias_ratio": bias,
        "r2": r2,
        "pearson_r": pearson_r,
    }


def evaluate_fit(A, z0: dict, run_dir: str) -> dict | None:
    """Evaluate fitted `(A.theta0, z0)` on train and optional holdout target panels; write calibration_fit.csv."""
    if A.method not in ("likelihood", "posterior"):
        return None
    from toolkit.analysis import observed_targets as OT, panel_targets as PT
    if OT.applies(A.spec):
        return None
    cal = A.spec.raw.get("calibration") or {}
    t = cal.get("targets") if isinstance(cal, dict) else None
    if not isinstance(t, dict) or not t.get("csv"):
        return None
    train_rows = _predict_rows(A, z0, _read_panel(A.spec, str(t["csv"])), "train")
    holdout_rows: list[dict] = []
    holdout_csv = t.get("holdout_csv")
    if isinstance(holdout_csv, str) and holdout_csv.strip():
        holdout_rows = _predict_rows(A, z0, _read_panel(A.spec, holdout_csv.strip()), "holdout")
    all_rows = train_rows + holdout_rows
    buf = io.StringIO(newline="")
    cols = [
        "split", "unit", "start", "stop", "package", "observed", "exposure", "predicted", "residual", "rel_err",
        "outcome", "age_group", "likelihood", "se", "weight", "std_resid",
    ]
    w = csv.DictWriter(buf, fieldnames=cols)
    w.writeheader()
    for r in all_rows:
        w.writerow({k: ("" if r[k] is None else r[k]) for k in cols})
    _safe_io().write_nofollow(run_dir, CSV_REL, buf.getvalue().encode("utf-8"), atomic=True)

    outcomes_u = sorted({r["outcome"] for r in all_rows})
    outcome_lbl = outcomes_u[0] if len(outcomes_u) == 1 else str(t.get("outcome") or "multi")
    stream_order: list[str] = []
    tr_by_s: dict[str, list[dict]] = {}
    ho_by_s: dict[str, list[dict]] = {}
    meta_by_s: dict[str, dict] = {}
    for r in train_rows:
        sk = PT.stream_key(r["outcome"], r["age_group"])
        if sk not in meta_by_s:
            stream_order.append(sk)
            meta_by_s[sk] = {"outcome": r["outcome"], "age_group": r["age_group"], "likelihood": r["likelihood"]}
        tr_by_s.setdefault(sk, []).append(r)
    for r in holdout_rows:
        sk = PT.stream_key(r["outcome"], r["age_group"])
        if sk not in meta_by_s:
            stream_order.append(sk)
            meta_by_s[sk] = {"outcome": r["outcome"], "age_group": r["age_group"], "likelihood": r["likelihood"]}
        ho_by_s.setdefault(sk, []).append(r)

    by_stream: dict[str, dict] = {}
    for sk in stream_order:
        s_tr = tr_by_s.get(sk) or []
        s_ho = ho_by_s.get(sk) or []
        by_stream[sk] = {
            **meta_by_s[sk],
            "train": _metrics(s_tr) if s_tr else None,
            "holdout": _metrics(s_ho) if s_ho else None,
        }

    tr_top = _metrics(train_rows)
    ho_top = _metrics(holdout_rows) if holdout_rows else None
    if len(stream_order) > 1:
        tr_sw = [by_stream[sk]["train"]["wape"] for sk in stream_order
                 if isinstance(by_stream[sk].get("train"), dict) and isinstance(by_stream[sk]["train"].get("wape"), (int, float))]
        if tr_sw:
            tr_top["macro_wape"] = float(np.mean(tr_sw))
            tr_top["max_stream_wape"] = float(np.max(tr_sw))
        if ho_top is not None:
            ho_sw = [by_stream[sk]["holdout"]["wape"] for sk in stream_order
                     if isinstance(by_stream[sk].get("holdout"), dict) and isinstance(by_stream[sk]["holdout"].get("wape"), (int, float))]
            if ho_sw:
                ho_top["macro_wape"] = float(np.mean(ho_sw))
                ho_top["max_stream_wape"] = float(np.max(ho_sw))

    lik_obj = getattr(A, "lik", None) or {}
    n_params = int((lik_obj.get("diagnostics") or {}).get("n_parameters") or len(lik_obj.get("names") or []))
    return {
        "method": str(A.method),
        "outcome": outcome_lbl,
        "outcomes": outcomes_u,
        "streams": stream_order,
        "by_stream": by_stream,
        "n_params": n_params,
        "df": int(len(train_rows) - n_params) if n_params > 0 else None,
        "csv": CSV_REL,
        "train_csv": str(t["csv"]),
        "holdout_csv": str(holdout_csv) if holdout_csv else None,
        "train": tr_top,
        "holdout": ho_top,
        "rows_n": len(all_rows),
    }


def claims(c_fn, art_path: str, doc: dict | None) -> list[dict]:
    """Register harness claims for in-sample and out-of-sample calibration fit metrics."""
    if not isinstance(doc, dict) or not isinstance(doc.get("train"), dict):
        return []
    out: list[dict] = []
    for split in ("train", "holdout"):
        m = doc.get(split)
        if not isinstance(m, dict) or not m.get("n_rows"):
            continue
        out.append(c_fn(f"cal.{split}.n_rows", "count", art_path, f"data.{split}.n_rows", "rows"))
        if isinstance(m.get("wape"), (int, float)):
            out.append(c_fn(f"cal.{split}.wape", "scalar", art_path, f"data.{split}.wape", "ratio"))
        if isinstance(m.get("rmse"), (int, float)):
            out.append(c_fn(f"cal.{split}.rmse", "scalar", art_path, f"data.{split}.rmse", ""))
        if isinstance(m.get("bias_ratio"), (int, float)):
            out.append(c_fn(f"cal.{split}.bias_ratio", "scalar", art_path, f"data.{split}.bias_ratio", "ratio"))
    by_s = doc.get("by_stream")
    if isinstance(by_s, dict) and len(by_s) > 1:
        for sk, sdoc in by_s.items():
            if not isinstance(sdoc, dict):
                continue
            sid = _safe_stream_id(sk)
            for split in ("train", "holdout"):
                sm = sdoc.get(split)
                if not isinstance(sm, dict) or not sm.get("n_rows"):
                    continue
                out.append(c_fn(f"cal.stream.{sid}.{split}.n_rows", "count", art_path,
                                f"data.by_stream.{sk}.{split}.n_rows", "rows"))
                if isinstance(sm.get("wape"), (int, float)):
                    out.append(c_fn(f"cal.stream.{sid}.{split}.wape", "scalar", art_path,
                                    f"data.by_stream.{sk}.{split}.wape", "ratio"))
                if isinstance(sm.get("bias_ratio"), (int, float)):
                    out.append(c_fn(f"cal.stream.{sid}.{split}.bias_ratio", "scalar", art_path,
                                    f"data.by_stream.{sk}.{split}.bias_ratio", "ratio"))
    return out


def results_lines(doc: dict | None) -> list[str]:
    """results.md section for empirical calibration fit and out-of-sample holdout validation."""
    if not isinstance(doc, dict) or not isinstance(doc.get("train"), dict) or not doc["train"].get("n_rows"):
        return []
    lines = [
        "",
        "## Calibration fit and out-of-sample holdout validation",
        "",
        f"Calibration method `{doc.get('method')}` on outcome `{doc.get('outcome')}` (`{doc.get('csv')}`).",
        "",
        "| Split | Rows | WAPE | RMSE | Bias ratio (pred/obs) |",
        "|---|---:|---:|---:|---:|",
    ]
    for split in ("train", "holdout"):
        m = doc.get(split)
        if not isinstance(m, dict) or not m.get("n_rows"):
            continue
        wape = f"[CLAIM:cal.{split}.wape]" if isinstance(m.get("wape"), (int, float)) else "n/a"
        rmse = f"[CLAIM:cal.{split}.rmse]" if isinstance(m.get("rmse"), (int, float)) else "n/a"
        bias = f"[CLAIM:cal.{split}.bias_ratio]" if isinstance(m.get("bias_ratio"), (int, float)) else "n/a"
        lines.append(f"| {split} | [CLAIM:cal.{split}.n_rows] | {wape} | {rmse} | {bias} |")
    by_s = doc.get("by_stream")
    if isinstance(by_s, dict) and len(by_s) > 1:
        lines += [
            "",
            "### Fit by calibration stream (outcome × age band)",
            "",
            "| Stream | Likelihood | Split | Rows | WAPE | Bias ratio |",
            "|---|---|---|---:|---:|---:|",
        ]
        for sk, sdoc in by_s.items():
            if not isinstance(sdoc, dict):
                continue
            sid = _safe_stream_id(sk)
            lik = sdoc.get("likelihood") or ""
            for split in ("train", "holdout"):
                sm = sdoc.get(split)
                if not isinstance(sm, dict) or not sm.get("n_rows"):
                    continue
                sw = f"[CLAIM:cal.stream.{sid}.{split}.wape]" if isinstance(sm.get("wape"), (int, float)) else "n/a"
                sb = f"[CLAIM:cal.stream.{sid}.{split}.bias_ratio]" if isinstance(sm.get("bias_ratio"), (int, float)) else "n/a"
                lines.append(f"| `{sk}` | {lik} | {split} | [CLAIM:cal.stream.{sid}.{split}.n_rows] | {sw} | {sb} |")
    if not doc.get("holdout"):
        lines += ["", "No out-of-sample holdout target table (`calibration.targets.holdout_csv`) was declared."]
    lines.append("")
    return lines


def report_lines(run_dir: str) -> list[str]:
    """Harness-rendered calibration fit & holdout block for report.md."""
    p = os.path.join(run_dir, ARTIFACT_REL)
    if not os.path.isfile(p):
        return []
    try:
        raw = yaml.safe_load(open(p, encoding="utf-8")) or {}
        doc = raw.get("data") if isinstance(raw, dict) else None
    except Exception:  # noqa: BLE001
        return []
    if not isinstance(doc, dict) or not isinstance(doc.get("train"), dict) or not doc["train"].get("n_rows"):
        return []
    lines = [
        "## Empirical calibration fit and holdout validation (rendered by the harness)",
        "",
        f"Method: `{doc.get('method')}` on `{doc.get('outcome')}` (row-level predictions in `{doc.get('csv')}`).",
        "",
        "| Split | Rows | WAPE | RMSE | Bias ratio (pred/obs) | Pearson r |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for split in ("train", "holdout"):
        m = doc.get(split)
        if not isinstance(m, dict) or not m.get("n_rows"):
            continue
        w = f"{float(m['wape']):.4g}" if isinstance(m.get("wape"), (int, float)) else "n/a"
        rm = f"{float(m['rmse']):.4g}" if isinstance(m.get("rmse"), (int, float)) else "n/a"
        b = f"{float(m['bias_ratio']):.4g}" if isinstance(m.get("bias_ratio"), (int, float)) else "n/a"
        pr = f"{float(m['pearson_r']):.3f}" if isinstance(m.get("pearson_r"), (int, float)) else "n/a"
        lines.append(f"| {split} | {int(m['n_rows'])} | {w} | {rm} | {b} | {pr} |")
    by_s = doc.get("by_stream")
    if isinstance(by_s, dict) and len(by_s) > 1:
        lines += [
            "",
            "| Stream | Likelihood | Split | Rows | WAPE | Bias ratio | Pearson r |",
            "|---|---|---|---:|---:|---:|---:|",
        ]
        for sk, sdoc in by_s.items():
            if not isinstance(sdoc, dict):
                continue
            lik = sdoc.get("likelihood") or ""
            for split in ("train", "holdout"):
                sm = sdoc.get(split)
                if not isinstance(sm, dict) or not sm.get("n_rows"):
                    continue
                sw = f"{float(sm['wape']):.4g}" if isinstance(sm.get("wape"), (int, float)) else "n/a"
                sb = f"{float(sm['bias_ratio']):.4g}" if isinstance(sm.get("bias_ratio"), (int, float)) else "n/a"
                spr = f"{float(sm['pearson_r']):.3f}" if isinstance(sm.get("pearson_r"), (int, float)) else "n/a"
                lines.append(f"| `{sk}` | {lik} | {split} | {int(sm['n_rows'])} | {sw} | {sb} | {spr} |")
    lines.append("")
    return lines


def _self_test() -> int:
    import tempfile
    from types import SimpleNamespace
    from toolkit.engines.contract import Outcomes

    fails: list[str] = []

    def ok(cond, msg):
        print(("PASS " if cond else "FAIL ") + msg)
        if not cond:
            fails.append(msg)

    with tempfile.TemporaryDirectory() as td:
        os.makedirs(os.path.join(td, "analysis"), exist_ok=True)
        with open(os.path.join(td, "train.csv"), "w", encoding="utf-8") as fh:
            fh.write("unit,start,stop,package,observed,exposure\nu1,2020,2021,none,100,1000\nu1,2021,2022,none,120,1000\n")
        with open(os.path.join(td, "holdout.csv"), "w", encoding="utf-8") as fh:
            fh.write("unit,start,stop,package,observed,exposure\nu1,2022,2023,none,110,1000\n")

        class _Spec:
            def __init__(self):
                self.raw = {
                    "horizon": {"start": 2020.0, "stop": 2025.0},
                    "objective": {"outcome": "cases"},
                    "calibration": {
                        "method": "likelihood",
                        "targets": {"csv": "train.csv", "holdout_csv": "holdout.csv",
                                    "unit": "unit", "start": "start", "stop": "stop",
                                    "package": "package", "observed": "observed", "exposure": "exposure"},
                    },
                }

            def __getitem__(self, k):
                return self.raw[k]

            def resolve(self, p):
                return os.path.join(td, p)

        class _Model:
            def run(self, theta, unit, z, pkg, hz):
                rate = 0.11
                return Outcomes(per_capita={"cases": {"all": rate}}, windows={}, cost_drivers={},
                                meta={"age_shares": {"all": 1.0}})

        A = SimpleNamespace(method="likelihood", spec=_Spec(), model=_Model(), theta0={})
        doc = evaluate_fit(A, {"u1": 0.11}, td)
        csv_p = os.path.join(td, CSV_REL)
        ok(isinstance(doc, dict) and os.path.isfile(csv_p)
           and doc["train"]["n_rows"] == 2 and doc["holdout"]["n_rows"] == 1
           and abs(doc["holdout"]["wape"]) < 1e-9 and abs(doc["holdout"]["bias_ratio"] - 1.0) < 1e-9,
           f"CFIT1 evaluate_fit computes train/holdout metrics and writes calibration_fit.csv ({doc})")

        cl = claims(lambda i, k, s, f, u="": {"id": i, "kind": k, "source": s, "field": f, "unit": u},
                    ARTIFACT_REL, doc)
        md = "\n".join(results_lines(doc))
        ok(len(cl) == 8 and "[CLAIM:cal.holdout.wape]" in md and "[CLAIM:cal.train.wape]" in md,
           f"CFIT2 claims & results_lines cover train and holdout ({len(cl)} claims)")

        A_none = SimpleNamespace(method="none", spec=_Spec(), model=_Model(), theta0={})
        ok(evaluate_fit(A_none, {}, td) is None, "CFIT3 method=none skips calibration_fit cleanly")

        m_pos = _metrics([{"observed": 100.0, "predicted": 102.0}, {"observed": 80.0, "predicted": 79.0},
                          {"observed": 60.0, "predicted": 61.0}])
        m_neg = _metrics([{"observed": 100.0, "predicted": 50.0}, {"observed": 80.0, "predicted": 90.0},
                          {"observed": 60.0, "predicted": 130.0}])
        ok(isinstance(m_pos["pearson_r"], float) and m_pos["pearson_r"] > 0.99
           and isinstance(m_neg["pearson_r"], float) and m_neg["pearson_r"] < -0.99,
           f"CFIT4 pearson_r distinguishes aligned vs opposite-sign trajectories ({m_pos['pearson_r']}, {m_neg['pearson_r']})")

        # CFIT5 (PR 19): national-scale O(10^6) constant equilibrium predictions emit pearson_r=None (not float-zero noise)
        m_const_big = _metrics([
            {"observed": 586510.0, "predicted": 421644.8918697998},
            {"observed": 1649008.0, "predicted": 421644.8918697998},
            {"observed": 2220482.0, "predicted": 421644.8918697998},
            {"observed": 512827.0, "predicted": 421644.8918697998},
            {"observed": 470269.0, "predicted": 421644.8918697998},
            {"observed": 2253883.0, "predicted": 421644.8918697998},
        ])
        ok(m_const_big["pearson_r"] is None,
           f"CFIT5 constant O(10^6) predictions emit pearson_r=None rather than float-zero noise ({m_const_big['pearson_r']!r})")

        # CFIT6 (PR 20): multi-outcome + multi-age-band + mixed-likelihood panel produces per-stream metrics & claims
        with open(os.path.join(td, "multi_tr.csv"), "w", encoding="utf-8") as fh:
            fh.write("unit,start,stop,package,outcome,age_group,likelihood,observed,exposure,se,n\n")
            fh.write("u1,2020,2021,none,cases,g0,poisson,40,400,,\n")
            fh.write("u1,2020,2021,none,cases,g1,poisson,120,600,,\n")
            fh.write("u1,2020,2021,none,windows.w0.prev,all,normal,0.25,1.0,0.02,\n")
        class _MultiSpec:
            def __init__(self):
                self.raw = {
                    "horizon": {"start": 2020.0, "stop": 2025.0},
                    "objective": {"outcome": "cases"},
                    "calibration": {
                        "method": "likelihood",
                        "observation": {"model": "per_row"},
                        "targets": {
                            "csv": "multi_tr.csv", "unit": "unit", "start": "start", "stop": "stop",
                            "package": "package", "observed": "observed", "exposure": "exposure",
                            "outcome_column": "outcome", "age_group": "age_group", "likelihood": "likelihood",
                            "se": "se", "n": "n",
                        },
                    },
                }
            def __getitem__(self, k):
                return self.raw[k]
            def resolve(self, p):
                return os.path.join(td, p)
        class _MultiModel:
            def __init__(self):
                self.calls = 0
            def run(self, theta, unit, z, pkg, hz):
                self.calls += 1
                return Outcomes(
                    per_capita={"cases": {"g0": 0.10, "g1": 0.20}},
                    windows={"w0": {"prev": 0.25}} if "w0" in (hz.windows or {}) else {},
                    cost_drivers={},
                    meta={"age_shares": {"g0": 0.4, "g1": 0.6}},
                )
        mm = _MultiModel()
        A_m = SimpleNamespace(method="likelihood", spec=_MultiSpec(), model=mm, theta0={}, lik={"names": ["p1", "p2"]})
        doc_m = evaluate_fit(A_m, {"u1": None}, td)
        cl_m = claims(lambda i, k, s, f, u="": {"id": i, "kind": k, "source": s, "field": f, "unit": u}, ARTIFACT_REL, doc_m)
        md_m = "\n".join(results_lines(doc_m))
        ok(mm.calls == 1
           and set(doc_m["by_stream"]) == {"cases:g0", "cases:g1", "windows.w0.prev"}
           and doc_m["n_params"] == 2 and doc_m["df"] == 1
           and all(abs(doc_m["by_stream"][s]["train"]["wape"]) < 1e-9 for s in doc_m["by_stream"])
           and any("cal.stream." in c["id"] for c in cl_m)
           and "Fit by calibration stream" in md_m,
           f"CFIT6 multi-stream dedup (calls={mm.calls}) + by_stream metrics/claims/markdown verified")

    if fails:
        print(f"FAILED: {len(fails)} case(s)")
        return 1
    print("OK: all self-test cases passed.")
    return 0


if __name__ == "__main__":
    sys.exit(_self_test() if sys.argv[1:2] == ["--self-test"] else 2)
