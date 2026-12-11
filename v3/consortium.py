"""Stage 1.5 Pre-Code Physics Memo, Parallel Cross-Family Consortium Bake-Off, and Multimodal Mechanism Autopsy."""
from __future__ import annotations

import concurrent.futures
import csv
import json
import shutil
import statistics
from pathlib import Path
from typing import Any

from v3 import verifier
from v3.prompts import (
    STAGE15_PHYSICS_CRITIQUE_PROMPT,
    STAGE15_PHYSICS_MEMO_PROMPT,
    STAGE2A_AUTOPSY_PROMPT,
    STAGE2A_CONSORTIUM_CHARTER_PROMPT,
)
from v3.snapshots import _ignore_symlinks, _parse_critic_verdict, _to_float_safe

def _score_single_prototype(work_dir: Path, label: str) -> dict[str, Any]:
    """Deterministically score a single isolated consortium prototype strictly on pre-holdout rows (zero holdout access)."""
    out_d = work_dir / "output"
    model_d = work_dir / "model"
    entry: dict[str, Any] = {
        "charter": label,
        "work_dir": str(work_dir),
        "model_py_files": sorted(p.name for p in model_d.glob("*.py")) if model_d.is_dir() else [],
        "diagnostics_present": False,
        "fit_csv_present": False,
        "diagnostic_png": None,
        "pre_holdout_metrics": {},
        "reported_diagnostics": {},
    }
    diag_p = out_d / "prototype_diagnostics.json"
    if diag_p.is_file():
        try:
            entry["reported_diagnostics"] = json.loads(diag_p.read_text(encoding="utf-8", errors="replace"))
            entry["diagnostics_present"] = True
        except Exception:
            pass
    png_p = out_d / "fit_diagnostic.png"
    if not png_p.is_file() and out_d.is_dir():
        cands = sorted(out_d.glob("*.png"))
        png_p = cands[0] if cands else png_p
    if png_p.is_file():
        entry["diagnostic_png"] = str(png_p)

    fit_p = out_d / "prototype_fit.csv"
    train_wape_exact: float | None = None
    rolling_wape_exact: float | None = None
    pers_wape_exact: float | None = None
    matched_roll_wape_exact: float | None = None
    grid_rows: dict[tuple[str, str, str, str, str], tuple[float, float]] = {}
    if fit_p.is_file():
        entry["fit_csv_present"] = True
        train_pairs: list[tuple[float, float]] = []
        roll_pairs: list[tuple[float, float]] = []
        series_train: dict[tuple[str, str], list[tuple[float, float]]] = {}
        raw_grid_rows: list[tuple[str, str, str, str, str, float, float]] = []
        roll_fold_periods: dict[str, set[str]] = {}
        # Group rolling predictions by (split/fold, metric, stratum) so multi-step folds NEVER leak
        # future validation observations into subsequent steps of the same fold!
        fold_series_roll: dict[tuple[str, str, str], list[tuple[float, float, float]]] = {}
        in_ci = 0
        tot_ci = 0
        skipped_holdout = 0
        try:
            with fit_p.open(encoding="utf-8", errors="replace") as f:
                for row in csv.DictReader(f):
                    sp = (row.get("split") or "").strip().lower()
                    # P1-8 Fix: Hard structural zero-leakage guard using canonical verifier holdout aliases/tokens
                    if sp in verifier.HOLDOUT_SPLIT_ALIASES or any(tok in sp for tok in verifier.HOLDOUT_SPLIT_TOKENS):
                        skipped_holdout += 1
                        continue
                    obs = _to_float_safe(row.get("observed"))
                    mod = _to_float_safe(row.get("modeled"))
                    if obs is None or mod is None:
                        continue
                    lo = _to_float_safe(row.get("ci_low") or row.get("modeled_low"))
                    hi = _to_float_safe(row.get("ci_high") or row.get("modeled_high"))
                    per = _to_float_safe(row.get("period") or row.get("year"))
                    raw_per = str(row.get("period") or row.get("year") or "").strip().lower()
                    per_s = str(int(round(per))) if (per is not None and abs(per - round(per)) < 1e-9) else raw_per
                    skey = (str(row.get("metric") or "").strip(), str(row.get("stratum") or "").strip())
                    is_roll = bool("roll" in sp or "fold" in sp or "backtest" in sp or sp == "cv" or sp.startswith("cv_"))
                    if per_s:
                        kind = "rolling" if is_roll else "train"
                        raw_grid_rows.append((kind, sp, per_s, skey[0].lower(), skey[1].lower(), obs, mod))
                        if is_roll:
                            roll_fold_periods.setdefault(sp, set()).add(per_s)
                    if is_roll:
                        roll_pairs.append((obs, mod))
                        if per is not None:
                            fold_series_roll.setdefault((sp, skey[0], skey[1]), []).append((per, obs, mod))
                    else:
                        train_pairs.append((obs, mod))
                        if per is not None:
                            series_train.setdefault(skey, []).append((per, obs))
                        if lo is not None and hi is not None:
                            tot_ci += 1
                            if lo <= obs <= hi:
                                in_ci += 1
        except Exception:
            pass

        for kind, sp, per_s, met_l, strat_l, obs, mod in raw_grid_rows:
            fold_sig = ",".join(sorted(roll_fold_periods.get(sp, ()))) if kind == "rolling" else ""
            grid_rows[(kind, fold_sig, per_s, met_l, strat_l)] = (obs, mod)

        pm: dict[str, Any] = {
            "n_train_rows": len(train_pairs),
            "n_rolling_rows": len(roll_pairs),
            "skipped_holdout_rows": skipped_holdout,
        }
        train_wape_exact: float | None = None
        if train_pairs:
            ov = [o for o, _ in train_pairs]
            mv = [m for _, m in train_pairs]
            s_obs = sum(abs(o) for o in ov)
            if s_obs > 0:
                train_wape_exact = sum(abs(m - o) for o, m in train_pairs) / s_obs
            pm["train_wape"] = round(train_wape_exact, 4) if train_wape_exact is not None else None
            mean_o = statistics.mean(ov)
            ss_tot = sum((o - mean_o) ** 2 for o in ov)
            ss_res = sum((o - m) ** 2 for o, m in train_pairs)
            pm["train_r2"] = round(1.0 - ss_res / ss_tot, 4) if ss_tot > 1e-12 else None
            if max(ov) > 0:
                pm["train_peak_ratio"] = round(max(mv) / max(ov), 3)
            pos_o = [o for o in ov if o > 0]
            pos_m = [m for m in mv if m > 0]
            if pos_o:
                pm["obs_amplitude_ratio"] = round(max(pos_o) / max(min(pos_o), 1e-9), 2)
            if pos_m:
                pm["mod_amplitude_ratio"] = round(max(pos_m) / max(min(pos_m), 1e-9), 2)
            if tot_ci > 0:
                pm["train_ci_cov"] = round(in_ci / tot_ci, 3)

        rolling_wape_exact: float | None = None
        pers_wape_exact: float | None = None
        matched_roll_wape_exact: float | None = None
        if roll_pairs:
            s_ro = sum(abs(o) for o, _ in roll_pairs)
            if s_ro > 0:
                rolling_wape_exact = sum(abs(m - o) for o, m in roll_pairs) / s_ro
            pm["rolling_wape"] = round(rolling_wape_exact, 4) if rolling_wape_exact is not None else None
            # Origin-fixed persistence per (fold, metric, stratum): carry forward ONLY the latest
            # observation strictly preceding that fold's first forecast period (never leaking earlier
            # validation steps within the same multi-step fold!), and score model vs persistence on
            # the exact identical subset of rows using unrounded losses.
            pers_num = pers_den = mod_matched_num = 0.0
            n_pers_rows = 0
            # Build per-series observation map from training rows (and cross-fold strictly earlier rows if train lacks history).
            all_series_obs: dict[tuple[str, str], dict[float, float]] = {}
            for skey, tpts in series_train.items():
                m_obs = all_series_obs.setdefault(skey, {})
                for tp, to in tpts:
                    m_obs[tp] = to
            for (_sp, met, strat), rpts in fold_series_roll.items():
                skey = (met, strat)
                train_obs_map = dict(series_train.get(skey, []))
                # Fold origin is strictly before the earliest forecast period in this fold.
                fold_start = min(p for p, _, _ in rpts)
                pre_origin_pts = [(p, o) for p, o in train_obs_map.items() if p < fold_start]
                if not pre_origin_pts:
                    # Fallback for distinct-fold 1-step layouts with no overlapping train periods:
                    # use observations strictly earlier than fold_start from OTHER folds of the same series.
                    other_pts = [
                        (op, oo)
                        for (osp, omet, ostrat), orpts in fold_series_roll.items()
                        if (omet, ostrat) == skey and osp != _sp
                        for op, oo, _ in orpts
                        if op < fold_start
                    ]
                    pre_origin_pts = other_pts
                if not pre_origin_pts:
                    continue
                origin_val = max(pre_origin_pts, key=lambda x: x[0])[1]
                for _rp, ro, rm in rpts:
                    pers_num += abs(ro - origin_val)
                    mod_matched_num += abs(rm - ro)
                    pers_den += abs(ro)
                    n_pers_rows += 1
            if pers_den > 1e-12 and n_pers_rows > 0:
                pers_wape_exact = pers_num / pers_den
                matched_roll_wape_exact = mod_matched_num / pers_den
                pm["naive_persistence_wape"] = round(pers_wape_exact, 4)
                pm["rolling_wape_matched_persistence_rows"] = round(matched_roll_wape_exact, 4)
                pm["n_persistence_matched_rows"] = n_pers_rows
        entry["pre_holdout_metrics"] = pm

    # v3.6 P0-1: Deterministic free-run noise-sponge & persistence gate (catches outcome-conditioned shock resets early!).
    pm = entry.get("pre_holdout_metrics") or {}
    rep = entry.get("reported_diagnostics") if isinstance(entry.get("reported_diagnostics"), dict) else {}

    def _nested_wape(doc: dict[str, Any], subkey: str) -> float | None:
        sub = doc.get(subkey)
        return _to_float_safe(sub.get("wape")) if isinstance(sub, dict) else None

    # Read BOTH flat prototype_diagnostics.json keys AND nested v3.lib.calib.free_run_vs_filtered_audit() schema!
    rep_free_wape = (
        _to_float_safe(rep.get("free_run_train_wape"))
        if _to_float_safe(rep.get("free_run_train_wape")) is not None
        else (
            _to_float_safe(rep.get("unconditioned_free_run_wape"))
            if _to_float_safe(rep.get("unconditioned_free_run_wape")) is not None
            else _nested_wape(rep, "free_run")
        )
    )
    rep_cond_wape = (
        _to_float_safe(rep.get("conditioned_train_wape"))
        if _to_float_safe(rep.get("conditioned_train_wape")) is not None
        else (
            _to_float_safe(rep.get("filtered_train_wape"))
            if _to_float_safe(rep.get("filtered_train_wape")) is not None
            else _nested_wape(rep, "filtered")
        )
    )
    rep_pers_wape = _to_float_safe(rep.get("naive_persistence_wape") or rep.get("rolling_naive_persistence_wape"))
    train_wape = train_wape_exact if entry["fit_csv_present"] else None
    if train_wape is None:
        train_wape = _to_float_safe(pm.get("train_wape"))
    rolling_wape = rolling_wape_exact if entry["fit_csv_present"] else None
    if rolling_wape is None:
        rolling_wape = _to_float_safe(pm.get("rolling_wape"))
    if rolling_wape is None:
        rolling_wape = _to_float_safe(rep.get("rolling_origin_wape") or rep.get("rolling_wape"))
    pers_wape = pers_wape_exact if (entry["fit_csv_present"] and pers_wape_exact is not None) else rep_pers_wape
    if rep_free_wape is not None:
        pm["reported_free_run_wape"] = round(rep_free_wape, 4)
    if pers_wape is not None and "naive_persistence_wape" not in pm:
        pm["naive_persistence_wape"] = round(pers_wape, 4)

    n_paired_total = int(pm.get("n_train_rows") or 0) + int(pm.get("n_rolling_rows") or 0)
    evidence_available = bool(
        entry["fit_csv_present"]
        and n_paired_total >= 2
        and (train_wape is not None or rolling_wape is not None)
    )
    entry["evidence_available"] = evidence_available

    disq_reasons: list[str] = []
    if not evidence_available:
        disq_reasons.append("no_usable_paired_predictions_in_prototype_fit_csv")

    noise_sponge = False
    if rep.get("damping_masked") is True:
        noise_sponge = True
        disq_reasons.append("free_run_vs_filtered_audit flagged damping_masked=True (filtering masks free-run collapse)")
    if rep_free_wape is not None and (rep_cond_wape is not None or train_wape is not None):
        cond_ref = rep_cond_wape if rep_cond_wape is not None else train_wape
        if (
            cond_ref is not None
            and cond_ref < 0.50
            and rep_free_wape > 1.5 * max(cond_ref, 0.05)
            and (rep_free_wape - cond_ref) >= 0.15
            and rep_free_wape > 0.25
        ):
            noise_sponge = True
            pm["free_run_vs_conditioned_ratio"] = round(rep_free_wape / max(cond_ref, 1e-6), 2)
            disq_reasons.append(
                f"unconditioned free_run_wape={rep_free_wape:.3f} exceeds 1.5x conditioned_wape={cond_ref:.3f} (shock/filter noise-sponge)"
            )
    if rolling_wape is not None and train_wape is not None and rolling_wape > max(2.0 * max(train_wape, 0.05), 0.75):
        noise_sponge = True
        pm["rolling_vs_train_ratio"] = round(rolling_wape / max(train_wape, 1e-6), 2)
        disq_reasons.append(
            f"rolling_wape={rolling_wape:.3f} exceeds 2.0x train_wape={train_wape:.3f} and >0.75 (in-sample shock overfitting / free-run collapse)"
        )
    beats_pers: bool | None = None
    # Compare model vs origin-fixed persistence on identical matched rows (unrounded) when available,
    # including near-zero persistence baselines (no >0.05 escape hatch!).
    roll_cmp = matched_roll_wape_exact if (entry["fit_csv_present"] and matched_roll_wape_exact is not None and pers_wape_exact is not None) else rolling_wape
    if roll_cmp is not None and pers_wape is not None:
        # Allow tiny floating tolerance (1e-9) on exact ties; if persistence is ~0, require model <= max(pers, 0.05).
        pers_limit = max(pers_wape, 0.05) if pers_wape <= 0.05 else pers_wape
        beats_pers = roll_cmp <= (pers_limit + 1e-9)
        pm["rolling_beats_persistence"] = beats_pers
        if not beats_pers:
            disq_reasons.append(
                f"rolling_wape={roll_cmp:.3f} fails to beat naive_persistence_wape={pers_wape:.3f}"
            )
    entry["noise_sponge_collapse"] = noise_sponge
    entry["disqualification_reasons"] = disq_reasons
    entry["eligible_winner"] = bool(evidence_available and not disq_reasons)
    entry["pre_holdout_metrics"] = pm
    entry["_grid_rows"] = grid_rows
    return entry


def _shared_grid_comparison(
    grid_a: dict[tuple[str, str, str, str, str], tuple[float, float]],
    grid_b: dict[tuple[str, str, str, str, str], tuple[float, float]],
    n_tot_a: int,
    n_tot_b: int,
) -> dict[str, Any]:
    """Compare Charter A and Charter B on their shared `(split_kind, fold_sig, period, metric, stratum)` rows.

    Rolling folds are keyed by canonical forecast-period set so equivalent folds with different label conventions
    (e.g. `rolling_fold1` vs `rolling_fold_2017`) align without overwriting overlapping periods. When both charters
    are strictly single-stratum within a split and use different labels (e.g. `all` vs `region_total`), fall back to
    single-stratum alignment while still enforcing exact observation-value agreement.
    """
    stratum_norm_fallback = False

    def _align_split(
        kind: str,
    ) -> tuple[
        dict[tuple[str, str, str, str, str], tuple[float, float]],
        dict[tuple[str, str, str, str, str], tuple[float, float]],
        list[tuple[str, str, str, str, str]],
    ]:
        nonlocal stratum_norm_fallback
        ga = {k: v for k, v in grid_a.items() if k[0] == kind}
        gb = {k: v for k, v in grid_b.items() if k[0] == kind}
        shared = sorted(set(ga) & set(gb))
        if not shared and ga and gb:
            strata_a = {k[4] for k in ga}
            strata_b = {k[4] for k in gb}
            if len(strata_a) <= 1 and len(strata_b) <= 1:
                ga_n = {(k[0], k[1], k[2], k[3], "<single>"): v for k, v in ga.items()}
                gb_n = {(k[0], k[1], k[2], k[3], "<single>"): v for k, v in gb.items()}
                shared_n = sorted(set(ga_n) & set(gb_n))
                if shared_n:
                    stratum_norm_fallback = True
                    return ga_n, gb_n, shared_n
        return ga, gb, shared

    ga_tr, gb_tr, shared_train = _align_split("train")
    ga_ro, gb_ro, shared_roll = _align_split("rolling")

    obs_mismatches = 0
    for ga_s, gb_s, keys in ((ga_tr, gb_tr, shared_train), (ga_ro, gb_ro, shared_roll)):
        for k in keys:
            oa, ob = ga_s[k][0], gb_s[k][0]
            if abs(oa - ob) > max(1e-6, 0.01 * max(abs(oa), abs(ob), 1.0)):
                obs_mismatches += 1

    def _wape_on(
        g: dict[tuple[str, str, str, str, str], tuple[float, float]],
        keys: list[tuple[str, str, str, str, str]],
    ) -> float | None:
        if not keys:
            return None
        den = sum(abs(g[k][0]) for k in keys)
        if den <= 1e-12:
            return None
        return round(sum(abs(g[k][1] - g[k][0]) for k in keys) / den, 4)

    ratio_ab: float | None = None
    cov_asym = False
    if n_tot_a > 0 and n_tot_b > 0:
        ratio_ab = round(n_tot_a / n_tot_b, 2)
        if max(n_tot_a, n_tot_b) >= 2 * min(n_tot_a, n_tot_b):
            cov_asym = True
    return {
        "n_rows_A": n_tot_a,
        "n_rows_B": n_tot_b,
        "row_coverage_ratio_A_to_B": ratio_ab,
        "coverage_asymmetry_warning": cov_asym,
        "stratum_normalized_fallback": stratum_norm_fallback,
        "n_shared_train": len(shared_train),
        "n_shared_rolling": len(shared_roll),
        "shared_observation_mismatches": obs_mismatches,
        "shared_train_wape_A": _wape_on(ga_tr, shared_train),
        "shared_train_wape_B": _wape_on(gb_tr, shared_train),
        "shared_rolling_wape_A": _wape_on(ga_ro, shared_roll),
        "shared_rolling_wape_B": _wape_on(gb_ro, shared_roll),
    }


def _prototype_rank_key(entry: dict[str, Any]) -> tuple[int, float, float]:
    """Lower is better: eligible prototypes first, then rolling WAPE (or reported free-run WAPE), then train WAPE."""
    pm = entry.get("pre_holdout_metrics") or {}
    rw = _to_float_safe(pm.get("rolling_wape"))
    fw = _to_float_safe(pm.get("reported_free_run_wape"))
    tw = _to_float_safe(pm.get("train_wape"))
    oos_score = rw if rw is not None else (fw if fw is not None else 999.0)
    tr_score = tw if tw is not None else 999.0
    return (0 if entry.get("eligible_winner") else 1, oos_score, tr_score)


def score_consortium_prototypes(work_a: Path, work_b: Path) -> dict[str, Any]:
    """Compile a deterministic, strictly pre-holdout free-run bake-off scoreboard for Team A vs Team B."""
    sa = _score_single_prototype(work_a, "A")
    sb = _score_single_prototype(work_b, "B")
    grid_a = sa.pop("_grid_rows", {})
    grid_b = sb.pop("_grid_rows", {})
    n_tot_a = int((sa.get("pre_holdout_metrics") or {}).get("n_train_rows") or 0) + int((sa.get("pre_holdout_metrics") or {}).get("n_rolling_rows") or 0)
    n_tot_b = int((sb.get("pre_holdout_metrics") or {}).get("n_train_rows") or 0) + int((sb.get("pre_holdout_metrics") or {}).get("n_rolling_rows") or 0)
    shared_cmp = _shared_grid_comparison(grid_a, grid_b, n_tot_a, n_tot_b)

    imgs = [p for p in (sa.get("diagnostic_png"), sb.get("diagnostic_png")) if p]
    elig_a = bool(sa.get("eligible_winner"))
    elig_b = bool(sb.get("eligible_winner"))
    avail_a = bool(sa.get("evidence_available"))
    avail_b = bool(sb.get("evidence_available"))
    if elig_a and elig_b:
        # When both charters share an apples-to-apples observation grid (>=2 rolling or >=3 train rows
        # with matching observations), rank on shared-grid WAPE so dropping hard strata cannot game raw WAPE!
        sr_a, sr_b = shared_cmp["shared_rolling_wape_A"], shared_cmp["shared_rolling_wape_B"]
        st_a, st_b = shared_cmp["shared_train_wape_A"], shared_cmp["shared_train_wape_B"]
        use_shared_roll = bool(
            shared_cmp["n_shared_rolling"] >= 2
            and shared_cmp["shared_observation_mismatches"] == 0
            and sr_a is not None
            and sr_b is not None
        )
        use_shared_train = bool(
            not use_shared_roll
            and shared_cmp["n_shared_train"] >= 3
            and shared_cmp["shared_observation_mismatches"] == 0
            and st_a is not None
            and st_b is not None
        )
        if use_shared_roll:
            rec_ch = "A" if (sr_a, st_a if st_a is not None else 999.0) <= (sr_b, st_b if st_b is not None else 999.0) else "B"
            basis = f"shared-grid rolling WAPE ({sr_a:.4f} vs {sr_b:.4f} on {shared_cmp['n_shared_rolling']} shared rows)"
        elif use_shared_train:
            rec_ch = "A" if st_a <= st_b else "B"
            basis = f"shared-grid train WAPE ({st_a:.4f} vs {st_b:.4f} on {shared_cmp['n_shared_train']} shared rows)"
        else:
            rec_ch = "A" if _prototype_rank_key(sa) <= _prototype_rank_key(sb) else "B"
            basis = "rolling/free-run WAPE"
        asym_note = (
            f" [NOTE: row-coverage asymmetry A={n_tot_a} vs B={n_tot_b} — inspect dropped strata in Autopsy!]"
            if shared_cmp["coverage_asymmetry_warning"]
            else ""
        )
        reason = f"Both charters passed pre-holdout free-run & persistence checks; Charter {rec_ch} leads on {basis}.{asym_note}"
        both_failed = False
    elif elig_a:
        rec_ch = "A"
        reason = f"Charter A passed free-run & persistence checks while Charter B was disqualified ({'; '.join(sb.get('disqualification_reasons') or ['missing fit'])})."
        both_failed = False
    elif elig_b:
        rec_ch = "B"
        reason = f"Charter B passed free-run & persistence checks while Charter A was disqualified ({'; '.join(sa.get('disqualification_reasons') or ['missing fit'])})."
        both_failed = False
    elif not avail_a and not avail_b:
        rec_ch = "INSUFFICIENT_EVIDENCE"
        reason = (
            "Neither prototype produced usable paired pre-holdout predictions — inspect prototype logs/code "
            "and synthesize Model v2 directly from the locked decision contract and audited physics memo."
        )
        both_failed = False
    else:
        rec_ch = "NEITHER_REPLACE_SKELETON"
        reason = (
            "Available prototype(s) failed pre-holdout free-run / persistence checks — discard shock-reset or "
            "overfit prototype skeletons and synthesize a clean unconditioned mechanistic engine consistent with the locked contract."
        )
        both_failed = True
    return {
        "A": sa,
        "B": sb,
        "shared_grid_comparison": shared_cmp,
        "diagnostic_images": imgs,
        "bakeoff_recommendation": {
            "recommended_charter": rec_ch,
            "both_failed_free_run": both_failed,
            "both_unavailable": bool(not avail_a and not avail_b),
            "reason": reason,
        },
    }


def _prototype_has_usable_artifacts(work_dir: Path) -> bool:
    """Return True only when a consortium thread emitted usable prototype fit/diagnostic data (not an empty stub)."""
    fit_p = work_dir / "output" / "prototype_fit.csv"
    if fit_p.is_file() and fit_p.stat().st_size > 20:
        n_valid = 0
        try:
            with fit_p.open(encoding="utf-8", errors="replace") as fh:
                for row in csv.DictReader(fh):
                    if _to_float_safe(row.get("observed")) is not None and _to_float_safe(row.get("modeled")) is not None:
                        n_valid += 1
                        if n_valid >= 2:
                            return True
        except OSError:
            pass
    diag_p = work_dir / "output" / "prototype_diagnostics.json"
    model_d = work_dir / "model"
    has_nonempty_py = model_d.is_dir() and any(
        p.is_file() and not p.is_symlink() and p.stat().st_size >= 200 for p in model_d.glob("*.py")
    )
    if has_nonempty_py and diag_p.is_file() and diag_p.stat().st_size > 10:
        try:
            obj = json.loads(diag_p.read_text(encoding="utf-8", errors="replace"))
            if isinstance(obj, dict) and obj:
                return True
        except Exception:
            pass
    return False


def prepare_consortium_workspace(app_dir: Path, work_dir: Path) -> None:
    """Create an isolated prototype sandbox copying frozen Stage 1 inputs (zero cross-thread visibility)."""
    if work_dir.exists():
        shutil.rmtree(work_dir, ignore_errors=True)
    (work_dir / "model").mkdir(parents=True, exist_ok=True)
    (work_dir / "output").mkdir(parents=True, exist_ok=True)
    src_data = app_dir / "data_collected"
    if src_data.is_dir() and not src_data.is_symlink():
        shutil.copytree(
            src_data,
            work_dir / "data_collected",
            symlinks=False,
            ignore_dangling_symlinks=True,
            ignore=_ignore_symlinks,
        )
    else:
        (work_dir / "data_collected").mkdir(parents=True, exist_ok=True)
    dc = app_dir / "decision_contract.yaml"
    if dc.is_file() and not dc.is_symlink():
        shutil.copy2(dc, work_dir / "decision_contract.yaml")
    memo_c = app_dir / "model" / "physics_memo_critiqued.md"
    if memo_c.is_file() and not memo_c.is_symlink():
        shutil.copy2(memo_c, work_dir / "model" / "physics_memo_critiqued.md")


def run_consortium_and_autopsy(
    orch: Any,
    instruction: str,
    *,
    is_deep: bool,
    budget_scale: float,
) -> tuple[Path, Path, dict[str, Any], dict[str, Any], int, bool]:
    """Execute Stage 1.5 (Physics Memo + Cross-Family Critique) -> Stage 2a-Parallel (Charter A || Charter B)
    -> Pre-Holdout Free-Run Bake-Off -> Multimodal Cross-Family Mechanism Autopsy."""
    # Stage 1.5a: Pre-Code Physics & Formulation Memo (fresh post-seal session so Stage-1 holdout memory never leaks!)
    orch._call_builder(
        "stage15_physics_memo",
        instruction + "\n\n" + STAGE15_PHYSICS_MEMO_PROMPT,
        resume=False,
        budget=orch._builder_cap(9.0, budget_scale, min_headroom=3.5),
        session_id="builder_s15_sealed",
        track_main_cap=True,
    )

    # Stage 1.5b: Read-Only Cross-Family Pre-Code Physics Critique (guarded against workspace mutations!)
    phys_res, phys_mut, _ = orch._run_guarded_critic(
        "stage15_physics_critic",
        STAGE15_PHYSICS_CRITIQUE_PROMPT.format(instruction=instruction),
        stage_label="stage15_physics",
        images=[],
        budget=2.0,
        home_suffix="_phys",
    )
    phys_obj = (
        {"verdict": "ERROR", "summary": "Stage 1.5 physics critic mutated protected workspace artifacts.", "critical_issues": []}
        if phys_mut
        else _parse_critic_verdict(phys_res, "physics_memo")
    )
    (orch.app_dir / "model" / "physics_critique.json").write_text(
        json.dumps(phys_obj, indent=2), encoding="utf-8"
    )
    raw_memo_p = orch.app_dir / "model" / "physics_memo.md"
    raw_memo_txt = (
        raw_memo_p.read_text(encoding="utf-8", errors="replace")
        if raw_memo_p.is_file()
        else "# Pre-Code Physics Memo\n(No physics_memo.md emitted; follow decision_contract.yaml and data_forensics.md.)\n"
    )
    critiqued_memo = (
        raw_memo_txt.rstrip()
        + "\n\n---\n\n## Independent Cross-Family Pre-Code Physics Critique\n"
        + f"**Verdict:** `{phys_obj.get('verdict', 'UNKNOWN')}`\n\n"
        + f"**Summary:** {phys_obj.get('summary', '')}\n\n"
        + "```json\n"
        + json.dumps(phys_obj, indent=2)
        + "\n```\n"
    )
    (orch.app_dir / "model" / "physics_memo_critiqued.md").write_text(critiqued_memo, encoding="utf-8")

    # Stage 2a-Parallel: Isolated Cross-Family Prototype Exploration (Team A || Team B)
    cons_root = orch.state_dir / "consortium"
    work_a = cons_root / "work_A"
    work_b = cons_root / "work_B"
    prepare_consortium_workspace(orch.app_dir, work_a)
    prepare_consortium_workspace(orch.app_dir, work_b)

    prompt_a = STAGE2A_CONSORTIUM_CHARTER_PROMPT.format(
        charter_label="A",
        charter_name="Charter A",
        work_dir=str(work_a),
        instruction=instruction,
    )
    prompt_b = STAGE2A_CONSORTIUM_CHARTER_PROMPT.format(
        charter_label="B",
        charter_name="Charter B",
        work_dir=str(work_b),
        instruction=instruction,
    )
    cons_tmo = max(300, int(orch.cfg.consortium_timeout_s)) if orch.cfg.consortium_timeout_s else None
    proto_budget = round(6.5 * budget_scale, 2)
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
        f_a = ex.submit(
            orch._call_builder,
            "stage2a_consortium_A",
            prompt_a,
            resume=False,
            budget=proto_budget,
            timeout_s=cons_tmo,
            cwd=work_a,
            cfg_dir_override=orch.state_dir / f"{orch.cfg.builder}_consortium_A",
            session_id="consortium_A",
            track_main_cap=False,
            effort="medium",
        )
        f_b = ex.submit(
            orch._call_peer_builder,
            "stage2a_consortium_B",
            prompt_b,
            cwd=work_b,
            budget=proto_budget,
            timeout_s=cons_tmo,
            session_id="consortium_B",
        )
        for tag_w, fut, sid_w in (("stage2a_consortium_A", f_a, "consortium_A"), ("stage2a_consortium_B", f_b, "consortium_B")):
            try:
                fut.result()
            except Exception as exc:
                print(f"[v3] WARNING: consortium worker {tag_w} raised {type(exc).__name__}: {exc}", flush=True)
                orch._record_stage(
                    tag_w,
                    {"rc": -1, "timed_out": False, "seconds": 0.0, "cost_usd": 0.0, "error": f"{type(exc).__name__}: {exc}"},
                    role="builder",
                    session_id=sid_w,
                    cumulative_session=False,
                )

    # P2-2 Fix: Require usable prototype artifacts (not an empty stub .py) before skipping Charter-B fallback
    b_has_artifacts = _prototype_has_usable_artifacts(work_b)
    consortium_b_fallback_used = False
    if not b_has_artifacts and orch.cfg.enable_consortium_b_fallback:
        print(
            "[v3] consortium Team B emitted no usable prototype artifacts; running isolated fresh-context "
            f"{orch.cfg.builder} Charter B fallback...",
            flush=True,
        )
        consortium_b_fallback_used = True
        orch._call_builder(
            "stage2a_consortium_B_fallback",
            prompt_b
            + "\n\nIMPORTANT: Build Charter B cleanly from scratch as a genuinely distinct mechanistic "
            "alternative to Charter A (isolated workspace; zero shared state with Charter A).",
            resume=False,
            budget=proto_budget,
            timeout_s=cons_tmo,
            cwd=work_b,
            cfg_dir_override=orch.state_dir / f"{orch.cfg.builder}_consortium_B_fallback",
            session_id="consortium_B_fallback",
            track_main_cap=False,
            effort="medium",
        )

    # Deterministic Pre-Holdout Free-Run Bake-Off
    bakeoff = score_consortium_prototypes(work_a, work_b)
    bakeoff_txt = json.dumps(bakeoff, indent=2)
    (orch.app_dir / "model" / "consortium_bakeoff.json").write_text(bakeoff_txt, encoding="utf-8")

    # Archive bake-off diagnostics & images into log_dir/consortium/ (never auth files!)
    arch_dir = orch.log_dir / "consortium"
    arch_dir.mkdir(parents=True, exist_ok=True)
    (arch_dir / "consortium_bakeoff.json").write_text(bakeoff_txt, encoding="utf-8")
    (arch_dir / "physics_memo_critiqued.md").write_text(critiqued_memo, encoding="utf-8")
    for lbl, wd in (("A", work_a), ("B", work_b)):
        png_s = bakeoff.get(lbl, {}).get("diagnostic_png")
        if png_s and Path(png_s).is_file():
            try:
                shutil.copy2(png_s, arch_dir / f"prototype_{lbl}_fit_diagnostic.png")
            except OSError:
                pass

    # Multimodal Cross-Family Mechanism Autopsy (guarded against workspace mutations!)
    autopsy_imgs = [p for p in (bakeoff.get("diagnostic_images") or []) if Path(p).is_file()][:4]
    autopsy_res, _, _ = orch._run_guarded_critic(
        "stage2a_mechanism_autopsy",
        STAGE2A_AUTOPSY_PROMPT.format(
            instruction=instruction,
            bakeoff_json=bakeoff_txt,
            work_a_dir=str(work_a),
            work_b_dir=str(work_b),
        ),
        stage_label="stage2a_mechanism_autopsy",
        images=autopsy_imgs,
        budget=2.5,
        home_suffix="_autopsy",
    )
    autopsy_md = (autopsy_res.get("final_text") or "").strip()
    if not autopsy_md:
        autopsy_md = (
            "# Mechanism Autopsy (Fallback)\n"
            "Cross-family autopsy returned empty output; synthesize the strongest pre-holdout free-run "
            "physics from Team A and Team B while honoring `model/physics_memo_critiqued.md`.\n"
        )
    (orch.app_dir / "model" / "mechanism_autopsy.md").write_text(autopsy_md + "\n", encoding="utf-8")
    (arch_dir / "mechanism_autopsy.md").write_text(autopsy_md + "\n", encoding="utf-8")
    return work_a, work_b, phys_obj, bakeoff, len(autopsy_md.encode("utf-8")), consortium_b_fallback_used
