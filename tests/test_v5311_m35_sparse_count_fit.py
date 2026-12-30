"""Comprehensive tests for M3.5 PR B (#632): sparse low-count training adequacy."""
from __future__ import annotations

import json
import math
from types import SimpleNamespace
from typing import Callable

import numpy as np
import pandas as pd
import pytest

from v3.count_fit import MIN_SPARSE_BLOCKS, SPARSE_MEAN_MAX, sparse_count_target_totals
from v3.error_codes import FailureCode, PolicyThresholds
from v3.host_scoring import score_predictions
from v3.schema import TargetSpec


def _make_panel(
    seed: int,
    n_strata: int,
    n_periods: int,
    lam_fn: Callable[[int, int], float],
    pred_fn: Callable[[np.random.Generator, int, int, float], np.ndarray],
    *,
    col: str = "events",
    n_draws: int = 48,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    obs_rows: list[dict[str, object]] = []
    pred_rows: list[dict[str, object]] = []
    for s_idx in range(n_strata):
        s_name = f"s{s_idx}"
        for t in range(1, n_periods + 1):
            lam = float(lam_fn(s_idx, t))
            y = int(rng.poisson(lam)) if lam > 0.0 else 0
            obs_rows.append({"period": t, "stratum": s_name, col: y})
            draws = np.asarray(pred_fn(rng, s_idx, t, lam), dtype=float)
            assert draws.size == n_draws
            for d_idx in range(n_draws):
                pred_rows.append({"period": t, "stratum": s_name, "draw_id": d_idx, col: float(draws[d_idx])})
    return pd.DataFrame(obs_rows), pd.DataFrame(pred_rows)


def _has_code(rep, code: FailureCode) -> bool:
    return any(v.code == code for v in rep.violations)


@pytest.mark.parametrize("lam", [0.3, 0.5, 1.0])
def test_stationary_poisson_oracles_pass_train_adequacy(lam: float) -> None:
    obs_df, pred_df = _make_panel(
        seed=100 + int(lam * 100),
        n_strata=6,
        n_periods=117,
        lam_fn=lambda _s, _t: lam,
        pred_fn=lambda rng, _s, _t, lv: rng.poisson(lv, size=48),
    )
    pol = PolicyThresholds()
    rep = score_predictions(pred_df, obs_df, split="train", target_cols=["events"], policy=pol)
    # Point-median WAPE on sparse Poisson exceeds train_wape_max (0.65), motivating #632
    assert rep.pooled_wape is not None and rep.pooled_wape > pol.train_wape_max
    blk_wape = rep.per_target["events"].get("sparse_block_wape")
    assert blk_wape is not None and 0.0 < blk_wape <= pol.train_wape_max
    assert not _has_code(rep, FailureCode.TRAIN_FIT_FAIL), rep.violations
    assert rep.violations == ()
    # JSON serialization preserves sparse_block_wape cleanly
    serialized = json.loads(json.dumps(rep.to_dict()))
    assert math.isclose(serialized["per_target"]["events"]["sparse_block_wape"], blk_wape, rel_tol=1e-12)


def test_outbreak_poisson_oracle_passes_while_flatline_fails() -> None:
    def wave_lam(_s: int, t: int) -> float:
        return 0.1 + 1.4 * math.exp(-0.5 * ((t - 60) / 14.0) ** 2)

    obs_df, oracle_pred = _make_panel(
        seed=202,
        n_strata=6,
        n_periods=117,
        lam_fn=wave_lam,
        pred_fn=lambda rng, _s, _t, lv: rng.poisson(lv, size=48),
    )
    pol = PolicyThresholds()
    rep_ok = score_predictions(oracle_pred, obs_df, split="train", target_cols=["events"], policy=pol)
    assert rep_ok.pooled_wape is not None and rep_ok.pooled_wape > pol.train_wape_max
    assert rep_ok.per_target["events"]["sparse_block_wape"] <= pol.train_wape_max
    assert not _has_code(rep_ok, FailureCode.TRAIN_FIT_FAIL)

    # Outbreak flat-line: constant Poisson(ybar) misses temporal wave shape
    ybar = float(obs_df["events"].mean())
    rng = np.random.default_rng(203)
    flat_rows = []
    for row in obs_df.itertuples(index=False):
        draws = rng.poisson(ybar, size=48)
        for d_idx, val in enumerate(draws):
            flat_rows.append({"period": row.period, "stratum": row.stratum, "draw_id": d_idx, "events": float(val)})
    rep_flat = score_predictions(pd.DataFrame(flat_rows), obs_df, split="train", target_cols=["events"], policy=pol)
    assert rep_flat.per_target["events"]["sparse_block_wape"] > pol.train_wape_max
    assert _has_code(rep_flat, FailureCode.TRAIN_FIT_FAIL)


@pytest.mark.parametrize(
    "mode",
    ["all_zero", "near_zero_jitter", "const_point_mass", "jittered_point_mass", "overpred_3x", "negative_draws"],
)
def test_adversarial_and_degenerate_forecasts_still_fail(mode: str) -> None:
    lam = 0.3

    def bad_pred(rng: np.random.Generator, _s: int, _t: int, lv: float) -> np.ndarray:
        if mode == "all_zero":
            return np.zeros(48)
        if mode == "near_zero_jitter":
            arr = np.zeros(48)
            arr[0] = 1e-4
            return arr
        if mode == "const_point_mass":
            return np.full(48, lv)
        if mode == "jittered_point_mass":
            return lv + np.linspace(-1e-5, 1e-5, 48)
        if mode == "overpred_3x":
            return rng.poisson(3.0 * lv, size=48)
        return rng.normal(lv, 0.5, size=48)  # negative draws violate non-negative count domain

    obs_df, pred_df = _make_panel(seed=301, n_strata=6, n_periods=117, lam_fn=lambda _s, _t: lam, pred_fn=bad_pred)
    rep = score_predictions(pred_df, obs_df, split="train", target_cols=["events"], policy=PolicyThresholds())
    assert _has_code(rep, FailureCode.TRAIN_FIT_FAIL), f"mode={mode} unexpectedly passed: {rep.per_target}"
    if mode in ("all_zero", "const_point_mass", "negative_draws"):
        assert "sparse_block_wape" not in rep.per_target["events"]


def test_trailing_remainder_and_zero_stratum_blowups_caught() -> None:
    # 100 periods at lam=0.3 -> block_size ~ 13 -> 7 blocks (91 periods) + 9-period trailing remainder
    def spiked_tail(rng: np.random.Generator, s_idx: int, t: int, lv: float) -> np.ndarray:
        if s_idx == 0 and t > 91:
            return rng.poisson(50.0, size=48)
        return rng.poisson(lv, size=48)

    obs_df, pred_df = _make_panel(seed=401, n_strata=6, n_periods=100, lam_fn=lambda _s, _t: 0.3, pred_fn=spiked_tail)
    pol = PolicyThresholds()
    rep_tail = score_predictions(pred_df, obs_df, split="train", target_cols=["events"], policy=pol)
    assert rep_tail.per_target["events"]["sparse_block_wape"] > pol.train_wape_max
    assert _has_code(rep_tail, FailureCode.TRAIN_FIT_FAIL)

    # All-zero observed stratum (s5) where model predicts phantom cases
    def zero_s_lam(s_idx: int, _t: int) -> float:
        return 0.0 if s_idx == 5 else 0.3

    def zero_s_pred(rng: np.random.Generator, s_idx: int, _t: int, lv: float) -> np.ndarray:
        return rng.poisson(5.0 if s_idx == 5 else lv, size=48)

    obs_z, pred_z = _make_panel(seed=402, n_strata=6, n_periods=117, lam_fn=zero_s_lam, pred_fn=zero_s_pred)
    rep_z = score_predictions(pred_z, obs_z, split="train", target_cols=["events"], policy=pol)
    assert rep_z.per_target["events"]["sparse_block_wape"] > pol.train_wape_max
    assert _has_code(rep_z, FailureCode.TRAIN_FIT_FAIL)


def test_ultra_rare_zero_block_stratum_scored_without_inflating_blocks() -> None:
    # Stratum s5 has exactly 1 observed event across 117 periods (nb=0); strata s0..s4 have lam=0.3.
    obs_df, pred_ok = _make_panel(
        seed=451,
        n_strata=6,
        n_periods=117,
        lam_fn=lambda s, _t: 0.0 if s == 5 else 0.3,
        pred_fn=lambda rng, s, _t, lv: rng.poisson(0.01 if s == 5 else lv, size=48),
    )
    obs_df.loc[(obs_df["stratum"] == "s5") & (obs_df["period"] == 50), "events"] = 1
    pol = PolicyThresholds()
    rep_ok = score_predictions(pred_ok, obs_df, split="train", target_cols=["events"], policy=pol)
    assert not _has_code(rep_ok, FailureCode.TRAIN_FIT_FAIL)

    # Blowing up predictions on that nb=0 ultra-rare stratum MUST still fail
    pred_bad = pred_ok.copy()
    pred_bad.loc[pred_bad["stratum"] == "s5", "events"] = 10.0
    rep_bad = score_predictions(pred_bad, obs_df, split="train", target_cols=["events"], policy=pol)
    assert rep_bad.per_target["events"]["sparse_block_wape"] > pol.train_wape_max
    assert _has_code(rep_bad, FailureCode.TRAIN_FIT_FAIL)


def test_ineligible_series_and_non_train_splits_unchanged() -> None:
    pol = PolicyThresholds()

    # 1. Dense series (mean >= 2.0) with bad forecast: never eligible
    obs_d, pred_d = _make_panel(
        seed=501, n_strata=4, n_periods=60,
        lam_fn=lambda _s, _t: 3.5,
        pred_fn=lambda rng, _s, _t, _lv: rng.poisson(0.5, size=48),
    )
    rep_d = score_predictions(pred_d, obs_d, split="train", target_cols=["events"], policy=pol)
    assert "sparse_block_wape" not in rep_d.per_target["events"]
    assert _has_code(rep_d, FailureCode.TRAIN_FIT_FAIL)

    # 2. One dense stratum (mean >= 2.0) + 5 sparse strata (overall mean < 2.0): never eligible
    obs_m, pred_m = _make_panel(
        seed=502, n_strata=6, n_periods=80,
        lam_fn=lambda s, _t: 3.0 if s == 0 else 0.3,
        pred_fn=lambda rng, s, _t, lv: rng.poisson(0.1 if s == 0 else lv, size=48),
    )
    assert float(obs_m["events"].mean()) < SPARSE_MEAN_MAX
    rep_m = score_predictions(pred_m, obs_m, split="train", target_cols=["events"], policy=pol)
    assert "sparse_block_wape" not in rep_m.per_target["events"]
    assert _has_code(rep_m, FailureCode.TRAIN_FIT_FAIL)

    # 3. Continuous non-integer observations
    obs_c, pred_c = _make_panel(
        seed=503, n_strata=6, n_periods=80,
        lam_fn=lambda _s, _t: 0.3,
        pred_fn=lambda rng, _s, _t, lv: rng.poisson(lv, size=48),
    )
    obs_c["events"] = obs_c["events"].astype(float) + 0.25
    rep_c = score_predictions(pred_c, obs_c, split="train", target_cols=["events"], policy=pol)
    assert "sparse_block_wape" not in rep_c.per_target["events"]
    assert _has_code(rep_c, FailureCode.TRAIN_FIT_FAIL)

    # 4. Negative observation
    obs_n, pred_n = _make_panel(
        seed=504, n_strata=6, n_periods=80,
        lam_fn=lambda _s, _t: 0.3,
        pred_fn=lambda rng, _s, _t, lv: rng.poisson(lv, size=48),
    )
    obs_n.loc[0, "events"] = -1
    rep_n = score_predictions(pred_n, obs_n, split="train", target_cols=["events"], policy=pol)
    assert "sparse_block_wape" not in rep_n.per_target["events"]
    assert _has_code(rep_n, FailureCode.TRAIN_FIT_FAIL)

    # 5. Short series (< MIN_SPARSE_BLOCKS blocks)
    obs_s, pred_s = _make_panel(
        seed=505, n_strata=1, n_periods=20,
        lam_fn=lambda _s, _t: 0.5,
        pred_fn=lambda rng, _s, _t, lv: rng.poisson(lv, size=48),
    )
    rep_s = score_predictions(pred_s, obs_s, split="train", target_cols=["events"], policy=pol)
    assert "sparse_block_wape" not in rep_s.per_target["events"]
    assert _has_code(rep_s, FailureCode.TRAIN_FIT_FAIL)

    # 6. Rolling and holdout splits NEVER use sparse_block_wape
    obs_sp, pred_sp = _make_panel(
        seed=506, n_strata=6, n_periods=117,
        lam_fn=lambda _s, _t: 0.3,
        pred_fn=lambda rng, _s, _t, lv: rng.poisson(lv, size=48),
    )
    for non_train in ("rolling", "holdout"):
        rep_nt = score_predictions(pred_sp, obs_sp, split=non_train, target_cols=["events"], policy=pol)
        assert "sparse_block_wape" not in rep_nt.per_target["events"]

    # 7. Incomplete predictions fail closed (never sparse-eligible)
    pred_inc = pred_sp.loc[~((pred_sp["stratum"] == "s0") & (pred_sp["period"] == 1))].copy()
    rep_inc = score_predictions(pred_inc, obs_sp, split="train", target_cols=["events"], policy=pol)
    assert "sparse_block_wape" not in rep_inc.per_target["events"]
    assert _has_code(rep_inc, FailureCode.SCHEMA_VALIDATION_ERROR)
    assert _has_code(rep_inc, FailureCode.TRAIN_FIT_FAIL)

    # 8. Custom tighter PolicyThresholds.train_wape_max is respected
    tight_pol = PolicyThresholds(train_wape_max=0.20)
    rep_tight = score_predictions(pred_sp, obs_sp, split="train", target_cols=["events"], policy=tight_pol)
    assert rep_tight.per_target["events"]["sparse_block_wape"] > 0.20
    assert _has_code(rep_tight, FailureCode.TRAIN_FIT_FAIL)


def _dummy_manifest(units_mixed: bool) -> SimpleNamespace:
    u2 = "rate_per_100k" if units_mixed else "count"
    return SimpleNamespace(
        targets=(
            TargetSpec("sparse_c", "observable", unit="count"),
            TargetSpec("dense_c", "observable", unit=u2),
        ),
    )


@pytest.mark.parametrize("units_mixed", [False, True])
def test_mixed_multi_target_safety(units_mixed: bool) -> None:
    pol = PolicyThresholds()
    man = _dummy_manifest(units_mixed)
    obs_s, pred_s = _make_panel(
        seed=601, n_strata=6, n_periods=117,
        lam_fn=lambda _s, _t: 0.3,
        pred_fn=lambda rng, _s, _t, lv: rng.poisson(lv, size=48),
        col="sparse_c",
    )

    # Case A: good sparse (blk ~ 0.40) + good dense (wape ~ 0.20) -> PASS
    obs_a = obs_s.copy()
    obs_a["dense_c"] = 100.0
    pred_a = pred_s.copy()
    pred_a["dense_c"] = 80.0
    rep_a = score_predictions(pred_a, obs_a, split="train", target_cols=["sparse_c", "dense_c"], policy=pol, manifest=man)
    assert not _has_code(rep_a, FailureCode.TRAIN_FIT_FAIL)

    # Case B: good sparse (blk ~ 0.40) + BAD dense (wape = 0.95) -> STILL FAIL
    pred_b = pred_s.copy()
    pred_b["dense_c"] = 5.0
    rep_b = score_predictions(pred_b, obs_a, split="train", target_cols=["sparse_c", "dense_c"], policy=pol, manifest=man)
    assert _has_code(rep_b, FailureCode.TRAIN_FIT_FAIL)

    # Case C: BAD sparse (3x overpred, blk > 2.0) + ok dense (wape = 0.40) -> STILL FAIL
    _, pred_bad_s = _make_panel(
        seed=602, n_strata=6, n_periods=117,
        lam_fn=lambda _s, _t: 0.3,
        pred_fn=lambda rng, _s, _t, lv: rng.poisson(3.0 * lv, size=48),
        col="sparse_c",
    )
    pred_c = pred_bad_s.copy()
    pred_c["dense_c"] = 60.0
    rep_c = score_predictions(pred_c, obs_a, split="train", target_cols=["sparse_c", "dense_c"], policy=pol, manifest=man)
    assert _has_code(rep_c, FailureCode.TRAIN_FIT_FAIL)

    # Case D: good sparse + all-zero observed second target (zero_obs_ok) -> PASS
    obs_d = obs_s.copy()
    obs_d["dense_c"] = 0.0
    pred_d = pred_s.copy()
    pred_d["dense_c"] = 0.0
    rep_d = score_predictions(pred_d, obs_d, split="train", target_cols=["sparse_c", "dense_c"], policy=pol, manifest=man)
    assert not _has_code(rep_d, FailureCode.TRAIN_FIT_FAIL)


def test_direct_sparse_count_target_totals_unstratified_and_empty() -> None:
    assert sparse_count_target_totals({}, {}, "events", False) is None
    rng = np.random.default_rng(701)
    obs_map = {(t,): float(rng.poisson(0.5)) for t in range(1, 101)}
    pred_groups = {(t,): pd.DataFrame({"events": rng.poisson(0.5, size=48).astype(float)}) for t in range(1, 101)}
    res = sparse_count_target_totals(obs_map, pred_groups, "events", False)
    assert res is not None
    blk_err, blk_obs, n_blocks, clim_sum = res
    assert n_blocks >= MIN_SPARSE_BLOCKS
    assert blk_obs == sum(obs_map.values())
    assert 0.0 < clim_sum < blk_obs
    assert 0.0 <= blk_err / blk_obs <= 0.65


def test_degenerate_shifted_and_collapsed_tail_spike_exploits_blocked() -> None:
    pol = PolicyThresholds()
    # Exploit 1 (Codex P1): obs repeats [1,0,0,0], deterministic pred repeats [0,1,0,0] with 1/4608 draw perturbed
    obs = pd.DataFrame([{"period": t, "events": 1 if (t % 4 == 1) else 0} for t in range(1, 97)])
    pred_rows = []
    for t in range(1, 97):
        base = 1.0 if (t % 4 == 2) else 0.0
        for d in range(48):
            val = base + (1e-3 if (t == 1 and d == 0) else 0.0)
            pred_rows.append({"period": t, "draw_id": d, "events": val})
    rep_shift = score_predictions(pd.DataFrame(pred_rows), obs, split="train", target_cols=["events"], policy=pol)
    assert _has_code(rep_shift, FailureCode.TRAIN_FIT_FAIL)

    # Exploit 2 (Codex P1): 47 zeros + 1 draw of 12 per cell -> mean=0.25, block WAPE=0.0, collapsed 95% PI [0, 0]
    spike_rows = [
        {"period": t, "draw_id": d, "events": 12.0 if d == 47 else 0.0}
        for t in range(1, 97)
        for d in range(48)
    ]
    rep_spike = score_predictions(pd.DataFrame(spike_rows), obs, split="train", target_cols=["events"], policy=pol)
    assert _has_code(rep_spike, FailureCode.TRAIN_FIT_FAIL)


def test_duplicate_target_cols_rejected_and_cannot_dilute_pooled_wape() -> None:
    pol = PolicyThresholds()
    obs_s, pred_s = _make_panel(
        seed=801, n_strata=6, n_periods=117,
        lam_fn=lambda _s, _t: 0.3,
        pred_fn=lambda rng, _s, _t, lv: rng.poisson(lv, size=48),
        col="x",
    )
    obs_s["z"] = 100.0
    pred_s["z"] = 5.0
    rep = score_predictions(pred_s, obs_s, split="train", target_cols=["x", "x", "x", "x", "z"], policy=pol)
    assert _has_code(rep, FailureCode.SCHEMA_VALIDATION_ERROR)


def test_nan_missing_observation_disqualifies_sparse_adequacy() -> None:
    pol = PolicyThresholds()
    obs_df, pred_df = _make_panel(
        seed=802, n_strata=6, n_periods=117,
        lam_fn=lambda _s, _t: 0.3,
        pred_fn=lambda rng, _s, _t, lv: rng.poisson(lv, size=48),
    )
    obs_nan = obs_df.copy()
    obs_nan["events"] = obs_nan["events"].astype(float)
    obs_nan.loc[0, "events"] = float("nan")
    rep = score_predictions(pred_df, obs_nan, split="train", target_cols=["events"], policy=pol)
    assert "sparse_block_wape" not in rep.per_target["events"]
    assert _has_code(rep, FailureCode.TRAIN_FIT_FAIL)


def test_negative_raw_draws_concealed_by_stratum_collapse_disqualified() -> None:
    pol = PolicyThresholds()
    rng = np.random.default_rng(803)
    obs = pd.DataFrame([{"period": t, "events": int(rng.poisson(0.3))} for t in range(1, 201)])
    pred_rows = []
    for row in obs.itertuples(index=False):
        draws = rng.poisson(0.3, size=48).astype(float)
        for d, val in enumerate(draws):
            pred_rows.append({"period": row.period, "stratum": "neg", "draw_id": d, "events": -1.0})
            pred_rows.append({"period": row.period, "stratum": "pos", "draw_id": d, "events": val + 1.0})
    rep = score_predictions(pd.DataFrame(pred_rows), obs, split="train", target_cols=["events"], policy=pol)
    assert "sparse_block_wape" not in rep.per_target["events"]
    assert _has_code(rep, FailureCode.TRAIN_FIT_FAIL)


def test_tiny_subnormal_positive_observation_does_not_overflow() -> None:
    pol = PolicyThresholds()
    obs_df, pred_df = _make_panel(
        seed=804, n_strata=6, n_periods=117,
        lam_fn=lambda s, _t: 0.0 if s == 5 else 0.3,
        pred_fn=lambda rng, s, _t, lv: rng.poisson(0.01 if s == 5 else lv, size=48),
    )
    obs_df["events"] = obs_df["events"].astype(float)
    obs_df.loc[(obs_df["stratum"] == "s5") & (obs_df["period"] == 1), "events"] = 1e-310
    rep = score_predictions(pred_df, obs_df, split="train", target_cols=["events"], policy=pol)
    assert "sparse_block_wape" not in rep.per_target["events"]
    assert _has_code(rep, FailureCode.TRAIN_FIT_FAIL)


def test_unresolved_strata_do_not_hide_mistimed_forecast() -> None:
    cells = [(f"s{s}", t) for s in range(6) for t in range(1, 105)]
    obs = pd.DataFrame([{"period": t, "stratum": s, "events": int(t in (1, 3, 5, 7, 9))} for s, t in cells])
    pred = pd.DataFrame([
        {"period": t, "stratum": s, "draw_id": d, "events": float(t > 94 and d % 2)}
        for s, t in cells
        for d in range(48)
    ])
    rep = score_predictions(pred, obs, split="train", target_cols=["events"], policy=PolicyThresholds())
    assert "sparse_block_wape" not in rep.per_target["events"]
    assert _has_code(rep, FailureCode.TRAIN_FIT_FAIL)


def test_good_sparse_targets_do_not_rescue_zero_or_bad_dense_target() -> None:
    pol = PolicyThresholds()
    # Two good sparse targets (~0.40) + one all-zero sparse target (1.0) -> MUST FAIL
    panels = [
        _make_panel(611 + i, 6, 117, lambda _s, _t: 0.3, lambda r, _s, _t, lv: r.poisson(lv, size=48), col=c)
        for i, c in enumerate("abc")
    ]
    obs3 = panels[0][0].assign(b=panels[1][0]["b"], c=panels[2][0]["c"])
    pred3 = panels[0][1].assign(b=panels[1][1]["b"], c=0.0)
    rep3 = score_predictions(pred3, obs3, split="train", target_cols=["a", "b", "c"], policy=pol)
    assert _has_code(rep3, FailureCode.TRAIN_FIT_FAIL)

    # Mixed units: one good sparse target (~0.40) + one bad dense target (0.85) -> MUST FAIL (mean was 0.625)
    man = _dummy_manifest(units_mixed=True)
    obs_m = panels[0][0].rename(columns={"a": "sparse_c"}).assign(dense_c=100.0)
    pred_m = panels[0][1].rename(columns={"a": "sparse_c"}).assign(dense_c=15.0)
    rep_m = score_predictions(pred_m, obs_m, split="train", target_cols=["sparse_c", "dense_c"], policy=pol, manifest=man)
    assert _has_code(rep_m, FailureCode.TRAIN_FIT_FAIL)


def test_shifted_crps_exploit_gapped_periods_int64_overflow_and_object_pred() -> None:
    pol = PolicyThresholds()

    # 1. Codex P1 #1: shifted [3, 45, 0, 0] ones/48 on repeating [1, 0, 0, 0] -> 100% cov, 0 blk WAPE, CRPS 1.76 >= 1.0 -> FAIL
    obs = pd.DataFrame([{"period": t, "events": 1 if (t % 4 == 1) else 0} for t in range(1, 97)])
    counts = (3, 45, 0, 0)
    pred_shift = pd.DataFrame([
        {"period": t, "draw_id": d, "events": 1.0 if d < counts[(t - 1) % 4] else 0.0}
        for t in range(1, 97)
        for d in range(48)
    ])
    rep_shift = score_predictions(pred_shift, obs, split="train", target_cols=["events"], policy=pol)
    assert rep_shift.per_target["events"]["scaled_crps"] >= 1.0
    assert _has_code(rep_shift, FailureCode.TRAIN_FIT_FAIL)

    # 2. Codex P1 #2: gapped non-adjacent periods [0, 1, 1002, 1003, ...] MUST NOT pool across gaps
    periods = [1002 * (i // 2) + (i % 2) for i in range(96)]
    obs_gap = pd.DataFrame([{"period": p, "events": 1 if (i % 4 == 0) else 0} for i, p in enumerate(periods)])
    pred_gap = pd.DataFrame([
        {"period": p, "draw_id": d, "events": 1.0 if d < 12 else 0.0}
        for p in periods
        for d in range(48)
    ])
    rep_gap = score_predictions(pred_gap, obs_gap, split="train", target_cols=["events"], policy=pol)
    assert "sparse_block_wape" not in rep_gap.per_target["events"]
    assert _has_code(rep_gap, FailureCode.TRAIN_FIT_FAIL)

    # 3. Codex P2 #1: int64 wraparound (4 * 2**62 wraps to 0 in int64) during stratum collapse must cast to float64
    big = 1 << 62
    pred_big_rows = []
    for t in range(1, 97):
        for d in range(48):
            sig = 1 if d < 12 else 0
            for s_idx in range(4):
                pred_big_rows.append({"period": t, "stratum": f"s{s_idx}", "draw_id": d, "events": big + (sig if s_idx == 0 else 0)})
    pred_big = pd.DataFrame(pred_big_rows)
    assert pred_big["events"].dtype == np.int64
    rep_big = score_predictions(pred_big, obs, split="train", target_cols=["events"], policy=pol)
    assert _has_code(rep_big, FailureCode.TRAIN_FIT_FAIL)

    # 4. Claude P2 #2: non-numeric object-dtype prediction column (unstratified & stratified) -> SCHEMA_VALIDATION_ERROR
    for bad_val in ("bad", "1"):
        pred_obj = pd.DataFrame([{"period": t, "draw_id": 0, "events": bad_val} for t in range(1, 97)])
        assert _has_code(score_predictions(pred_obj, obs, split="train", target_cols=["events"], policy=pol), FailureCode.SCHEMA_VALIDATION_ERROR)
        pred_obj_s = pd.DataFrame([
            {"period": t, "stratum": s, "draw_id": 0, "events": bad_val} for t in range(1, 97) for s in ("a", "b")
        ])
        assert _has_code(score_predictions(pred_obj_s, obs, split="train", target_cols=["events"], policy=pol), FailureCode.SCHEMA_VALIDATION_ERROR)

    # 5. Codex R3/R4 P1: systematically mistimed [12, 30, 3, 3] and [8, 22, 9, 9] fail climatology CRPS skill -> FAIL
    for bad_counts in ((12, 30, 3, 3), (8, 22, 9, 9)):
        pred_bad = pd.DataFrame([
            {"period": t, "draw_id": d, "events": 1.0 if d < bad_counts[(t - 1) % 4] else 0.0}
            for t in range(1, 97)
            for d in range(48)
        ])
        assert _has_code(score_predictions(pred_bad, obs, split="train", target_cols=["events"], policy=pol), FailureCode.TRAIN_FIT_FAIL)

    # 5b. Codex R5 P1: adding 3 all-zero strata must NOT dilute stratum-conditional climatology to mask [12, 30, 3, 3]
    obs_z3 = pd.DataFrame([
        {"period": t, "stratum": s, "events": (1 if (s == "s0" and t % 4 == 1) else 0)}
        for s in ("s0", "s1", "s2", "s3")
        for t in range(1, 97)
    ])
    pred_z3 = pd.DataFrame([
        {
            "period": t,
            "stratum": s,
            "draw_id": d,
            "events": 1.0 if d < ((12, 30, 3, 3)[(t - 1) % 4] if s == "s0" else 2) else 0.0,
        }
        for s in ("s0", "s1", "s2", "s3")
        for t in range(1, 97)
        for d in range(48)
    ])
    assert _has_code(score_predictions(pred_z3, obs_z3, split="train", target_cols=["events"], policy=pol), FailureCode.TRAIN_FIT_FAIL)

    # 6. Codex R3 P2 #1: [18, 0, 0, 0] ones/48 -> only 25% non-degenerate intervals (< 50% min) -> FAIL
    col_counts = (18, 0, 0, 0)
    pred_col = pd.DataFrame([
        {"period": t, "draw_id": d, "events": 1.0 if d < col_counts[(t - 1) % 4] else 0.0}
        for t in range(1, 97)
        for d in range(48)
    ])
    assert _has_code(score_predictions(pred_col, obs, split="train", target_cols=["events"], policy=pol), FailureCode.TRAIN_FIT_FAIL)

    # 7. Codex R3 P2 #2: individually finite huge err & crps (1e308) must score cell cleanly (n_rows=1, never dropped by err+crps overflow)
    obs_huge = pd.DataFrame([{"period": 1, "events": 1e308}])
    pred_huge = pd.DataFrame([{"period": 1, "draw_id": 0, "events": 0.0}])
    rep_huge = score_predictions(pred_huge, obs_huge, split="rolling", target_cols=["events"], policy=pol)
    assert rep_huge.n_rows == 1
    assert rep_huge.pooled_wape == 1.0
    assert rep_huge.mean_crps == 1e308
