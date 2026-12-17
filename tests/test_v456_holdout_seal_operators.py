"""v4.5.6 regression tests: holdout_seal `not_in` / `!=` operators, aliases, and fail-closed validation."""
from __future__ import annotations

import csv
import datetime
import json
import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from v3 import holdout_seal as hs
from v3.holdout_seal import HoldoutSealManager, _match_rule, _normalize_seal_op, _parse_comparable


def _write_csv(path: Path, header: list[str], rows: list[list[object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(header)
        w.writerows(rows)


def _read_csv_rows(path: Path) -> tuple[list[str], list[list[str]]]:
    with path.open("r", encoding="utf-8", newline="") as fh:
        rows = list(csv.reader(fh))
    return (rows[0], rows[1:]) if rows else ([], [])


def _setup_workspace(
    tmp_path: Path,
    seal_cfg: dict,
    csv_files: dict[str, tuple[list[str], list[list[object]]]],
) -> tuple[Path, Path]:
    app = tmp_path / "app"
    state = tmp_path / "state"
    (app / "data_collected").mkdir(parents=True, exist_ok=True)
    for rel, (hdr, rows) in csv_files.items():
        _write_csv(app / "data_collected" / rel, hdr, rows)
    (app / "decision_contract.yaml").write_text(
        yaml.safe_dump({"question": "Synthetic holdout seal test", "holdout_seal": seal_cfg}, sort_keys=False),
        encoding="utf-8",
    )
    return app, state


def test_v456_normalize_and_match_rule_not_in_neq_and_aliases() -> None:
    """Verify `not_in`, `!=`, aliases, date-year parity, NaN fail-closed, and direct-call ValueError."""
    # Operator normalization & aliases
    for raw, canon in (
        ("not_in", "not_in"),
        ("NOT_IN", "not_in"),
        ("not in", "not_in"),
        ("Not   In", "not_in"),
        ("not-in", "not_in"),
        ("nin", "not_in"),
        ("!=", "!="),
        ("<>", "!="),
        ("ne", "!="),
        ("NEQ", "!="),
        (">=", ">="),
        ("ge", ">="),
        ("gte", ">="),
        (">", ">"),
        ("gt", ">"),
        ("<=", "<="),
        ("le", "<="),
        ("lte", "<="),
        ("<", "<"),
        ("lt", "<"),
        ("==", "=="),
        ("=", "=="),
        ("eq", "=="),
        ("in", "in"),
    ):
        assert _normalize_seal_op(raw) == canon, f"Failed normalizing {raw!r}"

    for bad in ("between", "regex", "contains", "", "   ", None, True, False, ["in"], {"op": "in"}):
        assert _normalize_seal_op(bad) is None

    # not_in on integer years & string splits
    assert _match_rule("2016", "not_in", [2015, 2016, 2017]) == (False, False)
    assert _match_rule("2020", "not_in", [2015, 2016, 2017]) == (True, False)
    assert _match_rule("train", "not in", ["train", "calibration"]) == (False, False)
    assert _match_rule("holdout", "not-in", ["train", "calibration"]) == (True, False)
    # Scalar target to not_in/in must NOT iterate string characters
    assert _match_rule("t", "in", "train") == (False, False)
    assert _match_rule("t", "not_in", "train") == (True, False)
    assert _match_rule("train", "not_in", "train") == (False, False)

    # ISO dates vs integer years & integer years vs ISO dates (consistent between ==/!= and in/not_in)
    assert _match_rule("2016-06-15", "not_in", [2015, 2016, 2017]) == (False, False)
    assert _match_rule("2021-06-15", "not_in", [2015, 2016, 2017]) == (True, False)
    assert _match_rule("2020", "not_in", [datetime.date(2020, 1, 1)]) == (False, False)
    assert _match_rule("2020", "not_in", [datetime.date(2020, 6, 15)]) == (True, False)
    assert _match_rule("2020-06-15", "!=", 2020) == (False, False)
    assert _match_rule("2021-06-15", "!=", 2020) == (True, False)
    assert _match_rule("2020", "!=", datetime.date(2020, 1, 1)) == (False, False)
    assert _match_rule("2020", "!=", datetime.date(2020, 6, 15)) == (True, False)

    # Empty cell handling: fail-closed stripped for != / not_in unless "" explicitly allowed
    assert _match_rule("", "not_in", ["train"]) == (True, False)
    assert _match_rule("", "not_in", ["train", ""]) == (False, False)
    assert _match_rule("", "!=", "train") == (True, False)
    assert _match_rule("", "!=", "") == (False, False)
    assert _match_rule("", "==", "") == (True, False)
    assert _parse_comparable(None) == ("empty", "")

    # != on strings, numbers, and mixed types
    assert _match_rule("train", "!=", "train") == (False, False)
    assert _match_rule("holdout", "ne", "train") == (True, False)
    assert _match_rule("2020", "<>", 2020) == (False, False)
    assert _match_rule("2021", "neq", 2020) == (True, False)
    assert _match_rule("alpha", "!=", 2020) == (True, False)

    # Non-finite float / "nan" / "inf" cells fail closed on ordered comparisons
    assert _match_rule("nan", ">=", 2020) == (False, True)
    assert _match_rule("NaN", ">=", 2020) == (False, True)
    assert _match_rule("inf", ">=", 2020) == (False, True)

    # Direct _match_rule on invalid operator raises ValueError with allowed operators listed
    with pytest.raises(ValueError, match="not_in"):
        _match_rule("2022", "between", 2020)


def test_v456_end_to_end_not_in_and_neq_seal_and_unlock(tmp_path: Path) -> None:
    """Reproduce exact upstream `not_in` / `!=` workflow: dry-run, seal, strip, and unlock restore."""
    # Case 1: op="not_in" with training years + ISO dates + string splits
    app, state = _setup_workspace(
        tmp_path / "case_not_in",
        {
            "mode": "tabular_filter",
            "rules": [
                {"glob": "annual.csv", "column": "year", "op": "not_in", "value": [2015, 2016, 2017]},
                {"glob": "monthly.csv", "column": "date", "op": "not_in", "value": [2015, 2016]},
                {"glob": "labeled.csv", "column": "split", "op": "not_in", "value": ["train", "calibration"]},
            ],
        },
        {
            "annual.csv": (
                ["year", "cases"],
                [[2015, 100], [2016, 120], [2017, 110], [2018, 140], [2019, 160]],
            ),
            "monthly.csv": (
                ["date", "cases"],
                [["2015-03-01", 10], ["2016-09-01", 12], ["2017-01-01", 15], ["2018-06-01", 20]],
            ),
            "labeled.csv": (
                ["split", "value"],
                [["train", 1], ["calibration", 2], ["holdout", 3], ["", 4]],
            ),
        },
    )
    mgr = HoldoutSealManager(app, state)
    dry = mgr.dry_run_seal_check()
    assert dry["ok"] is True, dry
    assert dry["predicted_seal_status"] == "sealed"
    assert dry["n_rows_stripped"] == 6  # 2 annual + 2 monthly + 2 labeled ("holdout" and blank)
    assert dry["unsealed_files"] == []

    led = mgr.seal_from_contract()
    assert led["seal_status"] == "sealed"
    assert led["currently_sealed"] is True
    assert led["n_rows_stripped"] == 6

    _, ann_rows = _read_csv_rows(app / "data_collected" / "annual.csv")
    assert [r[0] for r in ann_rows] == ["2015", "2016", "2017"]
    _, mon_rows = _read_csv_rows(app / "data_collected" / "monthly.csv")
    assert [r[0] for r in mon_rows] == ["2015-03-01", "2016-09-01"]
    _, lab_rows = _read_csv_rows(app / "data_collected" / "labeled.csv")
    assert [r[0] for r in lab_rows] == ["train", "calibration"]

    # Unlock restores all original rows verbatim
    ul = mgr.unlock_for_holdout()
    assert ul["seal_status"] == "unlocked"
    assert ul["currently_sealed"] is False
    _, ann_restored = _read_csv_rows(app / "data_collected" / "annual.csv")
    assert len(ann_restored) == 5
    _, lab_restored = _read_csv_rows(app / "data_collected" / "labeled.csv")
    assert len(lab_restored) == 4

    # Case 2: op="!=" strips non-train rows cleanly
    app2, state2 = _setup_workspace(
        tmp_path / "case_neq",
        {
            "mode": "tabular_filter",
            "rules": [{"glob": "obs.csv", "column": "split", "op": "!=", "value": "train"}],
        },
        {
            "obs.csv": (
                ["split", "obs"],
                [["train", 50], ["train", 55], ["holdout", 70], ["test", 80]],
            ),
        },
    )
    mgr2 = HoldoutSealManager(app2, state2)
    dry2 = mgr2.dry_run_seal_check()
    assert dry2["ok"] is True
    assert dry2["predicted_seal_status"] == "sealed"
    assert dry2["n_rows_stripped"] == 2
    led2 = mgr2.seal_from_contract()
    assert led2["seal_status"] == "sealed"
    _, rows2 = _read_csv_rows(app2 / "data_collected" / "obs.csv")
    assert rows2 == [["train", "50"], ["train", "55"]]


def test_v456_operator_aliases_trigger_residual_temporal_leak_scan(tmp_path: Path) -> None:
    """Normalized `gte` / `gt` aliases must still register temporal cutoffs for residual leak detection."""
    app, state = _setup_workspace(
        tmp_path / "alias_cutoff",
        {
            "mode": "tabular_filter",
            "rules": [{"glob": "primary.csv", "column": "year", "op": "gte", "value": 2020}],
        },
        {
            "primary.csv": (["year", "cases"], [[2018, 10], [2019, 12], [2020, 15], [2021, 18]]),
            "auxiliary_unsealed.csv": (["year", "cases"], [[2019, 5], [2020, 9]]),
        },
    )
    mgr = HoldoutSealManager(app, state)
    dry = mgr.dry_run_seal_check()
    assert dry["ok"] is False
    assert dry["predicted_seal_status"] == "partially_sealed"
    assert any("auxiliary_unsealed.csv" in w and "2020-01-01" in w for w in dry["residual_leak_warnings"])


def test_v456_invalid_operators_and_malformed_rules_fail_closed_without_crashing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Unsupported operators and malformed rule shapes must NEVER crash dry_run_seal_check or seal_from_contract."""
    base_csv = {"obs.csv": (["year", "split", "cases"], [[2018, "train", 10], [2021, "holdout", 25]])}

    # 1. Sole rule has unsupported operator -> unsealed, zero crash, actionable error with allowed ops
    app1, st1 = _setup_workspace(
        tmp_path / "bad_op_only",
        {"mode": "tabular_filter", "rules": [{"glob": "obs.csv", "column": "year", "op": "between", "value": 2020}]},
        base_csv,
    )
    mgr1 = HoldoutSealManager(app1, st1)
    dry1 = mgr1.dry_run_seal_check()
    assert dry1["ok"] is False
    assert dry1["predicted_seal_status"] == "unsealed"
    assert any("between" in u and "not_in" in u for u in dry1["unsealed_files"])
    led1 = mgr1.seal_from_contract()
    assert led1["seal_status"] == "unsealed"
    assert led1["currently_sealed"] is False

    # 2. Valid rule + unsupported rule -> partially_sealed (never "sealed"), zero crash
    app2, st2 = _setup_workspace(
        tmp_path / "mixed_bad_op",
        {
            "mode": "tabular_filter",
            "rules": [
                {"glob": "obs.csv", "column": "year", "op": ">=", "value": 2020},
                {"glob": "obs.csv", "column": "split", "op": "regex", "value": "^hold"},
            ],
        },
        base_csv,
    )
    mgr2 = HoldoutSealManager(app2, st2)
    dry2 = mgr2.dry_run_seal_check()
    assert dry2["ok"] is False
    assert dry2["predicted_seal_status"] == "partially_sealed"
    assert any("regex" in u for u in dry2["unsealed_files"])
    led2 = mgr2.seal_from_contract()
    assert led2["seal_status"] == "partially_sealed"

    # 3. Malformed rule shapes & drop_columns_matching -> all fail closed with zero exception
    malformed_cfgs = [
        {"mode": "tabular_filter", "rules": "year >= 2020"},
        {"mode": "tabular_filter", "rules": ["not_a_dict"]},
        {"mode": "tabular_filter", "rules": [{"glob": "obs.csv", "op": ">=", "value": 2020}]},
        {"mode": "tabular_filter", "rules": [{"glob": ["obs.csv"], "column": "year", "op": ">=", "value": 2020}]},
        {"mode": "tabular_filter", "rules": [{"glob": "obs.csv", "column": "year", "op": ">="}]},
        {"mode": "tabular_filter", "rules": [{"glob": "obs.csv", "column": "year", "op": ">=", "value": None}]},
        {"mode": "tabular_filter", "rules": [{"glob": "obs.csv", "column": "year", "op": ">=", "value": {"min": 2020}}]},
        {"mode": "tabular_filter", "rules": [{"glob": "obs.csv", "column": "year", "op": ">=", "value": float("nan")}]},
        {"mode": "tabular_filter", "rules": [{"glob": "obs.csv", "column": "year", "op": ">=", "value": [2020, 2021]}]},
        {"mode": "tabular_filter", "rules": [{"glob": "obs.csv", "column": "split", "op": "not_in", "value": []}]},
        {"mode": "tabular_filter", "rules": [{"glob": "obs.csv", "column": "split", "op": "not_in", "value": ["train", None]}]},
        {"mode": "tabular_filter", "rules": [{"glob": "obs.csv", "column": "split", "op": "in", "value": [{"k": "v"}]}]},
        {"mode": "tabular_filter", "drop_columns_matching": "holdout_*"},
    ]
    for idx, cfg in enumerate(malformed_cfgs):
        ap, st = _setup_workspace(tmp_path / f"malformed_{idx}", cfg, base_csv)
        mgr = HoldoutSealManager(ap, st)
        dr = mgr.dry_run_seal_check()
        assert dr["ok"] is False, f"Malformed config #{idx} unexpectedly passed: {cfg}"
        assert dr["predicted_seal_status"] in ("unsealed", "partially_sealed")
        assert dr["unsealed_files"], f"Malformed config #{idx} missing diagnostic error: {cfg}"
        ld = mgr.seal_from_contract()
        assert ld["seal_status"] in ("unsealed", "partially_sealed")

    # 4. Defense-in-depth: dry_run_seal_check catches unexpected ValueError from seal_from_contract
    def _boom(self, *args, **kwargs):
        raise ValueError("synthetic unexpected seal ValueError")

    monkeypatch.setattr(hs.HoldoutSealManager, "seal_from_contract", _boom)
    dry_err = mgr1.dry_run_seal_check()
    assert dry_err["ok"] is False
    assert dry_err["predicted_seal_status"] == "dry_run_error"
    assert any("synthetic unexpected seal ValueError" in u for u in dry_err["unsealed_files"])


def test_v456_prompt_operator_docs_and_version_sync() -> None:
    """Stage 1 & Stage 1.25 top-up prompts document supported operators and version stays synced."""
    import v3
    from v3.prompts.templates import STAGE125_TOPUP_PROMPT, STAGE1_PROMPT

    assert v3.__version__ == "4.5.6"
    plugin = json.loads((ROOT / "cowork-plugin" / ".claude-plugin" / "plugin.json").read_text(encoding="utf-8"))
    assert plugin["version"] == v3.__version__

    for prompt in (STAGE1_PROMPT, STAGE125_TOPUP_PROMPT):
        for op in ('">="', '">"', '"=="', '"!="', '"<="', '"<"', '"in"', '"not_in"'):
            assert op in prompt, f"Prompt missing holdout_seal operator {op}"
