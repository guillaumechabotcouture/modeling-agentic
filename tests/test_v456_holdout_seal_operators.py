"""v4.5.6 regression tests: holdout_seal `not_in` / `!=` operators, exact comparisons, and fail-closed enforcement."""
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
from v3.orchestrator import V3Config, V3Orchestrator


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
    seal_cfg: object,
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


def test_v456_normalize_and_match_rule_not_in_neq_exact_decimal_and_bools() -> None:
    """Verify `not_in`, `!=`, aliases, exact Decimal equality, booleans, dates (1900..2150), and NaN/empty fail-closed."""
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

    # Exact numeric precision (no IEEE-754 float collapse, no underflow, no overflow, preserve leading-zero IDs)
    assert _match_rule("9007199254740993", "not_in", ["9007199254740992"]) == (True, False)
    assert _match_rule("9007199254740993", "!=", "9007199254740992") == (True, False)
    assert _match_rule("2020.0", "==", 2020) == (True, False)
    assert _match_rule("2020.0", "not_in", [2020]) == (False, False)
    assert _match_rule("001", "not_in", ["1"]) == (True, False)
    assert _match_rule("001", "==", "1") == (False, True)  # Fail-closed ambiguity (Claude review)
    assert _match_rule("01", "==", 1) == (False, True)
    assert _match_rule("1", "==", "01") == (False, True)
    assert _match_rule("01", "in", [1, 2, 10]) == (False, True)
    assert _match_rule("01", "in", [5, 6]) == (False, False)
    assert _match_rule("001", "==", "001") == (True, False)
    assert _match_rule("1_", "!=", 1) == (True, False)  # Reject PEP-515 underscore numerics
    assert _match_rule("_1", "!=", 1) == (True, False)
    assert _match_rule("1e-400", "==", 0) == (False, False)
    assert _match_rule("1e-400", "!=", 0) == (True, False)
    huge_int = int("9" * 311)
    assert _match_rule("9" * 311, "==", huge_int) == (True, False)
    assert _match_rule("1", ">=", huge_int) == (False, False)

    # Booleans: YAML true/false match CSV "true"/"True"/"FALSE" without matching "1"/"0"
    assert _match_rule("true", "==", True) == (True, False)
    assert _match_rule("True", "==", True) == (True, False)
    assert _match_rule("true", "!=", True) == (False, False)
    assert _match_rule("false", "!=", True) == (True, False)
    assert _match_rule("true", "not_in", [True]) == (False, False)
    assert _match_rule("1", "==", True) == (False, False)

    # ISO dates vs integer years across 1900..2150 (including 2100-01-01)
    assert _match_rule("2016-06-15", "not_in", [2015, 2016, 2017]) == (False, False)
    assert _match_rule("2021-06-15", "not_in", [2015, 2016, 2017]) == (True, False)
    assert _match_rule("2100-01-01", "==", 2100) == (True, False)
    assert _match_rule("2100-01-01", "not_in", [2100]) == (False, False)
    assert _match_rule("2020", "not_in", [datetime.date(2020, 1, 1)]) == (False, False)
    assert _match_rule("2020", "not_in", [datetime.date(2020, 6, 15)]) == (True, False)
    assert _match_rule("2020-06-15", "!=", 2020) == (False, False)
    assert _match_rule("2021-06-15", "!=", 2020) == (True, False)
    assert _match_rule("2020", "!=", datetime.date(2020, 1, 1)) == (False, False)
    assert _match_rule("2020", "!=", datetime.date(2020, 6, 15)) == (True, False)

    # Empty cell handling: stripped for != / not_in unless "" allowed; parse_failed=True on ordered ops
    assert _match_rule("", "not_in", ["train"]) == (True, False)
    assert _match_rule("", "not_in", ["train", ""]) == (False, False)
    assert _match_rule("", "!=", "train") == (True, False)
    assert _match_rule("", "!=", "") == (False, False)
    assert _match_rule("", "==", "") == (True, False)
    assert _match_rule("", ">=", 2020) == (False, True)
    assert _parse_comparable(None) == ("empty", "")

    # Non-finite float / "nan" / "inf" cells fail closed on ordered AND never compare lexicographically
    assert _match_rule("nan", ">=", 2020) == (False, True)
    assert _match_rule("NaN", ">=", 2020) == (False, True)
    assert _match_rule("inf", ">=", 2020) == (False, True)
    assert _match_rule("nan", ">=", "inf") == (False, True)
    assert _match_rule("inf", "<=", "nan") == (False, True)

    # Direct _match_rule on invalid operator raises ValueError with allowed operators listed
    with pytest.raises(ValueError, match="not_in"):
        _match_rule("2022", "between", 2020)


def test_v456_end_to_end_not_in_and_neq_seal_and_unlock(tmp_path: Path) -> None:
    """Reproduce exact upstream `not_in` / `!=` workflow: dry-run, seal, strip, and unlock restore."""
    app, state = _setup_workspace(
        tmp_path / "case_not_in",
        {
            "mode": "tabular_filter",
            "rules": [
                {"glob": "annual.csv", "column": "year", "op": "not_in", "value": [2015, 2016, 2017]},
                {"glob": "monthly.csv", "column": "date", "op": "not_in", "value": [2015, 2016, 2017]},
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
    assert dry["n_rows_stripped"] == 5  # 2 annual + 1 monthly + 2 labeled ("holdout" and blank)
    assert dry["unsealed_files"] == []

    led = mgr.seal_from_contract()
    assert led["seal_status"] == "sealed"
    assert led["currently_sealed"] is True
    assert led["n_rows_stripped"] == 5

    _, ann_rows = _read_csv_rows(app / "data_collected" / "annual.csv")
    assert [r[0] for r in ann_rows] == ["2015", "2016", "2017"]
    _, mon_rows = _read_csv_rows(app / "data_collected" / "monthly.csv")
    assert [r[0] for r in mon_rows] == ["2015-03-01", "2016-09-01", "2017-01-01"]
    _, lab_rows = _read_csv_rows(app / "data_collected" / "labeled.csv")
    assert [r[0] for r in lab_rows] == ["train", "calibration"]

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


def test_v456_csv_edge_cases_short_rows_bom_multiline_drop_whitespace_and_cutoffs(tmp_path: Path) -> None:
    """Short CSV rows, UTF-8 BOM, multiline fields, leading-space column drops, and negative-op leak scans."""
    # 1. Short CSV row ("999" missing trailing split column) MUST be stripped by `not_in ["train"]`
    app1 = tmp_path / "short_row" / "app"
    st1 = tmp_path / "short_row" / "state"
    (app1 / "data_collected").mkdir(parents=True)
    (app1 / "data_collected" / "obs.csv").write_text("value,split\n11,train\n999\n555,holdout\n", encoding="utf-8")
    (app1 / "decision_contract.yaml").write_text(
        yaml.safe_dump({"holdout_seal": {"mode": "tabular_filter", "rules": [{"glob": "obs.csv", "column": "split", "op": "not_in", "value": ["train"]}]}}),
        encoding="utf-8",
    )
    led1 = HoldoutSealManager(app1, st1).seal_from_contract()
    assert led1["seal_status"] == "sealed"
    _, rows1 = _read_csv_rows(app1 / "data_collected" / "obs.csv")
    assert rows1 == [["11", "train"]]

    # 2. UTF-8 BOM header & multiline quoted CSV field ("tr\nain")
    app2 = tmp_path / "bom_multiline" / "app"
    st2 = tmp_path / "bom_multiline" / "state"
    (app2 / "data_collected").mkdir(parents=True)
    (app2 / "data_collected" / "bom.csv").write_bytes(b"\xef\xbb\xbfsplit,val\ntrain,1\n\"tr\nain\",999\nholdout,2\n")
    (app2 / "decision_contract.yaml").write_text(
        yaml.safe_dump({"holdout_seal": {"mode": "tabular_filter", "rules": [{"glob": "*.csv", "column": "split", "op": "not_in", "value": ["train"]}]}}),
        encoding="utf-8",
    )
    led2 = HoldoutSealManager(app2, st2).seal_from_contract()
    assert led2["seal_status"] == "sealed"
    _, rows2 = _read_csv_rows(app2 / "data_collected" / "bom.csv")
    assert rows2 == [["train", "1"]]

    # 3. Leading-space drop_columns_matching preserves exact pattern (" target" drops " target", keeps "target")
    app3, st3 = _setup_workspace(
        tmp_path / "drop_ws",
        {
            "mode": "tabular_filter",
            "rules": [{"glob": "obs.csv", "column": "split", "op": "==", "value": "holdout"}],
            "drop_columns_matching": [" target"],
        },
        {"obs.csv": (["split", " target", "target"], [["train", 999, 1], ["holdout", 888, 2]])},
    )
    led3 = HoldoutSealManager(app3, st3).seal_from_contract()
    assert led3["seal_status"] == "sealed"
    hdr3, rows3 = _read_csv_rows(app3 / "data_collected" / "obs.csv")
    assert hdr3 == ["split", "target"] and rows3 == [["train", "1"]]

    # 4. Operator aliases (`gte`) AND negative temporal ops (`not_in`, `!=`, `[2019, ""]`, noncontiguous `[2018, 2020]`)
    #    all trigger residual leak scanning — including uppercase `.CSV` — without false-flagging `2019` vs `2019-01-01`
    for label, rule, aux_name, aux_rows in (
        ("gte", {"glob": "primary.csv", "column": "year", "op": "gte", "value": 2020}, "auxiliary_unsealed.csv", [[2019, 5], [2020, 9]]),
        ("not_in", {"glob": "primary.csv", "column": "year", "op": "not_in", "value": [2018, 2019]}, "AUXILIARY.CSV", [[2019, 5], [2020, 9]]),
        ("not_in_empty", {"glob": "primary.csv", "column": "year", "op": "not_in", "value": [2019, ""]}, "aux.csv", [[2019, 5], [2020, 9]]),
        ("not_in_gap", {"glob": "primary.csv", "column": "year", "op": "not_in", "value": [2018, 2020]}, "aux.csv", [[2018, 5], [2019, 9]]),
        ("neq", {"glob": "primary.csv", "column": "year", "op": "!=", "value": 2019}, "aux.csv", [[2019, 5], [2020, 9]]),
    ):
        ap, st = _setup_workspace(
            tmp_path / f"leak_{label}",
            {"mode": "tabular_filter", "rules": [rule]},
            {
                "primary.csv": (["year", "cases"], [[2018, 10], [2019, 12], [2020, 15], [2021, 18]]),
                aux_name: (["year", "cases"], aux_rows),
            },
        )
        dr = HoldoutSealManager(ap, st).dry_run_seal_check()
        assert dr["ok"] is False, f"{label} missed auxiliary leak: {dr}"
        assert dr["predicted_seal_status"] == "partially_sealed"
        assert any(aux_name in w for w in dr["residual_leak_warnings"]), (label, dr)

    # Allowed `2019` against `date not_in ["2019-01-01"]` must NOT trigger a false residual leak warning
    ap_no_fp, st_no_fp = _setup_workspace(
        tmp_path / "no_fp_2019",
        {"mode": "tabular_filter", "rules": [{"glob": "obs.csv", "column": "year", "op": "not_in", "value": ["2019-01-01"]}]},
        {"obs.csv": (["year", "cases"], [[2019, 10], [2020, 99]])},
    )
    dr_no_fp = HoldoutSealManager(ap_no_fp, st_no_fp).dry_run_seal_check()
    assert dr_no_fp["ok"] is True and dr_no_fp["residual_leak_warnings"] == [], dr_no_fp

    # Metadata column `publication_year` must NOT cause a filtered primary CSV to be quarantined
    ap_pub, st_pub = _setup_workspace(
        tmp_path / "pub_year_meta",
        {"mode": "tabular_filter", "rules": [{"glob": "obs.csv", "column": "obs_year", "op": ">=", "value": 2020}]},
        {"obs.csv": (["obs_year", "publication_year", "v"], [[2019, 2021, 10], [2020, 2021, 99]])},
    )
    ld_pub = HoldoutSealManager(ap_pub, st_pub).seal_from_contract()
    assert ld_pub["seal_status"] == "sealed" and (ap_pub / "data_collected" / "obs.csv").is_file()

    # 5. Zero-padded CSV cells against numeric `in` rule fail closed (strip ambiguous rows & mark partially_sealed)
    ap_zp, st_zp = _setup_workspace(
        tmp_path / "zero_pad_in",
        {"mode": "tabular_filter", "rules": [{"glob": "codes.csv", "column": "code", "op": "in", "value": [1, 2, 10]}]},
        {"codes.csv": (["code", "val"], [["01", 91], ["02", 92], ["10", 93], ["11", 11]])},
    )
    dr_zp = HoldoutSealManager(ap_zp, st_zp).dry_run_seal_check()
    assert dr_zp["ok"] is False and dr_zp["predicted_seal_status"] == "partially_sealed", dr_zp
    ld_zp = HoldoutSealManager(ap_zp, st_zp).seal_from_contract()
    assert ld_zp["seal_status"] == "partially_sealed"
    _, zp_rows = _read_csv_rows(ap_zp / "data_collected" / "codes.csv")
    assert zp_rows == [["11", "11"]]  # 01, 02, 10 ALL stripped fail-closed!

    # 6. Strict CSV quoting & missing explicit rule column quarantine target CSV fail-closed
    ap_q = tmp_path / "bad_quote" / "app"
    st_q = tmp_path / "bad_quote" / "state"
    (ap_q / "data_collected").mkdir(parents=True)
    (ap_q / "data_collected" / "obs.csv").write_text('split,val\n"train,1\nholdout,999\n', encoding="utf-8")
    (ap_q / "data_collected" / "ok.csv").write_text("year,val\n2019,1\n2020,2\n", encoding="utf-8")
    (ap_q / "decision_contract.yaml").write_text(
        yaml.safe_dump({
            "holdout_seal": {
                "mode": "tabular_filter",
                "rules": [
                    {"glob": "obs.csv", "column": "split", "op": "not_in", "value": ["train"]},
                    {"glob": "ok.csv", "column": "year", "op": ">=", "value": 2020},
                ],
            }
        }),
        encoding="utf-8",
    )
    ld_q = HoldoutSealManager(ap_q, st_q).seal_from_contract()
    assert ld_q["seal_status"] == "partially_sealed"
    assert not (ap_q / "data_collected" / "obs.csv").exists()

    ap_mc, st_mc = _setup_workspace(
        tmp_path / "missing_col",
        {
            "mode": "tabular_filter",
            "rules": [
                {"glob": "obs.csv", "column": "split_typo", "op": "not_in", "value": ["train"]},
                {"glob": "ok.csv", "column": "year", "op": ">=", "value": 2020},
            ],
        },
        {
            "obs.csv": (["split", "val"], [["train", 1], ["holdout", 999]]),
            "ok.csv": (["year", "val"], [[2019, 1], [2020, 2]]),
        },
    )
    ld_mc = HoldoutSealManager(ap_mc, st_mc).seal_from_contract()
    assert ld_mc["seal_status"] == "partially_sealed"
    assert not (ap_mc / "data_collected" / "obs.csv").exists()

    # 7. Exact YAML numeric/octal token preservation (`1.0e-400`, `1e-99999999999999999999`, `9007199254740993.0`, `010`, `1_`, `1.0_`)
    for lbl, y_val, keep_val, drop_val in (
        ("underflow", "[1.0e-400]", "1.0e-400", "0"),
        ("huge_exp", "[1e-99999999999999999999]", "1e-99999999999999999999", "0"),
        ("high_prec", "[9007199254740993.0]", "9007199254740993", "9007199254740992"),
        ("octal_id", "[010]", "010", "8"),
        ("trailing_us_int", "[1_]", "1_", "1"),
        ("trailing_us_float", "[1.0_]", "1.0_", "1"),
    ):
        ap_y = tmp_path / f"yaml_exact_{lbl}" / "app"
        st_y = tmp_path / f"yaml_exact_{lbl}" / "state"
        (ap_y / "data_collected").mkdir(parents=True)
        _write_csv(ap_y / "data_collected" / "ids.csv", ["id", "val"], [[keep_val, 1], [drop_val, 999]])
        (ap_y / "decision_contract.yaml").write_text(
            f"question: T\nholdout_seal:\n  mode: tabular_filter\n  rules:\n    - glob: ids.csv\n      column: id\n      op: not_in\n      value: {y_val}\n",
            encoding="utf-8",
        )
        ld_y = HoldoutSealManager(ap_y, st_y).seal_from_contract()
        assert ld_y["seal_status"] == "sealed", (lbl, ld_y)
        _, y_rows = _read_csv_rows(ap_y / "data_collected" / "ids.csv")
        assert y_rows == [[keep_val, "1"]], (lbl, y_rows)

    # 8. Wide CSV row overflow & leading blank header line quarantine malformed CSV fail-closed
    ap_wide = tmp_path / "wide_row" / "app"
    st_wide = tmp_path / "wide_row" / "state"
    (ap_wide / "data_collected").mkdir(parents=True)
    (ap_wide / "data_collected" / "obs.csv").write_text("id,target\n1,10\n2,extra,999\n", encoding="utf-8")
    (ap_wide / "decision_contract.yaml").write_text(
        yaml.safe_dump({"holdout_seal": {"mode": "tabular_filter", "drop_columns_matching": ["target"]}}),
        encoding="utf-8",
    )
    ld_wide = HoldoutSealManager(ap_wide, st_wide).seal_from_contract()
    assert ld_wide["seal_status"] == "partially_sealed" and not (ap_wide / "data_collected" / "obs.csv").exists()

    ap_blank = tmp_path / "leading_blank" / "app"
    st_blank = tmp_path / "leading_blank" / "state"
    (ap_blank / "data_collected").mkdir(parents=True)
    (ap_blank / "data_collected" / "good.csv").write_text("split,val\ntrain,1\nholdout,2\n", encoding="utf-8")
    (ap_blank / "data_collected" / "bad.csv").write_text("\nsplit,val\ntrain,1\nholdout,999\n", encoding="utf-8")
    (ap_blank / "decision_contract.yaml").write_text(
        yaml.safe_dump({"holdout_seal": {"mode": "tabular_filter", "rules": [{"glob": "*.csv", "column": "split", "op": "not_in", "value": ["train"]}]}}),
        encoding="utf-8",
    )
    ld_blank = HoldoutSealManager(ap_blank, st_blank).seal_from_contract()
    assert ld_blank["seal_status"] == "partially_sealed" and not (ap_blank / "data_collected" / "bad.csv").exists()

    # 9. Date `not_in` interior gaps, intra-year date gaps, `[2019, "NA"]`, `["02019"]`, malformed aux CSVs,
    #    zero-padded auxiliary year `02020`, mixed `[2018, "2019-01-01", 2020]`, exempt_files/withhold_files whitespace,
    #    and YAML merge keys (`<<: *defaults`)
    for lbl, rule, aux_raw in (
        ("date_gap", {"glob": "primary.csv", "column": "date", "op": "not_in", "value": ["2018-01-01", "2020-01-01"]}, "year,v\n2018,1\n2019,999\n"),
        ("intra_yr_date_gap", {"glob": "primary.csv", "column": "date", "op": "not_in", "value": ["2020-01-01", "2020-03-01"]}, "date,v\n2020-01-01,1\n2020-02-01,999\n"),
        ("mixed_yr_date_gap", {"glob": "primary.csv", "column": "date", "op": "not_in", "value": [2019, "2020-03-01"]}, "date,v\n2019-06-01,1\n2020-02-01,999\n"),
        ("mixed_yr_num_gap", {"glob": "primary.csv", "column": "date", "op": "not_in", "value": [2019, "2020-03-01"]}, "year,v\n2019,1\n2020,999\n"),
        ("na_sentinel", {"glob": "primary.csv", "column": "year", "op": "not_in", "value": [2019, "NA"]}, "year,v\n2019,1\n2020,999\n"),
        ("zpad_target", {"glob": "primary.csv", "column": "year", "op": "not_in", "value": ["02019"]}, "year,v\n02019,1\n02020,999\n"),
        ("zpad_aux", {"glob": "primary.csv", "column": "year", "op": ">=", "value": 2020}, "year,v\n2019,1\n02020,999\n"),
        ("midyear_annual_aux", {"glob": "primary.csv", "column": "date", "op": ">=", "value": "2020-03-01"}, "year,v\n2019,1\n2020,999\n"),
        ("aux_blank_hdr", {"glob": "primary.csv", "column": "year", "op": ">=", "value": 2020}, "\nyear,v\n2019,1\n2020,999\n"),
        ("aux_wide_row", {"glob": "primary.csv", "column": "year", "op": ">=", "value": 2020}, "year,v\n2019,1\n2020,extra,999\n"),
    ):
        ap_t = tmp_path / f"res_scan_{lbl}" / "app"
        st_t = tmp_path / f"res_scan_{lbl}" / "state"
        (ap_t / "data_collected").mkdir(parents=True)
        _write_csv(
            ap_t / "data_collected" / "primary.csv",
            ["year", "date", "v"],
            [["02019", "2018-01-01", 1], ["2019", "2020-01-01", 2], ["2020", "2020-02-01", 3], ["2021", "2020-03-01", 4]],
        )
        (ap_t / "data_collected" / "aux.csv").write_text(aux_raw, encoding="utf-8")
        (ap_t / "decision_contract.yaml").write_text(
            yaml.safe_dump({"holdout_seal": {"mode": "tabular_filter", "rules": [rule]}}),
            encoding="utf-8",
        )
        dr_t = HoldoutSealManager(ap_t, st_t).dry_run_seal_check()
        assert dr_t["ok"] is False and any("aux.csv" in w for w in dr_t["residual_leak_warnings"]), (lbl, dr_t)
        ld_t = HoldoutSealManager(ap_t, st_t).seal_from_contract()
        assert ld_t["seal_status"] == "partially_sealed" and not (ap_t / "data_collected" / "aux.csv").exists(), (lbl, ld_t)

    # UTF-16 (with and without BOM -> NUL bytes) auxiliary CSV MUST be flagged & quarantined
    for enc_lbl, raw_u16 in (
        ("utf16_bom", "year,v\n2020,999\n".encode("utf-16")),
        ("utf16le_nobom", "year,v\n2020,999\n".encode("utf-16-le")),
    ):
        ap_u16 = tmp_path / f"aux_{enc_lbl}" / "app"
        st_u16 = tmp_path / f"aux_{enc_lbl}" / "state"
        (ap_u16 / "data_collected").mkdir(parents=True)
        _write_csv(ap_u16 / "data_collected" / "primary.csv", ["year", "v"], [[2019, 1], [2020, 2]])
        (ap_u16 / "data_collected" / "aux.csv").write_bytes(raw_u16)
        (ap_u16 / "decision_contract.yaml").write_text(
            yaml.safe_dump({"holdout_seal": {"mode": "tabular_filter", "rules": [{"glob": "primary.csv", "column": "year", "op": ">=", "value": 2020}]}}),
            encoding="utf-8",
        )
        dr_u16 = HoldoutSealManager(ap_u16, st_u16).dry_run_seal_check()
        assert dr_u16["ok"] is False and any("aux.csv" in w for w in dr_u16["residual_leak_warnings"]), (enc_lbl, dr_u16)
        ld_u16 = HoldoutSealManager(ap_u16, st_u16).seal_from_contract()
        assert ld_u16["seal_status"] == "partially_sealed" and not (ap_u16 / "data_collected" / "aux.csv").exists()

    # Leading-whitespace exempt_files entry `" aux.csv"` must NOT exempt `aux.csv`
    ap_exsp = tmp_path / "exempt_ws" / "app"
    st_exsp = tmp_path / "exempt_ws" / "state"
    (ap_exsp / "data_collected").mkdir(parents=True)
    _write_csv(ap_exsp / "data_collected" / "obs.csv", ["year", "v"], [[2019, 1], [2020, 2]])
    _write_csv(ap_exsp / "data_collected" / "aux.csv", ["year", "v"], [[2019, 1], [2020, 999]])
    _write_csv(ap_exsp / "data_collected" / " aux.csv", ["year", "v"], [[2019, 1]])
    (ap_exsp / "decision_contract.yaml").write_text(
        yaml.safe_dump({"holdout_seal": {"mode": "tabular_filter", "rules": [{"glob": "obs.csv", "column": "year", "op": ">=", "value": 2020}], "exempt_files": [" aux.csv"]}}),
        encoding="utf-8",
    )
    dr_exsp = HoldoutSealManager(ap_exsp, st_exsp).dry_run_seal_check()
    assert dr_exsp["ok"] is False and any("aux.csv" in w for w in dr_exsp["residual_leak_warnings"]), dr_exsp

    ap_mix, st_mix = _setup_workspace(
        tmp_path / "mixed_temporal",
        {"mode": "tabular_filter", "rules": [{"glob": "obs.csv", "column": "year", "op": "not_in", "value": [2018, "2019-01-01", 2020]}]},
        {"obs.csv": (["year", "v"], [[2018, 1], [2019, 2], [2020, 3], [2021, 99]])},
    )
    dr_mix = HoldoutSealManager(ap_mix, st_mix).dry_run_seal_check()
    assert dr_mix["ok"] is True and dr_mix["residual_leak_warnings"] == [], dr_mix

    ap_wsp = tmp_path / "withhold_ws" / "app"
    st_wsp = tmp_path / "withhold_ws" / "state"
    (ap_wsp / "data_collected").mkdir(parents=True)
    _write_csv(ap_wsp / "data_collected" / " obs.csv", ["v"], [[999]])
    _write_csv(ap_wsp / "data_collected" / "obs.csv", ["v"], [[1]])
    (ap_wsp / "decision_contract.yaml").write_text(
        yaml.safe_dump({"holdout_seal": {"mode": "tabular_filter", "withhold_files": [" obs.csv"]}}),
        encoding="utf-8",
    )
    ld_wsp = HoldoutSealManager(ap_wsp, st_wsp).seal_from_contract()
    assert ld_wsp["seal_status"] == "sealed"
    assert not (ap_wsp / "data_collected" / " obs.csv").exists()
    assert (ap_wsp / "data_collected" / "obs.csv").exists()

    ap_mrg = tmp_path / "yaml_merge" / "app"
    st_mrg = tmp_path / "yaml_merge" / "state"
    (ap_mrg / "data_collected").mkdir(parents=True)
    _write_csv(ap_mrg / "data_collected" / "obs.csv", ["year", "v"], [[2019, 1], [2020, 99]])
    (ap_mrg / "decision_contract.yaml").write_text(
        "defaults: &def\n  op: '>='\n  value: 2020\nshared: &sh\n  <<: *def\n  value: 2020\nmeta:\n  - *sh\nquestion: T\nholdout_seal:\n  mode: tabular_filter\n  rules:\n    - <<: *sh\n      glob: obs.csv\n      column: year\n",
        encoding="utf-8",
    )
    ld_mrg = HoldoutSealManager(ap_mrg, st_mrg).seal_from_contract()
    assert ld_mrg["seal_status"] == "sealed"
    _, mrg_rows = _read_csv_rows(ap_mrg / "data_collected" / "obs.csv")
    assert mrg_rows == [["2019", "1"]]

    # Unrelated duplicate key in a contract WITHOUT `holdout_seal` must NOT quarantine unconfigured data
    ap_unrel = tmp_path / "unrel_dup" / "app"
    st_unrel = tmp_path / "unrel_dup" / "state"
    (ap_unrel / "data_collected").mkdir(parents=True)
    _write_csv(ap_unrel / "data_collected" / "obs.csv", ["year", "v"], [[2019, 1]])
    (ap_unrel / "decision_contract.yaml").write_text("question: T\nnotes: a\nnotes: b\n", encoding="utf-8")
    m_unrel = HoldoutSealManager(ap_unrel, st_unrel)
    dr_unrel = m_unrel.dry_run_seal_check()
    assert dr_unrel["ok"] is True and dr_unrel["predicted_seal_status"] == "not_configured", dr_unrel
    ld_unrel = m_unrel.seal_from_contract()
    assert ld_unrel["seal_status"] == "not_configured" and (ap_unrel / "data_collected" / "obs.csv").is_file()


def test_v456_invalid_yaml_malformed_merge_and_fail_closed_quarantine(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Invalid operators, malformed merges, cyclic/non-JSON YAML, and parse errors NEVER crash AND NEVER expose data."""
    base_csv = {"obs.csv": (["year", "split", "cases"], [[2018, "train", 10], [2021, "holdout", 999]])}

    # 1. Invalid operator quarantines target file fail-closed & fails dry_run without crashing
    app1, st1 = _setup_workspace(
        tmp_path / "bad_op_only",
        {"mode": "tabular_filter", "rules": [{"glob": "obs.csv", "column": "year", "op": "between", "value": 2020}]},
        base_csv,
    )
    mgr1 = HoldoutSealManager(app1, st1)
    dry1 = mgr1.dry_run_seal_check()
    assert dry1["ok"] is False
    assert dry1["predicted_seal_status"] in ("unsealed", "partially_sealed")
    assert any("between" in u and "not_in" in u for u in dry1["unsealed_files"])
    led1 = mgr1.seal_from_contract()
    assert led1["seal_status"] == "partially_sealed"
    assert not (app1 / "data_collected" / "obs.csv").exists()  # Fail-closed quarantined; holdout 999 NOT exposed!

    # 2. Pre-access seal + malformed Stage-1 non-list rules/withhold/drop -> NEVER silently discarded!
    for idx, bad_s1 in enumerate((
        {"rules": {"glob": "new_obs.csv", "column": "split", "op": "!=", "value": "train"}},
        {"withhold_files": "new_obs.csv"},
        {"drop_columns_matching": "cases"},
        {"exempt_files": ["pre.csv"]},  # Dry-run and actual MUST match on pre-access exempt attempt
    )):
        ap, st = _setup_workspace(
            tmp_path / f"pre_merge_{idx}",
            {"mode": "tabular_filter", "rules": [{"glob": "pre.csv", "column": "year", "op": ">=", "value": 2020}]},
            {"pre.csv": (["year", "cases"], [[2019, 1], [2021, 9]])},
        )
        m = HoldoutSealManager(ap, st)
        pre_led = m.seal_from_contract(
            before_agent_access=True,
            seal_cfg_override={"mode": "tabular_filter", "rules": [{"glob": "pre.csv", "column": "year", "op": ">=", "value": 2020}]},
        )
        assert pre_led["seal_status"] == "sealed"
        _write_csv(ap / "data_collected" / "new_obs.csv", ["split", "cases"], [["train", 1], ["holdout", 999]])
        (ap / "decision_contract.yaml").write_text(
            yaml.safe_dump({"question": "T", "holdout_seal": {"mode": "tabular_filter", **bad_s1}}),
            encoding="utf-8",
        )
        dr = m.dry_run_seal_check()
        ld = m.seal_from_contract(before_agent_access=False)
        assert dr["ok"] is False and dr["predicted_seal_status"] == "partially_sealed", (idx, dr)
        assert ld["seal_status"] == "partially_sealed", (idx, ld)
        if idx < 3:
            assert not (ap / "data_collected" / "new_obs.csv").exists()  # Quarantined fail-closed!

    # 3. Unquoted YAML `op: !=`, duplicate YAML keys, cyclic YAML alias, !!set, !!binary, explicit nulls,
    #    and contradictory `mode: literature_only` + `withhold_files` -> NEVER crash or expose data
    raw_yamls = [
        "question: T\nholdout_seal:\n  mode: tabular_filter\n  rules:\n    - {glob: obs.csv, column: split, op: !=, value: train}\n",
        "question: T\nholdout_seal:\n  mode: tabular_filter\n  rules:\n    - glob: obs.csv\n      column: split\n      op: '=='\n      op: '!='\n      value: train\n",
        "question: T\nholdout_seal: &root\n  mode: tabular_filter\n  rules:\n    - glob: obs.csv\n      column: split\n      op: not_in\n      value: *root\n",
        "question: T\nholdout_seal:\n  mode: tabular_filter\n  rules:\n    - glob: obs.csv\n      column: split\n      op: not_in\n      value: !!set {train: null}\n",
        "question: T\nholdout_seal:\n  mode: tabular_filter\n  rules:\n    - glob: obs.csv\n      column: split\n      op: not_in\n      value: !!binary dHJhaW4=\n",
        "question: T\nholdout_seal: null\n",
        "question: T\nholdout_seal:\n  mode: tabular_filter\n  withhold_files: null\n  rules:\n    - {glob: obs.csv, column: split, op: '!=', value: train}\n",
        "question: T\nholdout_seal:\n  mode: literature_only\n  withhold_files:\n    - obs.csv\n",
        "question: T\nholdout_seal:\n  mode: literature_only\n  exempt_files: null\n",
        "question: T\nholdout_seal:\n  mode: tabular_filter\n  rules:\n    - <<: {op: '!=', op: '==', value: train}\n      glob: obs.csv\n      column: split\n",
        "question: T\nholdout_seal:\n  mode: tabular_filter\n  rules:\n    - <<: {op: '!=', value: train}\n      <<: {op: '=='}\n      glob: obs.csv\n      column: split\n",
    ]
    for idx, ytxt in enumerate(raw_yamls):
        ap = tmp_path / f"raw_yaml_{idx}" / "app"
        st = tmp_path / f"raw_yaml_{idx}" / "state"
        (ap / "data_collected").mkdir(parents=True)
        _write_csv(ap / "data_collected" / "obs.csv", ["year", "split", "cases"], [[2018, "train", 10], [2021, "holdout", 999]])
        (ap / "decision_contract.yaml").write_text(ytxt, encoding="utf-8")
        m = HoldoutSealManager(ap, st)
        dr = m.dry_run_seal_check()
        assert dr["ok"] is False and dr["predicted_seal_status"] not in ("sealed", "literature_only"), (idx, dr)
        ld = m.seal_from_contract()
        assert ld["seal_status"] in ("unsealed", "partially_sealed"), (idx, ld)
        assert not (ap / "data_collected" / "obs.csv").exists(), (idx, ld)

    # Empty seal_cfg_override={} must NOT suppress a valid decision_contract.yaml seal
    ap_ov, st_ov = _setup_workspace(
        tmp_path / "empty_override",
        {"mode": "tabular_filter", "withhold_files": ["obs.csv"]},
        base_csv,
    )
    ld_ov = HoldoutSealManager(ap_ov, st_ov).seal_from_contract(seal_cfg_override={})
    assert ld_ov["seal_status"] == "sealed" and not (ap_ov / "data_collected" / "obs.csv").exists()

    # Broken rule glob preserves leading whitespace (quarantines " obs.csv", NOT "obs.csv")
    ap_sp = tmp_path / "broken_ws_glob" / "app"
    st_sp = tmp_path / "broken_ws_glob" / "state"
    (ap_sp / "data_collected").mkdir(parents=True)
    _write_csv(ap_sp / "data_collected" / " obs.csv", ["split", "v"], [["holdout", 999]])
    _write_csv(ap_sp / "data_collected" / "obs.csv", ["year", "v"], [[2019, 1], [2020, 2]])
    (ap_sp / "decision_contract.yaml").write_text(
        yaml.safe_dump({
            "holdout_seal": {
                "mode": "tabular_filter",
                "rules": [
                    {"glob": " obs.csv", "column": "split", "op": "between", "value": "holdout"},
                    {"glob": "obs.csv", "column": "year", "op": ">=", "value": 2020},
                ],
            }
        }),
        encoding="utf-8",
    )
    ld_sp = HoldoutSealManager(ap_sp, st_sp).seal_from_contract()
    assert ld_sp["seal_status"] == "partially_sealed"
    assert not (ap_sp / "data_collected" / " obs.csv").exists()
    assert (ap_sp / "data_collected" / "obs.csv").exists()

    # 4. Malformed rule shapes & silent-default traps (`operator:`, `glob: null`, quoted `"nan"`, etc.)
    malformed_cfgs = [
        {"mode": "tabular_filter", "rules": "year >= 2020"},
        {"mode": "tabular_filter", "rules": ["not_a_dict"]},
        {"mode": "tabular_filter", "rules": [{"glob": "obs.csv", "op": ">=", "value": 2020}]},
        {"mode": "tabular_filter", "rules": [{"glob": None, "column": "year", "op": ">=", "value": 2020}]},
        {"mode": "tabular_filter", "rules": [{"glob": "obs.csv", "column": "split", "operator": "!=", "value": "train"}]},
        {"mode": "tabular_filter", "rules": [{"glob": "obs.csv", "column": "year", "op": ">="}]},
        {"mode": "tabular_filter", "rules": [{"glob": "obs.csv", "column": "year", "op": ">=", "value": None}]},
        {"mode": "tabular_filter", "rules": [{"glob": "obs.csv", "column": "year", "op": ">=", "value": "nan"}]},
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
        assert not (ap / "data_collected" / "obs.csv").exists()

    # 5. Oversized CSV field (`csv.Error`) handled cleanly without unhandled exception
    ap_big = tmp_path / "csv_err" / "app"
    st_big = tmp_path / "csv_err" / "state"
    (ap_big / "data_collected").mkdir(parents=True)
    (ap_big / "data_collected" / "obs.csv").write_text("split,blob\ntrain," + ("x" * 200000) + "\n", encoding="utf-8")
    (ap_big / "decision_contract.yaml").write_text(
        yaml.safe_dump({"holdout_seal": {"mode": "tabular_filter", "rules": [{"glob": "obs.csv", "column": "split", "op": "not_in", "value": ["train"]}]}}),
        encoding="utf-8",
    )
    dr_big = HoldoutSealManager(ap_big, st_big).dry_run_seal_check()
    assert dr_big["ok"] is False and dr_big["predicted_seal_status"] in ("unsealed", "partially_sealed")

    # 6. Defense-in-depth: dry_run_seal_check catches unexpected ValueError from seal_from_contract
    def _boom(self, *args, **kwargs):
        raise ValueError("synthetic unexpected seal ValueError")

    monkeypatch.setattr(hs.HoldoutSealManager, "seal_from_contract", _boom)
    dry_err = mgr1.dry_run_seal_check()
    assert dry_err["ok"] is False
    assert dry_err["predicted_seal_status"] == "dry_run_error"
    assert any("synthetic unexpected seal ValueError" in u for u in dry_err["unsealed_files"])


def test_v456_orchestrator_blocks_partial_pre_access_and_quarantines_bad_stage1_rules(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Orchestrator-level proof: neither Stage 1 nor Stage 2a can read unsealed holdout rows on invalid rules."""
    # 1. Host pre-access seal with 1 valid + 1 invalid rule MUST abort BEFORE Stage 1 ever starts!
    local_dir = tmp_path / "local_data"
    _write_csv(local_dir / "obs.csv", ["value", "split"], [[11, "train"], [999, "holdout"]])
    _write_csv(local_dir / "second.csv", ["year", "v"], [[2019, 1], [2020, 2]])
    pre_cfg = {
        "mode": "tabular_filter",
        "rules": [
            {"glob": "*obs.csv", "column": "split", "op": "between", "value": "holdout"},
            {"glob": "*second.csv", "column": "year", "op": "ge", "value": 2020},
        ],
    }
    builder_invoked = []
    orch1 = V3Orchestrator(
        V3Config(
            app_dir=tmp_path / "orch1_app",
            log_dir=tmp_path / "orch1_logs",
            state_dir=tmp_path / "orch1_state",
            local_data_dir=local_dir,
            pre_access_holdout_seal=pre_cfg,
            enable_holdout_seal=True,
            stop_after="intake",
        )
    )
    orch1._call_builder = lambda *a, **kw: (builder_invoked.append(a[0]), {"rc": 0})[1]  # type: ignore[method-assign]
    with pytest.raises(ValueError, match="Host pre-access holdout seal failed"):
        orch1.run("Test pre-access partial seal refusal")
    assert builder_invoked == []

    # 1b. Pre-existing data_collected/ WITHOUT local_data_dir + default ephemeral state + partial seal:
    #     MUST abort BEFORE Stage 1 AND preserve the user's original CSV (zero data loss on ephemeral cleanup)!
    app1b = tmp_path / "orch1b_app"
    _write_csv(app1b / "data_collected" / "obs.csv", ["value", "split"], [[11, "train"], [999, "holdout"]])
    _write_csv(app1b / "data_collected" / "second.csv", ["year", "v"], [[2019, 1], [2020, 2]])
    orch1b = V3Orchestrator(
        V3Config(
            app_dir=app1b,
            log_dir=tmp_path / "orch1b_logs",
            state_dir=None,  # Default ephemeral state dir cleaned up on exit!
            pre_access_holdout_seal=pre_cfg,
            enable_holdout_seal=True,
        )
    )
    orch1b._call_builder = lambda *a, **kw: (builder_invoked.append(a[0]), {"rc": 0})[1]  # type: ignore[method-assign]
    with pytest.raises(ValueError, match="Host pre-access holdout seal failed"):
        orch1b.run("Test pre-existing data_collected partial seal refusal")
    assert builder_invoked == []
    assert (app1b / "data_collected" / "obs.csv").is_file()
    assert "999,holdout" in (app1b / "data_collected" / "obs.csv").read_text(encoding="utf-8")

    # 1c. Symlink-only data_collected/ MUST NOT defer as empty data, and bad empty-data rules + null wrapper fail closed!
    ext_secret = tmp_path / "external_secret.csv"
    _write_csv(ext_secret, ["split", "v"], [["holdout", 999]])
    app1c = tmp_path / "orch1c_app"
    (app1c / "data_collected").mkdir(parents=True)
    (app1c / "data_collected" / "obs.csv").symlink_to(ext_secret)
    orch1c = V3Orchestrator(
        V3Config(
            app_dir=app1c,
            log_dir=tmp_path / "orch1c_logs",
            state_dir=tmp_path / "orch1c_state",
            pre_access_holdout_seal={"mode": "tabular_filter", "rules": [{"glob": "*.csv", "column": "split", "op": "!=", "value": "train"}]},
            enable_holdout_seal=True,
            stop_after="intake",
        )
    )
    orch1c._call_builder = lambda *a, **kw: (builder_invoked.append(a[0]), {"rc": 0})[1]  # type: ignore[method-assign]
    with pytest.raises(ValueError, match="Host pre-access holdout seal failed"):
        orch1c.run("Test symlink-only pre-access refusal")
    assert builder_invoked == []

    # Invalid operator / null rules on genuinely empty data_collected/ MUST also fail pre-access check!
    app1d = tmp_path / "orch1d_app"
    orch1d = V3Orchestrator(
        V3Config(
            app_dir=app1d,
            log_dir=tmp_path / "orch1d_logs",
            state_dir=tmp_path / "orch1d_state",
            pre_access_holdout_seal={"mode": "tabular_filter", "rules": None},
            enable_holdout_seal=True,
            stop_after="intake",
        )
    )
    orch1d._call_builder = lambda *a, **kw: (builder_invoked.append(a[0]), {"rc": 0})[1]  # type: ignore[method-assign]
    with pytest.raises(ValueError, match="Host pre-access holdout seal failed"):
        orch1d.run("Test null rules empty-data pre-access refusal")
    assert builder_invoked == []

    # Null wrapper `holdout_seal: null` with sibling keys MUST raise ValueError in _load_pre_access_seal_cfg!
    bad_wrap = tmp_path / "bad_wrap.yaml"
    bad_wrap.write_text("holdout_seal: null\nmode: literature_only\n", encoding="utf-8")
    orch1e = V3Orchestrator(
        V3Config(
            app_dir=tmp_path / "orch1e_app",
            log_dir=tmp_path / "orch1e_logs",
            state_dir=tmp_path / "orch1e_state",
            pre_access_holdout_seal=bad_wrap,
            enable_holdout_seal=True,
        )
    )
    with pytest.raises(ValueError, match="holdout_seal"):
        orch1e._load_pre_access_seal_cfg()

    # 1d. Valid pre-access seal + ephemeral state + downstream exception before unlock MUST restore original CSV!
    app1f = tmp_path / "orch1f_app"
    _write_csv(app1f / "data_collected" / "obs.csv", ["value", "split"], [[11, "train"], [999, "holdout"]])
    (app1f / "intervention_contract.yaml").write_text(":::invalid_yaml:::\n  [\n", encoding="utf-8")
    orch1f = V3Orchestrator(
        V3Config(
            app_dir=app1f,
            log_dir=tmp_path / "orch1f_logs",
            state_dir=None,
            pre_access_holdout_seal={"mode": "tabular_filter", "rules": [{"glob": "obs.csv", "column": "split", "op": "!=", "value": "train"}]},
            enable_holdout_seal=True,
        )
    )
    orch1f._call_builder = lambda *a, **kw: (builder_invoked.append(a[0]), {"rc": 0})[1]  # type: ignore[method-assign]
    with pytest.raises(Exception):
        orch1f.run("Test ephemeral vault restore on downstream pre-unlock failure")
    assert builder_invoked == []
    assert "999,holdout" in (app1f / "data_collected" / "obs.csv").read_text(encoding="utf-8")

    # 1e. Dry-run and live sealing agree on regular CSV + sibling symlink, without losing symlink or deleting CSV
    ap_sym = tmp_path / "sym_parity" / "app"
    st_sym = tmp_path / "sym_parity" / "state"
    (ap_sym / "data_collected").mkdir(parents=True)
    _write_csv(ap_sym / "data_collected" / "obs.csv", ["year", "v"], [[2019, 1], [2020, 99]])
    (ap_sym / "data_collected" / "link.csv").symlink_to(ext_secret)
    (ap_sym / "decision_contract.yaml").write_text(
        yaml.safe_dump({"holdout_seal": {"mode": "tabular_filter", "rules": [{"glob": "obs.csv", "column": "year", "op": ">=", "value": 2020}]}}),
        encoding="utf-8",
    )
    m_sym = HoldoutSealManager(ap_sym, st_sym)
    dr_sym = m_sym.dry_run_seal_check()
    ld_sym = m_sym.seal_from_contract()
    assert dr_sym["ok"] is False and dr_sym["predicted_seal_status"] == "unsealed", dr_sym
    assert ld_sym["seal_status"] == "unsealed", ld_sym
    assert (ap_sym / "data_collected" / "link.csv").is_symlink()
    assert (ap_sym / "data_collected" / "obs.csv").is_file()

    # 1f. Post-Stage-1 sibling symlink aborts BEFORE Stage 2a calibration runs
    orch_sym = V3Orchestrator(
        V3Config(
            app_dir=ap_sym,
            log_dir=tmp_path / "orch_sym_logs",
            state_dir=tmp_path / "orch_sym_state",
            enable_holdout_seal=True,
            enable_stage125_gate=False,
        )
    )
    sym_stages: list[str] = []
    orch_sym._call_builder = lambda *a, **kw: (sym_stages.append(a[0]), {"rc": 0, "cost_usd": 0.0})[1]  # type: ignore[method-assign]
    with pytest.raises(ValueError, match="rejected symlinks"):
        orch_sym.run("Test post-Stage-1 symlink refusal")
    assert sym_stages == ["stage1_acquire_eda"]  # Never reached Stage 2a!

    # 1g. Ephemeral finally preserves Stage-1 newly acquired file AND preserves vault on restore OSError
    app1g = tmp_path / "orch1g_app"
    _write_csv(app1g / "data_collected" / "obs.csv", ["value", "split"], [[11, "train"], [999, "holdout"]])
    orch1g = V3Orchestrator(
        V3Config(
            app_dir=app1g,
            log_dir=tmp_path / "orch1g_logs",
            state_dir=None,
            pre_access_holdout_seal={"mode": "tabular_filter", "rules": [{"glob": "obs.csv", "column": "split", "op": "!=", "value": "train"}]},
            enable_holdout_seal=True,
        )
    )

    def _s1_adds_file_then_fails(*a, **kw):
        _write_csv(app1g / "data_collected" / "new.csv", ["x"], [[42]])
        raise RuntimeError("simulated Stage 1 crash")

    orch1g._call_builder = _s1_adds_file_then_fails  # type: ignore[method-assign]
    with pytest.raises(RuntimeError, match="simulated Stage 1 crash"):
        orch1g.run("Test ephemeral restore preserves Stage-1 additions")
    assert "999,holdout" in (app1g / "data_collected" / "obs.csv").read_text(encoding="utf-8")
    assert (app1g / "data_collected" / "new.csv").is_file()

    # Vault preserved on disk if restore raises OSError (simulated ENOSPC)
    app1h = tmp_path / "orch1h_app"
    _write_csv(app1h / "data_collected" / "obs.csv", ["value", "split"], [[11, "train"], [999, "holdout"]])
    orch1h = V3Orchestrator(
        V3Config(
            app_dir=app1h,
            log_dir=tmp_path / "orch1h_logs",
            state_dir=None,
            pre_access_holdout_seal={"mode": "tabular_filter", "rules": [{"glob": "obs.csv", "column": "split", "op": "!=", "value": "train"}]},
            enable_holdout_seal=True,
        )
    )
    saved_vault = orch1h._seal_mgr.vault_dir
    orig_swap = hs._atomic_swap_dir

    def _fail_restore_only(src: Path, dst: Path) -> None:
        if src == saved_vault:
            raise OSError("ENOSPC simulated")
        orig_swap(src, dst)

    monkeypatch.setattr(hs, "_atomic_swap_dir", _fail_restore_only)
    orch1h._call_builder = lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("boom"))  # type: ignore[method-assign]
    with pytest.raises(RuntimeError, match="boom"):
        orch1h.run("Test vault preservation on restore ENOSPC")
    assert (saved_vault / "obs.csv").is_file()
    assert "999,holdout" in (saved_vault / "obs.csv").read_text(encoding="utf-8")

    # 1h. Root `data_collected/` replaced with symlink post-Stage-1 MUST abort before Stage 2a!
    monkeypatch.setattr(hs, "_atomic_swap_dir", orig_swap)
    app1i = tmp_path / "orch1i_app"
    ext_dir = tmp_path / "ext_root_sym"
    _write_csv(ext_dir / "obs.csv", ["value", "split"], [[11, "train"], [999, "holdout"]])
    (app1i / "data_collected").mkdir(parents=True)
    _write_csv(app1i / "data_collected" / "obs.csv", ["value", "split"], [[11, "train"], [999, "holdout"]])
    (app1i / "decision_contract.yaml").write_text(
        yaml.safe_dump({"holdout_seal": {"mode": "tabular_filter", "rules": [{"glob": "obs.csv", "column": "split", "op": "!=", "value": "train"}]}}),
        encoding="utf-8",
    )
    orch1i = V3Orchestrator(
        V3Config(
            app_dir=app1i,
            log_dir=tmp_path / "orch1i_logs",
            state_dir=tmp_path / "orch1i_state",
            enable_holdout_seal=True,
            enable_stage125_gate=False,
        )
    )

    def _s1_swaps_root_symlink(*a, **kw):
        import shutil as _sh
        _sh.rmtree(app1i / "data_collected")
        (app1i / "data_collected").symlink_to(ext_dir)
        return {"rc": 0, "cost_usd": 0.0}

    orch1i._call_builder = _s1_swaps_root_symlink  # type: ignore[method-assign]
    with pytest.raises(ValueError, match="rejected symlinks"):
        orch1i.run("Test root data_collected symlink refusal")

    # 1i. Normal blocked return (no unhandled exception) with ephemeral state keeps data_collected stripped AND preserves vault
    app1j = tmp_path / "orch1j_app"
    _write_csv(app1j / "data_collected" / "obs.csv", ["value", "split"], [[11, "train"], [999, "holdout"]])
    orch1j = V3Orchestrator(
        V3Config(
            app_dir=app1j,
            log_dir=tmp_path / "orch1j_logs",
            state_dir=None,
            pre_access_holdout_seal={"mode": "tabular_filter", "rules": [{"glob": "obs.csv", "column": "split", "op": "!=", "value": "train"}]},
            enable_holdout_seal=True,
        )
    )
    vault1j = orch1j._seal_mgr.vault_dir

    def _run_stages_blocked(ctx):
        orch1j._seal_mgr.seal_from_contract(
            before_agent_access=True,
            seal_cfg_override={"mode": "tabular_filter", "rules": [{"glob": "obs.csv", "column": "split", "op": "!=", "value": "train"}]},
        )
        return {"status": "blocked_calibration"}

    orch1j._run_stages = _run_stages_blocked  # type: ignore[method-assign]
    orch1j.run("Test blocked calibration preserves stripped data and vault")
    assert "999,holdout" not in (app1j / "data_collected" / "obs.csv").read_text(encoding="utf-8")
    assert "999,holdout" in (vault1j / "obs.csv").read_text(encoding="utf-8")

    # 2. Stage 1 emits invalid `op: between` on obs.csv -> Stage 2a NEVER sees `999,holdout`
    app2 = tmp_path / "orch2_app"
    (app2 / "data_collected").mkdir(parents=True)
    _write_csv(app2 / "data_collected" / "obs.csv", ["value", "split"], [[11, "train"], [999, "holdout"]])
    _write_csv(app2 / "data_collected" / "second.csv", ["year", "v"], [[2019, 1], [2020, 2]])
    (app2 / "decision_contract.yaml").write_text(
        yaml.safe_dump({
            "question": "T",
            "holdout_seal": {
                "mode": "tabular_filter",
                "rules": [
                    {"glob": "obs.csv", "column": "split", "op": "between", "value": "holdout"},
                    {"glob": "second.csv", "column": "year", "op": "ge", "value": 2020},
                ],
            },
        }),
        encoding="utf-8",
    )
    orch2 = V3Orchestrator(
        V3Config(
            app_dir=app2,
            log_dir=tmp_path / "orch2_logs",
            state_dir=tmp_path / "orch2_state",
            enable_holdout_seal=True,
            enable_stage125_gate=False,
            stop_after="intake",
        )
    )
    orch2._call_builder = lambda *a, **kw: {"rc": 0, "cost_usd": 0.0}  # type: ignore[method-assign]
    orch2.run("Test post-Stage-1 quarantine on invalid rule")
    assert not (app2 / "data_collected" / "obs.csv").exists()
    second_txt = (app2 / "data_collected" / "second.csv").read_text(encoding="utf-8")
    assert "2020" not in second_txt and "2019" in second_txt


def test_v456_prompt_operator_docs_and_version_sync() -> None:
    """Stage 1 & Stage 1.25 top-up prompts document supported operators and version stays synced."""
    import v3
    from v3.prompts.templates import STAGE125_TOPUP_PROMPT, STAGE1_PROMPT

    assert tuple(int(x) for x in v3.__version__.split(".")[:3]) >= (4, 5, 6)
    plugin = json.loads((ROOT / "cowork-plugin" / ".claude-plugin" / "plugin.json").read_text(encoding="utf-8"))
    assert plugin["version"] == v3.__version__

    for prompt in (STAGE1_PROMPT, STAGE125_TOPUP_PROMPT):
        for op in ('">="', '">"', '"=="', '"!="', '"<="', '"<"', '"in"', '"not_in"'):
            assert op in prompt, f"Prompt missing holdout_seal operator {op}"
        assert "removed/held out" in prompt
