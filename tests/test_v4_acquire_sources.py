#!/usr/bin/env python3
"""Mocked unit tests for v3.lib.acquire_sources, Stage-1 cache CLI/orchestrator wiring, and Cowork bundling."""
from __future__ import annotations

import ast
import json
import os
import re
import subprocess
import sys
import zipfile
from pathlib import Path
from typing import Any
from unittest import mock

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "cloud") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "cloud"))

import dmb_vm_entrypoint as vm_ep  # noqa: E402
from scripts import build_cowork_plugin  # noqa: E402
from v3 import cli as v3_cli  # noqa: E402
from v3.lib import acquire_sources as srcs  # noqa: E402
from v3.lib.acquire import BlindingBlockedError, EvidenceStore  # noqa: E402
from v3.orchestrator import V3Config, V3Orchestrator  # noqa: E402
from v3.prompts.templates import STAGE125_TOPUP_PROMPT, STAGE1_PROMPT  # noqa: E402


class _FakeResp:
    def __init__(self, body: bytes | str | dict[str, Any] | list[Any], *, url: str = "", status_code: int = 200) -> None:
        if isinstance(body, bytes):
            self.content = body
        elif isinstance(body, str):
            self.content = body.encode("utf-8")
        else:
            self.content = json.dumps(body).encode("utf-8")
        self.url = url
        self.status_code = status_code

    @property
    def text(self) -> str:
        return self.content.decode("utf-8", errors="replace")

    def json(self) -> Any:
        return json.loads(self.content.decode("utf-8"))


class _MockStore(EvidenceStore):
    """Real EvidenceStore (manifest + blinding + confinement) with mocked http_request."""

    def __init__(self, data_dir: Path, handler: Any, **kwargs: Any) -> None:
        super().__init__(data_dir, **kwargs)
        self._handler = handler
        self.calls: list[dict[str, Any]] = []

    def http_request(
        self,
        method: str,
        url: str,
        *,
        params: dict[str, Any] | None = None,
        json_body: Any = None,
        data: Any = None,
        headers: dict[str, str] | None = None,
        wayback_fallback: bool = False,
        before_date: str | None = None,
        use_cache: bool = True,
        **extra: Any,
    ) -> _FakeResp:
        rec = {
            "method": method,
            "url": url,
            "params": params,
            "json_body": json_body,
            "data": data,
            "headers": headers,
            "wayback_fallback": wayback_fallback,
            "before_date": before_date,
            "use_cache": use_cache,
        }
        self.calls.append(rec)
        return self._handler(rec)


def test_eurostat_fetch_with_and_without_filter_key(tmp_path: Path) -> None:
    csv_payload = b"DATAFLOW,TIME_PERIOD,OBS_VALUE\nDEMO_PJAN,2020,1000\n"
    store = _MockStore(tmp_path, lambda rec: _FakeResp(csv_payload, url=rec["url"]))

    out1 = srcs.eurostat_fetch(store, "demo_pjan", "A.TOTAL.T.XX", start_period=2018, end_period="2022")
    assert out1.is_file() and out1.read_bytes() == csv_payload
    assert store.calls[0]["method"] == "GET"
    assert store.calls[0]["url"] == f"{srcs.EUROSTAT_SDMX_BASE}/demo_pjan/A.TOTAL.T.XX"
    assert store.calls[0]["params"] == {"format": "SDMX-CSV", "startPeriod": "2018", "endPeriod": "2022"}

    out2 = srcs.eurostat_fetch(store, "demo_pjan")
    assert out2.is_file()
    assert store.calls[1]["url"] == f"{srcs.EUROSTAT_SDMX_BASE}/demo_pjan"
    assert not store.calls[1]["url"].endswith("/")
    assert store.calls[1]["params"] == {"format": "SDMX-CSV"}

    man = json.loads((tmp_path / "manifest.json").read_text(encoding="utf-8"))
    assert man["n_files"] == 2 and all(f["raw_http"] is True for f in man["files"])

    for bad in ("   ", "../escape", "a/b", "code?q=1"):
        with pytest.raises(ValueError, match="dataset_code"):
            srcs.eurostat_fetch(store, bad)
    with pytest.raises(ValueError, match="filter_key"):
        srcs.eurostat_fetch(store, "demo_pjan", "../evil")


def test_ecdc_atlas_fetch_post_and_get_endpoints(tmp_path: Path) -> None:
    """Verify live ECDC REST base /public/AtlasService/rest, /post/<Op>, GET params, collision-free filenames, and parse-before-save."""
    assert srcs.ECDC_ATLAS_BASE == "https://atlas.ecdc.europa.eu/public/AtlasService/rest"
    assert srcs.ECDC_ATLAS_ENDPOINTS == (
        "GetHealthTopics",
        "GetDatasetsForHealthTopic",
        "GetIndicatorMeasuresForHealthTopicAndDataset",
        "GetMeasureResultsForTimePeriodAndGeoLevel",
    )

    store = _MockStore(tmp_path, lambda rec: _FakeResp({"endpoint": rec["url"].rsplit("/", 1)[-1], "rows": [1]}, url=rec["url"]))

    # 1. Default endpoint POST auto-prefixes `post/`, inserts healthTopicId & datasetId, records http_method="POST", raw_http=False
    p_post1 = srcs.ecdc_atlas_fetch(
        store,
        dataset_id=42,
        health_topic_id="TOPIC_ALPHA",
        payload={"measureIds": [1, 2], "geoLevel": 1},
    )
    p_post2 = srcs.ecdc_atlas_fetch(
        store,
        dataset_id=42,
        health_topic="TOPIC_ALPHA",
        endpoint="post/GetMeasureResultsForTimePeriodAndGeoLevel",
        payload={"measureIds": [3, 4], "geoLevel": 2},
    )
    assert p_post1.is_file() and p_post2.is_file() and p_post1.name != p_post2.name
    c0 = store.calls[0]
    assert c0["method"] == "POST"
    assert c0["url"] == f"{srcs.ECDC_ATLAS_BASE}/post/GetMeasureResultsForTimePeriodAndGeoLevel"
    assert c0["json_body"] == {"measureIds": [1, 2], "geoLevel": 1, "datasetId": 42, "healthTopicId": "TOPIC_ALPHA"}
    assert store.calls[1]["url"] == f"{srcs.ECDC_ATLAS_BASE}/post/GetMeasureResultsForTimePeriodAndGeoLevel"

    # 2. GET endpoints with query params (healthTopicId, datasetId, measureIds, geoLevel, startTimeCode, endTimeCodeExcl)
    p_get = srcs.ecdc_atlas_fetch(
        store,
        endpoint="GetMeasureResultsForTimePeriodAndGeoLevel",
        health_topic_id=7,
        dataset_id=12,
        measure_ids=[100, 101],
        geo_level=2,
        start_time_code="2018",
        end_time_code_excl="2023",
    )
    assert p_get.is_file()
    last = store.calls[-1]
    assert last["method"] == "GET" and last["json_body"] is None
    assert last["url"] == f"{srcs.ECDC_ATLAS_BASE}/GetMeasureResultsForTimePeriodAndGeoLevel"
    assert last["params"] == {
        "healthTopicId": "7",
        "datasetId": "12",
        "measureIds": "100,101",
        "geoLevel": "2",
        "startTimeCode": "2018",
        "endTimeCodeExcl": "2023",
    }

    man = json.loads((tmp_path / "manifest.json").read_text(encoding="utf-8"))
    by_fn = {f["filename"]: f for f in man["files"]}
    assert by_fn[p_post1.name]["http_method"] == "POST" and by_fn[p_post1.name]["raw_http"] is False
    assert by_fn[p_get.name]["http_method"] == "GET" and by_fn[p_get.name]["raw_http"] is True

    # 3. Parse-before-save rejects invalid JSON without writing file
    bad_store = _MockStore(tmp_path / "bad_ecdc", lambda rec: _FakeResp("<html>err</html>", url=rec["url"]))
    with pytest.raises(Exception):
        srcs.ecdc_atlas_fetch(bad_store, endpoint="GetHealthTopics", filename="ecdc_bad.json")
    assert not (tmp_path / "bad_ecdc" / "ecdc_bad.json").exists()

    with pytest.raises(ValueError, match="Invalid ECDC Atlas endpoint"):
        srcs.ecdc_atlas_fetch(store, endpoint="../evil")


def test_cdc_atlasplus_fetch_post_json_and_normalization(tmp_path: Path) -> None:
    """Verify CDC AtlasPlus sends JSON POST (json_body=), validates JSON dict, avoids filename collisions, and marks raw_http=False."""
    body = {"data": [[2020, 12.4]]}
    store = _MockStore(tmp_path, lambda rec: _FakeResp(body, url=rec["url"]))

    p1 = srcs.cdc_atlasplus_fetch(store, [101, "202", 303], extra_form={"YearID": "2020", "LocationID": "99"})
    p1b = srcs.cdc_atlasplus_fetch(store, [101, "202", 303], extra_form={"YearID": "2021", "LocationID": "99"})
    assert p1.is_file() and p1b.is_file() and p1.name != p1b.name
    assert json.loads(p1.read_text(encoding="utf-8")) == body
    c0 = store.calls[0]
    assert c0["method"] == "POST"
    assert c0["url"] == srcs.CDC_ATLASPLUS_URL
    assert c0["data"] is None
    assert c0["json_body"] == {"YearID": "2020", "LocationID": "99", "VariableIDs": "101,202,303"}
    assert c0["headers"] == {"Accept": "application/json"}

    p2 = srcs.cdc_atlasplus_fetch(store, " 11 , 22 , ", filename="custom_atlas.json")
    assert p2.name == "custom_atlas.json"
    assert store.calls[2]["json_body"] == {"VariableIDs": "11,22"}

    man = json.loads((tmp_path / "manifest.json").read_text(encoding="utf-8"))
    by_fn = {f["filename"]: f for f in man["files"]}
    assert by_fn["custom_atlas.json"]["http_method"] == "POST" and by_fn["custom_atlas.json"]["raw_http"] is False

    # Parse-before-save rejects non-dict JSON
    bad_store = _MockStore(tmp_path / "bad_cdc", lambda rec: _FakeResp([1, 2, 3], url=rec["url"]))
    with pytest.raises(RuntimeError, match="CDC AtlasPlus"):
        srcs.cdc_atlasplus_fetch(bad_store, [101], filename="bad.json")
    assert not (tmp_path / "bad_cdc" / "bad.json").exists()

    with pytest.raises(ValueError, match="variable_ids"):
        srcs.cdc_atlasplus_fetch(store, [])


def test_un_wpp_fetch_bearer_auth_ssrf_guard_and_pagination(tmp_path: Path) -> None:
    """Verify UN WPP bearer token auth, 401 guidance, nextPage SSRF guard, canonical dedup, truncated metadata, and raw_http=False."""
    base = f"{srcs.UN_WPP_API_BASE}/indicators/49/locations/900/start/2020/end/2025"

    # 0. Missing token raises clear RuntimeError before any HTTP call
    store0 = _MockStore(tmp_path / "c0", lambda rec: _FakeResp({"data": []}, url=rec["url"]))
    clean_env = {k: v for k, v in os.environ.items() if k not in ("MA_UN_WPP_TOKEN", "UN_POP_API_TOKEN", "UN_WPP_API_TOKEN")}
    with mock.patch.dict(os.environ, clean_env, clear=True):
        with pytest.raises(RuntimeError, match="MA_UN_WPP_TOKEN"):
            srcs.un_wpp_fetch(store0, 49, 900, start_year=2020, end_year=2025)
    assert store0.calls == []

    # 0b. 401 response raises clear bearer-token RuntimeError
    store401 = _MockStore(tmp_path / "c401", lambda rec: _FakeResp({"error": "Unauthorized"}, status_code=401, url=rec["url"]))
    with pytest.raises(RuntimeError, match="bearer token"):
        srcs.un_wpp_fetch(store401, 49, 900, token="bad-tok")

    # 1. nextPage pagination with bearer token + preserved total_pages / total_records / truncated=False / raw_http=False
    pages_next = {
        base: {"pageNumber": 1, "pages": 3, "total": 5, "nextPage": f"{base}?pageNumber=2", "data": [{"year": 2020, "v": 1}, {"year": 2021, "v": 2}]},
        f"{base}?pageNumber=2": {"pageNumber": 2, "pages": 3, "total": 5, "nextPage": "?pageNumber=3", "data": [{"year": 2022, "v": 3}]},
        f"{base}?pageNumber=3": {"pageNumber": 3, "pages": 3, "total": 5, "nextPage": None, "data": [{"year": 2023, "v": 4}, {"year": 2024, "v": 5}]},
    }
    store1 = _MockStore(tmp_path / "c1", lambda rec: _FakeResp(pages_next[rec["url"]], url=rec["url"]))
    with mock.patch.dict(os.environ, {"MA_UN_WPP_TOKEN": "tok-env-123"}):
        rows1 = srcs.un_wpp_fetch(store1, 49, 900, start_year=2020, end_year=2025)
    assert len(rows1) == 5 and [r["year"] for r in rows1] == [2020, 2021, 2022, 2023, 2024]
    assert len(store1.calls) == 3
    assert store1.calls[0]["headers"] == {"Authorization": "Bearer tok-env-123", "Accept": "application/json"}
    saved1 = json.loads((tmp_path / "c1" / "un_wpp_49_900_2020_2025.json").read_text(encoding="utf-8"))
    assert saved1["pages_fetched"] == 3 and saved1["total_pages"] == 3 and saved1["total_records"] == 5 and saved1["truncated"] is False
    man1 = json.loads((tmp_path / "c1" / "manifest.json").read_text(encoding="utf-8"))
    assert man1["files"][0]["raw_http"] is False

    # 2. pageNumber/pages fallback + max_pages cap sets truncated=True
    def _num_handler(rec: dict[str, Any]) -> _FakeResp:
        pg = int((rec["params"] or {}).get("pageNumber", 1))
        return _FakeResp({"pageNumber": pg, "pages": 5, "totalRecords": 5, "nextPage": None, "data": [{"page": pg}]}, url=rec["url"])

    store2 = _MockStore(tmp_path / "c2", _num_handler)
    rows2 = srcs.un_wpp_fetch(store2, 49, 900, start_year=2020, end_year=2025, max_pages=2, token="tok-2")
    assert rows2 == [{"page": 1}, {"page": 2}]
    saved2 = json.loads((tmp_path / "c2" / "un_wpp_49_900_2020_2025.json").read_text(encoding="utf-8"))
    assert saved2["truncated"] is True and saved2["total_pages"] == 5 and saved2["total_records"] == 5

    # 3. Self-looping nextPage terminates cleanly after 1 request (canonical visited dedup)
    store3 = _MockStore(tmp_path / "c3", lambda rec: _FakeResp({"pageNumber": 1, "nextPage": base, "data": [{"ok": True}]}, url=base))
    rows3 = srcs.un_wpp_fetch(store3, 49, 900, start_year=2020, end_year=2025, max_pages=10, token="tok-3")
    assert rows3 == [{"ok": True}] and len(store3.calls) == 1

    # 4. SSRF guard rejects untrusted nextPage scheme or host!
    store_evil = _MockStore(tmp_path / "cevil", lambda rec: _FakeResp({"pageNumber": 1, "nextPage": "https://evil.example.org/steal", "data": [{"x": 1}]}, url=base))
    with pytest.raises(ValueError, match="untrusted UN WPP nextPage"):
        srcs.un_wpp_fetch(store_evil, 49, 900, token="tok-evil")
    store_http = _MockStore(tmp_path / "chttp", lambda rec: _FakeResp({"pageNumber": 1, "nextPage": "http://population.un.org/dataportalapi/p2", "data": [{"x": 1}]}, url=base))
    with pytest.raises(ValueError, match="untrusted UN WPP nextPage"):
        srcs.un_wpp_fetch(store_http, 49, 900, token="tok-http")

    # 5. Path token & year validation
    with pytest.raises(ValueError, match="indicator_id"):
        srcs.un_wpp_fetch(store1, "../49", 900, token="t")
    with pytest.raises(ValueError, match="start_year"):
        srcs.un_wpp_fetch(store1, 49, 900, start_year=2025, end_year=2020, token="t")


def test_who_wuenic_fetch_default_and_custom_indicator(tmp_path: Path) -> None:
    payload = {"value": [{"SpatialDim": "XXX", "TimeDim": 2022, "NumericValue": 91.0}]}
    store = _MockStore(tmp_path, lambda rec: _FakeResp(payload, url=rec["url"]))

    rows = srcs.who_wuenic_fetch(store, "xxx")
    assert rows == payload["value"]
    assert store.calls[0]["method"] == "GET"
    assert store.calls[0]["url"] == f"{srcs.WHO_GHO_API_BASE}/WHS4_100"
    assert store.calls[0]["params"] == {"$filter": "SpatialDim eq 'XXX'"}
    assert (tmp_path / "who_wuenic_WHS4_100_XXX.json").is_file()

    rows_custom = srcs.who_wuenic_fetch(store, "YYY", indicator_code="WHS4_117", filename="wuenic_custom.json")
    assert len(rows_custom) == 1
    assert store.calls[1]["url"] == f"{srcs.WHO_GHO_API_BASE}/WHS4_117"
    assert (tmp_path / "wuenic_custom.json").is_file()

    with pytest.raises(ValueError, match="iso3"):
        srcs.who_wuenic_fetch(store, "XX/YY")


def test_iarc_globocan_fetch_data_and_factsheet_and_wayback(tmp_path: Path) -> None:
    """Verify live GLOBOCAN singular population factsheet, required cancer_code for data, dataset validation, and collision-free filenames."""
    store = _MockStore(tmp_path, lambda rec: _FakeResp({"dataset": [{"asr": 18.2}]}, url=rec["url"]))

    # 1. Data queries require cancer_code and produce distinct filenames for different sex/ages_group
    p1 = srcs.iarc_globocan_fetch(store, 900, cancer_code=15, data_version="2024", mode="rate", sex=1, metric="0_1", ages_group="0_17")
    p2 = srcs.iarc_globocan_fetch(store, 900, cancer_code=15, data_version="2024", mode="rate", sex=2, metric="0_1", ages_group="0_17")
    assert p1.is_file() and p2.is_file() and p1.name != p2.name
    c0 = store.calls[0]
    assert c0["method"] == "GET"
    assert c0["url"] == f"{srcs.IARC_GLOBOCAN_BASE}/2024/data/rate/0_1/1/900/15/"
    assert c0["params"] == {"ages_group": "0_17"}
    assert c0["wayback_fallback"] is True

    with pytest.raises(ValueError, match="require cancer_code"):
        srcs.iarc_globocan_fetch(store, 900, mode="count")

    # 2. Factsheet uses SINGULAR /factsheet/population/{pop}/ and rejects cancer_code
    p3 = srcs.iarc_globocan_fetch(store, 900, mode="factsheet")
    assert p3.is_file()
    assert store.calls[2]["url"] == f"{srcs.IARC_GLOBOCAN_BASE}/2024/factsheet/population/900/"
    assert store.calls[2]["params"] is None
    assert store.calls[2]["wayback_fallback"] is True

    with pytest.raises(ValueError, match="does not accept cancer_code"):
        srcs.iarc_globocan_fetch(store, 900, cancer_code=15, mode="factsheet")

    # 3. Empty dataset or missing dataset raises RuntimeError BEFORE save_bytes
    empty_store = _MockStore(tmp_path / "empty_g", lambda rec: _FakeResp({"dataset": []}, url=rec["url"]))
    with pytest.raises(RuntimeError, match="Empty or invalid IARC GLOBOCAN"):
        srcs.iarc_globocan_fetch(empty_store, 900, cancer_code=15, filename="empty.json")
    assert not (tmp_path / "empty_g" / "empty.json").exists()

    # 4. Path token validation
    with pytest.raises(ValueError, match="population_code"):
        srcs.iarc_globocan_fetch(store, "900/..", mode="factsheet")


def test_blinding_refusal_blocks_before_http_request(tmp_path: Path) -> None:
    store = _MockStore(tmp_path, lambda rec: _FakeResp({"ok": True}, url=rec["url"]), exclude_title_regex=r"secret_trial_99")
    with pytest.raises(BlindingBlockedError, match="blinded/excluded"):
        srcs.ecdc_atlas_fetch(store, endpoint="GetMeasureResultsForTimePeriodAndGeoLevel", payload={"note": "secret_trial_99"})
    assert store.calls == [], "Blinded request must be refused before any HTTP call"


def test_list_vetted_sources_catalog_and_defensive_copy() -> None:
    cat = srcs.list_vetted_sources()
    expected = {
        "eurostat_fetch",
        "ecdc_atlas_fetch",
        "cdc_atlasplus_fetch",
        "un_wpp_fetch",
        "who_wuenic_fetch",
        "iarc_globocan_fetch",
        "who_iris_search",
        "discover_document_links",
    }
    assert set(cat.keys()) == expected
    for name, info in cat.items():
        assert set(info.keys()) == {"method", "base_url", "notes"}, name
        assert info["base_url"].startswith("https://"), name
        assert info["notes"].strip(), name
    cat["eurostat_fetch"]["method"] = "MUTATED"
    assert srcs.list_vetted_sources()["eurostat_fetch"]["method"] == "GET"


def test_prompt_templates_include_new_acquisition_surface() -> None:
    s1 = STAGE1_PROMPT.format(app_dir="/tmp/app", instruction="Synthetic commission.")
    s125 = STAGE125_TOPUP_PROMPT.format(gate_json="{}")
    required_tokens = (
        "wayback_fallback=True",
        "dhs_fetch",
        "scholarly_search",
        "openalex_search",
        "unpaywall_lookup",
        "fetch_oa_fulltext",
        "eurostat_fetch",
        "ecdc_atlas_fetch",
        "cdc_atlasplus_fetch",
        "un_wpp_fetch",
        "who_wuenic_fetch",
        "iarc_globocan_fetch",
        "list_vetted_sources",
        "extract_pdf_text_and_tables",
        "pdfplumber",
        "fetch_js_rendered",
        "ingest_local_data",
    )
    for tok in required_tokens:
        assert tok in s1, f"Missing {tok!r} in STAGE1_PROMPT"
        assert tok in s125, f"Missing {tok!r} in STAGE125_TOPUP_PROMPT"


def test_cli_flags_map_to_v3_config(tmp_path: Path) -> None:
    instr = tmp_path / "instruction.md"
    instr.write_text("# Synthetic commission\n", encoding="utf-8")
    cache_d = tmp_path / "acq_cache"
    local_d = tmp_path / "local_inputs"
    local_d.mkdir()

    captured: list[V3Config] = []

    class _DummyOrch:
        def __init__(self, cfg: V3Config) -> None:
            captured.append(cfg)

        def run(self, instruction: str) -> dict[str, Any]:
            return {
                "status": "completed",
                "total_cost_usd": 0.0,
                "builder_cost_usd": 0.0,
                "critic_cost_usd": 0.0,
                "total_seconds": 0.1,
                "verify_ok": True,
                "stage5_pub_brief_ok": True,
                "stage5_pub_brief_bytes": 100,
            }

    with mock.patch.object(v3_cli, "V3Orchestrator", _DummyOrch):
        rc1 = v3_cli.main([
            "--instruction-file", str(instr),
            "--app-dir", str(tmp_path / "app1"),
            "--acquire-cache-dir", str(cache_d),
            "--local-data-dir", str(local_d),
        ])
        assert rc1 == 0
        assert captured[-1].acquire_cache_mode == ""
        assert captured[-1].acquire_cache_dir == cache_d.resolve()
        assert captured[-1].local_data_dir == local_d.resolve()

        rc2 = v3_cli.main([
            "--instruction-file", str(instr),
            "--app-dir", str(tmp_path / "app2"),
            "--no-acquire-cache",
        ])
        assert rc2 == 0
        assert captured[-1].acquire_cache_mode == "off"
        assert captured[-1].acquire_cache_dir is None
        assert captured[-1].local_data_dir is None


def test_orchestrator_sealed_cache_isolation_and_local_data_ingest(tmp_path: Path) -> None:
    app_dir = tmp_path / "app"
    log_dir = tmp_path / "logs"
    cache_dir = tmp_path / "shared_cache"
    local_dir = tmp_path / "local_data"
    local_dir.mkdir()
    (local_dir / "prior_survey.csv").write_text("year,value\n2019,10\n", encoding="utf-8")

    events: list[str] = []
    seen_envs: dict[str, dict[str, str]] = {}

    def _fake_ingest(self: EvidenceStore, src_dir: Path, *args: Any, **kwargs: Any) -> list[Any]:
        events.append(f"ingest:{Path(src_dir).resolve()}")
        return []

    def _builder(*, tag: str, prompt: str, resume: bool, budget: float, timeout_s: Any, extra_env: dict[str, str] | None = None) -> dict[str, Any]:
        events.append(f"builder:{tag}")
        seen_envs[tag] = dict(extra_env or {})
        if tag == "stage1_acquire_eda":
            data_d = app_dir / "data_collected"
            data_d.mkdir(parents=True, exist_ok=True)
            (data_d / "series.csv").write_text("year,cases\n2019,10\n2020,20\n2021,30\n", encoding="utf-8")
            (app_dir / "decision_contract.yaml").write_text(
                "question: Synthetic\n"
                "primary_claims:\n  - claim_a\n"
                "holdout_seal:\n  mode: tabular_filter\n"
                "  rules:\n    - glob: series.csv\n      column: year\n      op: '>='\n      value: 2021\n",
                encoding="utf-8",
            )
        return {"rc": 0, "cost_usd": 0.01, "final_text": "ok"}

    critic_envs: dict[str, dict[str, str]] = {}

    def _critic(*, tag: str, prompt: str, images: list[str], timeout_s: Any, budget: float, extra_env: dict[str, str] | None = None) -> dict[str, Any]:
        if extra_env is not None:
            critic_envs[tag] = dict(extra_env)
        if tag == "stage125_data_sufficiency_critic":
            return {
                "rc": 0,
                "cost_usd": 0.01,
                "final_text": json.dumps({
                    "verdict": "REVISE",
                    "summary": "Fetch one missing table.",
                    "critical_issues": [{"id": "DATA-01", "severity": "HIGH", "claim": "missing table", "evidence": "manifest", "fix": "fetch"}],
                }),
            }
        return {"rc": 0, "cost_usd": 0.01, "final_text": json.dumps({"verdict": "PASS", "summary": "ok", "critical_issues": []})}

    def _verify(*, app_dir: Path, stage: str) -> dict[str, Any]:
        return {"ok": True, "hard_failures": [], "hard_codes": [], "warnings": [], "metrics": {"primary_wape": 0.1}}

    cfg = V3Config(
        app_dir=app_dir,
        log_dir=log_dir,
        mode="standard",
        consortium_boxloop=False,
        enable_holdout_seal=True,
        enable_stage125_gate=True,
        acquire_cache_mode="readonly",
        acquire_cache_dir=cache_dir,
        local_data_dir=local_dir,
        allow_unreviewed_publish=True,
    )
    orch = V3Orchestrator(cfg, builder_runner=_builder, critic_runner=_critic, verify_runner=_verify)
    with mock.patch.object(EvidenceStore, "ingest_local_data", _fake_ingest, create=True):
        orch.run("Synthetic commission.")

    # 1. Local data ingest occurred STRICTLY BEFORE stage1_acquire_eda
    assert events[0] == f"ingest:{local_dir.resolve()}"
    assert events[1] == "builder:stage1_acquire_eda"

    # 2. Unsealed Stage 1 & Stage 1.25 received MA_ACQUIRE_CACHE & MA_ACQUIRE_CACHE_DIR
    for s_tag in ("stage1_acquire_eda", "stage125_data_topup"):
        assert seen_envs[s_tag]["MA_ACQUIRE_CACHE"] == "readonly", s_tag
        assert seen_envs[s_tag]["MA_ACQUIRE_CACHE_DIR"] == str(cache_dir.resolve()), s_tag

    # 3. Sealed Stage 2a MUST enforce MA_ACQUIRE_CACHE=off, LOCKED=1, and clear DIR/BLOB env vars
    s2a = seen_envs["stage2a_model_calibrate"]
    assert s2a["MA_ACQUIRE_CACHE"] == "off"
    assert s2a["MA_ACQUIRE_CACHE_LOCKED"] == "1"
    assert s2a["MA_ACQUIRE_CACHE_DIR"] == ""
    assert s2a["MA_ACQUIRE_BLOB_ACCOUNT"] == ""
    assert s2a["MA_ACQUIRE_BLOB_PREFIX"] == ""
    for c_tag, c_env in critic_envs.items():
        if c_tag.startswith("stage2a"):
            assert c_env.get("MA_ACQUIRE_CACHE") == "off", c_tag
            assert c_env.get("MA_ACQUIRE_CACHE_LOCKED") == "1", c_tag

    # 4. Post-unlock Stage 2b (non-Stage-1/1.25) MUST ALSO lock cache off and clear DIR/BLOB env vars
    s2b = seen_envs["stage2b_policy_report"]
    assert s2b["MA_ACQUIRE_CACHE"] == "off"
    assert s2b["MA_ACQUIRE_CACHE_LOCKED"] == "1"
    assert s2b["MA_ACQUIRE_CACHE_DIR"] == ""
    assert s2b["MA_ACQUIRE_BLOB_ACCOUNT"] == ""
    assert s2b["MA_ACQUIRE_BLOB_PREFIX"] == ""

    # 5. Direct helper check for non-Stage-1/1.25 and sealed stages
    cfg_missing = V3Config(app_dir=tmp_path / "app_miss", log_dir=tmp_path / "logs_miss", local_data_dir=tmp_path / "does_not_exist")
    orch_miss = V3Orchestrator(cfg_missing, builder_runner=_builder, critic_runner=_critic, verify_runner=_verify)
    expected_locked = {
        "MA_ACQUIRE_CACHE": "off",
        "MA_ACQUIRE_CACHE_LOCKED": "1",
        "MA_ACQUIRE_CACHE_DIR": "",
        "MA_ACQUIRE_BLOB_ACCOUNT": "",
        "MA_ACQUIRE_BLOB_PREFIX": "",
    }
    assert orch_miss._acquire_cache_stage_env("stage2a_model_calibrate") == expected_locked
    orch_miss._seal_active = True
    sealed_env = orch_miss._acquire_cache_stage_env("stage2a_model_calibrate")
    for k, v in expected_locked.items():
        assert sealed_env[k] == v


def test_dmb_vm_entrypoint_acquire_cache_passthrough(tmp_path: Path) -> None:
    instr = tmp_path / "instruction.md"
    instr.write_text("# Task\n", encoding="utf-8")
    args = vm_ep.parse_args([
        "--instruction-file", str(instr),
        "--task-id", "synthetic-task",
        "--acquire-cache-mode", "readwrite",
        "--acquire-cache-blob-prefix", "cache/shared-v4",
    ])
    env: dict[str, str] = {"MA_STORAGE_ACCOUNT": "acctdemo123"}
    vm_ep.configure_acquire_cache_env(args, env)
    assert env["MA_ACQUIRE_CACHE"] == "readwrite"
    assert env["MA_ACQUIRE_BLOB_PREFIX"] == "cache/shared-v4"
    assert env["MA_ACQUIRE_BLOB_ACCOUNT"] == "acctdemo123"

    # --agent bare skips acquire cache env propagation
    args_bare = vm_ep.parse_args([
        "--instruction-file", str(instr),
        "--task-id", "synthetic-task",
        "--agent", "bare",
        "--acquire-cache-mode", "readwrite",
        "--acquire-cache-blob-prefix", "cache/shared-v4",
    ])
    env_bare: dict[str, str] = {"MA_STORAGE_ACCOUNT": "acctdemo123"}
    vm_ep.configure_acquire_cache_env(args_bare, env_bare)
    assert "MA_ACQUIRE_CACHE" not in env_bare
    assert "MA_ACQUIRE_BLOB_PREFIX" not in env_bare

    args_off = vm_ep.parse_args([
        "--instruction-file", str(instr),
        "--task-id", "synthetic-task",
        "--acquire-cache-mode", "off",
    ])
    cmd_off = vm_ep.build_v3_command(args_off, app_dir=tmp_path / "a", log_dir=tmp_path / "l", state_dir=tmp_path / "s")
    assert "--no-acquire-cache" in cmd_off


def test_cowork_plugin_bundles_acquire_sources_scholarly_and_cache(tmp_path: Path) -> None:
    dist = tmp_path / "dist"
    info = build_cowork_plugin.build_plugin(dist)
    with zipfile.ZipFile(info["plugin_file"]) as zf:
        names = set(zf.namelist())
        assert "skills/policy-modeling/scripts/v3/lib/acquire_sources.py" in names
        assert "skills/policy-modeling/scripts/v3/lib/acquire_scholarly.py" in names
        assert "skills/policy-modeling/scripts/v3/lib/acquire_cache.py" in names

    unpack = tmp_path / "unpacked"
    with zipfile.ZipFile(info["plugin_file"]) as zf:
        zf.extractall(unpack)
    scripts_dir = unpack / "skills" / "policy-modeling" / "scripts"
    cp = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; sys.path.insert(0, sys.argv[1]); import v3.lib.acquire_sources as s, v3.lib.acquire_scholarly as sc; assert len(s.list_vetted_sources()) == 8 and hasattr(sc, 'scholarly_search')",
            str(scripts_dir),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert cp.returncode == 0


def test_python310_ast_compat_and_zero_domain_literals() -> None:
    files_to_check = [
        REPO_ROOT / "v3" / "lib" / "acquire.py",
        REPO_ROOT / "v3" / "lib" / "acquire_scholarly.py",
        REPO_ROOT / "v3" / "lib" / "acquire_sources.py",
        REPO_ROOT / "v3" / "prompts" / "templates.py",
        REPO_ROOT / "v3" / "cli.py",
        REPO_ROOT / "v3" / "orchestrator.py",
        REPO_ROOT / "cloud" / "dmb_vm_entrypoint.py",
        REPO_ROOT / "scripts" / "build_cowork_plugin.py",
        Path(__file__).resolve(),
    ]
    for fp in files_to_check:
        ast.parse(fp.read_text(encoding="utf-8"), filename=str(fp), feature_version=(3, 10))

    forbidden = re.compile(
        r"\b(dengue|malaria|measles|tuberculosis|gonorrhea|gonorrhoeae|lenacapavir|"
        r"nirsevimab|palivizumab|rsvpref|tak-?003|m72|nigeria|ethiopia|pakistan|brazil|"
        r"typhoid|cholera|rabies|chlamydia|mpox|lassa|pertussis|hpv|kerala|colombia|china|sweden)\b",
        re.I,
    )
    for py in sorted((REPO_ROOT / "v3").rglob("*.py")):
        m = forbidden.search(py.read_text(encoding="utf-8"))
        assert m is None, f"Forbidden domain literal {m.group(0)!r} found in {py.relative_to(REPO_ROOT)}"
