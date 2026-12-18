"""Domain-agnostic vetted statistical and public-health API connectors built on EvidenceStore."""
from __future__ import annotations

import hashlib
import json
import os
import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urljoin, urlsplit

from v3.lib import acquire_cache
from v3.lib.acquire import BlindingBlockedError, _clean_text, _make_cache_key

EUROSTAT_SDMX_BASE = "https://ec.europa.eu/eurostat/api/dissemination/sdmx/2.1/data"
ECDC_ATLAS_BASE = "https://atlas.ecdc.europa.eu/public/AtlasService/rest"
ECDC_ATLAS_ENDPOINTS = (
    "GetHealthTopics",
    "GetDatasetsForHealthTopic",
    "GetIndicatorMeasuresForHealthTopicAndDataset",
    "GetMeasureResultsForTimePeriodAndGeoLevel",
)
CDC_ATLASPLUS_URL = "https://gis.cdc.gov/api/AtlasPlus/qtOutputData"
UN_WPP_API_BASE = "https://population.un.org/dataportalapi/api/v1/data"
WHO_GHO_API_BASE = "https://ghoapi.azureedge.net/api"
IARC_GLOBOCAN_BASE = "https://canapi.iarc.who.int/api/globocan/v3"
WHO_IRIS_API_BASE = "https://iris.who.int/server/api"

_ECDC_ENDPOINT_RE = re.compile(r"^(?:post/)?[A-Za-z][A-Za-z0-9_]*$")
_BAD_PATH_CHARS_RE = re.compile(r"[/\\?#\s]")
_UN_WPP_AUTH_MSG = (
    "UN Population Division Data Portal API requires a bearer token "
    "(set MA_UN_WPP_TOKEN / UN_POP_API_TOKEN) or fetch public UN WPP CSV.gz bulk files "
    "directly via store.fetch_url(...)."
)

_VETTED_SOURCES: dict[str, dict[str, str]] = {
    "eurostat_fetch": {
        "method": "GET",
        "base_url": EUROSTAT_SDMX_BASE,
        "notes": "Eurostat Dissemination SDMX 2.1 CSV endpoint with optional filter key and period range.",
    },
    "ecdc_atlas_fetch": {
        "method": "POST/GET",
        "base_url": ECDC_ATLAS_BASE,
        "notes": "ECDC Surveillance Atlas REST JSON service (GetHealthTopics, GetDatasetsForHealthTopic, GetIndicatorMeasuresForHealthTopicAndDataset, GetMeasureResultsForTimePeriodAndGeoLevel).",
    },
    "cdc_atlasplus_fetch": {
        "method": "POST",
        "base_url": CDC_ATLASPLUS_URL,
        "notes": "CDC AtlasPlus JSON-POST tabular export accepting comma-joined VariableIDs and filter fields.",
    },
    "un_wpp_fetch": {
        "method": "GET",
        "base_url": UN_WPP_API_BASE,
        "notes": "UN Population Division Data Portal v1 paginated demographic indicator API (bearer token via MA_UN_WPP_TOKEN / UN_POP_API_TOKEN).",
    },
    "who_wuenic_fetch": {
        "method": "GET",
        "base_url": WHO_GHO_API_BASE,
        "notes": "WHO/UNICEF national immunization coverage estimates via paginated WHO GHO OData API.",
    },
    "iarc_globocan_fetch": {
        "method": "GET",
        "base_url": IARC_GLOBOCAN_BASE,
        "notes": "IARC Global Cancer Observatory REST API (data queries with cancer_code and singular population factsheets, Wayback fallback).",
    },
    "who_iris_search": {
        "method": "GET",
        "base_url": WHO_IRIS_API_BASE,
        "notes": "WHO Institutional Repository for Information Sharing (IRIS) DSpace 7 search for regional surveillance bulletins, weekly epidemiological records, and technical advisory/monitoring PDFs (unauthenticated, resolves PDF bitstreams).",
    },
    "discover_document_links": {
        "method": "GET",
        "base_url": "https://<institutional-portal>",
        "notes": "Harvest resolved PDF/CSV/XLSX/ZIP (and optional figure image) links from institutional bulletin, ministry, or advisory-board HTML index pages with SSRF and blinding guards.",
    },
}


def _safe_filename(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", str(name)).strip("_") or "dataset"


def _validate_path_token(val: Any, name: str) -> str:
    s = str(val if val is not None else "").strip()
    if not s or ".." in s or _BAD_PATH_CHARS_RE.search(s):
        raise ValueError(f"Invalid {name}: {val!r}")
    return s


def _hash8(obj: Any) -> str:
    raw = json.dumps(obj, sort_keys=True, separators=(",", ":"), default=str, ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:8]


def _check_not_blocked(store: Any, label: str, *parts: Any) -> None:
    checker = getattr(store, "_is_blocked", None)
    if callable(checker) and checker(*parts):
        raise BlindingBlockedError(f"Refused fetching blinded/excluded source: {label!r}")


def _response_json(resp: Any) -> Any:
    if hasattr(resp, "json") and callable(resp.json):
        return resp.json()
    raw = getattr(resp, "content", b"")
    if not raw:
        raise ValueError("Empty JSON response body")
    return json.loads(raw.decode("utf-8"))


def _cache_provenance(resp: Any) -> dict[str, Any]:
    fc = bool(getattr(resp, "from_cache", False))
    return {
        "from_cache": fc,
        "cache_tier": str(getattr(resp, "cache_tier", "") or ("l1" if fc else "live")),
        "from_wayback": bool(getattr(resp, "from_wayback", False)),
    }


def _final_url(resp: Any, fallback: str) -> str:
    return str(getattr(resp, "url", "") or fallback)


def eurostat_fetch(
    store: Any,
    dataset_code: str,
    filter_key: str = "",
    *,
    start_period: int | str | None = None,
    end_period: int | str | None = None,
    filename: str | None = None,
    description: str = "",
) -> Path:
    """Fetch a Eurostat Dissemination SDMX 2.1 dataset as SDMX-CSV and save to EvidenceStore."""
    code = _validate_path_token(dataset_code, "dataset_code")
    fkey = str(filter_key or "").strip()
    if fkey:
        if _BAD_PATH_CHARS_RE.search(fkey) or fkey in (".", ".."):
            raise ValueError(f"Invalid filter_key: {filter_key!r}")
    url = f"{EUROSTAT_SDMX_BASE}/{code}/{fkey}" if fkey else f"{EUROSTAT_SDMX_BASE}/{code}"
    params: dict[str, Any] = {"format": "SDMX-CSV"}
    if start_period is not None and str(start_period).strip():
        params["startPeriod"] = str(start_period).strip()
    if end_period is not None and str(end_period).strip():
        params["endPeriod"] = str(end_period).strip()
    fn = filename or _safe_filename(f"eurostat_{code}_{fkey}.csv" if fkey else f"eurostat_{code}.csv")
    desc = description or (f"Eurostat SDMX-CSV dataset {code} ({fkey})" if fkey else f"Eurostat SDMX-CSV dataset {code}")
    _check_not_blocked(store, fn, url, fn, desc, code, fkey)
    resp = store.http_request("GET", url, params=params)
    furl = _final_url(resp, url)
    _check_not_blocked(store, fn, furl)
    return store.save_bytes(fn, resp.content, source="Eurostat Dissemination SDMX 2.1 API", url=furl, description=desc, raw_http=True, http_method="GET", **_cache_provenance(resp))


def ecdc_atlas_fetch(
    store: Any,
    *,
    dataset_id: str | int | None = None,
    health_topic_id: str | int | None = None,
    health_topic: str | int | None = None,
    measure_ids: Sequence[str | int] | str | int | None = None,
    geo_level: str | int | None = None,
    start_time_code: str | int | None = None,
    end_time_code_excl: str | int | None = None,
    endpoint: str = "GetMeasureResultsForTimePeriodAndGeoLevel",
    payload: Mapping[str, Any] | None = None,
    filename: str | None = None,
    description: str = "",
) -> Path:
    """Query the ECDC Surveillance Atlas REST JSON service via POST (/post/<Op>) or GET (/<Op>)."""
    ep = str(endpoint or "").strip().strip("/")
    if not _ECDC_ENDPOINT_RE.fullmatch(ep):
        raise ValueError(f"Invalid ECDC Atlas endpoint: {endpoint!r}")
    if payload is None and ep.startswith("post/"):
        raise ValueError(f"ECDC Atlas endpoint {endpoint!r} requires a POST payload")

    eff_topic = health_topic_id if health_topic_id is not None else health_topic
    topic_str = str(eff_topic).strip() if (eff_topic is not None and str(eff_topic).strip()) else ""
    ds_str = str(dataset_id).strip() if (dataset_id is not None and str(dataset_id).strip()) else ""
    if measure_ids is None:
        measure_str = ""
    elif isinstance(measure_ids, (str, int)):
        measure_str = str(measure_ids).strip()
    else:
        measure_str = ",".join(str(m).strip() for m in measure_ids if str(m).strip())

    hdrs = {"Accept": "application/json"}
    body: dict[str, Any] | None = None
    params: dict[str, Any] = {}
    if payload is not None:
        post_ep = ep if ep.startswith("post/") else f"post/{ep}"
        url = f"{ECDC_ATLAS_BASE}/{post_ep}"
        body = dict(payload)
        if ds_str and not any(k.lower() == "datasetid" for k in body):
            body["datasetId"] = dataset_id
        if topic_str and not any(k.lower() == "healthtopicid" for k in body):
            body["healthTopicId"] = eff_topic
    else:
        url = f"{ECDC_ATLAS_BASE}/{ep}"
        if topic_str:
            params["healthTopicId"] = topic_str
        if ds_str:
            params["datasetId"] = ds_str
        if measure_str:
            params["measureIds"] = measure_str
        if geo_level is not None and str(geo_level).strip():
            params["geoLevel"] = str(geo_level).strip()
        if start_time_code is not None and str(start_time_code).strip():
            params["startTimeCode"] = str(start_time_code).strip()
        if end_time_code_excl is not None and str(end_time_code_excl).strip():
            params["endTimeCodeExcl"] = str(end_time_code_excl).strip()

    ep_slug = ep.replace("/", "_").lower()
    name_parts = ["ecdc_atlas", ep_slug] + [v for v in (topic_str, ds_str) if v]
    if body is not None:
        name_parts.append(_hash8(body))
    elif params:
        name_parts.append(_hash8(params))
    fn = filename or _safe_filename("_".join(name_parts) + ".json")

    meta_bits = [b for b in (f"topic={topic_str}" if topic_str else "", f"dataset={ds_str}" if ds_str else "") if b]
    desc = description or (f"ECDC Surveillance Atlas {ep} ({', '.join(meta_bits)})" if meta_bits else f"ECDC Surveillance Atlas {ep}")
    req_sig = json.dumps(body if body is not None else params, sort_keys=True, default=str)
    _check_not_blocked(store, fn, url, fn, desc, topic_str, ds_str, measure_str, req_sig)

    if body is not None:
        resp = store.http_request("POST", url, json_body=body, headers=hdrs)
        http_method, raw_http = "POST", False
    else:
        resp = store.http_request("GET", url, params=params or None, headers=hdrs)
        http_method, raw_http = "GET", True

    furl = _final_url(resp, url)
    _check_not_blocked(store, fn, furl)
    doc = _response_json(resp)
    if not isinstance(doc, (dict, list)):
        raise RuntimeError(f"Unexpected ECDC Atlas payload from {furl}: expected JSON object or array")
    return store.save_bytes(
        fn, resp.content, source="ECDC Surveillance Atlas REST API", url=furl,
        description=desc, http_method=http_method, raw_http=raw_http, **_cache_provenance(resp),
    )


def cdc_atlasplus_fetch(
    store: Any,
    variable_ids: Sequence[int | str] | str,
    *,
    filename: str | None = None,
    description: str = "",
    extra_form: Mapping[str, Any] | None = None,
) -> Path:
    """POST a JSON query to CDC AtlasPlus qtOutputData, validate JSON, and save to EvidenceStore."""
    tokens = (
        [tok.strip() for tok in variable_ids.split(",") if tok.strip()]
        if isinstance(variable_ids, str)
        else [str(v).strip() for v in variable_ids if str(v).strip()]
    )
    if not tokens:
        raise ValueError("variable_ids must contain at least one ID")
    var_str = ",".join(tokens)
    form_data: dict[str, Any] = {str(k): v for k, v in (extra_form or {}).items()}
    form_data["VariableIDs"] = var_str
    fn = filename or _safe_filename(f"cdc_atlasplus_{_safe_filename(var_str.replace(',', '_'))[:40]}_{_hash8(form_data)}.json")
    desc = description or f"CDC AtlasPlus qtOutputData (VariableIDs={var_str})"
    _check_not_blocked(store, fn, CDC_ATLASPLUS_URL, fn, desc, json.dumps(form_data, sort_keys=True, default=str))
    resp = store.http_request("POST", CDC_ATLASPLUS_URL, json_body=form_data, headers={"Accept": "application/json"})
    furl = _final_url(resp, CDC_ATLASPLUS_URL)
    _check_not_blocked(store, fn, furl)
    doc = _response_json(resp)
    if not isinstance(doc, dict):
        raise RuntimeError("Unexpected CDC AtlasPlus payload: expected JSON object")
    return store.save_bytes(
        fn, resp.content, source="CDC AtlasPlus API", url=furl,
        description=desc, http_method="POST", raw_http=False, **_cache_provenance(resp),
    )


def un_wpp_fetch(
    store: Any,
    indicator_id: int | str,
    location_id: int | str,
    *,
    start_year: int = 1950,
    end_year: int = 2100,
    max_pages: int = 50,
    token: str | None = None,
    filename: str | None = None,
    description: str = "",
) -> list[dict[str, Any]]:
    """Paginate UN Population Division Data Portal v1 indicator rows with bearer auth, SSRF guard, and canonical dedup."""
    ind = _validate_path_token(indicator_id, "indicator_id")
    loc = _validate_path_token(location_id, "location_id")
    if int(start_year) > int(end_year):
        raise ValueError(f"start_year ({start_year}) must be <= end_year ({end_year})")
    if int(max_pages) < 1:
        raise ValueError("max_pages must be >= 1")

    eff_token = (
        token
        if token is not None
        else (
            os.environ.get("MA_UN_WPP_TOKEN")
            or os.environ.get("UN_POP_API_TOKEN")
            or os.environ.get("UN_WPP_API_TOKEN")
            or ""
        )
    ).strip()
    if not eff_token:
        raise RuntimeError(_UN_WPP_AUTH_MSG)

    base_url = f"{UN_WPP_API_BASE}/indicators/{ind}/locations/{loc}/start/{int(start_year)}/end/{int(end_year)}"
    fn = filename or _safe_filename(f"un_wpp_{ind}_{loc}_{int(start_year)}_{int(end_year)}.json")
    desc = description or f"UN WPP indicator {ind} for location {loc} ({int(start_year)}-{int(end_year)})"
    _check_not_blocked(store, fn, base_url, fn, desc)

    expected_netloc = urlsplit(UN_WPP_API_BASE).netloc.lower()
    headers = {"Authorization": f"Bearer {eff_token}", "Accept": "application/json"}
    merged: list[dict[str, Any]] = []
    cur_url: str | None = base_url
    cur_params: dict[str, Any] | None = None
    visited: set[str] = set()
    first_url, pages_fetched = base_url, 0
    upstream_total_pages: Any = None
    upstream_total_records: Any = None
    more_pages_remain = False

    for page_idx in range(1, int(max_pages) + 1):
        if cur_url is None:
            break
        vkey = acquire_cache.make_cache_key("GET", cur_url, cur_params)
        if vkey in visited:
            break
        visited.add(vkey)
        _check_not_blocked(store, fn, cur_url)
        try:
            resp = store.http_request("GET", cur_url, params=cur_params, headers=headers)
            if int(getattr(resp, "status_code", 200)) == 401:
                raise RuntimeError(_UN_WPP_AUTH_MSG)
        except BlindingBlockedError:
            raise
        except Exception as exc:
            status = getattr(getattr(exc, "response", None), "status_code", None)
            if status == 401 or re.search(r"\b401\b", str(exc)):
                raise RuntimeError(_UN_WPP_AUTH_MSG) from exc
            raise
        furl = _final_url(resp, cur_url)
        _check_not_blocked(store, fn, furl)
        if page_idx == 1:
            first_url = furl
        pages_fetched += 1
        doc = _response_json(resp)
        if isinstance(doc, list):
            merged.extend(r for r in doc if isinstance(r, dict))
            break
        if not isinstance(doc, dict):
            raise RuntimeError(f"Unexpected UN WPP payload from {furl}: expected JSON object or array")
        if upstream_total_pages is None:
            upstream_total_pages = doc.get("pages") if doc.get("pages") is not None else doc.get("totalPages")
        if upstream_total_records is None:
            for rk in ("total", "totalRecords", "recordCount"):
                if doc.get(rk) is not None:
                    upstream_total_records = doc.get(rk)
                    break
        merged.extend(r for r in (doc.get("data") or []) if isinstance(r, dict))

        next_url: str | None = None
        next_params: dict[str, Any] | None = None
        nxt = doc.get("nextPage")
        if isinstance(nxt, str) and nxt.strip():
            cand = urljoin(furl, nxt.strip())
            sp = urlsplit(cand)
            if sp.scheme.lower() != "https" or sp.netloc.lower() != expected_netloc:
                raise ValueError(f"Refused untrusted UN WPP nextPage origin: {cand!r}")
            next_url, next_params = cand, None
        else:
            cur_page = doc.get("pageNumber")
            total_pages = doc.get("pages") if doc.get("pages") is not None else doc.get("totalPages")
            try:
                if cur_page is not None and total_pages is not None and int(cur_page) < int(total_pages):
                    next_url, next_params = base_url, {"pageNumber": int(cur_page) + 1}
            except (TypeError, ValueError):
                pass

        if next_url is None:
            break
        next_key = acquire_cache.make_cache_key("GET", next_url, next_params)
        if next_key in visited:
            break
        if page_idx >= int(max_pages):
            more_pages_remain = True
            break
        cur_url, cur_params = next_url, next_params

    combined = {
        "indicator_id": ind,
        "location_id": loc,
        "start_year": int(start_year),
        "end_year": int(end_year),
        "pages_fetched": pages_fetched,
        "total_pages": upstream_total_pages,
        "total_records": upstream_total_records,
        "truncated": bool(more_pages_remain),
        "n_rows": len(merged),
        "data": merged,
    }
    store.save_bytes(
        fn,
        json.dumps(combined, indent=2).encode("utf-8"),
        source="UN Population Division Data Portal API (WPP)",
        url=first_url,
        description=desc,
        raw_http=False,
        http_method="GET",
    )
    return merged


def who_wuenic_fetch(
    store: Any,
    iso3: str,
    *,
    indicator_code: str = "WHS4_100",
    filename: str | None = None,
    description: str = "",
) -> list[dict[str, Any]]:
    """Fetch WHO/UNICEF immunization coverage indicator via paginated EvidenceStore.who_gho_fetch."""
    iso = _validate_path_token(iso3, "iso3").upper()
    code = _validate_path_token(indicator_code, "indicator_code")
    fn = filename or _safe_filename(f"who_wuenic_{code}_{iso}.json")
    desc = description or f"WHO/UNICEF WUENIC indicator {code} for {iso}"
    return store.who_gho_fetch(code, country_iso3=iso, filename=fn, description=desc)


def iarc_globocan_fetch(
    store: Any,
    population_code: int | str,
    *,
    cancer_code: int | str | None = None,
    data_version: str = "2024",
    mode: str = "rate",
    sex: int = 0,
    metric: str = "0_1",
    ages_group: str = "0_17",
    filename: str | None = None,
    description: str = "",
) -> Path:
    """Fetch IARC Global Cancer Observatory API data or population factsheet with Wayback fallback and JSON validation."""
    pop = _validate_path_token(population_code, "population_code")
    ver = _validate_path_token(data_version, "data_version")
    m = _validate_path_token(mode, "mode").lower()
    met = _validate_path_token(metric, "metric")
    ages = str(ages_group or "").strip()
    cc = _validate_path_token(cancer_code, "cancer_code") if (cancer_code is not None and str(cancer_code).strip()) else None

    if m == "factsheet":
        if cc is not None:
            raise ValueError("GLOBOCAN factsheet endpoint does not accept cancer_code; use mode='rate' or 'count' for cancer-specific queries")
        url = f"{IARC_GLOBOCAN_BASE}/{ver}/factsheet/population/{pop}/"
        params: dict[str, Any] | None = None
    else:
        if cc is None:
            raise ValueError("GLOBOCAN data queries require cancer_code")
        url = f"{IARC_GLOBOCAN_BASE}/{ver}/data/{m}/{met}/{int(sex)}/{pop}/{cc}/"
        params = {"ages_group": ages} if ages else None

    sfx = _hash8((int(sex), met, ages))
    fn = filename or _safe_filename(f"iarc_globocan_{ver}_{m}_{pop}" + (f"_{cc}" if cc else "") + f"_{sfx}.json")
    desc = description or f"IARC GLOBOCAN v{ver} {m} for population {pop}" + (f" (code {cc})" if cc else "")
    _check_not_blocked(store, fn, url, fn, desc, pop, cc)
    resp = store.http_request("GET", url, params=params, wayback_fallback=True)
    furl = _final_url(resp, url)
    _check_not_blocked(store, fn, furl)
    doc = _response_json(resp)
    if not isinstance(doc, dict) or not isinstance(doc.get("dataset"), list) or len(doc["dataset"]) == 0:
        raise RuntimeError(f"Empty or invalid IARC GLOBOCAN dataset response from {furl}")
    return store.save_bytes(
        fn, resp.content, source="IARC Global Cancer Observatory API", url=furl,
        description=desc, raw_http=True, http_method="GET", **_cache_provenance(resp),
    )


def who_gho_search(store: Any, keyword: str, top: int = 25) -> list[dict[str, str]]:
    kw = keyword.replace("'", "''")
    doc = store.http_request(
        "GET", f"{WHO_GHO_API_BASE}/Indicator",
        params={"$filter": f"contains(IndicatorName,'{kw}')", "$top": str(top)},
    ).json()
    vals = doc.get("value") if isinstance(doc, Mapping) else []
    return [
        {"code": str(v.get("IndicatorCode") or ""), "name": str(v.get("IndicatorName") or "")}
        for v in (vals or []) if isinstance(v, Mapping)
    ]


def who_gho_fetch(
    store: Any, indicator_code: str, *, country_iso3: str | None = None,
    filename: str | None = None, description: str = "", max_pages: int = 50,
) -> list[dict[str, Any]]:
    """Fetch WHO GHO OData indicator across all @odata.nextLink pages with parse-before-save."""
    if int(max_pages) < 1:
        raise ValueError(f"max_pages must be >= 1, got {max_pages!r}")
    code = _validate_path_token(indicator_code, "indicator_code")
    iso = str(country_iso3).strip().upper() if (country_iso3 is not None and str(country_iso3).strip()) else None
    fn = filename or _safe_filename(f"who_gho_{code}_{iso or 'ALL'}.json")
    desc = description or f"WHO GHO indicator {code} ({iso or 'ALL'})"
    _check_not_blocked(store, fn, code, iso, fn, desc)

    cur_url = f"{WHO_GHO_API_BASE}/{code}"
    cur_params: dict[str, Any] | None = {"$filter": f"SpatialDim eq '{iso.replace(chr(39), chr(39) * 2)}'"} if iso else None
    visited: set[str] = set()
    all_rows: list[dict[str, Any]] = []
    pages_fetched, truncated, first_resp, first_url = 0, False, None, cur_url

    for _ in range(int(max_pages)):
        vkey = _make_cache_key("GET", cur_url, params=cur_params)
        if vkey in visited:
            break
        visited.add(vkey)
        r = store.http_request("GET", cur_url, params=cur_params)
        doc = _response_json(r)
        if not isinstance(doc, Mapping) or not isinstance(doc.get("value"), list):
            raise RuntimeError(f"Unexpected WHO GHO payload for {code}: expected JSON object with 'value' list")
        furl = _final_url(r, cur_url)
        if pages_fetched == 0:
            first_resp, first_url = r, furl
        pages_fetched += 1
        all_rows.extend(doc["value"])
        nxt = doc.get("@odata.nextLink")
        if isinstance(nxt, str) and nxt.strip():
            next_url = urljoin(furl, nxt.strip())
            sp = urlsplit(next_url)
            if sp.scheme.lower() != "https" or (sp.hostname or "").lower() != "ghoapi.azureedge.net":
                raise ValueError(f"Refused untrusted WHO GHO @odata.nextLink origin: {next_url!r}")
            if pages_fetched >= int(max_pages):
                truncated = True
                break
            cur_url, cur_params = next_url, None
            continue
        break

    if pages_fetched == 1 and not truncated and first_resp is not None:
        store.save_bytes(fn, first_resp.content, source="WHO Global Health Observatory OData API", url=first_url, description=desc, raw_http=True, **_cache_provenance(first_resp))
    else:
        merged = {"indicator_code": code, "country_iso3": iso, "pages_fetched": pages_fetched, "truncated": truncated, "value": all_rows}
        store.save_bytes(fn, json.dumps(merged, indent=2).encode("utf-8"), source="WHO Global Health Observatory OData API", url=first_url, description=desc, raw_http=False, **(_cache_provenance(first_resp) if first_resp is not None else {}))
    return all_rows


def world_bank_fetch(
    store: Any, iso3: str, indicator_code: str, *, filename: str | None = None, description: str = "",
) -> dict[int, float]:
    iso = _validate_path_token(iso3, "iso3")
    code = _validate_path_token(indicator_code, "indicator_code")
    fn = filename or _safe_filename(f"wb_{code}_{iso}.json")
    desc = description or f"World Bank {code} for {iso}"
    _check_not_blocked(store, fn, iso, code, fn, desc)
    url = f"https://api.worldbank.org/v2/country/{iso}/indicator/{code}"
    r = store.http_request("GET", url, params={"format": "json", "per_page": "1000"})
    j = _response_json(r)
    if not isinstance(j, list) or len(j) < 2 or (isinstance(j[0], Mapping) and "message" in j[0]) or (j[1] is not None and not isinstance(j[1], list)):
        raise RuntimeError(f"Unexpected World Bank WDI payload for {iso}/{code}")
    store.save_bytes(fn, r.content, source="World Bank WDI API", url=_final_url(r, url), description=desc, raw_http=True, **_cache_provenance(r))
    out: dict[int, float] = {}
    for row in (j[1] or []):
        if isinstance(row, Mapping) and row.get("value") is not None and row.get("date"):
            try:
                out[int(row["date"])] = float(row["value"])
            except (TypeError, ValueError):
                pass
    return out


def dhs_search_indicators(store: Any, keyword: str, max_results: int = 30, *, max_pages: int = 20) -> list[dict[str, str]]:
    kw, hits, total_pages = keyword.lower(), [], 1
    for page_num in range(1, max(1, int(max_pages)) + 1):
        doc = store.http_request(
            "GET", "https://api.dhsprogram.com/rest/dhs/indicators",
            params={"returnFields": "IndicatorId,Label,Definition", "perpage": "2000", "page": str(page_num)},
        ).json()
        if not isinstance(doc, Mapping):
            raise RuntimeError("Unexpected DHS indicators payload: expected JSON object")
        if page_num == 1:
            try:
                total_pages = max(1, int(float(doc.get("TotalPages") or 1)))
            except (TypeError, ValueError):
                total_pages = 1
        rows = doc.get("Data") or []
        if not isinstance(rows, list) or not rows:
            break
        for row in rows:
            if not isinstance(row, Mapping):
                continue
            lbl, defn = str(row.get("Label") or ""), str(row.get("Definition") or "")
            if kw in lbl.lower() or kw in defn.lower():
                hits.append({"id": str(row.get("IndicatorId") or ""), "label": lbl})
                if len(hits) >= max_results:
                    return hits
        if page_num >= total_pages:
            break
    return hits


def dhs_fetch(
    store: Any, country_ids: str, indicator_ids: str, *, breakdown: str = "all",
    filename: str | None = None, description: str = "", max_pages: int = 50,
) -> list[dict[str, Any]]:
    """Fetch all paginated DHS Indicator API pages (up to max_pages * 1000 rows) and save merged JSON."""
    if int(max_pages) < 1:
        raise ValueError(f"max_pages must be >= 1, got {max_pages!r}")
    eff_b = str(breakdown or "all").strip().lower()
    _check_not_blocked(store, str(indicator_ids), country_ids, indicator_ids, filename, description)

    url = "https://api.dhsprogram.com/rest/dhs/data"
    params = {"countryIds": country_ids, "indicatorIds": indicator_ids, "breakdown": eff_b, "perPage": "1000", "page": "1"}
    r = store.http_request("GET", url, params=params)
    j1 = _response_json(r)
    if not isinstance(j1, Mapping) or not isinstance(j1.get("Data") or [], list):
        raise RuntimeError("Unexpected DHS data payload: expected JSON object with 'Data' list")
    page_rows = list(j1.get("Data") or [])
    if not page_rows and eff_b == "subnational":
        eff_b = "all"
        params = {**params, "breakdown": eff_b, "page": "1"}
        r = store.http_request("GET", url, params=params)
        j1 = _response_json(r)
        if not isinstance(j1, Mapping) or not isinstance(j1.get("Data") or [], list):
            raise RuntimeError("Unexpected DHS fallback payload: expected JSON object with 'Data' list")
        page_rows = list(j1.get("Data") or [])

    raw_tp = j1.get("TotalPages")
    try:
        total_pages = max(1, int(float(raw_tp))) if raw_tp is not None else 1
    except (TypeError, ValueError):
        total_pages = 1
    record_count = j1.get("RecordCount")
    all_rows: list[dict[str, Any]] = list(page_rows)
    pages_fetched, cap, omitted_tp, truncated, next_page = 1, int(max_pages), raw_tp in (None, "", 0, 1, "1"), False, 2

    while (next_page <= total_pages) or (omitted_tp and len(page_rows) == 1000):
        if next_page > cap:
            truncated = True
            break
        jp = _response_json(store.http_request("GET", url, params={**params, "page": str(next_page)}))
        if not isinstance(jp, Mapping) or not isinstance(jp.get("Data") or [], list):
            raise RuntimeError(f"Unexpected DHS page {next_page} payload")
        more = list(jp.get("Data") or [])
        if not more:
            break
        pages_fetched += 1
        all_rows.extend(more)
        if jp.get("TotalPages") is not None:
            try:
                total_pages = max(total_pages, int(float(jp["TotalPages"])))
            except (TypeError, ValueError):
                pass
        total_pages = max(total_pages, pages_fetched)
        page_rows, next_page = more, next_page + 1
        if next_page > total_pages and not (omitted_tp and len(more) == 1000):
            break
    if pages_fetched < total_pages:
        truncated = True

    combined = {
        "RecordCount": record_count, "TotalPages": total_pages, "PagesFetched": pages_fetched,
        "TotalRecords": len(all_rows), "Truncated": bool(truncated), "Data": all_rows,
    }
    fn = filename or _safe_filename(f"dhs_{country_ids}_{indicator_ids}_{eff_b}.json")
    desc = description or f"DHS {indicator_ids} for {country_ids} ({eff_b}; {len(all_rows)} rows, {pages_fetched}/{total_pages} pages)"
    store.save_bytes(fn, json.dumps(combined, indent=2).encode("utf-8"), source="DHS Program Indicator API", url=_final_url(r, url), description=desc, raw_http=False, **_cache_provenance(r))
    return all_rows


def hdx_search(store: Any, query: str, *, rows: int = 15, save_filename: str | None = None) -> list[dict[str, Any]]:
    """Query HDX CKAN API for open tabular datasets (blinded in memory; uncached; isolated outside data_dir)."""
    r = store.http_request("GET", "https://data.humdata.org/api/3/action/package_search", params={"q": query, "rows": str(rows)}, use_cache=False, _ignore_query_in_resp_url=True)
    cleaned: list[dict[str, Any]] = []
    for pkg in (((r.json() or {}).get("result") or {}).get("results") or []):
        if not isinstance(pkg, dict):
            continue
        title, notes_full = _clean_text(pkg.get("title")), _clean_text(pkg.get("notes"))
        org, pkg_name = _clean_text((pkg.get("organization") or {}).get("title")), str(pkg.get("name") or "")
        if store._is_blocked(title, notes_full, org, pkg_name, pkg.get("id")):
            continue
        resources = [
            {"name": rname, "format": str(res.get("format") or "").upper(), "url": rurl, "last_modified": res.get("last_modified"), "size": res.get("size")}
            for res in (pkg.get("resources") or [])
            if isinstance(res, dict) and (rurl := str(res.get("url") or res.get("download_url") or "").strip())
            and not store._is_blocked((rname := _clean_text(res.get("name"))), rurl, res.get("description"))
        ]
        cleaned.append({
            "id": str(pkg.get("id") or ""), "name": pkg_name, "title": title, "organization": org,
            "dataset_date": str(pkg.get("dataset_date") or ""), "last_modified": pkg.get("metadata_modified"),
            "notes": notes_full[:600], "resources": resources,
        })
    if save_filename:
        store._write_search_cache(save_filename, query, cleaned)
    return cleaned


def zenodo_search(
    store: Any, query: str, *, size: int = 15, record_type: str | None = "dataset", save_filename: str | None = None,
) -> list[dict[str, Any]]:
    """Query Zenodo REST API for open peer-reviewed datasets (blinded in memory; uncached; isolated outside data_dir)."""
    params = {"q": query, "size": str(size), **({"type": str(record_type)} if record_type else {})}
    r = store.http_request("GET", "https://zenodo.org/api/records", params=params, use_cache=False, _ignore_query_in_resp_url=True)
    cleaned: list[dict[str, Any]] = []
    for hit in (((r.json() or {}).get("hits") or {}).get("hits") or []):
        if not isinstance(hit, dict):
            continue
        meta = hit.get("metadata") if isinstance(hit.get("metadata"), dict) else {}
        title, desc_full = _clean_text(meta.get("title")), _clean_text(meta.get("description"))
        doi = str(hit.get("doi") or meta.get("doi") or "")
        creators = "; ".join(_clean_text(c.get("name")) for c in (meta.get("creators") or []) if isinstance(c, dict))
        if store._is_blocked(title, desc_full, creators, doi, hit.get("id")):
            continue
        files = [
            {"filename": fkey, "size": fobj.get("size"), "checksum": fobj.get("checksum"), "url": dl_url}
            for fobj in (hit.get("files") or [])
            if isinstance(fobj, dict) and (dl_url := str(((fobj.get("links") or {}).get("self")) or "").strip())
            and not store._is_blocked((fkey := str(fobj.get("key") or "").strip()), dl_url)
        ]
        links = hit.get("links") or {}
        cleaned.append({
            "id": str(hit.get("id") or ""), "doi": doi, "title": title, "creators": creators,
            "publication_date": str(meta.get("publication_date") or ""), "license": str(((meta.get("license") or {}).get("id")) or ""),
            "html_url": str(links.get("self_html") or links.get("html") or ""), "description": desc_full[:600], "files": files,
        })
    if save_filename:
        store._write_search_cache(save_filename, query, cleaned)
    return cleaned


def _extract_years(val: str) -> list[int]:
    return [int(y) for y in re.findall(r"\b((?:19|20)\d{2})\b", str(val or ""))]


def _is_iris_api_url(url: str) -> bool:
    sp = urlsplit(str(url or "").strip())
    return sp.scheme.lower() == "https" and (sp.hostname or "").lower() == "iris.who.int"


def who_iris_search(
    store: Any,
    query: str,
    *,
    size: int = 10,
    before_year: int | None = None,
    after_year: int | None = None,
    resolve_pdfs: bool = True,
    max_pdf_lookups: int = 8,
    save_filename: str | None = None,
) -> list[dict[str, Any]]:
    """Query WHO IRIS DSpace 7 API for technical reports, advisory meetings, and regional bulletins (blinded in memory)."""
    q_str = str(query)
    _check_not_blocked(store, q_str, unquote(q_str))
    n_req = max(1, min(int(size), 50))
    r = store.http_request(
        "GET",
        f"{WHO_IRIS_API_BASE}/discover/search/objects",
        params={"query": q_str, "size": str(n_req), "dsoType": "ITEM"},
        use_cache=False,
        _ignore_query_in_resp_url=True,
    )
    payload = _response_json(r)
    objs = (((payload.get("_embedded") or {}).get("searchResult") or {}).get("_embedded") or {}).get("objects") or []
    cleaned: list[dict[str, Any]] = []
    pdf_lookups = 0
    _doc_exts = (".pdf", ".csv", ".xlsx", ".xls", ".zip")

    for obj in objs:
        if not isinstance(obj, dict):
            continue
        item = (obj.get("_embedded") or {}).get("indexableObject")
        if not isinstance(item, dict):
            continue
        md = item.get("metadata") if isinstance(item.get("metadata"), dict) else {}

        def _md_all(*keys: str) -> list[str]:
            vals_out: list[str] = []
            for k in keys:
                vals = md.get(k)
                if isinstance(vals, list):
                    for entry in vals:
                        if isinstance(entry, dict) and entry.get("value"):
                            vals_out.append(_clean_text(entry["value"]))
            return vals_out

        def _md_first(*keys: str) -> str:
            vals = _md_all(*keys)
            return vals[0] if vals else ""

        title = _md_first("dc.title")
        date_vals = _md_all("dc.date.issued", "dc.date.available")
        date_str = date_vals[0] if date_vals else ""
        pub_years = _extract_years(" ".join(date_vals))
        pub_year = max(pub_years) if pub_years else None
        if before_year is not None and (not pub_years or max(pub_years) > int(before_year)):
            continue
        if after_year is not None and (not pub_years or min(pub_years) < int(after_year)):
            continue
        handle_url = _md_first("dc.identifier.uri")
        abstract = _md_first("dc.description.abstract", "dc.description")
        uuid = str(item.get("uuid") or "").strip()
        blind_fields = _md_all(
            "dc.title", "dc.title.alternative", "dc.contributor.author",
            "dc.identifier.uri", "dc.identifier.doi", "dc.description.abstract", "dc.description",
        )
        blind_fields.extend([uuid, unquote(handle_url)])
        if store._is_blocked(*blind_fields):
            continue

        valid_uuid = ""
        if uuid and ".." not in uuid:
            try:
                valid_uuid = _validate_path_token(uuid, "iris_uuid")
            except ValueError:
                valid_uuid = ""

        pdf_files: list[dict[str, Any]] = []
        item_blocked = False
        if resolve_pdfs and valid_uuid and pdf_lookups < max(0, int(max_pdf_lookups)):
            pdf_lookups += 1
            try:
                rb = store.http_request(
                    "GET", f"{WHO_IRIS_API_BASE}/core/items/{valid_uuid}/bundles",
                    use_cache=False, _ignore_query_in_resp_url=True,
                )
                bundles = ((_response_json(rb).get("_embedded") or {}).get("bundles")) or []
                for b in bundles:
                    if not isinstance(b, dict) or str(b.get("name") or "").upper() != "ORIGINAL":
                        continue
                    raw_href = str(((b.get("_links") or {}).get("bitstreams") or {}).get("href") or "").strip()
                    if not raw_href:
                        continue
                    bs_href = urljoin(WHO_IRIS_API_BASE + "/", raw_href)
                    if not (_is_iris_api_url(bs_href) and bs_href.startswith(WHO_IRIS_API_BASE + "/")):
                        continue
                    rbs = store.http_request("GET", bs_href, use_cache=False, _ignore_query_in_resp_url=True)
                    bitstreams = ((_response_json(rbs).get("_embedded") or {}).get("bitstreams")) or []
                    for bs in bitstreams:
                        if not isinstance(bs, dict):
                            continue
                        bname = str(bs.get("name") or "").strip()
                        raw_burl = str(((bs.get("_links") or {}).get("content") or {}).get("href") or "").strip()
                        if not raw_burl:
                            continue
                        burl = urljoin(WHO_IRIS_API_BASE + "/", raw_burl)
                        if not _is_iris_api_url(burl):
                            continue
                        mime = str(bs.get("mimeType") or bs.get("format") or "").lower()
                        if not (bname.lower().endswith(_doc_exts) or "pdf" in mime):
                            continue
                        if store._is_blocked(bname, burl, unquote(burl)):
                            continue
                        pdf_files.append({"filename": bname, "url": burl, "size": bs.get("sizeBytes")})
                    break
            except BlindingBlockedError:
                item_blocked = True
            except Exception:
                pass
        if item_blocked:
            continue

        cleaned.append({
            "uuid": valid_uuid or uuid,
            "title": title,
            "date": date_str,
            "year": pub_year,
            "handle_url": handle_url,
            "abstract": abstract[:600],
            "files": pdf_files,
        })

    if save_filename:
        store._write_search_cache(save_filename, q_str, cleaned)
    return cleaned


def _unwrap_wayback_base_url(url: str, fallback: str) -> str:
    sp = urlsplit(str(url or "").strip())
    if (sp.hostname or "").lower() == "web.archive.org":
        m = re.match(r"^/web/\d+[a-z_]*/(https?://.+)$", sp.path + (f"?{sp.query}" if sp.query else ""), re.I)
        if m:
            return m.group(1)
        return fallback
    return url


def discover_document_links(
    store: Any,
    page_url: str,
    *,
    extensions: Sequence[str] = (".pdf", ".csv", ".xlsx", ".xls", ".zip"),
    filter_regex: str | None = None,
    include_images: bool = False,
    wayback_fallback: bool = True,
    max_links: int = 50,
) -> list[dict[str, str]]:
    """Harvest resolved document (PDF/CSV/XLSX/ZIP) and optional figure-image links from an institutional HTML page."""
    from html.parser import HTMLParser

    _check_not_blocked(store, page_url, unquote(page_url))
    r = store.http_request("GET", page_url, wayback_fallback=wayback_fallback, use_cache=False)
    raw_base = _final_url(r, page_url)
    base_url = _unwrap_wayback_base_url(raw_base, page_url) if (getattr(r, "from_wayback", False) or "web.archive.org" in raw_base.lower()) else raw_base
    html_text = r.text if hasattr(r, "text") else getattr(r, "content", b"").decode("utf-8", errors="replace")

    want_exts = tuple(str(e).strip().lower() for e in extensions if str(e).strip())
    img_exts = (".png", ".jpg", ".jpeg", ".svg", ".webp", ".gif")
    pat = re.compile(filter_regex, re.I) if filter_regex else None

    class _DocLinkParser(HTMLParser):
        def __init__(self) -> None:
            super().__init__()
            self.raw_links: list[tuple[str, str, str]] = []
            self.title_parts: list[str] = []
            self.text_parts: list[str] = []
            self._skip_depth = 0
            self._in_title = False
            self._cur_href: str | None = None
            self._cur_text: list[str] = []

        def _flush_anchor(self) -> None:
            if self._cur_href is not None:
                self.raw_links.append(("a", self._cur_href, _clean_text(" ".join(self._cur_text))))
                self._cur_href = None
                self._cur_text = []

        def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
            t = tag.lower()
            if t in ("script", "style", "noscript"):
                self._skip_depth += 1
                return
            if self._skip_depth:
                return
            amap = {k.lower(): (v or "") for k, v in attrs}
            if t == "title":
                self._in_title = True
            elif t == "a" and amap.get("href"):
                self._flush_anchor()
                self._cur_href = amap["href"].strip()
                self._cur_text = [x for x in (amap.get("title"), amap.get("aria-label")) if x]
            elif include_images and t == "img":
                src = (amap.get("src") or amap.get("data-src") or "").strip()
                if src:
                    self.raw_links.append(("img", src, _clean_text(amap.get("alt") or amap.get("title") or "")))

        def handle_data(self, data: str) -> None:
            if self._skip_depth:
                return
            if self._in_title:
                self.title_parts.append(data)
            elif len(self.text_parts) < 400 and data.strip():
                self.text_parts.append(data.strip())
            if self._cur_href is not None:
                self._cur_text.append(data)

        def handle_endtag(self, tag: str) -> None:
            t = tag.lower()
            if t in ("script", "style", "noscript"):
                self._skip_depth = max(0, self._skip_depth - 1)
                return
            if t == "title":
                self._in_title = False
            elif t == "a":
                self._flush_anchor()

        def close(self) -> None:
            self._flush_anchor()
            super().close()

    parser = _DocLinkParser()
    parser.feed(html_text)
    parser.close()

    page_title = _clean_text(" ".join(parser.title_parts))
    page_body = _clean_text(" ".join(parser.text_parts))[:4000]
    _check_not_blocked(store, page_url, page_title, page_body)

    out: list[dict[str, str]] = []
    seen: set[str] = set()
    for tag, raw_u, text in parser.raw_links:
        if not raw_u or raw_u.startswith("#"):
            continue
        abs_u = urljoin(base_url, raw_u)
        sp = urlsplit(abs_u)
        if (sp.scheme or "").lower() not in ("http", "https"):
            continue
        try:
            acquire_cache._assert_safe_fetch_url(abs_u)
        except Exception:
            continue
        if abs_u in seen:
            continue
        path_low = (sp.path or "").lower()
        allowed = img_exts if tag == "img" else want_exts
        matched_ext = next((ext for ext in allowed if path_low.endswith(ext)), "")
        if not matched_ext:
            continue
        if pat is not None and not (pat.search(abs_u) or pat.search(text)):
            continue
        if store._is_blocked(abs_u, unquote(abs_u), text):
            continue
        seen.add(abs_u)
        out.append({"url": abs_u, "text": text[:200], "extension": matched_ext, "tag": tag})
        if len(out) >= max(1, int(max_links)):
            break
    return out


def list_vetted_sources() -> dict[str, dict[str, str]]:
    """Return a copy of the vetted primary-source API connector catalog."""
    return {name: dict(meta) for name, meta in _VETTED_SOURCES.items()}


def acquire_batch(
    store: Any,
    tasks: Any,
    *,
    max_workers: int = 8,
) -> list[dict[str, Any]]:
    """Execute independent EvidenceStore fetch/search tasks concurrently in deterministic order."""
    import concurrent.futures

    allowed_methods = {
        "fetch_url", "fetch_json", "fetch_csv", "fetch_pdf_text",
        "epmc_search", "epmc_fetch_fulltext_tables", "openalex_search", "unpaywall_lookup",
        "preprint_search", "scholarly_search", "fetch_oa_fulltext", "crossref_verify_doi",
        "eurostat_fetch", "who_gho_search", "who_gho_fetch", "world_bank_fetch",
        "dhs_search_indicators", "dhs_fetch", "hdx_search", "zenodo_search",
        "ecdc_atlas_fetch", "cdc_atlasplus_fetch", "un_wpp_fetch", "who_wuenic_fetch",
        "iarc_globocan_fetch", "who_iris_search", "discover_document_links",
    }
    task_list = list(tasks)
    if not task_list:
        return []

    def _exec_one(idx: int, spec: Any) -> tuple[int, dict[str, Any]]:
        name = str(spec.get("name") or f"task_{idx}")
        try:
            fn = spec.get("fn")
            if fn is None:
                mname = str(spec.get("method") or "").strip()
                if mname not in allowed_methods:
                    raise ValueError(f"Unsupported EvidenceStore batch method: {mname!r}")
                fn = getattr(store, mname)
            if not callable(fn):
                raise TypeError(f"Batch task {name!r} callable is not callable")
            res = fn(*list(spec.get("args") or ()), **dict(spec.get("kwargs") or {}))
            return idx, {"name": name, "ok": True, "result": res, "error": None}
        except Exception as exc:
            return idx, {"name": name, "ok": False, "result": None, "error": f"{type(exc).__name__}: {exc}"}

    n_workers = max(1, min(int(max_workers), len(task_list), 16))
    results: list[dict[str, Any] | None] = [None] * len(task_list)
    if n_workers == 1:
        for i, sp in enumerate(task_list):
            _, rec = _exec_one(i, sp)
            results[i] = rec
    else:
        with concurrent.futures.ThreadPoolExecutor(max_workers=n_workers) as ex:
            futs = [ex.submit(_exec_one, i, sp) for i, sp in enumerate(task_list)]
            for fut in concurrent.futures.as_completed(futs):
                idx, rec = fut.result()
                results[idx] = rec
    return [r for r in results if r is not None]


__all__ = [
    "EUROSTAT_SDMX_BASE",
    "ECDC_ATLAS_BASE",
    "ECDC_ATLAS_ENDPOINTS",
    "CDC_ATLASPLUS_URL",
    "UN_WPP_API_BASE",
    "WHO_GHO_API_BASE",
    "IARC_GLOBOCAN_BASE",
    "WHO_IRIS_API_BASE",
    "acquire_batch",
    "eurostat_fetch",
    "ecdc_atlas_fetch",
    "cdc_atlasplus_fetch",
    "un_wpp_fetch",
    "who_wuenic_fetch",
    "iarc_globocan_fetch",
    "who_gho_search",
    "who_gho_fetch",
    "world_bank_fetch",
    "dhs_search_indicators",
    "dhs_fetch",
    "hdx_search",
    "zenodo_search",
    "who_iris_search",
    "discover_document_links",
    "list_vetted_sources",
]
