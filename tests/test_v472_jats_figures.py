"""v4.7.2 tests: JATS figure metadata discovery, PMC CDN image fetching, verified bar-chart digitization, and table reconciliation."""
from __future__ import annotations

import ast
import io
import json
from pathlib import Path
from typing import Any

import pytest
from PIL import Image, ImageDraw

from v3 import __version__ as V3_VERSION
from v3.lib import acquire_figures, acquire_scholarly
from v3.lib.acquire import EvidenceStore
from v3.lib.fit_contract import load_observation_provenance, write_observation_provenance


REPO_ROOT = Path(__file__).resolve().parents[1]


class _FakeResp:
    def __init__(self, *, url: str, content: bytes = b"", text: str = "", status_code: int = 200) -> None:
        self.url = url
        self.content = content if content else text.encode("utf-8")
        self.text = text if text else self.content.decode("utf-8", errors="ignore")
        self.status_code = status_code
        self.from_cache = False
        self.cache_tier = None
        self.from_wayback = False


def _make_png_bytes(width: int = 40, height: int = 20, color: tuple[int, int, int] = (40, 120, 220)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (width, height), color).save(buf, format="PNG")
    return buf.getvalue()


def _make_synthetic_bar_chart(
    out_path: Path,
    *,
    counts_by_series: dict[str, list[int]],
    colors: dict[str, tuple[int, int, int]],
    y_max: int = 20,
    plot_bbox: tuple[int, int, int, int] = (50, 20, 410, 220),
    add_gridlines: bool = True,
    pad_x: int = 0,
    img_format: str = "PNG",
) -> tuple[int, int, int, int]:
    """Render a deterministic vertical bar chart (single-series or stacked multi-series) with axes & optional gridlines."""
    w, h = 460, 270
    im = Image.new("RGB", (w, h), (255, 255, 255))
    draw = ImageDraw.Draw(im)
    x0, y0, x1, y1 = plot_bbox
    plot_h = y1 - y0
    bx0 = x0 + pad_x
    bx1 = x1 - pad_x
    series_order = list(counts_by_series.keys())
    n_bins = len(counts_by_series[series_order[0]])
    step = (bx1 - bx0) / float(n_bins)

    # Draw bars (stacked bottom-up)
    for bi in range(n_bins):
        left = int(round(bx0 + bi * step + 0.15 * step))
        right = int(round(bx0 + (bi + 1) * step - 0.15 * step))
        cur_y = y1
        for sname in series_order:
            val = counts_by_series[sname][bi]
            if val <= 0:
                continue
            bar_h = int(round((val / float(y_max)) * plot_h))
            top = max(y0, cur_y - bar_h)
            draw.rectangle([left, top, right, cur_y - 1], fill=colors[sname])
            cur_y = top

    # Draw horizontal gridlines on top of bars to test gridline bridging
    if add_gridlines:
        for frac in (0.25, 0.50, 0.75):
            gy = int(round(y1 - frac * plot_h))
            draw.line([(x0 + 1, gy), (x1 - 1, gy)], fill=(215, 215, 215), width=1)

    # Draw crisp dark axes on top
    draw.line([(x0, y0), (x0, y1)], fill=(20, 20, 20), width=2)
    draw.line([(x0, y1), (x1, y1)], fill=(20, 20, 20), width=2)
    im.save(out_path, format=img_format)
    return (bx0, y0, bx1, y1)


# ── 1. JATS Figure Discovery ────────────────────────────────────────────────


SAMPLE_JATS_XML = """<?xml version="1.0" encoding="UTF-8"?>
<article xmlns:xlink="http://www.w3.org/1999/xlink">
  <front>
    <article-meta>
      <article-id pub-id-type="pmc">PMC7770001</article-id>
      <article-id pub-id-type="doi">10.1234/example.2021.01</article-id>
      <title-group><article-title>Monthly Surveillance Report, Region Alpha</article-title></title-group>
    </article-meta>
  </front>
  <body>
    <sec><title>Results</title><p>Cases fluctuated seasonally across 2018-2020.</p></sec>
    <fig id="F1" position="float">
      <label>FIGURE 1</label>
      <caption><p>Number of confirmed cases, by month of onset — Region Alpha, 2018-2020</p></caption>
      <alt-text>Histogram epidemiologic curve showing monthly confirmed cases.</alt-text>
      <alternatives>
        <graphic content-type="thumbnail" xlink:href="example-F1-thumb.jpg"/>
        <graphic content-type="image" xlink:href="example-F1.jpg"><?cloudpmc-path blobs/aa11/7770001/deadbeef0001/example-F1.jpg?><?original-width 1440?><?original-height 680?></graphic>
      </alternatives>
    </fig>
    <fig id="F2" position="float">
      <label>FIGURE 2</label>
      <caption><title>Geographic distribution of sentinel sites</title></caption>
      <long-desc>Choropleth map of sentinel sites by district.</long-desc>
      <graphic xlink:href="example-F2.jpg"><?cloudpmc-path ../escape/bad.jpg?></graphic>
    </fig>
  </body>
</article>
"""


def test_parse_jats_figures_extracts_cloudpmc_pi_and_hints() -> None:
    figs = acquire_figures.parse_jats_figures(SAMPLE_JATS_XML)
    assert len(figs) == 2

    f1, f2 = figs[0], figs[1]
    assert f1["fig_id"] == "F1"
    assert f1["label"] == "FIGURE 1"
    assert "by month of onset" in f1["caption"]
    assert "Histogram" in f1["alt_text"]
    assert f1["graphic_href"] == "example-F1.jpg"  # skipped thumbnail
    assert f1["cloudpmc_path"] == "blobs/aa11/7770001/deadbeef0001/example-F1.jpg"
    assert f1["cdn_url"] == "https://cdn.ncbi.nlm.nih.gov/pmc/blobs/aa11/7770001/deadbeef0001/example-F1.jpg"
    assert f1["original_width"] == 1440
    assert f1["original_height"] == 680
    assert f1["is_timeseries_candidate"] is True

    # Malicious path traversal inside <?cloudpmc-path?> must be rejected fail-closed
    assert f2["fig_id"] == "F2"
    assert f2["cloudpmc_path"] == ""
    assert f2["cdn_url"] == ""
    assert f2["is_timeseries_candidate"] is False

    # Malformed / empty XML returns [] cleanly
    assert acquire_figures.parse_jats_figures("") == []
    assert acquire_figures.parse_jats_figures("<broken><xml>") == []


def test_epmc_fetch_fulltext_tables_exposes_figures_and_blinds_figure_captions(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    store = EvidenceStore(tmp_path / "data_collected")

    def _fake_http(method: str, url: str, **kwargs: Any) -> _FakeResp:
        resp = _FakeResp(url=url, text=SAMPLE_JATS_XML)
        v = kwargs.get("validate_resp")
        if v is not None:
            v(resp)
        return resp

    monkeypatch.setattr(store, "http_request", _fake_http)
    res = store.epmc_fetch_fulltext_tables("PMC7770001", prefix="surv_2021")
    assert res["n_figures"] == 2
    assert len(res["figures"]) == 2
    assert res["figures"][0]["cdn_url"].endswith("example-F1.jpg")
    assert res["xml_file"] == "surv_2021.xml"

    # Blinding regex matching ONLY a figure caption must block the article
    blind_store = EvidenceStore(tmp_path / "blind_data", exclude_title_regex=r"sentinel\s+sites")
    monkeypatch.setattr(blind_store, "http_request", _fake_http)
    blocked = blind_store.epmc_fetch_fulltext_tables("PMC7770001")
    assert blocked["blocked"] is True
    assert blocked["n_figures"] == 0
    assert blocked["figures"] == []


# ── 2. PMC CDN Figure Image Fetcher ──────────────────────────────────────────


def test_fetch_jats_figure_image_direct_cdn_html_fallback_and_guards(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    store = EvidenceStore(tmp_path / "data_collected", exclude_title_regex=r"forbidden_study")
    png_bytes = _make_png_bytes(64, 32)
    calls: list[str] = []

    def _fake_http(method: str, url: str, **kwargs: Any) -> _FakeResp:
        calls.append(url)
        if url.endswith("example-F1.jpg"):
            resp = _FakeResp(url=url, content=png_bytes)
        elif url == "https://pmc.ncbi.nlm.nih.gov/articles/PMC7770002/":
            html = (
                "<html><head><title>Open Surveillance Article</title></head><body>"
                '<img src="https://cdn.ncbi.nlm.nih.gov/pmc/blobs/cc22/7770002/abc123/panel_a.png"/>'
                "</body></html>"
            )
            resp = _FakeResp(url=url, text=html)
        elif url.endswith("panel_a.png"):
            resp = _FakeResp(url=url, content=png_bytes)
        elif url.endswith("bad_html.jpg"):
            resp = _FakeResp(url=url, text="<!DOCTYPE html><html><body>403 Forbidden</body></html>")
        else:
            raise RuntimeError(f"Unexpected URL: {url}")
        v = kwargs.get("validate_resp")
        if v is not None:
            v(resp)
        return resp

    monkeypatch.setattr(store, "http_request", _fake_http)

    # Path 1: Direct cloudpmc CDN URL (0 extra HTML fetches)
    figs = acquire_figures.parse_jats_figures(SAMPLE_JATS_XML)
    r1 = store.fetch_jats_figure_image("PMC7770001", figs[0], prefix="surv_2021", derived_from="surv_2021.xml")
    assert r1["saved"] is True
    assert r1["blocked"] is False
    assert r1["filename"] == "surv_2021_F1.png"
    assert (r1["width"], r1["height"]) == (64, 32)
    assert r1["locator"]["locator_type"] == "figure"
    assert r1["locator"]["fig_id"] == "F1"
    assert len(calls) == 1

    # Path 2: No cloudpmc_path -> PMC article HTML blob lookup + stem matching + per-PMCID cache
    fig_no_pi = {"fig_id": "F1", "label": "Fig 1", "caption": "Monthly counts", "graphic_href": "panel_a"}
    r2 = store.fetch_jats_figure_image("PMC7770002", fig_no_pi, prefix="sealedraw_post2022")
    assert r2["saved"] is True
    assert r2["filename"].startswith("sealedraw_post2022_F1.")
    # Second figure from same PMCID reuses cached PMC HTML blob list (no duplicate HTML fetch)
    n_html_before = sum(1 for u in calls if "/articles/PMC7770002/" in u)
    r2b = store.fetch_jats_figure_image("PMC7770002", fig_no_pi, save_filename="custom_fig.png")
    assert r2b["saved"] is True
    assert r2b["filename"] == "custom_fig.png"
    assert sum(1 for u in calls if "/articles/PMC7770002/" in u) == n_html_before

    # Guard 1: Rejects HTML error page masquerading as .jpg
    r_bad = store.fetch_jats_figure_image(
        None,
        {"fig_id": "F9", "graphic_href": "https://example.org/bad_html.jpg"},
        allow_html_lookup=False,
    )
    assert r_bad["saved"] is False
    assert "Non-image" in r_bad["error"]

    # Guard 2: Pre-network blinding refusal makes zero HTTP calls
    n_calls_before = len(calls)
    r_blind = store.fetch_jats_figure_image(
        "PMC9999999",
        {"fig_id": "F1", "caption": "Results from forbidden_study cohort", "graphic_href": "x.jpg"},
    )
    assert r_blind["blocked"] is True
    assert r_blind["saved"] is False
    assert len(calls) == n_calls_before


# ── 3. Verified Bar-Chart Digitization, Reconciliation & #544 Provenance ─────


def test_digitize_single_and_stacked_bar_charts_with_gridlines_and_reconciliation(tmp_path: Path) -> None:
    # Single-series monthly histogram (24 months across 2 years) with horizontal gridlines & inner x-padding
    counts_y1 = [4, 2, 1, 0, 3, 7, 12, 16, 14, 9, 5, 2]  # sum = 75
    counts_y2 = [1, 0, 2, 3, 5, 8, 10, 11, 6, 4, 2, 1]   # sum = 53
    all_counts = counts_y1 + counts_y2
    labels = [f"{yr}-{mo:02d}" for yr in (2019, 2020) for mo in range(1, 13)]

    img1 = tmp_path / "single_epi.png"
    _make_synthetic_bar_chart(
        img1,
        counts_by_series={"primary": all_counts},
        colors={"primary": (52, 120, 235)},
        y_max=20,
        add_gridlines=True,
        pad_x=14,
    )

    auto_bbox = acquire_figures.detect_bar_chart_plot_bbox(img1)
    assert auto_bbox[0] <= 52 and auto_bbox[3] >= 218

    dom_colors = acquire_figures.sample_dominant_bar_colors(img1, plot_bbox=auto_bbox, max_colors=2)
    assert len(dom_colors) == 1
    assert abs(dom_colors[0][0] - 52) <= 5 and abs(dom_colors[0][2] - 235) <= 5

    ov1 = tmp_path / "overlay_single.png"
    res1 = acquire_figures.digitize_bar_chart_image(
        img1,
        plot_bbox=auto_bbox,
        y_range=(0.0, 20.0),
        n_bins=24,
        series_colors={"primary": dom_colors[0]},
        bin_labels=labels,
        trim_x_to_bars=True,
        edge_bins_nonzero=True,
        round_to_int=True,
        save_overlay_path=ov1,
    )
    assert ov1.is_file()
    assert res1["series"]["primary"] == [float(c) for c in all_counts]

    # Sum-to-table reconciliation passes cleanly with 0 error
    rec_ok = acquire_figures.reconcile_digitized_series_to_totals(
        res1["rows"],
        group_totals={"2019": 75.0, "2020": 53.0},
        period_to_group=lambda p: p[:4],
    )
    assert rec_ok["reconciled"] is True
    assert rec_ok["max_abs_err_observed"] == 0.0

    # Wrong y_max fails reconciliation (never silently rescales!)
    res_wrong = acquire_figures.digitize_bar_chart_image(
        img1,
        plot_bbox=auto_bbox,
        y_range=(0.0, 30.0),
        n_bins=24,
        series_colors={"primary": dom_colors[0]},
        bin_labels=labels,
        trim_x_to_bars=True,
        edge_bins_nonzero=True,
        round_to_int=True,
    )
    rec_bad = acquire_figures.reconcile_digitized_series_to_totals(
        res_wrong["rows"],
        group_totals={"2019": 75.0, "2020": 53.0},
        period_to_group=lambda p: p[:4],
    )
    assert rec_bad["reconciled"] is False
    assert rec_bad["n_groups_failed"] == 2

    # Stacked 2-series JPEG chart (testing JPEG compression tolerance + stacked decomposition)
    s_a = [6, 3, 2, 0, 5, 8, 10, 4, 2, 1, 3, 5]  # sum = 49
    s_b = [2, 4, 6, 8, 3, 1, 4, 7, 5, 2, 1, 2]   # sum = 45
    img2 = tmp_path / "stacked_epi.jpg"
    tight = _make_synthetic_bar_chart(
        img2,
        counts_by_series={"type_a": s_a, "type_b": s_b},
        colors={"type_a": (45, 115, 225), "type_b": (220, 75, 45)},
        y_max=20,
        add_gridlines=True,
        img_format="JPEG",
    )
    res2 = acquire_figures.digitize_bar_chart_image(
        img2,
        plot_bbox=tight,
        y_range=(0.0, 20.0),
        n_bins=12,
        series_colors={"type_a": (45, 115, 225), "type_b": (220, 75, 45)},
        bin_labels=labels[:12],
        round_to_int=True,
    )
    rec_a = acquire_figures.reconcile_digitized_series_to_totals(
        res2["rows"],
        group_totals={"2019": 49.0},
        period_to_group=lambda p: p[:4],
        series_filter="type_a",
    )
    rec_b = acquire_figures.reconcile_digitized_series_to_totals(
        res2["rows"],
        group_totals={"2019": 45.0},
        period_to_group=lambda p: p[:4],
        series_filter="type_b",
    )
    assert rec_a["reconciled"] is True and rec_a["max_abs_err_observed"] <= 1.0
    assert rec_b["reconciled"] is True and rec_b["max_abs_err_observed"] <= 1.0


def test_digitized_figure_provenance_integrates_with_544_loader(tmp_path: Path) -> None:
    app = tmp_path / "app"
    data_dir = app / "data_collected"
    out_dir = app / "output"
    data_dir.mkdir(parents=True)
    out_dir.mkdir(parents=True)

    img_p = data_dir / "fig_monthly.png"
    tight = _make_synthetic_bar_chart(
        img_p,
        counts_by_series={"cases": [3, 5, 8, 4]},
        colors={"cases": (40, 120, 220)},
        y_max=10,
    )
    res = acquire_figures.digitize_bar_chart_image(
        img_p,
        plot_bbox=tight,
        y_range=(0.0, 10.0),
        n_bins=4,
        series_colors={"cases": (40, 120, 220)},
        bin_labels=["2020-01", "2020-02", "2020-03", "2020-04"],
        round_to_int=True,
    )
    rec = acquire_figures.reconcile_digitized_series_to_totals(
        res["rows"],
        group_totals={"2020": 20.0},
        period_to_group=lambda p: p[:4],
    )
    from v3._contract_utils import sha256_file
    sha = sha256_file(img_p)
    loc = acquire_figures.figure_locator({"fig_id": "F1", "label": "FIGURE 1", "caption": "Monthly cases"}, source_file="fig_monthly.png", pmcid="PMC7770001")
    src = acquire_figures.build_digitized_figure_provenance_source(
        source_id="src_fig1",
        filename="fig_monthly.png",
        title="Monthly cases histogram",
        source_url="https://cdn.ncbi.nlm.nih.gov/pmc/blobs/aa/1/b/f1.png",
        source_sha256=sha,
        fig_locator=loc,
        digitized=res,
        reconciliation=rec,
        series_name="cases",
        units="cases/month",
        split="train",
    )
    obs = [
        {
            "obs_id": f"obs_{r['bin_label']}",
            "split": "train",
            "metric": "cases",
            "stratum": "all",
            "period": r["bin_label"],
            "value": r["value"],
            "digitization_uncertainty": r["uncertainty"],
            "source_refs": [{"source_id": "src_fig1", "locator": acquire_figures.figure_locator(loc, bin_label=r["bin_label"])}],
        }
        for r in res["rows"]
    ]
    write_observation_provenance(out_dir / "observation_provenance.json", sources=[src], observations=obs)

    loaded = load_observation_provenance(app, allow_holdout=False)
    assert loaded["present"] is True
    s_obj = loaded["sources"]["src_fig1"]
    assert s_obj["digest_status"] == "valid"
    assert s_obj["is_reconstructed"] is True
    assert s_obj["histogram"]["reconciled"] is True
    assert s_obj["histogram"]["counts"] == [3.0, 5.0, 8.0, 4.0]
    assert s_obj["histogram"]["bin_edges"] == [0, 1, 2, 3, 4]
    assert len(s_obj["derived_observations"]) == 4


def test_pr564_review_p0_p1_regressions(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Regression coverage for all 7 Codex + Claude Code PR #564 P0/P1 review findings."""
    # 1. P0 Overlay cropping: training-only plot_bbox must NEVER leave holdout bars visible in overlay
    full_img = tmp_path / "train_plus_holdout.png"
    full_bbox = (50, 20, 410, 220)
    # 6 bins: 4 train (blue), 2 holdout (bright magenta so we can detect any pixel leak!)
    _make_synthetic_bar_chart(
        full_img,
        counts_by_series={"cases": [4, 6, 5, 3, 18, 19]},
        colors={"cases": (40, 120, 220)},
        y_max=20,
        plot_bbox=full_bbox,
        add_gridlines=False,
    )
    # Paint bright red/magenta holdout marker in the holdout x-region [290..410]
    with Image.open(full_img) as im:
        im_rgb = im.convert("RGB")
        ImageDraw.Draw(im_rgb).rectangle([310, 40, 395, 215], fill=(255, 0, 255))
        im_rgb.save(full_img)

    train_bbox = (50, 20, 290, 220)  # strictly covers only first 4 train bins
    ov_p = tmp_path / "train_overlay.png"
    dig_train = acquire_figures.digitize_bar_chart_image(
        full_img,
        plot_bbox=train_bbox,
        y_range=(0.0, 20.0),
        n_bins=4,
        series_colors={"cases": (40, 120, 220)},
        bin_labels=["2020-01", "2020-02", "2020-03", "2020-04"],
        round_to_int=True,
        save_overlay_path=ov_p,
    )
    with Image.open(ov_p) as ov_im:
        assert ov_im.size == (290 - 50 + 1, 220 - 20 + 1)
        import numpy as np
        arr_ov = np.asarray(ov_im.convert("RGB"))
        has_magenta = bool(((arr_ov[:, :, 0] == 255) & (arr_ov[:, :, 1] == 0) & (arr_ov[:, :, 2] == 255)).any())
        assert not has_magenta, "Holdout pixel leaked into cropped overlay!"

    # 2. P1 Unmapped holdout bins: reconciliation rejects unmapped periods by default & provenance strips them
    rows_with_holdout = dig_train["rows"] + [
        {"bin_index": 4, "bin_label": "2023-01", "series": "cases", "value": 18.0}
    ]
    rec_strict = acquire_figures.reconcile_digitized_series_to_totals(
        rows_with_holdout,
        group_totals={"2020": 18.0},
        period_to_group=lambda p: p[:4] if p.startswith("2020") else None,
    )
    assert rec_strict["reconciled"] is False
    assert rec_strict["unmapped_periods"] == ["2023-01"]
    assert rec_strict["validated_periods"] == ["2020-01", "2020-02", "2020-03", "2020-04"]

    dig_with_ho = {
        **dig_train,
        "bin_labels": dig_train["bin_labels"] + ["2023-01"],
        "series": {"cases": dig_train["series"]["cases"] + [18.0]},
    }
    src_filtered = acquire_figures.build_digitized_figure_provenance_source(
        source_id="src_f",
        filename="f.png",
        title="t",
        source_url="https://example.org/f.png",
        source_sha256="a" * 64,
        fig_locator={"fig_id": "F1"},
        digitized=dig_with_ho,
        reconciliation=rec_strict,
        series_name="cases",
    )
    assert "2023-01" not in src_filtered["histogram"]["bins"]
    assert len(src_filtered["histogram"]["counts"]) == 4
    assert src_filtered["histogram"]["bin_edges"] == [0, 1, 2, 3, 4]
    with pytest.raises(ValueError, match="unmapped"):
        acquire_figures.build_digitized_figure_provenance_source(
            source_id="src_f",
            filename="f.png",
            title="t",
            source_url="https://example.org/f.png",
            source_sha256="a" * 64,
            fig_locator={"fig_id": "F1"},
            digitized=dig_with_ho,
            reconciliation=rec_strict,
            series_name="cases",
            allowed_bins=["2020-01", "2023-01"],
        )

    # 3. P1 trim_x_to_bars requires explicit edge_bins_nonzero=True; x_pad_px preserves empty edge bins
    sparse_img = tmp_path / "sparse_edges.png"
    sparse_counts = [0, 0, 4, 0, 0, 0, 0, 0, 0, 6, 0, 0]  # March=4, Oct=6; Jan/Dec=0
    _make_synthetic_bar_chart(
        sparse_img,
        counts_by_series={"cases": sparse_counts},
        colors={"cases": (40, 120, 220)},
        y_max=10,
        plot_bbox=(50, 20, 410, 220),
        pad_x=12,
        add_gridlines=False,
    )
    with pytest.raises(ValueError, match="edge_bins_nonzero=True"):
        acquire_figures.digitize_bar_chart_image(
            sparse_img,
            plot_bbox=(50, 20, 410, 220),
            y_range=(0.0, 10.0),
            n_bins=12,
            series_colors={"cases": (40, 120, 220)},
            trim_x_to_bars=True,
        )
    res_padded = acquire_figures.digitize_bar_chart_image(
        sparse_img,
        plot_bbox=(50, 20, 410, 220),
        x_pad_px=(12.0, 12.0),
        y_range=(0.0, 10.0),
        n_bins=12,
        series_colors={"cases": (40, 120, 220)},
        round_to_int=True,
    )
    assert res_padded["series"]["cases"] == [float(c) for c in sparse_counts]

    # 4. P1 Article-level blinding metadata propagated from parse_jats_figures -> fetch_jats_figure_image
    figs = acquire_figures.parse_jats_figures(SAMPLE_JATS_XML)
    assert figs[0]["article_doi"] == "10.1234/example.2021.01"
    assert figs[0]["article_title"] == "Monthly Surveillance Report, Region Alpha"
    assert figs[0]["article_pmcid"] == "PMC7770001"
    blind_doi_store = EvidenceStore(tmp_path / "blind_doi", exclude_ids=["10.1234/example.2021.01"])
    called = []
    monkeypatch.setattr(blind_doi_store, "http_request", lambda *a, **k: called.append(a))
    blocked_fig = blind_doi_store.fetch_jats_figure_image(None, figs[0])
    assert blocked_fig["blocked"] is True and blocked_fig["saved"] is False
    assert called == []

    # 5. P1 Stacked-series provenance rejects unknown series_name and mismatched reconciliation series_filter
    stacked_dig = {
        "bin_labels": ["2020-01", "2020-02"],
        "series": {"type_a": [1.0, 2.0], "type_b": [10.0, 10.0]},
        "totals": [11.0, 12.0],
        "plot_bbox": [0, 0, 10, 10],
        "y_range": [0.0, 20.0],
        "dy_per_pixel": 0.1,
    }
    rec_a_only = acquire_figures.reconcile_digitized_series_to_totals(
        [
            {"bin_label": "2020-01", "series": "type_a", "value": 1.0},
            {"bin_label": "2020-02", "series": "type_a", "value": 2.0},
        ],
        group_totals={"2020": 3.0},
        period_to_group=lambda p: p[:4],
        series_filter="type_a",
    )
    with pytest.raises(ValueError, match="Unknown series_name"):
        acquire_figures.build_digitized_figure_provenance_source(
            source_id="s", filename="f.png", title="t", source_url="https://example.org/f.png",
            source_sha256="a" * 64, fig_locator={"fig_id": "F1"}, digitized=stacked_dig,
            reconciliation=rec_a_only, series_name="nonexistent",
        )
    with pytest.raises(ValueError, match="series_filter"):
        acquire_figures.build_digitized_figure_provenance_source(
            source_id="s", filename="f.png", title="t", source_url="https://example.org/f.png",
            source_sha256="a" * 64, fig_locator={"fig_id": "F1"}, digitized=stacked_dig,
            reconciliation=rec_a_only, series_name=None,
        )

    # 6. P1 Truncated y_range=(50, 70): zero-height bin must NOT fabricate 0.0
    trunc_img = tmp_path / "truncated.png"
    _make_synthetic_bar_chart(
        trunc_img,
        counts_by_series={"metric": [0, 10, 10, 10]},
        colors={"metric": (40, 120, 220)},
        y_max=20,
        plot_bbox=(50, 20, 410, 220),
        add_gridlines=False,
    )
    with pytest.raises(ValueError, match="Zero-height bar"):
        acquire_figures.digitize_bar_chart_image(
            trunc_img,
            plot_bbox=(50, 20, 410, 220),
            y_range=(50.0, 70.0),
            n_bins=4,
            series_colors={"metric": (40, 120, 220)},
        )
    res_base = acquire_figures.digitize_bar_chart_image(
        trunc_img,
        plot_bbox=(50, 20, 410, 220),
        y_range=(50.0, 70.0),
        n_bins=4,
        series_colors={"metric": (40, 120, 220)},
        zero_height_policy="baseline",
        round_to_int=True,
    )
    assert res_base["series"]["metric"] == [50.0, 60.0, 60.0, 60.0]
    res_nan = acquire_figures.digitize_bar_chart_image(
        trunc_img,
        plot_bbox=(50, 20, 410, 220),
        y_range=(50.0, 70.0),
        n_bins=4,
        series_colors={"metric": (40, 120, 220)},
        zero_height_policy="nan",
        round_to_int=True,
    )
    assert res_nan["series"]["metric"][0] is None and res_nan["totals"][0] is None


def test_v472_version_sync_ast310_and_zero_domain_literals() -> None:
    ver_tuple = tuple(int(x) for x in V3_VERSION.split(".")[:3])
    assert ver_tuple >= (4, 7, 2)
    plugin = json.loads((REPO_ROOT / "cowork-plugin" / ".claude-plugin" / "plugin.json").read_text(encoding="utf-8"))
    assert plugin["version"] == V3_VERSION
    assert f"v{V3_VERSION}" in (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    assert f"v{V3_VERSION}" in (REPO_ROOT / "cowork-plugin" / "README.md").read_text(encoding="utf-8")
    assert f"v{V3_VERSION}" in (REPO_ROOT / "cowork-plugin" / "skills" / "policy-modeling" / "SKILL.md").read_text(encoding="utf-8")

    # Python 3.10 AST compatibility on acquire_figures.py & acquire_scholarly.py
    for rel in ("v3/lib/acquire_figures.py", "v3/lib/acquire_scholarly.py", "v3/lib/acquire.py", "v3/lib/__init__.py"):
        src = (REPO_ROOT / rel).read_text(encoding="utf-8")
        ast.parse(src, filename=rel, feature_version=(3, 10))
    assert len((REPO_ROOT / "v3/lib/acquire.py").read_text(encoding="utf-8").splitlines()) <= 1100

    # Zero domain literals in new acquire_figures.py
    fig_txt = (REPO_ROOT / "v3/lib/acquire_figures.py").read_text(encoding="utf-8").lower()
    for forbidden in ("polio", "wpv1", "pakistan", "afghanistan", "measles", "covid", "tuberculosis", "malaria"):
        assert forbidden not in fig_txt, f"Domain literal leaked into acquire_figures.py: {forbidden!r}"
