"""Domain-agnostic JATS figure discovery, PMC CDN image fetching, verified bar-chart digitization, and table reconciliation."""
from __future__ import annotations

import io
import math
import re
import xml.etree.ElementTree as ET
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any
from urllib.parse import urljoin, urlsplit

_PMC_CDN_PREFIX = "https://cdn.ncbi.nlm.nih.gov/pmc/"
_PMC_BLOBS_URL_RE = re.compile(r"https://cdn\.ncbi\.nlm\.nih\.gov/pmc/blobs/[^\s\"'<>]+", re.I)
_CLOUDPMC_PATH_RE = re.compile(r"^blobs/[A-Za-z0-9._/-]+$")
_XLINK_HREF = "{http://www.w3.org/1999/xlink}href"
_MAX_FIGURE_BYTES = 32 * 1024 * 1024

_TIMESERIES_HINT_RE = re.compile(
    r"\b(?:histogram|bar\s+chart|stacked\s+bar|epi(?:demiologic(?:al)?)?\s+curve|"
    r"time[\s-]+series|by\s+(?:month|week|day|quarter|biweek|year\s+and\s+month)|"
    r"monthly|weekly|biweekly|daily|quarterly|onset\s+(?:month|week|date))\b",
    re.I,
)


def _acq() -> Any:
    from v3.lib import acquire as acq
    return acq


def _local(tag: Any) -> str:
    if not isinstance(tag, str):
        return ""
    return tag.split("}", 1)[-1] if "}" in tag else tag


def _validate_cloudpmc_path(raw: str) -> str:
    s = str(raw or "").strip().lstrip("/")
    if not s or ".." in s.split("/") or "://" in s or not _CLOUDPMC_PATH_RE.fullmatch(s):
        return ""
    return s


def _parse_int_opt(raw: str) -> int | None:
    try:
        v = int(str(raw or "").strip())
        return v if v > 0 else None
    except ValueError:
        return None


def _extract_pi_target_data(el: ET.Element) -> tuple[str, str]:
    txt = str(el.text or "").strip()
    if not txt:
        return "", ""
    parts = txt.split(None, 1)
    return parts[0].strip().lower(), (parts[1].strip() if len(parts) > 1 else "")


def _normalize_pmcid(pmcid: str | None) -> str:
    s = str(pmcid or "").strip().upper()
    if not s:
        return ""
    if s.isdigit():
        return "PMC" + s
    return s if re.fullmatch(r"PMC\d+", s) else s


def _detect_image_format(data: bytes) -> tuple[str, str] | None:
    """Return `(ext, mime)` from magic bytes, rejecting HTML error pages and unknown payloads."""
    if not data or len(data) > _MAX_FIGURE_BYTES:
        return None
    head = data[:32]
    if head.startswith(b"\xff\xd8\xff"):
        return ".jpg", "image/jpeg"
    if head.startswith(b"\x89PNG\r\n\x1a\n"):
        return ".png", "image/png"
    if head.startswith((b"GIF87a", b"GIF89a")):
        return ".gif", "image/gif"
    if len(head) >= 12 and head[:4] == b"RIFF" and head[8:12] == b"WEBP":
        return ".webp", "image/webp"
    if head.startswith((b"II*\x00", b"MM\x00*")):
        return ".tif", "image/tiff"
    if head.startswith(b"BM") and len(data) >= 26:
        return ".bmp", "image/bmp"
    prefix_txt = data[:1024].lstrip().decode("utf-8", errors="ignore").lower()
    if "<svg" in prefix_txt and "<!doctype html" not in prefix_txt and "<html" not in prefix_txt:
        return ".svg", "image/svg+xml"
    return None


def _image_dimensions(data: bytes, ext: str) -> tuple[int | None, int | None]:
    if ext == ".svg":
        return None, None
    try:
        from PIL import Image
        with Image.open(io.BytesIO(data)) as im:
            w, h = im.size
            return int(w), int(h)
    except Exception:
        return None, None


# ── 1. JATS Figure Metadata Discovery ────────────────────────────────────────


def parse_jats_figures(xml_text: str) -> list[dict[str, Any]]:
    """Extract all `<fig>` metadata (id, label, caption, alt_text, graphic_href, PMC CDN URL) from JATS XML."""
    if not isinstance(xml_text, str) or not xml_text.strip():
        return []
    acq = _acq()
    try:
        parser = ET.XMLParser(target=ET.TreeBuilder(insert_pis=True))
        root = ET.fromstring(xml_text.encode("utf-8"), parser=parser)
    except ET.ParseError:
        return []

    art_title = ""
    art_doi = ""
    art_pmcid = ""
    art_ids: list[str] = []
    art_authors: list[str] = []
    front = next((el for el in root.iter() if _local(el.tag) == "article-meta"), root)
    for meta_el in front.iter():
        mlt = _local(meta_el.tag)
        if mlt == "article-title" and not art_title:
            art_title = acq._elem_text(meta_el)
        elif mlt == "article-id":
            val = acq._elem_text(meta_el)
            if val:
                art_ids.append(val)
                pid_type = str(meta_el.attrib.get("pub-id-type") or "").strip().lower()
                if pid_type == "doi" and not art_doi:
                    art_doi = acq._normalize_doi(val)
                elif pid_type in ("pmc", "pmcid") and not art_pmcid:
                    art_pmcid = _normalize_pmcid(val)
        elif mlt == "surname":
            val = acq._elem_text(meta_el)
            if val:
                art_authors.append(val)

    figures: list[dict[str, Any]] = []
    for idx, fig in enumerate(el for el in root.iter() if _local(el.tag) == "fig"):
        fig_id = str(fig.attrib.get("id") or f"fig_{idx + 1}").strip()
        label = ""
        caption_parts: list[str] = []
        alt_parts: list[str] = []
        graphics: list[dict[str, Any]] = []

        for node in fig.iter():
            lt = _local(node.tag)
            if lt == "label" and not label:
                label = acq._elem_text(node)
            elif lt == "caption":
                cap_txt = acq._elem_text(node)
                if cap_txt:
                    caption_parts.append(cap_txt)
            elif lt in ("alt-text", "long-desc"):
                at_txt = acq._elem_text(node)
                if at_txt:
                    alt_parts.append(at_txt)
            elif lt == "graphic":
                href = str(node.attrib.get(_XLINK_HREF) or node.attrib.get("href") or "").strip()
                if not href:
                    continue
                cloud_path = ""
                orig_w: int | None = None
                orig_h: int | None = None
                for ch in node:
                    if ch.tag is ET.ProcessingInstruction:
                        tgt, val = _extract_pi_target_data(ch)
                        if tgt == "cloudpmc-path" and not cloud_path:
                            cloud_path = _validate_cloudpmc_path(val)
                        elif tgt == "original-width" and orig_w is None:
                            orig_w = _parse_int_opt(val)
                        elif tgt == "original-height" and orig_h is None:
                            orig_h = _parse_int_opt(val)
                is_thumb = any(
                    "thumb" in str(node.attrib.get(k) or "").lower()
                    for k in ("content-type", "specific-use", "mimetype")
                )
                graphics.append({
                    "href": href,
                    "cloudpmc_path": cloud_path,
                    "orig_w": orig_w,
                    "orig_h": orig_h,
                    "is_thumb": is_thumb,
                })

        # Fallback: check direct child PIs on <fig> if not nested under <graphic>
        fig_cloud_path = ""
        for ch in fig:
            if ch.tag is ET.ProcessingInstruction:
                tgt, val = _extract_pi_target_data(ch)
                if tgt == "cloudpmc-path" and not fig_cloud_path:
                    fig_cloud_path = _validate_cloudpmc_path(val)

        # Pick primary non-thumbnail graphic (prefer one carrying cloudpmc_path)
        primary: dict[str, Any] = {}
        if graphics:
            ranked = sorted(
                graphics,
                key=lambda g: (
                    1 if g["is_thumb"] else 0,
                    0 if g["cloudpmc_path"] else 1,
                ),
            )
            primary = ranked[0]

        graphic_href = str(primary.get("href") or "")
        cloud_path = str(primary.get("cloudpmc_path") or fig_cloud_path or "")
        cdn_url = f"{_PMC_CDN_PREFIX}{cloud_path}" if cloud_path else ""
        caption = acq._clean_text(" ".join(dict.fromkeys(caption_parts)))
        alt_text = acq._clean_text(" ".join(dict.fromkeys(alt_parts)))
        hint_blob = f"{label} {caption} {alt_text}"

        figures.append({
            "fig_id": fig_id,
            "label": label or f"Figure {idx + 1}",
            "caption": caption,
            "alt_text": alt_text,
            "graphic_href": graphic_href,
            "graphic_hrefs": list(dict.fromkeys(g["href"] for g in graphics if g.get("href"))),
            "cloudpmc_path": cloud_path,
            "cdn_url": cdn_url,
            "original_width": primary.get("orig_w"),
            "original_height": primary.get("orig_h"),
            "is_timeseries_candidate": bool(_TIMESERIES_HINT_RE.search(hint_blob)),
            "article_title": art_title,
            "article_doi": art_doi,
            "article_pmcid": art_pmcid,
            "article_ids": list(dict.fromkeys(art_ids)),
            "article_authors": list(dict.fromkeys(art_authors)),
        })
    return figures


def figure_locator(
    fig_rec: Mapping[str, Any],
    *,
    panel: str | None = None,
    bin_label: str | None = None,
    source_file: str | None = None,
    pmcid: str | None = None,
    page: int | None = None,
) -> dict[str, Any]:
    """Build a stable figure/panel/bin provenance locator compatible with observation_provenance.json (#544)."""
    out: dict[str, Any] = {
        "locator_type": "figure_bin" if bin_label is not None else "figure",
        "fig_id": str(fig_rec.get("fig_id") or ""),
        "fig_label": str(fig_rec.get("label") or fig_rec.get("fig_label") or ""),
        "caption": str(fig_rec.get("caption") or "")[:200],
    }
    if panel is not None and str(panel).strip():
        out["panel"] = str(panel).strip()
    if bin_label is not None and str(bin_label).strip():
        out["bin_label"] = str(bin_label).strip()
    sf = source_file or fig_rec.get("source_file") or fig_rec.get("filename")
    if sf:
        out["source_file"] = str(sf)
    pid = _normalize_pmcid(pmcid or fig_rec.get("pmcid"))
    if pid:
        out["pmcid"] = pid
    if page is not None:
        out["page"] = int(page)
    return out


# ── 2. PMC CDN / Open-Access Figure Image Fetcher ────────────────────────────


def _match_blob_url(blob_urls: Sequence[str], graphic_href: str) -> str:
    """Match a JATS `xlink:href` against resolved PMC CDN blob URLs by filename then stem."""
    target_path = Path(urlsplit(str(graphic_href or "")).path)
    target_name = target_path.name.lower()
    target_stem = target_path.stem.lower()
    if not target_name:
        return ""

    for u in blob_urls:
        cand_name = Path(urlsplit(u).path).name.lower()
        if cand_name == target_name:
            return u

    stem_hits: list[str] = []
    for u in blob_urls:
        cand_stem = Path(urlsplit(u).path).stem.lower()
        if cand_stem == target_stem:
            stem_hits.append(u)
    if len(stem_hits) == 1:
        return stem_hits[0]
    if stem_hits:
        ext_rank = {".png": 0, ".jpg": 1, ".jpeg": 2, ".webp": 3, ".gif": 4, ".svg": 5}
        stem_hits.sort(key=lambda u: ext_rank.get(Path(urlsplit(u).path).suffix.lower(), 9))
        return stem_hits[0]
    return ""


def _resolve_pmc_cdn_blobs(store: Any, pmcid: str) -> list[str]:
    """Fetch a PMC article page once per store/PMCID and return all unique PMC CDN blob URLs."""
    acq = _acq()
    norm_pmc = _normalize_pmcid(pmcid)
    if not norm_pmc or not re.fullmatch(r"PMC\d+", norm_pmc):
        return []

    lock = getattr(store, "_lock", None)
    if lock is not None:
        with lock:
            cache: dict[str, list[str]] = getattr(store, "_pmc_blob_cache", None)
            if cache is None:
                cache = {}
                setattr(store, "_pmc_blob_cache", cache)
            if norm_pmc in cache:
                return list(cache[norm_pmc])

    page_url = f"https://pmc.ncbi.nlm.nih.gov/articles/{norm_pmc}/"

    def _validate_pmc_html(resp: Any) -> bool:
        txt = getattr(resp, "text", "") or ""
        head = txt[:65536]
        m_title = re.search(r"<title[^>]*>(.*?)</title>", head, re.I | re.S)
        title_txt = acq._clean_text(m_title.group(1)) if m_title else ""
        meta_vals = re.findall(r'<meta\b[^>]*name=["\']citation_[^"\']+["\'][^>]*content=["\']([^"\']+)["\']', head, re.I)
        if store._is_blocked(norm_pmc, page_url, title_txt, " ".join(meta_vals)):
            raise acq.BlindingBlockedError(f"Refused blinded/excluded PMC article page: {norm_pmc!r}")
        return True

    r = store.http_request("GET", page_url, timeout=25, retries=2, validate_resp=_validate_pmc_html)
    html_txt = getattr(r, "text", "") or ""
    urls = list(dict.fromkeys(_PMC_BLOBS_URL_RE.findall(html_txt)))

    if lock is not None:
        with lock:
            getattr(store, "_pmc_blob_cache")[norm_pmc] = urls
    return urls


def fetch_jats_figure_image(
    store: Any,
    pmcid: str | None,
    figure: Mapping[str, Any] | str,
    *,
    save_filename: str | None = None,
    prefix: str | None = None,
    derived_from: str | None = None,
    base_url: str | None = None,
    allow_html_lookup: bool = True,
) -> dict[str, Any]:
    """Download a JATS `<fig>` image via PMC CDN (`cloudpmc-path` -> PMC article HTML -> `base_url`) with blinding & magic-byte checks."""
    acq = _acq()
    if isinstance(figure, Mapping):
        fig_rec: dict[str, Any] = dict(figure)
    else:
        fig_rec = {"fig_id": Path(str(figure or "")).stem or "fig", "label": "", "caption": "", "alt_text": "", "graphic_href": str(figure or "").strip()}
    norm_pmc = _normalize_pmcid(pmcid or fig_rec.get("article_pmcid"))

    fig_id = str(fig_rec.get("fig_id") or "fig").strip()
    label = str(fig_rec.get("label") or fig_id).strip()
    caption = str(fig_rec.get("caption") or "").strip()
    alt_text = str(fig_rec.get("alt_text") or "").strip()
    graphic_href = str(fig_rec.get("graphic_href") or "").strip()
    art_title = str(fig_rec.get("article_title") or "").strip()
    art_doi = str(fig_rec.get("article_doi") or "").strip()
    art_ids = " ".join(str(x) for x in (fig_rec.get("article_ids") or ()) if x)
    art_authors = " ".join(str(x) for x in (fig_rec.get("article_authors") or ()) if x)
    cloud_path = _validate_cloudpmc_path(str(fig_rec.get("cloudpmc_path") or ""))
    cdn_url_raw = str(fig_rec.get("cdn_url") or "").strip()
    cdn_url = ""
    if cdn_url_raw.startswith(_PMC_CDN_PREFIX):
        rel_cdn = _validate_cloudpmc_path(cdn_url_raw[len(_PMC_CDN_PREFIX):])
        if rel_cdn:
            cdn_url = f"{_PMC_CDN_PREFIX}{rel_cdn}"
    if not cdn_url and cloud_path:
        cdn_url = f"{_PMC_CDN_PREFIX}{cloud_path}"

    def _blocked_res() -> dict[str, Any]:
        return {"pmcid": norm_pmc, "fig_id": fig_id, "label": label, "blocked": True, "saved": False}

    if store._is_blocked(
        norm_pmc, fig_id, label, caption, alt_text, graphic_href, cdn_url, base_url,
        save_filename, prefix, art_title, art_doi, art_ids, art_authors,
    ):
        return _blocked_res()

    candidates: list[str] = []
    if cdn_url:
        candidates.append(cdn_url)
    if graphic_href.startswith(("https://", "http://")):
        candidates.append(graphic_href)
    elif base_url and graphic_href:
        candidates.append(urljoin(str(base_url), graphic_href))

    html_lookup_done = False

    def _try_append_pmc_html() -> None:
        nonlocal html_lookup_done
        if html_lookup_done or not allow_html_lookup or not norm_pmc or not graphic_href:
            return
        html_lookup_done = True
        blobs = _resolve_pmc_cdn_blobs(store, norm_pmc)
        matched = _match_blob_url(blobs, graphic_href)
        if matched and matched not in candidates:
            candidates.append(matched)

    if not candidates:
        try:
            _try_append_pmc_html()
        except acq.BlindingBlockedError:
            return _blocked_res()
        except Exception as exc:
            return {"pmcid": norm_pmc, "fig_id": fig_id, "label": label, "blocked": False, "saved": False, "error": f"{type(exc).__name__}: {exc}"}

    last_err = "No resolvable figure image URL"
    tried: set[str] = set()
    idx = 0
    while idx < len(candidates):
        cand_url = candidates[idx]
        idx += 1
        if not cand_url or cand_url in tried:
            continue
        tried.add(cand_url)
        if store._is_blocked(cand_url):
            return _blocked_res()
        try:
            resp = store.http_request("GET", cand_url, timeout=25, retries=2)
        except acq.BlindingBlockedError:
            return _blocked_res()
        except Exception as exc:
            last_err = f"{type(exc).__name__}: {exc}"
            if idx >= len(candidates) and not html_lookup_done:
                try:
                    _try_append_pmc_html()
                except acq.BlindingBlockedError:
                    return _blocked_res()
                except Exception as exc2:
                    last_err = f"{last_err}; PMC HTML lookup failed: {type(exc2).__name__}: {exc2}"
            continue

        raw = getattr(resp, "content", b"") or b""
        fmt = _detect_image_format(raw)
        if fmt is None:
            last_err = f"Non-image or oversized payload from {cand_url}"
            if idx >= len(candidates) and not html_lookup_done:
                try:
                    _try_append_pmc_html()
                except acq.BlindingBlockedError:
                    return _blocked_res()
                except Exception:
                    pass
            continue

        ext, mime = fmt
        final_url = str(getattr(resp, "url", None) or cand_url)
        if store._is_blocked(final_url):
            return _blocked_res()

        if save_filename:
            out_name = str(save_filename).strip()
        else:
            pfx = acq._safe_filename(prefix or (f"fig_{norm_pmc.lower()}" if norm_pmc else "fig"))
            fid_safe = acq._safe_filename(fig_id or "1")
            out_name = f"{pfx}_{fid_safe}{ext}"

        width, height = _image_dimensions(raw, ext)
        desc = f"{norm_pmc + ' ' if norm_pmc else ''}{label}: {caption[:140]}".strip(": ")
        fp = store.save_bytes(
            out_name,
            raw,
            source="PMC Open-Access Figure Image",
            url=final_url,
            description=desc,
            raw_http=True,
            derived_from=derived_from,
            from_cache=getattr(resp, "from_cache", None),
            cache_tier=getattr(resp, "cache_tier", None),
            from_wayback=getattr(resp, "from_wayback", None),
        )
        rel_name = str(fp.relative_to(store.data_dir.resolve())).replace("\\", "/")
        loc = figure_locator(fig_rec, source_file=rel_name, pmcid=norm_pmc)
        return {
            "pmcid": norm_pmc,
            "fig_id": fig_id,
            "label": label,
            "caption": caption,
            "graphic_href": graphic_href,
            "blocked": False,
            "saved": True,
            "filename": rel_name,
            "path": str(fp),
            "url": final_url,
            "sha256": acq._sha256_bytes(raw),
            "bytes": len(raw),
            "content_type": mime,
            "width": width,
            "height": height,
            "locator": loc,
        }

    return {
        "pmcid": norm_pmc,
        "fig_id": fig_id,
        "label": label,
        "graphic_href": graphic_href,
        "blocked": False,
        "saved": False,
        "error": last_err,
    }


# ── 3. Verified Bar-Chart / Histogram Digitization & Table Reconciliation ────


def _load_rgb_array(image_path: str | Path) -> Any:
    import numpy as np
    from PIL import Image

    with Image.open(Path(image_path)) as im:
        return np.asarray(im.convert("RGB"), dtype=np.uint8)


def detect_bar_chart_plot_bbox(
    image_path: str | Path,
    *,
    dark_threshold: int = 110,
    min_axis_frac: float = 0.35,
) -> tuple[int, int, int, int]:
    """Heuristically detect `(x_left, y_top, x_right, y_bottom)` axes frame of a vertical bar chart."""
    import numpy as np

    arr = _load_rgb_array(image_path)
    h, w, _ = arr.shape
    dark = arr.max(axis=2) <= int(dark_threshold)

    # X-axis: strongest dark horizontal span in bottom 55% of image
    y_search_start = max(1, int(0.45 * h))
    row_counts = dark[y_search_start:, :].sum(axis=1)
    best_y_off = int(np.argmax(row_counts))
    y_bottom = y_search_start + best_y_off
    if int(row_counts[best_y_off]) < int(min_axis_frac * w):
        raise ValueError(f"Could not detect horizontal x-axis line in {image_path} (pass explicit plot_bbox)")

    # Y-axis: strongest dark vertical span in left 40% of image above y_bottom
    x_search_end = max(2, int(0.40 * w))
    col_counts = dark[: y_bottom + 1, :x_search_end].sum(axis=0)
    x_left = int(np.argmax(col_counts))
    if int(col_counts[x_left]) < int(min_axis_frac * y_bottom):
        raise ValueError(f"Could not detect vertical y-axis line in {image_path} (pass explicit plot_bbox)")

    # Trace horizontal x-axis right extent from x_left
    x_cols = np.flatnonzero(dark[y_bottom, x_left:])
    x_right = int(x_left + x_cols[-1]) if x_cols.size else (w - 1)

    # Trace vertical y-axis upper extent above y_bottom
    y_rows = np.flatnonzero(dark[: y_bottom + 1, x_left])
    y_top = int(y_rows[0]) if y_rows.size else 0

    if x_right <= x_left + 10 or y_bottom <= y_top + 10:
        raise ValueError(f"Degenerate detected plot_bbox={(x_left, y_top, x_right, y_bottom)}; pass explicit plot_bbox")
    return (x_left, y_top, x_right, y_bottom)


def _bridge_grid_gaps(mask: Any, max_gap: int) -> Any:
    """Fill internal False runs of length `<= max_gap` strictly bounded above and below by True."""
    import numpy as np

    out = np.asarray(mask, dtype=bool).copy()
    n = int(out.size)
    if max_gap <= 0 or n < 3:
        return out
    i = 0
    while i < n:
        if out[i]:
            i += 1
            continue
        j = i
        while j < n and not out[j]:
            j += 1
        if i > 0 and j < n and (j - i) <= max_gap:
            out[i:j] = True
        i = j
    return out


def sample_dominant_bar_colors(
    image_path: str | Path,
    *,
    plot_bbox: tuple[int, int, int, int] | None = None,
    min_saturation: int = 30,
    max_colors: int = 4,
    merge_tol: float = 38.0,
) -> list[tuple[int, int, int]]:
    """Return up to `max_colors` dominant non-gray RGB bar colors inside `plot_bbox` (sorted by pixel count)."""
    import numpy as np

    img_p = Path(image_path)
    arr = _load_rgb_array(img_p)
    h, w, _ = arr.shape
    if plot_bbox is None:
        x_left, y_top, x_right, y_bottom = detect_bar_chart_plot_bbox(img_p)
    else:
        x_left, y_top, x_right, y_bottom = (int(plot_bbox[0]), int(plot_bbox[1]), int(plot_bbox[2]), int(plot_bbox[3]))
    if not (0 <= x_left < x_right < w and 0 <= y_top < y_bottom < h):
        raise ValueError(f"plot_bbox {(x_left, y_top, x_right, y_bottom)} out of bounds for image {(w, h)}")

    crop = arr[y_top:y_bottom, x_left:x_right, :]
    sat = crop.max(axis=2).astype(np.int16) - crop.min(axis=2).astype(np.int16)
    pix = crop[sat >= int(min_saturation)]
    if pix.size == 0:
        return []

    # Coarse 16-level RGB histogram quantization -> greedy cluster merging
    q = (pix // 16).astype(np.int32)
    keys = (q[:, 0] << 8) | (q[:, 1] << 4) | q[:, 2]
    uniq_k, counts = np.unique(keys, return_counts=True)
    order = np.argsort(-counts)
    tol_sq = float(merge_tol) ** 2
    clusters: list[tuple[int, tuple[int, int, int]]] = []
    for idx in order:
        k = int(uniq_k[idx])
        cnt = int(counts[idx])
        if cnt < 10:
            break
        mask_k = keys == k
        med = tuple(int(round(v)) for v in np.median(pix[mask_k], axis=0))
        if any(sum((a - b) ** 2 for a, b in zip(med, c_rgb)) <= tol_sq for _, c_rgb in clusters):
            continue
        clusters.append((cnt, med))
        if len(clusters) >= max(1, int(max_colors)):
            break
    return [rgb for _, rgb in clusters]


def digitize_bar_chart_image(
    image_path: str | Path,
    *,
    plot_bbox: tuple[int, int, int, int] | None,
    y_range: tuple[float, float],
    n_bins: int,
    series_colors: Mapping[str, Sequence[int]],
    bin_labels: Sequence[str] | None = None,
    color_tol: float = 42.0,
    bar_width_frac: float = 0.45,
    min_row_fill_frac: float = 0.40,
    bridge_grid_px: int = 2,
    x_pad_px: tuple[float, float] = (0.0, 0.0),
    trim_x_to_bars: bool = False,
    edge_bins_nonzero: bool = False,
    zero_height_policy: str = "error",
    round_to_int: bool = False,
    save_overlay_path: str | Path | None = None,
) -> dict[str, Any]:
    """Extract numeric single-series or stacked multi-series bar heights from a calibrated raster figure."""
    import numpy as np

    if zero_height_policy not in ("error", "baseline", "nan"):
        raise ValueError(f"zero_height_policy must be 'error', 'baseline', or 'nan', got {zero_height_policy!r}")
    if trim_x_to_bars and not edge_bins_nonzero:
        raise ValueError(
            "trim_x_to_bars=True collapses empty edge bins and causes temporal misalignment unless "
            "edge_bins_nonzero=True explicitly attests both first and last bins are visibly non-zero; "
            "pass explicit x_pad_px or plot_bbox otherwise"
        )

    img_p = Path(image_path)
    arr = _load_rgb_array(img_p)
    h, w, _ = arr.shape

    y_min, y_max = float(y_range[0]), float(y_range[1])
    if not (math.isfinite(y_min) and math.isfinite(y_max) and y_max > y_min):
        raise ValueError(f"y_range must be finite with y_max > y_min, got {y_range!r}")
    if int(n_bins) < 1:
        raise ValueError(f"n_bins must be >= 1, got {n_bins!r}")
    n_bins_i = int(n_bins)
    if not series_colors:
        raise ValueError("series_colors must define at least one series -> (R, G, B) mapping")
    if len(series_colors) > 1 and abs(y_min) > 1e-9:
        raise ValueError(f"Stacked multi-series bar digitization requires y_range starting at 0, got y_min={y_min}")

    labels = [str(x) for x in bin_labels] if bin_labels is not None else [f"bin_{i + 1:03d}" for i in range(n_bins_i)]
    if len(labels) != n_bins_i:
        raise ValueError(f"bin_labels length ({len(labels)}) must equal n_bins ({n_bins_i})")

    if plot_bbox is None:
        x_left, y_top, x_right, y_bottom = detect_bar_chart_plot_bbox(img_p)
    else:
        x_left, y_top, x_right, y_bottom = (int(plot_bbox[0]), int(plot_bbox[1]), int(plot_bbox[2]), int(plot_bbox[3]))

    if not (0 <= x_left < x_right < w and 0 <= y_top < y_bottom < h):
        raise ValueError(f"plot_bbox {(x_left, y_top, x_right, y_bottom)} out of bounds for image {(w, h)}")

    pad_l, pad_r = float(x_pad_px[0]), float(x_pad_px[1])
    if pad_l < 0.0 or pad_r < 0.0:
        raise ValueError(f"x_pad_px must be non-negative, got {x_pad_px!r}")
    crop_x_left, crop_x_right = x_left, x_right
    eff_x_left = float(x_left) + pad_l
    eff_x_right = float(x_right) - pad_r
    if eff_x_right <= eff_x_left:
        raise ValueError(f"x_pad_px={x_pad_px!r} leaves empty horizontal span inside plot_bbox={(x_left, y_top, x_right, y_bottom)}")

    series_names: list[str] = []
    color_vecs: list[list[float]] = []
    for sname, rgb in series_colors.items():
        if len(rgb) != 3 or any(not (0 <= int(c) <= 255) for c in rgb):
            raise ValueError(f"Invalid RGB color for series {sname!r}: {rgb!r}")
        series_names.append(str(sname))
        color_vecs.append([float(rgb[0]), float(rgb[1]), float(rgb[2])])
    palette = np.asarray(color_vecs, dtype=np.float32)  # (S, 3)
    tol_sq = float(color_tol) ** 2

    # Crop vertical plot span [y_top, y_bottom) so the bottom axis border line at y_bottom is excluded
    plot_rgb = arr[y_top:y_bottom, :, :].astype(np.float32)

    if trim_x_to_bars:
        roi_l = int(math.floor(eff_x_left))
        roi_r = int(math.ceil(eff_x_right))
        roi = plot_rgb[:, roi_l:roi_r, :]
        roi_diff = roi[:, :, None, :] - palette[None, None, :, :]
        roi_min_d2 = np.min(np.sum(roi_diff * roi_diff, axis=3), axis=2)
        col_hits = np.flatnonzero((roi_min_d2 <= tol_sq).sum(axis=0) >= 2)
        if col_hits.size >= 2 and int(col_hits[-1]) > int(col_hits[0]):
            # Measure first and last contiguous bar runs so narrow bars do not drift toward the edges
            first_end = 0
            while first_end + 1 < col_hits.size and int(col_hits[first_end + 1]) <= int(col_hits[first_end]) + 1:
                first_end += 1
            last_start = col_hits.size - 1
            while last_start - 1 >= 0 and int(col_hits[last_start - 1]) >= int(col_hits[last_start]) - 1:
                last_start -= 1
            first_cx = float(roi_l) + 0.5 * float(int(col_hits[0]) + int(col_hits[first_end]) + 1)
            last_cx = float(roi_l) + 0.5 * float(int(col_hits[last_start]) + int(col_hits[-1]) + 1)
            if n_bins_i >= 2 and last_cx > first_cx:
                step_est = (last_cx - first_cx) / float(n_bins_i - 1)
                eff_x_left = max(float(crop_x_left), first_cx - 0.5 * step_est)
                eff_x_right = min(float(crop_x_right), last_cx + 0.5 * step_est)
            else:
                eff_x_left = float(roi_l + int(col_hits[0]))
                eff_x_right = float(min(crop_x_right, roi_l + int(col_hits[-1]) + 1))

    plot_h = float(y_bottom - y_top)
    plot_w = float(eff_x_right - eff_x_left)
    dy_per_px = (y_max - y_min) / plot_h
    bin_step = plot_w / float(n_bins_i)
    half_slice = max(0.5, 0.5 * max(0.1, min(0.95, float(bar_width_frac))) * bin_step)

    series_out: dict[str, list[float | None]] = {s: [] for s in series_names}
    totals_out: list[float | None] = []
    rows_out: list[dict[str, Any]] = []
    bin_centers_x: list[float] = []
    total_px_per_bin: list[int] = []

    for bi in range(n_bins_i):
        cx = eff_x_left + (bi + 0.5) * bin_step
        bin_centers_x.append(cx)
        x0 = max(crop_x_left, int(math.floor(cx - half_slice)))
        x1 = min(crop_x_right, max(x0 + 1, int(math.ceil(cx + half_slice))))
        patch = plot_rgb[:, x0:x1, :]  # (H_plot, W_slice, 3)

        # Nearest-series assignment per pixel within color_tol (prevents double-counting across series)
        diff = patch[:, :, None, :] - palette[None, None, :, :]  # (H_plot, W_slice, S, 3)
        dist_sq = np.sum(diff * diff, axis=3)  # (H_plot, W_slice, S)
        nearest_idx = np.argmin(dist_sq, axis=2)  # (H_plot, W_slice)
        nearest_d2 = np.take_along_axis(dist_sq, nearest_idx[:, :, None], axis=2)[:, :, 0]
        matched_any = nearest_d2 <= tol_sq

        bin_total = 0.0
        bin_has_nan = False
        bin_total_px = 0
        for si, sname in enumerate(series_names):
            pix_match = matched_any & (nearest_idx == si)
            row_frac = pix_match.mean(axis=1)
            raw_mask = row_frac >= float(min_row_fill_frac)
            bridged_mask = _bridge_grid_gaps(raw_mask, int(bridge_grid_px))
            n_bridged = int(bridged_mask.sum() - raw_mask.sum())
            height_px = int(bridged_mask.sum())
            bin_total_px += height_px

            val: float | None
            raw_val: float | None
            if height_px == 0:
                if abs(y_min) <= 1e-9:
                    raw_val = 0.0
                    val = 0.0
                elif zero_height_policy == "baseline":
                    raw_val = y_min
                    val = float(round(raw_val)) if round_to_int else round(raw_val, 4)
                elif zero_height_policy == "nan":
                    raw_val = None
                    val = None
                    bin_has_nan = True
                else:
                    raise ValueError(
                        f"Zero-height bar in bin {labels[bi]!r} (series {sname!r}) on truncated y_range=({y_min}, {y_max}); "
                        "pass zero_height_policy='baseline' or 'nan' explicitly"
                    )
            else:
                raw_val = (y_min + height_px * dy_per_px) if len(series_names) == 1 else (height_px * dy_per_px)
                val = float(round(raw_val)) if round_to_int else round(raw_val, 4)

            unc = round((0.5 + 0.5 * n_bridged) * dy_per_px, 4)
            series_out[sname].append(val)
            if val is not None:
                bin_total += val
            rows_out.append({
                "bin_index": bi,
                "bin_label": labels[bi],
                "series": sname,
                "value": val,
                "raw_value": round(raw_val, 4) if raw_val is not None else None,
                "height_px": height_px,
                "bridged_rows": n_bridged,
                "uncertainty": unc,
            })

        totals_out.append(None if bin_has_nan else round(bin_total, 4))
        total_px_per_bin.append(bin_total_px)

    overlay_str: str | None = None
    if save_overlay_path is not None:
        from PIL import Image, ImageDraw

        ov_p = Path(save_overlay_path)
        ov_p.parent.mkdir(parents=True, exist_ok=True)
        # Crop overlay strictly to the calibrated plot_bbox so uncalibrated / holdout regions cannot leak visually
        crop_box = (crop_x_left, y_top, min(w, crop_x_right + 1), min(h, y_bottom + 1))
        with Image.open(img_p) as im:
            ov = im.convert("RGB").crop(crop_box)
        ov_w, ov_h = ov.size
        draw = ImageDraw.Draw(ov)
        draw.rectangle([0, 0, max(0, ov_w - 1), max(0, ov_h - 1)], outline=(220, 38, 38), width=2)
        for cx, tot_px in zip(bin_centers_x, total_px_per_bin):
            ix = max(0, min(ov_w - 1, int(round(cx)) - crop_x_left))
            draw.line([(ix, max(0, ov_h - 6)), (ix, max(0, ov_h - 1))], fill=(37, 99, 235), width=1)
            if tot_px > 0:
                yt = max(0, min(ov_h - 1, (y_bottom - y_top) - tot_px))
                draw.line([(max(0, ix - 3), yt), (min(ov_w - 1, ix + 3), yt)], fill=(22, 163, 74), width=2)
        ov.save(ov_p)
        overlay_str = str(ov_p)

    return {
        "image_path": str(img_p),
        "plot_bbox": [int(round(eff_x_left)), y_top, int(round(eff_x_right)), y_bottom],
        "crop_bbox": [crop_x_left, y_top, crop_x_right, y_bottom],
        "y_range": [y_min, y_max],
        "dy_per_pixel": round(dy_per_px, 6),
        "n_bins": n_bins_i,
        "bin_labels": labels,
        "series": series_out,
        "totals": totals_out,
        "rows": rows_out,
        "overlay_path": overlay_str,
    }


def reconcile_digitized_series_to_totals(
    values: Mapping[str, float] | Sequence[Mapping[str, Any]],
    *,
    group_totals: Mapping[str, float],
    period_to_group: Callable[[str], str | None],
    max_abs_err: float = 2.0,
    max_rel_err: float = 0.03,
    period_key: str = "bin_label",
    value_key: str = "value",
    series_filter: str | None = None,
    allow_unmapped: bool = False,
) -> dict[str, Any]:
    """Verify digitized fine-cadence bins sum to authoritative published coarse totals (never rescaling silently)."""
    if not group_totals:
        raise ValueError("group_totals must be a non-empty mapping of coarse group -> published total")

    grouped_sums: dict[str, float] = {str(g): 0.0 for g in group_totals}
    grouped_bins: dict[str, int] = {str(g): 0 for g in group_totals}
    mapped_periods_by_group: dict[str, list[str]] = {str(g): [] for g in group_totals}
    unmapped_periods: list[str] = []

    if isinstance(values, Mapping):
        items = [(str(k), v) for k, v in values.items()]
    else:
        items = []
        for row in values:
            if not isinstance(row, Mapping):
                continue
            if series_filter is not None and str(row.get("series") or "") != str(series_filter):
                continue
            pk = str(row.get(period_key) or "").strip()
            if not pk:
                continue
            items.append((pk, row.get(value_key)))

    for period, raw_val in items:
        if raw_val is None or not math.isfinite(float(raw_val)):
            raise ValueError(f"Non-finite or missing digitized value for period {period!r}: {raw_val!r}")
        val = float(raw_val)
        grp = period_to_group(period)
        if grp is None or str(grp) not in grouped_sums:
            unmapped_periods.append(period)
            continue
        gs = str(grp)
        grouped_sums[gs] += val
        grouped_bins[gs] += 1
        mapped_periods_by_group[gs].append(period)

    groups_report: dict[str, dict[str, Any]] = {}
    max_abs_obs = 0.0
    max_rel_obs = 0.0
    n_failed = 0
    validated_periods: list[str] = []

    for g_raw, pub_raw in group_totals.items():
        g = str(g_raw)
        pub = float(pub_raw)
        if not math.isfinite(pub):
            raise ValueError(f"Non-finite published total for group {g!r}: {pub_raw!r}")
        dig = grouped_sums[g]
        nb = grouped_bins[g]
        abs_err = abs(dig - pub)
        rel_err = (abs_err / abs(pub)) if abs(pub) > 0.0 else (0.0 if abs_err == 0.0 else float("inf"))
        tol = max(float(max_abs_err), float(max_rel_err) * abs(pub))
        passed = (nb > 0) and (abs_err <= tol + 1e-9)
        if not passed:
            n_failed += 1
        else:
            validated_periods.extend(mapped_periods_by_group[g])
        max_abs_obs = max(max_abs_obs, abs_err)
        if math.isfinite(rel_err):
            max_rel_obs = max(max_rel_obs, rel_err)
        groups_report[g] = {
            "digitized_sum": round(dig, 4),
            "published_total": round(pub, 4),
            "abs_err": round(abs_err, 4),
            "rel_err": round(rel_err, 4) if math.isfinite(rel_err) else None,
            "tolerance": round(tol, 4),
            "n_bins": nb,
            "passed": passed,
        }

    unmapped_ok = bool(allow_unmapped) or (len(unmapped_periods) == 0)
    return {
        "reconciled": (len(groups_report) > 0 and n_failed == 0 and unmapped_ok),
        "n_groups_checked": len(groups_report),
        "n_groups_failed": n_failed,
        "max_abs_err_observed": round(max_abs_obs, 4),
        "max_rel_err_observed": round(max_rel_obs, 4),
        "series_filter": series_filter,
        "allow_unmapped": bool(allow_unmapped),
        "unmapped_periods": unmapped_periods,
        "validated_periods": list(dict.fromkeys(validated_periods)),
        "groups": groups_report,
    }


def build_digitized_figure_provenance_source(
    *,
    source_id: str,
    filename: str,
    title: str,
    source_url: str,
    source_sha256: str,
    fig_locator: Mapping[str, Any],
    digitized: Mapping[str, Any],
    reconciliation: Mapping[str, Any] | None = None,
    series_name: str | None = None,
    allowed_bins: Sequence[str] | None = None,
    units: str = "",
    split: str = "train",
) -> dict[str, Any]:
    """Emit a `#544` `observation_provenance.json` source record for a digitized bar-chart figure."""
    bins = [str(b) for b in (digitized.get("bin_labels") or ())]
    ser_map = digitized.get("series") if isinstance(digitized.get("series"), Mapping) else {}
    if series_name is not None:
        if series_name not in ser_map:
            raise ValueError(f"Unknown series_name {series_name!r}; available series: {sorted(ser_map)}")
        counts = list(ser_map[series_name])
        effective_series: str | None = series_name
    elif len(ser_map) == 1:
        effective_series = next(iter(ser_map))
        counts = list(ser_map[effective_series])
    else:
        effective_series = None
        counts = list(digitized.get("totals") or [])

    if reconciliation is not None:
        rec_series = reconciliation.get("series_filter")
        if len(ser_map) > 1 and rec_series != effective_series:
            raise ValueError(
                f"Reconciliation series_filter={rec_series!r} does not match selected provenance series {effective_series!r}"
            )
        if len(ser_map) == 1 and rec_series is not None and rec_series != effective_series:
            raise ValueError(
                f"Reconciliation series_filter={rec_series!r} does not match single digitized series {effective_series!r}"
            )

    # Restrict provenance histogram to validated / explicitly allowed bins so unmapped holdout bins cannot leak
    if allowed_bins is not None:
        allowed_set = {str(b) for b in allowed_bins}
        if reconciliation is not None:
            unmapped_overlap = allowed_set.intersection(str(p) for p in (reconciliation.get("unmapped_periods") or ()))
            if unmapped_overlap:
                raise ValueError(f"allowed_bins includes unmapped/unverified periods: {sorted(unmapped_overlap)[:8]}")
        keep_idx = [i for i, b in enumerate(bins) if b in allowed_set]
    elif reconciliation is not None and (reconciliation.get("unmapped_periods") or "validated_periods" in reconciliation):
        valid_set = {str(p) for p in (reconciliation.get("validated_periods") or ())}
        keep_idx = [i for i, b in enumerate(bins) if b in valid_set]
    else:
        keep_idx = list(range(min(len(bins), len(counts))))

    out_bins = [bins[i] for i in keep_idx if i < len(counts)]
    out_counts = [counts[i] for i in keep_idx if i < len(counts)]
    # Emit numeric `bin_edges` (length len(counts) + 1) required by makeDigitizedHistSVG (#544 dashboard contract)
    bin_edges = list(range(len(out_counts) + 1))

    hist: dict[str, Any] = {
        "bin_edges": bin_edges,
        "bins": out_bins,
        "counts": out_counts,
        "series": effective_series,
        "units": str(units or ""),
        "plot_bbox": list(digitized.get("plot_bbox") or []),
        "y_range": list(digitized.get("y_range") or []),
        "dy_per_pixel": digitized.get("dy_per_pixel"),
    }
    if reconciliation is not None:
        hist["reconciled"] = bool(reconciliation.get("reconciled"))
        hist["max_abs_err"] = reconciliation.get("max_abs_err_observed")
        hist["max_rel_err"] = reconciliation.get("max_rel_err_observed")

    return {
        "source_id": str(source_id),
        "filename": str(filename),
        "title": str(title),
        "media_type": "digitized_histogram",
        "source_url": str(source_url),
        "source_sha256": str(source_sha256),
        "extraction_method": "digitized_bar_chart",
        "is_reconstructed": True,
        "units": str(units or ""),
        "role": "calibration",
        "split": str(split or "train"),
        "locator": dict(fig_locator),
        "histogram": hist,
    }
