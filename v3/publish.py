"""Read-only Stage 5 IMRaD Markdown -> styled Word (.docx) publisher & clean bundle helper."""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from v3.brief_format import (
    _split_yaml_frontmatter,
    build_governance_appendix,
    lint_brief_and_report,
    separate_governance_preamble,
)

_ALLOWED_IMG_EXTS = {".png", ".jpg", ".jpeg"}


def _resolve_img(img_ref: str, base_dir: Path) -> Path | None:
    """Resolve a Markdown image reference strictly inside `base_dir` (no path traversal or external symlinks)."""
    ref = (img_ref or "").strip()
    if not ref:
        return None
    root, p = base_dir.resolve(), Path(ref)
    if p.is_absolute() or ".." in p.parts:
        return None
    for cand in (root / ref, root / p.name, root / "figures" / p.name):
        try:
            if not cand.is_symlink():
                res = cand.resolve()
                if (res == root or root in res.parents) and res.is_file() and res.suffix.lower() in _ALLOWED_IMG_EXTS:
                    return res
        except OSError:
            continue
    return None


def convert_md_to_docx(md_path: str | Path, out_docx: str | Path, *, clean_preamble: bool = True) -> dict[str, int]:
    """Convert IMRaD Markdown brief + referenced PNG figures into a styled .docx file without mutating `md_path`."""
    try:
        from docx import Document
        from docx.enum.table import WD_TABLE_ALIGNMENT
        from docx.enum.text import WD_ALIGN_PARAGRAPH
        from docx.oxml import OxmlElement, parse_xml
        from docx.oxml.ns import nsdecls, qn
        from docx.shared import Inches, Pt, RGBColor
    except ImportError as exc:
        raise ImportError("python-docx is required for .docx export (pip install python-docx)") from exc

    navy, slate = RGBColor(0x16, 0x32, 0x5C), RGBColor(0x3B, 0x4C, 0x66)
    muted, dark = RGBColor(0x55, 0x62, 0x70), RGBColor(0x1F, 0x29, 0x33)
    inline_re = re.compile(r"(\*\*[^*]+\*\*|\*[^*]+\*|`[^`]+`)")

    def _shade(cell, fill_hex: str) -> None:
        cell._tc.get_or_add_tcPr().append(parse_xml(f'<w:shd {nsdecls("w")} w:fill="{fill_hex}"/>'))

    def _margins(cell) -> None:
        tc_mar = OxmlElement("w:tcMar")
        for side, val in (("top", 45), ("bottom", 45), ("left", 80), ("right", 80)):
            node = OxmlElement(f"w:{side}")
            node.set(qn("w:w"), str(val))
            node.set(qn("w:type"), "dxa")
            tc_mar.append(node)
        cell._tc.get_or_add_tcPr().append(tc_mar)

    def _add_runs(p, text: str, base_pt: float = 10.0, color=dark) -> None:
        for part in inline_re.split(text):
            if not part:
                continue
            if part.startswith("`") and part.endswith("`"):
                r = p.add_run(part[1:-1])
                r.font.name, r.font.size, r.font.color.rgb = "Menlo", Pt(max(8.5, base_pt - 1.0)), slate
                continue
            bold, ital = part.startswith("**") and part.endswith("**"), part.startswith("*") and part.endswith("*")
            r = p.add_run(part[2:-2] if bold else (part[1:-1] if ital else part))
            r.bold, r.italic, r.font.size, r.font.color.rgb = bold, (ital and not bold), Pt(base_pt), color

    def _para(doc, sb: float, sa: float, *, style: str | None = None, align=None):
        p = doc.add_paragraph(style=style) if style else doc.add_paragraph()
        p.paragraph_format.space_before, p.paragraph_format.space_after = Pt(sb), Pt(sa)
        if align is not None:
            p.alignment = align
        return p

    def _add_table(doc, t_lines: list[str]) -> None:
        rows = []
        for ln in t_lines:
            if ln.strip().startswith("|"):
                cells = [x.strip() for x in ln.strip().strip("|").split("|")]
                if not all(re.fullmatch(r":?-+:?", c.replace(" ", "")) for c in cells):
                    rows.append(cells)
        if not rows:
            return
        ncols = max(len(r) for r in rows)
        tbl = doc.add_table(rows=len(rows), cols=ncols)
        tbl.alignment, tbl.style = WD_TABLE_ALIGNMENT.CENTER, "Table Grid"
        for r_idx, r_data in enumerate(rows):
            for c_idx in range(ncols):
                val = r_data[c_idx] if c_idx < len(r_data) else ""
                cell = tbl.rows[r_idx].cells[c_idx]
                cell.text = ""
                p = cell.paragraphs[0]
                p.paragraph_format.space_before = p.paragraph_format.space_after = Pt(2)
                if r_idx == 0:
                    _shade(cell, "16325C")
                    r = p.add_run(re.sub(r"\*\*([^*]+)\*\*", r"\1", val))
                    r.bold, r.font.size, r.font.color.rgb = True, Pt(8.5), RGBColor(0xFF, 0xFF, 0xFF)
                else:
                    if r_idx % 2 == 0:
                        _shade(cell, "F3F6FA")
                    _add_runs(p, val, base_pt=8.5, color=dark)
                _margins(cell)
        _para(doc, 0, 4)

    md_p, out_p = Path(md_path), Path(out_docx)
    base_dir, raw_text = md_p.parent, md_p.read_text(encoding="utf-8")
    lines = _split_yaml_frontmatter(separate_governance_preamble(raw_text)[0].splitlines())[1] if clean_preamble else raw_text.splitlines()

    doc = Document()
    for sec in doc.sections:
        sec.top_margin = sec.bottom_margin = Inches(0.75)
        sec.left_margin = sec.right_margin = Inches(0.8)
    normal = doc.styles["Normal"]
    normal.font.name, normal.font.size, normal.font.color.rgb = "Calibri", Pt(10.0), dark

    n_imgs = n_tables = i = 0
    sizes = {1: (16, 6, 6, navy), 2: (13, 12, 4, navy), 3: (11, 8, 3, slate), 4: (10, 6, 2, slate)}
    while i < len(lines):
        s = lines[i].strip()
        if not s or s == "---":
            i += 1
        elif (m_img := re.match(r"^!\[([^\]]*)\]\(([^)]+)\)", s)):
            cap, img_p = m_img.group(1), _resolve_img(m_img.group(2).strip(), base_dir)
            if img_p:
                try:
                    _para(doc, 6, 2, align=WD_ALIGN_PARAGRAPH.CENTER).add_run().add_picture(str(img_p), width=Inches(6.6))
                    n_imgs += 1
                except Exception:
                    img_p = None
                if img_p and cap:
                    r = _para(doc, 0, 8, align=WD_ALIGN_PARAGRAPH.CENTER).add_run(cap)
                    r.italic, r.font.size, r.font.color.rgb = True, Pt(8.5), muted
            i += 1
        elif s.startswith("|") and i + 1 < len(lines) and lines[i + 1].strip().startswith("|"):
            t_lines = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                t_lines.append(lines[i])
                i += 1
            _add_table(doc, t_lines)
            n_tables += 1
        elif (m_h := re.match(r"^(#{1,4})\s+(.*)$", s)):
            sz, sb, sa, col = sizes[len(m_h.group(1))]
            p = _para(doc, sb, sa)
            p.paragraph_format.keep_with_next = True
            r = p.add_run(m_h.group(2).strip())
            r.bold, r.font.size, r.font.color.rgb = True, Pt(sz), col
            i += 1
        elif s.startswith(">"):
            q_lines = []
            while i < len(lines) and lines[i].strip().startswith(">"):
                q_lines.append(lines[i].strip().lstrip(">").strip())
                i += 1
            p = _para(doc, 4, 6)
            p.paragraph_format.left_indent = Inches(0.3)
            _add_runs(p, " ".join(q_lines), base_pt=9.5, color=slate)
        elif (m_b := re.match(r"^[-*]\s+(.*)$", s)):
            _add_runs(_para(doc, 1, 2, style="List Bullet"), m_b.group(1), base_pt=9.8, color=dark)
            i += 1
        elif (m_n := re.match(r"^(\d+\.)\s+(.*)$", s)):
            _add_runs(_para(doc, 1, 2, style="List Number"), m_n.group(2), base_pt=9.8, color=dark)
            i += 1
        else:
            para_lines, i = [s], i + 1
            while i < len(lines):
                nxt = lines[i].strip()
                if not nxt or nxt == "---" or nxt.startswith(("#", "|", ">", "![", "- ", "* ")) or re.match(r"^\d+\.\s+", nxt):
                    break
                para_lines.append(nxt)
                i += 1
            _add_runs(_para(doc, 2, 5), " ".join(para_lines), base_pt=10.0, color=dark)

    out_p.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(out_p))
    return {"bytes": int(out_p.stat().st_size), "n_figs": n_imgs, "n_tables": n_tables}


def _read_optional_json(path: Path) -> dict[str, Any] | None:
    if not path.is_file() or path.is_symlink():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except (OSError, json.JSONDecodeError):
        return None


def prepare_clean_publication_bundle(app_dir: str | Path, *, review_notice: str = "") -> dict[str, Any]:
    """Separate raw preambles from `publication_brief.md` into `governance_appendix.md` and lint (idempotent)."""
    root = Path(app_dir)
    if (root / "output").is_symlink():
        raise ValueError(f"Refusing to operate on symlinked output directory: {root / 'output'}")
    out_dir = root / "output" if (root / "output").is_dir() else root
    if out_dir.is_symlink():
        raise ValueError(f"Refusing to operate on symlinked output directory: {out_dir}")
    app_root = root if (root / "output").is_dir() else (root.parent if root.name == "output" else root)
    brief_p, appendix_p = out_dir / "publication_brief.md", out_dir / "governance_appendix.md"
    if not brief_p.is_file() or brief_p.is_symlink():
        raise FileNotFoundError(f"publication_brief.md not found under {out_dir}")
    if appendix_p.is_symlink():
        raise ValueError(f"Refusing to write through symlinked governance_appendix.md: {appendix_p}")

    valid_handoff: dict[str, Any] | None = None
    if (app_root / "v3_handoff.json").is_file() and not (app_root / "v3_handoff.json").is_symlink():
        try:
            from v3 import handoff as _handoff
            valid_handoff = _handoff._validated_handoff(app_root)
        except Exception:
            valid_handoff = None

    raw_brief = brief_p.read_text(encoding="utf-8")
    clean_brief, extracted_gov = separate_governance_preamble(raw_brief)
    report_p = out_dir / "report.md"
    report_md = report_p.read_text(encoding="utf-8") if (report_p.is_file() and not report_p.is_symlink()) else ""
    answer_json = _read_optional_json(out_dir / "answer.json")
    holdout_meta = _read_optional_json(out_dir / "holdout_seal_audit.json")
    specialist = _read_optional_json(out_dir / "claim_review.json") or _read_optional_json(out_dir / "specialist_review.json")
    repro = (
        _read_optional_json(out_dir / "verification.json")
        or _read_optional_json(app_root / "v3_verify_report.json")
        or _read_optional_json(out_dir / "repro_audit.json")
    )

    was_cleaned = bool(extracted_gov.strip()) and clean_brief != raw_brief
    notice_clean = (review_notice or "").strip()
    prior = appendix_p.read_text(encoding="utf-8") if appendix_p.is_file() else ""
    need_notice = bool(notice_clean) and notice_clean not in prior
    mutated = False
    if was_cleaned or need_notice:
        if was_cleaned:
            brief_p.write_text(clean_brief, encoding="utf-8")
        app_md = build_governance_appendix(
            extracted_gov, holdout_meta=holdout_meta, specialist_summary=specialist, repro_meta=repro, review_notice=notice_clean,
        )
        if prior.strip() and prior.strip() not in app_md:
            app_md = app_md.rstrip() + "\n\n## 5. Prior Governance Appendix Content\n\n" + prior.strip() + "\n"
        appendix_p.write_text(app_md, encoding="utf-8")
        mutated = True
    elif not appendix_p.is_file() and any(m is not None for m in (holdout_meta, specialist, repro)):
        appendix_p.write_text(build_governance_appendix("", holdout_meta=holdout_meta, specialist_summary=specialist, repro_meta=repro), encoding="utf-8")
        mutated = True

    if mutated and valid_handoff is not None:
        from v3 import handoff as _handoff
        _handoff.write_handoff(app_root, verification={"ok": valid_handoff.get("modeling") == "verified"}, publication=str(valid_handoff.get("publication") or "published"))

    return {
        "brief_path": str(brief_p),
        "governance_appendix_path": str(appendix_p) if appendix_p.is_file() else None,
        "preamble_stripped": was_cleaned,
        "extracted_preamble_chars": len(extracted_gov),
        "lint": lint_brief_and_report(clean_brief, report_md=report_md, answer_json=answer_json),
    }
