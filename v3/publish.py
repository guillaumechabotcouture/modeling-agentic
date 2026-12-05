"""Read-only Stage 5 IMRaD Markdown -> styled Word (.docx) publisher.

Uses optional `python-docx` (lazy-imported) to convert a locked `publication_brief.md`
and its inline PNG figures into a clean executive/journal-ready Word document.
"""
from __future__ import annotations

import re
from pathlib import Path


_ALLOWED_IMG_EXTS = {".png", ".jpg", ".jpeg"}


def _resolve_img(img_ref: str, base_dir: Path) -> Path | None:
    """Resolve a Markdown image reference strictly inside `base_dir` (no path traversal or external symlinks)."""
    ref = (img_ref or "").strip()
    if not ref:
        return None
    root = base_dir.resolve()
    p = Path(ref)
    if p.is_absolute() or ".." in p.parts:
        return None
    for cand in (
        root / ref,
        root / p.name,
        root / "figures" / p.name,
    ):
        try:
            if cand.is_symlink():
                continue
            res = cand.resolve()
            if res != root and root not in res.parents:
                continue
            if res.is_file() and res.suffix.lower() in _ALLOWED_IMG_EXTS:
                return res
        except OSError:
            continue
    return None


def convert_md_to_docx(md_path: str | Path, out_docx: str | Path) -> dict[str, int]:
    """Convert IMRaD Markdown brief + referenced PNG figures into a styled .docx file."""
    try:
        from docx import Document
        from docx.enum.table import WD_TABLE_ALIGNMENT
        from docx.enum.text import WD_ALIGN_PARAGRAPH
        from docx.oxml import OxmlElement, parse_xml
        from docx.oxml.ns import nsdecls, qn
        from docx.shared import Inches, Pt, RGBColor
    except ImportError as exc:
        raise ImportError("python-docx is required for .docx export (pip install python-docx)") from exc

    navy = RGBColor(0x16, 0x32, 0x5C)
    slate = RGBColor(0x3B, 0x4C, 0x66)
    muted = RGBColor(0x55, 0x62, 0x70)
    dark = RGBColor(0x1F, 0x29, 0x33)

    def _shade(cell, fill_hex: str) -> None:
        tc_pr = cell._tc.get_or_add_tcPr()
        tc_pr.append(parse_xml(f'<w:shd {nsdecls("w")} w:fill="{fill_hex}"/>'))

    def _margins(cell, top: int = 45, bottom: int = 45, left: int = 80, right: int = 80) -> None:
        tc_pr = cell._tc.get_or_add_tcPr()
        tc_mar = OxmlElement("w:tcMar")
        for side, val in (("top", top), ("bottom", bottom), ("left", left), ("right", right)):
            node = OxmlElement(f"w:{side}")
            node.set(qn("w:w"), str(val))
            node.set(qn("w:type"), "dxa")
            tc_mar.append(node)
        tc_pr.append(tc_mar)

    inline_re = re.compile(r"(\*\*[^*]+\*\*|\*[^*]+\*|`[^`]+`)")

    def _add_runs(p, text: str, base_pt: float = 10.0, color=dark) -> None:
        for part in inline_re.split(text):
            if not part:
                continue
            if part.startswith("**") and part.endswith("**"):
                r = p.add_run(part[2:-2])
                r.bold = True
                r.font.size = Pt(base_pt)
                r.font.color.rgb = color
            elif part.startswith("*") and part.endswith("*"):
                r = p.add_run(part[1:-1])
                r.italic = True
                r.font.size = Pt(base_pt)
                r.font.color.rgb = color
            elif part.startswith("`") and part.endswith("`"):
                r = p.add_run(part[1:-1])
                r.font.name = "Menlo"
                r.font.size = Pt(max(8.5, base_pt - 1.0))
                r.font.color.rgb = slate
            else:
                r = p.add_run(part)
                r.font.size = Pt(base_pt)
                r.font.color.rgb = color

    def _add_table(doc, t_lines: list[str]) -> None:
        rows = []
        for ln in t_lines:
            s = ln.strip()
            if not s.startswith("|"):
                continue
            cells = [c.strip() for c in s.strip("|").split("|")]
            if all(re.fullmatch(r":?-+:?", c.replace(" ", "")) for c in cells):
                continue
            rows.append(cells)
        if not rows:
            return
        ncols = max(len(r) for r in rows)
        tbl = doc.add_table(rows=len(rows), cols=ncols)
        tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
        tbl.style = "Table Grid"
        for r_idx, r_data in enumerate(rows):
            row = tbl.rows[r_idx]
            for c_idx in range(ncols):
                val = r_data[c_idx] if c_idx < len(r_data) else ""
                cell = row.cells[c_idx]
                cell.text = ""
                p = cell.paragraphs[0]
                p.paragraph_format.space_before = Pt(2)
                p.paragraph_format.space_after = Pt(2)
                if r_idx == 0:
                    _shade(cell, "16325C")
                    r = p.add_run(re.sub(r"\*\*([^*]+)\*\*", r"\1", val))
                    r.bold = True
                    r.font.size = Pt(8.5)
                    r.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)
                else:
                    if r_idx % 2 == 0:
                        _shade(cell, "F3F6FA")
                    _add_runs(p, val, base_pt=8.5, color=dark)
                _margins(cell)
        sp = doc.add_paragraph()
        sp.paragraph_format.space_before = Pt(0)
        sp.paragraph_format.space_after = Pt(4)

    md_p = Path(md_path)
    out_p = Path(out_docx)
    base_dir = md_p.parent
    lines = md_p.read_text(encoding="utf-8").splitlines()

    doc = Document()
    for sec in doc.sections:
        sec.top_margin = Inches(0.75)
        sec.bottom_margin = Inches(0.75)
        sec.left_margin = Inches(0.8)
        sec.right_margin = Inches(0.8)
    normal = doc.styles["Normal"]
    normal.font.name = "Calibri"
    normal.font.size = Pt(10.0)
    normal.font.color.rgb = dark

    n_imgs = n_tables = 0
    i = 0
    while i < len(lines):
        s = lines[i].strip()
        if not s or s == "---":
            i += 1
            continue

        m_img = re.match(r"^!\[([^\]]*)\]\(([^)]+)\)", s)
        if m_img:
            cap, ref = m_img.group(1), m_img.group(2).strip()
            img_p = _resolve_img(ref, base_dir)
            if img_p:
                try:
                    p_img = doc.add_paragraph()
                    p_img.alignment = WD_ALIGN_PARAGRAPH.CENTER
                    p_img.paragraph_format.space_before = Pt(6)
                    p_img.paragraph_format.space_after = Pt(2)
                    p_img.add_run().add_picture(str(img_p), width=Inches(6.6))
                    n_imgs += 1
                except Exception:
                    img_p = None
                if img_p and cap:
                    p_cap = doc.add_paragraph()
                    p_cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
                    p_cap.paragraph_format.space_before = Pt(0)
                    p_cap.paragraph_format.space_after = Pt(8)
                    r = p_cap.add_run(cap)
                    r.italic = True
                    r.font.size = Pt(8.5)
                    r.font.color.rgb = muted
            i += 1
            continue

        if s.startswith("|") and i + 1 < len(lines) and lines[i + 1].strip().startswith("|"):
            t_lines = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                t_lines.append(lines[i])
                i += 1
            _add_table(doc, t_lines)
            n_tables += 1
            continue

        m_h = re.match(r"^(#{1,4})\s+(.*)$", s)
        if m_h:
            lvl = len(m_h.group(1))
            title = m_h.group(2).strip()
            p = doc.add_paragraph()
            p.paragraph_format.keep_with_next = True
            sizes = {1: (16, 6, 6, navy), 2: (13, 12, 4, navy), 3: (11, 8, 3, slate), 4: (10, 6, 2, slate)}
            sz, sb, sa, col = sizes[lvl]
            p.paragraph_format.space_before = Pt(sb)
            p.paragraph_format.space_after = Pt(sa)
            r = p.add_run(title)
            r.bold = True
            r.font.size = Pt(sz)
            r.font.color.rgb = col
            i += 1
            continue

        if s.startswith(">"):
            q_lines = []
            while i < len(lines) and lines[i].strip().startswith(">"):
                q_lines.append(lines[i].strip().lstrip(">").strip())
                i += 1
            p = doc.add_paragraph()
            p.paragraph_format.left_indent = Inches(0.3)
            p.paragraph_format.space_before = Pt(4)
            p.paragraph_format.space_after = Pt(6)
            _add_runs(p, " ".join(q_lines), base_pt=9.5, color=slate)
            continue

        m_b = re.match(r"^[-*]\s+(.*)$", s)
        if m_b:
            p = doc.add_paragraph(style="List Bullet")
            p.paragraph_format.space_before = Pt(1)
            p.paragraph_format.space_after = Pt(2)
            _add_runs(p, m_b.group(1), base_pt=9.8, color=dark)
            i += 1
            continue

        m_n = re.match(r"^(\d+\.)\s+(.*)$", s)
        if m_n:
            p = doc.add_paragraph(style="List Number")
            p.paragraph_format.space_before = Pt(1)
            p.paragraph_format.space_after = Pt(2)
            _add_runs(p, m_n.group(2), base_pt=9.8, color=dark)
            i += 1
            continue

        para_lines = [s]
        i += 1
        while i < len(lines):
            nxt = lines[i].strip()
            if (
                not nxt
                or nxt == "---"
                or nxt.startswith(("#", "|", ">", "![", "- ", "* "))
                or re.match(r"^\d+\.\s+", nxt)
            ):
                break
            para_lines.append(nxt)
            i += 1
        p = doc.add_paragraph()
        p.paragraph_format.space_before = Pt(2)
        p.paragraph_format.space_after = Pt(5)
        _add_runs(p, " ".join(para_lines), base_pt=10.0, color=dark)

    out_p.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(out_p))
    return {"bytes": int(out_p.stat().st_size), "n_figs": n_imgs, "n_tables": n_tables}
