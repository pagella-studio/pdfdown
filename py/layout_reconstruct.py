"""Academic PDF layout reconstruction, table recovery, math restoration, and Markdown serialization."""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from onnx_models import LayoutBox, OnnxFormulaRecognizer
from pdf_extract import ExtractedTable, GraphicRegion, PageData, PdfDocumentExtractor, TextLine, TextSpan


MATH_FONT_HINTS = (
    "cmmi",
    "cmsy",
    "cmex",
    "msam",
    "msbm",
    "eufm",
    "cambriamath",
    "stix",
    "symbol",
    "mt-extra",
    "math",
    "euclid",
)

GREEK_AND_MATH_MAP: dict[str, str] = {
    "α": r"\alpha",
    "β": r"\beta",
    "γ": r"\gamma",
    "δ": r"\delta",
    "ε": r"\varepsilon",
    "ϵ": r"\epsilon",
    "ζ": r"\zeta",
    "η": r"\eta",
    "θ": r"\theta",
    "λ": r"\lambda",
    "μ": r"\mu",
    "ν": r"\nu",
    "ξ": r"\xi",
    "π": r"\pi",
    "ρ": r"\rho",
    "σ": r"\sigma",
    "τ": r"\tau",
    "φ": r"\varphi",
    "ϕ": r"\phi",
    "χ": r"\chi",
    "ψ": r"\psi",
    "ω": r"\omega",
    "Γ": r"\Gamma",
    "Δ": r"\Delta",
    "∆": r"\Delta",
    "Θ": r"\Theta",
    "Λ": r"\Lambda",
    "Ξ": r"\Xi",
    "Π": r"\Pi",
    "Σ": r"\Sigma",
    "Φ": r"\Phi",
    "Ψ": r"\Psi",
    "Ω": r"\Omega",
    "±": r"\pm",
    "×": r"\times",
    "÷": r"\div",
    "≤": r"\le",
    "≥": r"\ge",
    "≠": r"\ne",
    "≈": r"\approx",
    "∞": r"\infty",
    "∑": r"\sum",
    "∏": r"\prod",
    "∫": r"\int",
    "∂": r"\partial",
    "∇": r"\nabla",
    "∈": r"\in",
    "∉": r"\notin",
    "⊂": r"\subset",
    "⊆": r"\subseteq",
    "∪": r"\cup",
    "∩": r"\cap",
    "→": r"\to",
    "⇒": r"\Rightarrow",
    "⇔": r"\Leftrightarrow",
    "·": r"\cdot",
    "−": "-",
}

# Common private-encoding / Symbol-font glyph artifacts produced by pdfminer on older publisher fonts.
MATH_GARBLE_MAP = str.maketrans({
    "ð": "(",
    "Þ": ")",
    "¼": "=",
    "\ufffd": "",
})
CID_ARTIFACT_RE = re.compile(r"\(cid:\d+\)")

FIG_CAPTION_RE = re.compile(r"^\s*(图\s*\d+(?:[.\-]\d+)?|Fig(?:ure)?\.?\s*\d+(?:[.\-]\d+)?)\b", re.IGNORECASE)
TABLE_CAPTION_RE = re.compile(r"^\s*(表\s*\d+(?:[.\-]\d+)?|Table\s*\d+(?:[.\-]\d+)?)\b", re.IGNORECASE)
EQ_TAG_RE = re.compile(r"(?:\s|^)[\(（]\s*(\d+(?:[.\-]\d+)*[a-zA-Z]?)\s*[\)）]\s*$")
FOOTNOTE_RE = re.compile(r"^\s*(?:(\d{1,2})\s+|([①②③④⑤⑥⑦⑧⑨⑩]))(.+)$")
PAGE_NUM_RE = re.compile(r"^\s*[-—–]?\s*\d{1,4}\s*[-—–]?\s*$")

# Matches real numbered academic headings (with OR without space after dot, e.g. "3.1.1.Wellbore..." or "3.1 Model...")
# while strictly rejecting decimals like "0.01 and...", "37.67 MPa", "0.5 m/s".
NUMBERED_HEADING_RE = re.compile(
    r"^\s*([1-9]\d*(?:\.\d+){0,3})\.?\s*([A-Z\u4e00-\u9fff][^\n]{1,120})$"
)
DECIMAL_UNIT_RE = re.compile(
    r"^\s*\d+\.\d+\s*(?:MPa|kPa|Pa|kN|N|m/s|mm|cm|m|km|kg|g|s|ms|%|°C|K|Hz|and\b|to\b|is\b|was\b|has\b|with\b|of\b|in\b)",
    re.IGNORECASE,
)

NAMED_HEADING_RE = re.compile(
    r"^\s*(?:"
    r"(?:摘要|摘\s*要|关键词|引言|绪论|结论|致谢|参考文献|附录)|"
    r"(?:Abstract|Keywords?|Article\s+History|Introduction|Nomenclature|Related\s+Work|"
    r"Methods?|Methodology|Experiments?|Results?|Discussion|Conclusion|Conclusions|"
    r"Acknowledgments?|Acknowledgements?|Disclosure\s+statement|Funding|References|Appendix)|"
    r"(?:[一二三四五六七八九十]+、\S+)"
    r")\s*$",
    re.IGNORECASE,
)

COVER_MARKERS = (
    "to cite this article:",
    "to link to this article:",
    "full terms & conditions of access and use",
    "downloaded from",
    "submit your article to this journal",
)

REF_START_RE = re.compile(
    r"^\s*(?:\[\d+\]\s*|\d+\.\s+[A-Z\u4e00-\u9fff]|[A-ZÀ-Ý][A-Za-zÀ-ÿ'\-]+,\s+[A-Z]\.)"
)
TERMINAL_PUNCT = set(".!?。！？；;：:…")


@dataclass
class DocElement:
    kind: str  # "heading" | "paragraph" | "formula" | "figure" | "table" | "footnote" | "reference"
    page: int
    text: str = ""
    level: int = 2
    x0: float = 0.0
    y0: float = 0.0
    x1: float = 0.0
    y1: float = 0.0
    wide: bool = False
    image_rel: str = ""
    caption: str = ""
    caption_short: str = ""
    table_rows: list[list[str]] = field(default_factory=list)
    note: str = ""
    footnote_id: str = ""
    in_references: bool = False


def _is_cjk(ch: str) -> bool:
    code = ord(ch)
    return 0x4E00 <= code <= 0x9FFF or 0x3400 <= code <= 0x4DBF or 0x3000 <= code <= 0x303F


def _sanitize_text(text: str) -> str:
    cleaned = CID_ARTIFACT_RE.sub("-", text).translate(MATH_GARBLE_MAP)
    return cleaned


def _join_text_fragments(a: str, b: str) -> str:
    left = a.rstrip()
    right = b.lstrip()
    if not left:
        return right
    if not right:
        return left
    if left.endswith("-") and len(left) >= 2 and left[-2].isalpha() and right[0].isalpha():
        return left[:-1] + right
    if _is_cjk(left[-1]) or _is_cjk(right[0]):
        return left + right
    return f"{left} {right}"


def _is_math_font(font: str) -> bool:
    lower = (font or "").lower()
    return any(hint in lower for hint in MATH_FONT_HINTS)


def _to_latex_symbols(text: str) -> str:
    text = _sanitize_text(text)
    out: list[str] = []
    for ch in text:
        mapped = GREEK_AND_MATH_MAP.get(ch)
        if mapped:
            out.append(mapped + (" " if mapped.startswith("\\") else ""))
        else:
            out.append(ch)
    return "".join(out).strip()


def _replace_inline_symbols_in_prose(text: str) -> str:
    """Wrap ONLY individual Greek/math symbols inside regular prose without wrapping whole English sentences."""
    text = _sanitize_text(text)
    if not any(ch in GREEK_AND_MATH_MAP for ch in text):
        return text
    out: list[str] = []
    buf: list[str] = []

    def flush_buf() -> None:
        if buf:
            out.append("$" + " ".join(buf).strip() + "$")
            buf.clear()

    for ch in text:
        mapped = GREEK_AND_MATH_MAP.get(ch)
        if mapped:
            buf.append(mapped)
        else:
            flush_buf()
            out.append(ch)
    flush_buf()
    return "".join(out)


def _format_line_with_inline_math(line: TextLine, body_size: float) -> str:
    """Reconstruct a text line while preserving inline variables, Greek symbols, and sub/superscripts
    without ever wrapping multi-word prose sentences in `$...$`."""
    base_y = line.baseline_y
    line_size = max(line.avg_size, body_size * 0.8, 6.0)

    tokens: list[tuple[str, str]] = []  # (kind: "text"|"math"|"sup"|"sub", value)

    for sp in line.spans:
        raw = _sanitize_text(sp.text)
        if not raw:
            continue
        stripped = raw.strip()
        if not stripped:
            tokens.append(("text", " "))
            continue

        dy = sp.baseline_y - base_y
        is_small = sp.size <= line_size * 0.84
        if is_small and dy < -line_size * 0.18 and len(stripped) <= 8:
            tokens.append(("sup", _to_latex_symbols(stripped)))
            continue
        if is_small and dy > line_size * 0.12 and len(stripped) <= 8:
            tokens.append(("sub", _to_latex_symbols(stripped)))
            continue

        word_count = len(re.findall(r"[A-Za-z]{2,}", stripped))
        is_short_math = len(stripped) <= 18 and word_count <= 1
        has_greek_or_op = any(ch in GREEK_AND_MATH_MAP for ch in stripped)
        is_single_italic_var = sp.is_italic and re.fullmatch(r"[A-Za-z]", stripped) is not None

        if is_short_math and (_is_math_font(sp.font) or has_greek_or_op or is_single_italic_var):
            tokens.append(("math", _to_latex_symbols(stripped)))
        else:
            tokens.append(("text", _replace_inline_symbols_in_prose(raw)))

    out: list[str] = []
    i = 0
    n = len(tokens)
    while i < n:
        kind, val = tokens[i]
        if kind == "text":
            if i + 1 < n and tokens[i + 1][0] in ("sup", "sub"):
                # Attach superscript/subscript only to a short variable/unit token (e.g. m/s^2, x_i, kg/m^3),
                # never to a full author surname like "Zhang^a".
                m = re.search(r"([A-Za-z0-9\)\]]{1,3})$", val)
                is_word_tail = re.search(r"[A-Za-z]{4,}$", val) is not None
                if m and not is_word_tail:
                    prefix = val[: m.start()]
                    var = m.group(1)
                    if prefix:
                        out.append(prefix)
                    expr = var
                    j = i + 1
                    while j < n and tokens[j][0] in ("sup", "sub", "math"):
                        tk, tv = tokens[j]
                        if tk == "sup":
                            expr += f"^{{{tv}}}" if len(tv) > 1 else f"^{tv}"
                        elif tk == "sub":
                            expr += f"_{{{tv}}}" if len(tv) > 1 else f"_{tv}"
                        else:
                            expr += f" {tv}"
                        j += 1
                    out.append(f"${expr.strip()}$")
                    i = j
                    continue
            out.append(val)
            i += 1
            continue

        expr_parts: list[str] = []
        while i < n and tokens[i][0] in ("math", "sup", "sub"):
            tk, tv = tokens[i]
            if tk == "sup":
                if expr_parts:
                    expr_parts[-1] += f"^{{{tv}}}" if len(tv) > 1 else f"^{tv}"
                else:
                    expr_parts.append(f"^{{{tv}}}")
            elif tk == "sub":
                if expr_parts:
                    expr_parts[-1] += f"_{{{tv}}}" if len(tv) > 1 else f"_{tv}"
                else:
                    expr_parts.append(f"_{{{tv}}}")
            else:
                expr_parts.append(tv)
            i += 1
        expr = " ".join(p for p in expr_parts if p).strip()
        if expr:
            out.append(f"${expr}$")

    joined = "".join(out)
    joined = re.sub(r"\$\s*\$", " ", joined)
    return re.sub(r"[ \t]{2,}", " ", joined).strip()


def _looks_like_display_formula(line: TextLine, page_width: float) -> bool:
    txt = _sanitize_text(line.text).strip()
    if not txt or len(txt) > 160:
        return False
    if FIG_CAPTION_RE.match(txt) or TABLE_CAPTION_RE.match(txt):
        return False
    # Reject normal English prose sentences (e.g. "It can be known from formula (1) to formula (14)").
    words = re.findall(r"[A-Za-z]{3,}", txt)
    if len(words) >= 4:
        return False
    has_tag = EQ_TAG_RE.search(txt) is not None
    math_chars = sum(1 for ch in txt if ch in GREEK_AND_MATH_MAP or ch in "=+-*/^_<>[]{}|")
    math_span_ratio = sum(len(s.text) for s in line.spans if _is_math_font(s.font)) / max(len(txt), 1)
    centered = line.x0 > page_width * 0.14 and (page_width - line.x1) > page_width * 0.08
    if has_tag and (math_chars >= 2 or math_span_ratio >= 0.25 or "=" in txt):
        return True
    if centered and ("=" in txt) and (math_chars >= 4 or math_span_ratio >= 0.35):
        return True
    return False


def _estimate_body_font_size(pages: list[PageData]) -> float:
    counter: Counter[float] = Counter()
    for page in pages:
        for line in page.lines:
            for sp in line.spans:
                cnt = sum(1 for c in sp.text if not c.isspace())
                if cnt > 0:
                    counter[round(sp.size * 2) / 2.0] += cnt
    if not counter:
        return 10.0
    return float(counter.most_common(1)[0][0])


def _detect_repeated_headers_footers(pages: list[PageData]) -> set[str]:
    if len(pages) < 2:
        return set()
    top_counts: Counter[str] = Counter()
    bot_counts: Counter[str] = Counter()
    for page in pages:
        for line in page.lines:
            txt = re.sub(r"\d+", "#", line.text.strip())
            if not txt or len(txt) > 120:
                continue
            if line.y1 <= page.height * 0.09:
                top_counts[txt] += 1
            elif line.y0 >= page.height * 0.91:
                bot_counts[txt] += 1
    threshold = max(2, int(len(pages) * 0.45))
    repeated = {k for k, v in top_counts.items() if v >= threshold}
    repeated |= {k for k, v in bot_counts.items() if v >= threshold}
    return repeated


def _is_publisher_cover_page(pages: list[PageData]) -> bool:
    """Detect publisher download cover sheet (e.g. Taylor & Francis / Elsevier Page 1)."""
    if len(pages) < 2:
        return False
    p1_text = " ".join(ln.text.strip().lower() for ln in pages[0].lines)
    if not any(marker in p1_text for marker in COVER_MARKERS):
        return False
    p2_text = " ".join(ln.text.strip().lower() for ln in pages[1].lines)
    return "abstract" in p2_text or "摘要" in p2_text or "introduction" in p2_text


def _box_contains_center(
    inner: tuple[float, float, float, float],
    outer: tuple[float, float, float, float],
    margin: float = 3.0,
) -> bool:
    cx = (inner[0] + inner[2]) / 2.0
    cy = (inner[1] + inner[3]) / 2.0
    return (outer[0] - margin) <= cx <= (outer[2] + margin) and (outer[1] - margin) <= cy <= (outer[3] + margin)


def _line_overlaps_box(line: TextLine, x0: float, y0: float, x1: float, y1: float, margin: float = 2.5) -> bool:
    return _box_contains_center((line.x0, line.y0, line.x1, line.y1), (x0, y0, x1, y1), margin=margin)


def _boxes_overlap_ratio(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    ix0 = max(a[0], b[0])
    iy0 = max(a[1], b[1])
    ix1 = min(a[2], b[2])
    iy1 = min(a[3], b[3])
    inter = max(0.0, ix1 - ix0) * max(0.0, iy1 - iy0)
    area_a = max(1.0, (a[2] - a[0]) * (a[3] - a[1]))
    return inter / area_a


def _extract_table_from_lines(
    box: tuple[float, float, float, float],
    page_lines: list[TextLine],
    body_size: float,
) -> ExtractedTable:
    """Reconstruct a structured table from native text spans inside a table bounding box.

    Handles both three-line academic tables (no vertical rules) and ruled grid tables.
    Falls back to `has_merged_header=True` when genuine multi-column merged headers are detected.
    """
    tx0, ty0, tx1, ty1 = box
    in_lines = [ln for ln in page_lines if _line_overlaps_box(ln, tx0, ty0, tx1, ty1, margin=3.0)]
    if len(in_lines) < 2:
        return ExtractedTable(tx0, ty0, tx1, ty1, rows=[], has_merged_header=True)

    # 1. Split each line into horizontal cell fragments whenever there's a column gap.
    @dataclass
    class Frag:
        x0: float
        y0: float
        x1: float
        y1: float
        text: str

    frags: list[Frag] = []
    gap_thresh = max(body_size * 0.55, 4.0)
    for ln in in_lines:
        spans = [s for s in sorted(ln.spans, key=lambda s: s.x0) if s.text.strip()]
        if not spans:
            continue
        cur: list[TextSpan] = [spans[0]]
        for sp in spans[1:]:
            if sp.x0 - cur[-1].x1 >= gap_thresh:
                sub = TextLine(cur, cur[0].x0, min(s.y0 for s in cur), cur[-1].x1, max(s.y1 for s in cur))
                txt = _format_line_with_inline_math(sub, body_size)
                if txt:
                    frags.append(Frag(sub.x0, sub.y0, sub.x1, sub.y1, txt))
                cur = [sp]
            else:
                cur.append(sp)
        if cur:
            sub = TextLine(cur, cur[0].x0, min(s.y0 for s in cur), cur[-1].x1, max(s.y1 for s in cur))
            txt = _format_line_with_inline_math(sub, body_size)
            if txt:
                frags.append(Frag(sub.x0, sub.y0, sub.x1, sub.y1, txt))

    if len(frags) < 4:
        return ExtractedTable(tx0, ty0, tx1, ty1, rows=[], has_merged_header=True)

    # 2. Group fragments into horizontal rows by Y-center proximity.
    frags.sort(key=lambda f: ((f.y0 + f.y1) / 2.0, f.x0))
    row_groups: list[list[Frag]] = []
    row_tol = max(body_size * 0.65, 5.0)
    for f in frags:
        cy = (f.y0 + f.y1) / 2.0
        if row_groups:
            prev_cy = sum((p.y0 + p.y1) / 2.0 for p in row_groups[-1]) / len(row_groups[-1])
            if abs(cy - prev_cy) <= row_tol:
                row_groups[-1].append(f)
                continue
        row_groups.append([f])

    if len(row_groups) < 2:
        return ExtractedTable(tx0, ty0, tx1, ty1, rows=[], has_merged_header=True)

    for rg in row_groups:
        rg.sort(key=lambda f: f.x0)

    # 3. Discover column intervals by projecting X-intervals of multi-cell rows.
    # Ignore any single-fragment full-width note/title row when building column boundaries.
    table_w = max(tx1 - tx0, 1.0)
    intervals: list[list[float]] = []
    for rg in row_groups:
        if len(rg) == 1 and (rg[0].x1 - rg[0].x0) > table_w * 0.72:
            continue
        for f in rg:
            intervals.append([f.x0, f.x1])

    if not intervals:
        return ExtractedTable(tx0, ty0, tx1, ty1, rows=[], has_merged_header=True)

    intervals.sort(key=lambda iv: iv[0])
    col_bounds: list[list[float]] = [intervals[0]]
    for iv in intervals[1:]:
        if iv[0] <= col_bounds[-1][1] + 0.5:
            col_bounds[-1][1] = max(col_bounds[-1][1], iv[1])
        else:
            col_bounds.append(iv)

    num_cols = len(col_bounds)
    if num_cols < 2 or num_cols > 14:
        return ExtractedTable(tx0, ty0, tx1, ty1, rows=[], has_merged_header=True)

    # 4. Detect genuine multi-column merged headers (a fragment in row 0..1 spanning >=2 column intervals).
    has_merged_header = False
    for rg in row_groups[: min(2, len(row_groups))]:
        for f in rg:
            spanned = sum(
                1
                for cb in col_bounds
                if min(f.x1, cb[1]) - max(f.x0, cb[0]) > 4.0
            )
            if spanned >= 2:
                has_merged_header = True
                break
        if has_merged_header:
            break

    # 5. Map each row group to column cells, merging wrapped continuation lines into the previous row.
    def best_col(f: Frag) -> int:
        fc = (f.x0 + f.x1) / 2.0
        best_idx = 0
        best_dist = 1e9
        for ci, cb in enumerate(col_bounds):
            if cb[0] - 2.0 <= fc <= cb[1] + 2.0:
                return ci
            dist = min(abs(fc - cb[0]), abs(fc - cb[1]))
            if dist < best_dist:
                best_dist = dist
                best_idx = ci
        return best_idx

    rows: list[list[str]] = []
    for r_idx, rg in enumerate(row_groups):
        cells = [""] * num_cols
        for f in rg:
            ci = best_col(f)
            cells[ci] = _join_text_fragments(cells[ci], f.text) if cells[ci] else f.text
        non_empty = [ci for ci, c in enumerate(cells) if c.strip()]
        if not non_empty:
            continue
        # Continuation line inside a body row (first column empty, only middle/description columns filled).
        if r_idx >= 2 and rows and not cells[0].strip() and len(non_empty) <= max(1, num_cols // 2):
            for ci in non_empty:
                rows[-1][ci] = _join_text_fragments(rows[-1][ci], cells[ci]) if rows[-1][ci] else cells[ci]
        else:
            rows.append(cells)

    if len(rows) < 2:
        return ExtractedTable(tx0, ty0, tx1, ty1, rows=[], has_merged_header=True)

    return ExtractedTable(tx0, ty0, tx1, ty1, rows=rows, has_merged_header=has_merged_header)


def _heading_level_from_text(text: str, avg_size: float, body_size: float, is_first_content_page: bool, y0: float) -> int:
    clean = text.strip()
    if is_first_content_page and avg_size >= body_size * 1.32 and y0 < 260:
        return 1
    m = NUMBERED_HEADING_RE.match(clean)
    if m:
        depth = m.group(1).count(".")
        return min(4, 2 + depth)
    if NAMED_HEADING_RE.match(clean):
        return 2
    if avg_size >= body_size * 1.22:
        return 2
    return 3


def _classify_heading_level_fallback(line: TextLine, body_size: float, is_first_content_page: bool) -> int | None:
    """Fallback heading classifier when ONNX layout boxes are not available."""
    txt = _sanitize_text(line.text).strip()
    if not txt or len(txt) > 140:
        return None
    if FIG_CAPTION_RE.match(txt) or TABLE_CAPTION_RE.match(txt) or DECIMAL_UNIT_RE.match(txt):
        return None
    size_ratio = line.avg_size / max(body_size, 1.0)
    is_bold = any(s.is_bold for s in line.spans if s.text.strip())
    if is_first_content_page and size_ratio >= 1.35 and line.y0 < 280:
        return 1
    if NAMED_HEADING_RE.match(txt):
        return 2
    m = NUMBERED_HEADING_RE.match(txt)
    if m and (is_bold or size_ratio >= 1.04 or len(txt) <= 75):
        return min(4, 2 + m.group(1).count("."))
    if size_ratio >= 1.24:
        return 2
    if is_bold and size_ratio >= 1.08 and len(txt) <= 80 and txt[-1] not in TERMINAL_PUNCT:
        return 3
    return None


def _sort_blocks_in_reading_order(blocks: list[tuple[tuple[float, float, float, float], Any]], page_width: float) -> list[Any]:
    """Sort layout blocks in column-aware reading order:
    full-width bands split the page vertically; within each band, left column top-to-bottom then right column."""
    if not blocks:
        return []
    mid = page_width * 0.5
    sorted_all = sorted(blocks, key=lambda pair: (round(pair[0][1], 1), pair[0][0]))

    def has_side_by_side_sibling(idx: int, bbox: tuple[float, float, float, float]) -> bool:
        x0, y0, x1, y1 = bbox
        for j, (ob, _) in enumerate(sorted_all):
            if j == idx:
                continue
            ox0, oy0, ox1, oy1 = ob
            y_overlap = min(y1, oy1) - max(y0, oy0) > 6.0
            x_disjoint = ox0 >= x1 - 4.0 or x0 >= ox1 - 4.0
            if y_overlap and x_disjoint:
                return True
        return False

    # Group vertically overlapping bands separated by clear horizontal whitespace or full-width blocks.
    tagged: list[tuple[str, tuple[float, float, float, float], Any]] = []
    for idx, (bbox, item) in enumerate(sorted_all):
        x0, y0, x1, y1 = bbox
        w = x1 - x0
        is_wide = (
            w >= page_width * 0.58
            and x0 < mid - 20.0
            and x1 > mid + 20.0
            and not has_side_by_side_sibling(idx, bbox)
        )
        if is_wide:
            tagged.append(("wide", bbox, item))
        elif (x0 + x1) / 2.0 < mid:
            tagged.append(("left", bbox, item))
        else:
            tagged.append(("right", bbox, item))

    result: list[Any] = []
    left_buf: list[tuple[tuple[float, float, float, float], Any]] = []
    right_buf: list[tuple[tuple[float, float, float, float], Any]] = []
    band_max_y = -1e9

    def flush() -> None:
        nonlocal band_max_y
        if left_buf:
            left_buf.sort(key=lambda pair: (round(pair[0][1], 1), pair[0][0]))
            result.extend(it for _, it in left_buf)
            left_buf.clear()
        if right_buf:
            right_buf.sort(key=lambda pair: (round(pair[0][1], 1), pair[0][0]))
            result.extend(it for _, it in right_buf)
            right_buf.clear()
        band_max_y = -1e9

    for kind, bbox, item in tagged:
        if kind == "wide":
            flush()
            result.append(item)
        else:
            # If this block starts cleanly below ALL blocks in the current side-by-side band (e.g. body below abstract+keywords),
            # flush the upper band first so upper-right sidebar never leaks below lower-left body!
            if (left_buf or right_buf) and bbox[1] > band_max_y + 14.0:
                flush()
            band_max_y = max(band_max_y, bbox[3])
            if kind == "left":
                left_buf.append((bbox, item))
            else:
                right_buf.append((bbox, item))
    flush()
    return result


def _render_markdown_table(rows: list[list[str]]) -> str:
    if not rows:
        return ""
    col_count = max(len(r) for r in rows)
    norm_rows = [r + [""] * (col_count - len(r)) for r in rows]

    def esc(cell: str) -> str:
        return cell.replace("|", r"\|").replace("\n", " ").strip()

    header = "| " + " | ".join(esc(c) for c in norm_rows[0]) + " |"
    sep = "| " + " | ".join("---" for _ in range(col_count)) + " |"
    body = ["| " + " | ".join(esc(c) for c in row) + " |" for row in norm_rows[1:]]
    return "\n".join([header, sep, *body])


def _extract_caption_short(caption: str, fallback: str) -> str:
    m = FIG_CAPTION_RE.match(caption) or TABLE_CAPTION_RE.match(caption)
    if m:
        return m.group(1).strip()
    return fallback


def _build_display_formula_element(
    extractor: PdfDocumentExtractor,
    pno: int,
    bbox: tuple[float, float, float, float],
    lines: list[TextLine],
    formula_caption_text: str,
    formula_recognizer: OnnxFormulaRecognizer | None,
) -> DocElement:
    """Restore display formula with `\tag{...}`, preferring local Pix2Text-MFR ONNX recognition."""
    tags: list[str] = []
    if formula_caption_text:
        for m in re.finditer(r"[\(（]\s*(\d+(?:[.\-]\d+)*[a-zA-Z]?)\s*[\)）]", formula_caption_text):
            tags.append(m.group(1))

    raw_lines = [_sanitize_text(ln.text).strip() for ln in lines if ln.text.strip()]
    stripped_lines: list[str] = []
    for raw in raw_lines:
        m = EQ_TAG_RE.search(raw)
        if m:
            if m.group(1) not in tags:
                tags.append(m.group(1))
            stripped_lines.append(raw[: m.start()].strip())
        else:
            stripped_lines.append(raw)

    latex_body = ""
    if formula_recognizer is not None and formula_recognizer.available:
        crop = extractor.crop_region(pno, bbox, dpi=250, pad=2.5)
        recognized = formula_recognizer.recognize(crop)
        if recognized:
            latex_body = recognized

    if not latex_body:
        converted = [_to_latex_symbols(s) for s in stripped_lines if s]
        if len(converted) > 1:
            latex_body = " \\\\\n".join(converted)
        elif converted:
            latex_body = converted[0]

    if tags:
        if len(tags) == 1:
            if r"\tag{" not in latex_body:
                latex_body = f"{latex_body} \\tag{{{tags[0]}}}"
        else:
            sub_lines = [s.strip() for s in latex_body.split("\\\\") if s.strip()]
            if len(sub_lines) == len(tags):
                latex_body = " \\\\\n".join(
                    f"{sub} \\tag{{{t}}}" if r"\tag{" not in sub else sub
                    for sub, t in zip(sub_lines, tags)
                )
            else:
                tag_str = ", ".join(tags)
                latex_body = f"{latex_body} \\tag{{{tag_str}}}"

    note = ""
    if not latex_body.strip():
        note = f"<!-- PDFdown: 第 {pno} 页公式未能可靠识别，请核对原文 -->"
    return DocElement(
        kind="formula",
        page=pno,
        text=latex_body.strip(),
        x0=bbox[0],
        y0=bbox[1],
        x1=bbox[2],
        y1=bbox[3],
        note=note,
    )


def _split_reference_lines(lines: list[TextLine], body_size: float) -> list[str]:
    """Split a References block into individual citation entries using hanging indent & author-year starts."""
    if not lines:
        return []
    ordered = sorted(lines, key=lambda l: (round(l.y0, 1), l.x0))
    min_x = min(ln.x0 for ln in ordered)
    entries: list[str] = []
    cur = ""
    for ln in ordered:
        txt = _format_line_with_inline_math(ln, body_size)
        if not txt:
            continue
        is_left_aligned = ln.x0 <= min_x + 4.0
        is_new_ref = is_left_aligned and (
            REF_START_RE.match(txt) is not None
            or (cur and cur.rstrip()[-1] in ".!?" and len(cur) > 40)
        )
        if cur and is_new_ref:
            entries.append(cur.strip())
            cur = txt
        else:
            cur = _join_text_fragments(cur, txt) if cur else txt
    if cur.strip():
        entries.append(cur.strip())
    return entries


def reconstruct_document(
    extractor: PdfDocumentExtractor,
    pages: list[PageData],
    page_layout_boxes: dict[int, list[LayoutBox]],
    formula_recognizer: OnnxFormulaRecognizer | None,
    assets_dir: Path,
) -> tuple[str, dict[str, int]]:
    """Reconstruct full academic Markdown document and save cropped assets."""
    skip_cover = _is_publisher_cover_page(pages)
    content_pages = pages[1:] if skip_cover else pages
    first_content_pno = content_pages[0].page_number if content_pages else 1

    body_size = _estimate_body_font_size(content_pages)
    repeated_hf = _detect_repeated_headers_footers(content_pages)
    assets_dir.mkdir(parents=True, exist_ok=True)

    elements: list[DocElement] = []
    footnotes: list[DocElement] = []
    stats = {"figures": 0, "tables": 0, "formulas": 0}
    in_references = False

    for page in content_pages:
        pno = page.page_number
        is_first_page = pno == first_content_pno
        layout_boxes = page_layout_boxes.get(pno, [])

        if layout_boxes:
            page_elems, page_fns, in_references = _reconstruct_page_with_onnx(
                extractor=extractor,
                page=page,
                layout_boxes=layout_boxes,
                body_size=body_size,
                repeated_hf=repeated_hf,
                is_first_page=is_first_page,
                in_references=in_references,
                formula_recognizer=formula_recognizer,
                assets_dir=assets_dir,
                stats=stats,
            )
            elements.extend(page_elems)
            footnotes.extend(page_fns)
        else:
            page_elems, page_fns, in_references = _reconstruct_page_geometric(
                extractor=extractor,
                page=page,
                body_size=body_size,
                repeated_hf=repeated_hf,
                is_first_page=is_first_page,
                in_references=in_references,
                formula_recognizer=formula_recognizer,
                assets_dir=assets_dir,
                stats=stats,
            )
            elements.extend(page_elems)
            footnotes.extend(page_fns)

    final_elements = _merge_split_paragraphs(elements)

    md_blocks: list[str] = []
    for elem in final_elements:
        if elem.kind == "heading":
            hashes = "#" * max(1, min(6, elem.level))
            md_blocks.append(f"{hashes} {elem.text}")
        elif elem.kind in ("paragraph", "reference"):
            md_blocks.append(elem.text)
        elif elem.kind == "formula":
            block = f"$$\n{elem.text}\n$$"
            if elem.note:
                block = f"{elem.note}\n{block}"
            md_blocks.append(block)
        elif elem.kind == "figure":
            parts: list[str] = []
            if elem.note:
                parts.append(elem.note)
            alt = elem.caption_short or f"图（第 {elem.page} 页）"
            parts.append(f"![{alt}]({elem.image_rel})")
            if elem.caption:
                parts.append(elem.caption)
            md_blocks.append("\n\n".join(parts))
        elif elem.kind == "table":
            parts = []
            if elem.note:
                parts.append(elem.note)
            if elem.caption:
                parts.append(elem.caption)
            if elem.table_rows:
                parts.append(_render_markdown_table(elem.table_rows))
            elif elem.image_rel:
                alt = elem.caption_short or f"表（第 {elem.page} 页）"
                parts.append(f"![{alt}]({elem.image_rel})")
            md_blocks.append("\n\n".join(parts))

    if footnotes:
        fn_lines = [f"[^{fn.footnote_id}]: {fn.text}（第 {fn.page} 页）" for fn in footnotes]
        md_blocks.append("\n".join(fn_lines))

    markdown = "\n\n".join(b for b in md_blocks if b.strip()).strip() + "\n"
    return markdown, stats


def _reconstruct_page_with_onnx(
    extractor: PdfDocumentExtractor,
    page: PageData,
    layout_boxes: list[LayoutBox],
    body_size: float,
    repeated_hf: set[str],
    is_first_page: bool,
    in_references: bool,
    formula_recognizer: OnnxFormulaRecognizer | None,
    assets_dir: Path,
    stats: dict[str, int],
) -> tuple[list[DocElement], list[DocElement], bool]:
    """Block-first page reconstruction driven by DocLayout-YOLO ONNX boxes."""
    pno = page.page_number
    abandon_boxes = [b for b in layout_boxes if b.label == "abandon"]
    fig_cap_boxes = [b for b in layout_boxes if b.label == "figure_caption"]
    tbl_cap_boxes = [b for b in layout_boxes if b.label == "table_caption"]
    form_cap_boxes = [b for b in layout_boxes if b.label == "formula_caption"]

    # Helper to gather native lines inside any layout box.
    def lines_in_box(b: LayoutBox, margin: float = 3.0) -> list[TextLine]:
        matched = [ln for ln in page.lines if _line_overlaps_box(ln, b.x0, b.y0, b.x1, b.y1, margin=margin)]
        matched.sort(key=lambda l: (round(l.y0, 1), l.x0))
        return matched

    def text_of_box(b: LayoutBox) -> str:
        lns = lines_in_box(b)
        acc = ""
        for ln in lns:
            t = _format_line_with_inline_math(ln, body_size)
            acc = _join_text_fragments(acc, t) if acc else t
        return acc.strip()

    def spans_text_in_box(b: LayoutBox, margin: float = 4.0) -> str:
        pieces: list[str] = []
        for ln in page.lines:
            for sp in ln.spans:
                if sp.text.strip() and _box_contains_center((sp.x0, sp.y0, sp.x1, sp.y1), (b.x0, b.y0, b.x1, b.y1), margin=margin):
                    pieces.append(_sanitize_text(sp.text).strip())
        return " ".join(pieces).strip()

    def formula_caption_text(b: LayoutBox) -> str:
        txt = spans_text_in_box(b, margin=8.0)
        if not txt and formula_recognizer is not None and formula_recognizer.available:
            crop = extractor.crop_region(pno, (b.x0, b.y0, b.x1, b.y1), dpi=220, pad=2.0)
            txt = formula_recognizer.recognize(crop) or ""
        return txt

    # Pre-extract caption texts for pairing.
    fig_caps = [(b, text_of_box(b)) for b in fig_cap_boxes]
    tbl_caps = [(b, text_of_box(b)) for b in tbl_cap_boxes]
    form_caps = [(b, formula_caption_text(b)) for b in form_cap_boxes]
    used_fig_caps: set[int] = set()
    used_tbl_caps: set[int] = set()
    used_form_caps: set[int] = set()

    # Build primary ordered layout blocks (excluding abandon & already-paired captions).
    primary_blocks: list[tuple[tuple[float, float, float, float], LayoutBox]] = []
    for b in layout_boxes:
        if b.label in ("abandon", "figure_caption", "table_caption", "formula_caption", "table_footnote"):
            continue
        # Drop any figure that significantly overlaps an abandon box (e.g. journal header logo).
        if b.label == "figure":
            if any(_boxes_overlap_ratio((b.x0, b.y0, b.x1, b.y1), (a.x0, a.y0, a.x1, a.y1)) > 0.35 for a in abandon_boxes):
                continue
            if is_first_page and b.y1 < page.height * 0.14:
                continue
        primary_blocks.append(((b.x0, b.y0, b.x1, b.y1), b))

    ordered_boxes: list[LayoutBox] = _sort_blocks_in_reading_order(primary_blocks, page.width)

    elements: list[DocElement] = []
    footnotes: list[DocElement] = []
    fig_counter = 0
    tbl_counter = 0
    cur_in_refs = in_references

    for b in ordered_boxes:
        if b.label == "title":
            lns = lines_in_box(b)
            if not lns:
                continue
            title_text = ""
            for ln in lns:
                t = _format_line_with_inline_math(ln, body_size)
                title_text = _join_text_fragments(title_text, t) if title_text else t
            title_text = title_text.strip()
            if not title_text or DECIMAL_UNIT_RE.match(title_text):
                continue
            avg_sz = sum(ln.avg_size for ln in lns) / len(lns)
            level = _heading_level_from_text(title_text, avg_sz, body_size, is_first_page, b.y0)
            if re.match(r"^\s*(?:references|参考文献)\s*$", title_text, re.IGNORECASE):
                cur_in_refs = True
            elements.append(
                DocElement(
                    kind="heading",
                    page=pno,
                    level=level,
                    text=title_text,
                    x0=b.x0,
                    y0=b.y0,
                    x1=b.x1,
                    y1=b.y1,
                )
            )

        elif b.label == "plain_text":
            lns = [
                ln
                for ln in lines_in_box(b)
                if not any(_line_overlaps_box(ln, a.x0, a.y0, a.x1, a.y1) for a in abandon_boxes)
            ]
            if not lns:
                continue
            if cur_in_refs:
                for entry in _split_reference_lines(lns, body_size):
                    elements.append(
                        DocElement(
                            kind="reference",
                            page=pno,
                            text=entry,
                            x0=b.x0,
                            y0=b.y0,
                            x1=b.x1,
                            y1=b.y1,
                            in_references=True,
                        )
                    )
                continue

            # Split sub-paragraphs inside a plain_text box when there's an inline numbered subheading
            # or clear first-line indent after terminal punctuation.
            para_buf = ""
            prev_ln: TextLine | None = None
            min_x = min(ln.x0 for ln in lns)
            for ln in lns:
                raw_txt = _sanitize_text(ln.text).strip()
                if not raw_txt:
                    continue
                norm_hf = re.sub(r"\d+", "#", raw_txt)
                if (ln.y1 <= page.height * 0.08 or ln.y0 >= page.height * 0.92) and (
                    norm_hf in repeated_hf or PAGE_NUM_RE.match(raw_txt)
                ):
                    continue

                # Check if a numbered subheading (e.g. "5.4.1.1.Isotropic materials.") is embedded inside plain_text.
                is_bold_line = any(s.is_bold for s in ln.spans if s.text.strip())
                m_head = NUMBERED_HEADING_RE.match(raw_txt)
                if (
                    m_head
                    and not DECIMAL_UNIT_RE.match(raw_txt)
                    and (is_bold_line or len(raw_txt) <= 68)
                    and (not para_buf or para_buf[-1] in TERMINAL_PUNCT)
                ):
                    if para_buf:
                        elements.append(DocElement(kind="paragraph", page=pno, text=para_buf, x0=b.x0, y0=b.y0, x1=b.x1, y1=b.y1))
                        para_buf = ""
                    # If the line has "5.4.1.1.Isotropic materials. The model assumes...", split heading from body.
                    dot_split = re.match(r"^(\s*[1-9]\d*(?:\.\d+){0,3}\.?\s*[^.]{2,65}\.)\s+([A-Z].+)$", raw_txt)
                    if dot_split:
                        lvl = min(4, 2 + m_head.group(1).count("."))
                        elements.append(DocElement(kind="heading", page=pno, level=lvl, text=dot_split.group(1).strip(), x0=ln.x0, y0=ln.y0, x1=ln.x1, y1=ln.y1))
                        para_buf = dot_split.group(2).strip()
                        prev_ln = ln
                        continue
                    lvl = min(4, 2 + m_head.group(1).count("."))
                    elements.append(DocElement(kind="heading", page=pno, level=lvl, text=_format_line_with_inline_math(ln, body_size), x0=ln.x0, y0=ln.y0, x1=ln.x1, y1=ln.y1))
                    prev_ln = ln
                    continue

                formatted = _format_line_with_inline_math(ln, body_size)
                if not formatted:
                    continue
                if prev_ln is not None and para_buf:
                    indented = (ln.x0 - min_x) >= body_size * 1.1 and para_buf[-1] in TERMINAL_PUNCT
                    big_gap = (ln.y0 - prev_ln.y1) > body_size * 1.35
                    if indented or big_gap:
                        elements.append(DocElement(kind="paragraph", page=pno, text=para_buf, x0=b.x0, y0=b.y0, x1=b.x1, y1=prev_ln.y1))
                        para_buf = formatted
                        prev_ln = ln
                        continue
                para_buf = _join_text_fragments(para_buf, formatted) if para_buf else formatted
                prev_ln = ln

            if para_buf:
                elements.append(DocElement(kind="paragraph", page=pno, text=para_buf, x0=b.x0, y0=b.y0, x1=b.x1, y1=b.y1))

        elif b.label == "isolate_formula":
            # Pair with nearest formula_caption on the same horizontal band.
            best_fc = -1
            best_dy = 35.0
            fcy = (b.y0 + b.y1) / 2.0
            for fi, (fcb, _) in enumerate(form_caps):
                if fi in used_form_caps:
                    continue
                dy = abs((fcb.y0 + fcb.y1) / 2.0 - fcy)
                same_col = (fcb.x0 >= b.x0 - 20.0) and (abs(fcb.x0 - b.x1) < page.width * 0.45)
                if same_col and dy < best_dy:
                    best_dy = dy
                    best_fc = fi
            fc_text = ""
            if best_fc >= 0:
                used_form_caps.add(best_fc)
                fc_text = form_caps[best_fc][1]

            elem = _build_display_formula_element(
                extractor=extractor,
                pno=pno,
                bbox=(b.x0, b.y0, b.x1, b.y1),
                lines=lines_in_box(b),
                formula_caption_text=fc_text,
                formula_recognizer=formula_recognizer,
            )
            stats["formulas"] += 1
            elements.append(elem)

        elif b.label == "figure":
            fig_counter += 1
            best_ci = -1
            best_dist = 120.0
            for ci, (cb, ctxt) in enumerate(fig_caps):
                if ci in used_fig_caps or not ctxt:
                    continue
                dist = min(abs(cb.y0 - b.y1), abs(b.y0 - cb.y1))
                horiz_ok = min(cb.x1, b.x1) - max(cb.x0, b.x0) > -120.0
                if horiz_ok and dist < best_dist:
                    best_dist = dist
                    best_ci = ci
            cap_text = ""
            if best_ci >= 0:
                used_fig_caps.add(best_ci)
                cap_text = fig_caps[best_ci][1]

            crop = extractor.crop_region(pno, (b.x0, b.y0, b.x1, b.y1), dpi=220)
            if crop is not None:
                fname = f"fig_p{pno}_{fig_counter}.png"
                crop.save(assets_dir / fname, format="PNG")
                stats["figures"] += 1
                elements.append(
                    DocElement(
                        kind="figure",
                        page=pno,
                        x0=b.x0,
                        y0=b.y0,
                        x1=b.x1,
                        y1=b.y1,
                        image_rel=f"./assets/{fname}",
                        caption=cap_text,
                        caption_short=_extract_caption_short(cap_text, f"图（第 {pno} 页）"),
                    )
                )

        elif b.label == "table":
            tbl_counter += 1
            best_ci = -1
            best_dist = 120.0
            for ci, (cb, ctxt) in enumerate(tbl_caps):
                if ci in used_tbl_caps or not ctxt:
                    continue
                dist = min(abs(b.y0 - cb.y1), abs(cb.y0 - b.y1))
                if dist < best_dist:
                    best_dist = dist
                    best_ci = ci
            cap_text = ""
            if best_ci >= 0:
                used_tbl_caps.add(best_ci)
                cap_text = tbl_caps[best_ci][1]

            # Prefer PyMuPDF's native table if one matches this box, else reconstruct via native text coordinates!
            matched_tbl = next(
                (t for t in page.tables if abs(t.x0 - b.x0) < 30 and abs(t.y0 - b.y0) < 30 and len(t.rows) >= 2),
                None,
            )
            if matched_tbl is None:
                matched_tbl = _extract_table_from_lines((b.x0, b.y0, b.x1, b.y1), page.lines, body_size)

            stats["tables"] += 1
            if matched_tbl.has_merged_header or len(matched_tbl.rows) < 2:
                crop = extractor.crop_region(pno, (b.x0, b.y0, b.x1, b.y1), dpi=240)
                img_rel = ""
                if crop is not None:
                    fname = f"table_p{pno}_{tbl_counter}.png"
                    crop.save(assets_dir / fname, format="PNG")
                    img_rel = f"./assets/{fname}"
                elements.append(
                    DocElement(
                        kind="table",
                        page=pno,
                        x0=b.x0,
                        y0=b.y0,
                        x1=b.x1,
                        y1=b.y1,
                        image_rel=img_rel,
                        caption=cap_text,
                        caption_short=_extract_caption_short(cap_text, f"表（第 {pno} 页）"),
                        note=f"<!-- PDFdown: 第 {pno} 页复杂表格已保留裁图，请核对 -->",
                    )
                )
            else:
                elements.append(
                    DocElement(
                        kind="table",
                        page=pno,
                        x0=b.x0,
                        y0=b.y0,
                        x1=b.x1,
                        y1=b.y1,
                        table_rows=matched_tbl.rows,
                        caption=cap_text,
                        caption_short=_extract_caption_short(cap_text, f"表（第 {pno} 页）"),
                    )
                )

    return elements, footnotes, cur_in_refs


def _reconstruct_page_geometric(
    extractor: PdfDocumentExtractor,
    page: PageData,
    body_size: float,
    repeated_hf: set[str],
    is_first_page: bool,
    in_references: bool,
    formula_recognizer: OnnxFormulaRecognizer | None,
    assets_dir: Path,
    stats: dict[str, int],
) -> tuple[list[DocElement], list[DocElement], bool]:
    """Geometric fallback reconstruction when ONNX layout model is not installed."""
    pno = page.page_number
    page_tables = list(page.tables)
    page_figures = list(page.graphics)
    body_lines: list[TextLine] = []
    page_captions: list[tuple[str, TextLine]] = []
    footnotes: list[DocElement] = []

    for line in page.lines:
        raw_txt = _sanitize_text(line.text).strip()
        if not raw_txt:
            continue
        norm_hf = re.sub(r"\d+", "#", raw_txt)
        if (line.y1 <= page.height * 0.09 or line.y0 >= page.height * 0.91) and (
            norm_hf in repeated_hf or PAGE_NUM_RE.match(raw_txt)
        ):
            continue
        if any(_line_overlaps_box(line, t.x0, t.y0, t.x1, t.y1) for t in page_tables):
            continue
        if FIG_CAPTION_RE.match(raw_txt):
            page_captions.append(("figure", line))
            continue
        if TABLE_CAPTION_RE.match(raw_txt):
            page_captions.append(("table", line))
            continue
        if line.y0 >= page.height * 0.80 and line.avg_size <= body_size * 0.90:
            fm = FOOTNOTE_RE.match(raw_txt)
            if fm:
                fid = fm.group(1) or str("①②③④⑤⑥⑦⑧⑨⑩".index(fm.group(2)) + 1)
                footnotes.append(DocElement(kind="footnote", page=pno, footnote_id=f"{pno}-{fid}", text=fm.group(3).strip()))
                continue
        if any(_line_overlaps_box(line, f.x0, f.y0, f.x1, f.y1) for f in page_figures):
            continue
        body_lines.append(line)

    used_captions: set[int] = set()
    media_elements: list[DocElement] = []

    for idx, fig in enumerate(page_figures, start=1):
        best_ci = -1
        best_dist = 120.0
        for ci, (ck, cl) in enumerate(page_captions):
            if ci in used_captions or ck != "figure":
                continue
            dist = min(abs(cl.y0 - fig.y1), abs(fig.y0 - cl.y1))
            if dist < best_dist:
                best_dist = dist
                best_ci = ci
        cap_text = ""
        if best_ci >= 0:
            used_captions.add(best_ci)
            cap_text = _format_line_with_inline_math(page_captions[best_ci][1], body_size)
        crop = extractor.crop_region(pno, (fig.x0, fig.y0, fig.x1, fig.y1), dpi=220)
        if crop is not None:
            fname = f"fig_p{pno}_{idx}.png"
            crop.save(assets_dir / fname, format="PNG")
            stats["figures"] += 1
            media_elements.append(
                DocElement(
                    kind="figure",
                    page=pno,
                    x0=fig.x0,
                    y0=fig.y0,
                    x1=fig.x1,
                    y1=fig.y1,
                    image_rel=f"./assets/{fname}",
                    caption=cap_text,
                    caption_short=_extract_caption_short(cap_text, f"图（第 {pno} 页）"),
                )
            )

    for idx, tbl in enumerate(page_tables, start=1):
        best_ci = -1
        best_dist = 120.0
        for ci, (ck, cl) in enumerate(page_captions):
            if ci in used_captions or ck != "table":
                continue
            dist = min(abs(tbl.y0 - cl.y1), abs(cl.y0 - tbl.y1))
            if dist < best_dist:
                best_dist = dist
                best_ci = ci
        cap_text = ""
        if best_ci >= 0:
            used_captions.add(best_ci)
            cap_text = _format_line_with_inline_math(page_captions[best_ci][1], body_size)
        stats["tables"] += 1
        if tbl.has_merged_header or len(tbl.rows) < 2:
            crop = extractor.crop_region(pno, (tbl.x0, tbl.y0, tbl.x1, tbl.y1), dpi=240)
            img_rel = ""
            if crop is not None:
                fname = f"table_p{pno}_{idx}.png"
                crop.save(assets_dir / fname, format="PNG")
                img_rel = f"./assets/{fname}"
            media_elements.append(
                DocElement(
                    kind="table",
                    page=pno,
                    x0=tbl.x0,
                    y0=tbl.y0,
                    x1=tbl.x1,
                    y1=tbl.y1,
                    image_rel=img_rel,
                    caption=cap_text,
                    caption_short=_extract_caption_short(cap_text, f"表（第 {pno} 页）"),
                    note=f"<!-- PDFdown: 第 {pno} 页复杂表格已保留裁图，请核对 -->",
                )
            )
        else:
            media_elements.append(
                DocElement(
                    kind="table",
                    page=pno,
                    x0=tbl.x0,
                    y0=tbl.y0,
                    x1=tbl.x1,
                    y1=tbl.y1,
                    table_rows=tbl.rows,
                    caption=cap_text,
                    caption_short=_extract_caption_short(cap_text, f"表（第 {pno} 页）"),
                )
            )

    for ci, (_, cl) in enumerate(page_captions):
        if ci not in used_captions:
            body_lines.append(cl)

    ordered = _sort_blocks_in_reading_order([((ln.x0, ln.y0, ln.x1, ln.y1), ln) for ln in body_lines], page.width)
    page_elements: list[DocElement] = []
    cur_in_refs = in_references

    for line in ordered:
        heading_level = _classify_heading_level_fallback(line, body_size, is_first_page)
        if heading_level is not None:
            text = _format_line_with_inline_math(line, body_size)
            if re.match(r"^\s*(?:references|参考文献)\s*$", text, re.IGNORECASE):
                cur_in_refs = True
            if (
                page_elements
                and page_elements[-1].kind == "heading"
                and page_elements[-1].level == heading_level
                and abs(line.y0 - page_elements[-1].y1) <= line.avg_size * 1.4
            ):
                page_elements[-1].text = _join_text_fragments(page_elements[-1].text, text)
                page_elements[-1].y1 = max(page_elements[-1].y1, line.y1)
            else:
                page_elements.append(DocElement(kind="heading", page=pno, level=heading_level, text=text, x0=line.x0, y0=line.y0, x1=line.x1, y1=line.y1))
            continue

        if _looks_like_display_formula(line, page.width):
            elem = _build_display_formula_element(
                extractor=extractor,
                pno=pno,
                bbox=(line.x0, line.y0, line.x1, line.y1),
                lines=[line],
                formula_caption_text="",
                formula_recognizer=formula_recognizer,
            )
            stats["formulas"] += 1
            page_elements.append(elem)
            continue

        formatted = _format_line_with_inline_math(line, body_size)
        if not formatted:
            continue

        if page_elements and page_elements[-1].kind == "paragraph":
            prev = page_elements[-1]
            same_col = abs(line.x0 - prev.x0) <= page.width * 0.25 or abs(line.x1 - prev.x1) <= page.width * 0.25
            vgap = line.y0 - prev.y1
            indented_new = (line.x0 - prev.x0) >= body_size * 1.25 and (prev.text[-1] in TERMINAL_PUNCT if prev.text else False)
            if same_col and -4.0 <= vgap <= body_size * 1.55 and not indented_new:
                prev.text = _join_text_fragments(prev.text, formatted)
                prev.y1 = max(prev.y1, line.y1)
                prev.x1 = max(prev.x1, line.x1)
                continue

        page_elements.append(DocElement(kind="paragraph", page=pno, text=formatted, x0=line.x0, y0=line.y0, x1=line.x1, y1=line.y1))

    merged_page = _interleave_media_after_paragraphs(page_elements, media_elements)
    return merged_page, footnotes, cur_in_refs


def _interleave_media_after_paragraphs(
    text_elements: list[DocElement],
    media_elements: list[DocElement],
) -> list[DocElement]:
    if not media_elements:
        return text_elements
    if not text_elements:
        return sorted(media_elements, key=lambda m: (m.y0, m.x0))

    result = list(text_elements)
    for media in sorted(media_elements, key=lambda m: (m.y0, m.x0)):
        insert_at = len(result)
        for i, elem in enumerate(result):
            if elem.y0 >= media.y0:
                insert_at = i
                break
        while insert_at < len(result) and result[insert_at].kind == "paragraph":
            txt = result[insert_at].text.strip()
            if txt and txt[-1] in TERMINAL_PUNCT:
                insert_at += 1
                break
            insert_at += 1
        result.insert(min(insert_at, len(result)), media)
    return result


def _merge_split_paragraphs(elements: list[DocElement]) -> list[DocElement]:
    merged: list[DocElement] = []
    for elem in elements:
        if (
            elem.kind == "paragraph"
            and not elem.in_references
            and merged
            and merged[-1].kind == "paragraph"
            and not merged[-1].in_references
            and merged[-1].text
            and merged[-1].text[-1] not in TERMINAL_PUNCT
            and not NUMBERED_HEADING_RE.match(elem.text)
            and not NAMED_HEADING_RE.match(elem.text)
            and not re.match(r"^\s*(?:\[\d+\]|\d+\.\s)", elem.text)
        ):
            merged[-1].text = _join_text_fragments(merged[-1].text, elem.text)
            continue
        merged.append(elem)
    return merged
