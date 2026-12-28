"""Native PDF text, font, coordinate, figure, and table extractor.

Supports two zero-network local backends:
  1. `pymupdf` (fitz) — fast C++ extraction + rendering + table detection.
  2. `pdfminer.six` + `pypdfium2` — permissive MIT/Apache-2.0 stack.

Both backends emit the exact same normalized `PageData` structure so the
layout reconstruction and ONNX stages are completely backend-agnostic.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

try:
    import pymupdf as fitz  # type: ignore
except Exception:  # pragma: no cover
    try:
        import fitz  # type: ignore
    except Exception:
        fitz = None

try:
    import pypdfium2 as pdfium  # type: ignore
except Exception:  # pragma: no cover
    pdfium = None

try:
    from pdfminer.high_level import extract_pages as pdfminer_extract_pages  # type: ignore
    from pdfminer.layout import (  # type: ignore
        LTChar,
        LTCurve,
        LTFigure,
        LTImage,
        LTLine,
        LTRect,
        LTTextContainer,
        LTTextLine,
    )
except Exception:  # pragma: no cover
    pdfminer_extract_pages = None
    LTChar = LTCurve = LTFigure = LTImage = LTLine = LTRect = LTTextContainer = LTTextLine = None  # type: ignore

try:
    from PIL import Image
except Exception:  # pragma: no cover
    Image = None  # type: ignore


@dataclass(slots=True)
class TextSpan:
    text: str
    x0: float
    y0: float
    x1: float
    y1: float
    size: float
    font: str
    is_bold: bool
    is_italic: bool
    baseline_y: float


@dataclass(slots=True)
class TextLine:
    spans: list[TextSpan]
    x0: float
    y0: float
    x1: float
    y1: float

    @property
    def text(self) -> str:
        return "".join(s.text for s in self.spans)

    @property
    def avg_size(self) -> float:
        total_chars = sum(len(s.text.strip()) for s in self.spans)
        if total_chars <= 0:
            return self.spans[0].size if self.spans else 10.0
        return sum(s.size * len(s.text.strip()) for s in self.spans) / total_chars

    @property
    def baseline_y(self) -> float:
        if not self.spans:
            return self.y1
        weighted = [(s.baseline_y, len(s.text.strip())) for s in self.spans if s.text.strip()]
        if not weighted:
            return self.spans[0].baseline_y
        total = sum(w for _, w in weighted)
        return sum(y * w for y, w in weighted) / max(total, 1)


@dataclass(slots=True)
class GraphicRegion:
    x0: float
    y0: float
    x1: float
    y1: float
    kind: str = "figure"


@dataclass(slots=True)
class ExtractedTable:
    x0: float
    y0: float
    x1: float
    y1: float
    rows: list[list[str]]
    has_merged_header: bool = False


@dataclass(slots=True)
class PageData:
    page_number: int  # 1-indexed
    width: float
    height: float
    lines: list[TextLine] = field(default_factory=list)
    graphics: list[GraphicRegion] = field(default_factory=list)
    tables: list[ExtractedTable] = field(default_factory=list)
    h_rules: list[tuple[float, float, float]] = field(default_factory=list)  # (y, x0, x1)
    non_ws_char_count: int = 0


def _font_flags(font_name: str, flags: int = 0) -> tuple[bool, bool]:
    lower = (font_name or "").lower()
    is_bold = bool(flags & 16) or any(k in lower for k in ("bold", "heavy", "black", "demi", "medi", "hei", "simhei"))
    is_italic = bool(flags & 2) or any(k in lower for k in ("italic", "oblique", "slant", "cmmi", "mathit"))
    return is_bold, is_italic


class PdfDocumentExtractor:
    """Unified extractor supporting pdfminer.six+pypdfium2 or pymupdf."""

    def __init__(self, pdf_path: Path) -> None:
        self.pdf_path = pdf_path
        self._fitz_doc: Any = None
        self._pdfium_doc: Any = None
        self._backend: str = ""

        if pdfium is not None and pdfminer_extract_pages is not None:
            self._pdfium_doc = pdfium.PdfDocument(str(pdf_path))
            self._backend = "pdfminer_pdfium"
        elif fitz is not None:
            self._fitz_doc = fitz.open(str(pdf_path))
            self._backend = "pymupdf"
        elif pdfium is not None:
            self._pdfium_doc = pdfium.PdfDocument(str(pdf_path))
            self._backend = "pdfium_only"
        else:
            raise RuntimeError("缺少 PDF 解析库（需要 pdfminer.six + pypdfium2 或 pymupdf）")

    @property
    def backend(self) -> str:
        return self._backend

    @property
    def page_count(self) -> int:
        if self._fitz_doc is not None:
            return len(self._fitz_doc)
        if self._pdfium_doc is not None:
            return len(self._pdfium_doc)
        return 0

    def close(self) -> None:
        if self._fitz_doc is not None:
            try:
                self._fitz_doc.close()
            except Exception:
                pass
            self._fitz_doc = None
        if self._pdfium_doc is not None:
            try:
                self._pdfium_doc.close()
            except Exception:
                pass
            self._pdfium_doc = None

    def __enter__(self) -> "PdfDocumentExtractor":
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()

    def check_all_pages_have_text(self) -> tuple[bool, int | None]:
        """Strict check: returns (True, None) iff EVERY page has extractable text."""
        total = self.page_count
        if total <= 0:
            return False, 1
        if self._fitz_doc is not None:
            for idx in range(total):
                page = self._fitz_doc[idx]
                txt = (page.get_text("text") or "").strip()
                if not any(not ch.isspace() for ch in txt):
                    return False, idx + 1
            return True, None
        if self._pdfium_doc is not None:
            for idx in range(total):
                page = self._pdfium_doc[idx]
                textpage = page.get_textpage()
                txt = (textpage.get_text_range() or "").strip()
                textpage.close()
                page.close()
                if not any(not ch.isspace() for ch in txt):
                    return False, idx + 1
            return True, None
        return False, 1

    def render_page_image(self, page_number: int, dpi: int = 150) -> Any:
        """Render a 1-indexed page to a PIL RGB Image."""
        if Image is None:
            return None
        idx = page_number - 1
        if self._pdfium_doc is not None:
            page = self._pdfium_doc[idx]
            bitmap = page.render(scale=dpi / 72.0)
            pil_img = bitmap.to_pil().convert("RGB")
            page.close()
            return pil_img
        if self._fitz_doc is not None:
            page = self._fitz_doc[idx]
            pix = page.get_pixmap(dpi=dpi, alpha=False)
            return Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
        return None

    def crop_region(self, page_number: int, bbox: tuple[float, float, float, float], dpi: int = 240, pad: float = 2.0) -> Any:
        """Crop a region (in PDF top-left coordinates) as a crisp PIL RGB Image."""
        if Image is None:
            return None
        idx = page_number - 1
        x0, y0, x1, y1 = bbox
        if self._fitz_doc is not None:
            page = self._fitz_doc[idx]
            rect = fitz.Rect(
                max(0.0, x0 - pad),
                max(0.0, y0 - pad),
                min(page.rect.width, x1 + pad),
                min(page.rect.height, y1 + pad),
            )
            if rect.width <= 1 or rect.height <= 1:
                return None
            pix = page.get_pixmap(dpi=dpi, clip=rect, alpha=False)
            return Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
        if self._pdfium_doc is not None:
            page = self._pdfium_doc[idx]
            pw, ph = page.get_size()
            scale = dpi / 72.0
            full = page.render(scale=scale).to_pil().convert("RGB")
            page.close()
            cx0 = max(0, int(round((x0 - pad) * scale)))
            cy0 = max(0, int(round((y0 - pad) * scale)))
            cx1 = min(full.width, int(round((x1 + pad) * scale)))
            cy1 = min(full.height, int(round((y1 + pad) * scale)))
            if cx1 <= cx0 + 1 or cy1 <= cy0 + 1:
                return None
            return full.crop((cx0, cy0, cx1, cy1))
        return None

    def extract_page(self, page_number: int) -> PageData:
        if self._fitz_doc is not None:
            return self._extract_page_pymupdf(page_number)
        if self._backend == "pdfminer_pdfium":
            return self._extract_page_pdfminer(page_number)
        return self._extract_page_pdfium_only(page_number)

    def _extract_page_pymupdf(self, page_number: int) -> PageData:
        page = self._fitz_doc[page_number - 1]
        pw, ph = float(page.rect.width), float(page.rect.height)
        lines: list[TextLine] = []
        graphics: list[GraphicRegion] = []
        non_ws = 0

        raw = page.get_text("dict")
        for block in raw.get("blocks", []):
            btype = block.get("type", 0)
            if btype == 1:
                bx0, by0, bx1, by1 = block["bbox"]
                if (bx1 - bx0) >= 24 and (by1 - by0) >= 24:
                    graphics.append(GraphicRegion(bx0, by0, bx1, by1, "figure"))
                continue
            if btype != 0:
                continue
            for ln in block.get("lines", []):
                spans: list[TextSpan] = []
                for sp in ln.get("spans", []):
                    txt = sp.get("text", "")
                    if not txt:
                        continue
                    non_ws += sum(1 for c in txt if not c.isspace())
                    sx0, sy0, sx1, sy1 = sp["bbox"]
                    font = str(sp.get("font", ""))
                    size = float(sp.get("size", 10.0))
                    flags = int(sp.get("flags", 0))
                    is_bold, is_italic = _font_flags(font, flags)
                    origin = sp.get("origin")
                    baseline_y = float(origin[1]) if origin and len(origin) >= 2 else float(sy1)
                    spans.append(
                        TextSpan(
                            text=txt,
                            x0=float(sx0),
                            y0=float(sy0),
                            x1=float(sx1),
                            y1=float(sy1),
                            size=size,
                            font=font,
                            is_bold=is_bold,
                            is_italic=is_italic,
                            baseline_y=baseline_y,
                        )
                    )
                if spans:
                    lx0, ly0, lx1, ly1 = ln["bbox"]
                    lines.append(TextLine(spans=spans, x0=float(lx0), y0=float(ly0), x1=float(lx1), y1=float(ly1)))

        # Extract tables using PyMuPDF's built-in table finder when available.
        tables: list[ExtractedTable] = []
        if hasattr(page, "find_tables"):
            try:
                finder = page.find_tables()
                for tbl in getattr(finder, "tables", []) or []:
                    tx0, ty0, tx1, ty1 = tbl.bbox
                    extracted = tbl.extract() or []
                    if len(extracted) < 2:
                        continue
                    rows: list[list[str]] = []
                    has_merged_header = False
                    # Detect merged/complex header cells (None placeholders in first two rows or irregular widths).
                    header_rows = extracted[: min(2, len(extracted))]
                    for hrow in header_rows:
                        if any(cell is None for cell in hrow):
                            has_merged_header = True
                    for row in extracted:
                        cleaned = [(" ".join(str(c or "").split())).strip() for c in row]
                        if any(cleaned):
                            rows.append(cleaned)
                    if len(rows) >= 2:
                        col_counts = {len(r) for r in rows}
                        if len(col_counts) > 1:
                            has_merged_header = True
                        tables.append(
                            ExtractedTable(
                                x0=float(tx0),
                                y0=float(ty0),
                                x1=float(tx1),
                                y1=float(ty1),
                                rows=rows,
                                has_merged_header=has_merged_header,
                            )
                        )
            except Exception:
                pass

        h_rules: list[tuple[float, float, float]] = []
        if hasattr(page, "get_drawings"):
            try:
                for d in page.get_drawings() or []:
                    rect = d.get("rect")
                    if rect is not None:
                        rx0, ry0, rx1, ry1 = float(rect.x0), float(rect.y0), float(rect.x1), float(rect.y1)
                        if (rx1 - rx0) >= 8.0 and (ry1 - ry0) <= 3.0:
                            h_rules.append(((ry0 + ry1) / 2.0, rx0, rx1))
            except Exception:
                pass

        return PageData(
            page_number=page_number,
            width=pw,
            height=ph,
            lines=lines,
            graphics=graphics,
            tables=tables,
            h_rules=h_rules,
            non_ws_char_count=non_ws,
        )

    def _extract_page_pdfminer(self, page_number: int) -> PageData:
        pages_iter = pdfminer_extract_pages(str(self.pdf_path), page_numbers=[page_number - 1])
        lt_page = next(pages_iter, None)
        if lt_page is None:
            return PageData(page_number=page_number, width=595.0, height=842.0)
        pw, ph = float(lt_page.width), float(lt_page.height)
        lines: list[TextLine] = []
        graphics: list[GraphicRegion] = []
        h_rules: list[tuple[float, float, float]] = []
        non_ws = 0

        def _char_baseline(ch: Any) -> float:
            mat = getattr(ch, "matrix", None)
            if mat is not None and len(mat) >= 6:
                return ph - float(mat[5])
            return ph - float(ch.y0)

        def _make_space_span(ref_char: Any, x_start: float, x_end: float) -> TextSpan:
            sz = float(getattr(ref_char, "size", 10.0))
            bl = _char_baseline(ref_char)
            return TextSpan(
                text=" ",
                x0=x_start,
                y0=ph - float(ref_char.y1),
                x1=max(x_end, x_start + 1.0),
                y1=ph - float(ref_char.y0),
                size=sz,
                font=str(getattr(ref_char, "fontname", "")),
                is_bold=False,
                is_italic=False,
                baseline_y=bl,
            )

        def _chars_to_spans(chars: list[Any], explicit_gaps: set[int] | None = None) -> list[TextSpan]:
            nonlocal non_ws
            spans: list[TextSpan] = []
            cur_chars: list[Any] = []
            cur_key: tuple[str, float, float] | None = None

            def flush_chars() -> None:
                nonlocal non_ws
                if not cur_chars:
                    return
                txt = "".join(c.get_text() for c in cur_chars)
                non_ws += sum(1 for ch in txt if not ch.isspace())
                sx0 = min(float(c.x0) for c in cur_chars)
                sx1 = max(float(c.x1) for c in cur_chars)
                sy0 = min(ph - float(c.y1) for c in cur_chars)
                sy1 = max(ph - float(c.y0) for c in cur_chars)
                font = str(getattr(cur_chars[0], "fontname", ""))
                size = float(getattr(cur_chars[0], "size", 10.0))
                is_bold, is_italic = _font_flags(font)
                bl = sum(_char_baseline(c) for c in cur_chars) / len(cur_chars)
                spans.append(
                    TextSpan(
                        text=txt,
                        x0=sx0,
                        y0=sy0,
                        x1=sx1,
                        y1=sy1,
                        size=size,
                        font=font,
                        is_bold=is_bold,
                        is_italic=is_italic,
                        baseline_y=bl,
                    )
                )
                cur_chars.clear()

            prev_ch: Any = None
            for idx, ch in enumerate(chars):
                ch_txt = ch.get_text()
                if not ch_txt or ch_txt == "\n":
                    continue
                if ch_txt.isspace():
                    flush_chars()
                    if spans and spans[-1].text != " ":
                        ref = prev_ch or ch
                        spans.append(_make_space_span(ref, float(ch.x0), float(ch.x1)))
                    cur_key = None
                    prev_ch = ch
                    continue

                bl = _char_baseline(ch)
                sz = float(ch.size)
                key = (str(ch.fontname), round(sz, 1), round(bl, 1))
                need_space = bool(explicit_gaps and idx in explicit_gaps)
                if prev_ch is not None and not need_space:
                    gap = float(ch.x0) - float(prev_ch.x1)
                    ref_sz = min(sz, float(getattr(prev_ch, "size", sz)))
                    if gap > max(1.6, ref_sz * 0.24):
                        need_space = True

                if need_space:
                    flush_chars()
                    if spans and spans[-1].text != " ":
                        spans.append(_make_space_span(prev_ch or ch, float(prev_ch.x1) if prev_ch else float(ch.x0), float(ch.x0)))
                    cur_key = None
                elif cur_key is not None and key != cur_key:
                    flush_chars()

                cur_key = key
                cur_chars.append(ch)
                prev_ch = ch

            flush_chars()
            return spans

        def walk(elem: Any) -> None:
            if isinstance(elem, (LTLine, LTRect, LTCurve)):
                x0, y0_bl, x1, y1_bl = elem.bbox
                y0, y1 = ph - y1_bl, ph - y0_bl
                if (x1 - x0) >= 8.0 and (y1 - y0) <= 3.0:
                    h_rules.append(((y0 + y1) / 2.0, float(x0), float(x1)))
            if isinstance(elem, (LTImage, LTFigure)):
                x0, y0_bl, x1, y1_bl = elem.bbox
                y0, y1 = ph - y1_bl, ph - y0_bl
                if (x1 - x0) >= 24 and (y1 - y0) >= 24:
                    graphics.append(GraphicRegion(float(x0), float(y0), float(x1), float(y1), "figure"))
                return
            if isinstance(elem, LTTextLine):
                chars: list[Any] = []
                explicit_gaps: set[int] = set()
                pending_space = False
                for ch in elem:
                    if isinstance(ch, LTChar):
                        if pending_space and chars:
                            explicit_gaps.add(len(chars))
                        pending_space = False
                        chars.append(ch)
                    else:
                        txt = ch.get_text()
                        if txt and txt != "\n" and any(c.isspace() for c in txt):
                            pending_space = True

                if not chars:
                    return

                # Detect out-of-order X draw stream (e.g., separate math-symbol font pass like "Re z ( ) =").
                has_x_backtrack = any(
                    float(chars[i + 1].x0) < float(chars[i].x0) - max(1.0, float(chars[i].size) * 0.25)
                    for i in range(len(chars) - 1)
                )
                # Ensure we don't flatten vertically stacked numerator/denominator chars into one X-sorted stream.
                has_vertical_stack = False
                if has_x_backtrack:
                    for i in range(len(chars) - 1):
                        a, b = chars[i], chars[i + 1]
                        x_ov = min(float(a.x1), float(b.x1)) - max(float(a.x0), float(b.x0))
                        y_sep = abs(((ph - float(a.y0)) + (ph - float(a.y1))) / 2.0 - ((ph - float(b.y0)) + (ph - float(b.y1))) / 2.0)
                        if x_ov > 1.0 and y_sep > max(float(a.size), float(b.size)) * 0.55:
                            has_vertical_stack = True
                            break

                if has_x_backtrack and not has_vertical_stack:
                    sorted_chars = sorted(chars, key=lambda c: (float(c.x0), ph - float(c.y1)))
                    spans = _chars_to_spans(sorted_chars, explicit_gaps=None)
                else:
                    spans = _chars_to_spans(chars, explicit_gaps=explicit_gaps)

                if spans:
                    lx0, ly0_bl, lx1, ly1_bl = elem.bbox
                    lines.append(
                        TextLine(
                            spans=spans,
                            x0=float(lx0),
                            y0=ph - float(ly1_bl),
                            x1=float(lx1),
                            y1=ph - float(ly0_bl),
                        )
                    )
                return
            if isinstance(elem, LTTextContainer) or hasattr(elem, "__iter__"):
                for child in elem:
                    walk(child)

        walk(lt_page)
        return PageData(
            page_number=page_number,
            width=pw,
            height=ph,
            lines=lines,
            graphics=graphics,
            tables=[],
            h_rules=h_rules,
            non_ws_char_count=non_ws,
        )

    def _extract_page_pdfium_only(self, page_number: int) -> PageData:
        page = self._pdfium_doc[page_number - 1]
        pw, ph = page.get_size()
        tp = page.get_textpage()
        raw_text = tp.get_text_range() or ""
        tp.close()
        page.close()
        lines: list[TextLine] = []
        non_ws = 0
        y = 40.0
        for row in raw_text.splitlines():
            clean = row.strip()
            if not clean:
                y += 14.0
                continue
            non_ws += sum(1 for c in clean if not c.isspace())
            sp = TextSpan(clean, 40.0, y, pw - 40.0, y + 12.0, 10.5, "", False, False, y + 12.0)
            lines.append(TextLine([sp], 40.0, y, pw - 40.0, y + 12.0))
            y += 14.0
        return PageData(
            page_number=page_number,
            width=float(pw),
            height=float(ph),
            lines=lines,
            graphics=[],
            tables=[],
            non_ws_char_count=non_ws,
        )
