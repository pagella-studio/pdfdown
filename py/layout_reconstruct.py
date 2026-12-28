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
    r"^\s*(?:\[\d+\]\s*|\d+\.\s+[A-Z\u4e00-\u9fff]|[A-ZÀ-Ý][A-Za-zÀ-ÿ'\-]+(?:\s+[A-Za-zÀ-ÿ'\-]+){0,2},\s+[A-Z]\.)"
)
TERMINAL_PUNCT = set(".!?。！？；;：:…")

COMPOUND_HYPHEN_PREFIXES = {
    "anti", "bottom", "closed", "cross", "down", "drill", "end", "field",
    "fluid", "force", "full", "gas", "half", "heavy", "high", "light", "line",
    "load", "long", "low", "multi", "non", "off", "one", "out", "quasi",
    "real", "ring", "rubber", "self", "short", "shut", "single", "slip",
    "solid", "state", "steel", "step", "stick", "strain", "stress", "surface",
    "thermal", "three", "time", "top", "two", "ultra", "up", "water", "wide",
    "zero",
}

URL_SPACE_FIX_RE = re.compile(r"(https?://\S+?)(?:\s+(?=[A-Za-z0-9\-._~:/?#\[\]@!$&'()*+,;=%]+))")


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


def _fix_split_urls(text: str) -> str:
    """Repair line-wrap spaces inserted inside http(s) URLs/DOIs (e.g. 'https://doi. org/10. 1007/...')."""
    if "http://" not in text and "https://" not in text:
        return text
    # Rejoin spaces directly after '/', '.', '-' inside URLs.
    prev = None
    cur = re.sub(r"(https?://)\s+", r"\1", text)
    while cur != prev:
        prev = cur
        cur = re.sub(
            r"(https?://[^\s,;)>\]]*[./\-])\s+([A-Za-z0-9][^\s,;)>\]]*)",
            r"\1\2",
            cur,
        )
    return cur


def _join_text_fragments(a: str, b: str) -> str:
    left = a.rstrip()
    right = b.lstrip()
    if not left:
        return right
    if not right:
        return left
    if left.endswith("-") and len(left) >= 2 and left[-2].isalpha() and right[0].isalpha():
        last_word_m = re.search(r"([A-Za-z][A-Za-z\-]*)-$", left)
        if last_word_m:
            stem = last_word_m.group(1)
            # Keep hyphen for genuine compound words (already hyphenated like "out-of-",
            # known compound prefixes like "gas-", "quasi-", "thermal-", or proper-noun right side).
            if "-" in stem or stem.lower() in COMPOUND_HYPHEN_PREFIXES or right[0].isupper():
                return left + right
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
    # Compute dominant baseline from normal-sized non-whitespace spans so small scripts don't skew it.
    normal_spans = [s for s in line.spans if s.text.strip() and s.size >= body_size * 0.78]
    if normal_spans:
        total_w = sum(len(s.text.strip()) for s in normal_spans)
        base_y = sum(s.baseline_y * len(s.text.strip()) for s in normal_spans) / max(total_w, 1)
        line_size = max(
            sum(s.size * len(s.text.strip()) for s in normal_spans) / max(total_w, 1),
            body_size * 0.8,
            6.0,
        )
    else:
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

        # Already-assembled inline LaTeX expression (e.g. stacked fraction \frac{...}{...}).
        if sp.font == "__inline_latex__":
            tokens.append(("math", stripped))
            continue

        dy = sp.baseline_y - base_y
        is_small = sp.size <= line_size * 0.84
        if is_small and dy < -line_size * 0.16 and len(stripped) <= 10:
            tokens.append(("sup", _to_latex_symbols(stripped)))
            continue
        if is_small and dy > line_size * 0.10 and len(stripped) <= 10:
            tokens.append(("sub", _to_latex_symbols(stripped)))
            continue

        long_words = re.findall(r"[A-Za-z]{3,}", stripped)
        word_count = len(re.findall(r"[A-Za-z]{2,}", stripped))
        is_short_math = len(stripped) <= 16 and word_count <= 1 and len(long_words) == 0
        has_greek_or_op = any(ch in GREEK_AND_MATH_MAP for ch in stripped)
        is_single_italic_var = sp.is_italic and re.fullmatch(r"[A-Za-z]", stripped) is not None

        if is_short_math and (_is_math_font(sp.font) or has_greek_or_op or is_single_italic_var):
            tokens.append(("math", _to_latex_symbols(stripped)))
        else:
            tokens.append(("text", _replace_inline_symbols_in_prose(raw)))

    def _append_script(target: str, marker: str, val: str) -> str:
        """Append superscript (`^`) or subscript (`_`) cleanly, merging consecutive scripts of the same kind."""
        if not val:
            return target
        # Merge consecutive scripts of the same marker (e.g. C_i + _0 -> C_{i0}, e^{(.} + ^{.)} -> e^{(. . .)})
        m_brace = re.search(rf"(\{marker})\{{([^{{}}]+)\}}$", target)
        if m_brace:
            inner = m_brace.group(2) + val
            return target[: m_brace.start()] + f"{marker}{{{inner}}}"
        m_single = re.search(rf"(\{marker})([A-Za-z0-9])$", target)
        if m_single:
            inner = m_single.group(2) + val
            return target[: m_single.start()] + f"{marker}{{{inner}}}"
        return target + (f"{marker}{{{val}}}" if len(val) > 1 else f"{marker}{val}")

    out: list[str] = []
    i = 0
    n = len(tokens)
    while i < n:
        kind, val = tokens[i]
        if kind == "text":
            if i + 1 < n and tokens[i + 1][0] in ("sup", "sub"):
                # Attach superscript/subscript only to a short variable/unit token (e.g. m/s^2, x_i, kg/m^3),
                # never to a full word or capitalized proper name like "Zhang^a" / "An^a".
                m = re.search(r"([A-Za-z0-9\)\]]{1,3})$", val)
                is_word_tail = re.search(r"[A-Za-z]{4,}$", val) is not None
                is_proper_name_affil = (
                    m is not None
                    and re.fullmatch(r"[A-Z][a-z]{1,2}", m.group(1)) is not None
                    and tokens[i + 1][0] == "sup"
                    and re.fullmatch(r"[a-z,*†‡§]+", tokens[i + 1][1]) is not None
                )
                if m and not is_word_tail and not is_proper_name_affil:
                    prefix = val[: m.start()]
                    var = m.group(1)
                    if prefix:
                        out.append(prefix)
                    expr = var
                    j = i + 1
                    while j < n and tokens[j][0] in ("sup", "sub", "math"):
                        tk, tv = tokens[j]
                        if tk == "sup":
                            expr = _append_script(expr, "^", tv)
                        elif tk == "sub":
                            expr = _append_script(expr, "_", tv)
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
                    expr_parts[-1] = _append_script(expr_parts[-1], "^", tv)
                else:
                    expr_parts.append(f"^{{{tv}}}")
            elif tk == "sub":
                if expr_parts:
                    expr_parts[-1] = _append_script(expr_parts[-1], "_", tv)
                else:
                    expr_parts.append(f"_{{{tv}}}")
            else:
                expr_parts.append(tv)
            i += 1
        expr = " ".join(p for p in expr_parts if p).strip()
        if expr:
            # Keep an unmatched leading "(" outside $...$ when its closing ")" is in following prose (e.g. "($\sum F$ = 0)").
            lead_paren = ""
            if expr.startswith("(") and ")" not in expr:
                lead_paren = "("
                expr = expr[1:].lstrip()
            if expr:
                out.append(f"{lead_paren}${expr}$")
            elif lead_paren:
                out.append(lead_paren)

    joined = "".join(out)
    joined = re.sub(r"\$\s*\$", " ", joined)
    return re.sub(r"[ \t]{2,}", " ", joined).strip()


def _format_inline_fraction_part(spans: list[TextSpan]) -> str:
    """Format a compact numerator or denominator span cluster into bare LaTeX (without outer `$`)."""
    non_ws = sorted([s for s in spans if s.text.strip()], key=lambda s: s.x0)
    if not non_ws:
        return ""
    max_sz = max(s.size for s in non_ws)
    main_spans = [s for s in non_ws if s.size >= max_sz * 0.82]
    base_y = (
        sum(s.baseline_y for s in main_spans) / len(main_spans)
        if main_spans
        else sum(s.baseline_y for s in non_ws) / len(non_ws)
    )
    parts: list[str] = []
    for sp in non_ws:
        val = _to_latex_symbols(sp.text.strip())
        if not val:
            continue
        dy = sp.baseline_y - base_y
        is_small = sp.size <= max_sz * 0.82
        if is_small and dy < -max_sz * 0.14:
            if parts:
                parts[-1] += f"^{{{val}}}" if len(val) > 1 else f"^{val}"
            else:
                parts.append(f"^{{{val}}}")
        elif is_small and dy > max_sz * 0.10:
            if parts:
                parts[-1] += f"_{{{val}}}" if len(val) > 1 else f"_{val}"
            else:
                parts.append(f"_{{{val}}}")
        else:
            parts.append(val)
    return " ".join(parts).strip()


def _assemble_text_lines(
    lines: list[TextLine],
    body_size: float,
    h_rules: list[tuple[float, float, float]] | None = None,
) -> list[TextLine]:
    """Merge same-baseline horizontal line fragments and reconstruct real inline stacked fractions
    grounded in actual horizontal vector fraction bars (`h_rules`), avoiding false positives on
    simultaneous super+subscripts like `d_{in}^2`."""
    if len(lines) <= 1:
        return lines

    def _main_baseline(ln: TextLine) -> float:
        normals = [s for s in ln.spans if s.text.strip() and s.size >= body_size * 0.78]
        if normals:
            return sum(s.baseline_y for s in normals) / len(normals)
        return ln.baseline_y

    # 1. Reconstruct inline stacked fractions strictly where a real horizontal fraction bar exists!
    box_x0 = min(l.x0 for l in lines)
    box_y0 = min(l.y0 for l in lines)
    box_x1 = max(l.x1 for l in lines)
    box_y1 = max(l.y1 for l in lines)

    frac_bars: list[tuple[float, float, float]] = []
    if h_rules:
        seen_bars: list[tuple[float, float, float]] = []
        for by, bx0, bx1 in h_rules:
            bw = bx1 - bx0
            if 8.0 <= bw <= 120.0 and (box_x0 - 4.0) <= bx0 and bx1 <= (box_x1 + 4.0) and (box_y0 - 4.0) <= by <= (box_y1 + 4.0):
                if not any(abs(by - sy) <= 2.5 and abs(bx0 - sx0) <= 3.0 and abs(bx1 - sx1) <= 3.0 for sy, sx0, sx1 in seen_bars):
                    seen_bars.append((by, bx0, bx1))
        frac_bars = seen_bars

    # Flatten all spans with owning line indices so we can accurately gather numerator (above bar) & denominator (below bar).
    # Each bar produces one synthetic __inline_latex__ span placed on the matching host line.
    drop_span_keys: set[tuple[int, int]] = set()
    injected_by_line: dict[int, list[TextSpan]] = {}

    for by, bx0, bx1 in frac_bars:
        num_spans: list[tuple[int, int, TextSpan]] = []
        den_spans: list[tuple[int, int, TextSpan]] = []
        for li, ln in enumerate(lines):
            for si, sp in enumerate(ln.spans):
                if (li, si) in drop_span_keys or not sp.text.strip():
                    continue
                if sp.size > body_size * 0.84:
                    continue
                sc_x = (sp.x0 + sp.x1) / 2.0
                sc_y = (sp.y0 + sp.y1) / 2.0
                if not (bx0 - 2.5 <= sc_x <= bx1 + 2.5):
                    continue
                if (by - body_size * 1.25) <= sc_y < by:
                    num_spans.append((li, si, sp))
                elif by < sc_y <= (by + body_size * 1.25):
                    den_spans.append((li, si, sp))

        if not num_spans or not den_spans:
            continue

        num_latex = _format_inline_fraction_part([sp for _, _, sp in num_spans])
        den_latex = _format_inline_fraction_part([sp for _, _, sp in den_spans])
        if not num_latex or not den_latex:
            continue

        # Find the host normal-text line whose vertical band contains this fraction bar.
        host_li = -1
        best_dist = 1e9
        for li, ln in enumerate(lines):
            if any(s.text.strip() and s.size >= body_size * 0.78 for s in ln.spans):
                m_bl = _main_baseline(ln)
                d = abs((m_bl - body_size * 0.35) - by)
                if d < best_dist and d <= body_size * 1.1:
                    best_dist = d
                    host_li = li
        if host_li < 0:
            host_li = num_spans[0][0]

        for li, si, _ in num_spans + den_spans:
            drop_span_keys.add((li, si))

        m_bl = _main_baseline(lines[host_li])
        all_f = [sp for _, _, sp in num_spans + den_spans]
        injected_by_line.setdefault(host_li, []).append(
            TextSpan(
                text=f"\\frac{{{num_latex}}}{{{den_latex}}}",
                x0=min(bx0, min(s.x0 for s in all_f)),
                y0=min(s.y0 for s in all_f),
                x1=max(bx1, max(s.x1 for s in all_f)),
                y1=max(s.y1 for s in all_f),
                size=body_size,
                font="__inline_latex__",
                is_bold=False,
                is_italic=False,
                baseline_y=m_bl,
            )
        )

    rebuilt: list[TextLine] = []
    for li, ln in enumerate(lines):
        new_spans = [sp for si, sp in enumerate(ln.spans) if (li, si) not in drop_span_keys]
        if li in injected_by_line:
            new_spans.extend(injected_by_line[li])
        # Strip leftover whitespace-only lines left behind after consuming a standalone denominator line.
        if not any(s.text.strip() for s in new_spans):
            continue
        new_spans.sort(key=lambda s: s.x0)
        rebuilt.append(
            TextLine(
                spans=new_spans,
                x0=min(s.x0 for s in new_spans),
                y0=min(s.y0 for s in new_spans),
                x1=max(s.x1 for s in new_spans),
                y1=max(s.y1 for s in new_spans),
            )
        )

    # 2. Merge horizontally adjacent line fragments that share the same main baseline
    # (e.g. text immediately following an inline fraction, or split superscript/subscript sub-lines).
    rebuilt.sort(key=lambda l: (round(_main_baseline(l), 1), l.x0))
    merged: list[TextLine] = []
    for ln in rebuilt:
        if merged:
            prev = merged[-1]
            bl_diff = abs(_main_baseline(ln) - _main_baseline(prev))
            # Also attach standalone tiny script-only lines (e.g. "in", "2", "o") that belong to the immediately preceding main line!
            is_tiny_script = (
                ln.avg_size <= body_size * 0.78
                and (ln.x1 - ln.x0) <= body_size * 4.5
                and (prev.y0 - 4.0) <= ((ln.y0 + ln.y1) / 2.0) <= (prev.y1 + 4.0)
            )
            if (bl_diff <= max(body_size * 0.35, 3.5) and ln.x0 >= prev.x1 - 6.0) or is_tiny_script:
                combined_spans = list(prev.spans)
                if not is_tiny_script and ln.x0 - prev.x1 > max(1.4, body_size * 0.2):
                    combined_spans.append(
                        TextSpan(" ", prev.x1, prev.y0, ln.x0, prev.y1, body_size, "", False, False, _main_baseline(prev))
                    )
                combined_spans.extend(ln.spans)
                combined_spans.sort(key=lambda s: s.x0)
                merged[-1] = TextLine(
                    spans=combined_spans,
                    x0=min(prev.x0, ln.x0),
                    y0=min(prev.y0, ln.y0),
                    x1=max(prev.x1, ln.x1),
                    y1=max(prev.y1, ln.y1),
                )
                continue
        merged.append(ln)
    return merged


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
    h_rules: list[tuple[float, float, float]] | None = None,
) -> ExtractedTable:
    """Reconstruct a structured table from native text spans and horizontal rules inside a table box.

    Uses PDF horizontal vector rules (three-line booktabs / segmented midrules / grid rules) when present
    to identify multi-line wrapped headers, exact column boundaries, and complex multi-tier merged headers;
    gracefully falls back to consensus row-gap projection for borderless tables.
    """
    tx0, ty0, tx1, ty1 = box
    table_w = max(tx1 - tx0, 1.0)
    in_lines = [ln for ln in page_lines if _line_overlaps_box(ln, tx0, ty0, tx1, ty1, margin=3.0)]
    if len(in_lines) < 2:
        return ExtractedTable(tx0, ty0, tx1, ty1, rows=[], has_merged_header=True)

    # 0. Inspect horizontal vector rules inside this table box.
    rule_bands: list[tuple[float, list[tuple[float, float]]]] = []
    if h_rules:
        local_rules = [
            (ry, max(tx0 - 4.0, rx0), min(tx1 + 4.0, rx1))
            for ry, rx0, rx1 in h_rules
            if (ty0 - 6.0) <= ry <= (ty1 + 6.0)
            and (min(rx1, tx1 + 4.0) - max(rx0, tx0 - 4.0)) >= 14.0
        ]
        local_rules.sort(key=lambda r: (r[0], r[1]))
        for ry, rx0, rx1 in local_rules:
            if rule_bands and abs(ry - rule_bands[-1][0]) <= 2.2:
                rule_bands[-1][1].append((rx0, rx1))
            else:
                rule_bands.append((ry, [(rx0, rx1)]))

    # Deduplicate overlapping segments within each rule band.
    cleaned_bands: list[tuple[float, list[tuple[float, float]]]] = []
    for by, segs in rule_bands:
        segs.sort(key=lambda s: s[0])
        merged_segs: list[tuple[float, float]] = []
        for s0, s1 in segs:
            if merged_segs and abs(s0 - merged_segs[-1][0]) <= 2.0 and abs(s1 - merged_segs[-1][1]) <= 2.0:
                continue
            merged_segs.append((s0, s1))
        cleaned_bands.append((by, merged_segs))

    # 1. Split each line into horizontal cell fragments whenever there's a column gap.
    @dataclass
    class Frag:
        x0: float
        y0: float
        x1: float
        y1: float
        text: str

    frags: list[Frag] = []
    gap_thresh = max(body_size * 0.50, 3.8)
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
    row_tol = max(body_size * 0.62, 4.8)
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

    row_ys = [sum((f.y0 + f.y1) / 2.0 for f in rg) / len(rg) for rg in row_groups]
    first_row_y = row_ys[0]
    last_row_y = row_ys[-1]

    # Classify interior horizontal rule bands strictly between first and last text row.
    interior_bands = [
        (by, segs) for by, segs in cleaned_bands if (first_row_y + 2.0) < by < (last_row_y - 2.0)
    ]

    # Detect multi-tier / stacked-section complex tables from vector rules:
    # - Partial cmidrule bands (non-contiguous short segments with gaps > 8 pt, or not covering full width)
    # - Or >= 2 interior rule bands in a non-grid table (stacked sub-tables like Table 1 & Table 2).
    header_rule_y: float | None = None
    rule_col_bounds: list[list[float]] = []

    if interior_bands:
        has_cmidrule = False
        for _, segs in interior_bands:
            total_span = sum(max(0.0, s1 - s0) for s0, s1 in segs)
            has_wide_gap = any(segs[i + 1][0] - segs[i][1] > 8.0 for i in range(len(segs) - 1))
            if has_wide_gap or total_span < table_w * 0.80:
                has_cmidrule = True
                break
        # A fully-ruled grid table has ~1 interior rule per row; a stacked/multi-tier table has 2..3 interior rules for more rows or a cmidrule.
        is_grid_table = len(interior_bands) >= max(3, len(row_groups) - 2) and not has_cmidrule
        if has_cmidrule or (len(interior_bands) >= 2 and not is_grid_table):
            return ExtractedTable(tx0, ty0, tx1, ty1, rows=[], has_merged_header=True)

        header_rule_y, header_segs = interior_bands[0]
        # If the header midrule consists of K >= 2 clean contiguous column segments, use them directly!
        if len(header_segs) >= 2:
            contiguous = all(abs(header_segs[i + 1][0] - header_segs[i][1]) <= 6.0 for i in range(len(header_segs) - 1))
            total_span = sum(s1 - s0 for s0, s1 in header_segs)
            if contiguous and total_span >= table_w * 0.82 and len(header_segs) <= 14:
                rule_col_bounds = [[s0, s1] for s0, s1 in header_segs]

    # 3. Determine column intervals: prefer exact rule-defined columns, else use consensus row-gap projection
    # so a single tightly spaced body row cannot collapse two columns across the whole table.
    col_bounds: list[list[float]] = list(rule_col_bounds)
    if not col_bounds:
        multi_rows = [
            rg
            for rg in row_groups
            if not (len(rg) == 1 and (rg[0].x1 - rg[0].x0) > table_w * 0.72)
        ]
        if not multi_rows:
            return ExtractedTable(tx0, ty0, tx1, ty1, rows=[], has_merged_header=True)

        x_min = int(min(f.x0 for rg in multi_rows for f in rg))
        x_max = int(max(f.x1 for rg in multi_rows for f in rg)) + 1
        span_len = max(1, x_max - x_min)
        coverage = [0] * span_len
        for rg in multi_rows:
            # Mark per-row covered bins (inset slightly by 0.5pt so abutting columns stay separated).
            row_seen = [False] * span_len
            for f in rg:
                a = max(0, int(round(f.x0)) - x_min)
                b = min(span_len, int(round(f.x1)) - x_min)
                for xi in range(a, b):
                    row_seen[xi] = True
            for xi, v in enumerate(row_seen):
                if v:
                    coverage[xi] += 1

        # Allow up to ~10% outlier rows (e.g. one long description touching the unit column) without merging columns.
        noise_thresh = max(0, int(len(multi_rows) * 0.10)) if len(multi_rows) >= 6 else 0
        in_col = False
        cur_start = 0
        for xi, cnt in enumerate(coverage):
            if cnt > noise_thresh and not in_col:
                cur_start = xi
                in_col = True
            elif cnt <= noise_thresh and in_col:
                col_bounds.append([float(x_min + cur_start), float(x_min + xi)])
                in_col = False
        if in_col:
            col_bounds.append([float(x_min + cur_start), float(x_min + span_len)])

        # Merge ultra-narrow spurious slivers (< 4 pt) with nearest neighbor.
        merged_cols: list[list[float]] = []
        for cb in col_bounds:
            if merged_cols and (cb[1] - cb[0] < 4.0 or cb[0] - merged_cols[-1][1] < 2.0):
                merged_cols[-1][1] = max(merged_cols[-1][1], cb[1])
            else:
                merged_cols.append(cb)
        col_bounds = merged_cols

    num_cols = len(col_bounds)
    if num_cols < 2 or num_cols > 14:
        return ExtractedTable(tx0, ty0, tx1, ty1, rows=[], has_merged_header=True)

    # 4. Detect genuine multi-column merged headers (a fragment in header rows spanning >=2 column intervals).
    header_row_indices = (
        [idx for idx, ry in enumerate(row_ys) if ry < header_rule_y]
        if header_rule_y is not None
        else [0]
    )
    if not header_row_indices:
        header_row_indices = [0]

    has_merged_header = False
    for hi in header_row_indices:
        for f in row_groups[hi]:
            spanned = sum(
                1
                for cb in col_bounds
                if min(f.x1, cb[1]) - max(f.x0, cb[0]) > max(6.0, (cb[1] - cb[0]) * 0.25)
            )
            if spanned >= 2:
                has_merged_header = True
                break
        if has_merged_header:
            break

    if has_merged_header:
        return ExtractedTable(tx0, ty0, tx1, ty1, rows=[], has_merged_header=True)

    # Helper: if a single fragment slightly straddles two adjacent columns due to tight gap (e.g. "step t m/s^2"),
    # split it back along the known column boundary when mapping spans.
    def best_col(f: Frag) -> int:
        fc = (f.x0 + f.x1) / 2.0
        best_idx = 0
        best_overlap = -1.0
        for ci, cb in enumerate(col_bounds):
            ov = min(f.x1, cb[1]) - max(f.x0, cb[0])
            if ov > best_overlap:
                best_overlap = ov
                best_idx = ci
        if best_overlap > 0:
            return best_idx
        best_dist = 1e9
        for ci, cb in enumerate(col_bounds):
            dist = min(abs(fc - cb[0]), abs(fc - cb[1]))
            if dist < best_dist:
                best_dist = dist
                best_idx = ci
        return best_idx

    # Re-slice fragments by exact column boundaries when a line's spans cross a known column boundary without a big gap.
    col_cut_xs = [(col_bounds[i][1] + col_bounds[i + 1][0]) / 2.0 for i in range(num_cols - 1)]

    def row_group_to_cells(rg: list[Frag], rg_y: float) -> list[str]:
        cells = [""] * num_cols
        # Use raw lines matching this row_y when rule_col_bounds are known so tight-gap cells split cleanly by span x0!
        if rule_col_bounds:
            matching_lines = [
                ln for ln in in_lines if abs(((ln.y0 + ln.y1) / 2.0) - rg_y) <= row_tol
            ]
            if matching_lines:
                col_spans: list[list[TextSpan]] = [[] for _ in range(num_cols)]
                for ln in sorted(matching_lines, key=lambda l: l.x0):
                    for sp in ln.spans:
                        if not sp.text:
                            continue
                        sc = (sp.x0 + sp.x1) / 2.0
                        ci = 0
                        while ci < len(col_cut_xs) and sc >= col_cut_xs[ci]:
                            ci += 1
                        col_spans[ci].append(sp)
                for ci, sps in enumerate(col_spans):
                    # Drop leading/trailing whitespace spans inside each cell.
                    while sps and not sps[0].text.strip():
                        sps.pop(0)
                    while sps and not sps[-1].text.strip():
                        sps.pop()
                    if not sps:
                        continue
                    sps.sort(key=lambda s: s.x0)
                    # Insert space between non-adjacent non-whitespace spans using the span's own font size.
                    padded: list[TextSpan] = [sps[0]]
                    for sp in sps[1:]:
                        if sp.text.strip() and padded[-1].text.strip():
                            ref_sz = min(sp.size, padded[-1].size)
                            if sp.x0 - padded[-1].x1 > max(0.9, ref_sz * 0.16):
                                padded.append(TextSpan(" ", padded[-1].x1, sp.y0, sp.x0, sp.y1, sp.size, "", False, False, sp.baseline_y))
                        padded.append(sp)
                    sub = TextLine(padded, padded[0].x0, min(s.y0 for s in padded), padded[-1].x1, max(s.y1 for s in padded))
                    cells[ci] = _format_line_with_inline_math(sub, body_size)
                return cells
        for f in rg:
            ci = best_col(f)
            cells[ci] = _join_text_fragments(cells[ci], f.text) if cells[ci] else f.text
        return cells

    # 5. Build header row (merging all wrapped header lines above header_rule_y) and body rows.
    header_cells = [""] * num_cols
    for hi in header_row_indices:
        h_part = row_group_to_cells(row_groups[hi], row_ys[hi])
        for ci in range(num_cols):
            if h_part[ci]:
                header_cells[ci] = _join_text_fragments(header_cells[ci], h_part[ci]) if header_cells[ci] else h_part[ci]

    first_body_idx = max(header_row_indices) + 1
    # Fallback header-wrap detection when no header_rule_y was present:
    # if row 1 consists mostly of parenthesized units like "(s)", "(MPa)", "(kN)" or complements empty cells in row 0.
    if header_rule_y is None and first_body_idx < len(row_groups):
        row1 = row_group_to_cells(row_groups[first_body_idx], row_ys[first_body_idx])
        unit_like = sum(1 for c in row1 if c and (re.fullmatch(r"\([^)]{1,16}\)", c.strip()) or re.match(r"^[a-z]", c.strip())))
        filled1 = sum(1 for c in row1 if c.strip())
        if filled1 > 0 and (unit_like / filled1 >= 0.5 or not header_cells[0].strip()):
            for ci in range(num_cols):
                if row1[ci]:
                    header_cells[ci] = _join_text_fragments(header_cells[ci], row1[ci]) if header_cells[ci] else row1[ci]
            first_body_idx += 1

    rows: list[list[str]] = [header_cells]
    for r_idx in range(first_body_idx, len(row_groups)):
        cells = row_group_to_cells(row_groups[r_idx], row_ys[r_idx])
        non_empty = [ci for ci, c in enumerate(cells) if c.strip()]
        if not non_empty:
            continue
        # Continuation line inside a body row (first column empty, only description/middle columns filled).
        if len(rows) >= 2 and not cells[0].strip() and len(non_empty) <= max(1, num_cols // 2):
            for ci in non_empty:
                rows[-1][ci] = _join_text_fragments(rows[-1][ci], cells[ci]) if rows[-1][ci] else cells[ci]
        else:
            rows.append(cells)

    if len(rows) < 2:
        return ExtractedTable(tx0, ty0, tx1, ty1, rows=[], has_merged_header=True)

    return ExtractedTable(tx0, ty0, tx1, ty1, rows=rows, has_merged_header=False)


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


def _sort_blocks_in_reading_order(
    blocks: list[tuple[tuple[float, float, float, float], Any]],
    page_width: float,
    page_height: float = 792.0,
) -> list[Any]:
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
    band_has_mid_crossing = False

    def flush() -> None:
        nonlocal band_max_y, band_has_mid_crossing
        if left_buf:
            left_buf.sort(key=lambda pair: (round(pair[0][1], 1), pair[0][0]))
            result.extend(it for _, it in left_buf)
            left_buf.clear()
        if right_buf:
            right_buf.sort(key=lambda pair: (round(pair[0][1], 1), pair[0][0]))
            result.extend(it for _, it in right_buf)
            right_buf.clear()
        band_max_y = -1e9
        band_has_mid_crossing = False

    asym_gap_thresh = max(26.0, page_height * 0.032)
    hard_gap_thresh = max(56.0, page_height * 0.070)

    for kind, bbox, item in tagged:
        if kind == "wide":
            flush()
            result.append(item)
        else:
            if left_buf or right_buf:
                gap = bbox[1] - band_max_y
                # Only flush a side-by-side band without a full-width separator when:
                # 1) The upper band had an asymmetric midline-crossing block (e.g. wide Abstract + narrow sidebar)
                #    followed by a clean page-wide band break, OR
                # 2) There is a genuinely massive full-page horizontal break (never a normal 14-24pt section gap).
                if (band_has_mid_crossing and gap >= asym_gap_thresh) or gap >= hard_gap_thresh:
                    flush()
            band_max_y = max(band_max_y, bbox[3])
            if bbox[0] < mid - 15.0 and bbox[2] > mid + 15.0:
                band_has_mid_crossing = True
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


def _is_valid_latex(latex: str) -> bool:
    """Structural sanity validator for recognized LaTeX equations.

    Rejects truncated, unbalanced, or degenerated model outputs so the pipeline can
    safely fall back to a crisp high-DPI cropped formula image.
    """
    s = (latex or "").strip()
    if not s:
        return False
    # Trailing backslash / incomplete subscript/superscript / dangling operator
    if s.endswith("\\") or s.endswith("_") or s.endswith("^"):
        return False
    # Check balanced unescaped braces `{` and `}`
    depth = 0
    i = 0
    while i < len(s):
        ch = s[i]
        if ch == "\\" and i + 1 < len(s):
            i += 2
            continue
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth < 0:
                return False
        i += 1
    if depth != 0:
        return False
    # Check balanced \left and \right delimiters
    left_cnt = len(re.findall(r"\\left(?![a-zA-Z])", s))
    right_cnt = len(re.findall(r"\\right(?![a-zA-Z])", s))
    if left_cnt != right_cnt:
        return False
    # Check matching \begin{...} / \end{...} stack
    env_stack: list[str] = []
    for m in re.finditer(r"\\(begin|end)\s*\{([^}]+)\}", s):
        kind, name = m.group(1), m.group(2).strip()
        if kind == "begin":
            env_stack.append(name)
        else:
            if not env_stack or env_stack[-1] != name:
                return False
            env_stack.pop()
    if env_stack:
        return False
    # Check for bare \end without {env} (classic decoder degeneration)
    if re.search(r"\\end(?!\s*\{)(?![a-zA-Z])", s):
        return False
    return True


def _extract_formula_tags(formula_caption_text: str) -> list[str]:
    """Extract equation tag numbers from native or MFR-recognized caption text (handles spaced digits like '^{(1 1)}')."""
    if not formula_caption_text:
        return []
    cleaned = re.sub(r"\\(?:left|right|big|Big|bigg|Bigg)\b", "", formula_caption_text)
    cleaned = cleaned.replace("{", "").replace("}", "")
    tags: list[str] = []
    for m in re.finditer(r"[\(（]\s*(\d[\d\s.\-]*[a-zA-Z]?)\s*[\)）]", cleaned):
        tag = re.sub(r"\s+", "", m.group(1)).strip(".-")
        if tag and tag not in tags:
            tags.append(tag)
    return tags


def _build_display_formula_element(
    extractor: PdfDocumentExtractor,
    pno: int,
    bbox: tuple[float, float, float, float],
    lines: list[TextLine],
    formula_caption_text: str,
    formula_recognizer: OnnxFormulaRecognizer | None,
    assets_dir: Path | None = None,
    eq_index: int = 0,
) -> DocElement:
    """Restore display formula with `\tag{...}`, preferring local Pix2Text-MFR ONNX recognition,
    and falling back to a crisp cropped formula image if recognition truncates or fails LaTeX validation."""
    tags = _extract_formula_tags(formula_caption_text)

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
    mfr_attempted = False
    mfr_failed = False
    crop = None
    if formula_recognizer is not None and formula_recognizer.available:
        mfr_attempted = True
        crop = extractor.crop_region(pno, bbox, dpi=250, pad=2.5)
        recognized, ok = formula_recognizer.recognize_checked(crop)
        if ok and recognized and _is_valid_latex(recognized):
            latex_body = recognized
        else:
            mfr_failed = True

    if not latex_body and not mfr_failed:
        converted = [_to_latex_symbols(s) for s in stripped_lines if s]
        if len(converted) > 1:
            latex_body = " \\\\\n".join(converted)
        elif converted:
            latex_body = converted[0]
        if latex_body and not _is_valid_latex(latex_body):
            latex_body = ""

    # If MFR failed/truncated on a complex multi-line equation (e.g. ultra-dense nested fractions),
    # save a crisp high-DPI crop instead of writing broken/hallucinated LaTeX into Markdown.
    if not latex_body.strip():
        img_rel = ""
        if assets_dir is not None:
            hi_crop = extractor.crop_region(pno, bbox, dpi=260, pad=2.0) or crop
            if hi_crop is not None:
                fname = f"eq_p{pno}_{max(1, eq_index)}.png"
                hi_crop.save(assets_dir / fname, format="PNG")
                img_rel = f"./assets/{fname}"
        tag_desc = f" ({', '.join(tags)})" if tags else ""
        note = f"<!-- PDFdown: 第 {pno} 页公式{tag_desc}结构复杂，自动识别未通过完整性校验，已保留高清原图 -->"
        return DocElement(
            kind="formula",
            page=pno,
            text="",
            image_rel=img_rel,
            caption_short=f"公式{tag_desc}（第 {pno} 页）",
            x0=bbox[0],
            y0=bbox[1],
            x1=bbox[2],
            y1=bbox[3],
            note=note,
        )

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

    return DocElement(
        kind="formula",
        page=pno,
        text=latex_body.strip(),
        x0=bbox[0],
        y0=bbox[1],
        x1=bbox[2],
        y1=bbox[3],
        note="",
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
            if elem.text:
                block = f"$$\n{elem.text}\n$$"
                if elem.note:
                    block = f"{elem.note}\n{block}"
                md_blocks.append(block)
            elif elem.image_rel:
                parts = []
                if elem.note:
                    parts.append(elem.note)
                alt = elem.caption_short or f"公式（第 {elem.page} 页）"
                parts.append(f"![{alt}]({elem.image_rel})")
                md_blocks.append("\n\n".join(parts))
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


def _clean_figure_boxes(
    fig_boxes: list[LayoutBox],
    fig_caps: list[tuple[LayoutBox, str]],
    page_width: float,
) -> tuple[list[LayoutBox], set[int]]:
    """Clean DocLayout-YOLO figure boxes in 3 generalizable steps:
    1. Split any figure box that straddles an internal main `Figure N.` caption.
    2. Suppress redundant inner sub-figure boxes contained (>= 70% IoA) inside a clean full-figure box.
    3. Merge horizontally adjacent side-by-side subfigures that share a single main `Figure N.` caption,
       expanding vertically to include their `(a)`/`(b)` sub-labels.
    """
    if not fig_boxes:
        return [], set()

    main_caps = [(ci, cb, ctxt) for ci, (cb, ctxt) in enumerate(fig_caps) if ctxt and FIG_CAPTION_RE.match(ctxt)]
    sub_caps = [(ci, cb, ctxt) for ci, (cb, ctxt) in enumerate(fig_caps) if not (ctxt and FIG_CAPTION_RE.match(ctxt))]
    absorbed_caps: set[int] = set()

    # Step 1: Split figure boxes straddling a main `Figure N.` caption inside their vertical interior.
    split_figs: list[LayoutBox] = []
    queue = list(fig_boxes)
    while queue:
        f = queue.pop(0)
        splitter: LayoutBox | None = None
        for _, cb, _ in main_caps:
            if cb.score < 0.50:
                continue
            x_ov = min(f.x1, cb.x1) - max(f.x0, cb.x0)
            if x_ov > 12.0 and (f.y0 + 24.0) < cb.y0 and cb.y1 < (f.y1 - 24.0):
                splitter = cb
                break
        if splitter is not None:
            top_h = (splitter.y0 - 3.0) - f.y0
            bot_h = f.y1 - (splitter.y1 + 3.0)
            if top_h >= 32.0:
                queue.append(LayoutBox(f.label, f.score, f.x0, f.y0, f.x1, splitter.y0 - 3.0))
            if bot_h >= 32.0:
                queue.append(LayoutBox(f.label, f.score, f.x0, splitter.y1 + 3.0, f.x1, f.y1))
        else:
            split_figs.append(f)

    # Step 2: Containment (IoA) deduplication — drop inner sub-boxes contained inside a larger valid figure box.
    ordered_by_area = sorted(split_figs, key=lambda b: (b.area, b.score), reverse=True)
    deduped: list[LayoutBox] = []
    for cand in ordered_by_area:
        contained = False
        for big in deduped:
            ix0 = max(cand.x0, big.x0)
            iy0 = max(cand.y0, big.y0)
            ix1 = min(cand.x1, big.x1)
            iy1 = min(cand.y1, big.y1)
            inter = max(0.0, ix1 - ix0) * max(0.0, iy1 - iy0)
            if cand.area > 0 and (inter / cand.area) >= 0.70:
                contained = True
                break
        if not contained:
            deduped.append(cand)

    # Mark sub-captions that already fall inside any kept figure box as absorbed.
    for ci, cb, _ in sub_caps:
        for f in deduped:
            if _box_contains_center((cb.x0, cb.y0, cb.x1, cb.y1), (f.x0, f.y0, f.x1, f.y1), margin=6.0):
                absorbed_caps.add(ci)

    # Step 3: Merge horizontally adjacent side-by-side subfigures sharing a single main caption below/above.
    deduped.sort(key=lambda b: (round(b.y0, 1), b.x0))
    merged: list[LayoutBox] = []
    used = [False] * len(deduped)
    for i, a in enumerate(deduped):
        if used[i]:
            continue
        group = [a]
        used[i] = True
        changed = True
        while changed:
            changed = False
            gx0 = min(b.x0 for b in group)
            gy0 = min(b.y0 for b in group)
            gx1 = max(b.x1 for b in group)
            gy1 = max(b.y1 for b in group)
            for j, b in enumerate(deduped):
                if used[j]:
                    continue
                y_ov = min(gy1, b.y1) - max(gy0, b.y0)
                min_h = min(gy1 - gy0, b.height)
                x_gap = max(b.x0 - gx1, gx0 - b.x1)
                if min_h > 0 and (y_ov / min_h) >= 0.55 and -10.0 <= x_gap <= page_width * 0.18:
                    # Verify there aren't two separate main `Figure N.` captions belonging to a and b individually.
                    ux0, uy0, ux1, uy1 = min(gx0, b.x0), min(gy0, b.y0), max(gx1, b.x1), max(gy1, b.y1)
                    nearby_main = [
                        cb
                        for _, cb, _ in main_caps
                        if min(abs(cb.y0 - uy1), abs(uy0 - cb.y1)) <= 65.0
                        and (min(cb.x1, ux1) - max(cb.x0, ux0)) > -40.0
                    ]
                    if len(nearby_main) == 1:
                        group.append(b)
                        used[j] = True
                        changed = True

        ux0 = min(b.x0 for b in group)
        uy0 = min(b.y0 for b in group)
        ux1 = max(b.x1 for b in group)
        uy1 = max(b.y1 for b in group)
        if len(group) > 1:
            # Expand merged subfigure box downward to capture `(a)...` / `(b)...` sub-labels sitting above the main caption.
            nearby_main = [
                cb
                for _, cb, _ in main_caps
                if 0 <= cb.y0 - uy1 <= 65.0 and (min(cb.x1, ux1) - max(cb.x0, ux0)) > -40.0
            ]
            cap_ceiling = min((cb.y0 - 2.0 for cb in nearby_main), default=uy1 + 28.0)
            for ci, scb, _ in sub_caps:
                if (uy1 - 6.0) <= scb.y0 <= cap_ceiling and scb.y1 <= cap_ceiling + 2.0:
                    if scb.x1 >= ux0 - 25.0 and scb.x0 <= ux1 + 25.0:
                        ux0 = min(ux0, scb.x0)
                        ux1 = max(ux1, scb.x1)
                        uy1 = max(uy1, scb.y1)
                        absorbed_caps.add(ci)
            merged.append(LayoutBox("figure", max(b.score for b in group), ux0, uy0, ux1, uy1))
        else:
            merged.append(a)

    return merged, absorbed_caps


def _split_runin_heading_spans(
    lines: list[TextLine],
    start_idx: int,
    body_size: float,
) -> tuple[str, str, int] | None:
    """Detect a numbered run-in heading inside a plain_text block (e.g. '5.4.1.3. Uniform geometry vs. Complex BHA. The model...'
    or multi-line '5.4.2.2. Complex fluid\ninteractions. The current...').

    Returns `(heading_text, remainder_text, next_line_idx)` or None if line is not a numbered heading.
    """
    first_ln = lines[start_idx]
    raw_txt = _sanitize_text(first_ln.text).strip()
    m_head = NUMBERED_HEADING_RE.match(raw_txt)
    if not m_head or DECIMAL_UNIT_RE.match(raw_txt):
        return None

    non_ws_first = [s for s in first_ln.spans if s.text.strip()]
    if not non_ws_first:
        return None
    lead_bold = non_ws_first[0].is_bold
    lead_italic = non_ws_first[0].is_italic
    has_distinct_lead = lead_bold or lead_italic

    # If the leading spans are styled (bold/italic) and later spans switch to regular body text,
    # follow the exact PDF typographic style across line breaks!
    if has_distinct_lead:
        def _matches_lead(sp: TextSpan) -> bool:
            if lead_bold and lead_italic:
                return sp.is_bold or sp.is_italic
            if lead_bold:
                return sp.is_bold
            return sp.is_italic

        head_parts: list[str] = []
        rem_parts: list[str] = []
        idx = start_idx
        while idx < len(lines) and idx < start_idx + 3:
            cur_ln = lines[idx]
            head_spans: list[TextSpan] = []
            rem_spans: list[TextSpan] = []
            switched = False
            for sp in cur_ln.spans:
                if not switched and (not sp.text.strip() or _matches_lead(sp)):
                    head_spans.append(sp)
                else:
                    switched = True
                    rem_spans.append(sp)
            if head_spans:
                h_line = TextLine(head_spans, head_spans[0].x0, min(s.y0 for s in head_spans), head_spans[-1].x1, max(s.y1 for s in head_spans))
                ht = _format_line_with_inline_math(h_line, body_size)
                if ht:
                    head_parts.append(ht)
            if switched:
                if rem_spans:
                    r_line = TextLine(rem_spans, rem_spans[0].x0, min(s.y0 for s in rem_spans), rem_spans[-1].x1, max(s.y1 for s in rem_spans))
                    rt = _format_line_with_inline_math(r_line, body_size)
                    if rt:
                        rem_parts.append(rt)
                idx += 1
                break
            idx += 1
            # Stop extending heading across lines if the heading already ended with terminal punctuation
            # or the next line doesn't start with heading style.
            cur_joined = " ".join(head_parts).strip()
            if cur_joined and cur_joined[-1] in ".!?。！？":
                break
            if idx < len(lines):
                nxt_non_ws = [s for s in lines[idx].spans if s.text.strip()]
                if not nxt_non_ws or not _matches_lead(nxt_non_ws[0]):
                    break

        heading_text = ""
        for hp in head_parts:
            heading_text = _join_text_fragments(heading_text, hp) if heading_text else hp
        rem_text = " ".join(rem_parts).strip()
        if heading_text and len(heading_text) <= 130:
            return heading_text, rem_text, idx

    # Fallback when font weight is uniform: only accept concise standalone or abbreviation-safe split lines.
    if len(raw_txt) > 95:
        return None
    abbr_safe = re.match(
        r"^(\s*[1-9]\d*(?:\.\d+){0,3}\.?\s*.{2,70}?(?<!\bvs)(?<!\be\.g)(?<!\bi\.e)(?<!\bFig)(?<!\bEq)(?<!\bNo)\.)\s+([A-Z].+)$",
        raw_txt,
    )
    if abbr_safe:
        return abbr_safe.group(1).strip(), abbr_safe.group(2).strip(), start_idx + 1
    if len(raw_txt) <= 68:
        return _format_line_with_inline_math(first_ln, body_size), "", start_idx + 1
    return None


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
        lns = _assemble_text_lines(lines_in_box(b), body_size, h_rules=page.h_rules)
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
            rec_txt, _ = formula_recognizer.recognize_checked(crop, max_tokens=32)
            txt = rec_txt or ""
        return txt

    # Pre-extract caption texts for pairing.
    fig_caps = [(b, text_of_box(b)) for b in fig_cap_boxes]
    tbl_caps = [(b, text_of_box(b)) for b in tbl_cap_boxes]
    form_caps = [(b, formula_caption_text(b)) for b in form_cap_boxes]
    used_fig_caps: set[int] = set()
    used_tbl_caps: set[int] = set()
    used_form_caps: set[int] = set()

    # Collect raw figure boxes (excluding header logos / abandon overlaps) and run generalizable cleaning.
    raw_fig_boxes: list[LayoutBox] = []
    primary_blocks: list[tuple[tuple[float, float, float, float], LayoutBox]] = []
    for b in layout_boxes:
        if b.label in ("abandon", "figure_caption", "table_caption", "formula_caption", "table_footnote"):
            continue
        if b.label == "figure":
            if any(_boxes_overlap_ratio((b.x0, b.y0, b.x1, b.y1), (a.x0, a.y0, a.x1, a.y1)) > 0.35 for a in abandon_boxes):
                continue
            if is_first_page and b.y1 < page.height * 0.14:
                continue
            raw_fig_boxes.append(b)
            continue
        primary_blocks.append(((b.x0, b.y0, b.x1, b.y1), b))

    cleaned_fig_boxes, absorbed_sub_caps = _clean_figure_boxes(raw_fig_boxes, fig_caps, page.width)
    used_fig_caps.update(absorbed_sub_caps)
    for fb in cleaned_fig_boxes:
        primary_blocks.append(((fb.x0, fb.y0, fb.x1, fb.y1), fb))

    # Recover any native PDF text lines missed by DocLayout-YOLO (e.g. a dropped section heading like "5.4.2. ...").
    all_detected_boxes = list(layout_boxes) + list(cleaned_fig_boxes)
    uncovered_lines: list[TextLine] = []
    for ln in page.lines:
        raw_txt = _sanitize_text(ln.text).strip()
        if not raw_txt:
            continue
        norm_hf = re.sub(r"\d+", "#", raw_txt)
        if (ln.y1 <= page.height * 0.09 or ln.y0 >= page.height * 0.91) and (
            norm_hf in repeated_hf or PAGE_NUM_RE.match(raw_txt)
        ):
            continue
        if is_first_page and ln.y1 < page.height * 0.12 and ln.avg_size <= body_size * 0.95:
            continue
        if any(_line_overlaps_box(ln, db.x0, db.y0, db.x1, db.y1, margin=3.5) for db in all_detected_boxes):
            continue
        uncovered_lines.append(ln)

    if uncovered_lines:
        mid_x = page.width * 0.5
        uncovered_lines.sort(key=lambda l: (0 if (l.x0 + l.x1) / 2.0 < mid_x else 1, round(l.y0, 1), l.x0))
        synth_groups: list[list[TextLine]] = []
        for ln in uncovered_lines:
            col = 0 if (ln.x0 + ln.x1) / 2.0 < mid_x else 1
            if synth_groups:
                prev = synth_groups[-1][-1]
                prev_col = 0 if (prev.x0 + prev.x1) / 2.0 < mid_x else 1
                if col == prev_col and (ln.y0 - prev.y1) <= body_size * 1.45:
                    # Don't fuse a heading line with a body paragraph line.
                    prev_is_h = _classify_heading_level_fallback(prev, body_size, is_first_page) is not None
                    cur_is_h = _classify_heading_level_fallback(ln, body_size, is_first_page) is not None
                    if prev_is_h == cur_is_h:
                        synth_groups[-1].append(ln)
                        continue
            synth_groups.append([ln])

        for grp in synth_groups:
            gx0 = min(l.x0 for l in grp)
            gy0 = min(l.y0 for l in grp)
            gx1 = max(l.x1 for l in grp)
            gy1 = max(l.y1 for l in grp)
            label = "title" if _classify_heading_level_fallback(grp[0], body_size, is_first_page) is not None else "plain_text"
            sb = LayoutBox(label=label, score=0.5, x0=gx0, y0=gy0, x1=gx1, y1=gy1)
            primary_blocks.append(((gx0, gy0, gx1, gy1), sb))

    ordered_boxes: list[LayoutBox] = _sort_blocks_in_reading_order(primary_blocks, page.width, page.height)

    elements: list[DocElement] = []
    footnotes: list[DocElement] = []
    fig_counter = 0
    tbl_counter = 0
    eq_counter = 0
    cur_in_refs = in_references
    mid = page.width * 0.5

    for b in ordered_boxes:
        if b.label == "title":
            lns = _assemble_text_lines(lines_in_box(b), body_size, h_rules=page.h_rules)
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
            raw_lns = [
                ln
                for ln in lines_in_box(b)
                if not any(_line_overlaps_box(ln, a.x0, a.y0, a.x1, a.y1) for a in abandon_boxes)
            ]
            if not raw_lns:
                continue
            if cur_in_refs:
                for entry in _split_reference_lines(raw_lns, body_size):
                    elements.append(
                        DocElement(
                            kind="reference",
                            page=pno,
                            text=_fix_split_urls(entry),
                            x0=b.x0,
                            y0=b.y0,
                            x1=b.x1,
                            y1=b.y1,
                            in_references=True,
                        )
                    )
                continue

            lns = _assemble_text_lines(raw_lns, body_size, h_rules=page.h_rules)
            para_buf = ""
            prev_ln: TextLine | None = None
            min_x = min(ln.x0 for ln in lns)
            li = 0
            while li < len(lns):
                ln = lns[li]
                raw_txt = _sanitize_text(ln.text).strip()
                if not raw_txt:
                    li += 1
                    continue
                norm_hf = re.sub(r"\d+", "#", raw_txt)
                if (ln.y1 <= page.height * 0.08 or ln.y0 >= page.height * 0.92) and (
                    norm_hf in repeated_hf or PAGE_NUM_RE.match(raw_txt)
                ):
                    li += 1
                    continue

                # Check if a numbered subheading (including style-based multi-line run-in headings) starts here.
                if not para_buf or para_buf[-1] in TERMINAL_PUNCT:
                    runin = _split_runin_heading_spans(lns, li, body_size)
                    if runin is not None:
                        h_text, rem_text, next_li = runin
                        if para_buf:
                            elements.append(DocElement(kind="paragraph", page=pno, text=_fix_split_urls(para_buf), x0=b.x0, y0=b.y0, x1=b.x1, y1=b.y1))
                            para_buf = ""
                        m_num = NUMBERED_HEADING_RE.match(h_text)
                        lvl = min(4, 2 + m_num.group(1).count(".")) if m_num else 4
                        elements.append(DocElement(kind="heading", page=pno, level=lvl, text=h_text, x0=ln.x0, y0=ln.y0, x1=ln.x1, y1=ln.y1))
                        para_buf = rem_text
                        prev_ln = lns[next_li - 1]
                        li = next_li
                        continue

                formatted = _format_line_with_inline_math(ln, body_size)
                if not formatted:
                    li += 1
                    continue
                if prev_ln is not None and para_buf:
                    indented = (ln.x0 - min_x) >= body_size * 1.1 and para_buf[-1] in TERMINAL_PUNCT
                    big_gap = (ln.y0 - prev_ln.y1) > body_size * 1.35
                    if indented or big_gap:
                        elements.append(DocElement(kind="paragraph", page=pno, text=_fix_split_urls(para_buf), x0=b.x0, y0=b.y0, x1=b.x1, y1=prev_ln.y1))
                        para_buf = formatted
                        prev_ln = ln
                        li += 1
                        continue
                para_buf = _join_text_fragments(para_buf, formatted) if para_buf else formatted
                prev_ln = ln
                li += 1

            if para_buf:
                elements.append(DocElement(kind="paragraph", page=pno, text=_fix_split_urls(para_buf), x0=b.x0, y0=b.y0, x1=b.x1, y1=b.y1))

        elif b.label == "isolate_formula":
            eq_counter += 1
            # Strict same-column + interval-distance pairing supporting both inline right-aligned
            # and below-right equation numbers (e.g. Taylor & Francis / IEEE wide equations).
            best_fc = -1
            best_score = 32.0
            is_left_col = b.x1 <= mid + 18.0
            is_right_col = b.x0 >= mid - 18.0
            fcy = (b.y0 + b.y1) / 2.0

            for fi, (fcb, _) in enumerate(form_caps):
                if fi in used_form_caps:
                    continue
                if is_left_col and fcb.x0 > mid + 18.0:
                    continue
                if is_right_col and fcb.x1 < mid - 18.0:
                    continue
                if fcb.x1 < b.x0:
                    continue

                fc_cy = (fcb.y0 + fcb.y1) / 2.0
                # Inline to the right of the formula
                if (b.y0 - 6.0) <= fc_cy <= (b.y1 + 6.0) and fcb.x0 >= b.x1 - 16.0:
                    dist = abs(fc_cy - fcy) * 0.15
                # Placed directly below-right of a wide multi-line formula
                elif -4.0 <= (fcb.y0 - b.y1) <= 26.0 and fcb.x0 >= b.x0:
                    dist = max(0.0, fcb.y0 - b.y1) + 4.0
                else:
                    continue

                if dist < best_score:
                    best_score = dist
                    best_fc = fi

            fc_text = ""
            crop_x0, crop_y0, crop_x1, crop_y1 = b.x0, b.y0, b.x1, b.y1
            if best_fc >= 0:
                used_form_caps.add(best_fc)
                fcb, fc_text = form_caps[best_fc]
                # Keep crop box cleanly clear of the paired equation number (accounting for pad=2.5) so its edge never bleeds into MFR.
                if fcb.y0 >= b.y1 - 6.0 and min(fcb.x1, crop_x1) - max(fcb.x0, crop_x0) > -6.0:
                    crop_y1 = min(crop_y1, fcb.y0 - 3.5)
                elif fcb.x0 >= b.x1 - 12.0 and min(fcb.y1, crop_y1) - max(fcb.y0, crop_y0) > 0:
                    crop_x1 = min(crop_x1, fcb.x0 - 3.5)
            if crop_y1 <= crop_y0 + 4.0:
                crop_y1 = b.y1
            if crop_x1 <= crop_x0 + 4.0:
                crop_x1 = b.x1

            elem = _build_display_formula_element(
                extractor=extractor,
                pno=pno,
                bbox=(crop_x0, crop_y0, crop_x1, crop_y1),
                lines=lines_in_box(b),
                formula_caption_text=fc_text,
                formula_recognizer=formula_recognizer,
                assets_dir=assets_dir,
                eq_index=eq_counter,
            )
            stats["formulas"] += 1
            elements.append(elem)

        elif b.label == "figure":
            fig_counter += 1
            best_ci = -1
            best_rank = (2, 1e9)
            for ci, (cb, ctxt) in enumerate(fig_caps):
                if ci in used_fig_caps or not ctxt:
                    continue
                is_main_cap = FIG_CAPTION_RE.match(ctxt) is not None
                # Vertical gap from figure edge to caption edge (prefer directly below figure).
                below_gap = cb.y0 - b.y1
                above_gap = b.y0 - cb.y1
                if -8.0 <= below_gap <= 90.0:
                    dist = max(0.0, below_gap)
                elif -8.0 <= above_gap <= 60.0:
                    dist = max(0.0, above_gap) + 18.0
                else:
                    continue
                horiz_ok = min(cb.x1, b.x1) - max(cb.x0, b.x0) > -140.0
                if not horiz_ok:
                    continue
                rank = (0 if is_main_cap else 1, dist)
                if rank < best_rank:
                    best_rank = rank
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

            # Prefer PyMuPDF's native table if one matches this box, else reconstruct via rules + text coordinates!
            matched_tbl = next(
                (t for t in page.tables if abs(t.x0 - b.x0) < 30 and abs(t.y0 - b.y0) < 30 and len(t.rows) >= 2),
                None,
            )
            if matched_tbl is None:
                matched_tbl = _extract_table_from_lines(
                    (b.x0, b.y0, b.x1, b.y1), page.lines, body_size, h_rules=page.h_rules
                )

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

    ordered = _sort_blocks_in_reading_order(
        [((ln.x0, ln.y0, ln.x1, ln.y1), ln) for ln in body_lines], page.width, page.height
    )
    page_elements: list[DocElement] = []
    cur_in_refs = in_references
    eq_counter = 0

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
            eq_counter += 1
            elem = _build_display_formula_element(
                extractor=extractor,
                pno=pno,
                bbox=(line.x0, line.y0, line.x1, line.y1),
                lines=[line],
                formula_caption_text="",
                formula_recognizer=formula_recognizer,
                assets_dir=assets_dir,
                eq_index=eq_counter,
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
            elem.kind == "reference"
            and merged
            and merged[-1].kind == "reference"
            and elem.text
            and not REF_START_RE.match(elem.text)
        ):
            merged[-1].text = _fix_split_urls(_join_text_fragments(merged[-1].text, elem.text))
            continue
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
            merged[-1].text = _fix_split_urls(_join_text_fragments(merged[-1].text, elem.text))
            continue
        merged.append(elem)
    return merged
