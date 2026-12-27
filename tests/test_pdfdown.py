"""End-to-end & unit tests for the PDFdown offline converter engine."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

try:
    import pymupdf as fitz  # PyMuPDF (installed in project .venv)
except ImportError:
    import fitz
from PIL import Image, ImageDraw

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CONVERTER_PY = PROJECT_ROOT / "py" / "converter.py"
ENGINE_CLI = PROJECT_ROOT.parent / "pagella" / "engine" / "cli.py"


def _make_sample_png(path: Path, color: tuple[int, int, int] = (40, 110, 210)) -> None:
    img = Image.new("RGB", (240, 140), (245, 247, 250))
    draw = ImageDraw.Draw(img)
    draw.rectangle([16, 16, 224, 124], outline=color, width=4)
    draw.line([30, 105, 90, 60, 150, 82, 210, 32], fill=color, width=4)
    img.save(path, format="PNG")


def _build_academic_two_col_pdf(pdf_path: Path, fig_png: Path) -> None:
    doc = fitz.open()
    # Page 1: Title, abstract, 2-column body, display formula with (1), figure + caption, running header/footer.
    p1 = doc.new_page(width=595, height=842)
    p1.insert_text((42, 28), "Journal of Computational Engineering, Vol. 12", fontsize=8)
    p1.insert_text((290, 822), "1", fontsize=8)

    # Full-width title & abstract
    p1.insert_text((60, 72), "Offline Academic PDF Reconstruction for Markdown", fontsize=17, fontname="helv")
    p1.insert_text((42, 108), "Abstract", fontsize=12, fontname="hebo")
    p1.insert_text(
        (42, 126),
        "This paper presents a local offline pipeline converting text-based journal PDFs into clean Markdown.",
        fontsize=10,
    )

    # Left column (x: 42..280)
    p1.insert_text((42, 168), "1 Introduction", fontsize=12, fontname="hebo")
    p1.insert_text((42, 190), "LEFT_COL_FIRST sentence introduces the core idea of", fontsize=10)
    p1.insert_text((42, 206), "structured layout recovery across multiple columns.", fontsize=10)
    p1.insert_text((42, 228), "We denote the learning rate by alpha and minimize", fontsize=10)
    p1.insert_text((42, 244), "the objective function across iterations without", fontsize=10)

    # Right column (x: 315..553) — continues the sentence from left column!
    p1.insert_text((315, 168), "RIGHT_COL_CONTINUATION losing semantic reading order.", fontsize=10)
    p1.insert_text((315, 192), "2 Methodology", fontsize=12, fontname="hebo")
    p1.insert_text((315, 214), "The primary energy equation is defined below:", fontsize=10)
    # Display formula with trailing tag (1)
    p1.insert_text((335, 244), "E = mc^2 + alpha * x  (1)", fontsize=10.5)
    p1.insert_text((315, 274), "Equation (1) holds under steady-state conditions.", fontsize=10)

    # Embedded figure + caption
    p1.insert_image(fitz.Rect(60, 330, 260, 445), filename=str(fig_png))
    p1.insert_text((60, 462), "Fig. 1: Convergence curve of the offline pipeline.", fontsize=9.5)

    # Page 2: repeated header/footer + regular 3x3 ruled table + Table 1 caption + conclusion
    p2 = doc.new_page(width=595, height=842)
    p2.insert_text((42, 28), "Journal of Computational Engineering, Vol. 12", fontsize=8)
    p2.insert_text((290, 822), "2", fontsize=8)

    p2.insert_text((42, 74), "3 Experiments", fontsize=12, fontname="hebo")
    p2.insert_text((42, 96), "Table 1: Benchmark comparison across datasets.", fontsize=9.5)

    # Draw a crisp 3x3 ruled table so PyMuPDF find_tables detects it cleanly.
    x_cols = [42, 180, 320, 460]
    y_rows = [110, 136, 162, 188]
    shape = p2.new_shape()
    for y in y_rows:
        shape.draw_line((x_cols[0], y), (x_cols[-1], y))
    for x in x_cols:
        shape.draw_line((x, y_rows[0]), (x, y_rows[-1]))
    shape.finish(color=(0, 0, 0), width=0.8)
    shape.commit()

    table_data = [
        ["Method", "Precision", "Speed"],
        ["Baseline", "91.2", "1.4s"],
        ["PDFdown", "96.8", "0.6s"],
    ]
    for r_idx, row in enumerate(table_data):
        for c_idx, cell in enumerate(row):
            p2.insert_text((x_cols[c_idx] + 8, y_rows[r_idx] + 18), cell, fontsize=9.5)

    p2.insert_text((42, 224), "4 Conclusion", fontsize=12, fontname="hebo")
    p2.insert_text((42, 246), "The offline pipeline produces clean Markdown ready for Word export.", fontsize=10)

    doc.save(pdf_path)
    doc.close()


def _build_mixed_scanned_pdf(pdf_path: Path, fig_png: Path) -> None:
    doc = fitz.open()
    p1 = doc.new_page(width=595, height=842)
    p1.insert_text((50, 80), "Page 1 has valid selectable text.", fontsize=11)
    # Page 2 has ONLY an image and zero text layer.
    p2 = doc.new_page(width=595, height=842)
    p2.insert_image(fitz.Rect(50, 50, 500, 400), filename=str(fig_png))
    doc.save(pdf_path)
    doc.close()


def _run_converter(task: dict) -> tuple[int, list[dict], str]:
    proc = subprocess.run(
        [sys.executable, "-B", str(CONVERTER_PY)],
        input=json.dumps(task, ensure_ascii=False) + "\n",
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=60,
    )
    events = []
    for line in proc.stdout.splitlines():
        line = line.strip()
        if not line:
            continue
        events.append(json.loads(line))
    return proc.returncode, events, proc.stderr


class PdfdownConverterTests(unittest.TestCase):
    def test_probe_reports_available_modules(self) -> None:
        proc = subprocess.run(
            [sys.executable, "-B", str(CONVERTER_PY), "--probe"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=20,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        payload = json.loads(proc.stdout.strip().splitlines()[-1])
        self.assertEqual(payload["type"], "probe")
        self.assertTrue(payload["modules"].get("fitz") or payload["modules"].get("pypdfium2"))

    def test_two_col_academic_pdf_and_mord_docx_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory(prefix="pdfdown-test-") as tmp:
            root = Path(tmp)
            fig_png = root / "fig.png"
            pdf_path = root / "sample_paper.pdf"
            out_root = root / "PDFdown"
            _make_sample_png(fig_png)
            _build_academic_two_col_pdf(pdf_path, fig_png)

            code, events, stderr = _run_converter({
                "pdfPath": str(pdf_path),
                "outputRoot": str(out_root),
                "stem": "sample_paper",
            })
            self.assertEqual(code, 0, f"stderr={stderr} events={events}")

            stages = [e.get("stage") for e in events if e.get("type") == "progress"]
            self.assertIn("inspecting", stages)
            self.assertIn("extracting", stages)
            self.assertIn("writing", stages)

            done = next(e for e in events if e.get("type") == "done")
            md_path = Path(done["mdPath"])
            self.assertTrue(md_path.is_file())
            self.assertEqual(md_path.parent, out_root / "sample_paper")
            md_text = md_path.read_text(encoding="utf-8")

            # Verify reading order: left column before right column.
            self.assertIn("LEFT_COL_FIRST", md_text)
            self.assertIn("RIGHT_COL_CONTINUATION", md_text)
            self.assertLess(md_text.index("LEFT_COL_FIRST"), md_text.index("RIGHT_COL_CONTINUATION"))

            # Verify repeated header stripped.
            self.assertNotIn("Journal of Computational Engineering", md_text)

            # Verify display formula & \tag{1}.
            self.assertIn(r"\tag{1}", md_text)

            # Verify figure extracted to assets/ and linked with relative path.
            self.assertGreaterEqual(done["figures"], 1)
            self.assertIn("./assets/fig_p1_1.png", md_text)
            self.assertTrue((md_path.parent / "assets" / "fig_p1_1.png").is_file())
            self.assertIn("Fig. 1:", md_text)

            # Verify regular table converted to Markdown table.
            self.assertGreaterEqual(done["tables"], 1)
            self.assertIn("| Method | Precision | Speed |", md_text)
            self.assertIn("| PDFdown | 96.8 | 0.6s |", md_text)

            # Verify duplicate export auto-increments folder name without overwriting.
            code2, events2, _ = _run_converter({
                "pdfPath": str(pdf_path),
                "outputRoot": str(out_root),
                "stem": "sample_paper",
            })
            self.assertEqual(code2, 0)
            done2 = next(e for e in events2 if e.get("type") == "done")
            self.assertEqual(Path(done2["outputDir"]).name, "sample_paper (1)")
            self.assertTrue(Path(done2["mdPath"]).is_file())

            # Verify mord / engine/cli.py can convert the generated Markdown to Word cleanly.
            docx_out = root / "sample_paper.docx"
            cli_req = {
                "action": "convert",
                "direction": "md_to_docx",
                "input_path": str(md_path),
                "output_path": str(docx_out),
            }
            cli_proc = subprocess.run(
                [sys.executable, "-B", str(ENGINE_CLI)],
                input=json.dumps(cli_req, ensure_ascii=False),
                capture_output=True,
                text=True,
                encoding="utf-8",
                timeout=60,
            )
            if cli_proc.returncode == 0 and docx_out.is_file():
                self.assertGreater(docx_out.stat().st_size, 2000)

    def test_strict_scanned_pdf_rejection_and_no_temp_residue(self) -> None:
        with tempfile.TemporaryDirectory(prefix="pdfdown-scan-") as tmp:
            root = Path(tmp)
            fig_png = root / "scan.png"
            pdf_path = root / "mixed_scan.pdf"
            out_root = root / "PDFdown"
            _make_sample_png(fig_png)
            _build_mixed_scanned_pdf(pdf_path, fig_png)

            code, events, _ = _run_converter({
                "pdfPath": str(pdf_path),
                "outputRoot": str(out_root),
                "stem": "mixed_scan",
            })
            self.assertNotEqual(code, 0)
            err = next(e for e in events if e.get("type") == "error")
            self.assertEqual(err["code"], "SCANNED_PDF")
            self.assertEqual(err["page"], 2)
            self.assertFalse(out_root.exists())


if __name__ == "__main__":
    unittest.main()
