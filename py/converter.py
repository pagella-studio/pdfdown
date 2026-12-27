"""PDFdown CLI / JSON-Lines worker process.

Reads a single JSON task from stdin (or `--task-json`), runs strictly offline
PDF -> Markdown conversion, emits UTF-8 JSON Lines progress events to stdout,
and writes output atomically via a temporary directory (auto-cleaned on error
or cancellation).
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import signal
import sys
import tempfile
from pathlib import Path
from typing import Any

# Ensure sibling modules and plugin runtime site-packages are importable even under
# Windows Embeddable Python (whose python312._pth ignores PYTHONPATH automatically).
_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

for _env_key in ("PDFDOWN_SITE_PACKAGES", "PYTHONPATH"):
    _raw_paths = os.environ.get(_env_key, "")
    if not _raw_paths:
        continue
    for _entry in _raw_paths.split(os.pathsep):
        _p = _entry.strip()
        if _p and os.path.isdir(_p) and _p not in sys.path:
            sys.path.insert(0, _p)
            if hasattr(os, "add_dll_directory"):
                for _dll_sub in ("onnxruntime/capi", "pypdfium2_raw"):
                    _dll_dir = os.path.join(_p, _dll_sub)
                    if os.path.isdir(_dll_dir):
                        try:
                            os.add_dll_directory(_dll_dir)
                        except OSError:
                            pass

# Hard-disable network/hub checks for all downstream ML/ONNX libraries.
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["DISABLE_MODEL_SOURCE_CHECK"] = "True"

from layout_reconstruct import reconstruct_document
from onnx_models import LayoutBox, OnnxFormulaRecognizer, OnnxLayoutDetector
from pdf_extract import PageData, PdfDocumentExtractor

_ACTIVE_TEMP_DIR: Path | None = None


def emit(payload: dict[str, Any]) -> None:
    sys.stdout.write(json.dumps(payload, ensure_ascii=False) + "\n")
    sys.stdout.flush()


def _cleanup_temp() -> None:
    global _ACTIVE_TEMP_DIR
    if _ACTIVE_TEMP_DIR is not None and _ACTIVE_TEMP_DIR.exists():
        shutil.rmtree(_ACTIVE_TEMP_DIR, ignore_errors=True)
    _ACTIVE_TEMP_DIR = None


def _handle_signal(signum: int, _frame: Any) -> None:
    _cleanup_temp()
    sys.exit(128 + signum)


def sanitize_stem(name: str) -> str:
    cleaned = re.sub(r'[\\/:*?"<>|\r\n]+', "_", (name or "").strip()).strip(". ")
    return cleaned[:100] or "document"


def reserve_output_folder(parent_dir: Path, stem: str) -> Path:
    parent_dir.mkdir(parents=True, exist_ok=True)
    base = sanitize_stem(stem)
    candidate = parent_dir / base
    if not candidate.exists():
        return candidate
    idx = 1
    while True:
        alt = parent_dir / f"{base} ({idx})"
        if not alt.exists():
            return alt
        idx += 1


def run_task(task: dict[str, Any]) -> int:
    global _ACTIVE_TEMP_DIR

    pdf_path = Path(str(task.get("pdfPath", "")).strip())
    output_root = Path(str(task.get("outputRoot", "")).strip())
    models_dir_raw = str(task.get("modelsDir", "") or "").strip()
    models_dir = Path(models_dir_raw) if models_dir_raw else None
    stem = sanitize_stem(str(task.get("stem") or pdf_path.stem))

    if not pdf_path.is_file():
        emit({"type": "error", "code": "NOT_FOUND", "message": f"未找到 PDF 文件：{pdf_path}"})
        return 1

    emit({
        "type": "progress",
        "stage": "inspecting",
        "page": 0,
        "total": 0,
        "percent": 2,
        "message": "正在检查文字层…",
    })

    try:
        extractor = PdfDocumentExtractor(pdf_path)
    except Exception as exc:
        emit({"type": "error", "code": "MISSING_DEPS", "message": str(exc)})
        return 2

    try:
        with extractor:
            total_pages = extractor.page_count
            if total_pages <= 0:
                emit({"type": "error", "code": "EMPTY_PDF", "message": "PDF 不包含任何页面"})
                return 1

            # Strict scanned-PDF guard: reject if ANY page has no text layer.
            ok_text, missing_page = extractor.check_all_pages_have_text()
            if not ok_text:
                emit({
                    "type": "error",
                    "code": "SCANNED_PDF",
                    "page": missing_page,
                    "message": f"检测到第 {missing_page} 页无文字层（疑似扫描件），当前版本暂不支持扫描件 PDF",
                })
                return 3

            layout_detector = OnnxLayoutDetector(models_dir)
            formula_recognizer = OnnxFormulaRecognizer(models_dir)

            output_root.mkdir(parents=True, exist_ok=True)
            tmp_dir = Path(tempfile.mkdtemp(prefix=".pdfdown-tmp-", dir=str(output_root)))
            _ACTIVE_TEMP_DIR = tmp_dir
            assets_dir = tmp_dir / "assets"
            assets_dir.mkdir(parents=True, exist_ok=True)

            pages: list[PageData] = []
            page_layout_boxes: dict[int, list[LayoutBox]] = {}

            for pno in range(1, total_pages + 1):
                pct = 5 + int((pno - 1) / max(total_pages, 1) * 75)
                emit({
                    "type": "progress",
                    "stage": "extracting",
                    "page": pno,
                    "total": total_pages,
                    "percent": pct,
                    "message": f"正在解析第 {pno}/{total_pages} 页…",
                })
                pdata = extractor.extract_page(pno)
                pages.append(pdata)
                if layout_detector.available:
                    page_img = extractor.render_page_image(pno, dpi=150)
                    if page_img is not None:
                        page_layout_boxes[pno] = layout_detector.detect(page_img, pdata.width, pdata.height)

            emit({
                "type": "progress",
                "stage": "writing",
                "page": total_pages,
                "total": total_pages,
                "percent": 88,
                "message": "正在整理版面与公式并生成 Markdown…",
            })

            markdown, stats = reconstruct_document(
                extractor=extractor,
                pages=pages,
                page_layout_boxes=page_layout_boxes,
                formula_recognizer=formula_recognizer if formula_recognizer.available else None,
                assets_dir=assets_dir,
            )

            # Remove empty assets folder if no figures/tables were cropped.
            if assets_dir.exists() and not any(assets_dir.iterdir()):
                assets_dir.rmdir()

            final_folder = reserve_output_folder(output_root, stem)
            md_filename = f"{final_folder.name}.md"
            (tmp_dir / md_filename).write_text(markdown, encoding="utf-8")

            # Atomic move from temp folder into final reserved folder.
            os.replace(str(tmp_dir), str(final_folder))
            _ACTIVE_TEMP_DIR = None

            final_md = final_folder / md_filename
            final_assets = final_folder / "assets"
            emit({
                "type": "done",
                "mdPath": str(final_md),
                "outputDir": str(final_folder),
                "assetsDir": str(final_assets) if final_assets.exists() else "",
                "pages": total_pages,
                "figures": stats.get("figures", 0),
                "tables": stats.get("tables", 0),
                "formulas": stats.get("formulas", 0),
                "backend": extractor.backend,
                "usedOnnxLayout": layout_detector.available,
                "usedOnnxFormula": formula_recognizer.available,
            })
            return 0
    except Exception as exc:
        _cleanup_temp()
        emit({"type": "error", "code": "CONVERT_FAILED", "message": f"转换失败：{exc}"})
        return 1


def main() -> int:
    signal.signal(signal.SIGINT, _handle_signal)
    if hasattr(signal, "SIGTERM"):
        signal.signal(signal.SIGTERM, _handle_signal)

    parser = argparse.ArgumentParser(description="PDFdown offline converter worker")
    parser.add_argument("--task-json", dest="task_json", default="", help="Optional JSON task payload")
    parser.add_argument("--probe", action="store_true", help="Probe installed PDF/ONNX dependencies")
    args = parser.parse_args()

    if args.probe:
        mods: dict[str, bool] = {}
        for mod in ("onnxruntime", "numpy", "PIL", "pypdfium2", "pdfminer", "fitz"):
            try:
                __import__(mod)
                mods[mod] = True
            except Exception:
                mods[mod] = False
        emit({"type": "probe", "modules": mods})
        return 0

    raw = args.task_json.lstrip("\ufeff").strip()
    if not raw:
        raw = sys.stdin.read().lstrip("\ufeff").strip()
    if not raw:
        emit({"type": "error", "code": "INVALID_TASK", "message": "缺少转换任务参数"})
        return 1

    try:
        task = json.loads(raw)
    except Exception as exc:
        emit({"type": "error", "code": "INVALID_TASK", "message": f"任务参数 JSON 无效：{exc}"})
        return 1

    return run_task(task)


if __name__ == "__main__":
    raise SystemExit(main())
