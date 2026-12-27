#!/usr/bin/env python3
"""Build modular <=100MB offline asset bundles for the PDFdown plugin and update assets-manifest.json.

Usage example:
  .venv\\Scripts\\python.exe scripts\\build-pdfdown-assets.py \\
      --out-dir release\\pdfdown-assets \\
      --release-tag pdfdown-assets-v1.0.0 \\
      --build-runtime \\
      --layout-model path\\to\\doclayout_yolo.onnx \\
      --formula-dir path\\to\\formula_onnx_dir
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

GITHUB_MAX_BYTES = 512 * 1024 * 1024
PROJECT_ROOT = Path(__file__).resolve().parent.parent
MANIFEST_PATH = PROJECT_ROOT / "assets-manifest.json"

RUNTIME_PACKAGES = [
    "onnxruntime",
    "pypdfium2",
    "pdfminer.six",
    "numpy",
    "pillow",
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def zip_directory(src_dir: Path, out_zip: Path) -> int:
    out_zip.parent.mkdir(parents=True, exist_ok=True)
    if out_zip.exists():
        out_zip.unlink()
    with zipfile.ZipFile(out_zip, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for item in sorted(src_dir.rglob("*")):
            if item.is_file():
                rel = item.relative_to(src_dir).as_posix()
                zf.write(item, arcname=rel)
    size = out_zip.stat().st_size
    if size > GITHUB_MAX_BYTES:
        raise RuntimeError(
            f"{out_zip.name} 体积为 {size / (1024 * 1024):.1f} MB，超出单包 512 MB 限制"
        )
    return size


def prune_site_packages(site_pkgs: Path) -> None:
    for pattern in ("__pycache__", "tests", "test", "*.dist-info/RECORD"):
        for path in list(site_pkgs.rglob(pattern)):
            if path.is_dir():
                shutil.rmtree(path, ignore_errors=True)
    for ext in ("*.pyc", "*.pyo", "*.pdb", "*.lib"):
        for path in site_pkgs.rglob(ext):
            try:
                path.unlink()
            except OSError:
                pass


def build_runtime_zip(out_zip: Path, python_exe: str) -> tuple[int, str]:
    with tempfile.TemporaryDirectory(prefix="pdfdown-rt-") as tmp:
        stage = Path(tmp) / "site-packages"
        stage.mkdir(parents=True, exist_ok=True)
        cmd = [
            python_exe,
            "-m",
            "pip",
            "install",
            "--target",
            str(stage),
            "--only-binary=:all:",
            "--platform",
            "win_amd64",
            "--python-version",
            "3.12",
            "--implementation",
            "cp",
            "--abi",
            "cp312",
            "--no-compile",
            *RUNTIME_PACKAGES,
        ]
        subprocess.run(cmd, check=True)
        prune_site_packages(stage)
        size = zip_directory(Path(tmp), out_zip)
        return size, sha256_file(out_zip)


def build_layout_zip(model_path: Path, out_zip: Path) -> tuple[int, str]:
    if not model_path.is_file():
        raise FileNotFoundError(f"未找到版面模型：{model_path}")
    with tempfile.TemporaryDirectory(prefix="pdfdown-layout-") as tmp:
        shutil.copy2(model_path, Path(tmp) / "doclayout_yolo.onnx")
        size = zip_directory(Path(tmp), out_zip)
        return size, sha256_file(out_zip)


def build_formula_zips(formula_dir: Path, out_dir: Path) -> tuple[tuple[int, str], tuple[int, str]]:
    required = ("encoder_model.onnx", "decoder_model.onnx", "tokenizer.json")
    for fname in required:
        if not (formula_dir / fname).is_file():
            raise FileNotFoundError(f"公式模型目录缺少 {fname}：{formula_dir}")

    enc_zip = out_dir / "pdfdown-formula-encoder.zip"
    with tempfile.TemporaryDirectory(prefix="pdfdown-fenc-") as tmp:
        shutil.copy2(formula_dir / "encoder_model.onnx", Path(tmp) / "encoder_model.onnx")
        enc_size = zip_directory(Path(tmp), enc_zip)
        enc_res = (enc_size, sha256_file(enc_zip))

    dec_zip = out_dir / "pdfdown-formula-decoder.zip"
    with tempfile.TemporaryDirectory(prefix="pdfdown-fdec-") as tmp:
        shutil.copy2(formula_dir / "decoder_model.onnx", Path(tmp) / "decoder_model.onnx")
        shutil.copy2(formula_dir / "tokenizer.json", Path(tmp) / "tokenizer.json")
        dec_size = zip_directory(Path(tmp), dec_zip)
        dec_res = (dec_size, sha256_file(dec_zip))

    return enc_res, dec_res


def main() -> int:
    parser = argparse.ArgumentParser(description="Build PDFdown <=100MB asset zips and update manifest")
    parser.add_argument("--out-dir", default=str(PROJECT_ROOT / "release-assets"))
    parser.add_argument("--release-tag", default="v1.0.0")
    parser.add_argument("--base-url", default="")
    parser.add_argument("--build-runtime", action="store_true")
    parser.add_argument("--layout-model", default="")
    parser.add_argument("--formula-dir", default="")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    manifest["releaseTag"] = args.release_tag
    if args.base_url:
        manifest["defaultBaseUrl"] = args.base_url.rstrip("/")
    else:
        manifest["defaultBaseUrl"] = f"https://github.com/pagella-studio/pdfdown/releases/download/{args.release_tag}"

    updates: dict[str, tuple[int, str]] = {}
    if args.build_runtime:
        z = out_dir / "pdfdown-runtime-win64.zip"
        updates["runtime-win64"] = build_runtime_zip(z, sys.executable)
        print(f"[pdfdown] runtime-win64 -> {z} ({updates['runtime-win64'][0] / 1048576:.1f} MB)")

    if args.layout_model:
        z = out_dir / "pdfdown-layout-model.zip"
        updates["layout-model"] = build_layout_zip(Path(args.layout_model), z)
        print(f"[pdfdown] layout-model -> {z} ({updates['layout-model'][0] / 1048576:.1f} MB)")

    if args.formula_dir:
        enc_res, dec_res = build_formula_zips(Path(args.formula_dir), out_dir)
        updates["formula-encoder"] = enc_res
        updates["formula-decoder"] = dec_res
        print(f"[pdfdown] formula-encoder -> {out_dir / 'pdfdown-formula-encoder.zip'} ({enc_res[0] / 1048576:.1f} MB)")
        print(f"[pdfdown] formula-decoder -> {out_dir / 'pdfdown-formula-decoder.zip'} ({dec_res[0] / 1048576:.1f} MB)")

    for bundle in manifest.get("bundles", []):
        bid = bundle.get("id")
        if bid in updates:
            size, digest = updates[bid]
            bundle["expectedBytes"] = size
            bundle["sha256"] = digest

    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[pdfdown] updated {MANIFEST_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
