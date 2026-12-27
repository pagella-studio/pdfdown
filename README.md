<div align="center">

# PDFdown

Offline text-layer PDF to Markdown extension for Pagella.

[English](README.md) · [简体中文](README.zh-CN.md) · [Pagella](https://github.com/pagella-studio/pagella) · [Releases](https://github.com/pagella-studio/pdfdown/releases)

</div>

---

**PDFdown** is an external extension for [Pagella](https://github.com/pagella-studio/pagella). It converts text-layer academic PDFs into structured Markdown offline and opens the result beside the source PDF in split view.

## Features

- **Layout analysis** — Block-first ONNX layout detection for single- and two-column reading order, heading levels, and cover/header filtering.
- **Table recovery** — Reconstructs three-line and grid tables into GFM Markdown from vector lines and text coordinates.
- **Formula decoding** — Recognizes display equations via Pix2Text-MFR ONNX models and pairs them with `\tag` numbers.
- **On-demand bundles** — Downloads runtime packages and ONNX weights from GitHub Releases on demand with resume support and SHA-256 verification.

## Installation

1. Install from **Pagella → Settings → Plugins → External Plugins** (or repository `pagella-studio/pdfdown`).
2. Open **Settings → PDFdown** and download the offline runtime and model bundles.
3. Open a text-layer PDF in `PDFView` and run conversion from the toolbar.

## Testing & Packaging

```powershell
node --test tests/pdfdown.test.mjs
node scripts/pack-release.mjs
```

## License & Notices

Licensed under **GNU Affero General Public License v3.0** ([LICENSE](LICENSE)).

Offline model bundles incorporate **DocLayout-YOLO** (AGPL-3.0) and **Pix2Text-MFR** (MIT). Full notices and upstream links are listed in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
