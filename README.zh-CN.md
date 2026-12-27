<div align="center">

# PDFdown

Pagella 的离线 PDF 转 Markdown 扩展。

[English](README.md) · [简体中文](README.zh-CN.md) · [Pagella](https://github.com/pagella-studio/pagella) · [发行版](https://github.com/pagella-studio/pdfdown/releases)

</div>

---

**PDFdown** 是 [Pagella](https://github.com/pagella-studio/pagella) 的独立外部插件，用于在本地离线将文字型学术 PDF 转换为结构化 Markdown，并在完成后与原 PDF 分屏对照。

## 功能

- **版面解析** — 基于 ONNX 块优先检测还原单双栏阅读顺序与各级标题，自动过滤封面页与页眉页脚。
- **表格还原** — 依据原生矢量线与文字坐标，将三线表与网格表转换为标准 Markdown 表格。
- **公式识别** — 通过 Pix2Text-MFR ONNX 模型识别独立公式并保留编号配对。
- **按需依赖** — 运行库与 ONNX 模型在「设置 → PDFdown」中按需从 GitHub Releases 下载，支持断点续传、可选镜像前缀与 SHA-256 校验。

## 安装

1. 在 **Pagella → 设置 → 插件 → 外部插件** 中安装（或填入 `pagella-studio/pdfdown`）。
2. 打开 **「设置 → PDFdown」** 点击 **「补全依赖」** 下载离线运行库与模型。
3. 在 `PDFView` 中打开文字型 PDF，点击顶部工具栏按钮即可转换并分屏查看。

## 测试与打包

```powershell
node --test tests/pdfdown.test.mjs
node scripts/pack-release.mjs
```

## 协议与声明

基于 **GNU Affero General Public License v3.0**（[LICENSE](LICENSE)）开源。

离线模型基于 **DocLayout-YOLO**（AGPL-3.0）与 **Pix2Text-MFR**（MIT），完整声明与上游链接见 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。
