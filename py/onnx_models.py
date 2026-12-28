"""Offline ONNX inference wrappers for layout detection and formula recognition.

Strictly offline: never initiates network requests, never downloads models.
Expects pre-installed local ONNX models under `models_dir`:
  - `layout/doclayout_yolo.onnx` (optional)
  - `formula/encoder_model.onnx`, `formula/decoder_model.onnx`, `formula/tokenizer.json` (optional)
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

# Hard-disable any implicit hub/network calls from third-party libraries.
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["DISABLE_MODEL_SOURCE_CHECK"] = "True"

try:
    import numpy as np
except Exception:  # pragma: no cover
    np = None  # type: ignore

try:
    import onnxruntime as ort
except Exception:  # pragma: no cover
    ort = None  # type: ignore

try:
    from PIL import Image
except Exception:  # pragma: no cover
    Image = None  # type: ignore


DOCLAYOUT_LABELS: dict[int, str] = {
    0: "title",
    1: "plain_text",
    2: "abandon",
    3: "figure",
    4: "figure_caption",
    5: "table",
    6: "table_caption",
    7: "table_footnote",
    8: "isolate_formula",
    9: "formula_caption",
}


@dataclass(slots=True)
class LayoutBox:
    label: str
    score: float
    x0: float
    y0: float
    x1: float
    y1: float

    @property
    def width(self) -> float:
        return max(0.0, self.x1 - self.x0)

    @property
    def height(self) -> float:
        return max(0.0, self.y1 - self.y0)

    @property
    def area(self) -> float:
        return self.width * self.height


def _create_cpu_session(model_path: Path) -> Any:
    if ort is None:
        return None
    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    cpu_count = os.cpu_count() or 4
    opts.intra_op_num_threads = max(1, min(4, cpu_count))
    opts.inter_op_num_threads = 1
    return ort.InferenceSession(
        str(model_path),
        sess_options=opts,
        providers=["CPUExecutionProvider"],
    )


def _letterbox(image: Any, target_size: int = 1024) -> tuple[Any, float, float, float]:
    w, h = image.size
    scale = min(target_size / max(w, 1), target_size / max(h, 1))
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    resized = image.resize((new_w, new_h), Image.Resampling.BILINEAR)
    canvas = Image.new("RGB", (target_size, target_size), (114, 114, 114))
    pad_x = (target_size - new_w) // 2
    pad_y = (target_size - new_h) // 2
    canvas.paste(resized, (pad_x, pad_y))
    arr = np.asarray(canvas, dtype=np.float32) / 255.0
    arr = np.transpose(arr, (2, 0, 1))[None, ...]
    return arr, scale, float(pad_x), float(pad_y)


def _iou(a: LayoutBox, b: LayoutBox) -> float:
    ix0 = max(a.x0, b.x0)
    iy0 = max(a.y0, b.y0)
    ix1 = min(a.x1, b.x1)
    iy1 = min(a.y1, b.y1)
    inter = max(0.0, ix1 - ix0) * max(0.0, iy1 - iy0)
    if inter <= 0.0:
        return 0.0
    union = a.area + b.area - inter
    return inter / union if union > 0.0 else 0.0


def _nms(boxes: list[LayoutBox], iou_threshold: float = 0.45) -> list[LayoutBox]:
    ordered = sorted(boxes, key=lambda b: b.score, reverse=True)
    kept: list[LayoutBox] = []
    for cand in ordered:
        if any(cand.label == k.label and _iou(cand, k) > iou_threshold for k in kept):
            continue
        kept.append(cand)
    return kept


class OnnxLayoutDetector:
    """DocLayout-YOLO ONNX detector (CPU)."""

    def __init__(self, models_dir: Path | None, conf_threshold: float = 0.25) -> None:
        self.conf_threshold = conf_threshold
        self.session: Any = None
        self.input_name: str = ""
        self.input_size: int = 1024
        if not models_dir or ort is None or np is None or Image is None:
            return
        candidates = [
            models_dir / "layout" / "doclayout_yolo.onnx",
            models_dir / "layout" / "model.onnx",
            models_dir / "doclayout_yolo.onnx",
        ]
        for path in candidates:
            if path.is_file():
                try:
                    sess = _create_cpu_session(path)
                    if sess is not None:
                        self.session = sess
                        inp = sess.get_inputs()[0]
                        self.input_name = inp.name
                        if len(inp.shape) >= 4 and isinstance(inp.shape[2], int) and inp.shape[2] > 0:
                            self.input_size = int(inp.shape[2])
                        break
                except Exception:
                    self.session = None

    @property
    def available(self) -> bool:
        return self.session is not None

    def detect(self, page_image: Any, page_width: float, page_height: float) -> list[LayoutBox]:
        if not self.available or page_image is None:
            return []
        rgb = page_image.convert("RGB")
        img_w, img_h = rgb.size
        tensor, scale, pad_x, pad_y = _letterbox(rgb, self.input_size)
        outputs = self.session.run(None, {self.input_name: tensor})
        if not outputs:
            return []
        preds = np.asarray(outputs[0])
        if preds.ndim == 3:
            preds = preds[0]
        # Support both YOLOv10 end-to-end [N, 6] (x0,y0,x1,y1,conf,cls)
        # and classic YOLO [4+C, N] or [N, 4+C].
        boxes: list[LayoutBox] = []
        sx = page_width / max(img_w, 1)
        sy = page_height / max(img_h, 1)

        if preds.ndim == 2 and preds.shape[1] == 6:
            for row in preds:
                conf = float(row[4])
                if conf < self.conf_threshold:
                    continue
                cls_id = int(round(float(row[5])))
                label = DOCLAYOUT_LABELS.get(cls_id, "plain_text")
                x0 = max(0.0, (float(row[0]) - pad_x) / scale) * sx
                y0 = max(0.0, (float(row[1]) - pad_y) / scale) * sy
                x1 = min(float(img_w), (float(row[2]) - pad_x) / scale) * sx
                y1 = min(float(img_h), (float(row[3]) - pad_y) / scale) * sy
                if x1 > x0 + 2 and y1 > y0 + 2:
                    boxes.append(LayoutBox(label=label, score=conf, x0=x0, y0=y0, x1=x1, y1=y1))
        elif preds.ndim == 2:
            if preds.shape[0] < preds.shape[1] and preds.shape[0] <= 32:
                preds = preds.T
            if preds.shape[1] >= 6:
                for row in preds:
                    cls_scores = row[4:]
                    cls_id = int(np.argmax(cls_scores))
                    conf = float(cls_scores[cls_id])
                    if conf < self.conf_threshold:
                        continue
                    cx, cy, bw, bh = float(row[0]), float(row[1]), float(row[2]), float(row[3])
                    x0 = max(0.0, (cx - bw / 2.0 - pad_x) / scale) * sx
                    y0 = max(0.0, (cy - bh / 2.0 - pad_y) / scale) * sy
                    x1 = min(float(img_w), (cx + bw / 2.0 - pad_x) / scale) * sx
                    y1 = min(float(img_h), (cy + bh / 2.0 - pad_y) / scale) * sy
                    if x1 > x0 + 2 and y1 > y0 + 2:
                        label = DOCLAYOUT_LABELS.get(cls_id, "plain_text")
                        boxes.append(LayoutBox(label=label, score=conf, x0=x0, y0=y0, x1=x1, y1=y1))

        return _nms(boxes, iou_threshold=0.45)


class OnnxFormulaRecognizer:
    """Offline Encoder-Decoder ONNX formula recognizer (Pix2Text-MFR / UniMERNet compatible)."""

    def __init__(self, models_dir: Path | None, max_tokens: int = 512) -> None:
        self.max_tokens = max_tokens
        self.encoder: Any = None
        self.decoder: Any = None
        self.id_to_token: dict[int, str] = {}
        # TrOCR / Pix2Text-MFR defaults (aligned with breezedeus/pix2text-mfr config.json).
        self.decoder_start_id: int = 2
        self.bos_id: int = 1
        self.eos_id: int = 2
        self.pad_id: int = 0
        self.img_size: tuple[int, int] = (384, 384)
        if not models_dir or ort is None or np is None or Image is None:
            return
        formula_dir = models_dir / "formula"
        enc_path = next(
            (p for p in (formula_dir / "encoder" / "encoder_model.onnx", formula_dir / "encoder_model.onnx") if p.is_file()),
            None,
        )
        dec_path = next(
            (p for p in (formula_dir / "decoder" / "decoder_model.onnx", formula_dir / "decoder_model.onnx") if p.is_file()),
            None,
        )
        tok_path = next(
            (p for p in (formula_dir / "decoder" / "tokenizer.json", formula_dir / "tokenizer.json") if p.is_file()),
            None,
        )
        if not (enc_path and dec_path and tok_path):
            return
        try:
            self._load_tokenizer(tok_path)
            self.encoder = _create_cpu_session(enc_path)
            self.decoder = _create_cpu_session(dec_path)
            if self.encoder is not None:
                inp = self.encoder.get_inputs()[0]
                if len(inp.shape) >= 4 and isinstance(inp.shape[2], int) and isinstance(inp.shape[3], int):
                    if inp.shape[2] > 0 and inp.shape[3] > 0:
                        self.img_size = (int(inp.shape[3]), int(inp.shape[2]))
        except Exception:
            self.encoder = None
            self.decoder = None

    def _load_tokenizer(self, tok_path: Path) -> None:
        data = json.loads(tok_path.read_text(encoding="utf-8"))
        vocab: dict[str, int] = {}
        if isinstance(data.get("model"), dict) and isinstance(data["model"].get("vocab"), dict):
            vocab = data["model"]["vocab"]
        elif isinstance(data.get("vocab"), dict):
            vocab = data["vocab"]
        for tok, idx in vocab.items():
            if isinstance(idx, int):
                self.id_to_token[idx] = tok
        for added in data.get("added_tokens", []) or []:
            if isinstance(added, dict) and isinstance(added.get("id"), int) and isinstance(added.get("content"), str):
                self.id_to_token[added["id"]] = added["content"]
        for tid, tok in self.id_to_token.items():
            if tok in ("<s>", "[BOS]", "<bos>"):
                self.bos_id = tid
            elif tok in ("</s>", "[EOS]", "<eos>"):
                self.eos_id = tid
                self.decoder_start_id = tid
            elif tok in ("<pad>", "[PAD]"):
                self.pad_id = tid

    @property
    def available(self) -> bool:
        return self.encoder is not None and self.decoder is not None and bool(self.id_to_token)

    def _preprocess(self, crop: Any) -> Any:
        # DeiTImageProcessor / TrOCRProcessor: direct bicubic resize to (384, 384), rescale 1/255, normalize (0.5, 0.5).
        rgb = crop.convert("RGB")
        target_w, target_h = self.img_size
        resized = rgb.resize((target_w, target_h), Image.Resampling.BICUBIC)
        arr = np.asarray(resized, dtype=np.float32) / 255.0
        arr = (arr - 0.5) / 0.5
        return np.transpose(arr, (2, 0, 1))[None, ...]

    def _decode_tokens(self, token_ids: list[int]) -> str:
        pieces: list[str] = []
        for idx, tid in enumerate(token_ids):
            if idx == 0 and tid == self.decoder_start_id:
                continue
            if tid in (self.bos_id, self.eos_id, self.pad_id):
                continue
            tok = self.id_to_token.get(tid, "")
            if not tok or (tok.startswith("<") and tok.endswith(">")) or (tok.startswith("[") and tok.endswith("]")):
                continue
            pieces.append(tok)
        text = "".join(pieces)
        # Clean BPE/SentencePiece whitespace markers if present.
        text = text.replace("Ġ", " ").replace("▁", " ")
        text = " ".join(text.split()).strip()
        # Tighten TrOCR token spacing into clean idiomatic LaTeX.
        import re
        text = re.sub(r"\s*([_^])\s*", r"\1", text)
        text = re.sub(r"\{\s+", "{", text)
        text = re.sub(r"\s+\}", "}", text)
        text = re.sub(r"\(\s+", "(", text)
        text = re.sub(r"\s+\)", ")", text)
        text = re.sub(r"\[\s+", "[", text)
        text = re.sub(r"\s+\]", "]", text)
        text = re.sub(r"(\\[a-zA-Z]+)\s+\{", r"\1{", text)
        text = re.sub(r"(\d)\s+\.\s+(\d)", r"\1.\2", text)
        return text.strip()

    @staticmethod
    def _is_degenerating(generated: list[int]) -> bool:
        n = len(generated)
        if n >= 12 and len(set(generated[-10:])) == 1:
            return True
        for period in range(2, 9):
            reps = 5 if period <= 3 else 4
            span = period * reps
            if n >= span + 1:
                tail = generated[-span:]
                unit = tail[:period]
                if tail == unit * reps:
                    return True
        return False

    def recognize_checked(self, crop_image: Any, max_tokens: int | None = None) -> tuple[str | None, bool]:
        """Recognize formula crop and return `(latex, is_complete)`.

        Returns `(None, False)` if the decoder enters a repetition loop or truncates
        at `max_tokens` without emitting EOS, so callers can safely fall back to
        a high-DPI cropped formula image instead of emitting broken LaTeX.
        """
        if not self.available or crop_image is None:
            return None, False
        limit = max_tokens if max_tokens is not None else self.max_tokens
        try:
            pixel_values = self._preprocess(crop_image)
            enc_inp = self.encoder.get_inputs()[0].name
            enc_out = self.encoder.run(None, {enc_inp: pixel_values})[0]
            dec_inputs = {inp.name for inp in self.decoder.get_inputs()}
            generated = [self.decoder_start_id]
            ended_cleanly = False
            for _ in range(limit):
                feed: dict[str, Any] = {}
                ids_arr = np.asarray([generated], dtype=np.int64)
                if "input_ids" in dec_inputs:
                    feed["input_ids"] = ids_arr
                elif "decoder_input_ids" in dec_inputs:
                    feed["decoder_input_ids"] = ids_arr
                if "encoder_hidden_states" in dec_inputs:
                    feed["encoder_hidden_states"] = enc_out
                if "encoder_attention_mask" in dec_inputs:
                    feed["encoder_attention_mask"] = np.ones(enc_out.shape[:2], dtype=np.int64)
                logits = self.decoder.run(None, feed)[0]
                next_id = int(np.argmax(logits[0, -1, :]))
                if next_id == self.eos_id:
                    ended_cleanly = True
                    break
                generated.append(next_id)
                if self._is_degenerating(generated):
                    return None, False
            if not ended_cleanly:
                return None, False
            latex = self._decode_tokens(generated)
            return (latex, True) if latex else (None, False)
        except Exception:
            return None, False

    def recognize(self, crop_image: Any) -> str | None:
        latex, ok = self.recognize_checked(crop_image)
        return latex if ok else None
