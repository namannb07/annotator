#!/usr/bin/env python3
import os
import sys
import json
import shutil
import datetime
from pathlib import Path
from dataclasses import dataclass
from typing import List, Dict, Optional, Tuple

import cv2
import numpy as np
from PIL import Image, ImageTk
import tkinter as tk
from tkinter import ttk, messagebox, filedialog, simpledialog

try:
    import tensorrt as trt
    import pycuda.driver as cuda
    import pycuda.autoinit  # noqa: F401 — initializes CUDA context on import
    TRT_AVAILABLE = True
except ImportError:
    TRT_AVAILABLE = False

# ── Constants ─────────────────────────────────────────────────────────────────

WORK_DIR = Path.home() / "Desktop" / "auto_annotate"
IMAGES_DIR = WORK_DIR / "input_images"
DATASETS_DIR = WORK_DIR / "datasets"
MODELS_DIR = WORK_DIR / "models"
NMS_IOU = 0.45
DEFAULT_CONF = 0.25
CANVAS_W = 800
CANVAS_H = 680
HANDLE_SIZE = 8
MIN_ZOOM = 0.1
MAX_ZOOM = 20.0

CLASS_COLORS = [
    "#FF4444",
    "#44DD44",
    "#4488FF",
    "#FFEE00",
    "#FF44FF",
    "#00DDDD",
    "#FF8800",
    "#FF44AA",
    "#AA44FF",
    "#44FFAA",
    "#FF6644",
    "#44AAFF",
    "#FFAA44",
    "#44FF66",
    "#FF4488",
    "#88FF44",
]


def _load_labels_file(labels_path: Path) -> List[str]:
    labels = []
    for line in labels_path.read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        parts = line.split(None, 1)
        labels.append(parts[-1] if len(parts) == 2 else parts[0])
    return labels


class ModelType:
    YOLO11 = "yolo11"
    RFDETR = "rfdetr"


@dataclass
class _TRTBuffer:
    name: str
    host: np.ndarray
    device: object  # cuda.DeviceAllocation
    shape: Tuple
    dtype: np.dtype


# ── Data ─────────────────────────────────────────────────────────────────────


@dataclass
class BoundingBox:
    class_id: int
    cx: float
    cy: float
    w: float
    h: float
    confidence: float
    selected: bool = False
    canvas_x1: float = 0.0
    canvas_y1: float = 0.0
    canvas_x2: float = 0.0
    canvas_y2: float = 0.0


# ── TensorRT Inference ────────────────────────────────────────────────────────


class TRTDetector:
    def __init__(self):
        self.engine_path: Optional[Path] = None
        self.labels: List[str] = []
        self.model_type: Optional[str] = None
        self.net_w: int = 0
        self.net_h: int = 0
        self._engine = None
        self._context = None
        self._stream = None
        self._input_buf: Optional[_TRTBuffer] = None
        self._output_bufs: List[_TRTBuffer] = []

    def load(self, engine_path: Path, labels: List[str]) -> None:
        if not TRT_AVAILABLE:
            raise RuntimeError(
                "tensorrt or pycuda not available.\n"
                "Ensure JetPack TRT system packages are on PYTHONPATH.\n"
                "Typical path: /usr/lib/python3/dist-packages/"
            )
        try:
            self._load_impl(engine_path, labels)
        except Exception as e:
            raise RuntimeError(f"Engine load failed: {e}") from e

    def _load_impl(self, engine_path: Path, labels: List[str]) -> None:
        self.engine_path = engine_path
        self.labels = labels

        trt_logger = trt.Logger(trt.Logger.WARNING)
        runtime = trt.Runtime(trt_logger)
        with open(engine_path, "rb") as f:
            self._engine = runtime.deserialize_cuda_engine(f.read())
        if self._engine is None:
            raise RuntimeError(f"Failed to deserialize engine: {engine_path}")

        # Extract input resolution from input tensor shape (batch, 3, H, W)
        for i in range(self._engine.num_io_tensors):
            name = self._engine.get_tensor_name(i)
            if self._engine.get_tensor_mode(name) == trt.TensorIOMode.INPUT:
                shape = self._engine.get_tensor_shape(name)
                if len(shape) < 4:
                    raise RuntimeError(
                        f"Unexpected input tensor shape {tuple(shape)} — "
                        "expected (batch, channels, H, W)"
                    )
                h, w = int(shape[2]), int(shape[3])
                if h <= 0 or w <= 0:
                    raise RuntimeError(
                        f"Engine has dynamic spatial dimensions (H={h}, W={w}). "
                        "Rebuild the engine with a fixed input shape."
                    )
                self.net_h = h
                self.net_w = w
                break

        self.model_type = self._detect_model_type()
        self._context = self._engine.create_execution_context()
        self._stream = cuda.Stream()
        self._allocate_buffers()

    def _detect_model_type(self) -> str:
        output_names = []
        output_shapes = {}
        for i in range(self._engine.num_io_tensors):
            name = self._engine.get_tensor_name(i)
            if self._engine.get_tensor_mode(name) == trt.TensorIOMode.OUTPUT:
                output_names.append(name)
                output_shapes[name] = tuple(self._engine.get_tensor_shape(name))

        # RF-DETR: exactly two outputs named "dets" and "labels"
        if set(output_names) == {"dets", "labels"}:
            return ModelType.RFDETR

        # YOLO11: single output, shape (1, C, N) or (1, N, C)
        if len(output_names) == 1:
            shape = output_shapes[output_names[0]]
            dims = [int(d) for d in shape if int(d) != 1]
            if len(dims) == 2:
                expected_c = 4 + len(self.labels)
                if dims[0] == expected_c or dims[1] == expected_c:
                    return ModelType.YOLO11

        raise ValueError(
            f"Unrecognized engine output configuration.\n"
            f"Output tensors: {output_names}\n"
            f"Shapes: {output_shapes}\n"
            f"Expected YOLO11 (single output, C={4 + len(self.labels)}) or "
            f"RF-DETR ('dets' + 'labels' outputs)."
        )

    def _allocate_buffers(self) -> None:
        dtype_map = {}
        if TRT_AVAILABLE:
            dtype_map = {
                trt.DataType.FLOAT: np.float32,
                trt.DataType.HALF:  np.float16,
                trt.DataType.INT32: np.int32,
                trt.DataType.INT8:  np.int8,
                trt.DataType.BOOL:  np.bool_,
            }

        self._output_bufs = []
        for i in range(self._engine.num_io_tensors):
            name = self._engine.get_tensor_name(i)
            shape = tuple(int(d) for d in self._engine.get_tensor_shape(name))
            trt_dtype = self._engine.get_tensor_dtype(name)
            np_dtype = dtype_map.get(trt_dtype, np.float32)

            size = int(np.prod(shape))
            host_mem = cuda.pagelocked_empty(size, np_dtype)
            dev_mem = cuda.mem_alloc(host_mem.nbytes)
            self._context.set_tensor_address(name, int(dev_mem))

            buf = _TRTBuffer(name=name, host=host_mem, device=dev_mem,
                             shape=shape, dtype=np_dtype)

            if self._engine.get_tensor_mode(name) == trt.TensorIOMode.INPUT:
                self._input_buf = buf
            else:
                self._output_bufs.append(buf)

    def run(self, image_path: Path, conf_thresh: float) -> List[BoundingBox]:
        img_bgr = cv2.imread(str(image_path))
        if img_bgr is None:
            return []
        orig_h, orig_w = img_bgr.shape[:2]
        tensor, scale, pad_x, pad_y = self._preprocess(img_bgr)

        inp = tensor.astype(self._input_buf.dtype)
        np.copyto(self._input_buf.host, inp.ravel())
        cuda.memcpy_htod_async(self._input_buf.device, self._input_buf.host, self._stream)

        self._context.execute_async_v3(self._stream.handle)

        for buf in self._output_bufs:
            cuda.memcpy_dtoh_async(buf.host, buf.device, self._stream)
        self._stream.synchronize()

        if self.model_type == ModelType.YOLO11:
            raw = self._output_bufs[0].host.reshape(self._output_bufs[0].shape)
            return self._parse_yolo11(raw, orig_w, orig_h, scale, pad_x, pad_y, conf_thresh)
        else:
            dets_buf = next(b for b in self._output_bufs if b.name == "dets")
            lbl_buf = next(b for b in self._output_bufs if b.name == "labels")
            dets = dets_buf.host.reshape(dets_buf.shape).astype(np.float32)
            lbls = lbl_buf.host.reshape(lbl_buf.shape).astype(np.float32)
            return self._parse_rfdetr(dets, lbls, orig_w, orig_h, conf_thresh)

    def _preprocess(self, img_bgr: np.ndarray) -> Tuple[np.ndarray, float, int, int]:
        orig_h, orig_w = img_bgr.shape[:2]
        scale = min(self.net_w / orig_w, self.net_h / orig_h)
        new_w = int(orig_w * scale)
        new_h = int(orig_h * scale)
        resized = cv2.resize(img_bgr, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
        pad_x = (self.net_w - new_w) // 2
        pad_y = (self.net_h - new_h) // 2
        padded = cv2.copyMakeBorder(
            resized,
            pad_y, self.net_h - new_h - pad_y,
            pad_x, self.net_w - new_w - pad_x,
            cv2.BORDER_CONSTANT, value=(114, 114, 114),
        )
        rgb = cv2.cvtColor(padded, cv2.COLOR_BGR2RGB)
        tensor = (rgb.astype(np.float32) / 255.0).transpose(2, 0, 1)[np.newaxis]
        return tensor, scale, pad_x, pad_y

    def _parse_yolo11(
        self,
        raw: np.ndarray,
        orig_w: int,
        orig_h: int,
        scale: float,
        pad_x: int,
        pad_y: int,
        conf_thresh: float,
    ) -> List[BoundingBox]:
        out = raw.squeeze(0).astype(np.float32)  # (C, N) or (N, C)

        num_classes = len(self.labels)
        expected_c = 4 + num_classes
        if out.shape[0] == expected_c:
            preds = out.T   # was (C, N) → (N, C)
        else:
            preds = out     # already (N, C)

        boxes_cxywh = preds[:, :4]
        class_scores = preds[:, 4:]
        scores = class_scores.max(axis=1)
        class_ids = class_scores.argmax(axis=1)

        mask = scores >= conf_thresh
        if not mask.any():
            return []

        boxes_cxywh = boxes_cxywh[mask]
        scores = scores[mask]
        class_ids = class_ids[mask]

        # Unletterbox from network-space pixels back to original image pixels
        cx_img = (boxes_cxywh[:, 0] - pad_x) / scale
        cy_img = (boxes_cxywh[:, 1] - pad_y) / scale
        w_img = boxes_cxywh[:, 2] / scale
        h_img = boxes_cxywh[:, 3] / scale

        x1 = np.clip(cx_img - w_img / 2, 0, orig_w)
        y1 = np.clip(cy_img - h_img / 2, 0, orig_h)
        x2 = np.clip(cx_img + w_img / 2, 0, orig_w)
        y2 = np.clip(cy_img + h_img / 2, 0, orig_h)

        keep = self._nms(np.stack([x1, y1, x2, y2], axis=1), scores)

        results = []
        for i in keep:
            bw = x2[i] - x1[i]
            bh = y2[i] - y1[i]
            if bw < 1 or bh < 1:
                continue
            cid = int(np.clip(int(class_ids[i]), 0, num_classes - 1))
            cx_n = (x1[i] + bw / 2) / orig_w
            cy_n = (y1[i] + bh / 2) / orig_h
            results.append(BoundingBox(cid, float(cx_n), float(cy_n),
                                       float(bw / orig_w), float(bh / orig_h),
                                       float(scores[i])))
        return results

    def _parse_rfdetr(
        self,
        dets_raw: np.ndarray,
        labels_raw: np.ndarray,
        orig_w: int,
        orig_h: int,
        conf_thresh: float,
    ) -> List[BoundingBox]:
        # dets_raw: (N, 4)  — normalized cx, cy, w, h
        # labels_raw: (N, K+1) — raw logits; last col = no-object class
        num_queries = dets_raw.shape[0]
        num_classes = len(self.labels)

        class_logits = labels_raw[:, :num_classes]   # exclude no-object column
        class_ids = class_logits.argmax(axis=1)
        best_logits = class_logits[np.arange(num_queries), class_ids]
        scores = 1.0 / (1.0 + np.exp(-best_logits.astype(np.float64)))  # sigmoid

        mask = scores >= conf_thresh
        if not mask.any():
            return []

        dets_f = dets_raw[mask]
        scores_f = scores[mask].astype(np.float32)
        class_ids_f = class_ids[mask]

        cx = dets_f[:, 0] * orig_w
        cy = dets_f[:, 1] * orig_h
        bw = dets_f[:, 2] * orig_w
        bh = dets_f[:, 3] * orig_h

        x1 = np.clip(cx - bw / 2, 0, orig_w)
        y1 = np.clip(cy - bh / 2, 0, orig_h)
        x2 = np.clip(cx + bw / 2, 0, orig_w)
        y2 = np.clip(cy + bh / 2, 0, orig_h)

        keep = self._nms(np.stack([x1, y1, x2, y2], axis=1), scores_f)

        results = []
        for i in keep:
            w_px = x2[i] - x1[i]
            h_px = y2[i] - y1[i]
            if w_px < 1 or h_px < 1:
                continue
            cid = int(np.clip(int(class_ids_f[i]), 0, num_classes - 1))
            cx_n = (x1[i] + w_px / 2) / orig_w
            cy_n = (y1[i] + h_px / 2) / orig_h
            results.append(BoundingBox(cid, float(cx_n), float(cy_n),
                                       float(w_px / orig_w), float(h_px / orig_h),
                                       float(scores_f[i])))
        return results

    @staticmethod
    def _nms(boxes_xyxy: np.ndarray, scores: np.ndarray,
             iou_thresh: float = NMS_IOU) -> List[int]:
        order = scores.argsort()[::-1]
        x1, y1, x2, y2 = (boxes_xyxy[:, 0], boxes_xyxy[:, 1],
                           boxes_xyxy[:, 2], boxes_xyxy[:, 3])
        areas = (x2 - x1) * (y2 - y1)
        keep = []
        while order.size > 0:
            i = order[0]
            keep.append(i)
            if order.size == 1:
                break
            rest = order[1:]
            ix1 = np.maximum(x1[i], x1[rest])
            iy1 = np.maximum(y1[i], y1[rest])
            ix2 = np.minimum(x2[i], x2[rest])
            iy2 = np.minimum(y2[i], y2[rest])
            inter = np.maximum(0, ix2 - ix1) * np.maximum(0, iy2 - iy1)
            iou = inter / (areas[i] + areas[rest] - inter + 1e-6)
            order = rest[iou <= iou_thresh]
        return keep

    def close(self) -> None:
        try:
            del self._context
            del self._engine
            if self._input_buf is not None:
                self._input_buf.device.free()
            for buf in self._output_bufs:
                buf.device.free()
        except Exception:
            pass


# ── Annotation Store ─────────────────────────────────────────────────────────


class AnnotationStore:
    def __init__(self):
        self._store: Dict[Path, List[BoundingBox]] = {}
        self._dirty: set = set()

    def set_boxes(self, path: Path, boxes: List[BoundingBox]):
        self._store[path] = boxes
        self._dirty.add(path)

    def get_boxes(self, path: Path) -> List[BoundingBox]:
        return self._store.get(path, [])

    def is_annotated(self, path: Path) -> bool:
        return path in self._store

    def is_dirty(self, path: Path) -> bool:
        return path in self._dirty

    def save(self, path: Path):
        boxes = self._store.get(path, [])
        txt_path = path.with_suffix(".txt")
        lines = [f"{b.class_id} {b.cx:.6f} {b.cy:.6f} {b.w:.6f} {b.h:.6f}" for b in boxes]
        txt_path.write_text("\n".join(lines) + ("\n" if lines else ""))
        self._dirty.discard(path)

    def save_all(self) -> int:
        count = 0
        for path in list(self._store.keys()):
            self.save(path)
            count += 1
        return count

    def load_existing(self, path: Path) -> Optional[List[BoundingBox]]:
        txt_path = path.with_suffix(".txt")
        if not txt_path.exists():
            return None
        boxes = []
        for line in txt_path.read_text().splitlines():
            parts = line.strip().split()
            if len(parts) == 5:
                cid = int(parts[0])
                cx, cy, w, h = float(parts[1]), float(parts[2]), float(parts[3]), float(parts[4])
                boxes.append(BoundingBox(cid, cx, cy, w, h, confidence=1.0))
        self._store[path] = boxes
        return boxes

    def export_coco(self, image_paths: List[Path], labels: List[str], output_dir: Path) -> Tuple[int, int]:
        images_out = output_dir / "images"
        images_out.mkdir(parents=True, exist_ok=True)

        categories = [{"id": i, "name": lbl, "supercategory": "object"} for i, lbl in enumerate(labels)]
        coco_images: List[dict] = []
        coco_anns: List[dict] = []
        ann_id = 0

        for img_id, path in enumerate(image_paths):
            if not self.is_annotated(path):
                continue
            try:
                with Image.open(path) as pil:
                    iw, ih = pil.size
            except Exception:
                continue

            dest = images_out / path.name
            if dest.resolve() != path.resolve():
                shutil.copy2(str(path), str(dest))

            coco_images.append({
                "id": img_id,
                "file_name": path.name,
                "width": iw,
                "height": ih,
                "license": 0,
            })

            for box in self.get_boxes(path):
                abs_w = box.w * iw
                abs_h = box.h * ih
                abs_x = box.cx * iw - abs_w / 2
                abs_y = box.cy * ih - abs_h / 2
                coco_anns.append({
                    "id": ann_id,
                    "image_id": img_id,
                    "category_id": box.class_id,
                    "bbox": [abs_x, abs_y, abs_w, abs_h],
                    "area": abs_w * abs_h,
                    "segmentation": [],
                    "iscrowd": 0,
                })
                ann_id += 1

        payload = {
            "info": {
                "description": "Annotations",
                "version": "1.0",
                "year": datetime.datetime.now().year,
                "date_created": datetime.datetime.now().isoformat(),
            },
            "licenses": [{"id": 0, "name": "Unknown", "url": ""}],
            "images": coco_images,
            "annotations": coco_anns,
            "categories": categories,
        }
        (output_dir / "annotations.json").write_text(json.dumps(payload, indent=2))
        return len(coco_images), ann_id

    def export_yolo(self, image_paths: List[Path], labels: List[str], output_dir: Path) -> int:
        images_out = output_dir / "images"
        labels_out = output_dir / "labels"
        images_out.mkdir(parents=True, exist_ok=True)
        labels_out.mkdir(parents=True, exist_ok=True)

        (output_dir / "classes.txt").write_text("\n".join(labels) + "\n")

        names_yaml = "\n".join(f"  {i}: {name}" for i, name in enumerate(labels))
        (output_dir / "data.yaml").write_text(
            f"path: {output_dir.resolve()}\n"
            f"train: images\n"
            f"val: images\n"
            f"\n"
            f"nc: {len(labels)}\n"
            f"names:\n"
            f"{names_yaml}\n"
        )

        count = 0
        for path in image_paths:
            if not self.is_annotated(path):
                continue
            boxes = self.get_boxes(path)
            if not boxes:
                continue
            dest = images_out / path.name
            if dest.resolve() != path.resolve():
                shutil.copy2(str(path), str(dest))
            lines = [f"{b.class_id} {b.cx:.6f} {b.cy:.6f} {b.w:.6f} {b.h:.6f}" for b in boxes]
            (labels_out / (path.stem + ".txt")).write_text("\n".join(lines) + "\n")
            count += 1
        return count


# ── Startup Dialog ────────────────────────────────────────────────────────────


class ModelSelectionDialog(tk.Toplevel):
    def __init__(self, parent: tk.Tk):
        super().__init__(parent)
        self.title("Select Model Engine")
        self.resizable(False, False)
        self.configure(bg="#1e1e1e")
        self.grab_set()

        self.engine_path: Optional[Path] = None
        self.labels_path: Optional[Path] = None
        self.confirmed: bool = False

        self._engine_var = tk.StringVar()
        self._labels_var = tk.StringVar()

        self._build_ui()
        self.protocol("WM_DELETE_WINDOW", self._on_cancel)

        self.update_idletasks()
        pw = parent.winfo_screenwidth()
        ph = parent.winfo_screenheight()
        w = self.winfo_reqwidth()
        h = self.winfo_reqheight()
        self.geometry(f"+{(pw - w) // 2}+{(ph - h) // 2}")

        self.wait_window(self)

    def _build_ui(self):
        pad = {"padx": 12, "pady": 6}

        # Header
        tk.Label(self, text="TensorRT Annotator", bg="#007acc", fg="white",
                 font=("TkDefaultFont", 12, "bold"), pady=10).pack(fill=tk.X)
        tk.Label(self, text="Select an engine file and a labels file to continue.",
                 bg="#1e1e1e", fg="#aaaaaa", font=("TkDefaultFont", 9),
                 pady=6).pack(fill=tk.X, padx=12)

        # Engine row
        eng_frame = tk.LabelFrame(self, text=" Engine File (.engine) ",
                                  bg="#1e1e1e", fg="#aaaaaa",
                                  font=("TkDefaultFont", 8))
        eng_frame.pack(fill=tk.X, **pad)
        eng_row = tk.Frame(eng_frame, bg="#1e1e1e")
        eng_row.pack(fill=tk.X, padx=6, pady=6)
        tk.Entry(eng_row, textvariable=self._engine_var, state="readonly",
                 bg="#2d2d2d", fg="#d4d4d4", readonlybackground="#2d2d2d",
                 width=48, relief=tk.FLAT).pack(side=tk.LEFT, padx=(0, 6))
        tk.Button(eng_row, text="Browse…", command=self._browse_engine,
                  bg="#3c3c3c", fg="#d4d4d4", relief=tk.FLAT,
                  activebackground="#505050", cursor="hand2").pack(side=tk.LEFT)

        # Labels row
        lbl_frame = tk.LabelFrame(self, text=" Labels File (.txt) ",
                                  bg="#1e1e1e", fg="#aaaaaa",
                                  font=("TkDefaultFont", 8))
        lbl_frame.pack(fill=tk.X, **pad)
        lbl_row = tk.Frame(lbl_frame, bg="#1e1e1e")
        lbl_row.pack(fill=tk.X, padx=6, pady=6)
        tk.Entry(lbl_row, textvariable=self._labels_var, state="readonly",
                 bg="#2d2d2d", fg="#d4d4d4", readonlybackground="#2d2d2d",
                 width=48, relief=tk.FLAT).pack(side=tk.LEFT, padx=(0, 6))
        tk.Button(lbl_row, text="Browse…", command=self._browse_labels,
                  bg="#3c3c3c", fg="#d4d4d4", relief=tk.FLAT,
                  activebackground="#505050", cursor="hand2").pack(side=tk.LEFT)

        # Buttons
        btn_row = tk.Frame(self, bg="#1e1e1e")
        btn_row.pack(fill=tk.X, padx=12, pady=(4, 12))
        self._ok_btn = tk.Button(btn_row, text="OK", command=self._on_ok,
                                 bg="#0e639c", fg="white", relief=tk.FLAT,
                                 activebackground="#1177bb", width=10,
                                 cursor="hand2", state=tk.DISABLED)
        self._ok_btn.pack(side=tk.RIGHT, padx=(6, 0))
        tk.Button(btn_row, text="Cancel", command=self._on_cancel,
                  bg="#3c3c3c", fg="#d4d4d4", relief=tk.FLAT,
                  activebackground="#505050", width=10,
                  cursor="hand2").pack(side=tk.RIGHT)

        self._engine_var.trace_add("write", self._update_ok_btn)
        self._labels_var.trace_add("write", self._update_ok_btn)

    def _update_ok_btn(self, *_):
        if self._engine_var.get() and self._labels_var.get():
            self._ok_btn.config(state=tk.NORMAL)
        else:
            self._ok_btn.config(state=tk.DISABLED)

    def _browse_engine(self):
        path = filedialog.askopenfilename(
            parent=self,
            title="Select TensorRT Engine",
            initialdir=MODELS_DIR if MODELS_DIR.exists() else Path.home(),
            filetypes=[("TRT Engine", "*.engine"), ("All files", "*.*")],
        )
        if path:
            self._engine_var.set(path)

    def _browse_labels(self):
        path = filedialog.askopenfilename(
            parent=self,
            title="Select Labels File",
            filetypes=[("Text files", "*.txt"), ("All files", "*.*")],
        )
        if path:
            self._labels_var.set(path)

    def _on_ok(self):
        ep = Path(self._engine_var.get())
        lp = Path(self._labels_var.get())
        if not ep.exists():
            messagebox.showerror("Error", f"Engine file not found:\n{ep}", parent=self)
            return
        if not lp.exists():
            messagebox.showerror("Error", f"Labels file not found:\n{lp}", parent=self)
            return
        self.engine_path = ep
        self.labels_path = lp
        self.confirmed = True
        self.destroy()

    def _on_cancel(self):
        self.confirmed = False
        self.destroy()


# ── GUI ───────────────────────────────────────────────────────────────────────


class AnnotatorApp(tk.Tk):
    def __init__(self, detector: TRTDetector, store: AnnotationStore,
                 image_paths: List[Path], labels: List[str]):
        super().__init__()
        self.detector = detector
        self.store = store
        self.image_paths = image_paths
        self.labels = labels

        self.current_path: Optional[Path] = None
        self.current_boxes: List[BoundingBox] = []
        self._photo_ref = None
        self._pil_image: Optional[Image.Image] = None
        self.display_scale = 1.0
        self.display_offset_x = 0.0
        self.display_offset_y = 0.0
        self.current_img_w = 1
        self.current_img_h = 1

        # Tool state
        self._tool_mode: str = "select"
        self._tool_mode_var = tk.StringVar(value="SELECT")
        self._draw_class_var = tk.IntVar(value=0)

        # Zoom / pan
        self._zoom: float = 1.0
        self._pan_x: float = 0.0
        self._pan_y: float = 0.0

        # Draw drag state
        self._draw_start: Optional[Tuple[float, float]] = None
        self._draw_preview_id = None

        # Select / move / resize drag state
        self._drag_mode: Optional[str] = None
        self._drag_start_canvas: Optional[Tuple[float, float]] = None
        self._drag_start_norm: Optional[Tuple[float, float, float, float]] = None
        self._resize_handle: Optional[str] = None

        # Pan via middle-click or space
        self._pan_drag_start: Optional[Tuple[float, float]] = None
        self._pan_drag_pan_origin: Optional[Tuple[float, float]] = None
        self._space_held: bool = False

        # Undo history (per image path, list of box snapshots)
        self._undo_history: Dict[Path, List] = {}

        self.conf_var = tk.DoubleVar(value=DEFAULT_CONF)
        self.status_var = tk.StringVar(value="Ready.")
        self.box_count_var = tk.StringVar(value="0 boxes")
        self.class_enabled_vars: List[tk.BooleanVar] = [tk.BooleanVar(value=True) for _ in self.labels]
        self.class_conf_vars: List[tk.DoubleVar] = [tk.DoubleVar(value=DEFAULT_CONF) for _ in self.labels]

        model_tag = detector.model_type.upper() if detector.model_type else "?"
        res_tag = f"{detector.net_w}×{detector.net_h}"
        self.title(f"Annotator — {model_tag} {res_tag} — {len(labels)} classes")
        self.geometry("1400x860")
        self.resizable(True, True)
        self.configure(bg="#1e1e1e")

        self._build_layout()
        self._populate_file_list()

        self.bind("<Delete>",   self._on_delete)
        self.bind("<BackSpace>", self._on_delete)
        self.bind("<Control-z>", self._on_undo)
        self.bind("s", lambda e: self._set_tool("select"))
        self.bind("S", lambda e: self._set_tool("select"))
        self.bind("d", lambda e: self._set_tool("draw"))
        self.bind("D", lambda e: self._set_tool("draw"))
        self.bind("<Left>",  lambda e: self._nudge(-1, 0) if self._get_selected_box() else self._navigate_image(-1))
        self.bind("<Right>", lambda e: self._nudge(1, 0) if self._get_selected_box() else self._navigate_image(1))
        self.bind("<Up>",    lambda e: self._nudge(0, -1))
        self.bind("<Down>",  lambda e: self._nudge(0, 1))
        self.bind("0", self._on_zoom_reset)
        self.bind("<plus>",  self._on_zoom_in_kbd)
        self.bind("<equal>", self._on_zoom_in_kbd)
        self.bind("<minus>", self._on_zoom_out_kbd)
        self.bind("<KeyPress-space>",   self._on_space_down)
        self.bind("<KeyRelease-space>", self._on_space_up)

        _reserved_keys = {'s', 'd', '0', '+', '=', '-', ' '}
        _registered_class_keys: set = set()
        for _i, _label in enumerate(self.labels):
            if not _label:
                continue
            _key = _label[0].lower()
            if _key.isalpha() and _key not in _reserved_keys and _key not in _registered_class_keys:
                self.bind(_key, lambda e, i=_i: self._select_draw_class(i))
                _registered_class_keys.add(_key)

        if self.labels:
            self._select_draw_class(0)

        if self.image_paths:
            self.file_listbox.selection_set(0)
            self._on_file_select(None)

    # ── Layout builders ───────────────────────────────────────────────────────

    def _build_layout(self):
        style = ttk.Style(self)
        style.theme_use("clam")
        style.configure(".", background="#1e1e1e", foreground="#d4d4d4", fieldbackground="#2d2d2d")
        style.configure("TButton", background="#3c3c3c", foreground="#d4d4d4", borderwidth=1, padding=4)
        style.map("TButton", background=[("active", "#505050")])
        style.configure("TScale", background="#1e1e1e", troughcolor="#3c3c3c")
        style.configure("TCheckbutton", background="#1e1e1e", foreground="#d4d4d4")
        style.configure("TLabelframe", background="#1e1e1e", foreground="#d4d4d4", bordercolor="#555")
        style.configure("TLabelframe.Label", background="#1e1e1e", foreground="#aaaaaa")
        style.configure("TCombobox", fieldbackground="#2d2d2d", foreground="#d4d4d4", background="#3c3c3c")

        # Status bar
        status_bar = tk.Frame(self, bg="#007acc", height=24)
        status_bar.pack(side=tk.TOP, fill=tk.X)
        status_bar.pack_propagate(False)
        tk.Label(status_bar, textvariable=self.status_var, bg="#007acc", fg="white",
                 anchor="w", padx=8, font=("TkDefaultFont", 9)).pack(fill=tk.BOTH)

        # Bottom toolbar
        bottom = tk.Frame(self, bg="#252526", height=60)
        bottom.pack(side=tk.BOTTOM, fill=tk.X)
        bottom.pack_propagate(False)

        tk.Label(bottom, text="Tool:", bg="#252526", fg="#888",
                 font=("TkDefaultFont", 9)).pack(side=tk.LEFT, padx=(8, 2), pady=8)
        tk.Label(bottom, textvariable=self._tool_mode_var, bg="#252526", fg="#4fc1ff",
                 font=("TkDefaultFont", 9, "bold"), width=6).pack(side=tk.LEFT, padx=(0, 4), pady=8)
        ttk.Button(bottom, text="Select [S]",
                   command=lambda: self._set_tool("select")).pack(side=tk.LEFT, padx=2, pady=8)
        ttk.Button(bottom, text="Draw [D]",
                   command=lambda: self._set_tool("draw")).pack(side=tk.LEFT, padx=2, pady=8)

        tk.Label(bottom, text="Class:", bg="#252526", fg="#888",
                 font=("TkDefaultFont", 9)).pack(side=tk.LEFT, padx=(6, 2), pady=8)
        _class_btn_canvas = tk.Canvas(bottom, bg="#252526", highlightthickness=0, height=36)
        _class_btn_canvas.pack(side=tk.LEFT, fill=tk.X, expand=True, pady=6, padx=(0, 6))
        _class_btn_inner = tk.Frame(_class_btn_canvas, bg="#252526")
        _class_btn_canvas.create_window((0, 0), window=_class_btn_inner, anchor="nw")
        self._draw_class_buttons: List[tk.Button] = []
        for _i, _label in enumerate(self.labels):
            _color = CLASS_COLORS[_i % len(CLASS_COLORS)]
            _btn = tk.Button(
                _class_btn_inner, text=f"■ {_label}",
                bg="#2d2d2d", fg=_color,
                activebackground="#3a3a3a", activeforeground=_color,
                font=("TkDefaultFont", 8), padx=6, pady=2,
                borderwidth=1, relief="flat",
                command=lambda i=_i: self._select_draw_class(i),
            )
            _btn.pack(side=tk.LEFT, padx=2)
            self._draw_class_buttons.append(_btn)
        _class_btn_inner.update_idletasks()
        _class_btn_canvas.config(scrollregion=_class_btn_canvas.bbox("all"))
        _class_btn_canvas.bind("<Button-4>", lambda e: _class_btn_canvas.xview_scroll(-1, "units"))
        _class_btn_canvas.bind("<Button-5>", lambda e: _class_btn_canvas.xview_scroll(1, "units"))
        _class_btn_canvas.bind("<MouseWheel>", lambda e: _class_btn_canvas.xview_scroll(-1 if e.delta > 0 else 1, "units"))

        tk.Frame(bottom, bg="#555", width=1).pack(side=tk.LEFT, fill=tk.Y, pady=10)

        ttk.Button(bottom, text="Annotate All",  command=self._on_annotate_all).pack(side=tk.LEFT, padx=6, pady=8)
        ttk.Button(bottom, text="Save Current",  command=self._on_save_current).pack(side=tk.LEFT, padx=4, pady=8)
        ttk.Button(bottom, text="Export YOLO",   command=self._on_export_all).pack(side=tk.LEFT, padx=4, pady=8)
        ttk.Button(bottom, text="Export COCO",   command=self._on_export_coco).pack(side=tk.LEFT, padx=4, pady=8)

        tk.Label(bottom, textvariable=self.box_count_var, bg="#252526", fg="#888",
                 font=("TkDefaultFont", 9)).pack(side=tk.RIGHT, padx=12)

        # Main area
        main = tk.Frame(self, bg="#1e1e1e")
        main.pack(fill=tk.BOTH, expand=True)

        self._build_left(main)
        self._build_right(main)
        self._build_center(main)

    def _build_left(self, parent):
        left = tk.Frame(parent, bg="#252526", width=210)
        left.pack(side=tk.LEFT, fill=tk.Y)
        left.pack_propagate(False)

        tk.Label(left, text="IMAGES", bg="#252526", fg="#aaaaaa",
                 font=("TkDefaultFont", 8), pady=6).pack(fill=tk.X, padx=8)

        list_frame = tk.Frame(left, bg="#252526")
        list_frame.pack(fill=tk.BOTH, expand=True, padx=4, pady=4)

        scrollbar = tk.Scrollbar(list_frame, bg="#3c3c3c")
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)

        self.file_listbox = tk.Listbox(
            list_frame,
            yscrollcommand=scrollbar.set,
            selectmode=tk.SINGLE,
            bg="#1e1e1e",
            fg="#d4d4d4",
            selectbackground="#094771",
            selectforeground="white",
            activestyle="none",
            font=("TkFixedFont", 8),
            borderwidth=0,
            highlightthickness=0,
        )
        self.file_listbox.pack(fill=tk.BOTH, expand=True)
        scrollbar.config(command=self.file_listbox.yview)
        self.file_listbox.bind("<<ListboxSelect>>", self._on_file_select)

    def _build_center(self, parent):
        center = tk.Frame(parent, bg="#1e1e1e")
        center.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        self.canvas = tk.Canvas(
            center,
            bg="#2d2d2d",
            width=CANVAS_W,
            height=CANVAS_H,
            highlightthickness=0,
            cursor="arrow",
        )
        self.canvas.pack(fill=tk.BOTH, expand=True)

        self.canvas.bind("<Button-1>",        self._on_canvas_click)
        self.canvas.bind("<B1-Motion>",       self._on_canvas_motion)
        self.canvas.bind("<ButtonRelease-1>", self._on_canvas_release)
        self.canvas.bind("<Button-2>",        self._on_pan_start)
        self.canvas.bind("<B2-Motion>",       self._on_pan_motion)
        self.canvas.bind("<ButtonRelease-2>", self._on_pan_end)
        self.canvas.bind("<Button-4>",        self._on_zoom_in)
        self.canvas.bind("<Button-5>",        self._on_zoom_out)
        self.canvas.bind("<MouseWheel>",      self._on_mousewheel)

    def _build_right(self, parent):
        right = tk.Frame(parent, bg="#252526", width=270)
        right.pack(side=tk.RIGHT, fill=tk.Y)
        right.pack_propagate(False)

        # Detection settings
        det_frame = ttk.LabelFrame(right, text="Detection", padding=8)
        det_frame.pack(fill=tk.X, padx=8, pady=(8, 4))

        tk.Label(det_frame, text="Default Threshold (Apply to All)", bg="#1e1e1e", fg="#aaaaaa",
                 font=("TkDefaultFont", 8)).pack(anchor="w")
        self.conf_label = tk.Label(det_frame, text=f"{DEFAULT_CONF:.2f}", bg="#1e1e1e",
                                   fg="#4fc1ff", font=("TkDefaultFont", 10, "bold"))
        self.conf_label.pack(anchor="w")
        conf_slider = ttk.Scale(det_frame, from_=0.05, to=0.95, orient=tk.HORIZONTAL,
                                variable=self.conf_var, command=self._on_conf_move)
        conf_slider.pack(fill=tk.X, pady=4)
        det_btn_row = tk.Frame(det_frame, bg="#1e1e1e")
        det_btn_row.pack(fill=tk.X, pady=(0, 2))
        ttk.Button(det_btn_row, text="Apply to All",
                   command=self._on_apply_global_conf).pack(side=tk.LEFT, padx=(0, 4))
        ttk.Button(det_btn_row, text="Re-run Inference",
                   command=self._on_rerun).pack(side=tk.LEFT)

        # View / zoom
        view_frame = ttk.LabelFrame(right, text="View", padding=8)
        view_frame.pack(fill=tk.X, padx=8, pady=4)
        zoom_row = tk.Frame(view_frame, bg="#1e1e1e")
        zoom_row.pack(fill=tk.X)
        ttk.Button(zoom_row, text="−", width=3,
                   command=lambda: self._zoom_at(
                       (self.canvas.winfo_width() or CANVAS_W) / 2,
                       (self.canvas.winfo_height() or CANVAS_H) / 2, 1 / 1.2)
                   ).pack(side=tk.LEFT)
        ttk.Button(zoom_row, text="Fit [0]", command=self._on_zoom_reset).pack(side=tk.LEFT, padx=4)
        ttk.Button(zoom_row, text="+", width=3,
                   command=lambda: self._zoom_at(
                       (self.canvas.winfo_width() or CANVAS_W) / 2,
                       (self.canvas.winfo_height() or CANVAS_H) / 2, 1.2)
                   ).pack(side=tk.LEFT)
        self._zoom_label = tk.Label(view_frame, text="100%", bg="#1e1e1e", fg="#888",
                                    font=("TkDefaultFont", 8))
        self._zoom_label.pack(anchor="w", pady=(4, 0))

        # Class filter — controls display AND annotation storage
        filter_frame = ttk.LabelFrame(right, text="Class Filter", padding=8)
        filter_frame.pack(fill=tk.X, padx=8, pady=4)

        # All On / All Off row
        sel_row = tk.Frame(filter_frame, bg="#1e1e1e")
        sel_row.pack(fill=tk.X, pady=(0, 4))
        ttk.Button(sel_row, text="All On",
                   command=self._on_class_select_all).pack(side=tk.LEFT, padx=(0, 4))
        ttk.Button(sel_row, text="All Off",
                   command=self._on_class_deselect_all).pack(side=tk.LEFT)

        # Column header
        hdr = tk.Frame(filter_frame, bg="#1e1e1e")
        hdr.pack(fill=tk.X)
        tk.Label(hdr, text="Class", bg="#1e1e1e", fg="#888",
                 font=("TkDefaultFont", 7), anchor="w").pack(side=tk.LEFT, expand=True, fill=tk.X)
        tk.Label(hdr, text="Conf", bg="#1e1e1e", fg="#888",
                 font=("TkDefaultFont", 7), width=5).pack(side=tk.RIGHT)

        # Scrollable class rows
        filter_canvas = tk.Canvas(filter_frame, bg="#1e1e1e", highlightthickness=0,
                                  height=min(200, len(self.labels) * 26 + 4))
        filter_scroll = tk.Scrollbar(filter_frame, orient=tk.VERTICAL,
                                     command=filter_canvas.yview)
        filter_canvas.configure(yscrollcommand=filter_scroll.set)
        if len(self.labels) > 7:
            filter_scroll.pack(side=tk.RIGHT, fill=tk.Y)
        filter_canvas.pack(fill=tk.X)

        inner = tk.Frame(filter_canvas, bg="#1e1e1e")
        filter_canvas.create_window((0, 0), window=inner, anchor="nw")

        for i, label in enumerate(self.labels):
            color = CLASS_COLORS[i % len(CLASS_COLORS)]
            row = tk.Frame(inner, bg="#1e1e1e")
            row.pack(fill=tk.X, pady=1)
            tk.Label(row, text="■", fg=color, bg="#1e1e1e",
                     font=("TkDefaultFont", 10)).pack(side=tk.LEFT)
            ttk.Checkbutton(row, text=label, variable=self.class_enabled_vars[i],
                            command=self._on_class_filter_change).pack(side=tk.LEFT, expand=True, fill=tk.X)
            sp = ttk.Spinbox(row, from_=0.01, to=0.99, increment=0.05,
                             textvariable=self.class_conf_vars[i],
                             width=5, format="%.2f")
            sp.pack(side=tk.RIGHT)
            sp.bind("<Return>",   lambda e, idx=i: self._on_class_conf_change(idx))
            sp.bind("<FocusOut>", lambda e, idx=i: self._on_class_conf_change(idx))

        inner.update_idletasks()
        filter_canvas.config(scrollregion=filter_canvas.bbox("all"))

        # Selected box controls
        sel_frame = ttk.LabelFrame(right, text="Selected Box", padding=8)
        sel_frame.pack(fill=tk.X, padx=8, pady=4)

        tk.Label(sel_frame, text="Change Class:", bg="#1e1e1e", fg="#aaaaaa",
                 font=("TkDefaultFont", 8)).pack(anchor="w")
        _box_class_h = min(120, len(self.labels) * 26 + 4)
        _box_cls_canvas = tk.Canvas(sel_frame, bg="#1e1e1e", highlightthickness=0, height=_box_class_h)
        _box_cls_scroll = tk.Scrollbar(sel_frame, orient=tk.VERTICAL, command=_box_cls_canvas.yview)
        _box_cls_canvas.configure(yscrollcommand=_box_cls_scroll.set)
        if len(self.labels) > 4:
            _box_cls_scroll.pack(side=tk.RIGHT, fill=tk.Y)
        _box_cls_canvas.pack(fill=tk.X, pady=(2, 4))
        _box_cls_inner = tk.Frame(_box_cls_canvas, bg="#1e1e1e")
        _box_cls_canvas.create_window((0, 0), window=_box_cls_inner, anchor="nw")
        self._box_class_buttons: List[tk.Button] = []
        for _i, _label in enumerate(self.labels):
            _color = CLASS_COLORS[_i % len(CLASS_COLORS)]
            _row = tk.Frame(_box_cls_inner, bg="#1e1e1e")
            _row.pack(fill=tk.X, pady=1)
            tk.Label(_row, text="■", fg=_color, bg="#1e1e1e",
                     font=("TkDefaultFont", 9)).pack(side=tk.LEFT)
            _btn = tk.Button(
                _row, text=_label, bg="#2d2d2d", fg="#d4d4d4",
                activebackground="#3a3a3a", activeforeground="white",
                font=("TkDefaultFont", 8), padx=4, pady=1,
                borderwidth=0, relief="flat", anchor="w",
                command=lambda i=_i: self._on_box_class_select(i),
            )
            _btn.pack(side=tk.LEFT, fill=tk.X, expand=True)
            self._box_class_buttons.append(_btn)
        _box_cls_inner.update_idletasks()
        _box_cls_canvas.config(scrollregion=_box_cls_canvas.bbox("all"))
        ttk.Button(sel_frame, text="Delete Selected  [Del]",
                   command=lambda: self._on_delete(None)).pack(fill=tk.X)

        # Keyboard shortcuts reference
        kb_frame = ttk.LabelFrame(right, text="Shortcuts", padding=8)
        kb_frame.pack(fill=tk.X, padx=8, pady=4)
        for key, desc in [
            ("S", "Select tool"),
            ("D", "Draw tool"),
            ("Del", "Delete selected"),
            ("Ctrl+Z", "Undo"),
            ("↑/↓/←/→", "Nudge box 1px"),
            ("←/→ (no sel)", "Prev/Next image"),
            ("1st letter", "Select class"),
            ("Scroll", "Zoom to cursor"),
            ("Mid-drag", "Pan"),
            ("Space+drag", "Pan"),
            ("0", "Reset zoom/pan"),
            ("+/-", "Zoom in/out"),
        ]:
            row = tk.Frame(kb_frame, bg="#1e1e1e")
            row.pack(fill=tk.X, pady=1)
            tk.Label(row, text=key, bg="#1e1e1e", fg="#4fc1ff",
                     font=("TkFixedFont", 8), width=10, anchor="w").pack(side=tk.LEFT)
            tk.Label(row, text=desc, bg="#1e1e1e", fg="#888",
                     font=("TkDefaultFont", 8)).pack(side=tk.LEFT)

    # ── File list ─────────────────────────────────────────────────────────────

    def _populate_file_list(self):
        self.file_listbox.delete(0, tk.END)
        for p in self.image_paths:
            name = p.name
            display = name[:28] + ".." if len(name) > 30 else name
            self.file_listbox.insert(tk.END, display)
        self._update_file_list_colors()

    def _update_file_list_colors(self):
        for i, p in enumerate(self.image_paths):
            if p == self.current_path:
                self.file_listbox.itemconfig(i, bg="#2d1a00", fg="#ffaa44")
            elif self.store.is_annotated(p):
                self.file_listbox.itemconfig(i, bg="#1a3a1a", fg="#6db96d")
            else:
                self.file_listbox.itemconfig(i, bg="#1e1e1e", fg="#d4d4d4")

    # ── Canvas helpers ────────────────────────────────────────────────────────

    def _compute_display_transform(self, img_w: int, img_h: int):
        cw = self.canvas.winfo_width() or CANVAS_W
        ch = self.canvas.winfo_height() or CANVAS_H
        fit_scale = min(cw / img_w, ch / img_h)
        effective_scale = fit_scale * self._zoom
        ox = (cw - img_w * effective_scale) / 2 + self._pan_x
        oy = (ch - img_h * effective_scale) / 2 + self._pan_y
        dw = max(1, int(img_w * effective_scale))
        dh = max(1, int(img_h * effective_scale))
        self.display_scale = effective_scale
        self.display_offset_x = ox
        self.display_offset_y = oy
        self.current_img_w = img_w
        self.current_img_h = img_h
        return effective_scale, ox, oy, dw, dh

    def _norm_to_canvas(self, cx, cy, w, h) -> Tuple[float, float, float, float]:
        img_cx = cx * self.current_img_w
        img_cy = cy * self.current_img_h
        img_w = w * self.current_img_w
        img_h = h * self.current_img_h
        ccx = img_cx * self.display_scale + self.display_offset_x
        ccy = img_cy * self.display_scale + self.display_offset_y
        hw = img_w * self.display_scale / 2
        hh = img_h * self.display_scale / 2
        return ccx - hw, ccy - hh, ccx + hw, ccy + hh

    def _canvas_to_norm(self, cx: float, cy: float) -> Optional[Tuple[float, float]]:
        img_x = (cx - self.display_offset_x) / self.display_scale
        img_y = (cy - self.display_offset_y) / self.display_scale
        if img_x < 0 or img_y < 0 or img_x > self.current_img_w or img_y > self.current_img_h:
            return None
        return img_x / self.current_img_w, img_y / self.current_img_h

    def _canvas_to_img_clamped(self, cx: float, cy: float) -> Tuple[float, float]:
        img_x = (cx - self.display_offset_x) / self.display_scale
        img_y = (cy - self.display_offset_y) / self.display_scale
        img_x = max(0.0, min(float(self.current_img_w), img_x))
        img_y = max(0.0, min(float(self.current_img_h), img_y))
        return img_x / self.current_img_w, img_y / self.current_img_h

    def _get_selected_box(self) -> Optional[BoundingBox]:
        return next((b for b in self.current_boxes if b.selected), None)

    def _redraw_canvas(self):
        self.canvas.delete("all")
        if self._pil_image is None:
            return

        scale, ox, oy, dw, dh = self._compute_display_transform(
            self._pil_image.width, self._pil_image.height
        )
        resized = self._pil_image.resize((dw, dh), Image.BILINEAR)
        self._photo_ref = ImageTk.PhotoImage(resized)
        self.canvas.create_image(ox, oy, anchor=tk.NW, image=self._photo_ref)

        visible = 0
        for box in self.current_boxes:
            if box.class_id >= len(self.class_enabled_vars):
                continue
            if not self.class_enabled_vars[box.class_id].get():
                continue
            visible += 1
            x1, y1, x2, y2 = self._norm_to_canvas(box.cx, box.cy, box.w, box.h)
            box.canvas_x1, box.canvas_y1 = x1, y1
            box.canvas_x2, box.canvas_y2 = x2, y2
            color = CLASS_COLORS[box.class_id % len(CLASS_COLORS)]
            lw = 3 if box.selected else 2
            self.canvas.create_rectangle(x1, y1, x2, y2, outline=color, width=lw)
            label_name = self.labels[box.class_id] if box.class_id < len(self.labels) else str(box.class_id)
            label_text = f"{label_name} {box.confidence:.2f}"
            lbl_w = len(label_text) * 6 + 6
            lbl_h = 14
            self.canvas.create_rectangle(x1, y1 - lbl_h, x1 + lbl_w, y1, fill=color, outline="")
            self.canvas.create_text(x1 + 3, y1 - 2, text=label_text, anchor=tk.SW,
                                    fill="black", font=("TkDefaultFont", 8))
            if box.selected:
                self._draw_handles(x1, y1, x2, y2)

        self.box_count_var.set(f"{visible} box{'es' if visible != 1 else ''}")
        self._zoom_label.config(text=f"{int(self._zoom * 100)}%")

    def _draw_handles(self, x1: float, y1: float, x2: float, y2: float):
        half = HANDLE_SIZE // 2
        mx, my = (x1 + x2) / 2, (y1 + y2) / 2
        for hx, hy in [(x1, y1), (mx, y1), (x2, y1),
                       (x1, my),            (x2, my),
                       (x1, y2), (mx, y2), (x2, y2)]:
            self.canvas.create_rectangle(
                hx - half, hy - half, hx + half, hy + half,
                fill="#ffffff", outline="#000000", width=1,
            )

    def _hit_test_handles(self, box: BoundingBox, cx: float, cy: float) -> Optional[str]:
        half = HANDLE_SIZE // 2
        x1, y1, x2, y2 = box.canvas_x1, box.canvas_y1, box.canvas_x2, box.canvas_y2
        mx, my = (x1 + x2) / 2, (y1 + y2) / 2
        positions = {
            "nw": (x1, y1), "n": (mx, y1), "ne": (x2, y1),
            "w":  (x1, my),                "e":  (x2, my),
            "sw": (x1, y2), "s": (mx, y2), "se": (x2, y2),
        }
        for name, (hx, hy) in positions.items():
            if (hx - half) <= cx <= (hx + half) and (hy - half) <= cy <= (hy + half):
                return name
        return None

    def _apply_resize(self, box: BoundingBox, cx: float, cy: float):
        orig_cx, orig_cy, orig_w, orig_h = self._drag_start_norm
        img_cx = orig_cx * self.current_img_w
        img_cy = orig_cy * self.current_img_h
        img_w  = orig_w  * self.current_img_w
        img_h  = orig_h  * self.current_img_h
        ccx = img_cx * self.display_scale + self.display_offset_x
        ccy = img_cy * self.display_scale + self.display_offset_y
        hw = img_w * self.display_scale / 2
        hh = img_h * self.display_scale / 2
        ox1, oy1, ox2, oy2 = ccx - hw, ccy - hh, ccx + hw, ccy + hh

        fx1, fy1, fx2, fy2 = ox1, oy1, ox2, oy2
        handle = self._resize_handle
        if "n" in handle: fy1 = cy
        if "s" in handle: fy2 = cy
        if "w" in handle: fx1 = cx
        if "e" in handle: fx2 = cx

        fx1, fx2 = min(fx1, fx2), max(fx1, fx2)
        fy1, fy2 = min(fy1, fy2), max(fy1, fy2)
        if fx2 - fx1 < 3: fx2 = fx1 + 3
        if fy2 - fy1 < 3: fy2 = fy1 + 3

        ix1 = max(0.0, min(float(self.current_img_w),
                           (fx1 - self.display_offset_x) / self.display_scale))
        iy1 = max(0.0, min(float(self.current_img_h),
                           (fy1 - self.display_offset_y) / self.display_scale))
        ix2 = max(0.0, min(float(self.current_img_w),
                           (fx2 - self.display_offset_x) / self.display_scale))
        iy2 = max(0.0, min(float(self.current_img_h),
                           (fy2 - self.display_offset_y) / self.display_scale))

        box.cx = ((ix1 + ix2) / 2) / self.current_img_w
        box.cy = ((iy1 + iy2) / 2) / self.current_img_h
        box.w  = (ix2 - ix1) / self.current_img_w
        box.h  = (iy2 - iy1) / self.current_img_h

    # ── Zoom / pan ────────────────────────────────────────────────────────────

    def _zoom_at(self, canvas_x: float, canvas_y: float, factor: float):
        if self._pil_image is None:
            return
        new_zoom = max(MIN_ZOOM, min(MAX_ZOOM, self._zoom * factor))
        cw = self.canvas.winfo_width() or CANVAS_W
        ch = self.canvas.winfo_height() or CANVAS_H
        img_w, img_h = self._pil_image.width, self._pil_image.height
        fit = min(cw / img_w, ch / img_h)
        old_eff = fit * self._zoom
        img_x = (canvas_x - (cw - img_w * old_eff) / 2 - self._pan_x) / old_eff
        img_y = (canvas_y - (ch - img_h * old_eff) / 2 - self._pan_y) / old_eff
        new_eff = fit * new_zoom
        self._pan_x = canvas_x - img_x * new_eff - (cw - img_w * new_eff) / 2
        self._pan_y = canvas_y - img_y * new_eff - (ch - img_h * new_eff) / 2
        self._zoom = new_zoom
        self._redraw_canvas()

    def _on_zoom_in(self, event):
        self._zoom_at(event.x, event.y, 1.15)

    def _on_zoom_out(self, event):
        self._zoom_at(event.x, event.y, 1 / 1.15)

    def _on_mousewheel(self, event):
        factor = 1.15 if event.delta > 0 else 1 / 1.15
        self._zoom_at(event.x, event.y, factor)

    def _on_zoom_reset(self, event=None):
        self._zoom = 1.0
        self._pan_x = 0.0
        self._pan_y = 0.0
        self._redraw_canvas()

    def _on_zoom_in_kbd(self, event=None):
        cw = self.canvas.winfo_width() or CANVAS_W
        ch = self.canvas.winfo_height() or CANVAS_H
        self._zoom_at(cw / 2, ch / 2, 1.2)

    def _on_zoom_out_kbd(self, event=None):
        cw = self.canvas.winfo_width() or CANVAS_W
        ch = self.canvas.winfo_height() or CANVAS_H
        self._zoom_at(cw / 2, ch / 2, 1 / 1.2)

    def _on_pan_start(self, event):
        self._pan_drag_start = (float(event.x), float(event.y))
        self._pan_drag_pan_origin = (self._pan_x, self._pan_y)
        self.canvas.config(cursor="fleur")

    def _on_pan_motion(self, event):
        if not self._pan_drag_start:
            return
        dx = event.x - self._pan_drag_start[0]
        dy = event.y - self._pan_drag_start[1]
        self._pan_x = self._pan_drag_pan_origin[0] + dx
        self._pan_y = self._pan_drag_pan_origin[1] + dy
        self._redraw_canvas()

    def _on_pan_end(self, event):
        self._pan_drag_start = None
        self._pan_drag_pan_origin = None
        self.canvas.config(cursor="crosshair" if self._tool_mode == "draw" else "arrow")

    def _on_space_down(self, event):
        if isinstance(self.focus_get(), (ttk.Combobox, tk.Entry)):
            return
        self._space_held = True
        self.canvas.config(cursor="fleur")

    def _on_space_up(self, event):
        self._space_held = False
        self._pan_drag_start = None
        self._pan_drag_pan_origin = None
        self.canvas.config(cursor="crosshair" if self._tool_mode == "draw" else "arrow")

    # ── Tool mode ─────────────────────────────────────────────────────────────

    def _set_tool(self, mode: str):
        self._tool_mode = mode
        self._tool_mode_var.set(mode.upper())
        self.canvas.config(cursor="crosshair" if mode == "draw" else "arrow")
        if mode == "draw":
            for b in self.current_boxes:
                b.selected = False
            self._redraw_canvas()

    # ── Undo ──────────────────────────────────────────────────────────────────

    def _push_undo(self):
        if not self.current_path:
            return
        hist = self._undo_history.setdefault(self.current_path, [])
        hist.append([
            BoundingBox(b.class_id, b.cx, b.cy, b.w, b.h, b.confidence)
            for b in self.current_boxes
        ])
        if len(hist) > 20:
            hist.pop(0)

    def _on_undo(self, event=None):
        if not self.current_path:
            return
        hist = self._undo_history.get(self.current_path, [])
        if not hist:
            self._update_status("Nothing to undo.")
            return
        self.current_boxes = hist.pop()
        self.store.set_boxes(self.current_path, self.current_boxes)
        self._redraw_canvas()
        self._update_status(f"Undo — {len(self.current_boxes)} box{'es' if len(self.current_boxes) != 1 else ''}")

    # ── Image navigation ──────────────────────────────────────────────────────

    def _navigate_image(self, delta: int):
        if not self.image_paths or self.current_path is None:
            return
        try:
            idx = self.image_paths.index(self.current_path)
        except ValueError:
            return
        new_idx = max(0, min(len(self.image_paths) - 1, idx + delta))
        if new_idx == idx:
            return
        new_path = self.image_paths[new_idx]
        self.current_path = new_path
        self.file_listbox.selection_clear(0, tk.END)
        self.file_listbox.selection_set(new_idx)
        self.file_listbox.see(new_idx)
        self._load_image(new_path)

    # ── Class button helpers ──────────────────────────────────────────────────

    def _select_draw_class(self, i: int):
        self._draw_class_var.set(i)
        for j, btn in enumerate(self._draw_class_buttons):
            if j == i:
                btn.config(bg="#094771", fg="white", activebackground="#0a5a99")
            else:
                _color = CLASS_COLORS[j % len(CLASS_COLORS)]
                btn.config(bg="#2d2d2d", fg=_color, activebackground="#3a3a3a")

    def _refresh_box_class_buttons(self, active_idx: Optional[int]):
        for j, btn in enumerate(self._box_class_buttons):
            if active_idx is not None and j == active_idx:
                btn.config(bg="#094771", fg="white")
            else:
                btn.config(bg="#2d2d2d", fg="#d4d4d4")

    def _on_box_class_select(self, i: int):
        sel = self._get_selected_box()
        if sel is None:
            return
        self._push_undo()
        sel.class_id = i
        if self.current_path:
            self.store.set_boxes(self.current_path, self.current_boxes)
        self._refresh_box_class_buttons(i)
        self._redraw_canvas()

    # ── Nudge ─────────────────────────────────────────────────────────────────

    def _nudge(self, dx_px: int, dy_px: int):
        sel = self._get_selected_box()
        if not sel:
            return
        self._push_undo()
        sel.cx = float(np.clip(
            sel.cx + dx_px / self.display_scale / self.current_img_w,
            sel.w / 2, 1 - sel.w / 2,
        ))
        sel.cy = float(np.clip(
            sel.cy + dy_px / self.display_scale / self.current_img_h,
            sel.h / 2, 1 - sel.h / 2,
        ))
        if self.current_path:
            self.store.set_boxes(self.current_path, self.current_boxes)
        self._redraw_canvas()

    # ── Canvas events ─────────────────────────────────────────────────────────

    def _on_canvas_click(self, event):
        cx, cy = float(event.x), float(event.y)

        if self._space_held:
            self._pan_drag_start = (cx, cy)
            self._pan_drag_pan_origin = (self._pan_x, self._pan_y)
            return

        if self._tool_mode == "draw":
            self._push_undo()
            self._draw_start = (cx, cy)
            self._draw_preview_id = None
            return

        # Select mode — check handles before box interiors
        sel = self._get_selected_box()
        if sel is not None:
            handle = self._hit_test_handles(sel, cx, cy)
            if handle:
                self._push_undo()
                self._drag_mode = "resize"
                self._resize_handle = handle
                self._drag_start_canvas = (cx, cy)
                self._drag_start_norm = (sel.cx, sel.cy, sel.w, sel.h)
                return

        hit = None
        for box in reversed(self.current_boxes):
            if box.class_id >= len(self.class_enabled_vars):
                continue
            if not self.class_enabled_vars[box.class_id].get():
                continue
            if box.canvas_x1 <= cx <= box.canvas_x2 and box.canvas_y1 <= cy <= box.canvas_y2:
                hit = box
                break

        for box in self.current_boxes:
            box.selected = False

        if hit:
            hit.selected = True
            self._refresh_box_class_buttons(hit.class_id if hit.class_id < len(self.labels) else None)
            self._push_undo()
            self._drag_mode = "move"
            self._drag_start_canvas = (cx, cy)
            self._drag_start_norm = (hit.cx, hit.cy, hit.w, hit.h)
        else:
            self._refresh_box_class_buttons(None)
            self._drag_mode = None

        self._redraw_canvas()

    def _on_canvas_motion(self, event):
        cx, cy = float(event.x), float(event.y)

        if self._space_held and self._pan_drag_start:
            dx = cx - self._pan_drag_start[0]
            dy = cy - self._pan_drag_start[1]
            self._pan_x = self._pan_drag_pan_origin[0] + dx
            self._pan_y = self._pan_drag_pan_origin[1] + dy
            self._redraw_canvas()
            return

        if self._tool_mode == "draw" and self._draw_start:
            sx, sy = self._draw_start
            if self._draw_preview_id:
                self.canvas.coords(self._draw_preview_id, sx, sy, cx, cy)
            else:
                self._draw_preview_id = self.canvas.create_rectangle(
                    sx, sy, cx, cy, outline="#ffffff", width=1, dash=(4, 4),
                )
            return

        if self._drag_mode == "move":
            sel = self._get_selected_box()
            if sel is None or self._drag_start_canvas is None:
                return
            ddx = cx - self._drag_start_canvas[0]
            ddy = cy - self._drag_start_canvas[1]
            d_norm_x = ddx / self.display_scale / self.current_img_w
            d_norm_y = ddy / self.display_scale / self.current_img_h
            orig_cx, orig_cy, orig_w, orig_h = self._drag_start_norm
            sel.cx = float(np.clip(orig_cx + d_norm_x, orig_w / 2, 1 - orig_w / 2))
            sel.cy = float(np.clip(orig_cy + d_norm_y, orig_h / 2, 1 - orig_h / 2))
            self._redraw_canvas()
            return

        if self._drag_mode == "resize":
            sel = self._get_selected_box()
            if sel is None:
                return
            self._apply_resize(sel, cx, cy)
            self._redraw_canvas()

    def _on_canvas_release(self, event):
        cx, cy = float(event.x), float(event.y)

        if self._tool_mode == "draw" and self._draw_start is not None:
            sx, sy = self._draw_start
            if self._draw_preview_id:
                self.canvas.delete(self._draw_preview_id)
                self._draw_preview_id = None
            self._draw_start = None

            if abs(cx - sx) >= 5 and abs(cy - sy) >= 5:
                x1c, y1c = min(sx, cx), min(sy, cy)
                x2c, y2c = max(sx, cx), max(sy, cy)
                nx1, ny1 = self._canvas_to_img_clamped(x1c, y1c)
                nx2, ny2 = self._canvas_to_img_clamped(x2c, y2c)
                if nx2 > nx1 and ny2 > ny1:
                    new_box = BoundingBox(
                        self._draw_class_var.get(),
                        (nx1 + nx2) / 2, (ny1 + ny2) / 2,
                        nx2 - nx1, ny2 - ny1,
                        confidence=1.0,
                    )
                    self.current_boxes.append(new_box)
                    if self.current_path:
                        self.store.set_boxes(self.current_path, self.current_boxes)
                    self._update_file_list_colors()
                    self._redraw_canvas()
            else:
                # Drag too small — discard the undo entry pushed on click
                hist = self._undo_history.get(self.current_path, [])
                if hist:
                    hist.pop()
            return

        if self._drag_mode in ("move", "resize") and self.current_path:
            self.store.set_boxes(self.current_path, self.current_boxes)

        self._drag_mode = None
        self._resize_handle = None
        self._drag_start_canvas = None
        self._drag_start_norm = None

        if self._space_held:
            self._pan_drag_start = None
            self._pan_drag_pan_origin = None

    # ── Event handlers ────────────────────────────────────────────────────────

    def _on_file_select(self, event):
        sel = self.file_listbox.curselection()
        if not sel:
            return
        idx = sel[0]
        path = self.image_paths[idx]
        if self.current_path == path:
            return
        self.current_path = path
        self._load_image(path)

    def _load_image(self, path: Path):
        self._zoom = 1.0
        self._pan_x = 0.0
        self._pan_y = 0.0
        self._drag_mode = None
        self._draw_start = None

        try:
            self._pil_image = Image.open(path).convert("RGB")
        except Exception as e:
            self._update_status(f"Error loading {path.name}: {e}")
            return

        if self.store.is_annotated(path):
            self.current_boxes = list(self.store.get_boxes(path))
        else:
            self.current_boxes = self._run_inference(path)

        self._redraw_canvas()
        self._update_file_list_colors()
        n = len(self.current_boxes)
        self._update_status(
            f"{path.name}  ({self._pil_image.width}×{self._pil_image.height})  — "
            f"{n} detection{'s' if n != 1 else ''}"
        )

    def _filter_boxes(self, boxes: List[BoundingBox]) -> List[BoundingBox]:
        result = []
        for box in boxes:
            cid = box.class_id
            if cid >= len(self.class_enabled_vars):
                continue
            if not self.class_enabled_vars[cid].get():
                continue
            if box.confidence < self.class_conf_vars[cid].get():
                continue
            result.append(box)
        return result

    def _run_inference(self, path: Path) -> List[BoundingBox]:
        min_conf = round(min(v.get() for v in self.class_conf_vars), 2)
        try:
            raw_boxes = self.detector.run(path, min_conf)
        except Exception as e:
            messagebox.showerror("Inference Error", str(e))
            raw_boxes = []
        boxes = self._filter_boxes(raw_boxes)
        self.store.set_boxes(path, boxes)
        self._update_file_list_colors()
        return boxes

    def _on_delete(self, event):
        sel = self._get_selected_box()
        if sel is None:
            return
        self._push_undo()
        self.current_boxes = [b for b in self.current_boxes if not b.selected]
        if self.current_path:
            self.store.set_boxes(self.current_path, self.current_boxes)
        self._redraw_canvas()

    def _on_rerun(self):
        if self.current_path is None:
            return
        self.current_boxes = self._run_inference(self.current_path)
        self._redraw_canvas()
        n = len(self.current_boxes)
        self._update_status(
            f"Re-ran inference on {self.current_path.name} — {n} detection{'s' if n != 1 else ''}"
        )

    def _on_annotate_all(self):
        total = len(self.image_paths)
        for i, path in enumerate(self.image_paths):
            self._update_status(f"Annotating {i + 1}/{total}: {path.name}")
            self.update_idletasks()
            min_conf = round(min(v.get() for v in self.class_conf_vars), 2)
            raw_boxes = self.detector.run(path, min_conf)
            boxes = self._filter_boxes(raw_boxes)
            self.store.set_boxes(path, boxes)

        self._update_file_list_colors()
        if self.current_path:
            self.current_boxes = list(self.store.get_boxes(self.current_path))
            self._redraw_canvas()
        self._update_status(f"Annotated all {total} images. Review and save.")

    def _on_save_current(self):
        if self.current_path is None:
            return
        self.store.set_boxes(self.current_path, self.current_boxes)
        self.store.save(self.current_path)
        self._update_file_list_colors()
        self._update_status(f"Saved: {self.current_path.name}")

    def _on_export_all(self):
        name = simpledialog.askstring(
            "YOLO Dataset Name",
            "Enter a name for this YOLO dataset\n(spaces become underscores):",
            parent=self,
        )
        if not name:
            return
        name = name.strip().replace(" ", "_")
        if not name:
            return
        out_dir = DATASETS_DIR / f"{name}_yolo"
        if out_dir.exists():
            if not messagebox.askyesno(
                "Overwrite?", f"'{name}_yolo' already exists.\nOverwrite it?", parent=self
            ):
                return
        try:
            count = self.store.export_yolo(self.image_paths, self.labels, out_dir)
            self._update_status(
                f"YOLO export '{name}_yolo': {count} image{'s' if count != 1 else ''} → {out_dir}/"
            )
        except Exception as e:
            messagebox.showerror("Export Error", str(e))

    def _on_export_coco(self):
        name = simpledialog.askstring(
            "COCO Dataset Name",
            "Enter a name for this COCO dataset\n(spaces become underscores):",
            parent=self,
        )
        if not name:
            return
        name = name.strip().replace(" ", "_")
        if not name:
            return
        out_dir = DATASETS_DIR / f"{name}_coco"
        if out_dir.exists():
            if not messagebox.askyesno(
                "Overwrite?", f"'{name}_coco' already exists.\nOverwrite it?", parent=self
            ):
                return
        try:
            n_imgs, n_anns = self.store.export_coco(self.image_paths, self.labels, out_dir)
            self._update_status(
                f"COCO export '{name}_coco': {n_imgs} image{'s' if n_imgs != 1 else ''}, "
                f"{n_anns} annotation{'s' if n_anns != 1 else ''} → {out_dir}/"
            )
        except Exception as e:
            messagebox.showerror("Export Error", str(e))

    def _on_conf_move(self, val):
        self.conf_label.config(text=f"{float(val):.2f}")

    def _on_class_filter_change(self):
        self._redraw_canvas()

    def _on_apply_global_conf(self):
        val = round(self.conf_var.get(), 2)
        for var in self.class_conf_vars:
            var.set(val)
        self._update_status(f"Applied threshold {val:.2f} to all classes.")

    def _on_class_conf_change(self, class_idx: int):
        var = self.class_conf_vars[class_idx]
        try:
            v = round(float(var.get()), 2)
        except (tk.TclError, ValueError):
            var.set(DEFAULT_CONF)
            return
        var.set(max(0.01, min(0.99, v)))

    def _on_class_select_all(self):
        for var in self.class_enabled_vars:
            var.set(True)
        self._redraw_canvas()

    def _on_class_deselect_all(self):
        for var in self.class_enabled_vars:
            var.set(False)
        self._redraw_canvas()


    def _update_status(self, msg: str):
        self.status_var.set(msg)
        self.update_idletasks()


# ── Entry point ───────────────────────────────────────────────────────────────


def main():
    IMAGES_DIR.mkdir(parents=True, exist_ok=True)
    DATASETS_DIR.mkdir(parents=True, exist_ok=True)

    image_paths = (
        sorted(IMAGES_DIR.glob("*.jpg"))
        + sorted(IMAGES_DIR.glob("*.jpeg"))
        + sorted(IMAGES_DIR.glob("*.png"))
    )
    if not image_paths:
        root = tk.Tk()
        root.withdraw()
        messagebox.showinfo(
            "No Images Found",
            f"No images found in:\n{IMAGES_DIR}\n\n"
            "Add .jpg / .jpeg / .png files there and relaunch.",
            parent=None,
        )
        root.destroy()
        sys.exit(0)

    root = tk.Tk()
    root.withdraw()

    dialog = ModelSelectionDialog(root)
    if not dialog.confirmed:
        root.destroy()
        sys.exit(0)

    try:
        labels = _load_labels_file(dialog.labels_path)
    except Exception as e:
        messagebox.showerror("Label Load Error", str(e), parent=None)
        root.destroy()
        sys.exit(1)

    if not labels:
        messagebox.showerror("Label Load Error",
                             f"No labels found in {dialog.labels_path}", parent=None)
        root.destroy()
        sys.exit(1)

    detector = TRTDetector()
    try:
        detector.load(dialog.engine_path, labels)
    except Exception as e:
        messagebox.showerror("Engine Load Error", str(e), parent=None)
        root.destroy()
        sys.exit(1)

    print(f"Engine loaded — model: {detector.model_type}, "
          f"input: {detector.net_w}×{detector.net_h}, "
          f"classes: {len(labels)}")

    store = AnnotationStore()
    for p in image_paths:
        store.load_existing(p)

    root.destroy()
    app = AnnotatorApp(detector, store, image_paths, labels)
    app.mainloop()
    detector.close()


if __name__ == "__main__":
    main()
