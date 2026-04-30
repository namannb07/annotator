# annotate — Claude project context

Single-file tkinter GUI (`annotate_gui.py`, ~1664 lines) for TensorRT-accelerated bulk image annotation on Jetson/JetPack Linux. Supports YOLO11 and RF-DETR models.

## Key Classes

All code lives in `annotate_gui.py`.

| Class | Role |
|-------|------|
| `TRTDetector` | Loads a `.engine` file, manages CUDA buffers, runs inference. Has separate decode paths for YOLO11 and RF-DETR output shapes. |
| `AnnotationStore` | In-memory annotation state; YOLO `.txt` export and COCO JSON export. |
| `ModelSelectionDialog` | Startup `tk.Toplevel` dialog; user picks engine path and labels file before the main window opens. |
| `AnnotatorApp` | Root `tk.Tk` application; canvas rendering, pan/zoom, bbox draw/move/resize, class filter, undo stack, bulk annotation loop. |

## Runtime Paths (hardcoded in `annotate_gui.py:27-29`)

```
WORK_DIR     = ~/Desktop/auto_annotate
IMAGES_DIR   = ~/Desktop/auto_annotate/input_images
DATASETS_DIR = ~/Desktop/auto_annotate/datasets
```

## Dev Setup

```bash
uv venv --python 3.10
uv pip install -e .
uv run python annotate_gui.py
```

Ensure JetPack TensorRT/CUDA system libs are on `PYTHONPATH` / `LD_LIBRARY_PATH` (JetPack normally sets these).

## Hard Constraints

- **Platform:** JetPack / Jetson Linux only. No cross-platform shims.
- **Python:** 3.10 exactly (JetPack constraint).
- **Package manager:** always `uv` — never `pip` directly.
- **`tensorrt`:** system package from JetPack. Do NOT add it to `pyproject.toml` as a PyPI dep.
- **Single file:** `annotate_gui.py` is intentionally one file for the embedded deployment model (installer copies one file). Don't split without a clear reason.
- **No async/await:** tkinter's mainloop is incompatible without explicit bridging.

## Important Invariants

- **Undo stack** (`annotate_gui.py:1244`): any mutation to `current_boxes` must call `_push_undo()` first. Skipping it silently breaks undo. Depth cap is 20 per image.
- **New model architecture:** add a decode branch inside `TRTDetector` alongside the existing YOLO11 and RF-DETR paths.
- **New export format:** add to `AnnotationStore`, not `AnnotatorApp`.

## What NOT To Do

- `pip install` anything — use `uv`
- Add `tensorrt` to `pyproject.toml`
- Add GUI logic to `AnnotationStore` or export logic to `AnnotatorApp`
