# annotate

TensorRT-accelerated bulk image annotation GUI for Jetson / JetPack Linux.

Annotate image datasets using live TensorRT inference (YOLO11, RF-DETR). The workflow is human-in-the-loop: run auto-annotation, review and correct model predictions, then export.

**Output formats:** YOLO `.txt` labels and COCO JSON.

---

## Requirements

**Hardware:** NVIDIA Jetson device with JetPack

**Software:**
- JetPack (provides TensorRT, CUDA, cuDNN system libraries)
- Python 3.10
- [`uv`](https://github.com/astral-sh/uv) package manager

**Python dependencies** (installed automatically via `uv`):
- `pycuda`, `opencv-python-headless`, `pillow`, `numpy`
- `tensorrt` — must come from the JetPack system install, not PyPI

---

## Installation

```bash
bash install.sh
```

This copies the app to `~/.local/share/auto_annotate`, creates a `uv`-managed virtualenv, installs Python dependencies, registers a `.desktop` entry in the system app menu, and creates the runtime work directories.

---

## Model Setup

TensorRT `.engine` files are device-specific — they must be built on the target Jetson.

1. Start with an ONNX model (e.g. `model/yolo11_ppe.onnx`)
2. Convert to a `.engine` using `trtexec`:
   ```bash
   trtexec --onnx=model/yolo11_ppe.onnx --saveEngine=model/yolo11_ppe.engine
   ```
3. Provide a `labels.txt` alongside the engine file (one class name per line)
4. At launch, a dialog prompts for the engine file path and labels file path

**Supported architectures:** YOLO11, RF-DETR

---

## Directory Structure

```
~/.local/share/auto_annotate/     # install destination
~/Desktop/auto_annotate/          # runtime work directory
  input_images/                   # place source images here before launching
  datasets/                       # exported datasets written here
```

---

## Usage

1. Place images in `~/Desktop/auto_annotate/input_images/`
2. Launch from the app menu or:
   ```bash
   ~/.local/share/auto_annotate/venv/bin/python \
     ~/.local/share/auto_annotate/annotate_gui.py
   ```
3. Select your `.engine` file and `labels.txt` in the startup dialog
4. Click an image in the sidebar to open it
5. Use **Auto-Annotate** to run inference on the current image, or **Bulk Annotate** for all images
6. Review predictions — draw, move, resize, or delete bounding boxes manually
7. Export via the **Export** button (choose YOLO or COCO)

---

## Keyboard Shortcuts

| Action | Shortcut |
|--------|----------|
| Select tool | `S` |
| Draw tool | `D` |
| Delete selected box | `Delete` / `Backspace` |
| Undo | `Ctrl+Z` |
| Nudge selected box | Arrow keys |
| Zoom in | `+` or `=` or scroll up |
| Zoom out | `-` or scroll down |
| Reset zoom | `0` |
| Pan (while held) | `Space` + drag |
| Pan | Middle-mouse drag |

---

## Configuration

| Setting | Value |
|---------|-------|
| Confidence threshold | Slider in GUI, range 0.05–0.95, default **0.25** |
| NMS IOU threshold | Hardcoded at **0.45** |
| Undo history depth | **20** levels per image |

---

## Export Formats

**YOLO** — one `.txt` per image with normalized `class cx cy w h` per line, written to:
```
~/Desktop/auto_annotate/datasets/<name>_yolo/
```

**COCO JSON** — single `annotations.json` in COCO format, written to:
```
~/Desktop/auto_annotate/datasets/<name>_coco/
```

---

## Uninstall

```bash
bash uninstall.sh
```

Removes `~/.local/share/auto_annotate` and the `.desktop` entry. User data in `~/Desktop/auto_annotate/` is preserved — remove it manually if desired.
