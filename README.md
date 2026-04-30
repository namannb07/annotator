# Manual Annotation Tool

A simple Windows-based tool for manually annotating images with bounding boxes. Supports YOLO and COCO export formats.

## Installation

1. Install Python 3.10+ on Windows
2. Navigate to this folder in Command Prompt
3. Run: `pip install -r requirements.txt`

## Usage

### Quick Start
Double-click `run.bat` to launch the application.

### First Run
1. **Select Image Folder**: Choose the folder containing images to annotate
2. **Enter Classes**: Type class names separated by commas (e.g., `car,person,truck`)
3. **Configure Shortcuts**: Assign keyboard keys to each class for faster annotation

### Annotating Images

**Drawing Boxes:**
- Click and drag on the canvas to draw a bounding box
- Press assigned keyboard key (e.g., `1` for car) to assign class to the most recent box
- Right-click on a box to select its class from a menu

**Editing Boxes:**
- Click on a box to select it (turns red)
- Drag to move the box
- Press `Delete` or `Backspace` to remove selected box
- Press `Ctrl+Z` to undo last action
- Use `Arrow keys` to nudge the selected box

**Navigation:**
- Use "Previous" and "Next" buttons to move between images
- Annotations are auto-saved when switching images
- Pan the image by holding `Space` and dragging or using Middle-mouse drag
- Zoom the image using `+`/`-`, scroll wheel, or reset with `0`

**Exporting:**
- Click "Save YOLO" to export in YOLO format (normalized coordinates, one `.txt` file per image)
- Click "Save COCO" to export in COCO JSON format (one `.json` file with all annotations)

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
| Assign class | Configured keys (e.g., 1-9, a-z) |

## File Structure

```
manual_annotate/
├── run.bat                    # Windows launcher
├── requirements.txt           # Python dependencies
├── manual_annotate_gui.py    # Main application
└── README.md                 # This file
```

## Output Formats

### YOLO Format
- Creates a `labels/` folder with one `.txt` file per image
- Format: `<class_idx> <center_x> <center_y> <width> <height>` (normalized 0-1)

### COCO Format
- Creates a single `annotations.json` file
- Format: COCO JSON with images, annotations, and categories arrays

## Requirements

- Python 3.10 or later
- Pillow (PIL) for image handling

## Troubleshooting

**"Python is not installed"**: Install Python from [python.org](https://python.org) and ensure it's added to PATH

**"No images found"**: Make sure your image folder contains `.png`, `.jpg`, `.jpeg`, `.bmp`, or `.gif` files

**Missing shortcuts**: Configure shortcuts in the initial setup dialog - ensure each key is unique

## Tips

- Start with fewer classes for faster annotation
- Use keyboard shortcuts for speed - they're much faster than right-clicking
- Save frequently with both YOLO and COCO formats for backup
