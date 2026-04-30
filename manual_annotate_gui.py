#!/usr/bin/env python3
"""
Manual Annotation Tool for Windows
Allows manual drawing of bounding boxes with keyboard shortcuts for class assignment.
Supports YOLO and COCO export formats.
"""

import json
import os
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, simpledialog
from PIL import Image, ImageTk, ImageDraw
import io


class AnnotationStore:
    """Manages annotation state and export formats."""

    def __init__(self, classes):
        self.classes = classes
        self.annotations = {}

    def add_box(self, img_path, class_idx, x1, y1, x2, y2):
        """Add a bounding box to an image."""
        if img_path not in self.annotations:
            self.annotations[img_path] = []
        self.annotations[img_path].append({
            "class_idx": class_idx,
            "bbox": (min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2))
        })

    def update_box(self, img_path, box_idx, class_idx, x1, y1, x2, y2):
        """Update a bounding box."""
        if img_path in self.annotations and box_idx < len(self.annotations[img_path]):
            self.annotations[img_path][box_idx] = {
                "class_idx": class_idx,
                "bbox": (min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2))
            }

    def remove_box(self, img_path, box_idx):
        """Remove a bounding box."""
        if img_path in self.annotations and box_idx < len(self.annotations[img_path]):
            self.annotations[img_path].pop(box_idx)

    def get_boxes(self, img_path):
        """Get all boxes for an image."""
        return self.annotations.get(img_path, [])

    def export_yolo(self, output_dir, img_path, img_width, img_height):
        """Export annotations in YOLO format."""
        boxes = self.get_boxes(img_path)
        img_name = Path(img_path).stem
        txt_path = Path(output_dir) / f"{img_name}.txt"

        with open(txt_path, 'w') as f:
            for box in boxes:
                class_idx = box["class_idx"]
                x1, y1, x2, y2 = box["bbox"]
                # Convert to YOLO normalized format
                center_x = ((x1 + x2) / 2) / img_width
                center_y = ((y1 + y2) / 2) / img_height
                width = (x2 - x1) / img_width
                height = (y2 - y1) / img_height
                f.write(f"{class_idx} {center_x:.6f} {center_y:.6f} {width:.6f} {height:.6f}\n")

    def export_coco(self, output_file, image_list, img_width, img_height):
        """Export annotations in COCO JSON format."""
        coco_data = {
            "images": [],
            "annotations": [],
            "categories": [{"id": i, "name": name} for i, name in enumerate(self.classes)]
        }

        annotation_id = 1
        for img_idx, img_path in enumerate(image_list):
            img_name = Path(img_path).name
            coco_data["images"].append({
                "id": img_idx,
                "file_name": img_name,
                "width": img_width,
                "height": img_height
            })

            boxes = self.get_boxes(img_path)
            for box in boxes:
                class_idx = box["class_idx"]
                x1, y1, x2, y2 = box["bbox"]
                width = x2 - x1
                height = y2 - y1
                coco_data["annotations"].append({
                    "id": annotation_id,
                    "image_id": img_idx,
                    "category_id": class_idx,
                    "bbox": [x1, y1, width, height],
                    "area": width * height,
                    "iscrowd": 0
                })
                annotation_id += 1

        with open(output_file, 'w') as f:
            json.dump(coco_data, f, indent=2)


class KeyMapperDialog(tk.Toplevel):
    """Dialog for configuring keyboard shortcuts to classes."""

    def __init__(self, parent, classes):
        super().__init__(parent)
        self.title("Configure Keyboard Shortcuts")
        self.geometry("400x400")
        self.configure(bg="#2b2b2b")
        self.key_map = {}
        self.classes = classes
        self.result = None

        tk.Label(self, text="Assign keys to classes:", font=("Arial", 12, "bold"), bg="#2b2b2b", fg="#e0e0e0").pack(pady=10)

        frame = tk.Frame(self, bg="#2b2b2b")
        frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)

        self.entries = {}
        for i, cls in enumerate(classes):
            tk.Label(frame, text=f"{cls}:", font=("Arial", 10), bg="#2b2b2b", fg="#e0e0e0").grid(row=i, column=0, sticky="w", pady=5)
            entry = tk.Entry(frame, width=10, font=("Arial", 10), bg="#3c3c3c", fg="#e0e0e0", insertbackground="#e0e0e0")
            entry.grid(row=i, column=1, sticky="w", padx=5)
            self.entries[cls] = entry

        button_frame = tk.Frame(self, bg="#2b2b2b")
        button_frame.pack(pady=10)
        tk.Button(button_frame, text="OK", command=self.ok_clicked, bg="#4a4a4a", fg="#e0e0e0", activebackground="#555", activeforeground="#e0e0e0").pack(side=tk.LEFT, padx=5)
        tk.Button(button_frame, text="Cancel", command=self.cancel_clicked, bg="#4a4a4a", fg="#e0e0e0", activebackground="#555", activeforeground="#e0e0e0").pack(side=tk.LEFT, padx=5)

        self.transient(parent)
        self.grab_set()

    def ok_clicked(self):
        self.key_map = {}
        for cls, entry in self.entries.items():
            key = entry.get().strip()
            if key:
                self.key_map[key] = cls
        self.result = self.key_map
        self.destroy()

    def cancel_clicked(self):
        self.destroy()


class StartupDialog(tk.Toplevel):
    """Initial setup dialog for folder and class selection."""

    def __init__(self, parent):
        super().__init__(parent)
        self.title("Manual Annotation Setup")
        self.geometry("500x300")
        self.configure(bg="#2b2b2b")
        self.folder_path = None
        self.classes = None
        self.key_map = {}

        # Folder selection
        tk.Label(self, text="Select Image Folder:", font=("Arial", 12, "bold"), bg="#2b2b2b", fg="#e0e0e0").pack(pady=10)
        folder_frame = tk.Frame(self, bg="#2b2b2b")
        folder_frame.pack(pady=5)
        tk.Button(folder_frame, text="Browse", command=self.select_folder, bg="#4a4a4a", fg="#e0e0e0", activebackground="#555", activeforeground="#e0e0e0").pack(side=tk.LEFT, padx=5)
        self.folder_label = tk.Label(folder_frame, text="No folder selected", fg="#666666", bg="#2b2b2b")
        self.folder_label.pack(side=tk.LEFT, padx=5)

        # Class input
        tk.Label(self, text="Enter Classes (comma-separated):", font=("Arial", 12, "bold"), bg="#2b2b2b", fg="#e0e0e0").pack(pady=10)
        self.class_entry = tk.Entry(self, width=50, font=("Arial", 10), bg="#3c3c3c", fg="#e0e0e0", insertbackground="#e0e0e0")
        self.class_entry.pack(pady=5)
        self.class_entry.insert(0, "class1,class2,class3")

        # Button frame
        button_frame = tk.Frame(self, bg="#2b2b2b")
        button_frame.pack(pady=20)
        tk.Button(button_frame, text="Continue", command=self.validate, bg="#4a4a4a", fg="#e0e0e0", activebackground="#555", activeforeground="#e0e0e0").pack(side=tk.LEFT, padx=5)
        tk.Button(button_frame, text="Cancel", command=self.cancel, bg="#4a4a4a", fg="#e0e0e0", activebackground="#555", activeforeground="#e0e0e0").pack(side=tk.LEFT, padx=5)

        self.transient(parent)
        self.grab_set()

    def select_folder(self):
        folder = filedialog.askdirectory(title="Select Image Folder")
        if folder:
            self.folder_path = folder
            self.folder_label.config(text=os.path.basename(folder), fg="#e0e0e0")

    def validate(self):
        if not self.folder_path:
            messagebox.showerror("Error", "Please select a folder")
            return

        classes_input = self.class_entry.get().strip()
        if not classes_input:
            messagebox.showerror("Error", "Please enter at least one class")
            return

        self.classes = [c.strip() for c in classes_input.split(',') if c.strip()]
        
        # Open key mapper
        key_dialog = KeyMapperDialog(self, self.classes)
        self.wait_window(key_dialog)
        self.key_map = key_dialog.result or {}

        self.destroy()

    def cancel(self):
        self.destroy()


class AnnotatorApp(tk.Tk):
    """Main annotation application."""

    def __init__(self):
        super().__init__()
        self.title("Manual Annotation Tool")
        self.geometry("1200x800")
        self.configure(bg="#2b2b2b")

        # Show startup dialog
        self.folder_path = None
        self.classes = None
        self.key_map = {}
        self.image_list = []
        self.current_image_idx = 0
        self.current_selected_class = None
        self.pending_redraw = False
        self.drawing_mode = "draw"  # "draw" or "select"

        startup = StartupDialog(self)
        self.wait_window(startup)

        if not startup.folder_path or not startup.classes:
            self.destroy()
            return

        self.folder_path = startup.folder_path
        self.classes = startup.classes
        self.key_map = startup.key_map
        self.annotation_store = AnnotationStore(self.classes)

        # Create color mapping for classes
        self.class_colors = self._create_class_colors()

        # Load images
        self.load_images()
        if not self.image_list:
            messagebox.showerror("Error", "No images found in folder")
            self.destroy()
            return

        # Drawing state
        self.draw_start = None
        self.drawn_boxes = []  # List of (x1, y1, x2, y2, class_name)
        self.selected_box_idx = None
        self.image_photo = None
        self.pil_image = None
        self.cached_resized_image = None
        self.zoom_level = 1.0
        self.pan_x = 0
        self.pan_y = 0
        self.undo_stack = []
        self.pan_start_x = None
        self.pan_start_y = None
        self.space_pressed = False

        # Setup UI
        self.setup_ui()
        
        self.load_image(0)

    def _create_class_colors(self):
        """Create a color mapping for each class."""
        # Predefined distinct colors
        colors = [
            "#FF0000",  # Red
            "#00FF00",  # Green
            "#0000FF",  # Blue
            "#FFFF00",  # Yellow
            "#FF00FF",  # Magenta
            "#00FFFF",  # Cyan
            "#FF8800",  # Orange
            "#8800FF",  # Purple
            "#00FF88",  # Spring Green
            "#FF0088",  # Pink
            "#88FF00",  # Lime
            "#0088FF",  # Azure
        ]
        
        color_map = {}
        for i, cls in enumerate(self.classes):
            color_map[cls] = colors[i % len(colors)]
        return color_map

    def load_images(self):
        """Load all image files from folder."""
        valid_extensions = {'.png', '.jpg', '.jpeg', '.bmp', '.gif'}
        self.image_list = [
            str(p) for p in Path(self.folder_path).iterdir()
            if p.suffix.lower() in valid_extensions
        ]
        self.image_list.sort()

    def setup_ui(self):
        """Setup the main UI."""
        # Top toolbar
        toolbar = tk.Frame(self, bg="#3c3c3c", height=50)
        toolbar.pack(side=tk.TOP, fill=tk.X)

        tk.Label(toolbar, text="Image Navigation:", bg="#3c3c3c", fg="#e0e0e0", font=("Arial", 10)).pack(side=tk.LEFT, padx=5, pady=5)
        tk.Label(toolbar, text="|", bg="#3c3c3c", fg="#e0e0e0").pack(side=tk.LEFT, padx=2)
        mode_text = f"Mode: {self.drawing_mode.upper()} (S/D to switch)"
        self.mode_label = tk.Label(toolbar, text=mode_text, bg="#3c3c3c", fg="#ffcc00", font=("Arial", 10, "bold"))
        self.mode_label.pack(side=tk.LEFT, padx=5)
        tk.Button(toolbar, text="< Previous", command=self.prev_image, bg="#4a4a4a", fg="#e0e0e0", activebackground="#555", activeforeground="#e0e0e0").pack(side=tk.LEFT, padx=2)
        tk.Button(toolbar, text="Next >", command=self.next_image, bg="#4a4a4a", fg="#e0e0e0", activebackground="#555", activeforeground="#e0e0e0").pack(side=tk.LEFT, padx=2)
        
        self.image_label = tk.Label(toolbar, text="", bg="#3c3c3c", fg="#e0e0e0")
        self.image_label.pack(side=tk.LEFT, padx=20)

        tk.Button(toolbar, text="Save YOLO", command=self.export_yolo, bg="#4a4a4a", fg="#e0e0e0", activebackground="#555", activeforeground="#e0e0e0").pack(side=tk.RIGHT, padx=5, pady=5)
        tk.Button(toolbar, text="Save COCO", command=self.export_coco, bg="#4a4a4a", fg="#e0e0e0", activebackground="#555", activeforeground="#e0e0e0").pack(side=tk.RIGHT, padx=5, pady=5)

        # Right sidebar for classes and shortcuts
        self.right_frame = tk.Frame(self, width=200, bg="#2b2b2b")
        self.right_frame.pack(side=tk.RIGHT, fill=tk.Y, padx=10, pady=10)

        tk.Label(self.right_frame, text="Classes & Shortcuts", font=("Arial", 11, "bold"), bg="#2b2b2b", fg="#e0e0e0").pack(pady=10)

        # Store class label references for updating
        self.class_labels = {}
        for i, cls in enumerate(self.classes):
            key = [k for k, v in self.key_map.items() if v == cls]
            key_str = f"[{key[0]}]" if key else "[no key]"
            label_text = f"{i}: {cls} {key_str}"
            # Use class color as a visual indicator
            color_box = self.class_colors.get(cls, "#44FF44")
            label = tk.Label(self.right_frame, text=f"■ {label_text}", bg="#2b2b2b", fg=color_box, justify=tk.LEFT, font=("Arial", 10), cursor="hand2")
            label.pack(anchor="w", padx=5, pady=3)
            label.bind("<Button-1>", lambda e, c=cls: self.select_class_for_next_draw(c))
            self.class_labels[cls] = label

        # Instructions
        tk.Label(self.right_frame, text="", bg="#2b2b2b").pack(pady=5)
        
        # Zoom level indicator
        self.zoom_label = tk.Label(self.right_frame, text=f"Zoom: {self.zoom_level:.1f}x", 
                                   bg="#2b2b2b", fg="#ffcc00", font=("Arial", 9, "bold"))
        self.zoom_label.pack(pady=5)
        
        tk.Label(self.right_frame, text="Controls:", font=("Arial", 10, "bold"), bg="#2b2b2b", fg="#ffcc00").pack(pady=5)
        controls_text = ("S/D - Select/Draw\nDel/Bksp - Delete\nCtrl+Z - Undo\n" +
                        "↑↓←→ - Nudge\n" +
                        "+/- - Zoom\n0 - Reset Zoom\n" +
                        "Space+Drag - Pan\nMiddle-Drag - Pan\n" +
                        "R-Click - Change Class")
        tk.Label(self.right_frame, text=controls_text, 
                 bg="#2b2b2b", fg="#e0e0e0", justify=tk.LEFT, font=("Arial", 8)).pack(anchor="w", padx=5, pady=3)

        # Left sidebar for image list
        self.left_frame = tk.Frame(self, width=200, bg="#2b2b2b")
        self.left_frame.pack(side=tk.LEFT, fill=tk.Y, padx=10, pady=10)
        
        tk.Label(self.left_frame, text="Images", font=("Arial", 11, "bold"), bg="#2b2b2b", fg="#e0e0e0").pack(pady=10)
        
        scrollbar = tk.Scrollbar(self.left_frame)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        
        self.image_listbox = tk.Listbox(self.left_frame, bg="#3c3c3c", fg="#e0e0e0", selectbackground="#555",
                                        selectforeground="#ffcc00", font=("Arial", 10), yscrollcommand=scrollbar.set, exportselection=False)
        self.image_listbox.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        scrollbar.config(command=self.image_listbox.yview)
        
        for img_path in self.image_list:
            self.image_listbox.insert(tk.END, Path(img_path).name)
            
        self.image_listbox.bind("<<ListboxSelect>>", self.on_listbox_select)

        # Canvas for image and drawing
        canvas_frame = tk.Frame(self, bg="#2b2b2b")
        canvas_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=10, pady=10)

        self.canvas = tk.Canvas(canvas_frame, bg="#1e1e1e", cursor="crosshair", highlightthickness=0)
        self.canvas.pack(fill=tk.BOTH, expand=True)
        self.canvas.bind("<Button-1>", self.canvas_click)
        self.canvas.bind("<B1-Motion>", self.canvas_drag)
        self.canvas.bind("<ButtonRelease-1>", self.canvas_release)
        self.canvas.bind("<Button-3>", self.canvas_right_click)
        self.canvas.bind("<Button-2>", self.canvas_middle_click)
        self.canvas.bind("<B2-Motion>", self.canvas_middle_drag)
        self.canvas.bind("<MouseWheel>", self.canvas_zoom)
        self.canvas.bind("<Button-4>", self.canvas_zoom)  # Linux scroll up
        self.canvas.bind("<Button-5>", self.canvas_zoom)  # Linux scroll down
        self.canvas.focus_set()

        # Keyboard bindings
        for key, cls in self.key_map.items():
            self.bind(key, lambda e, c=cls: self.handle_class_shortcut(c))

        self.bind("<Delete>", self.delete_selected_box)
        self.bind("<BackSpace>", self.delete_selected_box)
        self.bind("<Control-z>", self.undo)
        self.bind("<s>", self.toggle_select_mode)
        self.bind("<d>", self.toggle_draw_mode)
        self.bind("<Up>", self.nudge_up)
        self.bind("<Down>", self.nudge_down)
        self.bind("<Left>", self.nudge_left)
        self.bind("<Right>", self.nudge_right)
        self.bind("<plus>", self.zoom_in)
        self.bind("<equal>", self.zoom_in)  # Shift+= also works
        self.bind("<minus>", self.zoom_out)
        self.bind("<0>", self.reset_zoom)
        self.bind("<space>", self.start_pan)
        self.canvas.bind("<Motion>", self.canvas_pan_motion)
        
        # Track pan state
        self.pan_start_x = None
        self.pan_start_y = None
        self.space_pressed = False

    def load_image(self, idx):
        """Load image at given index."""
        if idx < 0 or idx >= len(self.image_list):
            return
        
        self.current_image_idx = idx
        img_path = self.image_list[idx]
        self.pil_image = Image.open(img_path)
        
        # Load existing annotations
        self.drawn_boxes = []
        boxes = self.annotation_store.get_boxes(img_path)
        for box in boxes:
            x1, y1, x2, y2 = box["bbox"]
            class_idx = box["class_idx"]
            self.drawn_boxes.append((x1, y1, x2, y2, self.classes[class_idx]))

        self.selected_box_idx = None
        self.redraw_canvas()
        self.image_label.config(text=f"{idx + 1} / {len(self.image_list)}: {Path(img_path).name}")

        # Update listbox selection
        if hasattr(self, 'image_listbox'):
            self.image_listbox.selection_clear(0, tk.END)
            self.image_listbox.selection_set(idx)
            self.image_listbox.see(idx)

    def redraw_canvas(self):
        """Redraw the canvas with image and boxes, applying zoom and pan."""
        if not self.pil_image:
            return

        # Get canvas dimensions
        canvas_width = self.canvas.winfo_width()
        canvas_height = self.canvas.winfo_height()
        if canvas_width <= 1:
            canvas_width = 800
        if canvas_height <= 1:
            canvas_height = 600

        # Resize image to fit canvas
        img = self.pil_image.copy()
        img.thumbnail((canvas_width, canvas_height), Image.Resampling.LANCZOS)
        
        # Apply zoom
        if self.zoom_level != 1.0:
            zoom_width = int(img.width * self.zoom_level)
            zoom_height = int(img.height * self.zoom_level)
            img = img.resize((zoom_width, zoom_height), Image.Resampling.LANCZOS)
        
        self.cached_resized_image = img

        # Draw boxes
        draw = ImageDraw.Draw(img)
        img_display_width = img.width
        img_display_height = img.height
        
        for i, (x1, y1, x2, y2, cls_name) in enumerate(self.drawn_boxes):
            # Apply zoom to box coordinates
            zx1 = int(x1 * self.zoom_level) + self.pan_x
            zy1 = int(y1 * self.zoom_level) + self.pan_y
            zx2 = int(x2 * self.zoom_level) + self.pan_x
            zy2 = int(y2 * self.zoom_level) + self.pan_y
            
            # Skip if box is outside visible canvas
            if zx2 < 0 or zy2 < 0 or zx1 > img_display_width or zy1 > img_display_height:
                continue
            
            # Get class color
            color = self.class_colors.get(cls_name, "#44FF44")
            # Use thicker border for selected box
            width = 3 if i == self.selected_box_idx else 2
            
            box_coords = [min(zx1, zx2), min(zy1, zy2), max(zx1, zx2), max(zy1, zy2)]
            draw.rectangle(box_coords, outline=color, width=width)
            # Add label
            draw.text((box_coords[0], box_coords[1] - 15), f"{cls_name}", fill=color)

        # Draw in-progress box with zoom and pan
        if self.draw_start:
            zx1 = int(self.draw_start[0] * self.zoom_level) + self.pan_x
            zy1 = int(self.draw_start[1] * self.zoom_level) + self.pan_y
            zx2 = int(self.draw_start[2] * self.zoom_level) + self.pan_x
            zy2 = int(self.draw_start[3] * self.zoom_level) + self.pan_y
            box_coords = [min(zx1, zx2), min(zy1, zy2), max(zx1, zx2), max(zy1, zy2)]
            draw.rectangle(box_coords, outline="#4444ff", width=2)

        self.image_photo = ImageTk.PhotoImage(img)
        self.canvas.delete("all")
        self.canvas.create_image(self.pan_x, self.pan_y, image=self.image_photo, anchor="nw")
        
        # Update zoom label
        self.zoom_label.config(text=f"Zoom: {self.zoom_level:.1f}x")

    def canvas_click(self, event):
        """Handle canvas left click."""
        if not self.pil_image:
            return

        # Convert canvas coordinates to image coordinates (accounting for zoom and pan)
        img_x = (event.x - self.pan_x) / self.zoom_level
        img_y = (event.y - self.pan_y) / self.zoom_level

        if self.drawing_mode == "select":
            # Select mode: only select existing boxes
            for i, (x1, y1, x2, y2, _) in enumerate(self.drawn_boxes):
                if x1 <= img_x <= x2 and y1 <= img_y <= y2:
                    self.selected_box_idx = i
                    self.redraw_canvas()
                    return
            # Deselect if clicking on empty space
            self.selected_box_idx = None
            self.redraw_canvas()
        else:
            # Draw mode: start drawing
            self.selected_box_idx = None
            self.draw_start = (img_x, img_y, img_x, img_y)

    def canvas_drag(self, event):
        """Handle canvas drag."""
        # Convert canvas coordinates to image coordinates
        img_x = (event.x - self.pan_x) / self.zoom_level
        img_y = (event.y - self.pan_y) / self.zoom_level
        
        if self.drawing_mode == "draw":
            if self.draw_start:
                self.draw_start = (self.draw_start[0], self.draw_start[1], img_x, img_y)
                self._schedule_redraw()
        else:  # select mode
            if self.selected_box_idx is not None:
                x1, y1, x2, y2, cls_name = self.drawn_boxes[self.selected_box_idx]
                # Calculate drag offset
                prev_img_x = (self.canvas.canvasx(0) - self.pan_x) / self.zoom_level
                prev_img_y = (self.canvas.canvasy(0) - self.pan_y) / self.zoom_level
                dx = img_x - x1
                dy = img_y - y1
                self.drawn_boxes[self.selected_box_idx] = (x1 + dx, y1 + dy, x2 + dx, y2 + dy, cls_name)
                self._schedule_redraw()

    def canvas_release(self, event):
        """Handle canvas release."""
        if self.draw_start:
            x1, y1, x2, y2 = self.draw_start
            if abs(x2 - x1) > 5 and abs(y2 - y1) > 5:
                self._push_undo()
                # Use pre-selected class or default to first class
                class_name = self.current_selected_class if self.current_selected_class else self.classes[0]
                self.drawn_boxes.append((min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2), class_name))
                self.selected_box_idx = len(self.drawn_boxes) - 1
            self.draw_start = None
            self.redraw_canvas()

    def _schedule_redraw(self):
        """Schedule redraw to avoid excessive redraws during drag operations."""
        if not self.pending_redraw:
            self.pending_redraw = True
            self.after(16, self._perform_redraw)  # ~60 FPS

    def _perform_redraw(self):
        """Perform the actual redraw."""
        self.pending_redraw = False
        self.redraw_canvas()

    def toggle_select_mode(self, event=None):
        """Switch to select mode (S key)."""
        self.drawing_mode = "select"
        self.mode_label.config(text=f"Mode: {self.drawing_mode.upper()} (S/D to switch)")

    def toggle_draw_mode(self, event=None):
        """Switch to draw mode (D key)."""
        self.drawing_mode = "draw"
        self.mode_label.config(text=f"Mode: {self.drawing_mode.upper()} (S/D to switch)")

    def canvas_right_click(self, event):
        """Handle right-click for class selection."""
        if self.selected_box_idx is not None and self.drawing_mode == "select":
            menu = tk.Menu(self, tearoff=0, bg="#3c3c3c", fg="#e0e0e0")
            for cls in self.classes:
                menu.add_command(label=cls, command=lambda c=cls: self.assign_class(c), bg="#3c3c3c", fg="#e0e0e0", activebackground="#555", activeforeground="#e0e0e0")
            menu.post(event.x_root, event.y_root)

    def canvas_zoom(self, event):
        """Handle mouse wheel zoom."""
        if event.num == 5 or event.delta < 0:
            self.zoom_out()
        elif event.num == 4 or event.delta > 0:
            self.zoom_in()

    def canvas_middle_click(self, event):
        """Handle middle mouse button click for panning."""
        self.pan_start_x = event.x
        self.pan_start_y = event.y

    def canvas_middle_drag(self, event):
        """Handle middle mouse drag for panning."""
        if self.pan_start_x is not None and self.pan_start_y is not None:
            dx = event.x - self.pan_start_x
            dy = event.y - self.pan_start_y
            self.pan_x += dx
            self.pan_y += dy
            self.pan_start_x = event.x
            self.pan_start_y = event.y
            self.redraw_canvas()

    def canvas_pan_motion(self, event):
        """Handle panning with space+drag."""
        if self.space_pressed and self.pan_start_x is not None:
            dx = event.x - self.pan_start_x
            dy = event.y - self.pan_start_y
            self.pan_x += dx
            self.pan_y += dy
            self.pan_start_x = event.x
            self.pan_start_y = event.y
            self.redraw_canvas()

    def start_pan(self, event):
        """Start panning with space key."""
        self.space_pressed = True
        self.pan_start_x = event.x
        self.pan_start_y = event.y
        # Bind space release to stop panning
        self.bind("<KeyRelease-space>", self.stop_pan)

    def stop_pan(self, event):
        """Stop panning with space key."""
        self.space_pressed = False
        self.pan_start_x = None
        self.pan_start_y = None

    def zoom_in(self, event=None):
        """Zoom in with + or = key."""
        self.zoom_level = min(self.zoom_level + 0.1, 5.0)
        self.redraw_canvas()

    def zoom_out(self, event=None):
        """Zoom out with - key."""
        self.zoom_level = max(self.zoom_level - 0.1, 0.1)
        self.redraw_canvas()

    def reset_zoom(self, event=None):
        """Reset zoom to 1.0 with 0 key."""
        self.zoom_level = 1.0
        self.pan_x = 0
        self.pan_y = 0
        self.redraw_canvas()

    def nudge_up(self, event=None):
        """Nudge selected box up."""
        if self.selected_box_idx is not None and self.drawing_mode == "select":
            self._push_undo()
            x1, y1, x2, y2, cls_name = self.drawn_boxes[self.selected_box_idx]
            self.drawn_boxes[self.selected_box_idx] = (x1, y1 - 1, x2, y2 - 1, cls_name)
            self.redraw_canvas()
        else:
            self.prev_image()

    def nudge_down(self, event=None):
        """Nudge selected box down."""
        if self.selected_box_idx is not None and self.drawing_mode == "select":
            self._push_undo()
            x1, y1, x2, y2, cls_name = self.drawn_boxes[self.selected_box_idx]
            self.drawn_boxes[self.selected_box_idx] = (x1, y1 + 1, x2, y2 + 1, cls_name)
            self.redraw_canvas()
        else:
            self.next_image()

    def nudge_left(self, event=None):
        """Nudge selected box left."""
        if self.selected_box_idx is not None and self.drawing_mode == "select":
            self._push_undo()
            x1, y1, x2, y2, cls_name = self.drawn_boxes[self.selected_box_idx]
            self.drawn_boxes[self.selected_box_idx] = (x1 - 1, y1, x2 - 1, y2, cls_name)
            self.redraw_canvas()
        else:
            self.prev_image()

    def nudge_right(self, event=None):
        """Nudge selected box right."""
        if self.selected_box_idx is not None and self.drawing_mode == "select":
            self._push_undo()
            x1, y1, x2, y2, cls_name = self.drawn_boxes[self.selected_box_idx]
            self.drawn_boxes[self.selected_box_idx] = (x1 + 1, y1, x2 + 1, y2, cls_name)
            self.redraw_canvas()
        else:
            self.next_image()

    def assign_class(self, class_name):
        """Assign class to selected box."""
        if self.selected_box_idx is not None:
            x1, y1, x2, y2, _ = self.drawn_boxes[self.selected_box_idx]
            self.drawn_boxes[self.selected_box_idx] = (x1, y1, x2, y2, class_name)
            self.redraw_canvas()

    def select_class_for_next_draw(self, class_name):
        """Select class for the next box to be drawn."""
        self.current_selected_class = class_name
        # Update all class labels to show which one is selected
        for cls, label in self.class_labels.items():
            if cls == class_name:
                label.config(bg="#404040")  # Highlight selected
            else:
                label.config(bg="#2b2b2b")  # Normal

    def handle_class_shortcut(self, class_name):
        """Handle class shortcut: set for next draw."""
        self.select_class_for_next_draw(class_name)

    def delete_selected_box(self, event):
        """Delete selected box (Delete key)."""
        if self.selected_box_idx is not None and self.drawing_mode == "select":
            self._push_undo()
            self.drawn_boxes.pop(self.selected_box_idx)
            self.selected_box_idx = None
            self.redraw_canvas()

    def undo(self, event):
        """Undo last change."""
        if self.undo_stack:
            self.drawn_boxes = self.undo_stack.pop()
            self.redraw_canvas()

    def _push_undo(self):
        """Push current state to undo stack."""
        if len(self.undo_stack) > 20:
            self.undo_stack.pop(0)
        self.undo_stack.append([box[:] for box in self.drawn_boxes])

    def on_listbox_select(self, event):
        """Handle image selection from listbox."""
        selection = self.image_listbox.curselection()
        if selection:
            idx = selection[0]
            if idx != self.current_image_idx:
                self.save_current_annotations()
                self.load_image(idx)

    def prev_image(self):
        """Go to previous image."""
        if self.current_image_idx > 0:
            self.save_current_annotations()
            self.load_image(self.current_image_idx - 1)

    def next_image(self):
        """Go to next image."""
        if self.current_image_idx < len(self.image_list) - 1:
            self.save_current_annotations()
            self.load_image(self.current_image_idx + 1)

    def save_current_annotations(self):
        """Save current image annotations."""
        img_path = self.image_list[self.current_image_idx]
        self.annotation_store.annotations[img_path] = []
        for x1, y1, x2, y2, cls_name in self.drawn_boxes:
            class_idx = self.classes.index(cls_name)
            self.annotation_store.add_box(img_path, class_idx, x1, y1, x2, y2)

    def export_yolo(self):
        """Export all annotations in YOLO format."""
        output_dir = filedialog.askdirectory(title="Select Output Folder for YOLO Annotations")
        if not output_dir:
            return

        self.save_current_annotations()
        output_path = Path(output_dir) / "labels"
        output_path.mkdir(parents=True, exist_ok=True)

        for img_path in self.image_list:
            img = Image.open(img_path)
            self.annotation_store.export_yolo(str(output_path), img_path, img.width, img.height)

        messagebox.showinfo("Success", f"YOLO annotations saved to {output_path}")

    def export_coco(self):
        """Export all annotations in COCO format."""
        output_file = filedialog.asksaveasfilename(
            defaultextension=".json",
            filetypes=[("JSON files", "*.json"), ("All files", "*.*")]
        )
        if not output_file:
            return

        self.save_current_annotations()
        img = Image.open(self.image_list[0])
        self.annotation_store.export_coco(output_file, self.image_list, img.width, img.height)
        messagebox.showinfo("Success", f"COCO annotations saved to {output_file}")


if __name__ == "__main__":
    app = AnnotatorApp()
    app.mainloop()
