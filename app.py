from collections import Counter
import base64
import json
import math
import threading
import time
import tkinter as tk
from pathlib import Path
from tkinter import ttk, messagebox

import cv2
import numpy as np

try:
    import ttkbootstrap as tb
    from ttkbootstrap import ttk as modern_ttk
    HAS_THEME = True
except ImportError:
    tb = None
    modern_ttk = ttk
    HAS_THEME = False

try:
    from PIL import Image, ImageTk
    HAS_PIL = True
except ImportError:
    Image = ImageTk = None
    HAS_PIL = False

try:
    from ultralytics import YOLO
    YOLO_IMPORT_ERROR = ""
except Exception as exc:
    YOLO = None
    YOLO_IMPORT_ERROR = str(exc)


# ============================================================
# VISIONFORGE M6 CONFIGURATION
# ============================================================

ROOT_DIR = Path(__file__).resolve().parent
MODEL_PATH = ROOT_DIR / "models" / "visionforge_m5_best.pt"
CALIBRATION_PATH = ROOT_DIR / "calibration.json"

CAMERA_WIDTH = 960
CAMERA_HEIGHT = 540

DISPLAY_INTERVAL_MS = 33
INFERENCE_INTERVAL_3D = 0.25
INFERENCE_INTERVAL_2D = 0.12

MODEL_IMAGE_SIZE = 512
MODEL_CONFIDENCE = 0.30
MAX_DETECTIONS = 20

BGR_COLOURS = [
    (40, 210, 255),
    (80, 220, 100),
    (255, 170, 40),
    (220, 90, 220),
    (70, 220, 230),
    (255, 255, 255),
    (80, 150, 255),
]


# ============================================================
# COLOUR INTELLIGENCE
# ============================================================

def detect_colour(frame, mask):
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    pixels = hsv[mask > 0]

    if len(pixels) < 20:
        return "Unknown"

    pixels = pixels[
        (pixels[:, 1] > 45) &
        (pixels[:, 2] > 40)
    ]

    if len(pixels) < 20:
        return "Unknown"

    hue = int(np.median(pixels[:, 0]))

    if hue <= 8 or hue >= 170:
        return "Red"
    elif hue <= 18:
        return "Orange"
    elif hue <= 34:
        return "Yellow"
    elif hue <= 85:
        return "Green"
    elif hue <= 100:
        return "Cyan"
    elif hue <= 130:
        return "Blue"
    elif hue <= 160:
        return "Purple"

    return "Pink"


# ============================================================
# 2D SHAPE RECOGNITION
# ============================================================

def classify_2d(contour):
    perimeter = cv2.arcLength(contour, True)
    area = cv2.contourArea(contour)

    if perimeter <= 0 or area < 500:
        return None, 0.0

    approx = cv2.approxPolyDP(
        contour,
        0.035 * perimeter,
        True
    )

    vertices = len(approx)

    x, y, width, height = cv2.boundingRect(contour)

    circularity = (
        4 * math.pi * area /
        max(perimeter * perimeter, 1)
    )

    if vertices == 3:
        return "Triangle", 0.90

    if vertices == 4:
        ratio = width / max(height, 1)

        if 0.84 <= ratio <= 1.18:
            return "Square", 0.88

        return "Rectangle", 0.86

    if vertices >= 6 and circularity >= 0.72:
        return "Circle", min(
            0.98,
            0.72 + circularity * 0.25
        )

    return None, 0.0


def contour_to_points(mask):
    contours, _ = cv2.findContours(
        mask,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    if not contours:
        return []

    contour = max(contours, key=cv2.contourArea)

    perimeter = cv2.arcLength(contour, True)

    approx = cv2.approxPolyDP(
        contour,
        max(1.0, perimeter * 0.004),
        True
    )

    return approx.reshape(-1, 2).astype(int).tolist()


# ============================================================
# MAIN APPLICATION
# ============================================================

class VisionForgeM6:

    def __init__(self, root):

        self.root = root

        self.root.title(
            "VISIONARY 6.0 | AI Vision Intelligence"
        )

        self.root.geometry("1450x900")
        self.root.minsize(1120, 720)

        # Camera and worker threads
        self.cap = None
        self.running = False
        self.stop_event = threading.Event()

        self.capture_thread = None
        self.inference_thread = None

        # Shared worker data
        self.lock = threading.Lock()

        self.latest_frame = None
        self.latest_detections = []

        self.latest_mode = "3D Solids"
        self.mode_value = "3D Solids"
        self.confidence_value = MODEL_CONFIDENCE

        self.result_sequence = 0
        self.last_table_sequence = -1

        self.capture_fps = 0.0
        self.inference_fps = 0.0
        self.inference_ms = 0.0

        self.status_message = "SYSTEM READY"

        # Display
        self.photo = None
        self.display_rect = (0, 0, 1, 1)

        # Model
        self.model = None
        self.device = "cpu"
        self.model_status = "Loading model..."

        # Arena calibration
        self.points = []
        self.calibrating = False
        self.H = None

        self.arena_width = tk.StringVar(value="100")
        self.arena_height = tk.StringVar(value="100")

        # Interface state
        self.mode_var = tk.StringVar(value="3D Solids")
        self.conf_var = tk.DoubleVar(value=MODEL_CONFIDENCE)
        self.camera_var = tk.StringVar(value="0")

        self.load_calibration()
        self.load_model()
        self.build_interface()

        self.root.protocol(
            "WM_DELETE_WINDOW",
            self.close
        )

        self.root.after(
            DISPLAY_INTERVAL_MS,
            self.display_loop
        )

    # ========================================================
    # MODEL INITIALISATION
    # ========================================================

    def load_model(self):

        if YOLO is None:
            self.model_status = (
                "Ultralytics import failed: " +
                YOLO_IMPORT_ERROR
            )
            return

        if not MODEL_PATH.exists():
            self.model_status = (
                "Model file not found. "
                "Add best.pt to the models folder."
            )
            return

        try:
            import torch

            if torch.cuda.is_available():
                self.device = 0
                gpu = torch.cuda.get_device_name(0)
                self.model_status = (
                    "GPU READY: " + gpu
                )
            else:
                self.device = "cpu"
                self.model_status = (
                    "CUDA unavailable — using CPU"
                )

            self.model = YOLO(str(MODEL_PATH))

            # Avoid using FP16 on CPU.
            if self.device == 0:
                self.model_status += " | FP16 enabled"

        except Exception as exc:
            self.model = None
            self.model_status = (
                "Model loading failed: " + str(exc)
            )

    # ========================================================
    # USER INTERFACE
    # ========================================================

    def build_interface(self):

        self.root.configure(bg="#0b1020")

        style = modern_ttk.Style()

        if not HAS_THEME:
            try:
                style.theme_use("clam")
            except Exception:
                pass

            style.configure(
                ".",
                background="#111827",
                foreground="#e5e7eb",
                fieldbackground="#1f2937",
                font=("Segoe UI", 10)
            )

            style.configure(
                "TButton",
                background="#253449",
                foreground="#ffffff",
                padding=8
            )

            style.configure(
                "TLabel",
                background="#111827",
                foreground="#e5e7eb"
            )

            style.configure(
                "TLabelframe",
                background="#111827",
                foreground="#57d9ff"
            )

            style.configure(
                "TLabelframe.Label",
                background="#111827",
                foreground="#57d9ff"
            )

        main = modern_ttk.Frame(
            self.root,
            padding=12
        )

        main.pack(
            fill="both",
            expand=True
        )

        # ---------------- HEADER ----------------

        header = modern_ttk.Frame(main)
        header.pack(fill="x", pady=(0, 12))

        modern_ttk.Label(
            header,
            text="VISIONARY",
            font=("Segoe UI", 23, "bold")
        ).pack(side="left")

        modern_ttk.Label(
            header,
            text="M6  / NYRC AI VISION CHALLENGE",
            font=("Segoe UI", 10)
        ).pack(side="left", padx=15, pady=9)

        self.header_status = modern_ttk.Label(
            header,
            text="● OFFLINE",
            font=("Segoe UI", 10, "bold")
        )

        self.header_status.pack(
            side="right",
            padx=8
        )

        # ---------------- MAIN LAYOUT ----------------

        body = modern_ttk.Frame(main)
        body.pack(fill="both", expand=True)

        self.left = modern_ttk.Frame(body)
        self.left.pack(
            side="left",
            fill="both",
            expand=True
        )

        self.sidebar = modern_ttk.Frame(
            body,
            width=340
        )

        self.sidebar.pack(
            side="right",
            fill="y",
            padx=(12, 0)
        )

        self.sidebar.pack_propagate(False)

        # ---------------- CAMERA ----------------

        camera_card = modern_ttk.LabelFrame(
            self.left,
            text="LIVE VISION FEED",
            padding=7
        )

        camera_card.pack(
            fill="both",
            expand=True
        )

        self.canvas = tk.Canvas(
            camera_card,
            background="#080e19",
            highlightthickness=0
        )

        self.canvas.pack(
            fill="both",
            expand=True
        )

        self.canvas.bind(
            "<Button-1>",
            self.canvas_click
        )

        # ---------------- CAMERA CONTROLS ----------------

        controls = modern_ttk.LabelFrame(
            self.left,
            text="CAMERA CONTROL",
            padding=10
        )

        controls.pack(
            fill="x",
            pady=(10, 0)
        )

        modern_ttk.Label(
            controls,
            text="Device"
        ).pack(side="left", padx=(0, 5))

        modern_ttk.Entry(
            controls,
            textvariable=self.camera_var,
            width=5
        ).pack(side="left", padx=5)

        self.start_button = modern_ttk.Button(
            controls,
            text="START CAMERA",
            command=self.start_camera
        )

        self.start_button.pack(
            side="left",
            padx=5
        )

        self.stop_button = modern_ttk.Button(
            controls,
            text="STOP",
            command=self.stop_camera
        )

        self.stop_button.pack(
            side="left",
            padx=5
        )

        modern_ttk.Label(
            controls,
            text="Detection mode"
        ).pack(side="left", padx=(20, 5))

        self.mode_box = modern_ttk.Combobox(
            controls,
            textvariable=self.mode_var,
            values=["3D Solids", "2D Shapes"],
            width=15,
            state="readonly"
        )

        self.mode_box.pack(side="left")

        self.mode_box.bind(
            "<<ComboboxSelected>>",
            self.change_mode
        )

        # ---------------- RIGHT SIDEBAR ----------------

        self.make_system_card()
        self.make_model_card()
        self.make_calibration_card()
        self.make_metrics_card() 

        # ---------------- DETECTION TABLE ----------------

        table_card = modern_ttk.LabelFrame(
            main,
            text="LIVE DETECTION REGISTER",
            padding=8
        )

        table_card.pack(
            fill="x",
            pady=(12, 0)
        )

        columns = (
            "shape",
            "colour",
            "confidence",
            "x",
            "y"
        )

        self.table = modern_ttk.Treeview(
            table_card,
            columns=columns,
            show="headings",
            height=5
        )

        headings = {
            "shape": "DETECTED OBJECT",
            "colour": "COLOUR",
            "confidence": "CONFIDENCE",
            "x": "ARENA X (CM)",
            "y": "ARENA Y (CM)"
        }

        widths = {
            "shape": 240,
            "colour": 170,
            "confidence": 150,
            "x": 150,
            "y": 150
        }

        for col in columns:

            self.table.heading(
                col,
                text=headings[col]
            )

            self.table.column(
                col,
                width=widths[col],
                anchor="center"
            )

        self.table.pack(fill="x")

    # ========================================================
    # SIDEBAR CARDS
    # ========================================================

    def make_system_card(self):

        card = modern_ttk.LabelFrame(
            self.sidebar,
            text="SYSTEM STATUS",
            padding=12
        )

        card.pack(fill="x", pady=(0, 10))

        self.status_label = modern_ttk.Label(
            card,
            text="Ready to initialise.",
            wraplength=300
        )

        self.status_label.pack(anchor="w")

    def make_model_card(self):

        card = modern_ttk.LabelFrame(
            self.sidebar,
            text="M5 AI ENGINE",
            padding=12
        )

        card.pack(fill="x", pady=(0, 10))

        self.model_label = modern_ttk.Label(
            card,
            text=self.model_status,
            wraplength=300
        )

        self.model_label.pack(anchor="w")

        modern_ttk.Label(
            card,
            text="Detection confidence"
        ).pack(anchor="w", pady=(12, 3))

        slider = modern_ttk.Scale(
            card,
            from_=0.10,
            to=0.80,
            variable=self.conf_var,
            command=self.change_confidence,
            orient="horizontal"
        )

        slider.pack(fill="x")

    def make_calibration_card(self):

        card = modern_ttk.LabelFrame(
            self.sidebar,
            text="ARENA INTELLIGENCE",
            padding=12
        )

        card.pack(fill="x", pady=(0, 10))

        modern_ttk.Label(
            card,
            text="Arena dimensions (cm)"
        ).pack(anchor="w")

        row = modern_ttk.Frame(card)
        row.pack(fill="x", pady=6)

        modern_ttk.Label(
            row,
            text="Width"
        ).pack(side="left")

        modern_ttk.Entry(
            row,
            textvariable=self.arena_width,
            width=8
        ).pack(side="left", padx=5)

        modern_ttk.Label(
            row,
            text="Height"
        ).pack(side="left", padx=(10, 0))

        modern_ttk.Entry(
            row,
            textvariable=self.arena_height,
            width=8
        ).pack(side="left", padx=5)

        modern_ttk.Button(
            card,
            text="CALIBRATE ARENA",
            command=self.begin_calibration
        ).pack(fill="x", pady=(6, 4))

        modern_ttk.Button(
            card,
            text="CLEAR CALIBRATION",
            command=self.cancel_calibration
        ).pack(fill="x")

        self.cal_label = modern_ttk.Label(
            card,
            text=self.calibration_text(),
            wraplength=300
        )

        self.cal_label.pack(anchor="w", pady=(8, 0))

        modern_ttk.Label(
            card,
            text=(
                "Click: top-left, top-right, "
                "bottom-right, bottom-left."
            ),
            wraplength=300
        ).pack(anchor="w", pady=(5, 0))

    def make_metrics_card(self):

        card = modern_ttk.LabelFrame(
            self.sidebar,
            text="PERFORMANCE MONITOR",
            padding=12
        )

        card.pack(fill="x", pady=(0, 10))

        self.object_metric = modern_ttk.Label(
            card,
            text="OBJECTS DETECTED     0"
        )

        self.object_metric.pack(anchor="w", pady=4)

        self.camera_metric = modern_ttk.Label(
            card,
            text="CAMERA FPS               --"
        )

        self.camera_metric.pack(anchor="w", pady=4)

        self.inference_metric = modern_ttk.Label(
            card,
            text="AI INFERENCE FPS      --"
        )

        self.inference_metric.pack(anchor="w", pady=4)

        self.latency_metric = modern_ttk.Label(
            card,
            text="INFERENCE LATENCY   --"
        )

        self.latency_metric.pack(anchor="w", pady=4)

        modern_ttk.Label(
            card,
            text=(
                "Arena X/Y represents the calibrated "
                "visible plane, not true depth."
            ),
            wraplength=300
        ).pack(anchor="w", pady=(8, 0))

    # ========================================================
    # CALIBRATION
    # ========================================================

    def calibration_text(self):

        if self.H is not None:
            return "● ARENA CALIBRATED"

        return "○ ARENA NOT CALIBRATED"

    def load_calibration(self):

        if not CALIBRATION_PATH.exists():
            return

        try:
            data = json.loads(
                CALIBRATION_PATH.read_text(
                    encoding="utf-8"
                )
            )

            matrix = np.asarray(
                data["homography"],
                dtype=np.float64
            )

            if matrix.shape == (3, 3):
                self.H = matrix

                self.arena_width.set(
                    str(data.get("width_cm", 100))
                )

                self.arena_height.set(
                    str(data.get("height_cm", 100))
                )

        except Exception:
            self.H = None

    def save_calibration(self):

        width = float(self.arena_width.get())
        height = float(self.arena_height.get())

        data = {
            "homography": self.H.tolist(),
            "width_cm": width,
            "height_cm": height
        }

        CALIBRATION_PATH.write_text(
            json.dumps(data, indent=2),
            encoding="utf-8"
        )

    def map_arena(self, x, y):

        with self.lock:
            H = (
                self.H.copy()
                if self.H is not None
                else None
            )

        if H is None:
            return None

        point = H @ np.array(
            [x, y, 1.0],
            dtype=np.float64
        )

        if abs(point[2]) < 1e-9:
            return None

        return (
            float(point[0] / point[2]),
            float(point[1] / point[2])
        )

    def begin_calibration(self):

        with self.lock:
            frame_available = (
                self.latest_frame is not None
            )

        if not frame_available:
            messagebox.showinfo(
                "Calibration",
                "Start the camera first."
            )
            return

        try:
            width = float(self.arena_width.get())
            height = float(self.arena_height.get())

            if width <= 0 or height <= 0:
                raise ValueError

        except ValueError:
            messagebox.showerror(
                "Calibration",
                "Enter positive arena dimensions."
            )
            return

        self.points = []
        self.calibrating = True

        self.status_label.configure(
            text="Calibration: select corner 1 of 4."
        )

        self.cal_label.configure(
            text="Selected 0 / 4 corners."
        )

    def cancel_calibration(self):

        self.calibrating = False
        self.points = []

        self.cal_label.configure(
            text=self.calibration_text()
        )

    def canvas_click(self, event):

        if not self.calibrating:
            return

        ox, oy, dw, dh = self.display_rect

        if not (
            ox <= event.x <= ox + dw and
            oy <= event.y <= oy + dh
        ):
            return

        with self.lock:

            if self.latest_frame is None:
                return

            frame_shape = self.latest_frame.shape

        frame_h, frame_w = frame_shape[:2]

        px = (
            (event.x - ox) *
            frame_w / dw
        )

        py = (
            (event.y - oy) *
            frame_h / dh
        )

        self.points.append([px, py])

        count = len(self.points)

        self.cal_label.configure(
            text=f"Selected {count} / 4 corners."
        )

        if count == 4:
            self.finish_calibration()

    def finish_calibration(self):

        try:
            width = float(self.arena_width.get())
            height = float(self.arena_height.get())

            source = np.asarray(
                self.points,
                dtype=np.float32
            )

            destination = np.asarray(
                [
                    [0, 0],
                    [width, 0],
                    [width, height],
                    [0, height]
                ],
                dtype=np.float32
            )

            matrix = cv2.getPerspectiveTransform(
                source,
                destination
            )

            if not np.isfinite(matrix).all():
                raise ValueError(
                    "Invalid calibration matrix."
                )

            with self.lock:
                self.H = matrix

            self.save_calibration()

            self.calibrating = False

            self.cal_label.configure(
                text=self.calibration_text()
            )

            self.status_label.configure(
                text="Arena calibration saved."
            )

        except Exception as exc:

            messagebox.showerror(
                "Calibration failed",
                str(exc)
            )

            self.calibrating = False

    # ========================================================
    # DETECTION: 2D
    # ========================================================

    def detect_2d(self, frame):

        hsv = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2HSV
        )

        mask = cv2.inRange(
            hsv,
            np.array([0, 45, 35]),
            np.array([179, 255, 255])
        )

        kernel = np.ones(
            (5, 5),
            np.uint8
        )

        mask = cv2.morphologyEx(
            mask,
            cv2.MORPH_OPEN,
            kernel
        )

        mask = cv2.morphologyEx(
            mask,
            cv2.MORPH_CLOSE,
            kernel
        )

        contours, _ = cv2.findContours(
            mask,
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE
        )

        records = []

        minimum_area = max(
            500,
            frame.shape[0] *
            frame.shape[1] * 0.0005
        )

        for contour in contours:

            if cv2.contourArea(contour) < minimum_area:
                continue

            shape, confidence = classify_2d(
                contour
            )

            if shape is None:
                continue

            x, y, w, h = cv2.boundingRect(
                contour
            )

            object_mask = np.zeros(
                frame.shape[:2],
                dtype=np.uint8
            )

            cv2.drawContours(
                object_mask,
                [contour],
                -1,
                255,
                -1
            )

            records.append({
                "shape": shape,
                "colour": detect_colour(
                    frame,
                    object_mask
                ),
                "confidence": confidence,
                "bbox": (x, y, x + w, y + h),
                "polygon": contour_to_points(
                    object_mask
                ),
                "xy": self.map_arena(
                    x + w / 2,
                    y + h
                )
            })

        return records

    # ========================================================
    # DETECTION: 3D
    # ========================================================

    def detect_3d(self, frame):

        if self.model is None:
            return []

        results = self.model.predict(
            source=frame,
            imgsz=MODEL_IMAGE_SIZE,
            conf=float(self.confidence_value),
            device=self.device,
            half=(self.device == 0),
            retina_masks=False,
            max_det=MAX_DETECTIONS,
            verbose=False
        )

        result = results[0]

        if result.boxes is None:
            return []

        height, width = frame.shape[:2]

        records = []

        for index, box in enumerate(result.boxes):

            x1, y1, x2, y2 = map(
                int,
                box.xyxy[0].detach().cpu().tolist()
            )

            class_id = int(
                box.cls[0].item()
            )

            confidence = float(
                box.conf[0].item()
            )

            names = result.names

            if isinstance(names, dict):
                shape = names[class_id]
            else:
                shape = names[class_id]

            instance_mask = np.zeros(
                (height, width),
                dtype=np.uint8
            )

            if (
                result.masks is not None and
                index < len(result.masks.data)
            ):

                raw_mask = (
                    result.masks.data[index]
                    .detach()
                    .cpu()
                    .numpy()
                )

                instance_mask = cv2.resize(
                    (raw_mask > 0.5).astype(
                        np.uint8
                    ) * 255,
                    (width, height),
                    interpolation=cv2.INTER_NEAREST
                )

            if not np.any(instance_mask):

                instance_mask[
                    max(0, y1):min(height, y2),
                    max(0, x1):min(width, x2)
                ] = 255

            records.append({
                "shape": str(shape).title(),
                "colour": detect_colour(
                    frame,
                    instance_mask
                ),
                "confidence": confidence,
                "bbox": (x1, y1, x2, y2),
                "polygon": contour_to_points(
                    instance_mask
                ),
                "xy": self.map_arena(
                    (x1 + x2) / 2,
                    y2
                )
            })

        return records

    # ========================================================
    # CAMERA THREAD
    # ========================================================

    def capture_loop(self, camera):

        frame_count = 0
        fps_start = time.perf_counter()

        try:

            while not self.stop_event.is_set():

                success, frame = camera.read()

                if not success:
                    self.stop_event.wait(0.01)
                    continue

                with self.lock:
                    self.latest_frame = frame

                frame_count += 1

                elapsed = (
                    time.perf_counter() - fps_start
                )

                if elapsed >= 1.0:

                    fps = frame_count / elapsed

                    with self.lock:
                        self.capture_fps = fps

                    frame_count = 0
                    fps_start = time.perf_counter()

        finally:

            try:
                camera.release()
            except Exception:
                pass

    # ========================================================
    # INFERENCE THREAD
    # ========================================================

    def inference_loop(self):

        while not self.stop_event.is_set():

            started = time.perf_counter()

            with self.lock:

                if self.latest_frame is None:
                    frame = None
                else:
                    frame = self.latest_frame.copy()

                mode = self.mode_value
                confidence = self.confidence_value

            if frame is None:
                self.stop_event.wait(0.03)
                continue

            try:

                if mode == "2D Shapes":

                    records = self.detect_2d(
                        frame
                    )

                elif self.model is not None:

                    records = self.detect_3d(
                        frame
                    )

                else:

                    records = []

                latency = (
                    time.perf_counter() - started
                ) * 1000

                inference_fps = (
                    1000.0 / latency
                    if latency > 0
                    else 0
                )

                with self.lock:

                    self.latest_detections = records

                    self.inference_ms = latency
                    self.inference_fps = inference_fps

                    self.latest_mode = mode
                    self.result_sequence += 1

                    if mode == "3D Solids" and self.model is None:
                        self.status_message = (
                            "M5 model unavailable. Check "
                            "Ultralytics and model weights."
                        )
                    else:
                        self.status_message = (
                            f"{mode}: {len(records)} object(s)"
                        )

            except Exception as exc:

                with self.lock:
                    self.status_message = (
                        "Inference error: " + str(exc)
                    )

            interval = (
                INFERENCE_INTERVAL_2D
                if mode == "2D Shapes"
                else INFERENCE_INTERVAL_3D
            )

            elapsed = (
                time.perf_counter() - started
            )

            self.stop_event.wait(
                max(0.005, interval - elapsed)
            )

    # ========================================================
    # DRAWING
    # ========================================================

    def draw_detections(self, frame, records):

        overlay = frame.copy()

        for index, item in enumerate(records):

            x1, y1, x2, y2 = item["bbox"]

            colour = BGR_COLOURS[
                index % len(BGR_COLOURS)
            ]

            polygon = item["polygon"]

            if polygon:

                polygon_array = np.asarray(
                    polygon,
                    dtype=np.int32
                ).reshape(-1, 1, 2)

                cv2.fillPoly(
                    overlay,
                    [polygon_array],
                    colour
                )

                cv2.polylines(
                    frame,
                    [polygon_array],
                    True,
                    colour,
                    2
                )

            cv2.rectangle(
                frame,
                (x1, y1),
                (x2, y2),
                colour,
                2
            )

            label = (
                f'{item["colour"]} '
                f'{item["shape"]} '
                f'{item["confidence"]:.0%}'
            )

            cv2.putText(
                frame,
                label,
                (x1, max(22, y1 - 8)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.58,
                colour,
                2,
                cv2.LINE_AA
            )

            xy = item["xy"]

            if xy is not None:

                location = (
                    f"X:{xy[0]:.1f} "
                    f"Y:{xy[1]:.1f} cm"
                )

            else:

                location = "X/Y: calibrate arena"

            cv2.putText(
                frame,
                location,
                (x1, min(frame.shape[0] - 8, y2 + 22)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.50,
                (255, 255, 255),
                2
            )

        cv2.addWeighted(
            overlay,
            0.18,
            frame,
            0.82,
            0,
            frame
        )

        if self.calibrating:

            for index, point in enumerate(self.points):

                px, py = map(int, point)

                cv2.circle(
                    frame,
                    (px, py),
                    8,
                    (0, 255, 255),
                    -1
                )

                cv2.putText(
                    frame,
                    str(index + 1),
                    (px + 10, py - 10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 255, 255),
                    2
                )

        return frame

    # ========================================================
    # DISPLAY THREAD / UI REFRESH
    # ========================================================

    def show_frame(self, frame):

        canvas_w = max(
            self.canvas.winfo_width(),
            2
        )

        canvas_h = max(
            self.canvas.winfo_height(),
            2
        )

        frame_h, frame_w = frame.shape[:2]

        scale = min(
            canvas_w / frame_w,
            canvas_h / frame_h
        )

        display_w = max(
            1,
            int(frame_w * scale)
        )

        display_h = max(
            1,
            int(frame_h * scale)
        )

        resized = cv2.resize(
            frame,
            (display_w, display_h),
            interpolation=cv2.INTER_AREA
        )

        rgb = cv2.cvtColor(
            resized,
            cv2.COLOR_BGR2RGB
        )

        if HAS_PIL:

            image = Image.fromarray(rgb)

            self.photo = ImageTk.PhotoImage(
                image
            )

        else:

            success, encoded = cv2.imencode(
                ".png",
                rgb
            )

            if not success:
                return

            data = base64.b64encode(
                encoded.tobytes()
            ).decode("ascii")

            self.photo = tk.PhotoImage(
                data=data,
                format="png"
            )

        ox = (canvas_w - display_w) // 2
        oy = (canvas_h - display_h) // 2

        self.display_rect = (
            ox,
            oy,
            display_w,
            display_h
        )

        self.canvas.delete("all")

        self.canvas.create_image(
            ox,
            oy,
            anchor="nw",
            image=self.photo
        )

    # ========================================================
    # DETECTION TABLE
    # ========================================================

    def update_table(self, records):

        self.table.delete(
            *self.table.get_children()
        )

        for item in records:

            xy = item["xy"]

            if xy is None:
                x_text = "—"
                y_text = "—"
            else:
                x_text = f"{xy[0]:.1f}"
                y_text = f"{xy[1]:.1f}"

            self.table.insert(
                "",
                "end",
                values=(
                    item["shape"],
                    item["colour"],
                    f'{item["confidence"]:.1%}',
                    x_text,
                    y_text
                )
            )

        self.object_metric.configure(
            text=f"OBJECTS DETECTED     {len(records)}"
        )

    # ========================================================
    # MAIN DISPLAY LOOP
    # ========================================================

    def display_loop(self):

        if not self.root.winfo_exists():
            return

        with self.lock:

            if self.latest_frame is not None:
                frame = self.latest_frame.copy()
            else:
                frame = None

            records = list(
                self.latest_detections
            )

            sequence = self.result_sequence

            camera_fps = self.capture_fps
            inference_fps = self.inference_fps
            latency = self.inference_ms

            status = self.status_message

        if frame is not None:

            frame = self.draw_detections(
                frame,
                records
            )

            self.show_frame(frame)

            self.header_status.configure(
                text="● LIVE",
            )

        else:

            self.header_status.configure(
                text="● OFFLINE"
            )

        if sequence != self.last_table_sequence:

            self.update_table(records)

            self.last_table_sequence = sequence

        self.status_label.configure(
            text=status
        )

        self.model_label.configure(
            text=self.model_status
        )

        self.camera_metric.configure(
            text=f"CAMERA FPS               {camera_fps:.1f}"
        )

        self.inference_metric.configure(
            text=f"AI INFERENCE FPS      {inference_fps:.1f}"
        )

        self.latency_metric.configure(
            text=f"INFERENCE LATENCY   {latency:.0f} ms"
        )

        self.root.after(
            DISPLAY_INTERVAL_MS,
            self.display_loop
        )

    # ========================================================
    # CAMERA CONTROL
    # ========================================================

    def start_camera(self):

        if self.running:
            return

        try:
            camera_index = int(
                self.camera_var.get()
            )

        except ValueError:
            messagebox.showerror(
                "Camera",
                "Camera index must be a number."
            )
            return

        camera = cv2.VideoCapture(
            camera_index,
            cv2.CAP_DSHOW
        )

        if not camera.isOpened():

            camera.release()

            camera = cv2.VideoCapture(
                camera_index
            )

        if not camera.isOpened():

            camera.release()

            messagebox.showerror(
                "Camera",
                "Could not open the selected camera."
            )

            return

        camera.set(
            cv2.CAP_PROP_FRAME_WIDTH,
            CAMERA_WIDTH
        )

        camera.set(
            cv2.CAP_PROP_FRAME_HEIGHT,
            CAMERA_HEIGHT
        )

        camera.set(
            cv2.CAP_PROP_BUFFERSIZE,
            1
        )

        self.cap = camera
        self.running = True

        self.stop_event.clear()

        with self.lock:

            self.latest_frame = None
            self.latest_detections = []

            self.capture_fps = 0.0
            self.inference_fps = 0.0
            self.inference_ms = 0.0

        self.capture_thread = threading.Thread(
            target=self.capture_loop,
            args=(camera,),
            daemon=True
        )

        self.inference_thread = threading.Thread(
            target=self.inference_loop,
            daemon=True
        )

        self.capture_thread.start()
        self.inference_thread.start()

        self.status_label.configure(
            text="Camera connected. AI workers started."
        )

    def stop_camera(self):

        if not self.running:
            return

        self.running = False

        self.stop_event.set()

        if self.capture_thread is not None:
            self.capture_thread.join(timeout=1.5)

        if self.inference_thread is not None:
            self.inference_thread.join(timeout=1.5)

        # Release as a fallback if a camera driver remains blocked.
        if self.cap is not None:

            try:
                self.cap.release()
            except Exception:
                pass

            self.cap = None

        self.capture_thread = None
        self.inference_thread = None

        with self.lock:

            self.latest_frame = None
            self.latest_detections = []

        self.canvas.delete("all")

        self.status_label.configure(
            text="Camera stopped."
        )

        self.header_status.configure(
            text="● OFFLINE"
        )

    # ========================================================
    # CONTROL EVENTS
    # ========================================================

    def change_mode(self, event=None):

        self.mode_value = self.mode_var.get()

        with self.lock:

            self.latest_detections = []
            self.result_sequence += 1

    def change_confidence(self, value):

        try:
            self.confidence_value = float(value)
        except ValueError:
            pass

    def close(self):

        self.stop_camera()

        self.root.destroy()


# ============================================================
# APPLICATION ENTRY POINT
# ============================================================

if __name__ == "__main__":

    if HAS_THEME:

        root = tb.Window(
            title="VISIONFORGE M6",
            themename="cyborg",
            size=(1450, 900)
        )

    else:

        root = tk.Tk()

    application = VisionForgeM6(root)

    root.mainloop()
