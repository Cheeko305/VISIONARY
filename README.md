# VISIONARY
### Real-Time AI-Powered Shape, Object & Colour Recognition System

VISIONARY is an AI-powered computer vision system designed to detect, classify, and analyse geometric objects in a controlled arena using a live camera feed and deep learning.

The system integrates YOLOv8 instance segmentation, OpenCV-based image processing, colour analysis, and arena calibration to deliver real-time object information through an integrated desktop application.

---

## Key Features

- **Real-Time Object Detection:** Detects multiple objects simultaneously through a live camera feed.
- **3D Shape Recognition:** Recognises seven trained object classes:
  - Cone
  - Cube
  - Cuboid
  - Cylinder
  - Prism
  - Pyramid
  - Sphere
- **2D Shape Recognition:** Detects circles, triangles, squares, and rectangles using image processing.
- **Colour Detection:** Analyses object regions using HSV colour-space processing.
- **Instance Segmentation:** Identifies individual object instances, including multiple objects belonging to the same class.
- **Class-Wise Object Counting:** Displays the number of detected objects of each shape in the current frame.
- **Bounding Box Detection:** Provides the location of detected objects in the camera image.
- **Confidence Scores:** Displays the model's confidence score for each detection.
- **Arena Calibration:** Maps detected object positions to arena coordinates.

---

## Technology Stack

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| OpenCV | Image processing and camera handling |
| Ultralytics YOLOv8 | Object detection and segmentation |
| PyTorch | Deep learning framework |
| NumPy | Numerical operations |
| Tkinter / ttkbootstrap | Desktop application interface |
| Pillow | Image display and processing |

---

## AI Model

VISIONARY uses a custom-trained **YOLOv8 Nano Segmentation (YOLOv8n-seg)** model.

The model was trained to recognise seven classes of 3D geometric objects using a custom annotated dataset.

### Training Dataset

| Dataset Split | Images |
|---|---:|
| Training | 537 |
| Validation | 153 |
| Testing | 77 |
| **Total** | **767** |

**Total annotated instances:** 959

### Model Validation Performance

| Metric | Result |
|---|---:|
| Box Precision | 92.77% |
| Box Recall | 91.91% |
| Box mAP50 | 94.32% |
| Box mAP50-95 | 92.66% |
| Mask mAP50 | 94.01% |
| Mask mAP50-95 | 90.68% |

*These figures represent validation performance and do not guarantee identical accuracy in every live environment.*

---

## System Architecture

VISIONARY combines multiple computer vision components into an integrated pipeline:

1. **Camera Input:** Captures live frames from the camera.
2. **Image Processing:** Prepares frames for object recognition.
3. **3D Recognition:** YOLOv8-seg identifies objects and generates instance masks.
4. **2D Recognition:** OpenCV contour processing identifies 2D geometric shapes.
5. **Colour Analysis:** HSV-based processing estimates the colour of detected objects.
6. **Coordinate Mapping:** Arena calibration maps image positions to arena coordinates.
7. **Object Counting:** Groups current detections by class and calculates simultaneous counts.
8. **Visualisation:** Displays detections, coordinates, confidence scores, and metrics in the desktop interface.

---

## Installation

### 1. Clone the Repository

```bash
git clone https://github.com/Cheeko305/VISIONARY.git
cd VISIONARY
```

### 2. Create a Virtual Environment

```bash
python -m venv .venv
```

Activate it on Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

### 3. Install Dependencies

```bash
pip install ultralytics opencv-python numpy pillow ttkbootstrap
```

Install a compatible PyTorch build for your system. For NVIDIA GPU acceleration, use the installation command recommended by the [official PyTorch installation selector](https://pytorch.org/get-started/locally/).

### 4. Add the Trained Model

Place the trained model weights in:

```text
models/
└── visionforge_m5_best.pt
```

Ensure the model path matches the path configured in the application.

### 5. Run the Application

```bash
python app.py
```

---

## Hardware Requirements

VISIONARY uses a camera as its visual input and supports inference using either CPU or a compatible NVIDIA GPU.

GPU acceleration depends on the installed PyTorch build, NVIDIA drivers, and CUDA compatibility.

---

## Project Structure

```text
VISIONARY/
│
├── app.py
│
├── models/
│   └── visionforge_m5_best.pt
│
├── README.md
├── .gitignore
└── requirements.txt
```

*Additional folders may be present depending on the local project version.*

---

## Limitations

- Object recognition depends on lighting, camera quality, object visibility, and model accuracy.
- Overlapping objects can reduce detection accuracy.
- Colour estimation can be affected by lighting and reflections.
- Arena coordinates are estimated using camera calibration.
- A single RGB camera does not provide reliable true depth measurements or information about hidden object geometry.

---

## Project Goals

VISIONARY demonstrates how deep learning and traditional computer vision techniques can work together to create a real-time object recognition and analysis system.

The project integrates custom model training, instance segmentation, image processing, geometric analysis, and live visualisation into a unified application.

---

## Acknowledgements

- [Ultralytics](https://ultralytics.com/) — YOLO framework
- [OpenCV](https://opencv.org/) — Computer vision library
- [PyTorch](https://pytorch.org/) — Deep learning framework

---

**VISIONARY — See. Recognise. Analyse.**

*An AI-powered computer vision project.*
