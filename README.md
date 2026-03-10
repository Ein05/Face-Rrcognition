# 🎯 Face Recognition System

A real-time face recognition system built with **SCRFD** (face detection) and **ArcFace** (face recognition) powered by ONNX Runtime.

---

## 📁 Project Structure

```
Thi_giac_mt/
├── c/
│   └── cConst.py           # Global configuration constants (thresholds, paths, etc.)
├── faces/                  # Known face images, one subfolder per person
├── input_images/           # Input images for recognition
├── models/
│   ├── __init__.py
│   ├── arcface.py          # ArcFace face recognition model
│   └── scrfd.py            # SCRFD face detection model
├── output_images/          # Processed output images
├── service/
│   ├── frame_processor.py  # Per-frame detection and recognition pipeline
│   └── processing.py       # Builds target embeddings from the faces/ directory
├── utils/
│   └── helpers.py          # Helper functions (face crop, similarity, drawing, etc.)
├── weights/                # ONNX model weights (excluded from git)
│   ├── det_10g.onnx        # SCRFD detector weights
│   └── w600k_r50.onnx      # ArcFace recognizer weights
├── load_model.py           # Loads ONNX models into inference sessions
├── run.py                  # Run recognition on a static image
├── run_video.py            # Run real-time recognition via webcam
└── requirements.txt
```

---

## ⚙️ Installation

### 1. Create a virtual environment (recommended)

```bash
python -m venv venv
venv\Scripts\activate
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Download ONNX weights

Place the following `.onnx` files into the `weights/` directory:
- `det_10g.onnx` — SCRFD face detector
- `w600k_r50.onnx` — ArcFace recognizer

---

## 🚀 Usage

### Static image recognition

```bash
python run.py
```

### Real-time webcam recognition

```bash
python run_video.py
```

Press **`q`** to quit.

---

## 👤 Adding New Faces

1. Create a new folder inside `faces/` named after the person:
   ```
   faces/
   └── John_Doe/
       ├── photo1.jpg
       └── photo2.jpg
   ```
2. Add at least 1–3 clear, front-facing photos.
3. Re-run the program — the system will load them automatically.

---

## 🔧 Configuration

Edit parameters in `c/cConst.py`:

| Parameter | Default | Description |
|---|---|---|
| `similarity_thresh` | `0.2` | Cosine similarity threshold for identity matching |
| `confidence_thresh` | `0.4` | Confidence threshold for face detection |
| `max_num` | `0` | Max faces to detect per frame (0 = unlimited) |

---

## 🧠 Models

| Model | Purpose | Backend |
|---|---|---|
| [SCRFD](https://github.com/deepinsight/insightface) | Face Detection | ONNX Runtime |
| [ArcFace (ResNet50)](https://github.com/deepinsight/insightface) | Face Recognition | ONNX Runtime |

---

## 📌 Requirements

- Python 3.8+
- CPU or GPU (CUDA) — defaults to CPU
- Webcam (required for `run_video.py`)
