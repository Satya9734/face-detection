# Real-Time Face Detection and Recognition System for Access Control

A real-time face detection and recognition system built for secure access control, featuring edge-preserving noise removal, adaptive lighting correction, deep 512-D FaceNet embeddings, and an automated audit log.

## Architecture & Pipeline

1. **Image Preprocessing (`src/preprocessing.py`)**:
   - **Noise Removal**: Edge-preserving Bilateral Filter (`cv2.bilateralFilter`) to suppress camera sensor noise while keeping facial contours sharp (also supports Gaussian and Non-Local Means).
   - **Lighting Correction**:
     - **Adaptive Gamma Correction** on HSV luminance to normalize dark or overexposed frames.
     - **CLAHE in LAB Color Space** on the L-channel to correct uneven illumination and shadows without distorting skin tones.
2. **Face Detection (`src/detector.py`)**:
   - Supports **MTCNN** (accurate multi-stage CNN detector) and **Haar Cascade** (`--backend haar`) for ultra-fast CPU inference.
3. **Face Recognition & Access Control (`src/recognizer.py`)**:
   - Extracts L2-normalized 512-D embeddings using `InceptionResnetV1` pretrained on VGGFace2 (`facenet-pytorch`).
   - Matches against enrolled authorized identities using cosine similarity fusion (centroid + gallery max-match).
   - Grants access (`ACCESS GRANTED`) when similarity >= threshold (default `0.65`) and denies unknown/intruder faces (`ACCESS DENIED`).
   - Logs all access events to `logs/access_log.csv`.

## Project Structure

```
├── app.py                          # Real-time webcam / video / demo access control app
├── requirements.txt                # Python dependencies
├── src/
│   ├── preprocessing.py            # Bilateral denoising + Adaptive Gamma + CLAHE
│   ├── detector.py                 # MTCNN & Haar Cascade face detector
│   └── recognizer.py               # FaceNet 512-D embeddings, DB & CSV audit logger
├── scripts/
│   └── prepare_and_evaluate.py     # LFW dataset loader, enrollment & benchmark suite
├── data/                           # Access control DB (access_db.pkl) & LFW demo probes
├── results/                        # Generated plots, evaluation report & demo video
└── logs/                           # Access audit logs (access_log.csv)
```

## Quick Start

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Download LFW Dataset, Enroll Users & Run Evaluation
```bash
python scripts/prepare_and_evaluate.py
```
This automatically downloads **Labeled Faces in the Wild (LFW)** via `scikit-learn`, enrolls authorized personnel into `data/access_db.pkl`, holds out test probes + unknown intruders, and generates benchmark plots in `results/`.

### 3. Run Real-Time Access Control

**Option A: Demo Simulation (works even without a webcam)**
```bash
python app.py --demo
```
(Add `--no-gui` to render `results/demo_access_control.mp4` headlessly.)

**Option B: Live Webcam Feed**
```bash
python app.py --source 0
```
- Press **`Q`** to quit
- Press **`P`** to toggle lighting & noise preprocessing ON/OFF live
- Press **`S`** to save an annotated snapshot to `results/`

**Option C: Enroll Yourself via Webcam (or Image Folder)**
```bash
python app.py --enroll "Your Name" --role "Admin" --samples 10
# Or from a folder of photos:
python app.py --enroll "Your Name" --role "Admin" --images-dir path/to/photos
```
