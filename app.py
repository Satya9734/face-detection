"""Real-Time Face Detection and Recognition System for Access Control."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np

from src.detector import FaceDetector
from src.preprocessing import preprocess_frame
from src.recognizer import AccessDecision, FaceRecognizer


def draw_hud(
    frame: np.ndarray,
    detections_and_decisions: list[tuple[tuple[int, int, int, int], AccessDecision]],
    fps: float,
    preproc_enabled: bool,
    status_banner: str = "",
) -> np.ndarray:
    """Render access-control bounding boxes, clearance badges, and system HUD."""
    vis = frame.copy()
    h, w = vis.shape[:2]

    # Top status bar
    cv2.rectangle(vis, (0, 0), (w, 38), (25, 25, 30), -1)
    mode_txt = "PREPROC: ON (Bilateral+Gamma+CLAHE)" if preproc_enabled else "PREPROC: OFF"
    header = f"ACCESS CONTROL SYSTEM | FPS: {fps:.1f} | {mode_txt}"
    cv2.putText(vis, header, (12, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (235, 235, 235), 1, cv2.LINE_AA)

    for (x1, y1, x2, y2), dec in detections_and_decisions:
        color = (40, 210, 60) if dec.granted else (35, 45, 235)
        cv2.rectangle(vis, (x1, y1), (x2, y2), color, 2)

        badge = f"ACCESS GRANTED | {dec.identity} ({dec.role})" if dec.granted else "ACCESS DENIED | UNKNOWN"
        conf_txt = f"Similarity: {dec.similarity:.2f} (Thr: {dec.threshold:.2f})"

        label_y = max(58, y1 - 10)
        cv2.rectangle(vis, (x1, label_y - 36), (max(x2, x1 + 270), label_y + 4), color, -1)
        cv2.putText(vis, badge, (x1 + 6, label_y - 18), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(vis, conf_txt, (x1 + 6, label_y - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (245, 245, 245), 1, cv2.LINE_AA)

    if status_banner:
        cv2.rectangle(vis, (0, h - 30), (w, h), (20, 20, 20), -1)
        cv2.putText(vis, status_banner, (12, h - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (180, 230, 255), 1, cv2.LINE_AA)

    return vis


def enroll_user(args: argparse.Namespace) -> None:
    """Enroll a new authorized user from an image folder or live webcam."""
    detector = FaceDetector(backend=args.backend, min_face_size=40)
    recognizer = FaceRecognizer(threshold=args.threshold, db_path=args.db)

    embeddings = []
    if args.images_dir:
        img_dir = Path(args.images_dir)
        files = [p for p in img_dir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"}]
        if not files:
            raise FileNotFoundError(f"No images found in {img_dir}")
        for p in files:
            frame = cv2.imread(str(p))
            if frame is None:
                continue
            prep = preprocess_frame(frame, denoise=True, lighting_norm=True)
            faces = detector.detect(prep)
            if faces:
                embeddings.append(recognizer.get_embedding(faces[0].face_rgb))
    else:
        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            raise RuntimeError("Could not open webcam for enrollment. Use --images-dir instead.")
        print(f"Enrolling '{args.enroll}' ({args.role}). Look at the camera...")
        while len(embeddings) < args.samples:
            ok, frame = cap.read()
            if not ok:
                break
            prep = preprocess_frame(frame, denoise=True, lighting_norm=True)
            faces = detector.detect(prep)
            vis = frame.copy()
            if faces:
                x1, y1, x2, y2 = faces[0].bbox
                cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 220, 0), 2)
                embeddings.append(recognizer.get_embedding(faces[0].face_rgb))
            cv2.putText(
                vis,
                f"Capturing {len(embeddings)}/{args.samples} samples...",
                (15, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 255),
                2,
            )
            cv2.imshow("Enroll Authorized User", vis)
            if cv2.waitKey(100) & 0xFF == ord("q"):
                break
        cap.release()
        cv2.destroyAllWindows()

    if not embeddings:
        raise RuntimeError("No faces detected during enrollment.")

    recognizer.enroll_identity(args.enroll, embeddings, role=args.role)
    recognizer.save_database()
    print(f"Successfully enrolled '{args.enroll}' ({args.role}) with {len(embeddings)} samples.")


def run_demo_simulation(args: argparse.Namespace) -> None:
    """Simulate a real-time access-control video feed using LFW held-out probes."""
    demo_dir = Path("data/lfw_demo_probes")
    manifest_path = demo_dir / "manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError("Demo probes not found. Run `python scripts/prepare_and_evaluate.py` first.")

    with open(manifest_path, "r", encoding="utf-8") as f:
        manifest = json.load(f)

    detector = FaceDetector(backend=args.backend, min_face_size=30)
    recognizer = FaceRecognizer(threshold=args.threshold, db_path=args.db)

    out_dir = Path("results")
    out_dir.mkdir(parents=True, exist_ok=True)
    video_out_path = out_dir / "demo_access_control.mp4"
    writer = cv2.VideoWriter(str(video_out_path), cv2.VideoWriter_fourcc(*"mp4v"), 4.0, (640, 480))

    print(f"Running Access Control Simulation on {len(manifest)} LFW probes...")
    preproc = not args.no_preprocess
    for idx, item in enumerate(manifest):
        raw = cv2.imread(str(demo_dir / item["file"]))
        if raw is None:
            continue
        frame = cv2.resize(raw, (640, 480))
        t0 = time.perf_counter()
        proc = preprocess_frame(frame, denoise=True, lighting_norm=True) if preproc else frame
        faces = detector.detect(proc)
        pairs = []
        for face in faces:
            dec = recognizer.recognize(face.face_rgb)
            recognizer.log_access(dec, source="demo_lfw")
            pairs.append((face.bbox, dec))
        dt = max(time.perf_counter() - t0, 1e-6)
        vis = draw_hud(
            proc,
            pairs,
            fps=1.0 / dt,
            preproc_enabled=preproc,
            status_banner=f"Probe {idx + 1}/{len(manifest)} | Ground Truth: {item['true_identity']}",
        )
        writer.write(vis)

        if not args.no_gui:
            cv2.imshow("Access Control Demo (LFW Feed)", vis)
            key = cv2.waitKey(350) & 0xFF
            if key == ord("q"):
                break
            if key == ord("p"):
                preproc = not preproc

    writer.release()
    if not args.no_gui:
        cv2.destroyAllWindows()
    print(f"Saved annotated demo video to {video_out_path}")
    print(f"Access audit log saved to {recognizer.log_path}")


def run_live_feed(args: argparse.Namespace) -> None:
    """Run real-time access control on a webcam or video file."""
    source = int(args.source) if args.source.isdigit() else args.source
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise RuntimeError(f"Unable to open video source: {args.source}")

    detector = FaceDetector(backend=args.backend, min_face_size=40)
    recognizer = FaceRecognizer(threshold=args.threshold, db_path=args.db)
    preproc = not args.no_preprocess
    last_logged: dict[str, float] = {}

    print("Live Access Control started. Press 'q' to quit, 'p' to toggle preprocessing, 's' to save snapshot.")
    while True:
        ok, frame = cap.read()
        if not ok:
            break

        t0 = time.perf_counter()
        proc = preprocess_frame(frame, denoise=True, lighting_norm=True) if preproc else frame
        faces = detector.detect(proc)
        pairs = []
        now = time.time()

        for face in faces:
            dec = recognizer.recognize(face.face_rgb)
            pairs.append((face.bbox, dec))
            # Throttle CSV logging to once every 3 seconds per identity
            if now - last_logged.get(dec.identity, 0.0) > 3.0:
                recognizer.log_access(dec, source=str(args.source))
                last_logged[dec.identity] = now

        fps = 1.0 / max(time.perf_counter() - t0, 1e-6)
        vis = draw_hud(
            proc,
            pairs,
            fps=fps,
            preproc_enabled=preproc,
            status_banner="Keys: [Q] Quit  [P] Toggle Preprocessing  [S] Save Snapshot",
        )
        cv2.imshow("Real-Time Face Access Control", vis)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        if key == ord("p"):
            preproc = not preproc
        if key == ord("s"):
            snap = Path("results") / f"snapshot_{int(time.time())}.jpg"
            snap.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(snap), vis)
            print(f"Saved snapshot: {snap}")

    cap.release()
    cv2.destroyAllWindows()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Real-Time Face Detection & Recognition for Access Control")
    parser.add_argument("--source", default="0", help="Webcam index (e.g. 0) or path to video file")
    parser.add_argument("--demo", action="store_true", help="Run simulated video feed on LFW held-out probes")
    parser.add_argument("--no-gui", action="store_true", help="Run demo without opening an OpenCV window")
    parser.add_argument("--backend", choices=["mtcnn", "haar"], default="mtcnn", help="Face detection backend")
    parser.add_argument("--threshold", type=float, default=0.65, help="Cosine similarity threshold for access")
    parser.add_argument("--db", default="data/access_db.pkl", help="Path to access-control database")
    parser.add_argument("--no-preprocess", action="store_true", help="Disable lighting & noise preprocessing")
    parser.add_argument("--enroll", type=str, default=None, help="Enroll a new authorized user by name")
    parser.add_argument("--role", type=str, default="Authorized", help="Role/clearance for enrolled user")
    parser.add_argument("--samples", type=int, default=10, help="Number of webcam samples to capture during enrollment")
    parser.add_argument("--images-dir", type=str, default=None, help="Folder of face images for offline enrollment")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.enroll:
        enroll_user(args)
    elif args.demo:
        run_demo_simulation(args)
    else:
        run_live_feed(args)


if __name__ == "__main__":
    main()
