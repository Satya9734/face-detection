"""Download LFW dataset, enroll authorized users, and benchmark access-control accuracy."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.datasets import fetch_lfw_people
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from tqdm import tqdm

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.detector import FaceDetector
from src.preprocessing import degrade_image_for_test, preprocess_frame
from src.recognizer import FaceRecognizer


def to_bgr_uint8(img_rgb: np.ndarray) -> np.ndarray:
    """Convert sklearn LFW float/uint8 RGB image to BGR uint8."""
    if img_rgb.dtype != np.uint8:
        if img_rgb.max() <= 1.0:
            img_rgb = (img_rgb * 255.0).clip(0, 255).astype(np.uint8)
        else:
            img_rgb = img_rgb.clip(0, 255).astype(np.uint8)
    return cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)


def extract_face_crop(detector: FaceDetector, frame_bgr: np.ndarray) -> np.ndarray:
    """Detect face or fallback to center-padded resize for tight LFW crops."""
    faces = detector.detect(frame_bgr)
    if faces:
        # Pick largest face
        largest = max(faces, key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]))
        return largest.face_rgb
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    return cv2.resize(rgb, (160, 160))


def evaluate_probes(
    recognizer: FaceRecognizer,
    detector: FaceDetector,
    probes_bgr: list[np.ndarray],
    true_labels: list[str],
    apply_preprocess: bool,
    degrade: bool = False,
) -> dict:
    """Evaluate recognition & access-control metrics on a list of probe images."""
    y_true_binary: list[int] = []  # 1 = authorized, 0 = intruder
    y_scores: list[float] = []
    y_pred_names: list[str] = []
    y_true_names: list[str] = []

    for idx, (img_bgr, label) in enumerate(zip(probes_bgr, true_labels)):
        sample = degrade_image_for_test(img_bgr, gamma=2.4, noise_std=18.0, seed=100 + idx) if degrade else img_bgr
        if apply_preprocess:
            sample = preprocess_frame(sample, denoise=True, lighting_norm=True)

        face_rgb = extract_face_crop(detector, sample)
        decision = recognizer.recognize(face_rgb)

        is_auth = 1 if label != "Unknown" else 0
        y_true_binary.append(is_auth)
        y_scores.append(decision.similarity)
        y_true_names.append(label)
        y_pred_names.append(decision.identity if decision.granted else "Unknown")

    y_true_arr = np.array(y_true_binary)
    y_scores_arr = np.array(y_scores)
    y_pred_binary = (y_scores_arr >= recognizer.threshold).astype(int)

    # Access-control metrics
    auth_mask = y_true_arr == 1
    intr_mask = y_true_arr == 0

    tar = float(np.mean(y_pred_binary[auth_mask] == 1)) if np.any(auth_mask) else 0.0
    far = float(np.mean(y_pred_binary[intr_mask] == 1)) if np.any(intr_mask) else 0.0
    irr = 1.0 - far  # Intruder Rejection Rate (True Negative Rate)
    id_acc = float(accuracy_score(y_true_names, y_pred_names))
    auc = float(roc_auc_score(y_true_arr, y_scores_arr)) if len(np.unique(y_true_arr)) > 1 else 0.0

    return {
        "true_acceptance_rate": round(tar, 4),
        "false_acceptance_rate": round(far, 4),
        "intruder_rejection_rate": round(irr, 4),
        "overall_identity_accuracy": round(id_acc, 4),
        "roc_auc": round(auc, 4),
        "y_true_binary": y_true_binary,
        "y_scores": y_scores,
        "y_true_names": y_true_names,
        "y_pred_names": y_pred_names,
    }


def save_preprocessing_figure(samples_bgr: list[np.ndarray], out_path: Path) -> None:
    """Save a 3-column visual comparison: Original | Degraded (Dark+Noisy) | Preprocessed."""
    n = min(4, len(samples_bgr))
    fig, axes = plt.subplots(n, 3, figsize=(9, 3 * n))
    if n == 1:
        axes = np.expand_dims(axes, axis=0)

    titles = ["Original LFW", "Degraded (Low-Light + Noise)", "Preprocessed (Bilateral + Gamma + CLAHE)"]
    for row in range(n):
        orig = samples_bgr[row]
        deg = degrade_image_for_test(orig, gamma=2.4, noise_std=18.0, seed=row)
        restored = preprocess_frame(deg, denoise=True, lighting_norm=True)

        for col, img in enumerate([orig, deg, restored]):
            rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            axes[row, col].imshow(rgb)
            axes[row, col].axis("off")
            if row == 0:
                axes[row, col].set_title(titles[col], fontsize=10, fontweight="bold")

    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)


def save_roc_and_bar_chart(clean_res: dict, deg_raw_res: dict, deg_prep_res: dict, out_path: Path) -> None:
    """Plot ROC curves and accuracy comparison bar chart."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    for label, res, color in [
        ("Clean + Preprocessed", clean_res, "#2ecc71"),
        ("Degraded (No Preproc)", deg_raw_res, "#e74c3c"),
        ("Degraded + Preprocessed", deg_prep_res, "#3498db"),
    ]:
        fpr, tpr, _ = roc_curve(res["y_true_binary"], res["y_scores"])
        ax1.plot(fpr, tpr, label=f"{label} (AUC={res['roc_auc']:.3f})", color=color, linewidth=2)

    ax1.plot([0, 1], [0, 1], "k--", alpha=0.4)
    ax1.set_title("Access Control ROC Curve", fontweight="bold")
    ax1.set_xlabel("False Acceptance Rate (FAR)")
    ax1.set_ylabel("True Acceptance Rate (TAR)")
    ax1.legend(loc="lower right", fontsize=9)
    ax1.grid(alpha=0.3)

    metrics = ["Identity Accuracy", "True Acceptance (TAR)", "Intruder Rejection"]
    raw_vals = [
        deg_raw_res["overall_identity_accuracy"] * 100,
        deg_raw_res["true_acceptance_rate"] * 100,
        deg_raw_res["intruder_rejection_rate"] * 100,
    ]
    prep_vals = [
        deg_prep_res["overall_identity_accuracy"] * 100,
        deg_prep_res["true_acceptance_rate"] * 100,
        deg_prep_res["intruder_rejection_rate"] * 100,
    ]
    clean_vals = [
        clean_res["overall_identity_accuracy"] * 100,
        clean_res["true_acceptance_rate"] * 100,
        clean_res["intruder_rejection_rate"] * 100,
    ]

    x = np.arange(len(metrics))
    width = 0.25
    ax2.bar(x - width, raw_vals, width, label="Degraded (No Preproc)", color="#e74c3c")
    ax2.bar(x, prep_vals, width, label="Degraded + Preprocessed", color="#3498db")
    ax2.bar(x + width, clean_vals, width, label="Clean + Preprocessed", color="#2ecc71")

    ax2.set_ylim(0, 110)
    ax2.set_xticks(x)
    ax2.set_xticklabels(metrics, fontsize=9)
    ax2.set_ylabel("Score (%)")
    ax2.set_title("Impact of Lighting & Noise Preprocessing", fontweight="bold")
    ax2.legend(fontsize=8)
    ax2.grid(axis="y", alpha=0.3)

    for bars in ax2.containers:
        ax2.bar_label(bars, fmt="%.1f%%", fontsize=7, padding=2)

    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)


def save_confusion_matrix(res: dict, out_path: Path) -> None:
    """Save confusion matrix heatmap for authorized users + Unknown intruders."""
    labels = sorted(list(set(res["y_true_names"]) | set(res["y_pred_names"])))
    if "Unknown" in labels:
        labels.remove("Unknown")
        labels.append("Unknown")

    cm = confusion_matrix(res["y_true_names"], res["y_pred_names"], labels=labels)
    short_labels = [lbl.split()[-1] if lbl != "Unknown" else "Unknown" for lbl in labels]

    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=short_labels, yticklabels=short_labels, ax=ax)
    ax.set_xlabel("Predicted Identity")
    ax.set_ylabel("True Identity")
    ax.set_title("Access Control Confusion Matrix (LFW Test Set)", fontweight="bold")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)


def save_demo_grid(
    recognizer: FaceRecognizer,
    detector: FaceDetector,
    probes_bgr: list[np.ndarray],
    true_labels: list[str],
    out_path: Path,
) -> None:
    """Create a visual grid of annotated access-control decisions (GRANTED vs DENIED)."""
    auth_indices = [i for i, lbl in enumerate(true_labels) if lbl != "Unknown"][:4]
    intr_indices = [i for i, lbl in enumerate(true_labels) if lbl == "Unknown"][:4]
    selected = auth_indices + intr_indices

    fig, axes = plt.subplots(2, 4, figsize=(12, 6))
    for ax, idx in zip(axes.flat, selected):
        img = preprocess_frame(probes_bgr[idx], denoise=True, lighting_norm=True)
        face_rgb = extract_face_crop(detector, img)
        dec = recognizer.recognize(face_rgb)

        vis = cv2.resize(img, (240, 240))
        color = (0, 200, 0) if dec.granted else (0, 0, 230)
        cv2.rectangle(vis, (6, 6), (234, 234), color, 4)
        status = "GRANTED" if dec.granted else "DENIED"
        cv2.rectangle(vis, (6, 195), (234, 234), color, -1)
        cv2.putText(vis, f"{status}: {dec.identity}", (12, 215), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 1)
        cv2.putText(vis, f"Sim: {dec.similarity:.2f} (True: {true_labels[idx].split()[-1]})", (12, 230), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (255, 255, 255), 1)

        ax.imshow(cv2.cvtColor(vis, cv2.COLOR_BGR2RGB))
        ax.axis("off")

    plt.suptitle("Access Control System — Sample Predictions (LFW)", fontweight="bold", fontsize=12)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)


def main() -> None:
    results_dir = ROOT / "results"
    data_dir = ROOT / "data"
    results_dir.mkdir(parents=True, exist_ok=True)
    data_dir.mkdir(parents=True, exist_ok=True)

    print("[1/5] Fetching Labeled Faces in the Wild (LFW) dataset...")
    lfw = fetch_lfw_people(min_faces_per_person=25, resize=1.0, color=True)
    images = lfw.images
    targets = lfw.target
    target_names = lfw.target_names

    # Sort classes by sample count descending
    unique_ids, counts = np.unique(targets, return_counts=True)
    order = np.argsort(-counts)
    sorted_classes = unique_ids[order]

    # Top 7 people -> Authorized personnel; remaining -> Unknown intruders
    num_authorized = min(7, max(2, len(sorted_classes) - 2))
    auth_classes = set(sorted_classes[:num_authorized].tolist())
    intr_classes = set(sorted_classes[num_authorized:].tolist())

    print(f"Found {len(sorted_classes)} identities ({len(images)} total images).")
    print(f"Enrolling {num_authorized} authorized identities; {len(intr_classes)} held out as unknown intruders.")

    detector = FaceDetector(backend="mtcnn", min_face_size=30)
    recognizer = FaceRecognizer(threshold=0.65, db_path=data_dir / "access_db.pkl")
    recognizer.database.clear()

    roles = ["Director", "Security Lead", "Senior Engineer", "Admin", "Researcher", "Staff", "Operator"]
    test_probes_bgr: list[np.ndarray] = []
    test_labels: list[str] = []

    print("[2/5] Enrolling authorized personnel into Access Control Database...")
    for idx_pos, cls_id in enumerate(sorted_classes[:num_authorized]):
        name = str(target_names[cls_id])
        role = roles[idx_pos % len(roles)]
        cls_indices = np.where(targets == cls_id)[0]
        train_idx, val_idx = train_test_split(cls_indices, test_size=0.3, random_state=42)

        embeddings = []
        for i in train_idx:
            bgr = to_bgr_uint8(images[i])
            prep = preprocess_frame(bgr, denoise=True, lighting_norm=True)
            face_rgb = extract_face_crop(detector, prep)
            embeddings.append(recognizer.get_embedding(face_rgb))

        recognizer.enroll_identity(name, embeddings, role=role)
        for i in val_idx:
            test_probes_bgr.append(to_bgr_uint8(images[i]))
            test_labels.append(name)

    # Add intruder test probes (cap at ~45 for balanced evaluation)
    intr_indices = [i for i, t in enumerate(targets) if t in intr_classes]
    rng = np.random.default_rng(42)
    rng.shuffle(intr_indices)
    for i in intr_indices[:45]:
        test_probes_bgr.append(to_bgr_uint8(images[i]))
        test_labels.append("Unknown")

    recognizer.save_database()
    # Save held-out demo samples for offline/no-webcam demo mode
    demo_dir = data_dir / "lfw_demo_probes"
    demo_dir.mkdir(parents=True, exist_ok=True)
    demo_manifest = []
    for i, (img_bgr, lbl) in enumerate(zip(test_probes_bgr[:30], test_labels[:30])):
        fname = f"probe_{i:02d}.jpg"
        cv2.imwrite(str(demo_dir / fname), img_bgr)
        demo_manifest.append({"file": fname, "true_identity": lbl})
    with open(demo_dir / "manifest.json", "w", encoding="utf-8") as f:
        json.dump(demo_manifest, f, indent=2)

    print(f"[3/5] Evaluating on {len(test_probes_bgr)} held-out probes (Clean vs Degraded)...")
    clean_res = evaluate_probes(recognizer, detector, test_probes_bgr, test_labels, apply_preprocess=True, degrade=False)
    deg_raw_res = evaluate_probes(recognizer, detector, test_probes_bgr, test_labels, apply_preprocess=False, degrade=True)
    deg_prep_res = evaluate_probes(recognizer, detector, test_probes_bgr, test_labels, apply_preprocess=True, degrade=True)

    print("[4/5] Generating visual reports & charts in results/...")
    save_preprocessing_figure(test_probes_bgr[:4], results_dir / "preprocessing_comparison.png")
    save_roc_and_bar_chart(clean_res, deg_raw_res, deg_prep_res, results_dir / "roc_and_metrics.png")
    save_confusion_matrix(clean_res, results_dir / "confusion_matrix.png")
    save_demo_grid(recognizer, detector, test_probes_bgr, test_labels, results_dir / "demo_grid.png")

    summary = {
        "dataset": "Labeled Faces in the Wild (LFW)",
        "authorized_identities": num_authorized,
        "intruder_identities": len(intr_classes),
        "total_test_probes": len(test_probes_bgr),
        "threshold": recognizer.threshold,
        "clean_preprocessed": {
            k: v for k, v in clean_res.items() if not k.startswith("y_")
        },
        "degraded_without_preprocessing": {
            k: v for k, v in deg_raw_res.items() if not k.startswith("y_")
        },
        "degraded_with_preprocessing": {
            k: v for k, v in deg_prep_res.items() if not k.startswith("y_")
        },
    }
    with open(results_dir / "evaluation_report.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("[5/5] Evaluation complete! Summary:")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
