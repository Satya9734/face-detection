"""Face embedding extraction and access-control recognition module."""

from __future__ import annotations

import csv
import json
import pickle
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from facenet_pytorch import InceptionResnetV1


@dataclass
class AccessDecision:
    """Result of matching a detected face against the access-control database."""

    granted: bool
    identity: str
    role: str
    similarity: float
    threshold: float


class FaceRecognizer:
    """512-D FaceNet (InceptionResnetV1) recognizer with access-control DB & logging."""

    def __init__(
        self,
        threshold: float = 0.65,
        device: str | None = None,
        db_path: str | Path = "data/access_db.pkl",
        log_path: str | Path = "logs/access_log.csv",
    ) -> None:
        self.threshold = threshold
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.db_path = Path(db_path)
        self.log_path = Path(log_path)

        self.model = InceptionResnetV1(pretrained="vggface2").eval().to(self.device)
        # identity -> {"role": str, "embeddings": np.ndarray (N, 512), "centroid": np.ndarray (512,)}
        self.database: Dict[str, dict] = {}

        if self.db_path.exists():
            self.load_database(self.db_path)

    @torch.no_grad()
    def get_embedding(self, face_rgb: np.ndarray) -> np.ndarray:
        """Compute an L2-normalized 512-D embedding from a 160x160 RGB uint8 face crop."""
        img = np.ascontiguousarray(face_rgb, dtype=np.float32)
        # Standard FaceNet whitening: (x - 127.5) / 128.0
        img = (img - 127.5) / 128.0
        tensor = torch.from_numpy(img).permute(2, 0, 1).unsqueeze(0).to(self.device)
        emb = self.model(tensor).squeeze(0).cpu().numpy()
        norm = np.linalg.norm(emb)
        if norm > 0:
            emb = emb / norm
        return emb.astype(np.float32)

    def enroll_identity(self, name: str, embeddings: List[np.ndarray] | np.ndarray, role: str = "Authorized") -> None:
        """Enroll or update an authorized person in the access-control database."""
        emb_array = np.asarray(embeddings, dtype=np.float32)
        if emb_array.ndim == 1:
            emb_array = emb_array[np.newaxis, :]

        if name in self.database:
            existing = self.database[name]["embeddings"]
            emb_array = np.vstack([existing, emb_array])

        centroid = np.mean(emb_array, axis=0)
        norm = np.linalg.norm(centroid)
        if norm > 0:
            centroid = centroid / norm

        self.database[name] = {
            "role": role,
            "embeddings": emb_array,
            "centroid": centroid.astype(np.float32),
            "enrolled_at": datetime.now().isoformat(timespec="seconds"),
        }

    def recognize(self, face_rgb: np.ndarray) -> AccessDecision:
        """Match a face against the enrolled database and return an access decision."""
        if not self.database:
            return AccessDecision(
                granted=False,
                identity="Unknown",
                role="Unenrolled",
                similarity=0.0,
                threshold=self.threshold,
            )

        query_emb = self.get_embedding(face_rgb)
        best_name = "Unknown"
        best_role = "Intruder"
        best_sim = -1.0

        for name, record in self.database.items():
            # Compare against both centroid and individual gallery samples (max fusion)
            centroid_sim = float(np.dot(query_emb, record["centroid"]))
            sample_sims = np.dot(record["embeddings"], query_emb)
            max_sample_sim = float(np.max(sample_sims))
            sim = 0.5 * centroid_sim + 0.5 * max_sample_sim
            if sim > best_sim:
                best_sim = sim
                best_name = name
                best_role = record["role"]

        granted = best_sim >= self.threshold
        if not granted:
            return AccessDecision(
                granted=False,
                identity="Unknown",
                role="Unauthorized",
                similarity=max(0.0, best_sim),
                threshold=self.threshold,
            )

        return AccessDecision(
            granted=True,
            identity=best_name,
            role=best_role,
            similarity=best_sim,
            threshold=self.threshold,
        )

    def save_database(self, path: str | Path | None = None) -> None:
        """Persist the enrolled embeddings database and human-readable metadata."""
        target = Path(path) if path else self.db_path
        target.parent.mkdir(parents=True, exist_ok=True)
        with open(target, "wb") as f:
            pickle.dump(self.database, f)

        meta_path = target.with_name(f"{target.stem}_meta.json")
        meta = {
            name: {
                "role": rec["role"],
                "num_samples": int(rec["embeddings"].shape[0]),
                "enrolled_at": rec.get("enrolled_at", ""),
            }
            for name, rec in self.database.items()
        }
        with open(meta_path, "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2)

    def load_database(self, path: str | Path | None = None) -> None:
        """Load enrolled embeddings database from disk."""
        target = Path(path) if path else self.db_path
        with open(target, "rb") as f:
            self.database = pickle.load(f)

    def log_access(self, decision: AccessDecision, source: str = "live") -> None:
        """Append an access-control decision event to the CSV audit log."""
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        write_header = not self.log_path.exists()
        with open(self.log_path, "a", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            if write_header:
                writer.writerow(["timestamp", "decision", "identity", "role", "similarity", "threshold", "source"])
            writer.writerow([
                datetime.now().isoformat(timespec="seconds"),
                "GRANTED" if decision.granted else "DENIED",
                decision.identity,
                decision.role,
                f"{decision.similarity:.4f}",
                f"{decision.threshold:.2f}",
                source,
            ])
