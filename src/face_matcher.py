"""Face matching: load reference embeddings and check runner images for matches."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import numpy as np
from deepface import DeepFace

logger = logging.getLogger(__name__)

DEFAULT_MODEL = "VGG-Face"
DEFAULT_DETECTOR = "opencv"


def _embedding_vectors(objs: list[dict[str, Any]]) -> list[np.ndarray]:
    """Extract embedding vectors from DeepFace.represent() results."""
    return [np.asarray(obj["embedding"], dtype=np.float64) for obj in objs]


def _cosine_distance(a: np.ndarray, b: np.ndarray) -> float:
    """Cosine distance between two vectors (0 = identical, 2 = opposite)."""
    a = np.asarray(a, dtype=np.float64).flatten()
    b = np.asarray(b, dtype=np.float64).flatten()
    norm_a = np.linalg.norm(a)
    norm_b = np.linalg.norm(b)
    if norm_a == 0 or norm_b == 0:
        return 1.0
    return 1.0 - float(np.dot(a, b) / (norm_a * norm_b))


def load_reference_embeddings(
    faces_dir: str | Path,
    model_name: str = DEFAULT_MODEL,
    detector_backend: str = DEFAULT_DETECTOR,
) -> tuple[list[np.ndarray], int]:
    """
    Load all face images from faces_dir, extract embeddings with DeepFace.represent().
    Returns (list of embedding vectors, number of source images that contributed).
    """
    faces_path = Path(faces_dir)
    if not faces_path.is_dir():
        raise NotADirectoryError(f"Pasta de rostos não existe: {faces_dir}")

    from src.utils import list_image_paths

    image_paths = list_image_paths(faces_path)
    if not image_paths:
        raise ValueError(f"Nenhuma imagem na pasta de rostos: {faces_dir}")

    all_embeddings: list[np.ndarray] = []
    images_used = 0

    for img_path in sorted(image_paths):
        try:
            objs = DeepFace.represent(
                img_path=str(img_path),
                model_name=model_name,
                detector_backend=detector_backend,
            )
            if not objs:
                logger.warning("Nenhum rosto em %s", img_path)
                continue
            vectors = _embedding_vectors(objs)
            all_embeddings.extend(vectors)
            images_used += 1
        except Exception as e:
            logger.warning("Ignorando %s: %s", img_path, e)
            continue

    if not all_embeddings:
        raise ValueError(
            f"Nenhum rosto válido na pasta de rostos: {faces_dir}. "
            "Coloque pelo menos uma foto com um rosto detectável."
        )
    return all_embeddings, images_used


def runner_image_has_match(
    runner_image_path: str | Path,
    reference_embeddings: list[np.ndarray],
    threshold: float,
    model_name: str = DEFAULT_MODEL,
    detector_backend: str = DEFAULT_DETECTOR,
) -> bool:
    """
    Detect faces in runner image, compare each to reference_embeddings.
    Returns True if at least one face has min distance <= threshold.
    """
    try:
        objs = DeepFace.represent(
            img_path=str(runner_image_path),
            model_name=model_name,
            detector_backend=detector_backend,
        )
    except Exception as e:
        logger.warning("Erro em %s: %s", runner_image_path, e)
        return False

    if not objs:
        return False

    runner_vectors = _embedding_vectors(objs)
    for rv in runner_vectors:
        for ref in reference_embeddings:
            d = _cosine_distance(rv, ref)
            if d <= threshold:
                return True
    return False
