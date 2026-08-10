"""
Trochilus — Similarity & Distance Metrics
"""
import numpy as np
from scipy.spatial.distance import cdist


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """
    Compute cosine similarity between two L2-normalized vectors.

    Args:
        a: (D,) normalized vector.
        b: (D,) normalized vector.

    Returns:
        Cosine similarity in [-1, 1]. Higher = more similar.
    """
    return float(np.dot(a, b))


def cosine_similarity_matrix(
    queries: np.ndarray, references: np.ndarray
) -> np.ndarray:
    """
    Compute pairwise cosine similarity between two sets of vectors.

    Args:
        queries: (N, D) normalized query vectors.
        references: (M, D) normalized reference vectors.

    Returns:
        (N, M) similarity matrix.
    """
    # Both are L2-normalized, so cosine = dot product
    return np.dot(queries, references.T)


def euclidean_distance(a: np.ndarray, b: np.ndarray) -> float:
    """
    Compute Euclidean distance between two vectors.

    Args:
        a: (D,) vector.
        b: (D,) vector.

    Returns:
        Euclidean distance. Lower = more similar.
    """
    return float(np.linalg.norm(a - b))


def euclidean_distance_matrix(
    queries: np.ndarray, references: np.ndarray
) -> np.ndarray:
    """
    Compute pairwise Euclidean distances using scipy for speed.

    Args:
        queries: (N, D) vectors.
        references: (M, D) vectors.

    Returns:
        (N, M) distance matrix.
    """
    return cdist(queries, references, metric="euclidean")


def fuse_embeddings(
    embeddings: list[np.ndarray], method: str = "mean"
) -> np.ndarray:
    """
    Fuse multiple embeddings into a single reference vector.

    Args:
        embeddings: List of (D,) normalized embeddings.
        method: Fusion method — 'mean' (default) or 'weighted_mean'.

    Returns:
        (D,) L2-normalized fused embedding.
    """
    if not embeddings:
        raise ValueError("No embeddings provided for fusion.")

    stacked = np.stack(embeddings, axis=0)  # (N, D)

    if method == "mean":
        fused = stacked.mean(axis=0)
    elif method == "weighted_mean":
        # Weight by similarity to the mean as a quality proxy
        mean_vec = stacked.mean(axis=0, keepdims=True)
        sims = np.dot(stacked, mean_vec.T).flatten()  # (N,)
        sims = np.clip(sims, 0, None)  # avoid negative weights
        if sims.sum() > 0:
            sims = sims / sims.sum()
        else:
            sims = np.ones(len(embeddings)) / len(embeddings)
        fused = (stacked * sims[:, np.newaxis]).sum(axis=0)
    else:
        raise ValueError(f"Unknown fusion method: {method}")

    # Re-normalize
    norm = np.linalg.norm(fused)
    if norm > 0:
        fused = fused / norm
    return fused.astype(np.float32)
