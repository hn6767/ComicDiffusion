"""Face embedding clustering for cross-panel character identity."""

from __future__ import annotations

import logging

import numpy as np
from scipy.spatial.distance import cosine

from ..config import CharactersConfig
from ..models import PanelData

logger = logging.getLogger(__name__)


def cluster_faces(
    panels: list[PanelData],
    config: CharactersConfig,
) -> None:
    """Cluster face embeddings across panels to assign character IDs.

    Uses greedy cosine-similarity clustering: each new face is compared
    to existing cluster centroids. If similarity exceeds the threshold,
    it joins that cluster; otherwise, a new cluster is created.

    Updates FaceData.cluster_id in-place.

    Args:
        panels: All panels with detected faces.
        config: Character configuration with similarity threshold.
    """
    # Collect all faces
    all_faces = []
    for panel in panels:
        for face in panel.faces:
            all_faces.append(face)

    if not all_faces:
        return

    # Greedy clustering
    clusters: list[list[np.ndarray]] = []  # List of embedding lists per cluster
    cluster_centroids: list[np.ndarray] = []

    for face in all_faces:
        if len(cluster_centroids) == 0:
            # First face starts a new cluster
            face.cluster_id = 0
            clusters.append([face.embedding])
            cluster_centroids.append(face.embedding.copy())
            continue

        # Compare against existing centroids
        best_sim = -1.0
        best_cluster = -1
        for i, centroid in enumerate(cluster_centroids):
            sim = 1.0 - cosine(face.embedding, centroid)
            if sim > best_sim:
                best_sim = sim
                best_cluster = i

        if best_sim >= config.similarity_threshold:
            # Join existing cluster
            face.cluster_id = best_cluster
            clusters[best_cluster].append(face.embedding)
            # Update centroid as mean of all embeddings in cluster
            cluster_centroids[best_cluster] = np.mean(
                clusters[best_cluster], axis=0
            )
        else:
            # Start new cluster
            new_id = len(clusters)
            face.cluster_id = new_id
            clusters.append([face.embedding])
            cluster_centroids.append(face.embedding.copy())

    n_faces = len(all_faces)
    n_clusters = len(clusters)
    logger.info(f"Clustered {n_faces} faces into {n_clusters} characters")


def get_cluster_embedding(
    panels: list[PanelData], cluster_id: int
) -> np.ndarray | None:
    """Get the mean embedding for a character cluster.

    Args:
        panels: All panels with clustered faces.
        cluster_id: The cluster ID to get embedding for.

    Returns:
        Mean embedding vector, or None if no faces in cluster.
    """
    embeddings = []
    for panel in panels:
        for face in panel.faces:
            if face.cluster_id == cluster_id:
                embeddings.append(face.embedding)

    if not embeddings:
        return None

    return np.mean(embeddings, axis=0)
