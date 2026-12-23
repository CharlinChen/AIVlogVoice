"""Chunked speaker clustering for long audio.

FunASR's ``ClusterBackend`` switches from spectral clustering to UMAP+HDBSCAN
once the embedding count reaches 2048; on long recordings (tens of minutes,
thousands of embeddings) that branch collapses almost every embedding into
one speaker. This module keeps spectral clustering for every group of at most
``chunk_size`` embeddings, samples up to ``samples_per_speaker`` embeddings per
local speaker from each group, runs a second-level clustering over the pooled
samples to establish cross-group speaker correspondence, and maps every
embedding to its global speaker id.

The object is callable with the same surface as FunASR's ``ClusterBackend``:
``cluster(embeddings, oracle_num=None) -> np.ndarray``.
"""
from __future__ import annotations

import logging
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)

FUNASR_LONG_INPUT_SIZE = 2048
DEFAULT_CHUNK_SIZE = FUNASR_LONG_INPUT_SIZE
DEFAULT_SAMPLES_PER_SPEAKER = 10
MIN_EMBEDDINGS_FOR_CLUSTERING = 20


def _to_numpy(X: Any) -> np.ndarray:
    if hasattr(X, "detach"):
        X = X.detach().cpu().numpy()
    return np.asarray(X, dtype=np.float32)


def cluster_by_cosine(embeddings: np.ndarray, max_speakers: int, *, distance_threshold: float) -> np.ndarray:
    """Average-linkage clustering capped at the configured speaker count."""
    from scipy.cluster.hierarchy import cut_tree, fcluster, linkage
    from scipy.spatial.distance import pdist

    if len(embeddings) <= 1 or max_speakers == 1:
        return np.zeros(len(embeddings), dtype=int)
    distances = pdist(embeddings, metric="cosine")
    distances[np.isnan(distances)] = 1.0  # A zero vector has no cosine similarity.
    tree = linkage(distances, method="average")
    labels = fcluster(tree, t=distance_threshold, criterion="distance")
    if len(np.unique(labels)) > max_speakers:
        labels = cut_tree(tree, n_clusters=max_speakers).ravel()
    return labels


class ChunkedSpeakerCluster:
    """Speaker clustering that segments embeddings before clustering."""

    def __init__(
        self,
        *,
        max_num_spks: int = 8,
        chunk_size: int = DEFAULT_CHUNK_SIZE,
        samples_per_speaker: int = DEFAULT_SAMPLES_PER_SPEAKER,
        merge_thr: float | None = 0.78,
    ):
        self.max_num_spks = max(1, int(max_num_spks))
        self.chunk_size = max(2, int(chunk_size))
        self.samples_per_speaker = max(1, int(samples_per_speaker))
        self.merge_thr = merge_thr

    # -- FunASR ClusterBackend compatible callable ----------------------
    def __call__(self, X: Any, oracle_num: int | None = None) -> np.ndarray:
        Xnp = _to_numpy(X)
        n = int(Xnp.shape[0])
        if n == 0:
            return np.zeros(0, dtype=int)
        if n <= self.chunk_size:
            if n < FUNASR_LONG_INPUT_SIZE:
                return self._funasr_small_path(Xnp, oracle_num)
            return self._cluster_group(Xnp, oracle_num)
        return self._chunked_label(Xnp, oracle_num)

    # -- internals ------------------------------------------------------
    def _funasr_small_path(self, X: np.ndarray, oracle_num: int | None) -> np.ndarray:
        from funasr.models.campplus.cluster_backend import ClusterBackend

        backend = ClusterBackend(
            merge_thr=self.merge_thr if self.merge_thr is not None else 0.78,
            max_num_spks=self.max_num_spks,
        )
        return backend(X, oracle_num=oracle_num)

    def _cluster_group(self, X: np.ndarray, oracle_num: int | None) -> np.ndarray:
        """Cluster one group (<= chunk_size) with the spectral path, never UMAP."""
        from funasr.models.campplus.cluster_backend import KMeansCluster, SpectralCluster

        n = X.shape[0]
        if oracle_num == 1 or n <= 1:
            return np.zeros(n, dtype=int)
        if oracle_num is not None:
            labels = KMeansCluster()(X, min(int(oracle_num), n))
        elif n < MIN_EMBEDDINGS_FOR_CLUSTERING:
            return cluster_by_cosine(X, self.max_num_spks, distance_threshold=0.45)
        else:
            labels = SpectralCluster(max_num_spks=self.max_num_spks)(X)
        labels = np.asarray(labels, dtype=int)
        if oracle_num is None and self.merge_thr is not None and self.merge_thr > 0:
            labels = self._merge_by_cos(labels, X)
        return labels

    def _merge_by_cos(self, labels: np.ndarray, X: np.ndarray) -> np.ndarray:
        """Merge similar speakers by centroid cosine similarity (same rule as FunASR)."""
        labels = np.array(labels, dtype=int, copy=True)
        while True:
            ids = np.unique(labels[labels >= 0])
            if len(ids) <= 1:
                break
            centers = np.stack([X[labels == i].mean(0) for i in ids])
            norms = np.linalg.norm(centers, axis=1, keepdims=True)
            norms[norms == 0] = 1.0
            norm_centers = centers / norms
            aff = norm_centers @ norm_centers.T
            np.fill_diagonal(aff, -np.inf)
            if float(aff.max()) < float(self.merge_thr):
                break
            a, b = np.unravel_index(int(np.argmax(aff)), aff.shape)
            keep, remove = int(ids[a]), int(ids[b])
            labels[labels == remove] = keep
            labels[labels > remove] -= 1
        return labels

    def _chunked_label(self, X: np.ndarray, oracle_num: int | None) -> np.ndarray:
        n = X.shape[0]
        chunk_labels: list[np.ndarray] = []
        local_keys: list[tuple[int, int]] = []
        reps: list[np.ndarray] = []
        rep_keys: list[tuple[int, int]] = []
        for ci, start in enumerate(range(0, n, self.chunk_size)):
            end = min(start + self.chunk_size, n)
            lab = self._cluster_group(X[start:end], oracle_num)
            lab = np.asarray(lab, dtype=int)
            chunk_labels.append(lab)
            for spk in np.unique(lab):
                idx = np.where(lab == spk)[0]
                local_keys.append((ci, int(spk)))
                if len(idx) <= self.samples_per_speaker:
                    pick = idx
                else:
                    pick = idx[
                        np.linspace(0, len(idx) - 1, self.samples_per_speaker)
                        .round()
                        .astype(int)
                    ]
                for p in pick:
                    reps.append(X[start + int(p)])
                    rep_keys.append((ci, int(spk)))
        if not reps:
            return np.zeros(n, dtype=int)
        reps_arr = np.asarray(reps, dtype=np.float32)
        rep_labels = self._cluster_group(reps_arr, oracle_num)
        rep_labels = np.asarray(rep_labels, dtype=int)
        # Majority vote: (chunk, local speaker) -> global speaker
        by_key: dict[tuple[int, int], list[int]] = {}
        for key, gl in zip(rep_keys, rep_labels.tolist()):
            by_key.setdefault(key, []).append(int(gl))
        mapping: dict[tuple[int, int], int] = {}
        for key in local_keys:
            vals = by_key.get(key, [])
            if not vals:
                mapping[key] = 0
                continue
            counts: dict[int, int] = {}
            for v in vals:
                counts[v] = counts.get(v, 0) + 1
            mapping[key] = max(counts.items(), key=lambda kv: (kv[1], -kv[0]))[0]
        out = np.zeros(n, dtype=int)
        for ci, lab in enumerate(chunk_labels):
            offset = 0
            for ci2 in range(ci):
                offset += chunk_labels[ci2].shape[0]
            for i, l in enumerate(lab.tolist()):
                out[offset + i] = mapping[(ci, int(l))]
        # Renumber to contiguous 0..K-1 by first appearance
        remap: dict[int, int] = {}
        for i, v in enumerate(out.tolist()):
            if v not in remap:
                remap[v] = len(remap)
            out[i] = remap[v]
        return out


def build_chunked_cluster(asr_cfg: dict[str, Any]) -> ChunkedSpeakerCluster:
    return ChunkedSpeakerCluster(
        max_num_spks=int(asr_cfg.get("max_num_spks", 8)),
        chunk_size=int(asr_cfg.get("spk_chunk_size", DEFAULT_CHUNK_SIZE)),
        samples_per_speaker=int(asr_cfg.get("spk_cluster_samples", DEFAULT_SAMPLES_PER_SPEAKER)),
    )
