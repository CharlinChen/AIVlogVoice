"""Unit tests for chunked speaker clustering (long-audio path)."""
from __future__ import annotations

import numpy as np

from backend.pipeline.speaker_cluster import ChunkedSpeakerCluster


def _synthetic_embeddings(n_per_cluster: int, seed: int = 0) -> np.ndarray:
    """Create well-separated synthetic speaker embeddings (2 clusters)."""
    rng = np.random.default_rng(seed)
    dim = 16
    c0 = np.zeros(dim, dtype=np.float32)
    c0[0] = 1.0
    c1 = np.zeros(dim, dtype=np.float32)
    c1[1] = 1.0
    a = c0 + rng.normal(0, 0.05, size=(n_per_cluster, dim)).astype(np.float32)
    b = c1 + rng.normal(0, 0.05, size=(n_per_cluster, dim)).astype(np.float32)
    # deterministic interleaving so chunks contain both speakers
    out = np.empty((n_per_cluster * 2, dim), dtype=np.float32)
    out[0::2] = a
    out[1::2] = b
    return out


def test_chunked_cluster_recovers_two_speakers_from_many_embeddings():
    X = _synthetic_embeddings(150)  # 300 embeddings > chunk_size 64 below
    cluster = ChunkedSpeakerCluster(max_num_spks=4, chunk_size=64, samples_per_speaker=8)
    labels = cluster(X)
    assert labels.shape == (300,)
    assert len(set(labels.tolist())) == 2
    # even/odd interleaving must map to the two clusters consistently across chunks
    even = set(labels[0::2].tolist())
    odd = set(labels[1::2].tolist())
    assert len(even) == 1 and len(odd) == 1 and even != odd


def test_chunked_cluster_small_input_uses_funasr_path_without_crashing():
    X = _synthetic_embeddings(40)  # 80 embeddings <= chunk_size 2048
    cluster = ChunkedSpeakerCluster(max_num_spks=4)
    labels = cluster(X)
    assert labels.shape == (80,)
    assert len(set(labels.tolist())) == 2


def test_chunked_cluster_avoids_funasr_long_input_branch(monkeypatch):
    cluster = ChunkedSpeakerCluster()
    embeddings = np.zeros((2048, 16), dtype=np.float32)

    def mark_path(X, oracle_num):
        return np.ones(len(X), dtype=int)

    monkeypatch.setattr(cluster, "_cluster_group", mark_path)
    assert np.all(cluster(embeddings) == 1)


def test_chunked_cluster_preserves_speakers_with_few_representatives():
    embeddings = np.repeat(np.eye(2, dtype=np.float32), 32, axis=0)
    cluster = ChunkedSpeakerCluster(chunk_size=32, samples_per_speaker=2)
    np.testing.assert_array_equal(cluster(embeddings), np.repeat([0, 1], 32))


def test_chunked_cluster_empty_and_tiny_inputs():
    cluster = ChunkedSpeakerCluster(max_num_spks=4)
    assert cluster(np.zeros((0, 16), dtype=np.float32)).shape == (0,)
    tiny = np.ones((5, 16), dtype=np.float32)
    labels = cluster(tiny)
    assert labels.shape == (5,)


def test_chunked_cluster_oracle_num():
    X = _synthetic_embeddings(150)
    cluster = ChunkedSpeakerCluster(max_num_spks=4, chunk_size=64, samples_per_speaker=8)
    labels = cluster(X, oracle_num=2)
    assert len(set(labels.tolist())) == 2


def test_chunked_cluster_consistent_with_full_spectral_on_many():
    """Segmented clustering should agree with full spectral clustering on synthetic data."""
    from funasr.models.campplus.cluster_backend import SpectralCluster

    X = _synthetic_embeddings(300)
    ref = SpectralCluster(max_num_spks=4)(X.copy())
    ours = ChunkedSpeakerCluster(max_num_spks=4, chunk_size=128, samples_per_speaker=10)(X)
    # Both recover 2 clusters; compare cross-tab agreement (label values may be permuted).
    agree = sum(
        1 for i in range(len(X))
        if (ref[i] == ref[0]) == (ours[i] == ours[0])
    )
    assert agree == len(X), f"disagreement between segmented and full clustering: {agree}/{len(X)}"
