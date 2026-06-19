"""Tests for RRF fusion logic (pure computation, no external dependencies)."""

import sys
from pathlib import Path
from collections import defaultdict

import pytest

# Ensure src is importable
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _rrf_fusion(bm25_chunks, dense_chunks, k=60.0):
    """Standalone RRF fusion for testing (mirrors V3 logic)."""
    rrf_scores = defaultdict(float)
    chunk_info = {}

    for chunk in bm25_chunks:
        chunk_id = chunk["chunk_id"]
        rrf_scores[chunk_id] += 1.0 / (k + chunk["rank"])
        if chunk_id not in chunk_info:
            chunk_info[chunk_id] = chunk.copy()

    for chunk in dense_chunks:
        chunk_id = chunk["chunk_id"]
        rrf_scores[chunk_id] += 1.0 / (k + chunk["rank"])
        if chunk_id not in chunk_info:
            chunk_info[chunk_id] = chunk.copy()

    sorted_ids = sorted(rrf_scores.keys(), key=lambda x: rrf_scores[x], reverse=True)

    fused = []
    for new_rank, chunk_id in enumerate(sorted_ids, 1):
        chunk = chunk_info[chunk_id]
        chunk["score"] = rrf_scores[chunk_id]
        chunk["rank"] = new_rank
        chunk["method"] = "RRF"
        fused.append(chunk)

    return fused


class TestRRFFusion:
    """Test suite for Reciprocal Rank Fusion."""

    def test_chunks_appearing_in_both_lists_rank_higher(
        self, sample_bm25_chunks, sample_dense_chunks
    ):
        """Chunks present in both BM25 and dense results should rank higher."""
        fused = _rrf_fusion(sample_bm25_chunks, sample_dense_chunks)

        # Chunk B appears in both lists (BM25 rank 2, Dense rank 1)
        # Chunk A appears in both (BM25 rank 1, Dense rank 3)
        # These should be ranked 1 and 2 in fused results
        top_2_ids = {fused[0]["chunk_id"], fused[1]["chunk_id"]}
        assert "A" in top_2_ids
        assert "B" in top_2_ids

    def test_all_chunks_present_in_output(
        self, sample_bm25_chunks, sample_dense_chunks
    ):
        """All unique chunks from both lists should appear in output."""
        fused = _rrf_fusion(sample_bm25_chunks, sample_dense_chunks)
        fused_ids = {c["chunk_id"] for c in fused}

        # A, B, C from BM25 + B, D, A from Dense = {A, B, C, D}
        assert fused_ids == {"A", "B", "C", "D"}

    def test_ranks_are_sequential(self, sample_bm25_chunks, sample_dense_chunks):
        """Fused ranks should be 1, 2, 3, ..."""
        fused = _rrf_fusion(sample_bm25_chunks, sample_dense_chunks)
        ranks = [c["rank"] for c in fused]
        assert ranks == list(range(1, len(fused) + 1))

    def test_scores_are_positive(self, sample_bm25_chunks, sample_dense_chunks):
        """All RRF scores should be positive."""
        fused = _rrf_fusion(sample_bm25_chunks, sample_dense_chunks)
        for chunk in fused:
            assert chunk["score"] > 0

    def test_scores_are_descending(self, sample_bm25_chunks, sample_dense_chunks):
        """Scores should be in descending order."""
        fused = _rrf_fusion(sample_bm25_chunks, sample_dense_chunks)
        scores = [c["score"] for c in fused]
        for i in range(len(scores) - 1):
            assert scores[i] >= scores[i + 1]

    def test_empty_inputs(self):
        """Fusion of empty lists should return empty."""
        fused = _rrf_fusion([], [])
        assert fused == []

    def test_one_empty_list(self, sample_bm25_chunks):
        """Fusion with one empty list should still work."""
        fused = _rrf_fusion(sample_bm25_chunks, [])
        assert len(fused) == len(sample_bm25_chunks)

    def test_rrf_k_parameter(self, sample_bm25_chunks, sample_dense_chunks):
        """Different k values should produce different scores but same ordering."""
        fused_k60 = _rrf_fusion(sample_bm25_chunks, sample_dense_chunks, k=60.0)
        fused_k1 = _rrf_fusion(sample_bm25_chunks, sample_dense_chunks, k=1.0)

        # Same items, but different scores
        ids_k60 = [c["chunk_id"] for c in fused_k60]
        ids_k1 = [c["chunk_id"] for c in fused_k1]

        # Top items should remain the same (both A and B are in both lists)
        assert set(ids_k60[:2]) == set(ids_k1[:2])

    def test_rrf_formula_correctness(self):
        """Verify the RRF score formula: score = sum(1 / (k + rank))."""
        bm25 = [{"chunk_id": "X", "rank": 1, "source_file": "a.txt",
                  "source_type": "cours", "text": "X", "method": "BM25", "page": 0}]
        dense = [{"chunk_id": "X", "rank": 2, "source_file": "a.txt",
                  "source_type": "cours", "text": "X", "method": "DENSE", "page": 0}]

        fused = _rrf_fusion(bm25, dense, k=60.0)
        expected_score = 1.0 / (60.0 + 1) + 1.0 / (60.0 + 2)

        assert abs(fused[0]["score"] - expected_score) < 1e-10
