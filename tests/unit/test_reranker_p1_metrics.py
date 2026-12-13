"""Metric-budget regression tests for the P1 reranker evaluator."""

from __future__ import annotations

import pytest
from scripts.evaluate_reranker_p1 import _metrics

pytestmark = pytest.mark.unit


def test_mrr_and_ndcg_ignore_target_beyond_budget() -> None:
    ranked = [["a", "b", "c", "d", "e", "f", "g", "h", "i", "j"], ["a"]]
    target = ["target", "target"]
    # Target is at rank 11 in the first list; top-10 metrics must be zero.
    assert _metrics(ranked, target, max_rank=10)["mrr@10"] == 0.0
    assert _metrics(ranked, target, max_rank=10)["ndcg@10"] == 0.0
    assert _metrics(ranked, target, max_rank=10)["recall@10"] == 0.0


def test_mrr_without_budget_can_see_target_after_ten() -> None:
    assert _metrics([["a", "b", "c", "d", "e", "f", "g", "h", "i", "j", "k"]], ["k"])["mrr"] > 0


def test_fair_budget_keeps_target_in_top_ten() -> None:
    metrics = _metrics([["a", "target"]], ["target"], max_rank=10)
    assert metrics["recall@10"] == 1.0
    assert metrics["mrr@10"] == 0.5
