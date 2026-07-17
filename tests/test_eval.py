from __future__ import annotations

from poseguide.eval.metrics import evaluate_scenes, ranking_report, compute_mrr, compute_hit_at_k


def test_evaluate_scenes() -> None:
    report = evaluate_scenes(top_k=3)
    assert report["n_scenes"] >= 1
    assert report["hit_at_k"] is None or report["hit_at_k"] >= 0.0


def test_ranking_report() -> None:
    report = ranking_report(top_k=3)
    assert "n_scenes" in report
    assert "n_labeled" in report
    assert "hit_at_k" in report
    assert "mrr" in report
    assert "confusion_matrix" in report
    assert "families" in report
    assert "rows" in report
    assert 0.0 <= report["mrr"] <= 1.0
    assert 0.0 <= report["hit_at_k"] <= 1.0


def test_compute_mrr() -> None:
    # Relevant at rank 1
    assert compute_mrr([1.0]) == 1.0
    # Relevant at rank 3
    assert compute_mrr([0.0, 0.0, 1.0]) == pytest.approx(1 / 3)
    # No relevant
    assert compute_mrr([0.0, 0.0]) == 0.0
    # Mixed
    assert compute_mrr([1.0, 1.0]) == 1.0  # first relevant wins


def test_compute_hit_at_k() -> None:
    assert compute_hit_at_k([1.0, 0.0, 0.0], k=1) == 1.0
    assert compute_hit_at_k([0.0, 1.0, 0.0], k=1) == 0.0
    assert compute_hit_at_k([0.0, 1.0, 0.0], k=2) == 1.0
    assert compute_hit_at_k([0.0, 0.0], k=3) == 0.0


def test_ranking_report_k1() -> None:
    report = ranking_report(top_k=1)
    assert report["top_k"] == 1
    # All scenes with expected poses should have hit in {0, 1} and mrr in [0, 1]
    for row in report["rows"]:
        assert 0.0 <= row["mrr"] <= 1.0
        assert row["hit"] in (0, 1)


import pytest  # noqa: E402
