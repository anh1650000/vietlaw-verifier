"""Unit tests for the 150-claim real legal benchmark and evaluation metrics."""
import json
from collections import Counter
from pathlib import Path

import pytest

from evaluate_real_claims import compute_metrics, load_benchmark

BENCHMARK_PATH = Path(__file__).resolve().parent.parent / "data" / "benchmark" / "real_claims_150.json"


def test_real_claims_150_schema_and_balance():
    cases = load_benchmark(BENCHMARK_PATH)
    assert len(cases) == 150

    ids = [c["id"] for c in cases]
    assert len(set(ids)) == 150

    counts = Counter(c["label_id"] for c in cases)
    assert counts[0] == 50
    assert counts[1] == 50
    assert counts[2] == 50

    required = {"id", "domain", "claim_type", "claim", "label_id", "rationale"}
    for c in cases:
        assert required.issubset(c.keys())
        assert isinstance(c["claim"], str) and len(c["claim"].strip()) >= 15
        assert c["label_id"] in (0, 1, 2)


def test_compute_metrics_accuracy_and_f1():
    records = [
        {"domain": "Giao thông", "expected_label": 0, "predicted_label": 0, "expected_doc_number": "36/2024/QH15", "expected_article": "11", "doc_hit": True, "article_hit": True},
        {"domain": "Giao thông", "expected_label": 1, "predicted_label": 1, "expected_doc_number": "36/2024/QH15", "expected_article": "33", "doc_hit": True, "article_hit": False},
        {"domain": "Lao động", "expected_label": 2, "predicted_label": 2, "expected_doc_number": None, "expected_article": None, "doc_hit": None, "article_hit": None},
        {"domain": "Lao động", "expected_label": 0, "predicted_label": 1, "expected_doc_number": "45/2019/QH14", "expected_article": "105", "doc_hit": False, "article_hit": False},
    ]
    m = compute_metrics(records)
    assert m["total"] == 4
    assert m["accuracy"] == pytest.approx(0.75)
    assert m["doc_hit_rate"] == pytest.approx(2 / 3, abs=1e-4)
    assert m["article_hit_rate"] == pytest.approx(1 / 3, abs=1e-4)
    assert m["by_domain"]["Giao thông"]["accuracy"] == pytest.approx(1.0)
    assert m["by_domain"]["Lao động"]["accuracy"] == pytest.approx(0.5)
    assert m["confusion_matrix"] == [[1, 1, 0], [0, 1, 0], [0, 0, 1]]
