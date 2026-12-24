"""FastAPI endpoint tests for VietLaw Verifier."""
from unittest.mock import patch

from fastapi.testclient import TestClient

import api


client = TestClient(api.app)


def test_health_endpoint_unloaded():
    with patch.object(api.manager, "bundle", None):
        resp = client.get("/api/health")
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "ok"
    assert data["service"] == "vietlaw-verifier"
    assert data["model_loaded"] is False


def test_metrics_endpoint_returns_reports():
    resp = client.get("/api/metrics")
    assert resp.status_code == 200
    data = resp.json()
    assert "preprocess" in data
    assert "training" in data
    assert "evaluation" in data
    assert data["preprocess"]["corpus"]["num_docs"] == 21
    assert data["training"]["best_val_f1"] > 0.9


def test_verify_text_returns_503_when_checkpoint_missing():
    with patch.object(api.manager, "bundle", None):
        resp = client.post("/api/verify/text", json={"text": "Tín hiệu đèn màu đỏ là cấm đi."})
    assert resp.status_code == 503
    assert "best_legal_fusion.pth" in resp.json()["detail"]


def test_verify_text_with_mocked_verifier():
    fake_bundle = {"device": "cpu", "temperature": 0.6964, "retriever": object()}
    fake_result = {
        "claim": "Tín hiệu đèn màu đỏ là cấm đi.",
        "verdict": "Đúng so với căn cứ",
        "behavior": "Có dấu hiệu vi phạm",
        "relation": 1,
        "source_document": {
            "file_name": "36_2024_QH15_m_444251.docx",
            "doc_number": "36/2024/QH15",
            "link_status": "pending_external_storage",
            "external_url": None,
        },
        "sub_results": [],
    }
    with (
        patch.object(api.manager, "bundle", fake_bundle),
        patch.object(api, "verify_single_claim", return_value=fake_result),
    ):
        resp = client.post(
            "/api/verify/text",
            json={"text": "Tín hiệu đèn màu đỏ là cấm đi.", "top_k": 5, "alpha_dense": 0.25},
        )
    assert resp.status_code == 200
    body = resp.json()
    assert body["claim_count"] == 1
    assert body["temperature"] == 0.6964
    assert body["results"][0]["source_document"]["file_name"] == "36_2024_QH15_m_444251.docx"
