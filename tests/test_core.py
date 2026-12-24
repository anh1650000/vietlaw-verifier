"""Core unit tests for VietLaw Verifier parsing, normalization, rules, and losses."""
import pytest
import torch

from evaluate import retrieval_metrics
from legal_docx import parse_articles, parse_clauses
from model import get_loss_function, legal_tokens, normalize_vietnamese_currency
from verifier import (
    applicability,
    assess_evidence,
    build_source_document_info,
    compare_statement,
    direct_relation,
    extract_claims_from_text,
    modal,
    obligation_relation,
    signal_relation,
    split_compound_claim,
)


class TestCurrencyNormalization:
    @pytest.mark.parametrize(
        "expected,forms",
        [
            (
                "30.000.000",
                ["30 triệu", "30tr", "30Tr", "30 TRIỆU", "30.000.000 đồng", "30,000,000 VND", "30000000đ"],
            ),
            ("10.000", ["10k", "10 nghìn đồng"]),
            ("500.000", ["500 nghìn", "500k", "0,5tr"]),
            ("1.000.000.000", ["1 tỷ", "1 tỉ VNĐ"]),
            ("1.500.000", ["1,5 triệu", "1.5tr"]),
        ],
    )
    def test_currency_forms(self, expected, forms):
        for form in forms:
            raw = f"Mức phạt {form} là bao nhiêu?"
            assert normalize_vietnamese_currency(raw) == f"Mức phạt {expected} VND là bao nhiêu?"
            assert f"vnd{expected.replace('.', '')}" in legal_tokens(raw)

    @pytest.mark.parametrize(
        "text",
        ["không", "10km", "3 kg", "30 triệu người", "màn hình 4K", "10K", "khoản 1 Điều 10"],
    )
    def test_non_currency_preserved(self, text):
        assert normalize_vietnamese_currency(text) == text


class TestDocxStructureParser:
    def test_parse_articles_and_clauses(self):
        lines = [
            "Chương II",
            "Mục 1",
            "Điều 10. Quy tắc chung",
            "1. Người lái xe phải chấp hành quy định sau đây:",
            "a) Đi đúng phần đường và làn đường quy định;",
            "b) Chấp hành hiệu lệnh của người điều khiển giao thông.",
            "2. Người tham gia giao thông phải chú ý quan sát.",
            "Điều 11. Chấp hành báo hiệu",
            "1. Tín hiệu đèn giao thông có ba màu.",
        ]
        meta = {
            "document_id": "36_2024_qh15",
            "domain": "Giao thông",
            "law_name": "Luật Trật tự, an toàn giao thông đường bộ",
            "doc_number": "36/2024/QH15",
            "year": "2024",
            "source": "data/Luat/36_2024_QH15_m_444251.docx",
            "sha256": "abc123",
        }
        articles = parse_articles(meta, lines)
        assert len(articles) == 2
        assert articles[0]["article"] == "Điều 10"
        assert articles[1]["article"] == "Điều 11"

        chunks = parse_clauses(articles[0])
        assert len(chunks) == 3
        assert chunks[0]["clause"] == "Khoản 1"
        assert chunks[0]["point"] == "Điểm a"
        assert "Người lái xe phải chấp hành" in chunks[0]["context"]
        assert chunks[2]["clause"] == "Khoản 2"
        assert chunks[2]["point"] is None


class TestLossesAndMetrics:
    def test_loss_functions_finite_gradients(self):
        logits = torch.tensor([[1.0, -1.0, 0.0], [0.5, 0.2, 2.0]], requires_grad=True)
        labels = torch.tensor([0, 2])
        weights = torch.tensor([1.0, 1.5, 2.0])

        for name in ("cross_entropy", "focal", "label_smoothing", "poly_ce"):
            loss_fn = get_loss_function(name, class_weights=weights)
            loss = loss_fn(logits, labels)
            assert torch.isfinite(loss)
            loss.backward()
            assert torch.isfinite(logits.grad).all()
            logits.grad.zero_()

    def test_retrieval_metrics_math(self):
        scores = retrieval_metrics([1, 6, 10, 0])
        assert scores["Recall@1"] == pytest.approx(0.25)
        assert scores["Recall@5"] == pytest.approx(0.25)
        assert scores["Recall@10"] == pytest.approx(0.75)
        assert scores["Precision@5"] == pytest.approx(0.05)
        assert scores["MRR@10"] == pytest.approx((1.0 + 1 / 6 + 0.1) / 4)


class TestClaimRulesAndSourceMetadata:
    def test_split_compound_claim_preserves_subject_and_tail(self):
        claim = (
            "Người điều khiển xe mô tô hai bánh đội mũ bảo hiểm và vượt đèn đỏ "
            "khi tham gia giao thông đường bộ thì vẫn hợp pháp."
        )
        parts = split_compound_claim(claim)
        assert len(parts) == 2
        assert "đội mũ bảo hiểm" in parts[0]
        assert "vượt đèn đỏ" in parts[1]
        assert "hợp pháp" in parts[0]
        assert "hợp pháp" in parts[1]

    def test_extract_claims_from_short_and_long_text(self):
        short = "Tín hiệu đèn màu đỏ là cấm đi."
        assert extract_claims_from_text(short) == [short]

        long_text = (
            "Hôm nay trời nhiều mây ở khu vực trung tâm thành phố và nhiệt độ ổn định dễ chịu. "
            "Theo Luật 36/2024/QH15, người lái xe mô tô hai bánh phải đội mũ bảo hiểm đúng quy chuẩn kỹ thuật quốc gia. "
            "Mọi hành vi không chấp hành hiệu lệnh đèn tín hiệu giao thông sẽ bị xử phạt tiền theo quy định hiện hành. "
            "Câu văn mô tả thêm không có nội dung pháp lý đáng kể lắm trong bản tin sáng nay."
        )
        claims = extract_claims_from_text(long_text, max_claims=2)
        assert len(claims) == 2
        assert any("mũ bảo hiểm" in c for c in claims)

    def test_modal_and_compare_statement(self):
        base, neg = modal("người lái xe không được vượt đèn đỏ")
        base2, neg2 = modal("người lái xe được vượt đèn đỏ")
        assert base == base2
        assert neg is True
        assert neg2 is False
        assert compare_statement("người lái xe không được vượt đèn đỏ", "người lái xe được vượt đèn đỏ") == 0
        assert compare_statement("người lái xe được đi", "người lái xe được đi") == 1

    def test_direct_relation_for_banned_list_point(self):
        row = {
            "point": "Điểm d",
            "clause": "Khoản 3",
            "context": "Điều 33\n3. Người lái xe mô tô hai bánh không được thực hiện các hành vi sau đây:",
            "content": "d) buông cả hai tay",
            "review": False,
            "transcribed": False,
        }
        rel, _ = direct_relation("Người lái xe mô tô hai bánh không được buông cả hai tay.", row)
        assert rel == 1
        rel_contra, _ = direct_relation("Người lái xe mô tô hai bánh được buông cả hai tay.", row)
        assert rel_contra == 0

    def test_signal_definition_and_obligation_rules(self):
        red_row = {
            "context": "Điều 11. Người tham gia giao thông phải chấp hành báo hiệu đường bộ",
            "content": "c) Tín hiệu đèn màu đỏ là cấm đi.",
        }
        res = signal_relation("khi tham gia giao thông đường bộ, tín hiệu đèn màu đỏ là cấm đi", red_row, [red_row])
        assert res is not None and res[0] == 1

        helmet_res = obligation_relation(
            "người lái xe mô tô hai bánh không đội mũ bảo hiểm vẫn hợp pháp",
            "người lái xe, người được chở trên xe mô tô hai bánh phải đội mũ bảo hiểm",
            "",
        )
        assert helmet_res is not None and helmet_res[0] == 0

    def test_applicability_and_safe_abstention(self):
        row = {
            "content": "Quy định chung",
            "point": None,
            "confidence": 0.40,
            "pred_id": 1,
            "date_priority": 0,
            "truncated": False,
            "effective_date": "2025-01-01",
            "expiry_date": "2027-01-01",
        }
        assert applicability(row, "2024-12-31")[0] == "not_applicable"
        assert applicability(row, "2026-01-01")[0] == "unknown"
        assert assess_evidence("Câu chưa rõ", row, [], "Quy định chung")["verdict"] == "Chưa đủ căn cứ"

    def test_source_document_info_unlinked_and_linked(self, monkeypatch):
        row = {
            "source": "data/Luat/36_2024_QH15_m_444251.docx",
            "doc_number": "36/2024/QH15",
            "law_name": "Luật Trật tự, an toàn giao thông đường bộ",
            "domain": "Giao thông",
            "year": "2024",
            "article": "Điều 11",
            "clause": "Khoản 4",
            "point": "Điểm c",
            "full_citation": "Điểm c, Khoản 4, Điều 11, Luật 36/2024/QH15",
            "context": "4. Tín hiệu đèn giao thông có 03 màu:",
            "content": "c) Tín hiệu đèn màu đỏ là cấm đi.",
        }

        monkeypatch.delenv("EXTERNAL_DOC_BASE_URL", raising=False)
        info_unlinked = build_source_document_info(row, article_content="Toàn văn Điều 11")
        assert info_unlinked["file_name"] == "36_2024_QH15_m_444251.docx"
        assert info_unlinked["external_url"] is None
        assert info_unlinked["link_status"] == "pending_external_storage"

        monkeypatch.setenv("EXTERNAL_DOC_BASE_URL", "https://portfolio.example.com/api/legal-docs/")
        info_linked = build_source_document_info(row, article_content="Toàn văn Điều 11")
        assert info_linked["external_url"] == "https://portfolio.example.com/api/legal-docs/36_2024_QH15_m_444251.docx"
        assert info_linked["link_status"] == "linked"
