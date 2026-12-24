"""
src/verifier.py
---------------
Core Vietnamese legal verification engine (framework-agnostic, no Streamlit dependency).

Combines:
  - Hybrid Retrieval (FAISS Dense E5 + Segmented BM25 + RRF)
  - Optional Cross-Encoder Reranking (BAAI/bge-reranker-v2-m3)
  - Rule-based safety checks (direct statement comparison, traffic signal rules,
    obligation polarity checks, compound-claim AND decomposition, effective-date check)
  - Calibrated Multimodal NLI Classifier (logits / temperature scaling)
  - Structured `source_document` metadata ready for external document DB linking.
"""
import json
import os
import re
import unicodedata
from datetime import date
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
from PIL import Image
from transformers import AutoTokenizer

from legal_docx import LEGAL_CORPUS_DIR, sha256
from model import (
    ALPHA_DENSE,
    E5_MODEL_NAME,
    E5_RETRIEVER_DIR,
    EVIDENCE_TOP_K,
    LABEL_NAMES,
    MODELS_DIR,
    PHOBERT_MODEL_NAME,
    RERANK_TOP_K,
    LegalMultimodalVerifier,
    LegalReranker,
    encode_nli_pairs,
    get_image_transform,
    normalize_query,
    pdf_retriever,
)

# ================= VERIFICATION THRESHOLDS & LABELS =================
NLI_MIN_CONFIDENCE = 0.55
NLI_RERANK_WEIGHT = 0.05
VERDICTS = ("Sai so với căn cứ", "Đúng so với căn cứ", "Chưa đủ căn cứ")
RISK = "Có dấu hiệu vi phạm"
COMPLIANT = "Phù hợp quy định"
CONDITIONAL = "Phụ thuộc điều kiện"
UNSPECIFIED = "Chưa đủ dữ kiện"
NLI_NAMES = ("Bác bỏ", "Xác nhận", "Trung lập")

TRACE_FIELDS = (
    "chunk_id", "domain", "doc_number", "article", "clause", "point", "content", "context", "source",
    "page", "page_end", "bm25_score", "faiss_score", "rrf_score", "rrf_rank", "matched",
    "exact_phrases", "linked_context", "version", "consolidation_number", "effective_status",
    "retrieval_rank", "logits", "probs", "pred_label", "pred_id", "truncated",
)

BASE_DIR = Path(__file__).resolve().parent.parent

_SIGNAL_COLOR_RE = re.compile(
    r"\b(?:đèn(?:\s+tín hiệu)?(?:\s+giao thông)?|tín hiệu(?:\s+đèn)?(?:\s+giao thông)?)"
    r"\s+(?:chuyển\s+|màu\s+)?(đỏ|vàng|xanh)\b"
)
_CLAUSE_SPLIT_RE = re.compile(
    r"[,;]\s*(?:còn|nhưng|đồng thời)\s+|\s+và\s+(?=(?:không\s+)?(?:vượt|đội|sử dụng|dùng|che|đi|chạy|lái|chở|uống|đỗ|dừng)\b)",
    flags=re.I,
)
_SUBJECT_PREFIX_RE = re.compile(
    r"^(?P<subj>(?:người(?:\s+điều khiển|\s+lái|\s+ngồi sau|\s+được chở|\s+tham gia giao thông)?"
    r"(?:\s+xe\s+(?:mô tô|gắn máy|máy|đạp|ô tô|tải|khách)(?:\s+(?:hai|ba)\s+bánh)?)?))\s+(?P<rest>.+)$",
    flags=re.I,
)
_TAIL_CLAUSE_RE = re.compile(
    r"^(?P<body>.+?)(?P<tail>(?:\s+khi\s+tham gia giao thông(?: đường bộ)?)?"
    r"\s+(?:thì|sẽ|vẫn|là|có|không)\s+(?:vẫn\s+)?(?:hợp pháp|vi phạm|bị cấm|đúng quy định|sai quy định|được phép|bị phạt).*)$",
    flags=re.I,
)


def parse_iso_date(raw: Optional[str]) -> Optional[str]:
    """Parse ISO (YYYY-MM-DD) or Vietnamese (DD/MM/YYYY) date strings into ISO format."""
    if not raw:
        return None
    s = str(raw).strip()
    try:
        return date.fromisoformat(s).isoformat()
    except ValueError:
        m = re.fullmatch(r"(\d{1,2})/(\d{1,2})/(\d{4})", s)
        if not m:
            return None
        try:
            return date(int(m.group(3)), int(m.group(2)), int(m.group(1))).isoformat()
        except ValueError:
            return None


def _extract_doc_year(row: dict) -> int:
    """Extract issuance or effective year to break ties in favor of newer legal documents."""
    for key in ("version_from", "effective_date"):
        d = parse_iso_date(row.get(key))
        if d:
            return int(d[:4])
    for key in ("doc_number", "source", "full_citation"):
        m = re.search(r"\b(19\d{2}|20\d{2})\b", str(row.get(key) or ""))
        if m:
            return int(m.group(1))
    return 0


def _doc_is_after_as_of(row: dict, as_of_iso: str) -> bool:
    """Return True if a document took effect after the requested reference date."""
    start = parse_iso_date(row.get("version_from")) or parse_iso_date(row.get("effective_date"))
    if start:
        return start > as_of_iso
    year = _extract_doc_year(row)
    return bool(year and year > int(as_of_iso[:4]))


def build_source_document_info(row: Dict[str, Any], article_content: str = "") -> Dict[str, Any]:
    """
    Build structured source-file metadata attached to every citation card.

    When `EXTERNAL_DOC_BASE_URL` is configured (e.g., a Vercel Portfolio DB or Blob URL),
    `external_url` automatically links to `<EXTERNAL_DOC_BASE_URL>/<file_name>`.
    Otherwise `link_status` is `"pending_external_storage"` so the UI can show a clean
    preview modal with document info until files are uploaded.
    """
    rel_path = str(row.get("source") or "").replace("\\", "/").strip()
    file_name = Path(rel_path).name if rel_path else ""
    base_url = os.getenv("EXTERNAL_DOC_BASE_URL", "").strip().rstrip("/")
    external_url = f"{base_url}/{file_name}" if (base_url and file_name) else None
    year_val = row.get("year") or (_extract_doc_year(row) or None)

    return {
        "file_name": file_name,
        "relative_path": rel_path or None,
        "doc_number": row.get("doc_number") or "",
        "law_name": row.get("law_name") or "",
        "domain": row.get("domain") or "Pháp luật chung",
        "year": str(year_val) if year_val else None,
        "article": row.get("article") or "",
        "clause": row.get("clause") or None,
        "point": row.get("point") or None,
        "full_citation": row.get("full_citation") or "",
        "context": row.get("context") or "",
        "excerpt": row.get("content") or "",
        "article_content": article_content or row.get("content") or "",
        "effective_status": row.get("effective_status") or "unknown",
        "effective_date": row.get("effective_date") or None,
        "external_url": external_url,
        "link_status": "linked" if external_url else "pending_external_storage",
    }


def split_compound_claim(claim: str) -> List[str]:
    """
    Split a compound Vietnamese legal claim into atomic sub-clauses while preserving
    shared subjects and conclusion tails so each clause retrieves its own law article.
    """
    cleaned = re.sub(r"\s+", " ", (claim or "").strip())
    if not _CLAUSE_SPLIT_RE.search(cleaned):
        return [cleaned]

    raw_parts = [p.strip(" ,;") for p in _CLAUSE_SPLIT_RE.split(cleaned) if p.strip(" ,;")]
    if len(raw_parts) <= 1:
        return [cleaned]

    first_part = raw_parts[0]
    m_subj = _SUBJECT_PREFIX_RE.match(first_part)
    subject = m_subj.group("subj").strip() if m_subj else ""
    if m_subj:
        raw_parts[0] = m_subj.group("rest").strip()

    last_part = raw_parts[-1]
    m_tail = _TAIL_CLAUSE_RE.match(last_part)
    tail = m_tail.group("tail").strip() if m_tail else ""
    if m_tail:
        raw_parts[-1] = m_tail.group("body").strip()

    rebuilt: List[str] = []
    for p in raw_parts:
        p = p.strip(" ,;.")
        if not p:
            continue
        clause = f"{subject} {p}".strip() if subject else p
        if tail and not re.search(
            r"\b(?:hợp pháp|vi phạm|bị cấm|đúng quy định|sai quy định|được phép|bị phạt)\b",
            clause,
            re.I,
        ):
            clause = f"{clause} {tail}".strip()
        if not clause.endswith("."):
            clause += "."
        rebuilt.append(clause)

    return rebuilt if len(rebuilt) > 1 else [cleaned]


def load_ocr_engine(use_gpu: bool):
    """Instantiate the Vietnamese OCR engine lazily."""
    from vietnamese_ocr import VietnameseOCREngine

    return VietnameseOCREngine(use_gpu=use_gpu)


def load_system(ckpt_path: Path = MODELS_DIR / "best_legal_fusion.pth", enable_reranker: bool = True) -> Optional[Dict[str, Any]]:
    """
    Load the trained LegalMultimodalVerifier checkpoint, tokenizers, calibrated temperature,
    hybrid FAISS+BM25 retriever, and optional Cross-Encoder reranker.
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt_path = Path(ckpt_path)
    if not ckpt_path.exists():
        return None

    reranker = LegalReranker() if enable_reranker else None
    if reranker is not None:
        reranker.load(device)

    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    cfg = ckpt["config"]
    if cfg["num_classes"] != len(LABEL_NAMES) or list(cfg["label_names"]) != LABEL_NAMES:
        raise ValueError("Checkpoint label order does not match training configuration.")
    if cfg["e5_name"] != E5_MODEL_NAME or cfg["phobert_name"] != PHOBERT_MODEL_NAME:
        raise ValueError("Checkpoint encoders do not match tokenizer configuration.")

    e5_src = str(E5_RETRIEVER_DIR) if E5_RETRIEVER_DIR.exists() else E5_MODEL_NAME

    model = LegalMultimodalVerifier(
        num_classes=cfg["num_classes"],
        fusion_mode=cfg["fusion_mode"],
        e5_name=e5_src,
        phobert_name=cfg["phobert_name"],
        vision_backbone=cfg["vision_backbone"],
        freeze_layers=cfg["freeze_layers"],
        activation_name=cfg["activation_name"],
        dropout=cfg["dropout"],
        pretrained_vision=False,
    ).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    use_pho = cfg["fusion_mode"] in {"dual_transformer", "phobert_only"}
    e5_tok = AutoTokenizer.from_pretrained(e5_src)
    pho_tok = AutoTokenizer.from_pretrained(PHOBERT_MODEL_NAME) if use_pho else None
    img_tf = get_image_transform()

    retriever = pdf_retriever()
    has_kb = retriever.load()

    articles: Dict[str, str] = {}
    articles_file = LEGAL_CORPUS_DIR / "articles.jsonl"
    if has_kb and articles_file.exists():
        with articles_file.open(encoding="utf-8") as f:
            articles = {a["article_id"]: a["content"] for a in map(json.loads, f)}

    temperature = max(float(ckpt.get("temperature", 1.0)), 1e-3)

    return {
        "articles": articles,
        "device": device,
        "cfg": cfg,
        "model": model,
        "e5_tok": e5_tok,
        "pho_tok": pho_tok,
        "img_tf": img_tf,
        "retriever": retriever if has_kb else None,
        "reranker": reranker,
        "temperature": temperature,
        "best_val_f1": float(ckpt.get("best_val_f1", 0.0)),
    }


def extract_claims_from_text(raw_text: str, max_claims: int = 5) -> List[str]:
    """Extract up to `max_claims` key legal assertions from a sentence, paragraph, or article."""
    cleaned = re.sub(r"\s+", " ", raw_text or "").strip()
    if not cleaned:
        return []
    if len(cleaned) <= 260:
        return [cleaned]

    raw_parts = [s.strip() for s in re.split(r"(?<=[.!?])\s+", cleaned) if s.strip()]
    merged: List[str] = []
    for part in raw_parts:
        if merged and re.search(
            r"(?:^\d+[a-zđ]?\.$|(?:^|\s)(?:Điều\s+\d+[a-zđ]?|Khoản\s+\d+|Điểm\s+[a-zđ])\.$)",
            merged[-1],
            flags=re.IGNORECASE,
        ):
            merged[-1] = f"{merged[-1]} {part}"
        else:
            merged.append(part)

    sentences = [s for s in merged if len(s) >= 25]
    if not sentences:
        return [cleaned]

    legal_hints = (
        "được", "phải", "cấm", "phạt", "tuổi", "ngày", "tháng", "năm",
        "đồng", "triệu", "quyền", "luật", "nghị định",
    )
    scored = sorted(
        sentences,
        key=lambda s: sum(1 for h in legal_hints if h in s.lower()) + (1 if re.search(r"\d", s) else 0),
        reverse=True,
    )
    return scored[:max_claims]


def clean_statement(text: str) -> str:
    norm = " ".join(unicodedata.normalize("NFC", text or "").casefold().split())
    return re.sub(r"^(?:\d+[a-zđ]?\.|[a-zđ]\))\s*", "", norm).rstrip(".;")


def modal(text: str) -> Tuple[str, Optional[bool]]:
    """Extract a single modal polarity verb while preserving subject, numbers, and conditions."""
    matches = list(re.finditer(r"\b(không\s+)?(được|phải|có quyền|thừa nhận)\b", text))
    neg_count = len(re.findall(r"\bkhông\b", text))
    if len(matches) != 1 or neg_count != int(bool(matches[0][1])):
        return text, None
    m = matches[0]
    return text[: m.start()] + text[m.start(2) :], bool(m[1])


def compare_statement(claim: str, evidence: str) -> Optional[int]:
    if claim == evidence:
        return 1
    lhs, negative = modal(claim)
    rhs, denied = modal(evidence)
    if lhs == rhs and negative is not None and denied is not None and negative != denied:
        return 0
    return None


def direct_relation(claim: str, row: dict) -> Tuple[Optional[int], str]:
    """Compare full normalized propositions without relying on loose lexical synonyms."""
    q = clean_statement(claim)
    body = clean_statement(row.get("content", ""))
    if not re.search(r"\w", q) or "?" in q or row.get("transcribed") or row.get("review"):
        return None, ""

    if not row.get("point"):
        relation = compare_statement(q, body)
        if relation is not None:
            return relation, "Đối chiếu toàn bộ mệnh đề và cực tính, bỏ ký hiệu đánh số."

        main, sep, conditions = body.partition(" trong trường hợp ")
        if sep and " hoặc " in conditions and not re.search(r"\b(và|đồng thời|trừ|nếu|nhưng)\b|[;:]", conditions):
            for condition in re.split(r",\s*hoặc\s+|,\s*|\s+hoặc\s+", conditions):
                cond_clean = condition.strip()
                suffix = " trong trường hợp " + cond_clean
                if cond_clean and q.endswith(suffix):
                    relation = compare_statement(q.removesuffix(suffix), main)
                    if relation is not None:
                        return relation, "Chủ thể và hành vi khớp, tình tiết thuộc một nhánh điều kiện được liệt kê."
        return None, ""

    clause = row.get("clause")
    if not clause:
        return None, ""
    ctx = row.get("context", "")
    marker = f"{str(clause).split()[-1]}. "
    if "\n" + marker in ctx:
        lead_raw = ctx.partition("\n" + marker)[2]
    elif ctx.startswith(marker):
        lead_raw = ctx.removeprefix(marker)
    else:
        lead_raw = ctx.partition(marker)[2]
    lead = clean_statement(lead_raw)
    if not lead or re.search(r"\b(trừ|ngoại trừ|nhưng)\b", body):
        return None, ""

    ban = re.fullmatch(r"(.+?) không được thực hiện các hành vi sau đây:", lead)
    exception = re.fullmatch(r"(.+?) chỉ được (.+?), trừ những trường hợp sau thì được (.+):", lead)
    if not (ban or exception):
        return None, ""

    subject = (ban or exception)[1]
    subjects = [subject]
    if subject.startswith("người lái xe ") and all(s.startswith("xe ") for s in subject.split(", ")[1:]):
        subjects.append(subject.split(", ")[0])

    for actor in subjects:
        if ban:
            relation = compare_statement(q, f"{actor} không được {body}")
            if relation is not None:
                return relation, "Hành vi nằm trong danh sách cấm của khoản, chủ thể khớp lời dẫn."
        if exception and q.startswith("khi " + body + ", "):
            relation = compare_statement(q.removeprefix("khi " + body + ", "), f"{actor} được {exception[3]}")
            if relation is not None:
                return relation, "Đã khớp chủ thể, ngoại lệ nêu ở điểm và giới hạn trong lời dẫn khoản."
    return None, ""


def asserted_permission(q: str) -> Optional[bool]:
    if "?" in q:
        return None
    if re.search(
        r"\b(?:không|chưa|chẳng)\s+(?:vi phạm|bị cấm|trái\s+(?:pháp luật|luật)|phải\s+(?:là\s+)?vi phạm)\b",
        q,
    ):
        return True
    if re.search(
        r"\b(?:(?:không|chưa|chẳng)\s+(?:hề\s+|phải\s+(?:là\s+)?)?(?:được(?:\s+phép)?|hợp pháp|có quyền)"
        r"|bị cấm|trái\s+(?:pháp luật|luật)|(?:là|luôn|sẽ)\s+vi phạm)\b",
        q,
    ):
        return False
    if re.search(r"\b(?:được phép|được\s+(?:đi|vượt|sử dụng|dùng)|hợp pháp|được quyền)\b", q):
        return True
    return None


def obligation_relation(q: str, body: str, lead: str):
    if "?" in q or re.search(r"\b(?:dắt|đẩy|sửa|bán|đỗ|rửa|mua|thuê|dựng) (?:chiếc )?xe\b", q):
        return None
    if not re.search(r"\b(?:xe máy|xe gắn máy|(?:xe )?mô tô(?: hai bánh| ba bánh)?)\b", q):
        return None
    if re.search(r"\b(?:xe đạp|ô tô|xe ưu tiên|trẻ em|cấp cứu|ngoại lệ|trong nhà|sân riêng)\b", q):
        return None

    passenger = bool(re.search(r"được chở|ngồi sau|ngồi trên|hành khách", q))
    role = "người được chở" if passenger else "người lái xe"
    permission = asserted_permission(q)

    if (
        "phải đội mũ bảo hiểm" in body
        and role in body
        and "xe mô tô" in body
        and re.search(r"đội (?:mũ|nón)(?: bảo hiểm)?\b", q)
    ):
        if re.search(r"\b(?:cài quai|quy chuẩn|mũ giả|mũ vải|mũ lưỡi trai|không phải là|không cần phải không)\b", q):
            return None
        reason = "Khoản này đặt nghĩa vụ đội mũ cho đúng nhóm người và phương tiện."
        if re.search(r"cây số|\bkm\b|quãng đường", q):
            reason += " Khoản này không đặt ngưỡng quãng đường để miễn nghĩa vụ."
        if re.search(r"\bkhông đội\b", q):
            if permission is not None:
                return int(not permission), RISK, reason
        elif re.search(r"\b(?:khỏi|không cần|không phải|không bắt buộc(?: phải)?)\s+đội\b", q):
            if re.search(r"\b(?:là sai|không đúng|sai quy định)\b", q):
                return 1, RISK, reason
            return 0, RISK, reason
        elif re.search(r"\b(?:phải|bắt buộc)\s+đội\b", q):
            return 1, UNSPECIFIED, reason

    if (
        role in lead
        and "không được thực hiện các hành vi" in lead
        and re.match(r"sử dụng ô(?:,|$)", body)
        and re.search(r"\b(?:sử dụng|dùng|che) ô\b", q)
        and permission is not None
        and not re.search(r"không (?:sử dụng|dùng|che)", q)
    ):
        return int(not permission), RISK, "Lời dẫn xác định nhóm chủ thể bị cấm và điểm liệt kê hành vi dùng ô."
    return None


def signal_relation(q: str, row: dict, candidates: List[dict]):
    body = clean_statement(row.get("content", ""))
    signal = re.match(r"tín hiệu đèn màu (\w+) (.+)", body)
    if not signal or "phải chấp hành" not in clean_statement(row.get("context", "")):
        return None
    colors = _SIGNAL_COLOR_RE.findall(q)
    if set(colors) != {signal[1]}:
        return None

    if signal[2] == "là cấm đi" and re.search(r"\b(?:là\s+)?cấm\s+đi\b", q):
        if re.search(r"\bkhông\s+(?:phải\s+)?(?:là\s+)?cấm\s+đi\b", q):
            return 0, RISK, "Điểm này quy định rõ tín hiệu đèn màu đỏ là cấm đi."
        return 1, RISK, "Khớp trực tiếp định nghĩa trong luật: tín hiệu đèn màu đỏ là cấm đi."
    if signal[2].startswith("là được đi") and re.search(r"\b(?:là\s+)?được\s+đi\b", q):
        if re.search(r"\bkhông\s+được\s+đi\b", q):
            return 0, COMPLIANT, "Điểm này quy định tín hiệu đèn màu xanh là được đi."
        return 1, COMPLIANT, "Khớp trực tiếp định nghĩa trong luật: tín hiệu đèn màu xanh là được đi."

    same = [
        c for c in candidates
        if c.get("version") == row.get("version")
        and c.get("article_id") == row.get("article_id")
        and "thứ tự ưu tiên" in clean_statement(c.get("context", ""))
    ]
    officer = next((c for c in same if "hiệu lệnh của người điều khiển" in clean_statement(c.get("content", ""))), None)
    light = next((c for c in same if clean_statement(c.get("content", "")) == "tín hiệu đèn giao thông"), None)
    if (
        not officer
        or not light
        or (officer.get("page", 0), officer.get("line", 0)) >= (light.get("page", 0), light.get("line", 0))
    ):
        return 2, CONDITIONAL, "Chưa đối chiếu đủ các điểm về thứ tự ưu tiên báo hiệu."

    if re.search(r"xe ưu tiên|cấp cứu|cứu hỏa|chữa cháy|cứu nạn|đèn phụ|rẽ phải|mũi tên|bị hỏng", q):
        return 2, CONDITIONAL, "Cần xác định loại xe, nhiệm vụ và báo hiệu áp dụng."

    permission = asserted_permission(q)
    order = bool(re.search(r"(?:hiệu lệnh|lệnh|ra hiệu) (?:cho (?:đi|qua)|đi tiếp)", q))
    if order and not re.search(r"không (?:có )?(?:hiệu lệnh|lệnh)", q):
        if "người điều khiển giao thông" in q and permission is not None and "dừng" not in q:
            return int(permission), COMPLIANT, "Hiệu lệnh cho đi của người điều khiển giao thông được ưu tiên trước tín hiệu đèn."
        return 2, CONDITIONAL, "Cần xác minh chủ thể và nội dung hiệu lệnh."
    if "hiệu lệnh" in q and "không có hiệu lệnh" not in q:
        return 2, CONDITIONAL, "Phải làm rõ hiệu lệnh có mức ưu tiên cao hơn đèn."
    if re.search(r"không vượt|không đi tiếp|không phải là|không bị cấm", q):
        return 2, UNSPECIFIED, "Không đủ cơ sở để suy ngược từ phủ định hành vi."

    movement = bool(re.search(r"\b(vượt|đi tiếp|đi qua|không dừng(?: lại)?)\b", q))
    if signal[2] == "là cấm đi" and (movement or re.search(r"được (?:phép )?đi\b", q)) and permission is not None:
        return int(not permission), RISK, (
            "Tín hiệu đang xét cấm đi. Đối chiếu trong trường hợp thông thường, "
            "không có hiệu lệnh ưu tiên cho đi và không thuộc diện xe ưu tiên được ngoại lệ."
        )

    required_phrases = (
        "phải dừng lại trước vạch dừng", "đang đi trên vạch dừng",
        "đã đi qua vạch dừng", "được đi tiếp", "nhấp nháy", "phải quan sát",
    )
    if not all(s in body for s in required_phrases):
        return None

    detail = (
        "Thông thường phải dừng trước vạch. Đang trên hoặc đã qua vạch khi đèn đổi màu thì được đi tiếp. "
        "Đèn nhấp nháy cho phép đi kèm nghĩa vụ quan sát, giảm tốc độ hoặc dừng nhường đường."
    )
    if "?" in q:
        return 2, CONDITIONAL, detail
    if "nhấp nháy" in q:
        if "không nhấp nháy" not in q and re.search(r"không (?:cần|phải) quan sát", q):
            return 0, RISK, detail
        return 2, CONDITIONAL, detail
    if re.search(r"\b(?:đã (?:đi )?qua|đang (?:đi )?trên) vạch", q) and "chưa" not in q:
        if permission is not None and "đi tiếp" in q:
            return int(permission), COMPLIANT, detail
    if re.search(r"chưa (?:đến|tới) vạch|còn (?:ở )?trước vạch", q):
        if re.search(r"không (?:phải|cần) dừng", q) or (permission is True and movement):
            return 0, RISK, detail
        if permission is False and re.search(r"\b(?:không dừng(?: lại)?|vượt|đi tiếp|đi qua)\b", q):
            return 1, RISK, detail
        if "phải dừng" in q:
            return 1, UNSPECIFIED, detail
    if movement and re.search(r"luôn|mọi trường hợp|lúc nào cũng", q) and permission is not None:
        return 0, CONDITIONAL, detail
    return 2, CONDITIONAL, detail


def evidence_reading(claim: str, row: dict, others: List[dict]):
    q = clean_statement(claim)
    if not row.get("review") and not row.get("transcribed"):
        signal = signal_relation(q, row, others)
        if signal:
            return signal
        duty = obligation_relation(q, clean_statement(row.get("content", "")), clean_statement(row.get("context", "")))
        if duty:
            return duty
    relation, proof = direct_relation(claim, row)
    return relation, UNSPECIFIED, proof


def applicability(row: dict, day: Optional[str]) -> Tuple[str, str]:
    d = parse_iso_date(day)
    if not d:
        return "unknown", "unknown"
    start = parse_iso_date(row.get("version_from")) or parse_iso_date(row.get("effective_date"))
    end = parse_iso_date(row.get("version_until"))
    expiry = parse_iso_date(row.get("expiry_date"))
    superseded = parse_iso_date(row.get("superseded_from"))
    if (
        (start and d < start)
        or (end and d > end)
        or (expiry and d >= expiry)
        or (superseded and d >= superseded)
    ):
        return "not_applicable", "outside_version"

    checked_from = parse_iso_date(row.get("checked_from"))
    checked_through = parse_iso_date(row.get("checked_through"))
    if row.get("check_source") and checked_from and checked_through and checked_from <= d <= checked_through:
        return "verified", "verified_interval"
    return "unknown", "unknown"


def _has_other_rights_limit(best_content: str, exceptions: List[str]) -> bool:
    best_low = best_content.lower()
    if "không có quyền" in best_low or "có quyền" not in best_low:
        return False
    return any("không có quyền" in s.lower() and s.strip().lower() not in best_low for s in exceptions)


def assess_evidence(claim: str, best: dict, alternatives: List[dict], article: str, as_of: Optional[str] = None) -> Dict[str, Any]:
    """Synthesize rule-based checks, NLI confidence, conflicts, exceptions, and effective dates."""
    sentences = re.split(r"(?<!\d\.)(?<=[.;])\s+", " ".join((article or "").split()))
    conditions = [s for s in sentences if re.search(r"\b(nếu|khi|trường hợp|điều kiện|từ đủ|dưới|phải)\b", s, re.I)]
    exceptions = [s for s in sentences if re.search(r"\b(trừ|ngoại lệ|không áp dụng|nhưng|không có quyền)\b", s, re.I)]
    pool = [best, *alternatives]

    relation, behavior, proof = evidence_reading(claim, best, pool)
    status, scope = applicability(best, as_of)
    conflicts: List[str] = []
    reasons: List[str] = []

    for other in alternatives:
        vote, _, _ = evidence_reading(claim, other, pool)
        if vote in (0, 1) and relation in (0, 1) and vote != relation and other.get("date_priority", 0) >= 0:
            conflicts.append(other.get("full_citation", ""))

    best_content = best.get("content", "")
    rights_limited = (
        relation is not None
        and not best.get("point")
        and "trường hợp" not in best_content.lower()
        and _has_other_rights_limit(best_content, exceptions)
    )
    if rights_limited:
        reasons.append("Có giới hạn quyền ở khoản khác, cần làm rõ tình tiết áp dụng.")
    if conflicts:
        reasons.append("Có căn cứ cùng phạm vi nhưng trái chiều, cần giải quyết xung đột.")
    if best.get("truncated", False):
        reasons.append("Lưu ý: Đầu vào dài hơn giới hạn token của mô hình nên một phần cuối điều luật đã được cắt gọn.")

    if relation is None:
        if best.get("confidence", 0.0) < NLI_MIN_CONFIDENCE or best.get("pred_id") == 2:
            reasons.append("Chưa đối chiếu đủ chủ thể/hành vi bằng quy tắc và NLI chưa đủ độ tin cậy.")
            if exceptions:
                reasons.append("Cần xác định thêm trường hợp ngoại lệ trong điều này.")
    elif relation in (0, 1) and best.get("pred_id") != relation and best.get("confidence", 0.0) >= NLI_MIN_CONFIDENCE:
        reasons.append("Dự đoán NLI có độ tin cậy cao khác với đối chiếu mệnh đề.")
        if behavior == UNSPECIFIED:
            relation = None

    if conflicts or rights_limited:
        relation, behavior = None, UNSPECIFIED

    if status == "not_applicable":
        reasons.append("Phiên bản văn bản đã truy xuất không áp dụng tại ngày yêu cầu.")
    elif status != "verified":
        reasons.append("Chưa có metadata ngày hiệu lực đầy đủ; đang đối chiếu theo văn bản mới nhất trong kho.")

    if relation is None:
        if best.get("confidence", 0.0) >= NLI_MIN_CONFIDENCE and best.get("pred_id") in (0, 1):
            relation = best["pred_id"]
            behavior = RISK if relation == 0 else COMPLIANT
        else:
            relation = 2

    return {
        "verdict": VERDICTS[relation],
        "evidence_relation": NLI_NAMES[relation],
        "behavior": behavior,
        "legal_applicability": status,
        "effective_status": scope,
        "effective_date": best.get("effective_date"),
        "version_from": best.get("version_from"),
        "verified_through": best.get("checked_through"),
        "applied_verdict": behavior if status != "not_applicable" and behavior in (RISK, COMPLIANT) else None,
        "reasons": reasons,
        "conditions": conditions,
        "exceptions": exceptions,
        "conflicts": conflicts,
        "article_content": article,
        "relation": relation,
        "proof": proof,
    }


def insufficient(claim: str, message: str) -> Dict[str, Any]:
    return {
        "claim": claim,
        "verdict": VERDICTS[2],
        "behavior": UNSPECIFIED,
        "evidence_relation": NLI_NAMES[2],
        "legal_applicability": "unknown",
        "effective_status": "unknown",
        "effective_date": None,
        "applied_verdict": None,
        "reasons": [message],
        "error": message,
        "candidates": [],
        "sub_results": [],
        "source_document": None,
    }


def _resolve_as_of(claim: str, as_of: Optional[str]) -> Tuple[Optional[str], Optional[str]]:
    if as_of is not None:
        parsed = parse_iso_date(as_of)
        return (parsed, None) if parsed else (None, "Ngày không hợp lệ.")
    dates = re.findall(r"\b\d{1,2}/\d{1,2}/\d{4}\b", claim)
    if len(dates) > 1:
        return None, "Cần chọn ngày xảy ra tình huống."
    if dates:
        parsed = parse_iso_date(dates[0])
        return (parsed, None) if parsed else (None, "Ngày không hợp lệ.")
    return date.today().isoformat(), None


@torch.no_grad()
def _verify_atomic_claim(
    sys_bundle: dict,
    claim: str,
    as_of_iso: str,
    pil_img: Optional[Image.Image] = None,
    visual_cues_vec: Optional[np.ndarray] = None,
    top_k: int = EVIDENCE_TOP_K,
    alpha_dense: float = ALPHA_DENSE,
) -> Dict[str, Any]:
    """Verify a single atomic claim using hybrid retrieval, optional reranking, and calibrated NLI."""
    device = sys_bundle["device"]
    cfg = sys_bundle["cfg"]
    model = sys_bundle["model"]
    retriever = sys_bundle["retriever"]
    temperature = max(float(sys_bundle.get("temperature", 1.0)), 1e-3)

    candidates = retriever.search(
        query=claim,
        tokenizer=sys_bundle["e5_tok"],
        device=device,
        top_k=RERANK_TOP_K,
        alpha_dense=alpha_dense,
        max_len=cfg["max_len"],
    )
    if sys_bundle.get("reranker") is not None:
        candidates = sys_bundle["reranker"].rerank(claim, candidates, max_len=cfg["max_len"])
    if not candidates or not any(c.get("matched") for c in candidates):
        return insufficient(claim, "Không tìm thấy điều luật phù hợp trong kho dữ liệu.")

    use_e5 = cfg["fusion_mode"] in {"dual_transformer", "e5_only"}
    use_pho = cfg["fusion_mode"] in {"dual_transformer", "phobert_only"}

    img_inputs: Dict[str, torch.Tensor] = {}
    if pil_img is not None and visual_cues_vec is not None:
        img_inputs = {
            "images": sys_bundle["img_tf"](pil_img.convert("RGB")).unsqueeze(0).to(device),
            "visual_cues": torch.tensor(visual_cues_vec, dtype=torch.float32).unsqueeze(0).to(device),
            "has_image": torch.ones((1, 1), dtype=torch.float32, device=device),
        }

    checked = set()
    evaluated: List[Dict[str, Any]] = []
    claim_nli = unicodedata.normalize("NFC", " ".join(claim.split()))

    for rank, cand in enumerate(candidates, 1):
        src = cand.get("source")
        if src and cand.get("sha256") and src not in checked:
            path = BASE_DIR / src
            if not path.is_file() or sha256(path) != cand["sha256"]:
                return insufficient(claim, "Nguồn văn bản (.docx) đã thay đổi. Cần chạy lại preprocess_eda.py.")
            checked.add(src)

        text = f"{cand.get('context', '')} {cand.get('content', '')}".strip()
        encoded, cut = encode_nli_pairs(
            [claim_nli],
            [text],
            sys_bundle["e5_tok"] if use_e5 else None,
            sys_bundle["pho_tok"] if use_pho else None,
            cfg["max_len"],
            True,
        )
        inputs = {k: v.to(device) for k, v in encoded.items()}
        inputs.update(img_inputs)

        raw_logits = model(**inputs)
        calibrated_logits = raw_logits / temperature
        probs = torch.softmax(calibrated_logits, dim=1).squeeze(0).cpu().numpy()
        pred_id = int(np.argmax(probs))
        decisiveness = float(max(probs[0], probs[1])) if pred_id in (0, 1) else float(probs[2]) * 0.4
        rank_score = cand["hybrid_score"] * (1 - NLI_RERANK_WEIGHT) + decisiveness * NLI_RERANK_WEIGHT

        art_text = sys_bundle["articles"].get(cand.get("article_id"), cand.get("content", ""))
        eff_scope = applicability(cand, as_of_iso)[1]
        enriched = {
            **cand,
            "retrieval_rank": rank,
            "effective_status": eff_scope,
            "direct": direct_relation(claim, cand)[0] is not None,
            "nli_input": text,
            "pred_id": pred_id,
            "truncated": cut[0],
            "pred_label": NLI_NAMES[pred_id],
            "logits": raw_logits[0].cpu().tolist(),
            "temperature": temperature,
            "confidence": float(probs[pred_id]),
            "probs": {NLI_NAMES[i]: float(probs[i]) for i in range(3)},
            "rank_score": rank_score,
        }
        enriched["source_document"] = build_source_document_info(enriched, article_content=art_text)
        evaluated.append(enriched)

    evaluated.sort(
        key=lambda x: (
            not _doc_is_after_as_of(x, as_of_iso),
            x["direct"],
            bool(x.get("exact_phrases")),
            bool(x.get("linked_context")),
            x["rank_score"],
            _extract_doc_year(x),
        ),
        reverse=True,
    )
    best = evaluated[0]
    article_text = sys_bundle["articles"].get(best.get("article_id"), best.get("content", ""))
    details = assess_evidence(claim, best, evaluated[1:], article_text, as_of_iso)

    return {
        "claim": claim,
        "normalized": normalize_query(claim),
        "as_of": as_of_iso,
        "temperature": temperature,
        "best": best,
        "source_document": best["source_document"],
        "alternatives": evaluated[:top_k],
        "candidates": sorted(evaluated, key=lambda x: x["retrieval_rank"]),
        "sub_results": [],
        **details,
    }


@torch.no_grad()
def verify_single_claim(
    sys_bundle: dict,
    claim: str,
    pil_img: Optional[Image.Image] = None,
    visual_cues_vec: Optional[np.ndarray] = None,
    top_k: int = EVIDENCE_TOP_K,
    alpha_dense: float = ALPHA_DENSE,
    as_of: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Verify either a single claim or a compound claim using AND aggregation across clauses:
      - If any clause is Refuted -> overall Refuted.
      - If all clauses are Supported -> overall Supported.
      - Otherwise -> Insufficient Evidence.
    """
    if sys_bundle["retriever"] is None:
        return insufficient(claim, "Kho luật FAISS/BM25 chưa sẵn sàng. Hãy chạy preprocess_eda.py và train.py để dựng chỉ mục.")

    as_of_iso, err = _resolve_as_of(claim, as_of)
    if err or not as_of_iso:
        return insufficient(claim, err or "Ngày không hợp lệ.")

    sub_claims = split_compound_claim(claim)
    if len(sub_claims) == 1:
        return _verify_atomic_claim(
            sys_bundle, sub_claims[0], as_of_iso, pil_img, visual_cues_vec, top_k, alpha_dense
        )

    sub_results = [
        _verify_atomic_claim(sys_bundle, sc, as_of_iso, pil_img, visual_cues_vec, top_k, alpha_dense)
        for sc in sub_claims
    ]
    relations = [sr.get("relation", 2) for sr in sub_results]

    if 0 in relations:
        agg_relation = 0
        agg_behavior = RISK
        failed_idx = [str(i + 1) for i, r in enumerate(relations) if r == 0]
        agg_reason = (
            f"Câu ghép có {len(sub_results)} mệnh đề; mệnh đề #{', #'.join(failed_idx)} "
            "sai so với căn cứ nên toàn bộ nhận định là Sai."
        )
        primary = next(sr for sr in sub_results if sr.get("relation") == 0)
    elif all(r == 1 for r in relations):
        agg_relation = 1
        agg_behavior = COMPLIANT
        agg_reason = f"Tất cả {len(sub_results)}/{len(sub_results)} mệnh đề trong câu đều đúng so với căn cứ."
        primary = sub_results[0]
    else:
        agg_relation = 2
        agg_behavior = UNSPECIFIED
        unk_idx = [str(i + 1) for i, r in enumerate(relations) if r == 2]
        agg_reason = (
            f"Không có mệnh đề nào bị bác bỏ rõ ràng, nhưng mệnh đề #{', #'.join(unk_idx)} "
            "chưa đủ căn cứ để kết luận toàn bộ câu là Đúng."
        )
        primary = next((sr for sr in sub_results if sr.get("relation") == 2), sub_results[0])

    if "best" not in primary:
        primary = next((sr for sr in sub_results if "best" in sr), primary)

    return {
        "claim": claim,
        "normalized": normalize_query(claim),
        "as_of": as_of_iso,
        "temperature": primary.get("temperature", sys_bundle.get("temperature", 1.0)),
        "best": primary.get("best"),
        "source_document": primary.get("source_document"),
        "alternatives": primary.get("alternatives", []),
        "candidates": primary.get("candidates", []),
        "verdict": VERDICTS[agg_relation],
        "evidence_relation": NLI_NAMES[agg_relation],
        "behavior": agg_behavior,
        "legal_applicability": primary.get("legal_applicability", "unknown"),
        "effective_status": primary.get("effective_status", "unknown"),
        "effective_date": primary.get("effective_date"),
        "version_from": primary.get("version_from"),
        "verified_through": primary.get("verified_through"),
        "applied_verdict": agg_behavior if agg_relation in (0, 1) else None,
        "reasons": [agg_reason],
        "conditions": primary.get("conditions", []),
        "exceptions": primary.get("exceptions", []),
        "conflicts": primary.get("conflicts", []),
        "article_content": primary.get("article_content", ""),
        "relation": agg_relation,
        "proof": "",
        "sub_results": sub_results,
    }
