"""
src/legal_docx.py
----------------
Đọc các file luật định dạng .docx trong `data/Luat`,
tách chuẩn theo cây:
  Lĩnh vực -> Văn bản -> Chương/Mục -> Điều -> Khoản -> Điểm
và tạo `search_text` đầy đủ ngữ cảnh để FAISS + BM25 không bị nhầm điều khoản.
"""
import hashlib
import os
import json
import re
import unicodedata
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import pandas as pd
from docx import Document
from docx.oxml.table import CT_Tbl
from docx.oxml.text.paragraph import CT_P
from docx.table import Table
from docx.text.paragraph import Paragraph

# ================= CẤU HÌNH ĐƯỜNG DẪN & TÁCH CHUNK =================
BASE_DIR = Path(__file__).resolve().parent.parent
_DATA_ROOT = Path(os.getenv("VIETLAW_DATA_DIR") or (BASE_DIR / "data"))
LEGAL_DOC_DIR = _DATA_ROOT / "Luat"
LEGAL_CORPUS_DIR = _DATA_ROOT / "legal"

MIN_CHUNK_CHARS = 15              # Giữ cả các điểm ngắn có nghĩa (vd: "a) Đi xe dàn hàng ngang;")
MAX_CHUNK_CHARS = 1600            # Nếu 1 khoản quá dài không có điểm a,b,c thì cắt theo câu

# ================= REGEX CẤU TRÚC VĂN BẢN LUẬT VIỆT NAM =================
RE_CHAPTER = re.compile(r"^\s*(?:CHƯƠNG|PHẦN)\s+([IVXLC\d]+)\b[\.:]?\s*(.*)$", re.IGNORECASE)
RE_SECTION = re.compile(r"^\s*(?:Mục|Tiểu\s+mục)\s+(\d+[a-z]?)\b[\.:]?\s*(.*)$", re.IGNORECASE)
RE_ARTICLE = re.compile(r"^\s*Điều\s+(\d+[a-zđ]?)\s*[\.:]?\s*(.*)$", re.IGNORECASE)
RE_CLAUSE = re.compile(r"^\s*(\d+[a-zđ]?)\.\s+(.*)$")
RE_POINT = re.compile(r"^\s*([a-zđ])\)\s+(.*)$", re.IGNORECASE)

RE_TOC_LINE = re.compile(r"\.{4,}\s*\d+\s*$")
RE_PAGE_NUM = re.compile(r"^\s*(?:Trang\s*)?\d+\s*(?:/\s*\d+)?\s*$", re.IGNORECASE)
RE_DOC_NUM = re.compile(
    r"\b(\d{1,4}/\d{4}/(?:QH\d+|NĐ-CP|TT-[A-ZĐ]+|VBHN-[A-ZĐ]+|NQ-UBTVQH\d+|QĐ-[A-ZĐ]+))\b",
    re.IGNORECASE,
)
RE_LAW_HEADING = re.compile(
    r"^(HIẾN PHÁP|BỘ LUẬT|LUẬT|NGHỊ ĐỊNH|THÔNG TƯ|PHÁP LỆNH|NGHỊ QUYẾT)\b.*",
    re.IGNORECASE,
)
RE_YEAR = re.compile(r"\b(19\d{2}|20\d{2})\b")
RE_REPEALED = re.compile(r"^\s*(?:\(\s*được\s+bãi\s+bỏ\s*\)|bãi\s+bỏ)\s*\.?$", re.IGNORECASE)

# ================= PHÂN LOẠI LĨNH VỰC LUẬT =================
LAW_DOMAIN_KEYWORDS: List[Tuple[str, Tuple[str, ...]]] = [
    ("Tố tụng hành chính", ("to tung hanh chinh",)),
    ("Xử lý vi phạm hành chính", ("xu ly vi pham hanh chinh", "xu phat vi pham hanh chinh")),
    ("Hành chính", ("hanh chinh", "can bo cong chuc", "vien chuc", "khieu nai", "to cao")),
    ("Tố tụng hình sự", ("to tung hinh su",)),
    ("Xử lý vi phạm hình sự / Thi hành án", ("thi hanh an hinh su", "xu ly vi pham hinh su", "dac xa")),
    ("Hình sự", ("hinh su",)),
    ("Trẻ em", ("tre em",)),
    ("Quyền và nghĩa vụ công dân", ("hien phap", "quyen va nghia vu", "cong dan", "nhan quyen")),
    ("Dân sự", ("dan su", "hon nhan va gia dinh")),
    ("Lao động", ("lao dong",)),
    ("Doanh nghiệp", ("doanh nghiep", "dau tu", "thuong mai")),
    ("Thuế", ("thue",)),
    ("An ninh mạng & Dữ liệu cá nhân", ("an ninh mang", "du lieu ca nhan")),
    ("Môi trường", ("moi truong",)),
    ("Cư trú", ("cu tru",)),
    ("Giao thông", ("giao thong", "duong bo")),
]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_json(path: Path, data: Any) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def write_jsonl(path: Path, rows: Sequence[Dict[str, Any]]) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def clean_line(text: str) -> str:
    s = unicodedata.normalize("NFC", text or "")
    s = s.replace("\u00ad", "").replace("\u200b", "").replace("\ufeff", "")
    return re.sub(r"[ \t]+", " ", s).strip()


def slugify(text: str) -> str:
    s = unicodedata.normalize("NFKD", text or "")
    s = "".join(ch for ch in s if not unicodedata.combining(ch))
    s = s.replace("đ", "d").replace("Đ", "D").lower()
    return re.sub(r"[^a-z0-9]+", "_", s).strip("_") or "van_ban"


def _normalize_for_match(text: str) -> str:
    return slugify(text).replace("_", " ")


def infer_domain(law_name: str, file_stem: str) -> str:
    target = f"{_normalize_for_match(law_name)} {_normalize_for_match(file_stem)}"
    for domain, keywords in LAW_DOMAIN_KEYWORDS:
        if any(kw in target for kw in keywords):
            return domain
    return "Pháp luật chung"


def is_broken_text(text: str) -> bool:
    if not text or "\ufffd" in text:
        return True
    non_ws = [c for c in text if not c.isspace()]
    if len(non_ws) < 10:
        return True
    weird = sum(1 for c in non_ws if not (c.isalnum() or c in ".,;:!?()-–—/\"'“”‘’%°+[]"))
    return (weird / len(non_ws)) > 0.28


def load_legal_docx(folder: Path = LEGAL_DOC_DIR) -> List[Path]:
    """Lấy tất cả file .docx hợp lệ (bỏ qua file tạm ~$) trong thư mục."""
    p = Path(folder)
    if not p.exists():
        return []
    return sorted(
        f for f in p.rglob("*")
        if f.is_file() and f.suffix.lower() == ".docx" and not f.name.startswith("~$")
    )


def _read_docx_lines(docx_path: Path) -> List[str]:
    """Trích xuất toàn bộ đoạn văn (paragraphs) và bảng biểu (tables) theo đúng thứ tự."""
    doc = Document(str(docx_path))
    lines: List[str] = []

    for child in doc.element.body.iterchildren():
        if isinstance(child, CT_P):
            p = Paragraph(child, doc)
            for raw in (p.text or "").splitlines():
                ln = clean_line(raw)
                if ln:
                    lines.append(ln)
        elif isinstance(child, CT_Tbl):
            tbl = Table(child, doc)
            for row in tbl.rows:
                cells = [clean_line(cell.text) for cell in row.cells]
                row_text = clean_line(" | ".join(c for c in cells if c))
                if row_text:
                    lines.append(row_text)

    return [ln for ln in lines if not RE_PAGE_NUM.match(ln) and not RE_TOC_LINE.search(ln)]


def _infer_document_metadata(docx_path: Path, lines: Sequence[str]) -> Dict[str, Any]:
    head_lines = list(lines[:45])
    head_text = "\n".join(head_lines)

    m_num = RE_DOC_NUM.search(head_text) or RE_DOC_NUM.search(docx_path.stem)
    doc_number = m_num.group(1).upper() if m_num else ""

    law_name = ""
    for i, ln in enumerate(head_lines):
        if RE_LAW_HEADING.match(ln) and len(ln) <= 140:
            next_ln = head_lines[i + 1] if i + 1 < len(head_lines) else ""
            if next_ln and next_ln.isupper() and len(next_ln) <= 100 and not RE_CHAPTER.match(next_ln):
                law_name = f"{ln} {next_ln}".strip()
            else:
                law_name = ln.strip()
            break
    if not law_name:
        law_name = docx_path.stem.replace("_", " ").replace("-", " ").strip()

    m_yr = RE_YEAR.search(doc_number) or RE_YEAR.search(docx_path.stem) or RE_YEAR.search(head_text)
    year = m_yr.group(1) if m_yr else ""

    try:
        rel_source = docx_path.resolve().relative_to(BASE_DIR.resolve()).as_posix()
    except ValueError:
        rel_source = str(docx_path)

    return {
        "document_id": slugify(doc_number or docx_path.stem),
        "domain": infer_domain(law_name, docx_path.stem),
        "law_name": law_name[:180],
        "doc_number": doc_number,
        "year": year,
        "source": rel_source,
        "sha256": sha256(docx_path),
    }


def _join_wrapped_lines(items: Sequence[Dict[str, Any]]) -> str:
    parts: List[str] = []
    for it in items:
        t = it["text"].strip()
        if not t:
            continue
        if parts and parts[-1].endswith("-"):
            parts[-1] = parts[-1][:-1] + t
        else:
            parts.append(t)
    return re.sub(r"\s+", " ", " ".join(parts)).strip()


def _split_long_text(text: str, max_chars: int = MAX_CHUNK_CHARS) -> List[str]:
    if len(text) <= max_chars:
        return [text]
    sents = re.split(r"(?<=[.;!?])\s+", text)
    parts: List[str] = []
    buf = ""
    for s in sents:
        if buf and len(buf) + 1 + len(s) > max_chars:
            parts.append(buf.strip())
            buf = s
        else:
            buf = f"{buf} {s}".strip()
    if buf:
        parts.append(buf.strip())
    return parts or [text[:max_chars]]


def parse_articles(doc_meta: Dict[str, Any], lines: Sequence[str]) -> List[Dict[str, Any]]:
    articles: List[Dict[str, Any]] = []
    cur_chapter, cur_section = "", ""
    cur_art: Optional[Dict[str, Any]] = None
    art_seq = 0

    def _flush() -> None:
        nonlocal cur_art
        if cur_art is None:
            return
        body_items = cur_art.pop("_items")
        cur_art["body_items"] = body_items
        header = cur_art["article"] + (f". {cur_art['title']}" if cur_art["title"] else "")
        body_text = "\n".join(x["text"] for x in body_items).strip()
        cur_art["content"] = f"{header}\n{body_text}".strip() if body_text else header
        cur_art["review"] = is_broken_text(cur_art["content"])
        articles.append(cur_art)
        cur_art = None

    for lno, raw_ln in enumerate(lines, 1):
        ln = clean_line(raw_ln)
        if not ln:
            continue
        if RE_CHAPTER.match(ln):
            cur_chapter, cur_section = ln, ""
            continue
        if RE_SECTION.match(ln):
            cur_section = ln
            continue

        m_art = RE_ARTICLE.match(ln)
        if m_art:
            _flush()
            art_seq += 1
            num = m_art.group(1).lower()
            cur_art = {
                **doc_meta,
                "article_id": f"{doc_meta['document_id']}_dieu_{num}_{art_seq}",
                "article_num": num,
                "article": f"Điều {num}",
                "title": m_art.group(2).strip(),
                "chapter": cur_chapter,
                "section": cur_section,
                "page": 1,
                "page_end": 1,
                "line": lno,
                "pdf_type": "digital",
                "transcribed": False,
                "_items": [],
            }
            continue

        if cur_art is not None:
            if not cur_art["_items"] and not cur_art["title"] and not RE_CLAUSE.match(ln) and len(ln) <= 140:
                cur_art["title"] = ln
                continue
            cur_art["_items"].append({"page": 1, "line": lno, "text": ln})

    _flush()
    return articles


def _build_citation(art: Dict[str, Any], clause: Optional[str], point: Optional[str]) -> str:
    parts = [p for p in (point, clause, art.get("article")) if p]
    law_label = art.get("law_name", "")
    if art.get("doc_number"):
        law_label = f"{law_label} ({art['doc_number']})" if law_label else art["doc_number"]
    if law_label:
        parts.append(law_label)
    return ", ".join(parts)


def parse_clauses(article: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Tách Điều thành từng Khoản/Điểm nhưng luôn đính kèm domain + ngữ cảnh cha vào `search_text`."""
    law_prefix = article.get("law_name", "")
    if article.get("doc_number"):
        law_prefix = f"{law_prefix} ({article['doc_number']})".strip()

    domain_prefix = f"Lĩnh vực: {article['domain']}" if article.get("domain") else ""
    art_header = article["article"] + (f". {article['title']}" if article.get("title") else "")
    base_ctx = " | ".join(p for p in (domain_prefix, law_prefix, article.get("chapter"), art_header) if p)

    items = article.get("body_items", [])
    if not items:
        return []

    clause_blocks: List[Dict[str, Any]] = []
    preamble: List[Dict[str, Any]] = []
    cur_clause: Optional[Dict[str, Any]] = None

    for it in items:
        m_cls = RE_CLAUSE.match(it["text"])
        if m_cls:
            if cur_clause is not None:
                clause_blocks.append(cur_clause)
            cur_clause = {
                "num": m_cls.group(1).lower(),
                "page": it["page"],
                "page_end": it["page"],
                "line": it["line"],
                "items": [{"page": it["page"], "line": it["line"], "text": m_cls.group(2).strip()}],
            }
        elif cur_clause is not None:
            cur_clause["items"].append(it)
            cur_clause["page_end"] = it["page"]
        else:
            preamble.append(it)

    if cur_clause is not None:
        clause_blocks.append(cur_clause)

    chunks: List[Dict[str, Any]] = []
    seq = 0

    def _emit(clause_lbl, point_lbl, context_str, content_str, p_start, p_end, l_start) -> None:
        nonlocal seq
        content_str = content_str.strip()
        if len(content_str) < MIN_CHUNK_CHARS or RE_REPEALED.match(content_str):
            return
        for part_idx, sub_content in enumerate(_split_long_text(content_str)):
            c_slug = slugify(clause_lbl) if clause_lbl else "c0"
            p_slug = slugify(point_lbl) if point_lbl else "p0"
            citation = _build_citation(article, clause_lbl, point_lbl)
            full_text = f"{context_str}\n{sub_content}".strip() if context_str else sub_content
            chunks.append({
                "kb_id": -1,
                "chunk_id": f"{article['article_id']}_{c_slug}_{p_slug}_{seq}_{part_idx}",
                "article_id": article["article_id"],
                "document_id": article["document_id"],
                "domain": article.get("domain", "Pháp luật chung"),
                "law_name": article["law_name"],
                "doc_number": article["doc_number"],
                "year": article["year"],
                "chapter": article.get("chapter", ""),
                "section": article.get("section", ""),
                "article": article["article"],
                "article_title": article.get("title", ""),
                "clause": clause_lbl,
                "point": point_lbl,
                "full_citation": citation,
                "context": context_str,
                "content": sub_content,
                "search_text": full_text,
                "source": article["source"],
                "sha256": article["sha256"],
                "page": int(p_start),
                "page_end": int(p_end),
                "line": int(l_start),
                "pdf_type": article["pdf_type"],
                "transcribed": bool(article["transcribed"]),
                "review": bool(article["review"] or is_broken_text(sub_content)),
                "repealed": False,
            })
            seq += 1

    if not clause_blocks:
        body_text = _join_wrapped_lines(preamble)
        _emit(None, None, base_ctx, body_text, preamble[0]["page"], preamble[-1]["page"], preamble[0]["line"])
        return chunks

    if preamble:
        pre_text = _join_wrapped_lines(preamble)
        _emit(None, None, base_ctx, pre_text, preamble[0]["page"], preamble[-1]["page"], preamble[0]["line"])

    for cb in clause_blocks:
        clause_lbl = f"Khoản {cb['num']}"
        lead_items: List[Dict[str, Any]] = []
        point_blocks: List[Dict[str, Any]] = []
        cur_pt: Optional[Dict[str, Any]] = None

        for it in cb["items"]:
            m_pt = RE_POINT.match(it["text"])
            if m_pt:
                if cur_pt is not None:
                    point_blocks.append(cur_pt)
                cur_pt = {
                    "letter": m_pt.group(1).lower(),
                    "page": it["page"],
                    "page_end": it["page"],
                    "line": it["line"],
                    "items": [{"page": it["page"], "line": it["line"], "text": m_pt.group(2).strip()}],
                }
            elif cur_pt is not None:
                cur_pt["items"].append(it)
                cur_pt["page_end"] = it["page"]
            else:
                lead_items.append(it)

        if cur_pt is not None:
            point_blocks.append(cur_pt)

        lead_text = _join_wrapped_lines(lead_items)
        if not point_blocks:
            _emit(clause_lbl, None, base_ctx, f"{cb['num']}. {lead_text}".strip(), cb["page"], cb["page_end"], cb["line"])
        else:
            clause_ctx = f"{base_ctx}\n{cb['num']}. {lead_text}".strip()
            for pb in point_blocks:
                pt_text = _join_wrapped_lines(pb["items"])
                full_pt = f"{pb['letter']}) {pt_text}".strip()
                # Nếu điểm quá ngắn, giữ thêm tiêu đề ngắn của khoản vào search_text (không làm bẩn content gốc)
                emit_ctx = f"{base_ctx}\n{cb['num']}. {lead_text}".strip()
                _emit(clause_lbl, f"Điểm {pb['letter']}", emit_ctx, full_pt, pb["page"], pb["page_end"], pb["line"])
    return chunks


def build_corpus(
    docx_paths: Optional[Sequence[Path]] = None,
    output_dir: Path = LEGAL_CORPUS_DIR,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]], Dict[str, Any]]:
    paths = list(docx_paths) if docx_paths is not None else load_legal_docx(LEGAL_DOC_DIR)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    docs, articles, chunks, warnings = [], [], [], []
    domain_stats: Dict[str, int] = {}

    for docx_path in paths:
        try:
            lines = _read_docx_lines(docx_path)
            doc_meta = _infer_document_metadata(docx_path, lines)
            doc_articles = parse_articles(doc_meta, lines)

            doc_chunks = []
            for art in doc_articles:
                doc_chunks.extend(parse_clauses(art))
                articles.append({k: v for k, v in art.items() if k != "body_items"})

            chunks.extend(doc_chunks)
            domain_stats[doc_meta["domain"]] = domain_stats.get(doc_meta["domain"], 0) + len(doc_chunks)
            docs.append({
                **doc_meta,
                "num_pages": 1,
                "scan_pages": 0,
                "num_articles": len(doc_articles),
                "num_chunks": len(doc_chunks),
            })
            if not doc_articles:
                warnings.append(f"Không tách được Điều luật nào từ: {docx_path.name}")
        except Exception as exc:
            warnings.append(f"Lỗi đọc {docx_path.name}: {exc}")

    retrieval_chunks: List[Dict[str, Any]] = []
    seen_keys = set()
    for ch in chunks:
        if ch["review"] or ch["repealed"]:
            continue
        dedup_key = (ch["document_id"], ch["article"], ch["clause"], ch["point"], ch["content"])
        if dedup_key in seen_keys:
            continue
        seen_keys.add(dedup_key)
        ch_copy = dict(ch)
        ch_copy["kb_id"] = len(retrieval_chunks)
        retrieval_chunks.append(ch_copy)

    write_jsonl(out_dir / "documents.jsonl", docs)
    write_jsonl(out_dir / "articles.jsonl", articles)
    write_jsonl(out_dir / "chunks.jsonl", chunks)

    if retrieval_chunks:
        pd.DataFrame(retrieval_chunks).to_parquet(out_dir / "retrieval.parquet", index=False)
    else:
        pd.DataFrame(columns=[
            "kb_id", "chunk_id", "article_id", "document_id", "domain", "law_name", "doc_number",
            "year", "chapter", "section", "article", "article_title", "clause", "point",
            "full_citation", "context", "content", "search_text", "source", "sha256",
            "page", "page_end", "line", "pdf_type", "transcribed", "review", "repealed",
        ]).to_parquet(out_dir / "retrieval.parquet", index=False)

    report = {
        "doc_dir": str(LEGAL_DOC_DIR),
        "num_files": len(paths),
        "num_docs": len(docs),
        "num_articles": len(articles),
        "num_raw_chunks": len(chunks),
        "num_indexed_chunks": len(retrieval_chunks),
        "chunks_by_domain": domain_stats,
        "warnings": warnings,
    }
    write_json(out_dir / "build_report.json", report)
    return docs, articles, retrieval_chunks, report


if __name__ == "__main__":
    _, _, _, rep = build_corpus()
    print(json.dumps(rep, ensure_ascii=False, indent=2))