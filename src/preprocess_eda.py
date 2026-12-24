"""
src/preprocess_eda.py
---------------------
1. Quét toàn bộ DOCX trong `data/Luat` -> tách chuẩn Lĩnh vực/Điều/Khoản/Điểm -> lưu `data/legal/retrieval.parquet`.
2. Sinh tập dữ liệu Retrieval (để fine-tune E5) và tập NLI 3 lớp bám sát luật gốc DOCX
   + GPU Hard Negatives (multilingual-e5-small + PyTorch CUDA FP16) nhanh gấp ~10-20x so với BM25 CPU
   + kết hợp cân bằng với dữ liệu HuggingFace.
3. Chia train/val/test theo `article_id` (chống data leak tuyệt đối) và vẽ biểu đồ EDA.
"""
import gc
import json
import random
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
from tqdm import tqdm
from transformers import AutoModel, AutoTokenizer

from legal_docx import BASE_DIR, LEGAL_CORPUS_DIR, LEGAL_DOC_DIR, build_corpus, load_legal_docx, write_json
from model import E5_MODEL_NAME, mean_pooling, normalize_query, pdf_retriever

# ================= BẢNG CẤU HÌNH (CHỈNH TRỰC TIẾP TẠI ĐÂY) =================
PROCESSED_DIR = BASE_DIR / "data" / "processed"
FIGURES_DIR = BASE_DIR / "reports" / "figures"

SEED = 42
BUILD_INDEX_AFTER_PREPROCESS = True

MAX_DOC_CHUNKS_FOR_NLI = 6000     # Số chunk DOCX gốc dùng sinh cặp NLI
MAX_DOC_RETRIEVAL_PAIRS = 8000    # Số cặp (query, positive, hard_neg) rút từ DOCX gốc

# Cấu hình encode trên GPU (tối ưu cho RTX 3050 6GB VRAM)
GPU_PASSAGE_BATCH_SIZE = 64
GPU_QUERY_BATCH_SIZE = 128
GPU_SIM_BATCH_SIZE = 256
GPU_PASSAGE_MAX_LEN = 192
GPU_QUERY_MAX_LEN = 128

USE_EXISTING_HF_CSV = True        # Tận dụng lại train/val/test_nli.csv cũ từ HF (nếu có)
MAX_HF_NLI_SAMPLES = 9000         # Giới hạn mẫu HF để không lấn át luật gốc DOCX
DOWNLOAD_HF_RETRIEVAL = True      # Tải thêm cặp QA pháp luật VN từ HF để train E5 Retriever
MAX_HF_RETRIEVAL_PAIRS = 8000

VAL_RATIO = 0.12
TEST_RATIO = 0.12

random.seed(SEED)
np.random.seed(SEED)
sns.set_theme(style="whitegrid", font_scale=1.02)

# ================= 1. SINH NHẬN ĐỊNH THỰC TẾ TỪ LUẬT GỐC DOCX =================
_POLARITY_SWAPS = [
    (r"\bkhông được phép\b", "được phép"),
    (r"\bnghiêm cấm\b", "cho phép"),
    (r"\bcấm đi\b", "được phép đi"),
    (r"\bbị cấm\b", "được phép"),
    (r"\bkhông được\b", "được phép"),
    (r"\bphải\b", "không bắt buộc phải"),
    (r"\bcó nghĩa vụ\b", "không có nghĩa vụ"),
    (r"\bđược phép\b", "bị cấm"),
    (r"\bđược đi\b", "bị cấm đi"),
    (r"\bcó quyền\b", "không có quyền"),
    (r"\bđược miễn\b", "bắt buộc phải nộp"),
    (r"\bchịu trách nhiệm\b", "không phải chịu trách nhiệm"),
]
_SUBJECT_SWAPS = [
    (r"\bngười lái xe\b", "người được chở"),
    (r"\bngười điều khiển xe\b", "người ngồi sau xe"),
    (r"\bngười được chở\b", "người lái xe"),
    (r"\bxe mô tô\b", "xe ô tô"),
    (r"\bxe ô tô\b", "xe mô tô"),
]

_NUM_UNIT_RE = re.compile(
    r"\b(\d+(?:[.,]\d+)?)\s*(tuổi|ngày|tháng|năm|giờ|phút|km|m|%|triệu|nghìn|tỷ|đồng)\b",
    flags=re.IGNORECASE,
)
_TRUE_PREFIXES = ["Theo quy định pháp luật hiện hành, ", "Pháp luật quy định rằng ", "Đúng quy định là ", ""]
_FALSE_PREFIXES = ["Hoàn toàn hợp pháp nếu ", "Theo quy định, ", "Pháp luật cho phép trường hợp ", ""]
_NEI_TEMPLATES = [
    "Nhận định về {topic} nhưng chưa nêu rõ điều kiện áp dụng, thời điểm và đối tượng cụ thể.",
    "Trường hợp liên quan đến {topic} có được miễn xử lý hay không khi chưa rõ hoàn cảnh ngoại lệ.",
]


def _clean_head(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"^(?:\d+[a-zđ]?\.|[a-zđ]\))\s*", "", str(text or "").strip())).strip()


def _compose_natural_sentence(row: Dict[str, Any]) -> str:
    content = _clean_head(row.get("content", ""))
    lines = [ln.strip() for ln in str(row.get("context", "")).splitlines() if ln.strip()]
    if row.get("point") and len(lines) >= 2:
        lead = _clean_head(lines[-1]).rstrip(":")
        if lead and len(lead) <= 180:
            return f"{lead}: {content}"
    return content


def _make_positive_claim(sentence: str) -> str:
    sents = [x.strip() for x in re.split(r"(?<=[.;])\s+", sentence.strip()) if len(x.strip()) >= 20]
    core = (sents[0] if sents else sentence.strip())[:240].rstrip(";,:")
    rephrases = [
        (r"^Người\s+", "Cá nhân "),
        (r"\bphải\b", "có trách nhiệm phải"),
        (r"\bkhông được\b", "không được phép"),
        (r"\bnghiêm cấm\b", "bị pháp luật cấm"),
    ]
    if random.random() < 0.65:
        pat, repl = random.choice(rephrases)
        core = re.sub(pat, repl, core, count=1, flags=re.IGNORECASE)
    prefix = random.choice(_TRUE_PREFIXES)
    if prefix and core:
        core = core[0].lower() + core[1:]
    return f"{prefix}{core}."


def _make_contradiction_claim(sentence: str) -> Optional[Tuple[str, str]]:
    sents = [x.strip() for x in re.split(r"(?<=[.;])\s+", sentence.strip()) if len(x.strip()) >= 20]
    core = (sents[0] if sents else sentence.strip())[:240].rstrip(";,:")

    m_num = _NUM_UNIT_RE.search(core)
    if m_num and random.random() < 0.45:
        try:
            val = float(m_num.group(1).replace(",", "."))
            new_val = max(1, int(round(val * random.choice([0.5, 2.0, 3.0]))))
            if new_val == int(round(val)):
                new_val += 2
            mutated = core[: m_num.start(1)] + f"{new_val} {m_num.group(2)}" + core[m_num.end(2) :]
            return f"{mutated}.", "doc_number_shift"
        except Exception:
            pass

    swaps = list(_POLARITY_SWAPS)
    random.shuffle(swaps)
    for pat, repl in swaps:
        if re.search(pat, core, flags=re.IGNORECASE):
            mutated = re.sub(pat, repl, core, count=1, flags=re.IGNORECASE)
            prefix = random.choice(_FALSE_PREFIXES)
            if prefix and mutated:
                mutated = mutated[0].lower() + mutated[1:]
            return f"{prefix}{mutated}.", "doc_polarity_flip"

    for pat, repl in _SUBJECT_SWAPS:
        if re.search(pat, core, flags=re.IGNORECASE):
            mutated = re.sub(pat, repl, core, count=1, flags=re.IGNORECASE)
            return f"{mutated}.", "doc_subject_swap"
    return None


def _make_retrieval_query(row: Dict[str, Any]) -> str:
    sent = _compose_natural_sentence(row)[:180].rstrip(";,:")
    art_title = str(row.get("article_title") or "").strip()
    law_name = str(row.get("law_name") or "").strip()
    templates = [
        f"Quy định về {art_title.lower()}: {sent}" if art_title else sent,
        f"Hành vi {sent[0].lower() + sent[1:]} có hợp pháp không?" if sent else art_title,
        f"{law_name} quy định thế nào về {art_title.lower()}?" if (law_name and art_title) else sent,
    ]
    return re.sub(r"\s+", " ", random.choice(templates)).strip()[:240]


@torch.no_grad()
def _encode_gpu(
    texts: List[str],
    model: AutoModel,
    tokenizer: AutoTokenizer,
    device: torch.device,
    batch_size: int = 128,
    max_len: int = 192,
    desc: str = "Encode GPU",
) -> torch.Tensor:
    embs: List[torch.Tensor] = []
    use_amp = device.type == "cuda"
    for i in tqdm(range(0, len(texts), batch_size), desc=desc, leave=False):
        batch = texts[i : i + batch_size]
        enc = tokenizer(
            batch,
            padding=True,
            truncation=True,
            max_length=max_len,
            return_tensors="pt",
        ).to(device, non_blocking=True)
        with torch.amp.autocast(device_type="cuda", enabled=use_amp):
            out = model(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"])
            emb = mean_pooling(out.last_hidden_state, enc["attention_mask"])
        embs.append(emb.half() if use_amp else emb)
    return torch.cat(embs, dim=0)


def build_doc_datasets(kb_df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    records = kb_df.to_dict("records")
    if not records:
        return pd.DataFrame(), pd.DataFrame()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[DOC-GEN] Encode {len(records):,} chunk bằng {E5_MODEL_NAME} trên {device} để lấy Hard Negatives...")

    tok = AutoTokenizer.from_pretrained(E5_MODEL_NAME)
    enc_model = AutoModel.from_pretrained(E5_MODEL_NAME).to(device)
    enc_model.eval()

    passages = [
        f"passage: {normalize_query(str(r.get('search_text') or r.get('content') or ''))}"
        for r in records
    ]
    p_embs = _encode_gpu(
        passages,
        enc_model,
        tok,
        device,
        batch_size=GPU_PASSAGE_BATCH_SIZE,
        max_len=GPU_PASSAGE_MAX_LEN,
        desc="Encode Passages",
    )
    article_ids = np.array([r["article_id"] for r in records])

    indices = list(range(len(records)))
    random.shuffle(indices)

    # ---- 1. Retrieval pairs ----
    ret_idx = [
        i
        for i in indices[:MAX_DOC_RETRIEVAL_PAIRS]
        if len(str(records[i].get("search_text") or records[i].get("content") or "").strip()) >= 40
    ]
    ret_queries = [_make_retrieval_query(records[i]) for i in ret_idx]
    q_embs_ret = _encode_gpu(
        [f"query: {normalize_query(q)}" for q in ret_queries],
        enc_model,
        tok,
        device,
        batch_size=GPU_QUERY_BATCH_SIZE,
        max_len=GPU_QUERY_MAX_LEN,
        desc="Encode Ret Queries",
    )

    ret_rows: List[Dict[str, Any]] = []
    for s in tqdm(range(0, len(ret_idx), GPU_SIM_BATCH_SIZE), desc="DOC-GEN Retrieval"):
        e = min(s + GPU_SIM_BATCH_SIZE, len(ret_idx))
        sim = torch.matmul(q_embs_ret[s:e], p_embs.T)
        top_ids = torch.topk(sim, k=min(15, sim.size(1)), dim=1).indices.cpu().numpy()
        for local_i, row_idx in enumerate(ret_idx[s:e]):
            row = records[row_idx]
            art_id = row["article_id"]
            hard_neg = next(
                (
                    str(records[ci].get("search_text") or records[ci].get("content") or "")
                    for ci in top_ids[local_i]
                    if article_ids[ci] != art_id
                ),
                "",
            )
            ret_rows.append({
                "query": ret_queries[s + local_i],
                "positive": str(row.get("search_text") or row.get("content") or "").strip(),
                "negative": hard_neg,
                "article_id": art_id,
                "chunk_id": row["chunk_id"],
                "source": "docx_luat",
            })

    # ---- 2. NLI pairs ----
    nli_items: List[Tuple[Dict[str, Any], str, str, str]] = []
    for idx in indices[:MAX_DOC_CHUNKS_FOR_NLI]:
        row = records[idx]
        premise = str(row.get("search_text") or row.get("content") or "").strip()
        natural = _compose_natural_sentence(row)
        if len(premise) < 45 or len(natural) < 25:
            continue
        pos_claim = _make_positive_claim(natural)
        nli_items.append((row, premise, natural, pos_claim))

    q_embs_nli = _encode_gpu(
        [f"query: {normalize_query(x[3])}" for x in nli_items],
        enc_model,
        tok,
        device,
        batch_size=GPU_QUERY_BATCH_SIZE,
        max_len=GPU_QUERY_MAX_LEN,
        desc="Encode NLI Claims",
    )

    nli_rows: List[Dict[str, Any]] = []
    for s in tqdm(range(0, len(nli_items), GPU_SIM_BATCH_SIZE), desc="DOC-GEN NLI"):
        e = min(s + GPU_SIM_BATCH_SIZE, len(nli_items))
        sim = torch.matmul(q_embs_nli[s:e], p_embs.T)
        top_ids = torch.topk(sim, k=min(15, sim.size(1)), dim=1).indices.cpu().numpy()
        for local_i, (row, premise, natural, pos_claim) in enumerate(nli_items[s:e]):
            # Nhãn 1: Hợp pháp / Đúng quy định
            nli_rows.append({
                "claim_text": pos_claim,
                "article_text": premise,
                "label_id": 1,
                "mutation_type": "doc_entailment",
                "article_id": row["article_id"],
                "chunk_id": row["chunk_id"],
                "source_dataset": "docx_luat",
            })

            # Nhãn 0: Vi phạm / Sai quy định
            contra = _make_contradiction_claim(natural)
            if contra is not None:
                neg_claim, mut_name = contra
                nli_rows.append({
                    "claim_text": neg_claim,
                    "article_text": premise,
                    "label_id": 0,
                    "mutation_type": mut_name,
                    "article_id": row["article_id"],
                    "chunk_id": row["chunk_id"],
                    "source_dataset": "docx_luat",
                })

            # Nhãn 2: Chưa đủ căn cứ (Hard Negative gần nhất trên GPU)
            hard_cand = next(
                (records[ci] for ci in top_ids[local_i] if article_ids[ci] != row["article_id"]),
                None,
            )
            if hard_cand is not None:
                nli_rows.append({
                    "claim_text": pos_claim,
                    "article_text": str(hard_cand.get("search_text") or hard_cand.get("content") or ""),
                    "label_id": 2,
                    "mutation_type": "doc_gpu_hard_nei",
                    "article_id": row["article_id"],
                    "chunk_id": hard_cand["chunk_id"],
                    "source_dataset": "docx_luat",
                })
            elif row.get("article_title"):
                nli_rows.append({
                    "claim_text": random.choice(_NEI_TEMPLATES).format(topic=str(row["article_title"]).lower()),
                    "article_text": premise,
                    "label_id": 2,
                    "mutation_type": "doc_missing_condition_nei",
                    "article_id": row["article_id"],
                    "chunk_id": row["chunk_id"],
                    "source_dataset": "docx_luat",
                })

    del enc_model, p_embs, q_embs_ret, q_embs_nli
    if device.type == "cuda":
        torch.cuda.empty_cache()
    gc.collect()

    return pd.DataFrame(ret_rows), pd.DataFrame(nli_rows)


# ================= 2. DỮ LIỆU HUGGINGFACE BỔ TRỢ & REVIEW TAY =================
def load_hf_nli_if_available() -> pd.DataFrame:
    if not USE_EXISTING_HF_CSV:
        return pd.DataFrame()
    frames = []
    for name in ("train_nli.csv", "val_nli.csv", "test_nli.csv"):
        p = PROCESSED_DIR / name
        if p.exists():
            df = pd.read_csv(p)
            if {"claim_text", "article_text", "label_id"}.issubset(df.columns):
                frames.append(df)
    if not frames:
        return pd.DataFrame()

    all_hf = pd.concat(frames, ignore_index=True).dropna(subset=["claim_text", "article_text", "label_id"])
    all_hf["label_id"] = all_hf["label_id"].astype(int)
    all_hf = all_hf[all_hf["label_id"].isin([0, 1, 2])]

    per_cls = MAX_HF_NLI_SAMPLES // 3
    out = pd.concat(
        [grp.sample(n=min(len(grp), per_cls), random_state=SEED) for _, grp in all_hf.groupby("label_id")],
        ignore_index=True,
    )
    out["article_id"] = "hf_" + out["article_text"].astype(str).str[:80].apply(lambda s: str(abs(hash(s)) % 10**8))
    out["chunk_id"] = out["article_id"]
    out["mutation_type"] = out["mutation_type"] if "mutation_type" in out.columns else "hf_nli"
    out["source_dataset"] = "huggingface"
    return out[["claim_text", "article_text", "label_id", "mutation_type", "article_id", "chunk_id", "source_dataset"]]


def load_hf_retrieval_pairs() -> pd.DataFrame:
    if not DOWNLOAD_HF_RETRIEVAL:
        return pd.DataFrame()
    try:
        from datasets import load_dataset
    except Exception:
        return pd.DataFrame()

    rows = []
    for ds_name in ("thangvip/vietnamese-legal-qa", "YuITC/Vietnamese-Legal-Documents"):
        try:
            ds = load_dataset(ds_name, split="train")
            for i in range(min(len(ds), MAX_HF_RETRIEVAL_PAIRS // 2)):
                r = ds[i]
                q = str(r.get("question") or r.get("query") or "").strip()
                p = str(r.get("context") or r.get("answer") or r.get("content") or r.get("text") or "").strip()
                if len(q) >= 15 and len(p) >= 40:
                    rows.append({
                        "query": q[:300],
                        "positive": p[:1500],
                        "negative": "",
                        "article_id": f"hf_ret_{i}",
                        "chunk_id": f"hf_ret_{i}",
                        "source": ds_name,
                    })
        except Exception as exc:
            print(f"[WARN] Bỏ qua tải {ds_name}: {exc}")
    return pd.DataFrame(rows)


def load_reviewed_nli_if_exists(kb_df: pd.DataFrame) -> pd.DataFrame:
    path = LEGAL_CORPUS_DIR / "reviewed_nli.jsonl"
    if not path.exists():
        return pd.DataFrame()
    kb_map = {r["chunk_id"]: r for r in kb_df.to_dict("records")}
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        item = json.loads(line)
        cid = item.get("chunk_id")
        if cid in kb_map and item.get("label_id") in (0, 1, 2):
            rec = kb_map[cid]
            rows.append({
                "claim_text": str(item["claim"]).strip(),
                "article_text": str(rec.get("search_text") or rec.get("content") or ""),
                "label_id": int(item["label_id"]),
                "mutation_type": "human_reviewed",
                "article_id": rec["article_id"],
                "chunk_id": cid,
                "source_dataset": "reviewed",
            })
    return pd.DataFrame(rows)


def group_split_df(df: pd.DataFrame, group_col: str = "article_id") -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    groups = df[group_col].dropna().unique().tolist()
    random.shuffle(groups)
    n_test = max(1, int(len(groups) * TEST_RATIO))
    n_val = max(1, int(len(groups) * VAL_RATIO))
    test_g, val_g = set(groups[:n_test]), set(groups[n_test : n_test + n_val])
    return (
        df[~df[group_col].isin(test_g | val_g)].reset_index(drop=True),
        df[df[group_col].isin(val_g)].reset_index(drop=True),
        df[df[group_col].isin(test_g)].reset_index(drop=True),
    )


def save_eda_plots(docs: Sequence[Dict[str, Any]], kb_df: pd.DataFrame, nli_df: pd.DataFrame) -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    if docs:
        top_docs = sorted(docs, key=lambda d: d.get("num_chunks", 0), reverse=True)[:15]
        names = [str(d.get("doc_number") or d.get("law_name"))[:34] for d in top_docs]
        cnts = [int(d.get("num_chunks", 0)) for d in top_docs]
        fig, ax = plt.subplots(figsize=(9, max(3.5, 0.38 * len(names))))
        bars = ax.barh(names[::-1], cnts[::-1], color="#2b8cbe")
        ax.set_title("Top văn bản DOCX luật gốc trong data/Luat theo số lượng chunk")
        ax.bar_label(bars, padding=3, fontsize=8)
        plt.tight_layout()
        fig.savefig(FIGURES_DIR / "01_eda_luat_docx_chunks.png", dpi=160)
        plt.close(fig)

    if not nli_df.empty:
        lbl_names = {0: "0 - Vi phạm", 1: "1 - Hợp pháp", 2: "2 - Chưa đủ căn cứ"}
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
        vc_lbl = nli_df["label_id"].map(lbl_names).value_counts()
        axes[0].bar(vc_lbl.index, vc_lbl.values, color=["#e34a33", "#2ca25f", "#feb24c"])
        axes[0].set_title("Phân bố 3 lớp NLI (DOCX gốc + HF)")
        axes[0].tick_params(axis="x", rotation=12)
        vc_mut = nli_df["mutation_type"].value_counts()
        axes[1].barh(vc_mut.index[::-1], vc_mut.values[::-1], color="#756bb1")
        axes[1].set_title("Phân bố nguồn & kỹ thuật tạo mẫu")
        plt.tight_layout()
        fig.savefig(FIGURES_DIR / "02_eda_nli_balance.png", dpi=160)
        plt.close(fig)


def main() -> None:
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    docx_paths = load_legal_docx(LEGAL_DOC_DIR)
    if not docx_paths:
        raise FileNotFoundError(f"Không tìm thấy file .docx nào trong {LEGAL_DOC_DIR}")
    print(f"[STEP 1] Quét {len(docx_paths)} file DOCX trong {LEGAL_DOC_DIR}...")
    docs, articles, _, report = build_corpus(docx_paths=docx_paths, output_dir=LEGAL_CORPUS_DIR)
    kb_df = pd.read_parquet(LEGAL_CORPUS_DIR / "retrieval.parquet")
    print(f"  -> {len(docs)} văn bản | {len(articles):,} Điều | {len(kb_df):,} chunk sạch.")

    print("[STEP 2] Xây dựng tập Retrieval & NLI bám sát luật gốc DOCX (GPU CUDA)...")
    doc_ret_df, doc_nli_df = build_doc_datasets(kb_df)
    hf_ret_df = load_hf_retrieval_pairs()
    hf_nli_df = load_hf_nli_if_available()
    rev_nli_df = load_reviewed_nli_if_exists(kb_df)

    ret_df = pd.concat([d for d in (doc_ret_df, hf_ret_df) if not d.empty], ignore_index=True).drop_duplicates(
        subset=["query", "positive"]
    )
    ret_tr, ret_va, ret_te = group_split_df(ret_df, group_col="article_id")
    ret_tr.to_parquet(PROCESSED_DIR / "retrieval_train.parquet", index=False)
    ret_va.to_parquet(PROCESSED_DIR / "retrieval_val.parquet", index=False)
    ret_te.to_parquet(PROCESSED_DIR / "retrieval_test.parquet", index=False)
    print(f"  -> Retrieval pairs: train={len(ret_tr):,} | val={len(ret_va):,} | test={len(ret_te):,}")

    nli_parts = [d for d in (doc_nli_df, hf_nli_df) if not d.empty]
    if not rev_nli_df.empty:
        nli_parts.extend([rev_nli_df] * 3)
    nli_df = pd.concat(nli_parts, ignore_index=True).drop_duplicates(subset=["claim_text", "article_text"])
    nli_tr, nli_va, nli_te = group_split_df(nli_df, group_col="article_id")
    nli_tr.to_parquet(PROCESSED_DIR / "train_nli.parquet", index=False)
    nli_va.to_parquet(PROCESSED_DIR / "val_nli.parquet", index=False)
    nli_te.to_parquet(PROCESSED_DIR / "test_nli.parquet", index=False)
    print(f"  -> NLI: train={len(nli_tr):,} | val={len(nli_va):,} | test={len(nli_te):,}")
    print("  -> Phân bố nhãn train:", nli_tr["label_id"].value_counts().sort_index().to_dict())

    save_eda_plots(docs, kb_df, nli_df)
    write_json(BASE_DIR / "reports" / "preprocess_summary.json", {
        "corpus": {**report, "doc_dir": "data/Luat"},
        "retrieval_splits": {"train": len(ret_tr), "val": len(ret_va), "test": len(ret_te)},
        "nli_splits": {"train": len(nli_tr), "val": len(nli_va), "test": len(nli_te)},
    })

    if BUILD_INDEX_AFTER_PREPROCESS and not kb_df.empty:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        pdf_retriever().build(tokenizer=AutoTokenizer.from_pretrained(E5_MODEL_NAME), device=device)


if __name__ == "__main__":
    main()