# VietLaw Verifier

**Multimodal Vietnamese Legal Fact-Checking & Verification Platform**  
*(FastAPI Backend · Vue 3 + Tailwind CSS SPA · Hybrid Retrieval · Dual-Transformer NLI · Vietnamese OCR)*

[![Python](https://img.shields.io/badge/Python-3.12-1e3a8a.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.4%2B-ee4c2c.svg)](https://pytorch.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115%2B-059669.svg)](https://fastapi.tiangolo.com/)
[![Vue 3](https://img.shields.io/badge/Vue%203-Tailwind%20CSS-0f172a.svg)](https://vuejs.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-slate.svg)](LICENSE)

VietLaw Verifier helps users check whether a Vietnamese claim—written as text, a compound sentence, a news paragraph, or shown inside an image/infographic—agrees with or violates Vietnamese law. Instead of giving a bare "true/false" answer, it retrieves the exact **Article / Clause / Point** (`Điều / Khoản / Điểm`), runs transparent rule-based safety checks alongside a calibrated deep learning model, and presents structured source document information inside an interactive floating preview modal.

> **Lightweight repository design:** Raw legal `.docx` files, model weight checkpoints (`.pth`, `.safetensors`), and binary search indices are intentionally **not** stored in GitHub. You can host the original legal documents externally (for example, in a Vercel Portfolio database or cloud blob storage) and bind them via environment variables so the UI links straight to each file.

---

## Table of Contents

1. [What Problem It Solves](#1-what-problem-it-solves)
2. [Architecture & Plain-English Guide](#2-architecture--plain-english-guide)
3. [Key Features](#3-key-features)
4. [Codebase & Symbol Reference](#4-codebase--symbol-reference)
5. [REST API Specification](#5-rest-api-specification)
6. [Vue 3 + Tailwind SPA & Source Document Modal](#6-vue-3--tailwind-spa--source-document-modal)
7. [Reported Metrics & Corpus Summary](#7-reported-metrics--corpus-summary)
8. [Quickstart Guide](#8-quickstart-guide)
9. [Environment Variables Reference](#9-environment-variables-reference)
10. [Tổng quan bằng Tiếng Việt](#10-tổng-quan-bằng-tiếng-việt)

---

## 1. What Problem It Solves

Checking a legal claim in Vietnamese is tricky for two reasons:

1. **Finding the right clause is hard:** A single word difference (like *"người lái xe"* = driver vs. *"người được chở"* = passenger) or a single negation word (*"không được"* = prohibited vs. *"được"* = allowed) completely flips the meaning.
2. **Deep learning models can be overconfident:** A neural network might say "99% confident" on a vague claim or miss an exception buried in another clause.

VietLaw Verifier solves both problems by classifying every claim into **3 honest, grounded labels**:

| Label (ID) | Vietnamese Label | Plain-English Meaning |
| :--- | :--- | :--- |
| **Refuted (`0`)** | `Sai so với căn cứ` | The claim contradicts the retrieved legal clause (wrong polarity, swapped subject, altered number, or banned action). |
| **Supported (`1`)** | `Đúng so với căn cứ` | The claim directly agrees with the retrieved legal clause. |
| **Insufficient Evidence (`2`)** | `Chưa đủ căn cứ` | The evidence is missing, truncated, ambiguous, conflicting, or does not have enough confidence to decide safely. |

---

## 2. Architecture & Plain-English Guide

```text
User Input (Vietnamese Text or Image / Infographic)
        │
        ├──► [If Image] VietnameseOCREngine (VietOCR / 3-Pass EasyOCR)
        │      + Visual Cues Detector (red X prohibition sign, edge & text density)
        ▼
Compound Claim Splitter (`split_compound_claim`)
        │   Splits multi-part claims into atomic checks (AND logic)
        ▼
Stage 1 — Hybrid Retrieval (`HybridLegalRetriever`)
        │   • BM25 (75%): exact keyword, legal code, and VND currency matching
        │   • FAISS Dense E5 (25%): semantic meaning similarity
        │   • RRF (Reciprocal Rank Fusion): combines both ranked lists fairly
        ▼
Stage 2 — Cross-Encoder Reranker (`LegalReranker`, optional)
        │   `BAAI/bge-reranker-v2-m3` re-scores the Top-15 candidates together
        ▼
Stage 3 — Calibrated Multimodal NLI + Rule-Based Safety Layer
        │   • Dual-Transformer (`LegalMultimodalVerifier`: E5 + PhoBERT + ResNet18)
        │   • Temperature Scaling: softens/sharpens logits (`logits / T`) so % feels honest
        │   • Rules: direct comparison, signal definitions, obligation checks, date check
        ▼
FastAPI JSON Response (including `source_document` metadata)
        │
        ▼
Vue 3 + Tailwind Light-Mode SPA
        └──► Click any citation card to open the Floating Source Document Modal
```

### Plain-English Glossary of Technical Terms

| Term | Friendly Explanation |
| :--- | :--- |
| **NLI (Natural Language Inference)** | A task where an AI compares two texts—a **claim** (what the user asks) and a **premise** (the law text)—and decides whether the law *supports*, *refutes*, or is *neutral* toward the claim. |
| **BM25 (Lexical Search)** | A classic search algorithm that matches exact words and numbers. Very strong for Vietnamese law codes (like `36/2024/QH15`) and money amounts (like `30.000.000 VND`). |
| **FAISS Dense Search** | A vector search engine (`faiss`) that compares sentence *meaning* instead of exact spelling, using embeddings generated by the **E5** model. |
| **RRF (Reciprocal Rank Fusion)** | A simple, fair formula that merges two ranked lists (BM25 + FAISS) by adding `1 / (rrf_k + rank)` so a document ranked high by either engine rises to the top. |
| **Cross-Encoder Reranker** | A second-stage neural reader (`BAAI/bge-reranker-v2-m3`) that reads the claim and each candidate law *side by side* to pick the single best matching clause from the Top-15 shortlist. |
| **Dual-Transformer Fusion** | Our classifier (`LegalMultimodalVerifier`) runs **two** language models in parallel—**Multilingual-E5** (great at matching sentences) and **PhoBERT-base-v2** (specialized in Vietnamese word boundaries)—and blends them with visual features from **ResNet18**. |
| **Cross-Modal Attention & Fusion Gate** | Layers that let the text representation pay attention to image cues (like a red `X` ban symbol) and decide how much weight to give text versus image features. |
| **Focal Loss** | A training loss function that reduces focus on "easy" examples and pushes the model to learn harder edge cases (like swapped subjects or subtle negations). |
| **Temperature Scaling** | A post-training calibration step that divides raw model scores (`logits`) by a single learned number `T` (ours is **`0.6964`**) before `softmax`, making confidence percentages better aligned with real accuracy. |
| **Compound-Claim AND Logic** | For a sentence like *"wearing a helmet AND running a red light is legal"*, the system checks both parts separately. Just like boolean `AND`, if **any** part is false, the whole statement is **Refuted**. |
| **Vietnamese OCR** | Optical Character Recognition tailored for Vietnamese diacritics (`â, ă, đ, ê, ô, ơ, ư` and tone marks). Uses `VietOCR` first and falls back to 3 contrast-enhanced passes of `EasyOCR`. |
| **Group Split by `article_id`** | When creating Train / Validation / Test sets, every chunk from the same law article goes into the **exact same split** so the model cannot cheat by memorizing part of an article during training. |
| **Hard Negative Mining** | Finding *distractor* law clauses that look very similar to the right clause but actually come from a different article, teaching the retriever and verifier to be careful. |

---

## 3. Key Features

- **Framework-Free Core Engine (`src/verifier.py`)** — Clean Python verification logic with no UI framework lock-in (previously coupled to Streamlit). Now powers FastAPI, CLI, and automated tests.
- **Fixed Probability Calibration** — Loads the saved `temperature` value from `best_legal_fusion.pth` and applies `logits / temperature` during inference before `softmax`.
- **FastAPI REST Backend (`src/api.py`)** — Provides typed JSON endpoints (`/api/health`, `/api/metrics`, `/api/verify/text`, `/api/ocr/extract`, `/api/verify/image`) with automatic OpenAPI docs at `/docs`. Works safely even when model weights are absent (health & metrics stay online; verification returns a clear HTTP `503`).
- **Modern Vue 3 + Tailwind CSS SPA (`frontend/`)** — Minimalist light-mode legal interface inspired by `ui-ux-pro-max-skill` principles: WCAG AA contrast, `Be Vietnam Pro` + `Inter` fonts, Lucide vector icons (zero emoji icons), VI/EN live toggle, mobile-friendly navigation drawer, and interactive SVG charts.
- **Floating Source Document Modal (`SourceDocModal.vue`)** — Every citation card displays original file metadata (`source_document`) and opens a compact modal with the matched excerpt, full article text, effective status, copy-path action, and a ready-made slot to open externally hosted `.docx` files from your Vercel Portfolio DB.
- **Command-Line Interface (`src/cli.py`)** — Inspect metrics, verify claims from the terminal (with `--json`), or launch the API server.
- **Docker & GitHub Actions CI** — Multi-service `docker-compose.yml` (FastAPI + Nginx Vue 3 build) and automated `pytest` + `vite build` CI pipeline.

---

## 4. Codebase & Symbol Reference

### Directory Layout

```text
vietlaw-verifier/
├── src/
│   ├── __init__.py               # Package version metadata
│   ├── legal_docx.py             # Parses Vietnamese legal .docx files into structured chunks
│   ├── model.py                  # Deep learning model, Hybrid FAISS+BM25 retriever, Reranker
│   ├── vietnamese_ocr.py         # VietOCR + 3-pass EasyOCR engine with legal typo fixes
│   ├── verifier.py               # Core verification pipeline, rules, AND logic & source_document
│   ├── api.py                    # FastAPI REST API server
│   ├── cli.py                    # Command-line interface (`info`, `verify`, `serve`)
│   ├── preprocess_eda.py         # Corpus build + GPU Hard Negative dataset generation
│   ├── train.py                  # 2-stage training (E5 InfoNCE -> NLI + Temperature Scaling)
│   ├── evaluate.py               # Retrieval & classifier evaluation suite
│   ├── generate_academic_plots.py# Offline matplotlib theory/reference charts
│   └── legal_cases.json          # Curated 20-query Vietnamese traffic law benchmark
├── frontend/                     # Vue 3 + Vite + Tailwind CSS SPA
│   ├── src/
│   │   ├── App.vue               # Header, tab router, VI/EN toggle, mobile menu, modal host
│   │   ├── i18n.js               # Reactive Vietnamese (default) / English translations
│   │   ├── api/client.js         # Fetch client & external Vercel document URL resolver
│   │   ├── data/samplePreview.js # Transparent UI preview payloads when weights aren't loaded
│   │   └── components/
│   │       ├── TextVerifier.vue  # Text verification form + retrieval sliders + results list
│   │       ├── ImageVerifier.vue # Drag-and-drop image upload + OCR editor + red-X badge
│   │       ├── VerdictCard.vue   # Verdict banner, AND breakdown, NLI bars & citation cards
│   │       ├── SourceDocModal.vue# Floating source document viewer & Vercel DB link slot
│   │       └── MetricsDashboard.vue # KPI cards + SVG training/retrieval/split charts
│   ├── Dockerfile
│   └── nginx.conf
├── tests/
│   ├── test_core.py              # Unit tests (currency, DOCX parser, rules, losses, metadata)
│   └── test_api.py               # FastAPI endpoint tests via TestClient
├── reports/                      # Lightweight sanitized JSON metrics (no PNGs/slides/scripts)
├── Dockerfile                    # Backend container image
├── docker-compose.yml            # Full-stack local orchestration (API :8000, Web :3000)
├── pyproject.toml                # Project & pytest configuration
├── requirements.txt              # Python dependencies
└── .env.example                  # Documented environment variables
```

### Key Classes & Functions (What Each One Does)

| Symbol | File | Purpose in Plain Language |
| :--- | :--- | :--- |
| `parse_articles()` / `parse_clauses()` | `src/legal_docx.py` | Reads a `.docx` law document and splits it into a clean hierarchy (*Chapter → Article → Clause → Point*) while keeping the parent clause text attached so short points stay understandable. |
| `normalize_vietnamese_currency()` | `src/model.py` | Converts different money formats like `"30 triệu"`, `"30tr"`, `"30.000.000 đồng"`, or `"500k"` into one unified format (`"30.000.000 VND"`) so search never misses matching fines. |
| `LegalMultimodalVerifier` | `src/model.py` | The PyTorch neural network combining **E5**, **PhoBERT**, **ResNet18**, 6 visual cues, Cross-Modal Attention, and a Sigmoid Fusion Gate to predict the 3 NLI labels. |
| `HybridLegalRetriever` | `src/model.py` | Builds and queries both a **FAISS** dense vector index and a **BM25Okapi** lexical index, blending them via Reciprocal Rank Fusion plus explicit Article/Clause/Document-code boosts. |
| `LegalReranker` | `src/model.py` | Optional second-stage Cross-Encoder (`BAAI/bge-reranker-v2-m3`) that re-scores the Top-15 retrieved clauses to promote the exact right clause to Rank 1. |
| `VietnameseOCREngine` | `src/vietnamese_ocr.py` | Extracts Vietnamese text from infographics/photos. Tries `VietOCR` first; falls back to 3 EasyOCR contrast passes (`clean_rgb`, `clahe_lab`, `inverted_banner`) and fixes common OCR diacritic errors. |
| `load_system()` | `src/verifier.py` | Loads the trained checkpoint, calibrated `temperature`, tokenizers, retriever index, full article dictionary, and optional reranker into one reusable bundle dictionary. |
| `split_compound_claim()` | `src/verifier.py` | Breaks a multi-clause sentence (joined by *"và"*, *"nhưng"*, *"còn"*, *"đồng thời"*) into independent sub-claims while copying the shared subject and ending verdict wording to each clause. |
| `direct_relation()` / `signal_relation()` / `obligation_relation()` | `src/verifier.py` | Transparent rule-based checkers that catch exact polarity flips, traffic light definitions (e.g., red light = prohibited), helmet rules, and umbrella-use bans without relying solely on neural guesses. |
| `assess_evidence()` | `src/verifier.py` | Combines rule outputs, calibrated NLI confidence (`NLI_MIN_CONFIDENCE`), conflicting citations, exceptions, token-truncation warnings, and effective dates to emit the final safe verdict. |
| `build_source_document_info()` | `src/verifier.py` | Packages original file metadata (`file_name`, `doc_number`, `law_name`, `domain`, `year`, `article`, `clause`, `point`, `excerpt`, `article_content`) and computes `external_url` when `EXTERNAL_DOC_BASE_URL` is configured. |
| `verify_single_claim()` | `src/verifier.py` | Main entry point for checking one claim (or compound claim using AND aggregation across all sub-results). |
| `SystemManager` | `src/api.py` | Holds lazily loaded model/retriever/OCR instances inside FastAPI and reports status via `/api/health` even when model weights are missing. |

### Important Configuration Constants

| Constant / Variable | Default | Explanation |
| :--- | :--- | :--- |
| `ALPHA_DENSE` | `0.25` | Share of semantic dense search (25% E5 FAISS) vs. exact keyword search (75% BM25). Higher values favor paraphrasing; lower values favor exact legal terms and numbers. |
| `RRF_K` | `20` | Smoothing constant in the RRF formula `1 / (RRF_K + rank)`. Smaller values reward Rank 1–3 results more strongly. |
| `EVIDENCE_TOP_K` | `5` | Number of top supporting/alternative legal citations returned to the user by default. |
| `RERANK_TOP_K` | `15` | Number of hybrid candidates fetched before Cross-Encoder reranking narrows them down. |
| `NLI_MIN_CONFIDENCE` | `0.55` | Minimum calibrated probability required before trusting the neural classifier when no deterministic rule matched. Below this, the system safely abstains (`Chưa đủ căn cứ`). |
| `NLI_RERANK_WEIGHT` | `0.05` | Tiny tie-breaker weight letting decisive NLI predictions nudge the ordering of closely scored retrieval hits. |
| `EXTERNAL_DOC_BASE_URL` | *(empty)* | Backend env var pointing to where original `.docx` files are hosted (e.g., Vercel Blob/DB endpoint). |
| `VITE_EXTERNAL_DOC_BASE_URL` | *(empty)* | Frontend build-time fallback URL for linking source files directly inside `SourceDocModal.vue`. |

---

## 5. REST API Specification

Start the backend (`uvicorn src.api:app --reload`) and explore interactive Swagger docs at `http://127.0.0.1:8000/docs`.

| Method | Endpoint | Purpose |
| :--- | :--- | :--- |
| `GET` | `/api/health` | Returns service status, `model_loaded`, `retriever_loaded`, `device`, `kb_count`, calibrated `temperature`, and `best_val_f1`. |
| `GET` | `/api/metrics` | Returns sanitized `preprocess_summary.json`, `train_history.json` (with downsampled LR curve), and `legal_evaluation.json`. |
| `POST` | `/api/verify/text` | Verifies Vietnamese text (sentence, compound claim, paragraph, or article). Returns HTTP `503` if model weights are not loaded. |
| `POST` | `/api/ocr/extract` | Accepts an image upload (`multipart/form-data`) and returns OCR text, confidence, OCR pass used, and red-X visual cue score. |
| `POST` | `/api/verify/image` | Runs OCR (or uses `override_claim`) + visual cue analysis + legal verification on an uploaded image. |

### Sample Request — `POST /api/verify/text`

```json
{
  "text": "Người điều khiển xe mô tô hai bánh đội mũ bảo hiểm và vượt đèn đỏ khi tham gia giao thông đường bộ thì vẫn hợp pháp.",
  "top_k": 5,
  "alpha_dense": 0.25,
  "as_of": "2026-12-24"
}
```

### Sample Response Shape (Excerpt)

```json
{
  "claim_count": 1,
  "temperature": 0.6964,
  "results": [
    {
      "verdict": "Sai so với căn cứ",
      "behavior": "Có dấu hiệu vi phạm",
      "relation": 0,
      "source_document": {
        "file_name": "36_2024_QH15_m_444251.docx",
        "relative_path": "data/Luat/36_2024_QH15_m_444251.docx",
        "doc_number": "36/2024/QH15",
        "law_name": "Luật Trật tự, an toàn giao thông đường bộ",
        "domain": "Giao thông",
        "year": "2024",
        "article": "Điều 11",
        "clause": "Khoản 4",
        "point": "Điểm c",
        "full_citation": "Điểm c, Khoản 4, Điều 11, Luật Trật tự, an toàn giao thông đường bộ (36/2024/QH15)",
        "external_url": null,
        "link_status": "pending_external_storage"
      },
      "sub_results": [ ... ]
    }
  ]
}
```

---

## 6. Vue 3 + Tailwind SPA & Source Document Modal

The frontend in `frontend/` follows a strict light-mode minimalist Legal SaaS aesthetic:

- **Palette & Accessibility:** Clean `#F8FAFC` page surface, `#FFFFFF` cards, `#E2E8F0` borders, `#0F172A` / `#475569` typography (WCAG AA ≥ 4.5:1 contrast), deep navy `#1E3A8A` accent, and semantic verdict badges (emerald / rose / amber).
- **Typography & Icons:** `Be Vietnam Pro` + `Inter` for crisp Vietnamese diacritics, paired exclusively with **Lucide** vector icons (`lucide-vue-next`) — no emojis in UI controls.
- **Responsive Across Devices:** Tested breakpoints for `375px` mobile (with slide-down drawer menu), `768px` tablet, `1024px` compact desktop, and `1440px` wide workspace.
- **Bilingual Switch:** Vietnamese by default with an instant **EN / VI** toggle in the header.
- **3 Focused Views:**
  1. **Text Verification** — Multi-claim input, quick legal examples, collapsible retrieval settings (`as_of`, `top_k`, `alpha_dense`), AND-logic compound breakdown, and **Preview UI** button when backend weights are not loaded.
  2. **Image OCR Verification** — Drag-and-drop uploader, red-X prohibition indicator, editable OCR text before verification, and context caption input.
  3. **Metrics & Charts Dashboard** — KPI cards and pure-SVG responsive charts rendered from `/api/metrics`.
- **Floating Source Document Modal (`SourceDocModal.vue`):** Click any citation card (primary, sub-clause, or alternative) to view the document filename, code, domain, year, effective status, highlighted excerpt, and full article text. Once you upload your `.docx` files to Vercel Portfolio DB and set `EXTERNAL_DOC_BASE_URL` or `VITE_EXTERNAL_DOC_BASE_URL`, the **Open Hosted File** button activates automatically.

---

## 7. Reported Metrics & Corpus Summary

Metrics below come directly from the sanitized JSON files in `reports/`:

- **Corpus (`reports/preprocess_summary.json`):** **21** legal documents · **3,217** articles · **20,149** raw chunks · **19,667** clean indexed chunks.
- **Dataset Splits (grouped by `article_id` to prevent leakage):**
  - E5 Retriever pairs: `6,247` train / `882` val / `871` test
  - NLI Verifier pairs: `17,724` train / `2,437` val / `2,747` test
- **Best NLI Verifier (`reports/train_history.json`):**
  - Validation Macro-F1: **`0.9572`** (`95.72%`)
  - Validation Accuracy: **`0.9557`** (`95.57%`)
  - Optimal Temperature (`T`): **`0.6964`** (fitted with L-BFGS on validation logits)
- **Retrieval Benchmark (`reports/legal_evaluation.json`, 20 curated traffic-law queries):**

| Method | Recall@1 | Recall@3 | Recall@5 | Recall@10 | MRR@5 | Article@5 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **BM25 Only** | 0.30 | 0.35 | 0.45 | 0.45 | 0.3500 | **0.90** |
| **Dense E5 Only** | 0.20 | 0.35 | 0.35 | 0.35 | 0.2583 | 0.75 |
| **Hybrid RRF (α = 0.25)** | 0.25 | **0.40** | 0.40 | 0.45 | 0.3167 | **0.90** |

---

## 8. Quickstart Guide

### A. Run Backend + Vue 3 SPA Locally

```bash
# 1. Clone the repository
git clone https://github.com/anh1650000/vietlaw-verifier.git
cd vietlaw-verifier

# 2. Backend setup
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env

# Start FastAPI backend (port 8000)
python src/cli.py serve --host 127.0.0.1 --port 8000 --reload
```

In a second terminal:

```bash
# 3. Frontend Vue 3 setup
cd frontend
npm install
npm run dev                      # Opens http://localhost:5173 (proxies /api -> :8000)
```

> **No weights yet?** The app still runs! `/api/health` and `/api/metrics` serve live data immediately, and the **Load Sample Output (UI Preview)** button in the UI lets you test the full verdict layout and floating source document modal.

### B. Use Your Own Legal `.docx` Corpus & Train

```bash
# Place Vietnamese legal .docx files inside data/Luat/
python src/preprocess_eda.py     # Parses .docx -> builds datasets + hard negatives
python src/train.py              # Stage 1: E5 InfoNCE -> Stage 2: NLI + Temperature Scaling
python src/evaluate.py           # Evaluates retrieval & optionally full NLI splits (--full)
```

### C. CLI & Tests

```bash
python src/cli.py info
python src/cli.py verify "Khi tham gia giao thông đường bộ, tín hiệu đèn màu đỏ là cấm đi." --json
pytest -v
```

### D. Run with Docker Compose

```bash
docker compose up --build
# Frontend: http://localhost:3000
# Backend API & Swagger: http://localhost:8000/docs
```

---

## 9. Environment Variables Reference

| Variable | Side | Description |
| :--- | :--- | :--- |
| `EXTERNAL_DOC_BASE_URL` | Backend | Base URL for externally hosted `.docx` source files (e.g., Vercel Portfolio DB). Combined as `<base>/<file_name>`. |
| `VIETLAW_DATA_DIR` | Backend | Overrides default `./data` folder for legal documents and indices. |
| `VIETLAW_MODELS_DIR` | Backend | Overrides default `./models` folder for trained checkpoints. |
| `CORS_ORIGINS` | Backend | Comma-separated allowed browser origins for FastAPI CORS. |
| `VIETLAW_SKIP_MODEL_LOAD` | Backend | Set to `1` in CI/tests to start FastAPI immediately without loading PyTorch weights. |
| `VITE_EXTERNAL_DOC_BASE_URL` | Frontend | Optional build-time base URL used by `SourceDocModal.vue` if the backend didn't attach one. |
| `VITE_API_BASE_URL` | Frontend | Optional API host override (leave blank when using Vite proxy or Nginx `/api/` proxy). |

---

## 10. Tổng quan bằng Tiếng Việt

**VietLaw Verifier** là nền tảng kiểm chứng tính pháp lý đa phương thức cho pháp luật Việt Nam, được xây dựng theo kiến trúc **Backend FastAPI + Giao diện SPA Vue 3 / Tailwind CSS + AI Deep Learning**.

- **Nhận đầu vào đa dạng:** Câu đơn, câu ghép (tự động tách mệnh đề theo logic **AND** — chỉ cần 1 vế sai thì toàn bộ câu là Sai), đoạn văn, bài báo và ảnh infographic (qua **Vietnamese OCR** + phát hiện dấu `X` đỏ).
- **Truy xuất & kiểm chứng an toàn:** Kết hợp tìm kiếm lai **BM25 (75%) + FAISS E5 (25%) + RRF**, tùy chọn **Cross-Encoder Reranker (`BAAI/bge-reranker-v2-m3`)**, mạng **Dual-Transformer (`E5 + PhoBERT + ResNet18`)** có **Temperature Scaling (`T = 0.6964`)**, và lớp quy tắc an toàn để tránh kết luận liều khi thiếu căn cứ.
- **Lưu trữ tài liệu gốc tách biệt:** Repo GitHub **không chứa** file `.docx` luật gốc, slide báo cáo hay model nặng. Mỗi kết quả trả về luôn đính kèm `source_document` (tên file, số hiệu, điều/khoản/điểm, toàn văn Điều luật). Khi người dùng bấm vào thẻ căn cứ trên giao diện Vue 3, một **cửa sổ nổi (modal)** sẽ hiển thị chi tiết tài liệu và sẵn sàng gắn liên kết tới **Vercel Portfolio DB** thông qua biến môi trường `EXTERNAL_DOC_BASE_URL` / `VITE_EXTERNAL_DOC_BASE_URL`.
- **Giao diện sáng, hiện đại & responsive:** Tuân thủ tinh thần `ui-ux-pro-max-skill` với nền sáng tối giản, font `Be Vietnam Pro`, icon vector Lucide (không dùng emoji), tương thích tốt từ điện thoại (`375px`) đến màn hình lớn (`1440px`), hỗ trợ chuyển đổi ngôn ngữ **VI / EN** tức thì.

---

## License

Released under the [MIT License](LICENSE) — © 2026 **anh1650000**.
