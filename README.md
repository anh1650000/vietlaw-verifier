# VietLaw Verifier

**Hệ thống Kiểm chứng Tính Pháp lý cho Pháp luật Việt Nam**  
_(Backend FastAPI · Giao diện SPA Vue 3 + Tailwind CSS · Truy xuất lai Hybrid Retrieval + BGE-Reranker · Dual-Transformer NLI · Vietnamese OCR)_

[![Python](https://img.shields.io/badge/Python-3.12-1e3a8a.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.4%2B-ee4c2c.svg)](https://pytorch.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115%2B-059669.svg)](https://fastapi.tiangolo.com/)
[![Vue 3](https://img.shields.io/badge/Vue%203-Tailwind%20CSS-0f172a.svg)](https://vuejs.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-slate.svg)](LICENSE)

**VietLaw Verifier** giúp người dùng kiểm tra xem một nhận định về pháp luật Việt Nam - dạng câu đơn, câu ghép, đoạn văn, bài báo hay ảnh chụp / infographic - là **đúng**, **sai** hay **chưa đủ căn cứ** theo văn bản luật. Thay vì chỉ trả lời "Đúng/Sai" khô khan, hệ thống truy xuất chính xác đến từng **Điều / Khoản / Điểm**, kết hợp **kiểm tra quy tắc an toàn** với **mô hình học sâu đã hiệu chỉnh xác suất**, và cho phép bấm vào từng thẻ trích dẫn để mở **cửa sổ nổi (modal)** xem thông tin tài liệu gốc.

> **Lưu ý về dữ liệu:** Các tệp luật gốc `.docx`, trọng số mô hình (`.pth`, `.safetensors`) và chỉ mục tìm kiếm nhị phân (`.index`, `.pkl`) không được lưu trực tiếp trong repository để giữ dự án gọn nhẹ. Nguồn văn bản gốc có thể được lưu trữ độc lập và liên kết tự động qua biến môi trường để mở trực tiếp từ giao diện web.

---

## Mục lục

1. [Bài toán & 3 nhãn kiểm chứng](#1-bài-toán--3-nhãn-kiểm-chứng)
2. [Kiến trúc Hệ thống](#2-kiến-trúc-hệ-thống)
3. [Giải thích Thuật ngữ Dễ hiểu](#3-giải-thích-thuật-ngữ-dễ-hiểu)
4. [Biểu đồ Trực quan hóa & Kết quả Thực nghiệm](#4-biểu-đồ-trực-quan-hóa--kết-quả-thực-nghiệm)
5. [Cấu trúc Thư mục & Giải thích Chi tiết Mã nguồn](#5-cấu-trúc-thư-mục--giải-thích-chi-tiết-mã-nguồn)
6. [Đặc tả REST API (FastAPI)](#6-đặc-tả-rest-api-fastapi)
7. [Giao diện Web (Vue 3 + Tailwind CSS)](#7-giao-diện-web-vue-3--tailwind-css)
8. [Hướng dẫn Cài đặt, Chạy thử, Huấn luyện & Kiểm thử](#8-hướng-dẫn-cài-đặt-chạy-thử-huấn-luyện--kiểm-thử)
9. [Bảng Biến môi trường](#9-bảng-biến-môi-trường)
10. [Giấy phép](#10-giấy-phép)

---

## 1. Bài toán & 3 nhãn kiểm chứng

Việc kiểm chứng pháp luật Việt Nam bằng AI khó ở hai điểm:

1. **Rất nhạy với từng từ nhỏ:** Chỉ cần khác chủ thể (_người lái xe_ vs _người được chở_), khác một con số tiền phạt, hoặc thêm/bớt từ _"không được"_ là ý nghĩa pháp lý đã đảo ngược hoàn toàn.
2. **Mô hình AI dễ "tự tin quá mức":** Một mạng nơ-ron có thể đoán độ tin cậy 99% cho một câu hỏi thiếu dữ kiện hoặc bỏ sót ngoại lệ ở khoản khác.

Vì vậy, VietLaw Verifier phân loại mọi nhận định thành **3 nhãn trung thực và an toàn**:

| Nhãn (ID)   | Tên hiển thị           | Ý nghĩa dễ hiểu                                                                                                                   |
| :---------- | :--------------------- | :-------------------------------------------------------------------------------------------------------------------------------- |
| **Lớp `0`** | **Sai so với căn cứ**  | Nhận định mâu thuẫn với điều khoản luật (ngược cực tính được/cấm, đảo chủ thể, sai số liệu, hoặc nêu hành vi bị cấm là hợp pháp). |
| **Lớp `1`** | **Đúng so với căn cứ** | Nhận định phù hợp trực tiếp với nội dung điều khoản luật truy xuất được.                                                          |
| **Lớp `2`** | **Chưa đủ căn cứ**     | Thiếu điều khoản khớp, dữ liệu bị cắt gọn, có căn cứ trái chiều, chưa rõ ngoại lệ, hoặc độ tin cậy NLI dưới ngưỡng an toàn.       |

---

## 2. Kiến trúc Hệ thống

```mermaid
flowchart LR
    A["1. Đầu vào<br/>Văn bản / Ảnh"] --> B["2. Tiền xử lý<br/>OCR tiếng Việt<br/>& tách câu AND"]
    B --> C["3. Truy xuất lai<br/>BM25 (75%) + E5 (25%)<br/>RRF & Reranker"]
    C --> D["4. Kiểm chứng<br/>E5 + PhoBERT + ResNet18<br/>& quy tắc an toàn"]
    D --> E["5. Phản hồi<br/>FastAPI JSON<br/>& Vue 3 SPA"]
```

> **Ghi chú kiến trúc thực tế:** Checkpoint hiện tại (`best_legal_fusion.pth`) được huấn luyện trên dữ liệu **văn bản thuần** (Dual-Transformer `E5 + PhoBERT`). Khi đầu vào là ảnh/infographic, `VietnameseOCREngine` trích xuất chữ tiếng Việt trước rồi mới đưa vào tầng truy xuất và kiểm chứng NLI. Nhánh thị giác `ResNet18` / Cross-Modal Attention trong `model.py` hiện chưa được train bằng ảnh thực (đầu vào ảnh được đặt bằng `0` khi train) và được giữ lại để tương thích kích thước trọng số `(641, 641)` của checkpoint.

---

## 3. Giải thích Thuật ngữ Dễ hiểu

| Thuật ngữ                                                         | Giải thích thân thiện                                                                                                                                                                                       |
| :---------------------------------------------------------------- | :---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **NLI (Natural Language Inference - Suy luận ngôn ngữ tự nhiên)** | Bài toán so sánh hai đoạn văn - **nhận định** (câu người dùng nhập) và **tiền đề** (điều khoản luật) - để xem luật _ủng hộ_, _bác bỏ_, hay _trung lập_ với nhận định đó.                                    |
| **BM25 (Tìm kiếm từ khóa)**                                       | Thuật toán tìm kiếm truyền thống rất mạnh khi cần khớp chính xác từ khóa, số hiệu văn bản (vd: `36/2024/QH15`) và số tiền (vd: `30.000.000 VND`).                                                           |
| **FAISS Dense Search (Tìm kiếm ngữ nghĩa)**                       | Thư viện tìm kiếm vector (`faiss`) so sánh _ý nghĩa_ của câu thay vì chỉ khớp mặt chữ, sử dụng vector biểu diễn từ mô hình **E5**.                                                                          |
| **RRF (Reciprocal Rank Fusion)**                                  | Công thức gộp hai danh sách xếp hạng (BM25 + FAISS) công bằng bằng cách cộng `1 / (rrf_k + thứ hạng)`, giúp điều khoản đứng cao ở một hoặc cả hai bên đều được ưu tiên.                                     |
| **Cross-Encoder Reranker**                                        | Bộ đọc tầng 2 (`BAAI/bge-reranker-v2-m3`) đọc _đồng thời_ câu hỏi và từng đoạn luật trong Top-15 để chấm lại điểm và đẩy đúng Khoản/Điểm lên hạng 1.                                                        |
| **Dual-Transformer Fusion** | Kiến trúc phân loại kết hợp **2 mô hình ngôn ngữ song song**: **Multilingual-E5** (giỏi so khớp cặp câu) và **PhoBERT-base-v2** (hiểu sâu từ ghép tiếng Việt). Nhánh `ResNet18` tồn tại trong `model.py` để tương thích checkpoint cũ nhưng chưa được train bằng ảnh. |
| **Cross-Modal Attention & Fusion Gate**                           | Cơ chế giúp phần văn bản "chú ý" đúng vào tín hiệu thị giác trong ảnh (như dấu `X` đỏ biểu thị hành vi cấm) và tự điều chỉnh trọng số pha trộn giữa chữ và ảnh.                                             |
| **Focal Loss**                                                    | Hàm mất mát giúp mô hình giảm bớt sự tập trung vào các câu "quá dễ", dồn sức học những câu khó (như đảo chủ thể hoặc đổi 1 chữ phủ định).                                                                   |
| **Temperature Scaling (Hiệu chỉnh nhiệt độ)**                     | Bước hiệu chỉnh xác suất sau khi train: chia điểm thô (`logits`) cho một con số `T` học được trên tập Validation (**`T = 0.6964`**) trước khi đưa qua `softmax`, giúp phần trăm độ tin cậy sát thực tế hơn. |
| **Logic AND cho câu ghép**                                        | Với câu ghép như _"đội mũ bảo hiểm VÀ vượt đèn đỏ là hợp pháp"_, hệ thống tách thành 2 vế kiểm tra riêng. Theo logic `AND`, chỉ cần **1 vế sai** thì cả câu bị kết luận là **Sai**.                         |
| **Vietnamese OCR**                                                | Công nghệ nhận diện chữ tiếng Việt có dấu trên ảnh/infographic. Hệ thống ưu tiên `VietOCR`; nếu thiếu sẽ tự chuyển sang `EasyOCR` 3 chế độ tăng tương phản và sửa lỗi chính tả pháp lý phổ biến.            |
| **Group Split theo `article_id`**                                 | Cách chia dữ liệu Train / Validation / Test theo **từng Điều luật** để tránh một Điều bị tách ra nằm cả ở tập học lẫn tập thi (chống rò rỉ dữ liệu / data leak).                                            |
| **Hard Negative Mining**                                          | Kỹ thuật tìm các điều khoản "gây nhiễu" có nội dung rất giống điều luật đúng (nhưng khác Điều) để huấn luyện AI phân biệt kỹ hơn.                                                                           |

---

## 4. Biểu đồ Trực quan hóa & Kết quả Thực nghiệm

Các biểu đồ phân tích dữ liệu, quá trình huấn luyện và đánh giá mô hình được tổng hợp tại thư mục `reports/figures/`.

### 4.1. Thống kê Kho luật & Cân bằng Dữ liệu

|                         Phân bố số lượng chunk theo văn bản DOCX gốc                          |                     Phân bố 3 lớp NLI & kỹ thuật tạo mẫu                      |
| :-------------------------------------------------------------------------------------------: | :---------------------------------------------------------------------------: |
| ![Top văn bản DOCX luật gốc theo số lượng chunk](reports/figures/01_eda_luat_docx_chunks.png) | ![Phân bố 3 lớp NLI và nguồn tạo mẫu](reports/figures/02_eda_nli_balance.png) |

### 4.2. Quá trình Huấn luyện & Đánh giá Phân loại NLI (Test Set thực tế)

|                Đường cong huấn luyện (Loss, Accuracy, Macro-F1, LR)                 |                 Ma trận nhầm lẫn chuẩn hóa trên `test_nli` (2.747 mẫu)                 |
| :---------------------------------------------------------------------------------: | :------------------------------------------------------------------------------------: |
| ![Đường cong huấn luyện Dual-Transformer NLI](reports/figures/train_nli_curves.png) | ![Ma trận nhầm lẫn test](reports/figures/best_legal_fusion_test_confusion_matrix.png) |

|        Đường cong ROC-AUC trên `test_nli`         |                   Độ chính xác theo từng dạng tình huống kiểm thử                   |
| :-----------------------------------------------: | :---------------------------------------------------------------------------------: |
| ![Đường cong ROC-AUC test](reports/figures/best_legal_fusion_test_roc_curves.png) | ![Độ chính xác theo dạng tình huống](reports/figures/best_legal_fusion_test_accuracy_by_mutation.png) |

### 4.3. So sánh Truy xuất Điều/Khoản luật & Phân bố Độ dài

|                   So sánh BM25 vs FAISS Dense vs Hybrid RRF                   |                       Phân bố độ dài văn bản đầu vào                       |
| :---------------------------------------------------------------------------: | :------------------------------------------------------------------------: |
| ![So sánh hiệu năng truy xuất](reports/figures/eval_retrieval_comparison.png) | ![Phân bố độ dài văn bản](reports/figures/03_eda_length_distributions.png) |

<details>
<summary><strong>Xem thêm biểu đồ lý thuyết & tham khảo (bấm để mở rộng)</strong></summary>

|        So sánh Hàm kích hoạt (ReLU / Tanh / GELU / SiLU / Mish)        |           So sánh Cross-Entropy & Focal Loss theo `gamma`           |
| :--------------------------------------------------------------------: | :-----------------------------------------------------------------: |
| ![So sánh hàm kích hoạt](reports/figures/04_activation_comparison.png) | ![So sánh Focal Loss](reports/figures/05_focal_loss_comparison.png) |

| Lịch trình Differential Learning Rate (Warm-up + Cosine Decay)  |                  Minh họa cân bằng trọng số giữa FAISS Dense và BM25                  |
| :-------------------------------------------------------------: | :-----------------------------------------------------------------------------------: |
| ![Lịch trình Learning Rate](reports/figures/06_lr_schedule.png) | ![Minh họa cân bằng Hybrid Retrieval](reports/figures/07_hybrid_retrieval_fusion.png) |

> _Lưu ý:_ Ảnh `07_hybrid_retrieval_fusion.png` là biểu đồ minh họa ở phiên bản trước (`α = 0.65`); cấu hình hiện tại trong `src/model.py` đã được tinh chỉnh về **`ALPHA_DENSE = 0.25`** (ưu tiên 75% khớp từ khóa chính xác BM25 + 25% ngữ nghĩa Dense E5).

</details>

### 4.4. Kết quả Thực nghiệm Đầy đủ (từ `reports/*.json`)

#### A. Kho luật & Chia dữ liệu (`reports/preprocess_summary.json`)
- **Kho luật:** **21** văn bản gốc · **3.217** Điều · **20.149** chunk thô · **19.667** chunk sạch đã lập chỉ mục.
- **Tập dữ liệu chia theo `article_id` (chống rò rỉ dữ liệu):**
  - E5 Retriever: `6.247` train / `882` val / `871` test
  - NLI Verifier: `17.724` train / `2.437` val / `2.747` test

#### B. Phân loại NLI trên `val_nli` & `test_nli` (`reports/legal_nli.json`)

| Tập đánh giá | Số mẫu | Accuracy | Macro-F1 | Temperature (`T`) |
| :--- | :---: | :---: | :---: | :---: |
| **`val_nli`** | 2.437 | `95.57%` | `95.72%` | `0.6964` |
| **`test_nli`** | 2.747 | **`96.87%`** | **`97.01%`** | `0.6964` |

#### C. Benchmark Truy xuất 4 phương pháp trên 123 câu có nhãn (`reports/retrieval_benchmark_150.json`, RTX 3050 GPU)

| Phương pháp | Doc@1 | Doc@5 | Article@1 | Article@3 | Article@5 | Article@10 | MRR@5 | MRR@10 | Độ trễ TB |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Dense E5 Only** | 71.54% | 83.74% | 53.66% | 62.60% | 67.48% | 73.98% | 0.5882 | 0.5980 | 351 ms |
| **BM25 Only** | 86.18% | 95.93% | 62.60% | 76.42% | 79.67% | 86.18% | 0.6961 | 0.7056 | **311 ms** |
| **Hybrid RRF (α = 0.25)** | **86.99%** | **98.37%** | 66.67% | 78.86% | 82.93% | 86.18% | 0.7293 | 0.7336 | 329 ms |
| **Hybrid RRF + BGE-Reranker** | **86.99%** | 97.56% | **71.54%** | **82.11%** | **83.74%** | **87.80%** | **0.7642** | **0.7701** | 963 ms |

- **Hybrid RRF** vượt **BM25 thuần** ở mọi chỉ số chính (`Article@1` +4.07%, `Article@5` +3.26%, `MRR@5` +0.0332, `Doc@5` đạt **98.37%**).
- **Bổ sung `BAAI/bge-reranker-v2-m3`** nâng **`Article@1` lên 71.54% (+8.94% so với BM25)** và **`MRR@5` lên 0.7642 (+0.0681 so với BM25)** với chi phí độ trễ thêm ~634 ms/truy vấn trên RTX 3050 4GB.

#### D. Đánh giá End-to-End trên 150 nhận định thực tế tự viết (`reports/real_claims_eval.json`)

| Chỉ số | Giá trị |
| :--- | :---: |
| **Accuracy tổng thể** | **`51.33%`** *(77/150)* |
| **Macro-F1** | **`47.23%`** |
| **`Doc@5` / `Article@5`** | **`96.32%` / `82.11%`** |
| **Precision / Recall lớp `0` (Sai)** | `75.00%` / `24.00%` |
| **Precision / Recall lớp `1` (Đúng)** | **`100.00%`** / `30.00%` |
| **Precision / Recall lớp `2` (Chưa đủ căn cứ)** | `42.02%` / **`100.00%`** |

```text
Ma trận nhầm lẫn trên 150 câu thực tế:
                  Dự đoán 0 (Sai)   Dự đoán 1 (Đúng)   Dự đoán 2 (Chưa đủ)
Thực tế 0 (Sai):         12                0                   38
Thực tế 1 (Đúng):         4               15                   31
Thực tế 2 (Chưa đủ):      0                0                   50
```

#### E. Phân tích Lỗi & Giới hạn Hiện tại (Out-of-Distribution)

- **Mô hình đang quá bảo thủ chứ không đoán bừa:** Khi dám kết luận, lớp `Đúng` đạt Precision **100%** (15/15 đúng) và lớp `Sai` đạt Precision **75%** (12/16 đúng), lớp `Chưa đủ căn cứ` bắt đủ **50/50**.
- **Nguyên nhân tụt xuống 51.33% trên câu tự viết:** Có **69/100** câu Đúng/Sai bị đẩy về `Chưa đủ căn cứ` (trong đó **57 câu đã truy xuất đúng Điều luật**!). Do dữ liệu train tự sinh (`preprocess_eda.py`) tạo lớp `0`/`1` bám khá sát mặt chữ điều luật gốc, còn lớp `2` (`doc_gpu_hard_nei`) là cặp diễn đạt lệch nhau -> mô hình học vẹt shortcut: *"diễn đạt khác cách viết trong luật -> `Chưa đủ căn cứ`"*.
- **Hướng cải tiến rõ ràng:**
  1. Bổ sung dữ liệu NLI diễn đạt tự nhiên (paraphrase) cho lớp `0`/`1` và giảm tỉ lệ câu ghép lệch đơn giản ở lớp `2`.
  2. Tinh gọn `LegalMultimodalVerifier` khi huấn luyện lại phiên bản mới bằng text-only thuần (bỏ hoàn toàn nhánh `ResNet18` chưa train) hoặc thu thập dữ liệu ảnh infographic có nhãn thật nếu muốn train đa phương thức thực thụ.
  3. Tinh chỉnh bước lọc/độ tin cậy cho `real_claims_150` bằng tập phát triển riêng để tránh bị rớt oan 57 câu tìm đúng Điều.

---

## 5. Cấu trúc Thư mục & Giải thích Chi tiết Mã nguồn

```text
vietlaw-verifier/
├── src/
│   ├── __init__.py                # Khai báo phiên bản gói phần mềm
│   ├── legal_docx.py              # Đọc file luật .docx, tách cây Chương -> Điều -> Khoản -> Điểm
│   ├── model.py                   # Mạng học sâu, bộ truy xuất lai FAISS+BM25 và Reranker
│   ├── vietnamese_ocr.py          # Bộ OCR tiếng Việt (VietOCR / 3-Pass EasyOCR) + sửa lỗi dấu
│   ├── verifier.py                # Lõi kiểm chứng độc lập, quy tắc an toàn, logic AND & source_document
│   ├── api.py                     # Máy chủ Backend REST API bằng FastAPI
│   ├── cli.py                     # Công cụ dòng lệnh (`info`, `verify`, `serve`)
│   ├── preprocess_eda.py          # Tiền xử lý kho luật & tạo tập dữ liệu GPU Hard Negatives
│   ├── train.py                   # Huấn luyện 2 giai đoạn (E5 InfoNCE -> NLI + Temperature Scaling)
│   ├── evaluate.py                # Chạy đánh giá truy xuất & phân loại NLI
│   ├── generate_academic_plots.py # Vẽ các biểu đồ lý thuyết tham khảo
│   └── legal_cases.json           # 20 câu truy vấn kiểm chuẩn luật giao thông Việt Nam
├── frontend/                      # Ứng dụng SPA Vue 3 + Vite + Tailwind CSS
│   ├── src/
│   │   ├── App.vue                # Thanh điều hướng, chuyển tab, nút VI/EN, menu mobile, host modal
│   │   ├── i18n.js                # Từ điển đa ngôn ngữ Tiếng Việt (mặc định) / Tiếng Anh
│   │   ├── api/client.js          # Gọi REST API & ghép URL file gốc trên Vercel Portfolio DB
│   │   ├── data/samplePreview.js  # Dữ liệu mẫu minh họa khi backend chưa nạp model checkpoint
│   │   └── components/
│   │       ├── TextVerifier.vue   # Màn hình kiểm chứng văn bản + thanh trượt tham số truy xuất
│   │       ├── ImageVerifier.vue  # Màn hình tải ảnh, trích xuất OCR chỉnh sửa được & cảnh báo dấu X
│   │       ├── VerdictCard.vue    # Thẻ kết luận, tách mệnh đề AND, biểu đồ xác suất NLI & trích dẫn
│   │       ├── SourceDocModal.vue # Cửa sổ nổi hiển thị tài liệu gốc & liên kết Vercel DB
│   │       └── MetricsDashboard.vue # Bảng KPI & biểu đồ SVG tương tác từ /api/metrics
│   ├── Dockerfile
│   └── nginx.conf
├── tests/
│   ├── test_core.py               # Kiểm thử đơn vị (tiền tệ, parse DOCX, quy tắc, loss, source_document)
│   └── test_api.py                # Kiểm thử API FastAPI bằng TestClient
├── docs/
│   └── screenshots/               # Ảnh chụp màn hình giao diện web thực tế
├── reports/
│   ├── figures/                   # 15 biểu đồ PNG trực quan hóa EDA, huấn luyện & đánh giá
│   ├── preprocess_summary.json    # Thống kê tiền xử lý đã làm sạch đường dẫn cá nhân
│   ├── train_history.json         # Lịch sử Loss/Acc/F1 & nhiệt độ Temperature
│   └── legal_evaluation.json      # Kết quả đánh giá truy xuất & end-to-end
├── Dockerfile                     # Container cho backend FastAPI
├── docker-compose.yml             # Chạy đồng thời Backend (:8000) & Frontend (:3000)
├── pyproject.toml                 # Cấu hình dự án và pytest
├── requirements.txt               # Danh sách thư viện Python
└── .env.example                   # Mẫu khai báo biến môi trường
```

### Giải thích các Class & Hàm quan trọng

| Tên Class / Hàm                                                     | Nằm tại                 | Chức năng dễ hiểu                                                                                                                                                                                              |
| :------------------------------------------------------------------ | :---------------------- | :------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `parse_articles()` / `parse_clauses()`                              | `src/legal_docx.py`     | Đọc file luật `.docx` rồi tách theo cấu trúc _Chương → Điều → Khoản → Điểm_, luôn giữ phần lời dẫn của Khoản để Điểm ngắn không bị mất ngữ cảnh.                                                               |
| `normalize_vietnamese_currency()`                                   | `src/model.py`          | Đưa mọi cách viết tiền tệ như `"30 triệu"`, `"30tr"`, `"30.000.000 đồng"`, `"500k"` về cùng một chuẩn `"30.000.000 VND"` (bỏ qua chữ `K` viết hoa như `4K`, `10K` để không nhầm đơn vị độ phân giải/nhiệt độ). |
| `LegalMultimodalVerifier`                                           | `src/model.py`          | Mạng nơ-ron PyTorch kết hợp **E5**, **PhoBERT**, **ResNet18**, 6 chỉ báo thị giác, Cross-Modal Attention và Sigmoid Fusion Gate để dự đoán 3 lớp NLI.                                                          |
| `HybridLegalRetriever`                                              | `src/model.py`          | Dựng và tìm kiếm trên cả chỉ mục **FAISS** (ngữ nghĩa) lẫn **BM25Okapi** (từ khóa), gộp điểm bằng RRF và cộng điểm ưu tiên khi câu hỏi nêu đích danh Điều/Khoản/số hiệu văn bản.                               |
| `LegalReranker`                                                     | `src/model.py`          | Bộ xếp hạng lại tầng 2 bằng Cross-Encoder (`BAAI/bge-reranker-v2-m3`) để chọn đúng Khoản/Điểm chính xác nhất từ Top-15 ứng viên (tự bỏ qua an toàn nếu không tải được).                                        |
| `VietnameseOCREngine`                                               | `src/vietnamese_ocr.py` | Đọc chữ tiếng Việt từ ảnh/infographic: ưu tiên `VietOCR`, dự phòng 3 nhánh tăng tương phản của `EasyOCR` (`clean_rgb`, `clahe_lab`, `inverted_banner`) và sửa các lỗi mất dấu thường gặp.                      |
| `load_system()`                                                     | `src/verifier.py`       | Nạp checkpoint mô hình, giá trị `temperature` đã hiệu chỉnh, tokenizer (ưu tiên tokenizer E5 đã fine-tune), chỉ mục truy xuất và reranker vào một gói `sys_bundle`.                                            |
| `split_compound_claim()`                                            | `src/verifier.py`       | Tách câu ghép (nối bởi _"và"_, _"nhưng"_, _"còn"_, _"đồng thời"_) thành các mệnh đề độc lập, giữ nguyên chủ thể ở đầu câu và phần kết luận ở cuối câu.                                                         |
| `direct_relation()` / `signal_relation()` / `obligation_relation()` | `src/verifier.py`       | Các hàm kiểm tra quy tắc tường minh (so sánh cực tính trực tiếp, định nghĩa đèn đỏ/đèn xanh, nghĩa vụ đội mũ bảo hiểm, cấm dùng ô khi lái xe) giúp tránh sai sót ngớ ngẩn.                                     |
| `assess_evidence()`                                                 | `src/verifier.py`       | Tổng hợp kết quả quy tắc, xác suất NLI đã chia `temperature`, xung đột căn cứ, ngoại lệ, cảnh báo cắt token và ngày hiệu lực để đưa ra kết luận cuối cùng an toàn.                                             |
| `build_source_document_info()`                                      | `src/verifier.py`       | Tạo object `source_document` chứa tên file gốc, số hiệu, lĩnh vực, năm, trích dẫn, đoạn trích đối chiếu, toàn văn Điều luật và tự tạo `external_url` khi có `EXTERNAL_DOC_BASE_URL`.                           |
| `verify_single_claim()`                                             | `src/verifier.py`       | Điểm vào chính để kiểm chứng 1 nhận định (tự áp dụng logic **AND** nếu nhận định là câu ghép).                                                                                                                 |
| `SystemManager`                                                     | `src/api.py`            | Quản lý trạng thái nạp mô hình/OCR cho FastAPI, đảm bảo `/api/health` và `/api/metrics` luôn hoạt động ngay cả khi chưa có file checkpoint trên máy.                                                           |

### Các Biến cấu hình chính

| Biến / Hằng số               | Giá trị mặc định | Tác dụng                                                                                                                                    |
| :--------------------------- | :--------------: | :------------------------------------------------------------------------------------------------------------------------------------------ |
| `ALPHA_DENSE`                |      `0.25`      | Tỉ trọng tìm kiếm ngữ nghĩa E5 FAISS (`25%`) so với khớp từ khóa BM25 (`75%`).                                                              |
| `RRF_K`                      |       `20`       | Hằng số làm mượt trong công thức RRF `1 / (RRF_K + rank)`. Số càng nhỏ càng ưu tiên mạnh Top 1–3.                                           |
| `EVIDENCE_TOP_K`             |       `5`        | Số lượng điều khoản căn cứ/tham khảo trả về mặc định cho người dùng.                                                                        |
| `RERANK_TOP_K`               |       `15`       | Số ứng viên lấy từ tầng 1 để đưa vào tầng Cross-Encoder Reranker chấm lại.                                                                  |
| `NLI_MIN_CONFIDENCE`         |      `0.55`      | Ngưỡng độ tin cậy tối thiểu để chấp nhận dự đoán NLI khi không có quy tắc khớp trực tiếp; dưới ngưỡng này hệ thống trả về `Chưa đủ căn cứ`. |
| `NLI_RERANK_WEIGHT`          |      `0.05`      | Trọng số nhỏ giúp điểm NLI phân thắng thua giữa các ứng viên có điểm truy xuất gần bằng nhau.                                               |
| `EXTERNAL_DOC_BASE_URL`      |   _(để trống)_   | Biến môi trường backend trỏ tới kho lưu trữ file `.docx` gốc (vd: Vercel Portfolio DB / Blob Storage).                                      |
| `VITE_EXTERNAL_DOC_BASE_URL` |   _(để trống)_   | Biến môi trường frontend dùng để tạo link mở file trực tiếp trong `SourceDocModal.vue`.                                                     |

---

## 6. Đặc tả REST API (FastAPI)

Khi chạy backend (`python src/cli.py serve --reload`), tài liệu Swagger tương tác mở sẵn tại `http://127.0.0.1:8000/docs`.

| Phương thức | Endpoint            | Chức năng                                                                                                              |
| :---------- | :------------------ | :--------------------------------------------------------------------------------------------------------------------- |
| `GET`       | `/api/health`       | Kiểm tra trạng thái dịch vụ, mô hình/chỉ mục đã nạp chưa, thiết bị (`cpu`/`cuda`), `temperature`, `best_val_f1`.       |
| `GET`       | `/api/metrics`      | Trả về dữ liệu `preprocess_summary.json`, `train_history.json` và `legal_evaluation.json` cho Dashboard.               |
| `POST`      | `/api/verify/text`  | Kiểm chứng nhận định văn bản (câu đơn, câu ghép, đoạn văn, bài báo). Trả về HTTP `503` nếu server chưa nạp checkpoint. |
| `POST`      | `/api/ocr/extract`  | Nhận ảnh upload (`multipart/form-data`), trả về văn bản OCR, độ tin cậy và điểm phát hiện dấu `X` đỏ.                  |
| `POST`      | `/api/verify/image` | Chạy OCR (hoặc dùng `override_claim` người dùng đã sửa) + phân tích dấu `X` + đối chiếu kho luật.                      |

### Ví dụ request `POST /api/verify/text`

```json
{
    "text": "Người điều khiển xe mô tô hai bánh đội mũ bảo hiểm và vượt đèn đỏ khi tham gia giao thông đường bộ thì vẫn hợp pháp.",
    "top_k": 5,
    "alpha_dense": 0.25,
    "as_of": "2026-12-24"
}
```

### Ví dụ cấu trúc phản hồi (rút gọn)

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

## 7. Giao diện Web (Vue 3 + Tailwind CSS)

VietLaw Verifier đi kèm ứng dụng web **SPA sáng tối giản**, tối ưu cho trải nghiệm tra cứu pháp lý dài hơi: bố cục thoáng, chữ `Be Vietnam Pro` hiển thị rõ dấu tiếng Việt, tương phản cao chuẩn **WCAG AA**, chuyển đổi ngôn ngữ **Việt / Anh** tức thì và co giãn mượt từ điện thoại (`375px`) tới màn hình rộng (`1440px`).

| Kiểm chứng Văn bản & Phân tách mệnh đề AND | Cửa sổ nổi xem Tài liệu gốc |
| :---: | :---: |
| ![Giao diện Kiểm chứng Văn bản](docs/screenshots/ui-text-verifier.png) | ![Cửa sổ nổi xem thông tin tài liệu gốc](docs/screenshots/ui-source-modal.png) |
| **Kiểm chứng Ảnh & Infographic (OCR)** | **Bảng Chỉ số & Biểu đồ Mô hình** |
| ![Giao diện Kiểm chứng Ảnh OCR](docs/screenshots/ui-image-ocr.png) | ![Giao diện Chỉ số và Biểu đồ](docs/screenshots/ui-metrics-dashboard.png) |

### Điểm nổi bật trên giao diện

- **Kiểm chứng Văn bản:** Hỗ trợ nhập câu đơn, câu ghép, đoạn văn hoặc bài báo kèm các ví dụ thử nhanh và bộ thanh trượt điều chỉnh `Top-K`, trọng số Dense E5 / BM25, ngày xét hiệu lực. Với câu ghép, từng mệnh đề con được tách rõ ràng theo logic **AND** đi kèm biểu đồ xác suất NLI (`Bác bỏ` / `Xác nhận` / `Trung lập`).
- **Kiểm chứng Ảnh (OCR):** Kéo thả ảnh chụp văn bản hoặc infographic, xem tức thì độ tin cậy OCR, điểm nhận diện dấu `X` đỏ/biển cấm và chỉnh sửa lại nội dung tiếng Việt trước khi đối chiếu luật.
- **Chỉ số & Biểu đồ:** Trực quan hóa các chỉ số cốt lõi (`Val Macro-F1`, `Temperature`, quy mô kho luật), đường cong huấn luyện, so sánh truy xuất BM25 / Dense E5 / Hybrid RRF và phân bố tập dữ liệu ngay trên trình duyệt.
- **Cửa sổ nổi tài liệu gốc (`SourceDocModal`):** Nhấn vào bất kỳ thẻ căn cứ nào để xem nhanh tên tệp, số hiệu, lĩnh vực, năm ban hành, đoạn trích đối chiếu, toàn văn Điều luật và nút sao chép đường dẫn. Nút **Mở tệp trên kho lưu trữ** sẽ tự động kích hoạt khi cấu hình `EXTERNAL_DOC_BASE_URL` hoặc `VITE_EXTERNAL_DOC_BASE_URL`.

---

## 8. Hướng dẫn Cài đặt, Chạy thử, Huấn luyện & Kiểm thử

### A. Chạy Backend FastAPI + Frontend Vue 3 trên máy

```bash
# 1. Tải mã nguồn
git clone https://github.com/anh1650000/vietlaw-verifier.git
cd vietlaw-verifier

# 2. Cài đặt Backend Python
python -m venv .venv
source .venv/bin/activate        # Trên Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env

# Khởi động FastAPI (cổng 8000)
python src/cli.py serve --host 127.0.0.1 --port 8000 --reload
```

Mở terminal thứ hai cho giao diện Vue 3:

```bash
cd frontend
npm install
npm run dev                      # Truy cập http://localhost:5173 (tự proxy /api -> :8000)
```

> **Chưa có file checkpoint?** Hệ thống vẫn chạy bình thường: `/api/health` và `/api/metrics` hoạt động ngay, còn trên giao diện có nút **Xem kết quả mẫu (Preview UI)** để trải nghiệm trọn vẹn luồng kiểm chứng, logic AND và cửa sổ nổi tài liệu gốc.

### B. Tự chuẩn bị kho luật `.docx` và huấn luyện lại

```bash
# Đặt các file luật .docx vào thư mục data/Luat/
python src/preprocess_eda.py     # Tách cấu trúc DOCX + tạo dataset GPU Hard Negatives
python src/train.py              # Giai đoạn 1: E5 InfoNCE -> Giai đoạn 2: NLI + Temperature Scaling
python src/evaluate.py           # Đánh giá truy xuất (thêm --full để đánh giá toàn bộ tập val/test NLI)
```

### C. Dùng CLI & Chạy Kiểm thử (`pytest`)

```bash
python src/cli.py info
python src/cli.py verify "Khi tham gia giao thông đường bộ, tín hiệu đèn màu đỏ là cấm đi." --json
pytest -v
```

### D. Triển khai bằng Docker Compose

```bash
docker compose up --build
# Giao diện Web Vue 3: http://localhost:3000
# Backend API & Swagger: http://localhost:8000/docs
```

---

## 9. Bảng Biến môi trường

| Biến                         |   Phía   | Mô tả                                                                                                      |
| :--------------------------- | :------: | :--------------------------------------------------------------------------------------------------------- |
| `EXTERNAL_DOC_BASE_URL`      | Backend  | URL gốc nơi lưu file `.docx` bên ngoài (vd: Vercel Portfolio DB). Backend ghép thành `<base>/<file_name>`. |
| `VIETLAW_DATA_DIR`           | Backend  | Ghi đè thư mục dữ liệu mặc định (`./data`).                                                                |
| `VIETLAW_MODELS_DIR`         | Backend  | Ghi đè thư mục lưu checkpoint mặc định (`./models`).                                                       |
| `CORS_ORIGINS`               | Backend  | Danh sách domain trình duyệt được phép gọi API (phân tách bằng dấu phẩy).                                  |
| `VIETLAW_SKIP_MODEL_LOAD`    | Backend  | Đặt bằng `1` khi chạy CI/test để khởi động FastAPI nhanh mà không nạp trọng số PyTorch.                    |
| `VITE_EXTERNAL_DOC_BASE_URL` | Frontend | URL gốc dự phòng dùng khi build Vue 3 để bật nút mở file gốc trong `SourceDocModal.vue`.                   |
| `VITE_API_BASE_URL`          | Frontend | Ghi đè địa chỉ API backend (để trống nếu dùng proxy Vite hoặc Nginx `/api/`).                              |

---

## 10. Giấy phép

Phát hành theo [Giấy phép MIT](LICENSE) - © 2026 **anh1650000**.
