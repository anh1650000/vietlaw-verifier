export const QUICK_EXAMPLES = [
  'Người điều khiển xe mô tô hai bánh đội mũ bảo hiểm và vượt đèn đỏ khi tham gia giao thông đường bộ thì vẫn hợp pháp.',
  'Khi tham gia giao thông đường bộ, tín hiệu đèn màu đỏ là cấm đi.',
  'Người được chở trên xe mô tô hai bánh được phép sử dụng ô khi trời mưa.',
]

export const SAMPLE_METRICS_FALLBACK = {
  preprocess: {
    corpus: {
      doc_dir: 'data/Luat',
      num_files: 21,
      num_docs: 21,
      num_articles: 3217,
      num_raw_chunks: 20149,
      num_indexed_chunks: 19667,
    },
    retrieval_splits: { train: 6247, val: 882, test: 871 },
    nli_splits: { train: 17724, val: 2437, test: 2747 },
  },
  training: {
    best_val_f1: 0.9571830900865766,
    temperature: 0.6964482665061951,
    history: {
      train_loss: [0.2786, 0.0787, 0.0431, 0.0300, 0.0223, 0.0183],
      val_loss: [0.1156, 0.0526, 0.0507, 0.0722, 0.0583, 0.0514],
      train_acc: [0.6605, 0.9079, 0.9411, 0.9551, 0.9648, 0.9685],
      val_acc: [0.8921, 0.9426, 0.9397, 0.9491, 0.9545, 0.9557],
      train_f1: [0.6538, 0.9079, 0.9432, 0.9572, 0.9665, 0.9703],
      val_f1: [0.8887, 0.9430, 0.9419, 0.9503, 0.9553, 0.9572],
    },
  },
  evaluation: {
    queries: 20,
    retrieval: {
      BM25: { 'Recall@1': 0.3, 'Recall@3': 0.35, 'Recall@5': 0.45, 'Recall@10': 0.45, 'MRR@5': 0.35, article_at_5: 0.9 },
      Dense: { 'Recall@1': 0.2, 'Recall@3': 0.35, 'Recall@5': 0.35, 'Recall@10': 0.35, 'MRR@5': 0.2583, article_at_5: 0.75 },
      Hybrid: { 'Recall@1': 0.25, 'Recall@3': 0.4, 'Recall@5': 0.4, 'Recall@10': 0.45, 'MRR@5': 0.3167, article_at_5: 0.9 },
    },
  },
}

const DOC_36_2024_ART11 = {
  file_name: '36_2024_QH15_m_444251.docx',
  relative_path: 'data/Luat/36_2024_QH15_m_444251.docx',
  doc_number: '36/2024/QH15',
  law_name: 'Luật Trật tự, an toàn giao thông đường bộ',
  domain: 'Giao thông',
  year: '2024',
  article: 'Điều 11',
  clause: 'Khoản 4',
  point: 'Điểm c',
  full_citation: 'Điểm c, Khoản 4, Điều 11, Luật Trật tự, an toàn giao thông đường bộ (36/2024/QH15)',
  context: 'Điều 11. Chấp hành báo hiệu đường bộ | 4. Tín hiệu đèn giao thông có 03 màu, quy định như sau:',
  excerpt: 'c) Tín hiệu đèn màu đỏ là cấm đi.',
  article_content:
    'Điều 11. Chấp hành báo hiệu đường bộ\n1. Người tham gia giao thông đường bộ phải chấp hành báo hiệu đường bộ.\n2. Thứ tự ưu tiên của báo hiệu đường bộ: hiệu lệnh của người điều khiển giao thông; tín hiệu đèn giao thông; biển báo hiệu đường bộ; vạch kẻ đường...\n4. Tín hiệu đèn giao thông có 03 màu, quy định như sau:\na) Tín hiệu đèn màu xanh là được đi;\nb) Tín hiệu đèn màu vàng phải dừng lại trước vạch dừng; trường hợp đang đi trên vạch dừng hoặc đã đi qua vạch dừng mà tín hiệu đèn màu vàng thì được đi tiếp;\nc) Tín hiệu đèn màu đỏ là cấm đi.',
  effective_status: 'unknown',
  effective_date: null,
  external_url: null,
  link_status: 'pending_external_storage',
}

const DOC_36_2024_ART33 = {
  file_name: '36_2024_QH15_m_444251.docx',
  relative_path: 'data/Luat/36_2024_QH15_m_444251.docx',
  doc_number: '36/2024/QH15',
  law_name: 'Luật Trật tự, an toàn giao thông đường bộ',
  domain: 'Giao thông',
  year: '2024',
  article: 'Điều 33',
  clause: 'Khoản 2',
  point: null,
  full_citation: 'Khoản 2, Điều 33, Luật Trật tự, an toàn giao thông đường bộ (36/2024/QH15)',
  context: 'Điều 33. Người lái xe, người được chở, hàng hóa xếp trên xe mô tô, xe gắn máy',
  excerpt:
    '2. Người lái xe, người được chở trên xe mô tô hai bánh, xe mô tô ba bánh, xe gắn máy phải đội mũ bảo hiểm theo đúng quy chuẩn kỹ thuật quốc gia và cài quai đúng quy cách.',
  article_content:
    'Điều 33. Người lái xe, người được chở, hàng hóa xếp trên xe mô tô, xe gắn máy\n2. Người lái xe, người được chở trên xe mô tô hai bánh, xe mô tô ba bánh, xe gắn máy phải đội mũ bảo hiểm theo đúng quy chuẩn kỹ thuật quốc gia và cài quai đúng quy cách.\n3. Người lái xe mô tô hai bánh, xe mô tô ba bánh, xe gắn máy không được thực hiện các hành vi sau đây: a) Đi xe dàn hàng ngang; c) Sử dụng ô, thiết bị âm thanh, trừ thiết bị trợ thính; d) Buông cả hai tay.',
  effective_status: 'unknown',
  effective_date: null,
  external_url: null,
  link_status: 'pending_external_storage',
}

const DOC_168_2024_ART7 = {
  file_name: '168_2024_ND-CP_m_619502.docx',
  relative_path: 'data/Luat/168_2024_ND-CP_m_619502.docx',
  doc_number: '168/2024/NĐ-CP',
  law_name: 'Nghị định quy định xử phạt vi phạm hành chính về trật tự, an toàn giao thông đường bộ',
  domain: 'Giao thông',
  year: '2024',
  article: 'Điều 7',
  clause: 'Khoản 7',
  point: 'Điểm c',
  full_citation: 'Điểm c, Khoản 7, Điều 7, Nghị định 168/2024/NĐ-CP',
  context: 'Điều 7. Xử phạt người điều khiển xe mô tô, xe gắn máy vi phạm quy tắc giao thông đường bộ',
  excerpt: 'c) Không chấp hành hiệu lệnh của đèn tín hiệu giao thông.',
  article_content:
    'Điều 7. Xử phạt người điều khiển xe mô tô, xe gắn máy, các loại xe tương tự xe mô tô và các loại xe tương tự xe gắn máy vi phạm quy tắc giao thông đường bộ\n7. Phạt tiền đối với người điều khiển xe thực hiện một trong các hành vi vi phạm sau đây:\nc) Không chấp hành hiệu lệnh của đèn tín hiệu giao thông.',
  effective_status: 'unknown',
  effective_date: null,
  external_url: null,
  link_status: 'pending_external_storage',
}

export function buildSampleTextResponse() {
  return {
    isSamplePreview: true,
    query:
      'Người điều khiển xe mô tô hai bánh đội mũ bảo hiểm và vượt đèn đỏ khi tham gia giao thông đường bộ thì vẫn hợp pháp.',
    claim_count: 1,
    temperature: 0.6964,
    results: [
      {
        claim:
          'Người điều khiển xe mô tô hai bánh đội mũ bảo hiểm và vượt đèn đỏ khi tham gia giao thông đường bộ thì vẫn hợp pháp.',
        as_of: new Date().toISOString().slice(0, 10),
        verdict: 'Sai so với căn cứ',
        evidence_relation: 'Bác bỏ',
        behavior: 'Có dấu hiệu vi phạm',
        relation: 0,
        legal_applicability: 'unknown',
        reasons: [
          'Câu ghép có 2 mệnh đề; mệnh đề #2 sai so với căn cứ nên toàn bộ nhận định là Sai.',
        ],
        conditions: [],
        exceptions: [],
        conflicts: [],
        best: {
          full_citation: DOC_36_2024_ART11.full_citation,
          content: DOC_36_2024_ART11.excerpt,
          context: DOC_36_2024_ART11.context,
          confidence: 0.94,
          pred_id: 0,
          pred_label: 'Bác bỏ',
          probs: { 'Bác bỏ': 0.94, 'Xác nhận': 0.04, 'Trung lập': 0.02 },
          matched: ['đèn', 'đỏ', 'cấm', 'giao', 'thông'],
          bm25_score: 18.42,
          faiss_score: 0.81,
          rrf_score: 0.0476,
          source_document: DOC_36_2024_ART11,
        },
        source_document: DOC_36_2024_ART11,
        alternatives: [
          {
            full_citation: DOC_36_2024_ART11.full_citation,
            content: DOC_36_2024_ART11.excerpt,
            source_document: DOC_36_2024_ART11,
            year: '2024',
          },
          {
            full_citation: DOC_168_2024_ART7.full_citation,
            content: DOC_168_2024_ART7.excerpt,
            source_document: DOC_168_2024_ART7,
            year: '2024',
          },
        ],
        sub_results: [
          {
            claim:
              'Người điều khiển xe mô tô hai bánh đội mũ bảo hiểm khi tham gia giao thông đường bộ thì vẫn hợp pháp.',
            verdict: 'Đúng so với căn cứ',
            behavior: 'Phù hợp quy định',
            relation: 1,
            proof: 'Khoản này đặt nghĩa vụ đội mũ bảo hiểm cho đúng nhóm người điều khiển xe mô tô hai bánh.',
            reasons: [],
            source_document: DOC_36_2024_ART33,
            best: {
              full_citation: DOC_36_2024_ART33.full_citation,
              confidence: 0.91,
              pred_label: 'Xác nhận',
              probs: { 'Bác bỏ': 0.05, 'Xác nhận': 0.91, 'Trung lập': 0.04 },
              source_document: DOC_36_2024_ART33,
            },
          },
          {
            claim:
              'Người điều khiển xe mô tô hai bánh vượt đèn đỏ khi tham gia giao thông đường bộ thì vẫn hợp pháp.',
            verdict: 'Sai so với căn cứ',
            behavior: 'Có dấu hiệu vi phạm',
            relation: 0,
            proof: 'Điểm c, Khoản 4, Điều 11 quy định rõ tín hiệu đèn màu đỏ là cấm đi.',
            reasons: [],
            source_document: DOC_36_2024_ART11,
            best: {
              full_citation: DOC_36_2024_ART11.full_citation,
              confidence: 0.94,
              pred_label: 'Bác bỏ',
              probs: { 'Bác bỏ': 0.94, 'Xác nhận': 0.04, 'Trung lập': 0.02 },
              source_document: DOC_36_2024_ART11,
            },
          },
        ],
      },
    ],
  }
}

export function buildSampleImageResponse() {
  return {
    isSamplePreview: true,
    ocr: {
      raw_text: 'TÍN HIỆU ĐÈN MÀU ĐỎ LÀ CẤM ĐI\nNgười tham gia giao thông phải chấp hành.',
      clean_claim: 'Tín hiệu đèn màu đỏ là cấm đi. Người tham gia giao thông phải chấp hành.',
      avg_confidence: 0.93,
      pass_used: 'vietocr_transformer',
    },
    visual_cues: {
      red_ratio: 0.14,
      has_red_cross_x: 0.08,
      dark_text_density: 0.19,
    },
    result: {
      claim: 'Tín hiệu đèn màu đỏ là cấm đi. Người tham gia giao thông phải chấp hành.',
      as_of: new Date().toISOString().slice(0, 10),
      verdict: 'Đúng so với căn cứ',
      evidence_relation: 'Xác nhận',
      behavior: 'Có dấu hiệu vi phạm',
      relation: 1,
      legal_applicability: 'unknown',
      proof: 'Khớp trực tiếp định nghĩa trong luật: tín hiệu đèn màu đỏ là cấm đi.',
      reasons: [],
      conditions: ['Người tham gia giao thông đường bộ phải chấp hành báo hiệu đường bộ.'],
      exceptions: ['Xe ưu tiên đang đi làm nhiệm vụ có thể không phải tuân thủ tín hiệu đèn.'],
      conflicts: [],
      best: {
        full_citation: DOC_36_2024_ART11.full_citation,
        content: DOC_36_2024_ART11.excerpt,
        context: DOC_36_2024_ART11.context,
        confidence: 0.96,
        pred_id: 1,
        pred_label: 'Xác nhận',
        probs: { 'Bác bỏ': 0.02, 'Xác nhận': 0.96, 'Trung lập': 0.02 },
        matched: ['tín', 'hiệu', 'đèn', 'màu', 'đỏ', 'cấm', 'đi'],
        bm25_score: 21.15,
        faiss_score: 0.88,
        rrf_score: 0.049,
        source_document: DOC_36_2024_ART11,
      },
      source_document: DOC_36_2024_ART11,
      alternatives: [
        {
          full_citation: DOC_36_2024_ART11.full_citation,
          content: DOC_36_2024_ART11.excerpt,
          source_document: DOC_36_2024_ART11,
          year: '2024',
        },
        {
          full_citation: DOC_168_2024_ART7.full_citation,
          content: DOC_168_2024_ART7.excerpt,
          source_document: DOC_168_2024_ART7,
          year: '2024',
        },
      ],
      sub_results: [],
    },
  }
}
