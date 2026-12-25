"""
src/model.py
------------
1. LegalMultimodalVerifier: Multilingual-E5 + PhoBERT + ResNet18 + Cross-Modal Attention + Fusion Gate.
2. HybridLegalRetriever: FAISS (tự động dùng E5 đã fine-tune) + BM25Okapi + RRF tổng quát,
   bỏ toàn bộ hardcode cục bộ cho từng Điều luật.
"""
import hashlib
import math
import os
import re
import unicodedata
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import faiss
import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageFile
try:
    from rank_bm25 import BM25Okapi
    HAS_BM25 = True
except ImportError:
    BM25Okapi = None
    HAS_BM25 = False
from torchvision import models, transforms
from transformers import AutoModel, AutoTokenizer

try:
    from pyvi import ViTokenizer
    HAS_PYVI = True
except Exception:
    HAS_PYVI = False

os.environ["TOKENIZERS_PARALLELISM"] = "false"
ImageFile.LOAD_TRUNCATED_IMAGES = True

# ================= CẤU HÌNH MẶC ĐỊNH =================
BASE_DIR = Path(__file__).resolve().parent.parent
_DATA_ROOT = Path(os.getenv("VIETLAW_DATA_DIR") or (BASE_DIR / "data"))
LEGAL_CORPUS_DIR = _DATA_ROOT / "legal"
MODELS_DIR = Path(os.getenv("VIETLAW_MODELS_DIR") or (BASE_DIR / "models"))
E5_RETRIEVER_DIR = MODELS_DIR / "e5_legal_retriever"

E5_MODEL_NAME = "intfloat/multilingual-e5-small"
PHOBERT_MODEL_NAME = "vinai/phobert-base-v2"

IMG_SIZE = 224
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

ALPHA_DENSE = 0.25       # Cân bằng ngữ nghĩa E5 (25%) và khớp từ khóa BM25 (75%)
RRF_K = 20
EVIDENCE_TOP_K = 5
RERANK_TOP_K = 15

E5_CLAIM_MAX_LEN = 128
PHOBERT_MAX_LEN = 256

LABEL_NAMES = [
    "Vi phạm / Sai quy định",
    "Hợp pháp / Đúng quy định",
    "Chưa đủ căn cứ",
]

# Tuyệt đối không đưa từ phủ định ("không", "chưa", "chẳng", "cấm") vào stopwords
VI_LEGAL_STOPWORDS = {
    "là", "của", "và", "các", "những", "trong", "với", "cho", "theo",
    "tại", "về", "đến", "từ", "khi", "này", "đó", "có", "việc",
    "số", "năm", "tháng", "ngày", "quy", "định",
}


def _clean_str(val: Any) -> str:
    if val is None or (isinstance(val, float) and math.isnan(val)):
        return ""
    try:
        if pd.isna(val):
            return ""
    except Exception:
        pass
    return str(val).strip()


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ================= 1. CHUẨN HÓA TIỀN TỆ & TOKENIZER =================
def normalize_vietnamese_currency(text: str) -> str:
    s = unicodedata.normalize("NFC", str(text or ""))

    def fmt_num(n: int) -> str:
        return f"{n:,}".replace(",", ".")

    def parse_num(raw: str) -> float:
        raw = raw.strip().replace(" ", "")
        if "," in raw and "." in raw:
            raw = raw.replace(".", "").replace(",", ".") if raw.rfind(",") > raw.rfind(".") else raw.replace(",", "")
        elif "," in raw:
            parts = raw.split(",")
            raw = raw.replace(",", ".") if (len(parts) == 2 and len(parts[1]) <= 2) else raw.replace(",", "")
        elif "." in raw:
            parts = raw.split(".")
            if len(parts) > 2 or (len(parts) == 2 and len(parts[1]) == 3 and len(parts[0]) <= 3):
                raw = raw.replace(".", "")
        return float(raw)

    def to_vnd(raw: str, mult: int) -> str:
        try:
            return fmt_num(int(round(parse_num(raw) * mult))) + " VND"
        except Exception:
            return raw

    def repl_suffix(m):
        try:
            return fmt_num(int(round(parse_num(m.group(1))))) + " VND"
        except Exception:
            return m.group(0)

    s = re.sub(
        r"(?<![0-9.,])(\d{1,3}(?:[., ]\d{3})+|\d+)(?:\s*(?:đồng|VND|VNĐ|đ))(?![A-Za-zÀ-ỹ])",
        repl_suffix, s, flags=re.IGNORECASE,
    )
    non_money = r"(?!\s+(?:người|hộ|tháng|năm|lần|cái|chiếc|vé|tấn|kg|km|m|ha|m2|m²))"
    num = r"(\d+(?:[.,]\d{3})*(?:[.,]\d+)?|\d+(?:[.,]\d+)?)"
    for unit_pat, mult in ((r"tỷ|tỉ", 1_000_000_000), (r"triệu|tr", 1_000_000), (r"nghìn|ngàn", 1_000)):
        s = re.sub(
            r"(?<![0-9.,])" + num + r"\s*(?:" + unit_pat + r")(?:\s*(?:đồng|VND|VNĐ|đ))?(?![A-Za-zÀ-ỹ])" + non_money,
            lambda m, _mu=mult: to_vnd(m.group(1), _mu),
            s,
            flags=re.IGNORECASE,
        )
    s = re.sub(r"(?<![0-9.,])" + num + r"\s*k(?![A-Za-zÀ-ỹ0-9])", lambda m: to_vnd(m.group(1), 1_000), s)
    return re.sub(r"\bVND\s+VND\b", "VND", s)


def normalize_query(query: str) -> str:
    return normalize_vietnamese_currency(" ".join(unicodedata.normalize("NFC", str(query or "")).split()))


def segment_vietnamese(text: str) -> str:
    cleaned = " ".join(str(text or "").strip().split())
    if not cleaned:
        return "rỗng"
    return ViTokenizer.tokenize(cleaned) if HAS_PYVI else cleaned


def legal_tokens(text: str) -> List[str]:
    norm = normalize_vietnamese_currency(text).casefold()
    norm = re.sub(r"\b(\d{1,3}(?:\.\d{3})*)\s+vnd\b", lambda m: "vnd" + m.group(1).replace(".", ""), norm)
    return [tok for tok in re.findall(r"[\w]+", norm) if len(tok) > 1 or tok.isdigit()]


def bm25_tokenize(text: str) -> List[str]:
    norm = normalize_vietnamese_currency(text)
    base = legal_tokens(norm)
    seg = segment_vietnamese(norm).casefold()
    tokens: List[str] = []
    for tok in base + re.findall(r"[\w_]+", seg):
        if len(tok) <= 1 or tok in VI_LEGAL_STOPWORDS:
            continue
        tokens.append(tok)
        if "_" in tok:
            for sub in tok.split("_"):
                if len(sub) >= 2 and sub not in VI_LEGAL_STOPWORDS:
                    tokens.append(sub)
    return tokens if tokens else ["rỗng"]


def encode_nli_pairs(
    claims: Sequence[str],
    premises: Sequence[str],
    e5_tok: Optional[AutoTokenizer] = None,
    pho_tok: Optional[AutoTokenizer] = None,
    max_len: int = 256,
    check_truncation: bool = False,
) -> Tuple[Dict[str, torch.Tensor], List[bool]]:
    n = len(claims)
    encoded: Dict[str, torch.Tensor] = {}
    truncated = [False] * n
    claims_clean = [normalize_query(c) for c in claims]
    premises_clean = [normalize_query(p) for p in premises]

    def _check_cut(tok: AutoTokenizer, a, b, limit: int) -> None:
        if not check_truncation:
            return
        ids_list = (
            tok(list(a), add_special_tokens=True, truncation=False)["input_ids"]
            if b is None
            else tok(list(a), list(b), add_special_tokens=True, truncation=False)["input_ids"]
        )
        for i, ids in enumerate(ids_list):
            if len(ids) > limit:
                truncated[i] = True

    if e5_tok is not None:
        claim_limit = min(E5_CLAIM_MAX_LEN, max_len)
        e5_c = [f"query: {c}" for c in claims_clean]
        e5_p = [f"passage: {p}" for p in premises_clean]
        _check_cut(e5_tok, e5_c, None, claim_limit)
        _check_cut(e5_tok, e5_p, None, max_len)
        c_enc = e5_tok(e5_c, padding=True, truncation=True, max_length=claim_limit, return_tensors="pt")
        p_enc = e5_tok(e5_p, padding=True, truncation=True, max_length=max_len, return_tensors="pt")
        encoded["e5_claim_ids"] = c_enc["input_ids"]
        encoded["e5_claim_mask"] = c_enc["attention_mask"]
        encoded["e5_art_ids"] = p_enc["input_ids"]
        encoded["e5_art_mask"] = p_enc["attention_mask"]

    if pho_tok is not None:
        pho_c = [segment_vietnamese(c) for c in claims_clean]
        pho_p = [segment_vietnamese(p) for p in premises_clean]
        _check_cut(pho_tok, pho_c, pho_p, PHOBERT_MAX_LEN)
        pair = pho_tok(pho_c, pho_p, padding=True, truncation=True, max_length=PHOBERT_MAX_LEN, return_tensors="pt")
        encoded["pho_pair_ids"] = pair["input_ids"]
        encoded["pho_pair_mask"] = pair["attention_mask"]

    return encoded, truncated


# ================= 2. THỊ GIÁC & ĐẶC TRƯNG ẢNH =================
def get_image_transform() -> transforms.Compose:
    return transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])


def analyze_image_cues(pil_img: Image.Image) -> Tuple[np.ndarray, Dict[str, float]]:
    rgb = np.array(pil_img.convert("RGB"))
    h, w, _ = rgb.shape
    resized = cv2.resize(rgb, (256, 256))
    hsv = cv2.cvtColor(resized, cv2.COLOR_RGB2HSV)
    gray = cv2.cvtColor(resized, cv2.COLOR_RGB2GRAY)

    mask_r1 = cv2.inRange(hsv, np.array([0, 90, 70]), np.array([12, 255, 255]))
    mask_r2 = cv2.inRange(hsv, np.array([168, 90, 70]), np.array([180, 255, 255]))
    red_mask = cv2.bitwise_or(mask_r1, mask_r2)
    red_ratio = float(np.mean(red_mask > 0))

    k1 = np.eye(15, dtype=np.uint8)
    k2 = np.fliplr(k1)
    cross_overlap = cv2.bitwise_and(
        cv2.dilate(cv2.erode(red_mask, k1), np.ones((7, 7), np.uint8)),
        cv2.dilate(cv2.erode(red_mask, k2), np.ones((7, 7), np.uint8)),
    )
    cross_score = float(np.clip(np.sum(cross_overlap > 0) / 180.0, 0.0, 1.0))

    bin_inv = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 15, 10)
    dark_text_density = float(np.mean(bin_inv > 0))
    edge_density = float(np.mean(cv2.Canny(gray, 80, 180) > 0))
    aspect_ratio = float(np.clip(w / max(h, 1), 0.2, 5.0) / 5.0)
    sat_mean = float(np.mean(hsv[:, :, 1]) / 255.0)

    vec = np.array([red_ratio, cross_score, dark_text_density, edge_density, aspect_ratio, sat_mean], dtype=np.float32)
    return vec, {"red_ratio": red_ratio, "has_red_cross_x": cross_score, "dark_text_density": dark_text_density}


# ================= 3. ACTIVATION, LOSS & EARLY STOPPING =================
def get_activation(name: str) -> nn.Module:
    acts = {
        "relu": nn.ReLU(inplace=True),
        "leaky_relu": nn.LeakyReLU(0.1, inplace=True),
        "gelu": nn.GELU(),
        "silu": nn.SiLU(inplace=True),
        "mish": nn.Mish(inplace=True),
    }
    return acts[name.lower().strip()]


class FocalLoss(nn.Module):
    def __init__(self, gamma: float = 2.0, weight: Optional[torch.Tensor] = None):
        super().__init__()
        self.gamma = gamma
        self.weight = weight

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        ce = F.cross_entropy(logits, targets, weight=self.weight, reduction="none")
        pt = torch.exp(-ce)
        return (((1.0 - pt) ** self.gamma) * ce).mean()


class Poly1CrossEntropyLoss(nn.Module):
    def __init__(self, epsilon: float = 1.0, weight: Optional[torch.Tensor] = None):
        super().__init__()
        self.epsilon = epsilon
        self.weight = weight

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        ce = F.cross_entropy(logits, targets, weight=self.weight, reduction="none")
        pt = torch.exp(-ce)
        return (ce + self.epsilon * (1.0 - pt)).mean()


def get_loss_function(
    name: str,
    class_weights: Optional[torch.Tensor] = None,
    gamma: float = 2.0,
    label_smoothing: float = 0.05,
    poly_epsilon: float = 1.0,
) -> nn.Module:
    key = name.lower().strip()
    if key == "cross_entropy":
        return nn.CrossEntropyLoss(weight=class_weights)
    if key == "focal":
        return FocalLoss(gamma=gamma, weight=class_weights)
    if key == "label_smoothing":
        return nn.CrossEntropyLoss(weight=class_weights, label_smoothing=label_smoothing)
    if key == "poly_ce":
        return Poly1CrossEntropyLoss(epsilon=poly_epsilon, weight=class_weights)
    raise ValueError(f"Hàm loss '{name}' chưa hỗ trợ.")


class CustomEarlyStopping:
    def __init__(self, patience: int = 3, min_delta: float = 1e-4, mode: str = "max", restore_best_weights: bool = True):
        self.patience = patience
        self.min_delta = min_delta
        self.mode = mode
        self.restore_best_weights = restore_best_weights
        self.best_score: Optional[float] = None
        self.counter = 0
        self.early_stop = False
        self.best_state: Optional[Dict[str, torch.Tensor]] = None

    def step(self, score: float, model: nn.Module) -> bool:
        improved = (
            self.best_score is None
            or (score < self.best_score - self.min_delta if self.mode == "min" else score > self.best_score + self.min_delta)
        )
        if improved:
            self.best_score = score
            self.counter = 0
            if self.restore_best_weights:
                self.best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            return True
        self.counter += 1
        if self.counter >= self.patience:
            self.early_stop = True
        return False

    def restore(self, model: nn.Module) -> None:
        if self.restore_best_weights and self.best_state is not None:
            model.load_state_dict(self.best_state)


# ================= 4. KIẾN TRÚC MULTIMODAL FUSION =================
def _freeze_transformer_layers(backbone: nn.Module, freeze_layers: int) -> None:
    if freeze_layers <= 0:
        return
    if hasattr(backbone, "embeddings"):
        for p in backbone.embeddings.parameters():
            p.requires_grad = False
    if hasattr(backbone, "encoder") and hasattr(backbone.encoder, "layer"):
        for layer in backbone.encoder.layer[:freeze_layers]:
            for p in layer.parameters():
                p.requires_grad = False


def mean_pooling(last_hidden: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    mask = attention_mask.unsqueeze(-1).expand(last_hidden.size()).float()
    summed = torch.sum(last_hidden.float() * mask, dim=1)
    counts = mask.sum(dim=1).clamp(min=1e-6)
    return F.normalize(summed / counts, p=2, dim=1)


class LegalMultimodalVerifier(nn.Module):
    """
    Dual-Transformer (E5 + PhoBERT) NLI verifier.

    Note: The vision / Cross-Modal Attention branch (ResNet18 + 6 visual cues) is
    retained for checkpoint compatibility with `best_legal_fusion.pth` (641-dim
    fusion input), which was trained on text-only NLI batches (`has_image = 0`).
    At inference, OCR converts images to text before feeding this classifier.
    """

    VALID_MODES = {"dual_transformer", "e5_only", "phobert_only"}

    def __init__(
        self,
        num_classes: int = 3,
        fusion_mode: str = "dual_transformer",
        e5_name: str = E5_MODEL_NAME,
        phobert_name: str = PHOBERT_MODEL_NAME,
        vision_backbone: str = "resnet18",
        freeze_layers: int = 8,
        activation_name: str = "gelu",
        dropout: float = 0.25,
        pretrained_vision: bool = True,
    ):
        super().__init__()
        if fusion_mode not in self.VALID_MODES:
            raise ValueError(f"fusion_mode phải thuộc {sorted(self.VALID_MODES)}")

        self.fusion_mode = fusion_mode
        self.use_e5 = fusion_mode in {"dual_transformer", "e5_only"}
        self.use_phobert = fusion_mode in {"dual_transformer", "phobert_only"}

        if self.use_e5:
            self.e5_encoder = AutoModel.from_pretrained(e5_name)
            _freeze_transformer_layers(self.e5_encoder, freeze_layers)
            e5_dim = self.e5_encoder.config.hidden_size
            self.e5_pair_proj = nn.Sequential(
                nn.Linear(e5_dim * 4, 256),
                nn.LayerNorm(256),
                get_activation(activation_name),
                nn.Dropout(dropout),
            )
        else:
            self.e5_pair_proj = None

        if self.use_phobert:
            self.phobert_encoder = AutoModel.from_pretrained(phobert_name)
            _freeze_transformer_layers(self.phobert_encoder, freeze_layers)
            pho_dim = self.phobert_encoder.config.hidden_size
            self.pho_proj = nn.Sequential(
                nn.Linear(pho_dim, 256),
                nn.LayerNorm(256),
                get_activation(activation_name),
                nn.Dropout(dropout),
            )
        else:
            self.pho_proj = None

        text_dim = (256 if self.use_e5 else 0) + (256 if self.use_phobert else 0)

        if vision_backbone == "resnet18":
            weights = models.ResNet18_Weights.DEFAULT if pretrained_vision else None
            self.cnn = models.resnet18(weights=weights)
            cnn_dim = self.cnn.fc.in_features
            self.cnn.fc = nn.Identity()
            self.cnn_spatial = nn.Sequential(*list(self.cnn.children())[:-2])
        else:
            weights = models.MobileNet_V3_Small_Weights.DEFAULT if pretrained_vision else None
            self.cnn = models.mobilenet_v3_small(weights=weights)
            cnn_dim = self.cnn.classifier[0].in_features
            self.cnn.classifier = nn.Identity()
            self.cnn_spatial = self.cnn.features

        for p in self.cnn.parameters():
            p.requires_grad = False

        self.vision_proj = nn.Sequential(
            nn.Linear(cnn_dim + 6, 128),
            nn.LayerNorm(128),
            get_activation(activation_name),
            nn.Dropout(dropout),
        )
        self.vis_token_proj = nn.Linear(cnn_dim, 256)
        self.cue_token_proj = nn.Linear(6, 256)
        self.text_q_proj = nn.Linear(text_dim, 256)
        self.cross_attn = nn.MultiheadAttention(embed_dim=256, num_heads=4, dropout=dropout, batch_first=True)
        self.vis_attn_out = nn.Sequential(
            nn.Linear(256, 128),
            nn.LayerNorm(128),
            get_activation(activation_name),
            nn.Dropout(dropout),
        )

        total_in = text_dim + 128 + 1
        self.fusion_gate = nn.Sequential(nn.Linear(total_in, total_in), nn.Sigmoid())
        self.classifier = nn.Sequential(
            nn.Linear(total_in, 256),
            nn.LayerNorm(256),
            get_activation(activation_name),
            nn.Dropout(dropout),
            nn.Linear(256, 128),
            nn.LayerNorm(128),
            get_activation(activation_name),
            nn.Dropout(dropout * 0.5),
            nn.Linear(128, num_classes),
        )

    def forward(
        self,
        e5_claim_ids: Optional[torch.Tensor] = None,
        e5_claim_mask: Optional[torch.Tensor] = None,
        e5_art_ids: Optional[torch.Tensor] = None,
        e5_art_mask: Optional[torch.Tensor] = None,
        pho_pair_ids: Optional[torch.Tensor] = None,
        pho_pair_mask: Optional[torch.Tensor] = None,
        images: Optional[torch.Tensor] = None,
        visual_cues: Optional[torch.Tensor] = None,
        has_image: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        ref = e5_claim_ids if e5_claim_ids is not None else pho_pair_ids
        bs, device = ref.size(0), ref.device
        text_parts: List[torch.Tensor] = []

        if self.use_e5:
            c_out = self.e5_encoder(input_ids=e5_claim_ids, attention_mask=e5_claim_mask)
            a_out = self.e5_encoder(input_ids=e5_art_ids, attention_mask=e5_art_mask)
            c_emb = mean_pooling(c_out.last_hidden_state, e5_claim_mask)
            a_emb = mean_pooling(a_out.last_hidden_state, e5_art_mask)
            inter = torch.cat([c_emb, a_emb, torch.abs(c_emb - a_emb), c_emb * a_emb], dim=1)
            text_parts.append(self.e5_pair_proj(inter.to(c_out.last_hidden_state.dtype)))

        if self.use_phobert:
            p_out = self.phobert_encoder(input_ids=pho_pair_ids, attention_mask=pho_pair_mask)
            p_emb = mean_pooling(p_out.last_hidden_state, pho_pair_mask)
            text_parts.append(self.pho_proj(p_emb.to(p_out.last_hidden_state.dtype)))

        text_feat = torch.cat(text_parts, dim=1)
        dtype = text_feat.dtype

        use_vision = (
            images is not None
            and visual_cues is not None
            and (has_image is None or bool(torch.any(has_image > 0)))
        )
        if use_vision:
            img_flag = (
                has_image.to(device=device, dtype=dtype)
                if has_image is not None
                else torch.ones((bs, 1), device=device, dtype=dtype)
            )
            spatial_map = self.cnn_spatial(images).flatten(2).transpose(1, 2)
            vis_tokens = torch.cat([
                self.vis_token_proj(spatial_map.to(dtype)),
                self.cue_token_proj(visual_cues.to(dtype)).unsqueeze(1),
            ], dim=1)
            q_text = self.text_q_proj(text_feat).unsqueeze(1)
            vis_aligned, _ = self.cross_attn(q_text, vis_tokens, vis_tokens)
            vis_feat = self.vis_attn_out(vis_aligned.squeeze(1)) * img_flag
        else:
            vis_feat = torch.zeros((bs, 128), device=device, dtype=dtype)
            img_flag = torch.zeros((bs, 1), device=device, dtype=dtype)

        fused = torch.cat([text_feat, vis_feat, img_flag], dim=1)
        return self.classifier(fused * self.fusion_gate(fused))


# ================= 5. TRUY XUẤT LAI TỔNG QUÁT (FAISS + BM25 + RRF) =================
def _extract_explicit_refs(query: str) -> Tuple[set, Dict[str, set], set]:
    q = unicodedata.normalize("NFC", str(query or "")).casefold()
    clause_map: Dict[str, set] = {}
    for m in re.finditer(r"\bkhoản\s+(\d+[a-zđ]?)\s+điều\s+(\d+[a-zđ]?)\b", q):
        clause_map.setdefault(f"điều {m.group(2)}", set()).add(f"khoản {m.group(1)}")
    articles = {f"điều {m.group(1)}" for m in re.finditer(r"\bđiều\s+(\d+[a-zđ]?)\b", q)}
    doc_nums = {
        m.group(1).casefold()
        for m in re.finditer(r"\b(\d{1,4}/\d{4}/(?:qh\d+|nđ-cp|tt-[a-zđ]+|vbhn-[a-zđ]+))\b", q)
    }
    return articles, clause_map, doc_nums


class HybridLegalRetriever:
    def __init__(self, index_dir: Path, kb_path: Path, e5_dir: Path = E5_RETRIEVER_DIR):
        self.index_dir = Path(index_dir)
        self.kb_path = Path(kb_path)
        self.e5_dir = Path(e5_dir)
        self.faiss_path = self.index_dir / "legal_faiss.index"
        self.bm25_path = self.index_dir / "legal_bm25.pkl"

        self.index: Optional[faiss.Index] = None
        self.bm25: Optional[BM25Okapi] = None
        self.kb_df: Optional[pd.DataFrame] = None
        self._records: List[Dict[str, Any]] = []
        self._dense_encoder: Optional[AutoModel] = None
        self._dense_device: Optional[torch.device] = None
        self._dense_src: str = ""

    def _get_dense_encoder(self, device: torch.device) -> AutoModel:
        model_src = str(self.e5_dir) if self.e5_dir.exists() else E5_MODEL_NAME
        if self._dense_encoder is None or self._dense_device != device or self._dense_src != model_src:
            enc = AutoModel.from_pretrained(model_src).to(device)
            enc.eval()
            for p in enc.parameters():
                p.requires_grad = False
            self._dense_encoder = enc
            self._dense_device = device
            self._dense_src = model_src
        return self._dense_encoder

    @torch.no_grad()
    def encode_texts(self, texts: List[str], tokenizer: AutoTokenizer, device: torch.device, max_len: int = 256) -> np.ndarray:
        encoder = self._get_dense_encoder(device)
        enc = tokenizer(texts, padding=True, truncation=True, max_length=max_len, return_tensors="pt").to(device)
        out = encoder(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"])
        return mean_pooling(out.last_hidden_state, enc["attention_mask"]).cpu().numpy().astype(np.float32)

    def _passage_text(self, r: Dict[str, Any]) -> str:
        stxt = _clean_str(r.get("search_text"))
        if stxt:
            return stxt
        return "\n".join(p for p in (_clean_str(r.get("full_citation")), _clean_str(r.get("context")), _clean_str(r.get("content"))) if p)

    def build(self, tokenizer: AutoTokenizer, device: torch.device, batch_size: int = 64, max_len: int = 256) -> None:
        self.index_dir.mkdir(parents=True, exist_ok=True)
        kb_df = pd.read_parquet(self.kb_path)
        records = kb_df.to_dict("records")
        if not records:
            raise ValueError(f"Kho luật rỗng: {self.kb_path}")

        passages = [f"passage: {normalize_query(self._passage_text(r))}" for r in records]
        embs = [self.encode_texts(passages[i : i + batch_size], tokenizer, device, max_len=max_len) for i in range(0, len(passages), batch_size)]
        emb_matrix = np.vstack(embs)
        index = faiss.IndexFlatIP(emb_matrix.shape[1])
        index.add(emb_matrix)
        faiss.write_index(index, str(self.faiss_path))

        if not HAS_BM25 or BM25Okapi is None:
            raise ImportError("rank-bm25 is required to build the BM25 index. Install with: pip install rank-bm25")
        bm25 = BM25Okapi([bm25_tokenize(self._passage_text(r)) for r in records])
        joblib.dump(bm25, self.bm25_path)
        (self.index_dir / "corpus.sha256").write_text(_file_sha256(self.kb_path), encoding="utf-8")

        self.kb_df, self._records, self.index, self.bm25 = kb_df, records, index, bm25
        print(f"[INDEX] Đã lập chỉ mục {index.ntotal:,} Điều/Khoản (encoder: {self._dense_src}).")

    def load(self) -> bool:
        if not (self.faiss_path.exists() and self.bm25_path.exists() and self.kb_path.exists()):
            return False
        self.kb_df = pd.read_parquet(self.kb_path)
        self._records = self.kb_df.to_dict("records")
        self.index = faiss.read_index(str(self.faiss_path))
        self.bm25 = joblib.load(self.bm25_path)
        return True

    @torch.no_grad()
    def search(
        self,
        query: str,
        tokenizer: Optional[AutoTokenizer],
        device: Optional[torch.device],
        top_k: int = EVIDENCE_TOP_K,
        alpha_dense: float = ALPHA_DENSE,
        max_len: int = 256,
        rrf_k: int = RRF_K,
    ) -> List[Dict[str, Any]]:
        if self.index is None or self.bm25 is None or not self._records:
            return []

        n_docs = len(self._records)
        norm_q = normalize_query(query)
        articles_ref, clause_map, doc_nums_ref = _extract_explicit_refs(norm_q)
        candidate_k = min(max(top_k * 12, 80), n_docs)

        use_dense = (alpha_dense > 0.0) and (tokenizer is not None) and (device is not None)
        dense_map: Dict[int, float] = {}
        dense_rank: Dict[int, int] = {}
        q_emb: Optional[np.ndarray] = None
        if use_dense:
            q_emb = self.encode_texts([f"query: {norm_q}"], tokenizer, device, max_len=max_len)
            scores, ids = self.index.search(q_emb, candidate_k)
            for r_i, (idx, sc) in enumerate(zip(ids[0], scores[0]), 1):
                idx_i = int(idx)
                if 0 <= idx_i < n_docs:
                    dense_map[idx_i] = float(sc)
                    dense_rank[idx_i] = r_i

        q_legal_toks = legal_tokens(norm_q)
        bm25_raw = np.asarray(self.bm25.get_scores(bm25_tokenize(norm_q)), dtype=np.float64)
        nz = np.flatnonzero(bm25_raw > 0.0)
        if nz.size > 0:
            order = nz[np.argsort(bm25_raw[nz])[::-1][:candidate_k]]
            max_bm25 = float(bm25_raw[order[0]])
            bm25_rank = {int(idx): r + 1 for r, idx in enumerate(order)}
        else:
            max_bm25, bm25_rank = 0.0, {}

        pool = set(dense_map.keys()) | set(bm25_rank.keys())
        if not pool:
            return []

        eff_alpha = float(alpha_dense) if use_dense else 0.0
        default_rank = candidate_k + 60
        max_rrf = 1.0 / (rrf_k + 1)

        scored = []
        for idx in pool:
            rec = self._records[idx]
            d_sc = dense_map[idx] if idx in dense_map else (float(np.dot(q_emb[0], self.index.reconstruct(idx))) if (use_dense and q_emb is not None) else 0.0)
            b_raw = float(bm25_raw[idx])
            b_norm = b_raw / max_bm25 if max_bm25 > 0.0 else 0.0

            rrf_val = eff_alpha / (rrf_k + dense_rank.get(idx, default_rank)) + (1.0 - eff_alpha) / (rrf_k + bm25_rank.get(idx, default_rank))
            rrf_norm = rrf_val / max_rrf

            ref_boost = 0.0
            art_l = _clean_str(rec.get("article")).casefold()
            cls_l = _clean_str(rec.get("clause")).casefold()
            doc_l = _clean_str(rec.get("doc_number")).casefold()
            if articles_ref and art_l in articles_ref:
                ref_boost += 0.12
                if cls_l and cls_l in clause_map.get(art_l, set()):
                    ref_boost += 0.10
            if doc_nums_ref and doc_l in doc_nums_ref:
                ref_boost += 0.10

            hybrid = 0.55 * rrf_norm + 0.45 * (eff_alpha * max(d_sc, 0.0) + (1.0 - eff_alpha) * b_norm) + ref_boost
            scored.append((hybrid, rrf_val, d_sc, b_raw, idx))

        scored.sort(key=lambda x: x[0], reverse=True)
        hits: List[Dict[str, Any]] = []
        for rank, (hybrid, rrf_val, d_sc, b_raw, idx) in enumerate(scored[:top_k], 1):
            rec = self._records[idx]
            p_text = self._passage_text(rec)
            blob_toks = set(legal_tokens(p_text))
            hits.append({
                "kb_id": int(rec.get("kb_id", idx)),
                "chunk_id": _clean_str(rec.get("chunk_id")) or f"kb_{idx}",
                "article_id": _clean_str(rec.get("article_id")),
                "law_name": _clean_str(rec.get("law_name")),
                "doc_number": _clean_str(rec.get("doc_number")),
                "year": _clean_str(rec.get("year")),
                "article": _clean_str(rec.get("article")),
                "clause": _clean_str(rec.get("clause")) or None,
                "point": _clean_str(rec.get("point")) or None,
                "full_citation": _clean_str(rec.get("full_citation")),
                "context": _clean_str(rec.get("context")),
                "content": _clean_str(rec.get("content")),
                "search_text": p_text,
                "source": _clean_str(rec.get("source")),
                "page": int(rec.get("page", 0) or 0),
                "page_end": int(rec.get("page_end", rec.get("page", 0)) or 0),
                "bm25_score": float(b_raw),
                "faiss_score": float(d_sc),
                "rrf_score": float(rrf_val),
                "hybrid_score": round(float(hybrid), 6),
                "retrieval_rank": rank,
                "matched": list(dict.fromkeys(t for t in q_legal_toks if t in blob_toks)),
            })
        return hits


def pdf_retriever() -> HybridLegalRetriever:
    return HybridLegalRetriever(
        index_dir=LEGAL_CORPUS_DIR / "index",
        kb_path=LEGAL_CORPUS_DIR / "retrieval.parquet",
        e5_dir=E5_RETRIEVER_DIR,
    )

# ================= 6. CROSS-ENCODER RERANKER =================
RERANKER_MODEL_NAME = "BAAI/bge-reranker-v2-m3"


class LegalReranker:
    """Reranker nhẹ giúp đẩy đúng Khoản/Điểm lên Top 1 sau bước Hybrid FAISS + BM25."""

    def __init__(self, model_name: str = RERANKER_MODEL_NAME):
        self.model_name = model_name
        self.model = None
        self.tokenizer = None
        self.device = None

    def load(self, device: torch.device) -> bool:
        if self.model is not None and self.device == device:
            return True
        try:
            from transformers import AutoModelForSequenceClassification

            self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
            self.model = AutoModelForSequenceClassification.from_pretrained(self.model_name).to(device)
            self.model.eval()
            self.device = device
            return True
        except Exception as exc:
            print(f"[RERANKER] Bỏ qua Cross-Encoder ({self.model_name}): {exc}")
            return False

    @torch.no_grad()
    def rerank(self, query: str, candidates: List[Dict[str, Any]], max_len: int = 256) -> List[Dict[str, Any]]:
        if not candidates or self.model is None or self.tokenizer is None:
            return candidates
        pairs = [(query, c.get("search_text") or f"{c.get('context', '')} {c.get('content', '')}") for c in candidates]
        enc = self.tokenizer(
            [p[0] for p in pairs],
            [p[1] for p in pairs],
            padding=True,
            truncation=True,
            max_length=max_len,
            return_tensors="pt",
        ).to(self.device)
        scores = self.model(**enc).logits.squeeze(-1).float().cpu().numpy()
        for c, sc in zip(candidates, scores):
            c["rerank_score"] = float(sc)
        return sorted(candidates, key=lambda x: x.get("rerank_score", -1e9), reverse=True)