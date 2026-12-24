"""
src/train.py
------------
Huấn luyện 2 giai đoạn trực quan, dễ chỉnh siêu tham số ngay đầu file:
  - Giai đoạn 1: Fine-tune E5 Bi-Encoder bằng MultipleNegativesRankingLoss (InfoNCE)
                 rồi tự động dựng lại chỉ mục FAISS + BM25 trên kho `data/Luat`.
  - Giai đoạn 2: Fine-tune LegalMultimodalVerifier (NLI 3 lớp, bỏ shortcut dấu X đỏ)
                 + Temperature Scaling trên tập Validation để hiệu chỉnh xác suất.
"""
import gc
import json
import math
import random
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, f1_score
from sklearn.utils.class_weight import compute_class_weight
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
from transformers import AutoModel, AutoTokenizer, get_cosine_schedule_with_warmup

from model import (
    BASE_DIR,
    E5_MODEL_NAME,
    E5_RETRIEVER_DIR,
    LABEL_NAMES,
    MODELS_DIR,
    PHOBERT_MODEL_NAME,
    CustomEarlyStopping,
    LegalMultimodalVerifier,
    encode_nli_pairs,
    get_loss_function,
    mean_pooling,
    normalize_query,
    pdf_retriever,
)

from transformers.utils import logging
logging.set_verbosity_error()

# =====================================================================
# BẢNG SIÊU THAM SỐ (CHỈNH TRỰC TIẾP TẠI ĐÂY)
# =====================================================================
TRAIN_RETRIEVER = True            # Giai đoạn 1: Fine-tune E5 Retriever + rebuild FAISS
TRAIN_VERIFIER = True             # Giai đoạn 2: Fine-tune NLI Verifier + Temperature Scaling
SEED = 42
NUM_WORKERS = 2

# --- Giai đoạn 1: E5 Retriever (InfoNCE Contrastive) ---
RET_EPOCHS = 3
RET_BATCH_SIZE = 32               # Giảm xuống 16 nếu VRAM < 8GB
RET_LR = 2e-5
RET_MAX_LEN = 224
RET_TEMPERATURE = 0.05

# --- Giai đoạn 2: Multimodal Verifier (NLI 3 lớp) ---
FUSION_MODE = "dual_transformer"  # "dual_transformer" | "e5_only" | "phobert_only"
VISION_BACKBONE = "resnet18"
ACTIVATION = "gelu"
LOSS_NAME = "focal"               # "cross_entropy" | "focal" | "label_smoothing" | "poly_ce"
LABEL_SMOOTHING = 0.05
FREEZE_LAYERS = 8                 # Mở khóa 4 tầng cuối của E5 & PhoBERT
DROPOUT = 0.25

NLI_EPOCHS = 6
NLI_BATCH_SIZE = 16
GRAD_ACCUM_STEPS = 2
HEAD_LR = 3e-4
TRANSFORMER_LR = 2e-5
WARMUP_RATIO = 0.10
WEIGHT_DECAY = 1e-2
MAX_SEQ_LEN = 256
EARLY_STOP_PATIENCE = 2

PROCESSED_DIR = BASE_DIR / "data" / "processed"
FIGURES_DIR = BASE_DIR / "reports" / "figures"


def set_seed(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# =====================================================================
# GIAI ĐOẠN 1: FINE-TUNE E5 RETRIEVER (InfoNCE / MultipleNegativesRankingLoss)
# =====================================================================
class RetrievalPairDataset(Dataset):
    def __init__(self, df: pd.DataFrame):
        self.queries = [f"query: {normalize_query(x)}" for x in df["query"].fillna("")]
        self.positives = [f"passage: {normalize_query(x)}" for x in df["positive"].fillna("")]
        negs = df["negative"].fillna("").tolist() if "negative" in df.columns else [""] * len(df)
        self.negatives = [f"passage: {normalize_query(x)}" if str(x).strip() else "" for x in negs]

    def __len__(self) -> int:
        return len(self.queries)

    def __getitem__(self, idx: int) -> Tuple[str, str, str]:
        return self.queries[idx], self.positives[idx], self.negatives[idx]


def train_e5_retriever(device: torch.device) -> None:
    train_path = PROCESSED_DIR / "retrieval_train.parquet"
    val_path = PROCESSED_DIR / "retrieval_val.parquet"
    if not train_path.exists():
        print(f"[SKIP] Chưa có {train_path}. Hãy chạy `python src/preprocess_eda.py` trước.")
        return

    print("\n================ GIAI ĐOẠN 1: FINE-TUNE E5 RETRIEVER ================")
    train_df = pd.read_parquet(train_path)
    val_df = pd.read_parquet(val_path) if val_path.exists() else train_df.sample(min(500, len(train_df)), random_state=SEED)

    tok = AutoTokenizer.from_pretrained(E5_MODEL_NAME)
    encoder = AutoModel.from_pretrained(E5_MODEL_NAME).to(device)
    use_amp = device.type == "cuda"

    def _collate(batch):
        qs, ps, ns = zip(*batch)
        q_enc = tok(list(qs), padding=True, truncation=True, max_length=128, return_tensors="pt")
        p_enc = tok(list(ps), padding=True, truncation=True, max_length=RET_MAX_LEN, return_tensors="pt")
        valid_negs = [n for n in ns if n]
        n_enc = tok(valid_negs, padding=True, truncation=True, max_length=RET_MAX_LEN, return_tensors="pt") if valid_negs else None
        return q_enc, p_enc, n_enc

    train_loader = DataLoader(RetrievalPairDataset(train_df), batch_size=RET_BATCH_SIZE, shuffle=True, drop_last=True, collate_fn=_collate)
    val_loader = DataLoader(RetrievalPairDataset(val_df), batch_size=RET_BATCH_SIZE, shuffle=False, collate_fn=_collate)

    optimizer = torch.optim.AdamW(encoder.parameters(), lr=RET_LR, weight_decay=WEIGHT_DECAY)
    total_steps = max(len(train_loader) * RET_EPOCHS, 1)
    scheduler = get_cosine_schedule_with_warmup(optimizer, int(0.1 * total_steps), total_steps)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp) if use_amp else None

    def _info_nce(q_enc, p_enc, n_enc):
        q_emb = mean_pooling(encoder(**{k: v.to(device) for k, v in q_enc.items()}).last_hidden_state, q_enc["attention_mask"].to(device))
        p_emb = mean_pooling(encoder(**{k: v.to(device) for k, v in p_enc.items()}).last_hidden_state, p_enc["attention_mask"].to(device))
        cand_embs = p_emb
        if n_enc is not None:
            n_emb = mean_pooling(encoder(**{k: v.to(device) for k, v in n_enc.items()}).last_hidden_state, n_enc["attention_mask"].to(device))
            cand_embs = torch.cat([p_emb, n_emb], dim=0)
        sim = torch.matmul(q_emb, cand_embs.T) / RET_TEMPERATURE
        labels = torch.arange(q_emb.size(0), device=device)
        return F.cross_entropy(sim, labels), (sim.argmax(dim=1) == labels).float().mean().item()

    best_val_acc = -1.0
    E5_RETRIEVER_DIR.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, RET_EPOCHS + 1):
        encoder.train()
        tr_loss, tr_acc = [], []
        for q_enc, p_enc, n_enc in tqdm(train_loader, desc=f"[E5] Epoch {epoch}/{RET_EPOCHS} Train", leave=False):
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, enabled=use_amp):
                loss, acc = _info_nce(q_enc, p_enc, n_enc)
            if use_amp and scaler is not None:
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(encoder.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(encoder.parameters(), 1.0)
                optimizer.step()
            scheduler.step()
            tr_loss.append(loss.item())
            tr_acc.append(acc)

        encoder.eval()
        va_acc = []
        with torch.no_grad():
            for q_enc, p_enc, n_enc in val_loader:
                _, acc = _info_nce(q_enc, p_enc, n_enc)
                va_acc.append(acc)
        mean_va = float(np.mean(va_acc)) if va_acc else 0.0
        mark = ""
        if mean_va > best_val_acc:
            best_val_acc = mean_va
            encoder.save_pretrained(E5_RETRIEVER_DIR)
            tok.save_pretrained(E5_RETRIEVER_DIR)
            mark = " [*BEST*]"
        print(f"[E5] Epoch {epoch}/{RET_EPOCHS} | Train Loss={np.mean(tr_loss):.4f} InBatchAcc={np.mean(tr_acc):.4f} | Val InBatchAcc={mean_va:.4f}{mark}")

    del encoder, optimizer, scheduler
    if use_amp:
        torch.cuda.empty_cache()
    gc.collect()

    print("[E5] Dựng lại chỉ mục FAISS + BM25 bằng E5 vừa fine-tune...")
    pdf_retriever().build(tokenizer=tok, device=device, max_len=MAX_SEQ_LEN)


# =====================================================================
# GIAI ĐOẠN 2: FINE-TUNE VERIFIER NLI + TEMPERATURE SCALING
# =====================================================================
class LegalNLIDataset(Dataset):
    def __init__(self, df: pd.DataFrame):
        self.claims = df["claim_text"].fillna("").astype(str).tolist()
        self.articles = df["article_text"].fillna("").astype(str).tolist()
        self.labels = df["label_id"].astype(np.int64).to_numpy()

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int):
        return self.claims[idx], self.articles[idx], int(self.labels[idx])


class DualTokenizerCollator:
    def __init__(self, use_e5: bool, use_pho: bool, max_len: int = MAX_SEQ_LEN):
        e5_src = str(E5_RETRIEVER_DIR) if E5_RETRIEVER_DIR.exists() else E5_MODEL_NAME
        self.e5_tok = AutoTokenizer.from_pretrained(e5_src) if use_e5 else None
        self.pho_tok = AutoTokenizer.from_pretrained(PHOBERT_MODEL_NAME) if use_pho else None
        self.max_len = max_len

    def __call__(self, batch):
        claims, articles, labels = zip(*batch)
        out, _ = encode_nli_pairs(claims, articles, self.e5_tok, self.pho_tok, self.max_len)
        out["labels"] = torch.tensor(labels, dtype=torch.long)
        return out


def run_nli_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    optimizer: Optional[torch.optim.Optimizer] = None,
    scheduler=None,
    scaler=None,
    grad_accum: int = 1,
    lr_log: Optional[List[float]] = None,
    desc: str = "Train",
) -> Tuple[float, float, float, np.ndarray, np.ndarray]:
    is_train = optimizer is not None
    model.train(is_train)
    use_amp = (device.type == "cuda") and (scaler is not None)

    total_loss, total_samples = 0.0, 0
    logits_all, targets_all = [], []
    if is_train:
        optimizer.zero_grad(set_to_none=True)

    with (torch.enable_grad() if is_train else torch.no_grad()):
        for step, batch in enumerate(tqdm(loader, desc=desc, leave=False)):
            labels = batch.pop("labels").to(device, non_blocking=True)
            inputs = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
            bs = int(labels.size(0))

            with torch.amp.autocast(device_type=device.type, enabled=use_amp):
                logits = model(**inputs)
                raw_loss = criterion(logits, labels)
                loss = raw_loss / grad_accum if is_train else raw_loss

            if is_train:
                if use_amp:
                    scaler.scale(loss).backward()
                    if (step + 1) % grad_accum == 0 or (step + 1) == len(loader):
                        scaler.unscale_(optimizer)
                        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.2)
                        scaler.step(optimizer)
                        scaler.update()
                        optimizer.zero_grad(set_to_none=True)
                        if scheduler is not None:
                            scheduler.step()
                        if lr_log is not None:
                            lr_log.append(optimizer.param_groups[0]["lr"])
                else:
                    loss.backward()
                    if (step + 1) % grad_accum == 0 or (step + 1) == len(loader):
                        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.2)
                        optimizer.step()
                        optimizer.zero_grad(set_to_none=True)
                        if scheduler is not None:
                            scheduler.step()
                        if lr_log is not None:
                            lr_log.append(optimizer.param_groups[0]["lr"])

            total_loss += float(raw_loss.detach().item()) * bs
            total_samples += bs
            logits_all.append(logits.detach().cpu().numpy())
            targets_all.append(labels.detach().cpu().numpy())

    logits_np = np.vstack(logits_all)
    targets_np = np.concatenate(targets_all)
    preds_np = np.argmax(logits_np, axis=1)
    return (
        total_loss / max(total_samples, 1),
        float(accuracy_score(targets_np, preds_np)),
        float(f1_score(targets_np, preds_np, average="macro", zero_division=0)),
        logits_np,
        targets_np,
    )


def fit_temperature(val_logits: np.ndarray, val_labels: np.ndarray) -> float:
    logits_t = torch.tensor(val_logits, dtype=torch.float32)
    labels_t = torch.tensor(val_labels, dtype=torch.long)
    log_temp = torch.zeros(1, requires_grad=True)
    opt = torch.optim.LBFGS([log_temp], lr=0.05, max_iter=50)

    def _closure():
        opt.zero_grad()
        loss = F.cross_entropy(logits_t / torch.exp(log_temp).clamp(0.3, 5.0), labels_t)
        loss.backward()
        return loss

    opt.step(_closure)
    return float(torch.exp(log_temp).clamp(0.3, 5.0).item())


def plot_curves(history: Dict[str, List[float]], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    ep = range(1, len(history["train_loss"]) + 1)
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    axes[0, 0].plot(ep, history["train_loss"], "o-", label="Train")
    axes[0, 0].plot(ep, history["val_loss"], "s-", label="Val")
    axes[0, 0].set_title("Loss")
    axes[0, 0].legend()

    axes[0, 1].plot(ep, history["train_acc"], "o-", label="Train")
    axes[0, 1].plot(ep, history["val_acc"], "s-", label="Val")
    axes[0, 1].set_title("Accuracy")
    axes[0, 1].legend()

    axes[1, 0].plot(ep, history["train_f1"], "o-", label="Train")
    axes[1, 0].plot(ep, history["val_f1"], "s-", label="Val")
    axes[1, 0].set_title("Macro-F1")
    axes[1, 0].legend()

    if history.get("lr"):
        axes[1, 1].plot(history["lr"], color="#756bb1")
    axes[1, 1].set_title("Learning Rate Schedule")
    plt.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def train_nli_verifier(device: torch.device) -> None:
    train_path = PROCESSED_DIR / "train_nli.parquet"
    val_path = PROCESSED_DIR / "val_nli.parquet"
    if not (train_path.exists() and val_path.exists()):
        print(f"[SKIP] Chưa có {train_path} / {val_path}. Hãy chạy `python src/preprocess_eda.py` trước.")
        return

    print("\n================ GIAI ĐOẠN 2: FINE-TUNE NLI VERIFIER ================")
    train_df = pd.read_parquet(train_path)
    val_df = pd.read_parquet(val_path)
    print(f"[DATA] NLI Train: {len(train_df):,} | Val: {len(val_df):,}")

    use_e5 = FUSION_MODE in {"dual_transformer", "e5_only"}
    use_pho = FUSION_MODE in {"dual_transformer", "phobert_only"}
    e5_src = str(E5_RETRIEVER_DIR) if E5_RETRIEVER_DIR.exists() else E5_MODEL_NAME

    collator = DualTokenizerCollator(use_e5=use_e5, use_pho=use_pho, max_len=MAX_SEQ_LEN)
    train_loader = DataLoader(
        LegalNLIDataset(train_df),
        batch_size=NLI_BATCH_SIZE,
        shuffle=True,
        num_workers=NUM_WORKERS,
        pin_memory=(device.type == "cuda"),
        collate_fn=collator,
    )
    val_loader = DataLoader(
        LegalNLIDataset(val_df),
        batch_size=NLI_BATCH_SIZE * 2,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=(device.type == "cuda"),
        collate_fn=collator,
    )

    model = LegalMultimodalVerifier(
        num_classes=len(LABEL_NAMES),
        fusion_mode=FUSION_MODE,
        e5_name=e5_src,
        phobert_name=PHOBERT_MODEL_NAME,
        vision_backbone=VISION_BACKBONE,
        freeze_layers=FREEZE_LAYERS,
        activation_name=ACTIVATION,
        dropout=DROPOUT,
        pretrained_vision=True,
    ).to(device)

    cls_weights_np = compute_class_weight(
        class_weight="balanced",
        classes=np.array([0, 1, 2]),
        y=train_df["label_id"].astype(int).to_numpy(),
    )
    cls_weights = torch.tensor(cls_weights_np, dtype=torch.float32, device=device)
    criterion = get_loss_function(LOSS_NAME, class_weights=cls_weights, label_smoothing=LABEL_SMOOTHING)

    transformer_params, head_params = [], []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if name.startswith(("e5_encoder", "phobert_encoder")):
            transformer_params.append(param)
        else:
            head_params.append(param)

    optimizer = torch.optim.AdamW(
        [
            {"params": head_params, "lr": HEAD_LR},
            {"params": transformer_params, "lr": TRANSFORMER_LR},
        ],
        weight_decay=WEIGHT_DECAY,
    )
    steps_per_epoch = max(math.ceil(len(train_loader) / GRAD_ACCUM_STEPS), 1)
    total_steps = steps_per_epoch * NLI_EPOCHS
    scheduler = get_cosine_schedule_with_warmup(optimizer, int(WARMUP_RATIO * total_steps), total_steps)
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp) if use_amp else None

    early_stopper = CustomEarlyStopping(patience=EARLY_STOP_PATIENCE, mode="max", restore_best_weights=True)
    history: Dict[str, List[float]] = {
        "train_loss": [], "val_loss": [],
        "train_acc": [], "val_acc": [],
        "train_f1": [], "val_f1": [],
        "lr": [],
    }
    best_val_f1 = -1.0
    best_val_logits, best_val_targets = None, None

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    ckpt_path = MODELS_DIR / "best_legal_fusion.pth"
    cfg = {
        "num_classes": len(LABEL_NAMES),
        "label_names": LABEL_NAMES,
        "fusion_mode": FUSION_MODE,
        "e5_name": E5_MODEL_NAME,
        "phobert_name": PHOBERT_MODEL_NAME,
        "vision_backbone": VISION_BACKBONE,
        "freeze_layers": FREEZE_LAYERS,
        "activation_name": ACTIVATION,
        "loss_name": LOSS_NAME,
        "dropout": DROPOUT,
        "max_len": MAX_SEQ_LEN,
    }

    for epoch in range(1, NLI_EPOCHS + 1):
        tr_loss, tr_acc, tr_f1, _, _ = run_nli_epoch(
            model, train_loader, criterion, device,
            optimizer=optimizer, scheduler=scheduler, scaler=scaler,
            grad_accum=GRAD_ACCUM_STEPS, lr_log=history["lr"],
            desc=f"[NLI] Epoch {epoch}/{NLI_EPOCHS} Train",
        )
        va_loss, va_acc, va_f1, va_logits, va_targets = run_nli_epoch(
            model, val_loader, criterion, device,
            desc=f"[NLI] Epoch {epoch}/{NLI_EPOCHS} Val",
        )
        history["train_loss"].append(tr_loss)
        history["val_loss"].append(va_loss)
        history["train_acc"].append(tr_acc)
        history["val_acc"].append(va_acc)
        history["train_f1"].append(tr_f1)
        history["val_f1"].append(va_f1)

        improved = early_stopper.step(va_f1, model)
        mark = ""
        if improved:
            best_val_f1 = va_f1
            best_val_logits, best_val_targets = va_logits, va_targets
            mark = " [*BEST*]"
        print(
            f"[NLI] Epoch {epoch}/{NLI_EPOCHS} | "
            f"Train Loss={tr_loss:.4f} Acc={tr_acc:.4f} F1={tr_f1:.4f} | "
            f"Val Loss={va_loss:.4f} Acc={va_acc:.4f} F1={va_f1:.4f}{mark}"
        )
        if early_stopper.early_stop:
            print(f"[EARLY STOP] Dừng sớm tại epoch {epoch}.")
            break

    early_stopper.restore(model)
    temperature = 1.0
    if best_val_logits is not None and best_val_targets is not None:
        temperature = fit_temperature(best_val_logits, best_val_targets)
    print(f"[CALIBRATION] Optimal Temperature = {temperature:.4f}")

    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "config": cfg,
            "best_val_f1": float(best_val_f1),
            "temperature": float(temperature),
            "history": history,
        },
        ckpt_path,
    )
    plot_curves(history, FIGURES_DIR / "train_nli_curves.png")
    (BASE_DIR / "reports" / "train_history.json").write_text(
        json.dumps({"best_val_f1": float(best_val_f1), "temperature": float(temperature), "history": history}, indent=2),
        encoding="utf-8",
    )
    print(f"[DONE] Đã lưu checkpoint tốt nhất tại {ckpt_path} (Val Macro-F1={best_val_f1:.4f})")


def main() -> None:
    set_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[DEVICE] Sử dụng thiết bị: {device}")
    if TRAIN_RETRIEVER:
        train_e5_retriever(device)
    if TRAIN_VERIFIER:
        train_nli_verifier(device)


if __name__ == "__main__":
    main()