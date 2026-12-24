import argparse
import json
import os
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd
try:
    import matplotlib.pyplot as plt
    import seaborn as sns
    HAS_PLOT = True
except ImportError:
    plt = None
    sns = None
    HAS_PLOT = False
import torch
from sklearn.metrics import (
    accuracy_score,
    auc,
    classification_report,
    confusion_matrix,
    f1_score,
    roc_curve,
)
from sklearn.preprocessing import label_binarize
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import AutoTokenizer

from model import (
    ALPHA_DENSE,
    E5_MODEL_NAME,
    LABEL_NAMES,
    RERANK_TOP_K,
    RRF_K,
    HybridLegalRetriever,
    LegalMultimodalVerifier,
)
from train import DualTokenizerCollator, LegalNLIDataset

BASE_DIR = Path(__file__).resolve().parent.parent
_DATA_ROOT = Path(os.getenv("VIETLAW_DATA_DIR") or (BASE_DIR / "data"))
PROCESSED_DIR = _DATA_ROOT / "processed"
MODELS_DIR = Path(os.getenv("VIETLAW_MODELS_DIR") or (BASE_DIR / "models"))
FIGURES_DIR = BASE_DIR / "reports" / "figures"

HF_SAMPLE_PER_CLASS = 10

if HAS_PLOT and sns is not None:
    sns.set_theme(style="whitegrid", font_scale=1.05)


def write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def _load_nli_split(split: str) -> pd.DataFrame:
    pq_path = PROCESSED_DIR / f"{split}_nli.parquet"
    if pq_path.exists():
        return pd.read_parquet(pq_path)
    csv_path = PROCESSED_DIR / f"{split}_nli.csv"
    if csv_path.exists():
        return pd.read_csv(csv_path)
    raise FileNotFoundError(f"Không tìm thấy dữ liệu split '{split}' trong {PROCESSED_DIR}")


def evaluate_retrieval(
    test_df: pd.DataFrame,
    retriever: HybridLegalRetriever,
    device: torch.device,
    max_queries: int = 300,
) -> pd.DataFrame:
    valid_df = test_df[test_df["label_id"] == 1].dropna(subset=["full_citation"]).head(max_queries)
    e5_tok = AutoTokenizer.from_pretrained(E5_MODEL_NAME)

    configs = [
        ("BM25 Lexical Only", 0.0),
        ("FAISS Dense Only", 1.0),
        ("Hybrid RRF (FAISS + BM25)", ALPHA_DENSE),
    ]
    rows = []

    for method_name, alpha in configs:
        r1, r3, r5, mrr = [], [], [], []
        for _, row in tqdm(valid_df.iterrows(), total=len(valid_df), desc=f"Eval {method_name}", leave=False):
            target_cit = str(row["full_citation"])
            hits = retriever.search(
                query=str(row["claim_text"]),
                tokenizer=e5_tok,
                device=device,
                top_k=5,
                alpha_dense=alpha,
            )
            hit_cits = [h["full_citation"] for h in hits]
            r1.append(1.0 if target_cit in hit_cits[:1] else 0.0)
            r3.append(1.0 if target_cit in hit_cits[:3] else 0.0)
            r5.append(1.0 if target_cit in hit_cits[:5] else 0.0)
            if target_cit in hit_cits:
                mrr.append(1.0 / (hit_cits.index(target_cit) + 1))
            else:
                mrr.append(0.0)

        rows.append({
            "Phương pháp": method_name,
            "Recall@1": np.mean(r1),
            "Recall@3": np.mean(r3),
            "Recall@5": np.mean(r5),
            "MRR@5": np.mean(mrr),
        })

    res_df = pd.DataFrame(rows)
    melted = res_df.melt(id_vars="Phương pháp", var_name="Chỉ số", value_name="Điểm")
    plt.figure(figsize=(10, 5))
    ax = sns.barplot(data=melted, x="Chỉ số", y="Điểm", hue="Phương pháp", palette="viridis")
    ax.set_ylim(0, 1.08)
    ax.set_title("So sánh hiệu năng truy xuất Điều/Khoản luật (BM25 vs FAISS vs Hybrid RRF)")
    for container in ax.containers:
        ax.bar_label(container, fmt="%.3f", fontsize=8, padding=2)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "eval_retrieval_comparison.png", dpi=180)
    plt.close()
    return res_df


@torch.no_grad()
def evaluate_classifier(
    test_df: pd.DataFrame, model: LegalMultimodalVerifier, cfg: dict, device: torch.device, prefix="eval"
) -> dict:
    model.eval()
    use_e5 = cfg["fusion_mode"] in {"dual_transformer", "e5_only"}
    use_pho = cfg["fusion_mode"] in {"dual_transformer", "phobert_only"}

    test_ds = LegalNLIDataset(test_df)
    collator = DualTokenizerCollator(use_e5=use_e5, use_pho=use_pho, max_len=cfg["max_len"])
    loader = DataLoader(test_ds, batch_size=32, shuffle=False, num_workers=2, collate_fn=collator)

    probs_all, targets_all = [], []
    use_amp = device.type == "cuda"
    for batch in tqdm(loader, desc="Đánh giá Classifier trên Test"):
        labels = batch.pop("labels")
        inputs = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
        if use_amp:
            with torch.amp.autocast("cuda"):
                logits = model(**inputs)
        else:
            logits = model(**inputs)
        probs = torch.softmax(logits, dim=1).cpu().numpy()
        probs_all.append(probs)
        targets_all.extend(labels.numpy())

    y_prob = np.vstack(probs_all)
    y_true = np.array(targets_all)
    y_pred = np.argmax(y_prob, axis=1)

    acc = accuracy_score(y_true, y_pred)
    macro_f1 = f1_score(y_true, y_pred, average="macro", zero_division=0)
    report = classification_report(y_true, y_pred, target_names=LABEL_NAMES, digits=4)
    print("\n================ BÁO CÁO ĐÁNH GIÁ TRÊN TẬP TEST ================")
    print(f"Test Accuracy : {acc:.4f}")
    print(f"Test Macro-F1 : {macro_f1:.4f}\n")
    print(report)

    cm = confusion_matrix(y_true, y_pred, normalize="true")
    plt.figure(figsize=(8, 6))
    sns.heatmap(
        cm,
        annot=True,
        fmt=".2%",
        cmap="Blues",
        xticklabels=["Vi phạm (0)", "Hợp pháp (1)", "Không đủ căn cứ (2)"],
        yticklabels=["Vi phạm (0)", "Hợp pháp (1)", "Không đủ căn cứ (2)"],
    )
    plt.title(f"Ma trận nhầm lẫn chuẩn hóa (Acc={acc:.2%}, Macro-F1={macro_f1:.3f})")
    plt.xlabel("Nhãn dự đoán")
    plt.ylabel("Nhãn thực tế")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / f"{prefix}_confusion_matrix.png", dpi=180)
    plt.close()

    y_bin = label_binarize(y_true, classes=[0, 1, 2])
    plt.figure(figsize=(8, 6))
    colors = ["#d95f02", "#1b9e77", "#7570b3"]
    for i, (cls_name, color) in enumerate(zip(LABEL_NAMES, colors)):
        fpr, tpr, _ = roc_curve(y_bin[:, i], y_prob[:, i])
        roc_auc = auc(fpr, tpr)
        plt.plot(fpr, tpr, color=color, lw=2, label=f"{cls_name} (AUC = {roc_auc:.3f})")
    plt.plot([0, 1], [0, 1], "k--", lw=1)
    plt.title("Đường cong ROC-AUC theo từng lớp kiểm chứng")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / f"{prefix}_roc_curves.png", dpi=180)
    plt.close()

    if "mutation_type" in test_df.columns:
        eval_df = test_df.copy()
        eval_df["correct"] = (y_true == y_pred).astype(float)
        by_mut = eval_df.groupby("mutation_type")["correct"].agg(["count", "mean"]).reset_index()
        plt.figure(figsize=(9, 4.5))
        ax = sns.barplot(data=by_mut, x="mean", y="mutation_type", palette="crest")
        ax.set_xlim(0, 1.08)
        ax.set_title("Độ chính xác phân loại theo từng dạng tình huống pháp lý")
        ax.set_xlabel("Độ chính xác (Accuracy)")
        ax.set_ylabel("Loại mẫu kiểm thử")
        for i, r in by_mut.iterrows():
            ax.text(r["mean"] + 0.015, i, f"{r['mean']:.1%} (n={int(r['count'])})", va="center", fontsize=9)
        plt.tight_layout()
        plt.savefig(FIGURES_DIR / f"{prefix}_accuracy_by_mutation.png", dpi=180)
        plt.close()

    return {"accuracy": float(acc), "macro_f1": float(macro_f1)}


def canonical(text):
    return " ".join(unicodedata.normalize("NFC", text).casefold().split())


def citation_matches(hit, case):
    _, number, article, clause, point, phrase = case
    if number != hit["doc_number"] or canonical(phrase) not in canonical(hit["content"]):
        return False
    if "chunk_id" not in hit:
        return hit["article"] == "Điều " + article
    return (
        hit["article"] == "Điều " + article
        and hit["clause"] == ("Khoản " + clause if clause else None)
        and hit["point"] == ("Điểm " + point if point else None)
    )


def retrieval_metrics(ranks):
    return {
        **{f"Recall@{k}": sum(0 < i <= k for i in ranks) / len(ranks) for k in (1, 3, 5, 10)},
        "Precision@5": sum(0 < i <= 5 for i in ranks) / (5 * len(ranks)),
        "MRR@5": sum(1 / i for i in ranks if 0 < i <= 5) / len(ranks),
        "MRR@10": sum(1 / i for i in ranks if 0 < i <= 10) / len(ranks),
    }


def evaluate_corpus(system):
    from verifier import verify_single_claim

    cases_path = Path(__file__).with_name("legal_cases.json")
    if not cases_path.exists():
        print(f"[SKIP] Không tìm thấy {cases_path}")
        return None
    cases = json.loads(cases_path.read_text(encoding="utf-8"))
    new = system["retriever"]
    if new is None:
        raise RuntimeError("Cần chạy python src/preprocess_eda.py trước khi đánh giá")

    methods = [("BM25", new, 0.0), ("Dense", new, 1.0), ("Hybrid", new, ALPHA_DENSE)]
    report = {"queries": len(cases), "retrieval": {}, "end_to_end": []}
    for name, retriever, alpha in methods:
        ranks, article_hits = [], []
        for case in cases:
            hits = retriever.search(
                case[0], system["e5_tok"], system["device"],
                top_k=10, alpha_dense=alpha, rrf_k=RRF_K,
            )
            article_hits.append(any(h["doc_number"] == case[1] and h["article"] == "Điều " + case[2] for h in hits[:5]))
            ranks.append(next((i for i, h in enumerate(hits, 1) if citation_matches(h, case)), 0))
        report["retrieval"][name] = dict(retrieval_metrics(ranks), article_at_5=sum(article_hits) / len(cases), ranks=ranks)
        print(name, report["retrieval"][name], flush=True)

    for idx in (0, 4, 9, 10):
        if idx >= len(cases):
            continue
        case = cases[idx]
        result = verify_single_claim(system, case[0])
        best = result.get("best")
        report["end_to_end"].append(dict(
            claim=case[0], verdict=result["verdict"],
            evidence=best and best["full_citation"], source=best and best["source"], page=best and best["page"],
            correct_evidence=bool(best and citation_matches(best, case)),
            confidence=best and best["confidence"], reasons=result.get("reasons", []),
        ))
    missing = verify_single_claim(system, "Điều 99999 Bộ luật Hình sự")
    report["no_evidence"] = missing["verdict"]
    write_json(BASE_DIR / "reports" / "legal_evaluation.json", report)
    print(json.dumps(report["end_to_end"], ensure_ascii=False, indent=2))
    return report


@torch.no_grad()
def audit_nli(system, df, cases, output="nli_oracle.json"):
    cfg = system["cfg"]
    collate = DualTokenizerCollator(
        cfg["fusion_mode"] != "phobert_only",
        cfg["fusion_mode"] != "e5_only",
        cfg["max_len"],
    )
    probes = []
    for i, case in enumerate(cases, 1):
        if not case["targets"]:
            continue
        claims = case.get("parts_to_check", [[case["claim"], case["expected_nli"]]])
        for key, (claim, expected) in zip(case["targets"], claims):
            if key not in df.index:
                probes.append(dict(case=i, target=key, error="missing_target"))
                continue
            row = df.loc[key]
            premise = unicodedata.normalize("NFC", " ".join((row.context + " " + row.content).split()))
            batch = collate([(claim, premise, -100)])
            batch.pop("labels")
            logits = system["model"](**{k: v.to(system["device"]) for k, v in batch.items()})
            probs = logits.softmax(dim=-1)[0]
            pred = int(probs.argmax())
            probes.append(dict(
                case=i, claim=claim, premise=premise, target=key, expected=expected,
                predicted=pred, correct=pred == expected, logits=logits[0].tolist(), probabilities=probs.tolist(),
            ))
    write_json(BASE_DIR / "reports" / output, probes)


def main():
    from verifier import load_system

    parser = argparse.ArgumentParser(description="Đánh giá truy xuất DOCX và mô hình NLI")
    parser.add_argument("--full", action="store_true", help="Đánh giá cả hai tập val/test NLI đầy đủ")
    args = parser.parse_args()
    system = load_system()
    if system is None:
        raise FileNotFoundError(MODELS_DIR / "best_legal_fusion.pth")

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    if system["retriever"] is not None:
        evaluate_corpus(system)

    if args.full or system["retriever"] is None:
        results = {}
        for name in ("best_legal_fusion", "legal_experiment"):
            ckpt_file = MODELS_DIR / f"{name}.pth"
            if name == "legal_experiment":
                if not ckpt_file.exists():
                    continue
                del system
                system = load_system(ckpt_file)
            for split in ("val", "test"):
                data = _load_nli_split(split)
                results[f"{name}_{split}"] = evaluate_classifier(
                    data, system["model"], system["cfg"], system["device"], f"{name}_{split}"
                )
        write_json(BASE_DIR / "reports" / "legal_nli.json", results)


if __name__ == "__main__":
    main()