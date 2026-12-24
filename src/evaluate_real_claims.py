"""
src/evaluate_real_claims.py
---------------------------
Evaluate VietLaw Verifier end-to-end on the curated real-world Vietnamese legal
benchmark (`data/benchmark/real_claims_150.json`).

Usage:
  # Local with weights/data inside this repo:
  python src/evaluate_real_claims.py

  # Pointing to weights/data in another folder (e.g., backup or Colab Drive):
  VIETLAW_MODELS_DIR=/path/to/models VIETLAW_DATA_DIR=/path/to/data \
      python src/evaluate_real_claims.py --no-reranker --output reports/real_claims_eval.json
"""
import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from model import ALPHA_DENSE, EVIDENCE_TOP_K  # noqa: E402
from verifier import BASE_DIR, load_system, verify_single_claim  # noqa: E402

LABEL_NAMES = {
    0: "Sai so với căn cứ",
    1: "Đúng so với căn cứ",
    2: "Chưa đủ căn cứ",
}


def load_benchmark(path: Path) -> List[Dict[str, Any]]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, list) or not data:
        raise ValueError(f"Benchmark file must be a non-empty JSON list: {path}")
    return data


def compute_metrics(records: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Compute Accuracy, Macro-F1, per-class P/R/F1, confusion matrix, and citation hits."""
    if not records:
        return {
            "total": 0,
            "accuracy": 0.0,
            "macro_f1": 0.0,
            "per_class": {},
            "confusion_matrix": [[0, 0, 0], [0, 0, 0], [0, 0, 0]],
            "doc_hit_rate": 0.0,
            "article_hit_rate": 0.0,
            "by_domain": {},
        }

    cm = [[0, 0, 0] for _ in range(3)]
    correct = 0
    doc_checked = 0
    doc_hits = 0
    art_checked = 0
    art_hits = 0
    domain_stats: Dict[str, List[int]] = {}

    for rec in records:
        y_true = int(rec["expected_label"])
        y_pred = int(rec["predicted_label"])
        cm[y_true][y_pred] += 1
        is_ok = int(y_true == y_pred)
        correct += is_ok

        dom = str(rec.get("domain") or "Khác")
        domain_stats.setdefault(dom, [0, 0])
        domain_stats[dom][0] += is_ok
        domain_stats[dom][1] += 1

        if rec.get("expected_doc_number"):
            doc_checked += 1
            if rec.get("doc_hit"):
                doc_hits += 1
        if rec.get("expected_article"):
            art_checked += 1
            if rec.get("article_hit"):
                art_hits += 1

    per_class: Dict[str, Dict[str, Any]] = {}
    f1s: List[float] = []
    for cls_id in (0, 1, 2):
        tp = cm[cls_id][cls_id]
        fp = sum(cm[r][cls_id] for r in (0, 1, 2) if r != cls_id)
        fn = sum(cm[cls_id][c] for c in (0, 1, 2) if c != cls_id)
        support = sum(cm[cls_id])
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec_v = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * prec * rec_v / (prec + rec_v)) if (prec + rec_v) > 0 else 0.0
        f1s.append(f1)
        per_class[str(cls_id)] = {
            "name": LABEL_NAMES[cls_id],
            "precision": round(prec, 4),
            "recall": round(rec_v, 4),
            "f1": round(f1, 4),
            "support": support,
        }

    by_domain = {
        dom: {
            "correct": ok,
            "total": tot,
            "accuracy": round(ok / tot, 4) if tot else 0.0,
        }
        for dom, (ok, tot) in sorted(domain_stats.items())
    }

    total = len(records)
    return {
        "total": total,
        "accuracy": round(correct / total, 4),
        "macro_f1": round(sum(f1s) / 3.0, 4),
        "per_class": per_class,
        "confusion_matrix": cm,
        "doc_hit_rate": round(doc_hits / doc_checked, 4) if doc_checked else None,
        "article_hit_rate": round(art_hits / art_checked, 4) if art_checked else None,
        "by_domain": by_domain,
    }


def _normalize_article(val: Any) -> str:
    s = str(val or "").strip().lower()
    if s.startswith("điều "):
        s = s[5:].strip()
    return s


def run_benchmark(
    benchmark_path: Path,
    output_path: Path,
    top_k: int = EVIDENCE_TOP_K,
    alpha_dense: float = ALPHA_DENSE,
    enable_reranker: bool = True,
    limit: int = 0,
) -> Dict[str, Any]:
    cases = load_benchmark(benchmark_path)
    if limit > 0:
        cases = cases[:limit]

    sys_bundle = load_system(enable_reranker=enable_reranker)
    if sys_bundle is None:
        raise FileNotFoundError(
            "Model checkpoint not found. Set VIETLAW_MODELS_DIR and VIETLAW_DATA_DIR "
            "or place checkpoints under models/ and data/."
        )
    if sys_bundle.get("retriever") is None:
        raise RuntimeError(
            "Hybrid retriever index not loaded. Ensure data/legal/index/ and retrieval.parquet exist."
        )

    records: List[Dict[str, Any]] = []
    for idx, case in enumerate(cases, 1):
        res = verify_single_claim(
            sys_bundle=sys_bundle,
            claim=case["claim"],
            top_k=top_k,
            alpha_dense=alpha_dense,
            as_of=case.get("as_of"),
        )
        best = res.get("best") or {}
        alts = res.get("alternatives") or ([best] if best else [])

        exp_doc = (case.get("doc_number") or "").strip().casefold()
        exp_art = _normalize_article(case.get("article"))

        doc_hit = bool(exp_doc) and any((c.get("doc_number") or "").strip().casefold() == exp_doc for c in alts)
        art_hit = bool(exp_art) and any(
            (not exp_doc or (c.get("doc_number") or "").strip().casefold() == exp_doc)
            and _normalize_article(c.get("article")) == exp_art
            for c in alts
        )

        pred_label = int(res.get("relation", 2))
        records.append({
            "id": case.get("id", f"claim_{idx:03d}"),
            "domain": case.get("domain", "Khác"),
            "claim_type": case.get("claim_type", "general"),
            "claim": case["claim"],
            "expected_label": int(case["label_id"]),
            "predicted_label": pred_label,
            "correct": pred_label == int(case["label_id"]),
            "verdict": res.get("verdict"),
            "confidence": round(float(best.get("confidence", 0.0)), 4) if best else None,
            "expected_doc_number": case.get("doc_number"),
            "expected_article": case.get("article"),
            "predicted_citation": best.get("full_citation"),
            "doc_hit": doc_hit if exp_doc else None,
            "article_hit": art_hit if exp_art else None,
        })
        if idx % 25 == 0 or idx == len(cases):
            print(f"[EVAL] {idx}/{len(cases)} claims processed...", flush=True)

    summary = compute_metrics(records)
    report = {
        "benchmark_file": str(benchmark_path.as_posix()),
        "alpha_dense": alpha_dense,
        "top_k": top_k,
        "reranker_enabled": enable_reranker,
        "temperature": round(float(sys_bundle.get("temperature", 1.0)), 4),
        "label_distribution": dict(sorted(Counter(r["expected_label"] for r in records).items())),
        "summary": summary,
        "details": records,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n================ REAL CLAIMS BENCHMARK SUMMARY ================")
    print(f"Total claims : {summary['total']}")
    print(f"Accuracy     : {summary['accuracy']:.4f}")
    print(f"Macro-F1     : {summary['macro_f1']:.4f}")
    if summary["doc_hit_rate"] is not None:
        print(f"Doc@{top_k}       : {summary['doc_hit_rate']:.4f}")
    if summary["article_hit_rate"] is not None:
        print(f"Article@{top_k}   : {summary['article_hit_rate']:.4f}")
    print(f"Saved report : {output_path}")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate VietLaw Verifier on real-world legal claims.")
    parser.add_argument(
        "--benchmark",
        default=str(BASE_DIR / "data" / "benchmark" / "real_claims_150.json"),
        help="Path to benchmark JSON file.",
    )
    parser.add_argument(
        "--output",
        default=str(BASE_DIR / "reports" / "real_claims_eval.json"),
        help="Path to save evaluation JSON report.",
    )
    parser.add_argument("--top-k", type=int, default=EVIDENCE_TOP_K)
    parser.add_argument("--alpha", type=float, default=ALPHA_DENSE)
    parser.add_argument("--no-reranker", action="store_true")
    parser.add_argument("--limit", type=int, default=0, help="Evaluate only the first N claims (0 = all).")
    args = parser.parse_args()

    run_benchmark(
        benchmark_path=Path(args.benchmark),
        output_path=Path(args.output),
        top_k=args.top_k,
        alpha_dense=args.alpha,
        enable_reranker=not args.no_reranker,
        limit=args.limit,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
