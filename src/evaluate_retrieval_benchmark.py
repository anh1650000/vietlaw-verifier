"""
src/evaluate_retrieval_benchmark.py
-----------------------------------
Compare 4 retrieval strategies on the grounded legal claims in
`data/benchmark/real_claims_150.json`:
  1. BM25 Lexical Only     (alpha_dense = 0.0)
  2. Dense E5 Only         (alpha_dense = 1.0)
  3. Hybrid RRF            (alpha_dense = ALPHA_DENSE, default 0.25)
  4. Hybrid RRF + Reranker (BAAI/bge-reranker-v2-m3 on Top-RERANK_TOP_K)

Saves metrics to `reports/retrieval_benchmark_150.json`.
"""
import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

from transformers import AutoTokenizer

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from model import (  # noqa: E402
    ALPHA_DENSE,
    E5_MODEL_NAME,
    E5_RETRIEVER_DIR,
    RERANK_TOP_K,
    RRF_K,
    LegalReranker,
    pdf_retriever,
)
from verifier import BASE_DIR  # noqa: E402


def _norm_art(val: Any) -> str:
    s = str(val or "").strip().lower()
    if s.startswith("điều "):
        s = s[5:].strip()
    return s


def _norm_doc(val: Any) -> str:
    return str(val or "").strip().casefold()


def _metrics_from_ranks(doc_ranks: List[int], art_ranks: List[int]) -> Dict[str, float]:
    n = max(len(art_ranks), 1)
    out: Dict[str, float] = {}
    for k in (1, 3, 5, 10):
        out[f"Doc@{k}"] = round(sum(0 < r <= k for r in doc_ranks) / n, 4)
        out[f"Article@{k}"] = round(sum(0 < r <= k for r in art_ranks) / n, 4)
    out["MRR@5"] = round(sum(1.0 / r for r in art_ranks if 0 < r <= 5) / n, 4)
    out["MRR@10"] = round(sum(1.0 / r for r in art_ranks if 0 < r <= 10) / n, 4)
    return out


def _first_rank(hits: List[Dict[str, Any]], exp_doc: str, exp_art: str) -> tuple[int, int]:
    d_rank = next((i for i, h in enumerate(hits, 1) if _norm_doc(h.get("doc_number")) == exp_doc), 0)
    a_rank = next(
        (
            i
            for i, h in enumerate(hits, 1)
            if _norm_doc(h.get("doc_number")) == exp_doc and _norm_art(h.get("article")) == exp_art
        ),
        0,
    )
    return d_rank, a_rank


def main() -> int:
    import torch

    parser = argparse.ArgumentParser(description="Benchmark BM25 vs Dense vs Hybrid vs Hybrid+Reranker")
    parser.add_argument(
        "--benchmark",
        default=str(BASE_DIR / "data" / "benchmark" / "real_claims_150.json"),
    )
    parser.add_argument(
        "--output",
        default=str(BASE_DIR / "reports" / "retrieval_benchmark_150.json"),
    )
    parser.add_argument("--alpha", type=float, default=ALPHA_DENSE)
    parser.add_argument("--rerank-top-k", type=int, default=RERANK_TOP_K)
    parser.add_argument("--no-reranker", action="store_true")
    args = parser.parse_args()

    all_cases = json.loads(Path(args.benchmark).read_text(encoding="utf-8"))
    # Evaluate on claims that have BOTH an expected doc_number AND article
    cases = [c for c in all_cases if c.get("doc_number") and c.get("article")]
    print(f"[RET-BENCH] Evaluating {len(cases)} claims with ground-truth doc_number + article...")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    e5_src = str(E5_RETRIEVER_DIR) if E5_RETRIEVER_DIR.exists() else E5_MODEL_NAME
    tok = AutoTokenizer.from_pretrained(e5_src)

    retriever = pdf_retriever()
    if not retriever.load():
        raise RuntimeError("Retriever index not found. Set VIETLAW_DATA_DIR and VIETLAW_MODELS_DIR.")

    reranker = None
    if not args.no_reranker:
        rr = LegalReranker()
        if rr.load(device):
            reranker = rr
            print(f"[RET-BENCH] Loaded reranker: {rr.model_name} on {device}")
        else:
            print("[RET-BENCH] WARNING: Reranker failed to load; skipping 4th strategy.")

    strategies = [
        ("BM25", 0.0, False),
        ("Dense", 1.0, False),
        ("Hybrid", args.alpha, False),
    ]
    if reranker is not None:
        strategies.append(("Hybrid+Reranker", args.alpha, True))

    results: Dict[str, Any] = {}
    for name, alpha, use_rr in strategies:
        t0 = time.perf_counter()
        doc_ranks: List[int] = []
        art_ranks: List[int] = []
        top_k_fetch = max(10, args.rerank_top_k) if use_rr else 10

        for idx, c in enumerate(cases, 1):
            hits = retriever.search(
                query=c["claim"],
                tokenizer=tok,
                device=device,
                top_k=top_k_fetch,
                alpha_dense=alpha,
                rrf_k=RRF_K,
            )
            if use_rr and reranker is not None:
                hits = reranker.rerank(c["claim"], hits, max_len=256)[:10]
            dr, ar = _first_rank(hits, _norm_doc(c["doc_number"]), _norm_art(c["article"]))
            doc_ranks.append(dr)
            art_ranks.append(ar)
            if idx % 25 == 0 or idx == len(cases):
                print(f"  [{name}] {idx}/{len(cases)}", flush=True)

        elapsed = time.perf_counter() - t0
        m = _metrics_from_ranks(doc_ranks, art_ranks)
        m["avg_latency_ms"] = round((elapsed / max(len(cases), 1)) * 1000.0, 1)
        m["total_seconds"] = round(elapsed, 2)
        results[name] = m
        print(f"  => {name}: {m}", flush=True)

    report = {
        "benchmark_file": Path(args.benchmark).as_posix(),
        "num_queries": len(cases),
        "alpha_dense": args.alpha,
        "rrf_k": RRF_K,
        "rerank_top_k": args.rerank_top_k,
        "reranker_model": reranker.model_name if reranker is not None else None,
        "device": str(device),
        "methods": results,
    }
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[DONE] Saved retrieval benchmark report to {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
