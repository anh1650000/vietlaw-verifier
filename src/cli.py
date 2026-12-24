"""
src/cli.py
----------
Command-line interface for VietLaw Verifier.

Examples:
  python src/cli.py info
  python src/cli.py verify "Khi tham gia giao thông đường bộ, tín hiệu đèn màu đỏ là cấm đi."
  python src/cli.py serve --host 0.0.0.0 --port 8000
"""
import argparse
import json
import sys
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from model import ALPHA_DENSE, EVIDENCE_TOP_K  # noqa: E402
from verifier import BASE_DIR, load_system, verify_single_claim  # noqa: E402


def cmd_info(_args: argparse.Namespace) -> int:
    reports_dir = BASE_DIR / "reports"
    print("VietLaw Verifier v1.0.0")
    print(f"Repository root : {BASE_DIR}")
    for name in ("preprocess_summary.json", "train_history.json", "legal_evaluation.json"):
        p = reports_dir / name
        if p.is_file():
            data = json.loads(p.read_text(encoding="utf-8"))
            if name == "preprocess_summary.json":
                c = data.get("corpus", {})
                print(
                    f"Corpus summary  : {c.get('num_docs', 0)} docs | "
                    f"{c.get('num_articles', 0)} articles | {c.get('num_indexed_chunks', 0)} chunks"
                )
            elif name == "train_history.json":
                print(
                    f"Training best   : Val Macro-F1={data.get('best_val_f1', 0.0):.4f} | "
                    f"Temperature={data.get('temperature', 1.0):.4f}"
                )
            elif name == "legal_evaluation.json":
                ret = data.get("retrieval", {})
                print(f"Eval queries    : {data.get('queries', 0)} (methods: {', '.join(ret.keys())})")
        else:
            print(f"{name}: missing")

    bundle = load_system(enable_reranker=False)
    print(f"Checkpoint      : {'LOADED' if bundle else 'NOT FOUND (models/best_legal_fusion.pth)'}")
    return 0


def cmd_verify(args: argparse.Namespace) -> int:
    bundle = load_system(enable_reranker=not args.no_reranker)
    if bundle is None:
        print(
            "Error: Trained checkpoint not found at models/best_legal_fusion.pth.\n"
            "Run `python src/preprocess_eda.py` and `python src/train.py` first.",
            file=sys.stderr,
        )
        return 1

    res = verify_single_claim(
        sys_bundle=bundle,
        claim=args.claim,
        top_k=args.top_k,
        alpha_dense=args.alpha,
        as_of=args.as_of,
    )
    if args.json:
        print(json.dumps(res, ensure_ascii=False, indent=2, default=str))
        return 0

    print(f"\nClaim   : {res['claim']}")
    print(f"Verdict : {res['verdict']} ({res['behavior']})")
    if res.get("source_document"):
        sd = res["source_document"]
        print(f"Citation: {sd.get('full_citation')}")
        print(f"Source  : {sd.get('file_name')} ({sd.get('link_status')})")
    if res.get("reasons"):
        print(f"Reasons : {' '.join(res['reasons'])}")
    return 0


def cmd_serve(args: argparse.Namespace) -> int:
    import uvicorn

    uvicorn.run("api:app", app_dir=str(SRC_DIR), host=args.host, port=args.port, reload=args.reload)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="vietlaw-verifier", description="VietLaw Verifier CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    p_info = sub.add_parser("info", help="Show corpus stats, training metrics, and checkpoint status.")
    p_info.set_defaults(func=cmd_info)

    p_verify = sub.add_parser("verify", help="Verify a single Vietnamese legal claim.")
    p_verify.add_argument("claim", help="Legal statement to verify.")
    p_verify.add_argument("--as-of", default=None, help="Reference date (YYYY-MM-DD or DD/MM/YYYY).")
    p_verify.add_argument("--top-k", type=int, default=EVIDENCE_TOP_K, help="Number of evidence candidates.")
    p_verify.add_argument("--alpha", type=float, default=ALPHA_DENSE, help="FAISS dense weight (0..1).")
    p_verify.add_argument("--no-reranker", action="store_true", help="Disable Cross-Encoder reranker.")
    p_verify.add_argument("--json", action="store_true", help="Print full JSON response.")
    p_verify.set_defaults(func=cmd_verify)

    p_serve = sub.add_parser("serve", help="Start the FastAPI backend server.")
    p_serve.add_argument("--host", default="127.0.0.1", help="Bind host.")
    p_serve.add_argument("--port", type=int, default=8000, help="Bind port.")
    p_serve.add_argument("--reload", action="store_true", help="Enable auto-reload for development.")
    p_serve.set_defaults(func=cmd_serve)

    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
