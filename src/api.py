"""
src/api.py
----------
FastAPI REST backend for VietLaw Verifier.

Endpoints:
  GET  /api/health        - Service health, model/index status, calibrated temperature.
  GET  /api/metrics       - Training history, retrieval evaluation, and corpus stats JSON.
  POST /api/verify/text   - Verify a Vietnamese legal claim, paragraph, or article.
  POST /api/ocr/extract   - Run Vietnamese OCR & visual cue detection on an uploaded image.
  POST /api/verify/image  - Run OCR + visual cues + legal verification on an uploaded image.
"""
import io
import json
import os
import sys
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image, ImageOps
from pydantic import BaseModel, Field

# Ensure `src/` is importable whether invoked as `uvicorn src.api:app` or `uvicorn api:app`.
SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from model import ALPHA_DENSE, EVIDENCE_TOP_K, analyze_image_cues  # noqa: E402
from verifier import (  # noqa: E402
    BASE_DIR,
    extract_claims_from_text,
    load_ocr_engine,
    load_system,
    verify_single_claim,
)

REPORTS_DIR = BASE_DIR / "reports"
ALLOWED_IMAGE_TYPES = {"image/png", "image/jpeg", "image/jpg", "image/webp"}
MAX_IMAGE_BYTES = 10 * 1024 * 1024  # 10 MB upload cap


class SystemManager:
    """Holds lazily loaded model/retriever/OCR resources with graceful unloaded mode."""

    def __init__(self) -> None:
        self.bundle: Optional[Dict[str, Any]] = None
        self.ocr_engine: Any = None
        self.load_error: Optional[str] = None

    def try_load(self) -> None:
        try:
            self.bundle = load_system()
            self.load_error = None
        except Exception as exc:
            self.bundle = None
            self.load_error = str(exc)

    @property
    def model_loaded(self) -> bool:
        return self.bundle is not None

    @property
    def retriever_loaded(self) -> bool:
        return self.bundle is not None and self.bundle.get("retriever") is not None

    def get_ocr(self):
        if self.ocr_engine is None:
            use_gpu = bool(self.bundle and str(self.bundle["device"]) == "cuda")
            self.ocr_engine = load_ocr_engine(use_gpu=use_gpu)
        return self.ocr_engine

    def health_payload(self) -> Dict[str, Any]:
        kb_count = 0
        if self.retriever_loaded:
            ret = self.bundle["retriever"]
            kb_count = int(ret.index.ntotal) if ret.index is not None else 0

        return {
            "status": "ok",
            "service": "vietlaw-verifier",
            "version": "1.0.0",
            "model_loaded": self.model_loaded,
            "retriever_loaded": self.retriever_loaded,
            "device": str(self.bundle["device"]) if self.bundle else "cpu",
            "kb_count": kb_count,
            "temperature": round(float(self.bundle["temperature"]), 4) if self.bundle else None,
            "best_val_f1": round(float(self.bundle["best_val_f1"]), 4) if self.bundle else None,
            "fusion_mode": self.bundle["cfg"]["fusion_mode"] if self.bundle else None,
            "external_doc_base_url_configured": bool(os.getenv("EXTERNAL_DOC_BASE_URL", "").strip()),
            "load_error": self.load_error,
        }


manager = SystemManager()


@asynccontextmanager
async def lifespan(_app: FastAPI):
    if os.getenv("VIETLAW_SKIP_MODEL_LOAD", "").lower() not in {"1", "true", "yes"}:
        manager.try_load()
    yield


def _parse_cors_origins() -> List[str]:
    raw = os.getenv("CORS_ORIGINS", "http://localhost:5173,http://127.0.0.1:5173,http://localhost:3000")
    return [o.strip() for o in raw.split(",") if o.strip()]


app = FastAPI(
    title="VietLaw Verifier API",
    description=(
        "REST API for multimodal Vietnamese legal fact-checking and NLI verification "
        "powered by Hybrid Retrieval (FAISS + BM25 + RRF), optional BGE Reranker, "
        "Dual-Transformer NLI (E5 + PhoBERT), and Vietnamese OCR."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=_parse_cors_origins(),
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class TextVerifyRequest(BaseModel):
    text: str = Field(..., min_length=3, max_length=8000, description="Claim, paragraph, or article text in Vietnamese.")
    top_k: int = Field(default=EVIDENCE_TOP_K, ge=1, le=10, description="Number of legal evidence chunks to return.")
    alpha_dense: float = Field(
        default=ALPHA_DENSE,
        ge=0.0,
        le=1.0,
        description="Weight for dense E5 FAISS search vs lexical BM25 (0.0 = BM25 only, 1.0 = FAISS only).",
    )
    as_of: Optional[str] = Field(default=None, description="Reference date (YYYY-MM-DD or DD/MM/YYYY).")
    max_claims: int = Field(default=5, ge=1, le=10, description="Maximum claims extracted from long input.")


def _to_json_safe(obj: Any) -> Any:
    """Recursively convert numpy scalars/arrays into JSON-serializable Python types."""
    if isinstance(obj, dict):
        return {str(k): _to_json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_json_safe(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    return obj


def _downsample(values: List[float], max_points: int = 120) -> List[float]:
    if len(values) <= max_points:
        return values
    indices = np.linspace(0, len(values) - 1, max_points, dtype=int)
    return [float(values[i]) for i in indices]


def _read_json_report(filename: str) -> Optional[Dict[str, Any]]:
    path = REPORTS_DIR / filename
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


async def _read_uploaded_image(file: UploadFile) -> Image.Image:
    content_type = (file.content_type or "").lower()
    if content_type and content_type not in ALLOWED_IMAGE_TYPES:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported image format '{content_type}'. Allowed: PNG, JPG, JPEG, WEBP.",
        )
    raw = await file.read()
    if not raw:
        raise HTTPException(status_code=400, detail="Uploaded image file is empty.")
    if len(raw) > MAX_IMAGE_BYTES:
        raise HTTPException(status_code=413, detail="Image exceeds the 10 MB upload limit.")
    try:
        img = Image.open(io.BytesIO(raw))
        return ImageOps.exif_transpose(img).convert("RGB")
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Could not decode image: {exc}")


def _require_loaded_system() -> Dict[str, Any]:
    if not manager.model_loaded:
        raise HTTPException(
            status_code=503,
            detail=(
                "Model checkpoint (models/best_legal_fusion.pth) is not loaded on this server. "
                "Place your trained checkpoint and legal index under models/ and data/legal/, "
                "or use the UI Sample Preview mode to inspect the response layout."
            ),
        )
    return manager.bundle


@app.get("/api/health", tags=["System"])
def health_check() -> Dict[str, Any]:
    """Return service health, loaded model state, calibrated temperature, and index size."""
    return manager.health_payload()


@app.get("/api/metrics", tags=["Analytics"])
def get_metrics() -> Dict[str, Any]:
    """Return sanitized corpus statistics, training curves, and retrieval benchmark metrics."""
    preprocess = _read_json_report("preprocess_summary.json")
    train_history = _read_json_report("train_history.json")
    evaluation = _read_json_report("legal_evaluation.json")

    if train_history and isinstance(train_history.get("history"), dict):
        history = dict(train_history["history"])
        if isinstance(history.get("lr"), list):
            history["lr"] = _downsample(history["lr"], max_points=120)
        train_history = {**train_history, "history": history}

    return {
        "preprocess": preprocess,
        "training": train_history,
        "evaluation": evaluation,
        "external_doc_base_url_configured": bool(os.getenv("EXTERNAL_DOC_BASE_URL", "").strip()),
    }


@app.post("/api/verify/text", tags=["Verification"])
def verify_text(payload: TextVerifyRequest) -> Dict[str, Any]:
    """Extract legal claims from Vietnamese text and verify each against the legal corpus."""
    sys_bundle = _require_loaded_system()
    claims = extract_claims_from_text(payload.text, max_claims=payload.max_claims)
    if not claims:
        raise HTTPException(status_code=400, detail="No valid claim text found in input.")

    results = [
        verify_single_claim(
            sys_bundle=sys_bundle,
            claim=c,
            top_k=payload.top_k,
            alpha_dense=payload.alpha_dense,
            as_of=payload.as_of,
        )
        for c in claims
    ]
    return _to_json_safe({
        "query": payload.text,
        "claim_count": len(results),
        "top_k": payload.top_k,
        "alpha_dense": payload.alpha_dense,
        "as_of": payload.as_of,
        "temperature": sys_bundle.get("temperature", 1.0),
        "results": results,
    })


@app.post("/api/ocr/extract", tags=["OCR"])
async def extract_ocr(file: UploadFile = File(...)) -> Dict[str, Any]:
    """Extract Vietnamese text and visual prohibition cues (e.g., red X sign) from an image."""
    pil_img = await _read_uploaded_image(file)
    _, vis_info = analyze_image_cues(pil_img)

    try:
        ocr_engine = manager.get_ocr()
        ocr_out = ocr_engine.extract(pil_img)
    except ImportError as exc:
        raise HTTPException(status_code=503, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"OCR processing failed: {exc}")

    return _to_json_safe({
        "filename": file.filename,
        "ocr": ocr_out,
        "visual_cues": vis_info,
    })


@app.post("/api/verify/image", tags=["Verification"])
async def verify_image(
    file: UploadFile = File(...),
    extra_caption: str = Form(default=""),
    override_claim: str = Form(default=""),
    top_k: int = Form(default=EVIDENCE_TOP_K, ge=1, le=10),
    alpha_dense: float = Form(default=ALPHA_DENSE, ge=0.0, le=1.0),
    as_of: Optional[str] = Form(default=None),
) -> Dict[str, Any]:
    """Analyze an uploaded legal infographic/photo, extract OCR text, and verify against laws."""
    sys_bundle = _require_loaded_system()
    pil_img = await _read_uploaded_image(file)
    vis_vec, vis_info = analyze_image_cues(pil_img)

    ocr_out: Dict[str, Any] = {
        "raw_text": "",
        "clean_claim": override_claim.strip(),
        "avg_confidence": 0.0,
        "pass_used": "manual_override" if override_claim.strip() else "skipped",
        "num_boxes": 0,
    }
    if not override_claim.strip():
        try:
            ocr_out = manager.get_ocr().extract(pil_img)
        except ImportError as exc:
            raise HTTPException(status_code=503, detail=str(exc))
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"OCR processing failed: {exc}")

    combined = " ".join(p for p in (override_claim.strip() or str(ocr_out.get("clean_claim", "")).strip(), extra_caption.strip()) if p).strip()
    if vis_info.get("has_red_cross_x", 0.0) >= 0.45 and combined:
        combined = f"Hành vi bị cấm (phát hiện dấu X đỏ): {combined}"

    if not combined:
        raise HTTPException(status_code=400, detail="No text detected in image and no caption was provided.")

    result = verify_single_claim(
        sys_bundle=sys_bundle,
        claim=combined,
        pil_img=pil_img,
        visual_cues_vec=vis_vec,
        top_k=top_k,
        alpha_dense=alpha_dense,
        as_of=as_of,
    )
    return _to_json_safe({
        "filename": file.filename,
        "combined_claim": combined,
        "ocr": ocr_out,
        "visual_cues": vis_info,
        "result": result,
    })
