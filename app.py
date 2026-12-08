"""FastAPI service for local music genre classification inference."""

from __future__ import annotations

import os
import tempfile
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, Query, UploadFile

from inference import VALID_MODES, GenrePredictor

BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = Path(os.getenv("MODELS_DIR", BASE_DIR / "models"))
ALLOWED_EXTENSIONS = {".mp3", ".wav", ".ogg", ".flac", ".m4a"}

predictor: GenrePredictor | None = None


@asynccontextmanager
async def lifespan(_: FastAPI):
    global predictor
    predictor = GenrePredictor(MODELS_DIR)
    yield
    predictor = None


app = FastAPI(
    title="Music Genre Classification API (MobileNetV2)",
    description=(
        "REST API inferensi mandiri untuk klasifikasi delapan genre musik FMA-Small "
        "berbasis Log-Mel Spectrogram dan Fine-Tuning MobileNetV2."
    ),
    version="1.0.0",
    lifespan=lifespan,
)


@app.get("/")
def root() -> dict:
    return {
        "service": "Music Genre Classification API",
        "docs": "/docs",
        "health": "/health",
        "predict": "/predict",
    }


@app.get("/health")
def health() -> dict:
    if predictor is None:
        raise HTTPException(status_code=503, detail="Model belum dimuat.")
    return {
        "status": "ok",
        "device": str(predictor.device),
        "loaded_models": list(predictor.models.keys()),
        "classes": predictor.classes,
        "available_modes": list(VALID_MODES),
    }


@app.post("/predict")
async def predict(
    file: UploadFile = File(..., description="Berkas audio musik (.mp3, .wav, .ogg, .flac)"),
    mode: str = Query(
        "ensemble",
        description="Mode model: ensemble (default), opt_v2, opt_v2_calibrated, atau opt_v6",
    ),
) -> dict:
    if predictor is None:
        raise HTTPException(status_code=503, detail="Model belum siap.")
    if mode not in VALID_MODES:
        raise HTTPException(
            status_code=400,
            detail=f"Parameter mode '{mode}' tidak valid. Pilihan: {', '.join(VALID_MODES)}",
        )

    filename = file.filename or "audio.mp3"
    suffix = Path(filename).suffix.lower() or ".mp3"
    if suffix not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Format berkas '{suffix}' tidak didukung. Gunakan: {', '.join(sorted(ALLOWED_EXTENSIONS))}",
        )

    payload = await file.read()
    if not payload:
        raise HTTPException(status_code=400, detail="Berkas audio yang diunggah kosong.")

    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp.write(payload)
            tmp_path = Path(tmp.name)

        result = predictor.predict(tmp_path, mode=mode)
        result["filename"] = filename
        return result
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Gagal memproses audio: {exc}") from exc
    finally:
        if tmp_path is not None and tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
