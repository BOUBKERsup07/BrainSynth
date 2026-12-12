"""BrainSynth — serveur web (landing page + studio de synthèse T1 → T2).

Lancement (depuis la racine du projet) :
    .venv\Scripts\python -m uvicorn app.server:app --reload
puis ouvrir http://127.0.0.1:8000
"""
import json
import tempfile
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from app import inference
from src.data.preprocessing import load_slice

STATIC = Path(__file__).parent / "static"
RESULTS = inference.ROOT / "experiments" / "results" / "summary.json"
MAX_UPLOAD = 300 * 1024 * 1024
ALLOWED = (".nii", ".nii.gz", ".npy", ".png", ".jpg", ".jpeg")


@asynccontextmanager
async def lifespan(_: FastAPI):
    inference.load_models()
    yield


app = FastAPI(title="BrainSynth", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=STATIC), name="static")


@app.get("/", include_in_schema=False)
def landing():
    return FileResponse(STATIC / "index.html")


@app.get("/studio", include_in_schema=False)
def studio():
    return FileResponse(STATIC / "studio.html")


@app.get("/api/status")
def api_status():
    return {"models": inference.status()}


@app.get("/api/results")
def api_results():
    """Résultats agrégés des expériences (produits par src/evaluation/evaluate.py)."""
    return json.loads(RESULTS.read_text(encoding="utf-8")) if RESULTS.exists() else {"available": False}


async def _read_slice(upload: UploadFile, slice_index: int | None):
    name = (upload.filename or "").lower()
    if not name.endswith(ALLOWED):
        raise HTTPException(415, f"Format non supporté : {upload.filename}. Formats acceptés : {', '.join(ALLOWED)}")
    data = await upload.read()
    if len(data) > MAX_UPLOAD:
        raise HTTPException(413, "Fichier trop volumineux (300 Mo max).")
    suffix = ".nii.gz" if name.endswith(".nii.gz") else Path(name).suffix
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / f"upload{suffix}"
        path.write_bytes(data)
        try:
            img, info = load_slice(path, slice_index)
            info["source"] = upload.filename
            return img, info
        except Exception as e:  # fichier corrompu ou illisible
            raise HTTPException(422, f"Impossible de lire {upload.filename} : {e}") from e


@app.post("/api/predict")
async def api_predict(
    t1: UploadFile = File(...),
    t2: UploadFile | None = File(None),
    model: str = Form("pix2pix"),
    slice_index: int | None = Form(None),
):
    models = list(inference.SPECS) if model == "all" else [model]
    if any(m not in inference.SPECS for m in models):
        raise HTTPException(400, f"Modèle inconnu : {model}")
    t1_img, info = await _read_slice(t1, slice_index)
    t2_img = None
    if t2 is not None and t2.filename:
        t2_img, _ = await _read_slice(t2, info.get("slice_index", slice_index))
    result = inference.translate(t1_img, models, t2_img)
    result["info"] = info
    return result
