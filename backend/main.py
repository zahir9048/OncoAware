from typing import Annotated, Literal

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
import os

from .inference import (
    InvalidPatch, LOADED, MAX_BATCH, MAX_FILE_BYTES, MODELS, ModelId, ModelUnavailable, Objective,
    Policy, get_model, models_payload, patch_tensor, preferred_device, read_json, review_queue,
)
from .download_model import ROOT

app = FastAPI(title="OncoAware", version="1.0.0", description="Academic patch-classification research API.")
origins = os.getenv("ONCOAWARE_CORS_ORIGINS", "http://localhost:5173,http://127.0.0.1:5173")
MAX_REQUEST_BYTES = MAX_BATCH * (MAX_FILE_BYTES + 4096)


class BodyLimitMiddleware:
    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or scope["method"] != "POST":
            await self.app(scope, receive, send)
            return
        request = Request(scope)
        length = request.headers.get("content-length")
        if length and length.isdecimal() and int(length) > MAX_REQUEST_BYTES:
            await JSONResponse({"detail": "Upload exceeds the request size limit."}, 413)(scope, receive, send)
            return
        received = 0

        async def limited_receive():
            nonlocal received
            message = await receive()
            received += len(message.get("body", b""))
            if received > MAX_REQUEST_BYTES:
                raise HTTPException(413, "Upload exceeds the request size limit.")
            return message

        await self.app(scope, limited_receive, send)


app.add_middleware(BodyLimitMiddleware)
app.add_middleware(CORSMiddleware, allow_origins=[origin.strip() for origin in origins.split(",") if origin.strip()],
                   allow_methods=["GET", "POST"], allow_headers=["Content-Type"])


@app.exception_handler(InvalidPatch)
async def invalid_image(_: Request, exc: InvalidPatch):
    return JSONResponse({"detail": str(exc)}, 422)


@app.exception_handler(ModelUnavailable)
async def model_unavailable(_: Request, exc: ModelUnavailable):
    return JSONResponse({"detail": str(exc)}, 503)


@app.get("/health")
def health():
    return {"status": "ok", "device": LOADED["stain"].device if "stain" in LOADED else preferred_device(),
            "loaded_models": {key: predictor.device for key, predictor in LOADED.copy().items()}}


@app.get("/models")
def models():
    return {"models": models_payload(), "limits": {"max_batch": MAX_BATCH, "max_file_bytes": MAX_FILE_BYTES}}


@app.get("/metrics")
def metrics():
    return read_json(ROOT / "frontend" / "src" / "data" / "research.json")


def load_patch(file: UploadFile):
    try:
        data = file.file.read(MAX_FILE_BYTES + 1)
        return patch_tensor(data)
    except InvalidPatch as exc:
        raise InvalidPatch(f"{file.filename or 'Upload'}: {exc}") from exc


@app.post("/predict")
def predict(file: Annotated[UploadFile, File()], model: Annotated[ModelId, Form()] = "stain",
            objective: Annotated[Objective, Form()] = "sensitivity_focused",
            mc_seed: Annotated[int | None, Form(ge=0, le=2**32 - 1)] = None):
    patch = load_patch(file)
    rows, elapsed = get_model(model).predict([patch], objective, mc_seed)
    return {**rows[0], "inference_ms": elapsed}


@app.post("/predict/batch")
def batch(files: Annotated[list[UploadFile], File()], model: Annotated[ModelId, Form()] = "stain",
          objective: Annotated[Objective, Form()] = "sensitivity_focused",
          budget: Annotated[Literal["0", "5", "10", "20"], Form()] = "0",
          policy: Annotated[Policy, Form()] = "uncertain_normal",
          seed: Annotated[int, Form(ge=0, le=2**32 - 1)] = 42,
          mc_seed: Annotated[int | None, Form(ge=0, le=2**32 - 1)] = None):
    if not 2 <= len(files) <= MAX_BATCH:
        raise HTTPException(422, f"Batch prediction accepts 2–{MAX_BATCH} patches.")
    patches = [load_patch(file) for file in files]
    rows, elapsed = get_model(model).predict(patches, objective, mc_seed)
    for file, row in zip(files, rows, strict=True):
        row["filename"] = file.filename
    return {"predictions": rows, "review": review_queue(rows, int(budget), policy, seed), "inference_ms": elapsed}


@app.post("/predict/compare")
def compare(file: Annotated[UploadFile, File()],
            objective: Annotated[Objective, Form()] = "sensitivity_focused"):
    patch = load_patch(file)
    comparisons = []
    for model_id, spec in MODELS.items():
        card = {"model": model_id, "label": spec.label, "mode": spec.mode}
        try:
            rows, elapsed = get_model(model_id).predict([patch], objective)
        except ModelUnavailable as exc:
            comparisons.append({**card, "prediction": None, "error": str(exc)})
        else:
            comparisons.append({**card, "prediction": {**rows[0], "inference_ms": elapsed}, "error": None})
    return {"objective": objective, "results": comparisons}
