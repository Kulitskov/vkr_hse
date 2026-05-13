from fastapi import APIRouter, File, Form, HTTPException, UploadFile

from app.config import MAX_UPLOAD_BYTES, category_labels
from pipelines.pipeline import Pipeline, PipelineConfig

router = APIRouter()

_pipeline = None

_VALID_MODES = {"light", "base", "default"}


def _get_pipeline():
    global _pipeline
    if _pipeline is None:
        _pipeline = Pipeline(PipelineConfig())
    return _pipeline


@router.get("/api/categories")
def categories():
    return category_labels()


@router.get("/api/health")
def health():
    p = _get_pipeline()
    p._fasttext_cat is not None or setattr(p, "_fasttext_cat", None)
    from pipelines.classifiers import FastTextCategorizer, BERTCategorizer

    ft = FastTextCategorizer()
    bert = BERTCategorizer()
    import torch

    return {
        "modes_available": {
            "light": ft.available,
            "base": bert.available,
        },
        "gpu": torch.cuda.is_available() if hasattr(torch, "cuda") else False,
    }


@router.post("/api/process")
async def process(
    file: UploadFile = File(...),
    mode: str = Form("base"),
    cluster_threshold: float = Form(0.30),
    abstractive: bool = Form(False),
):
    if mode not in _VALID_MODES:
        raise HTTPException(status_code=400, detail=f"Unknown mode {mode!r}; choose one of {sorted(_VALID_MODES)}")

    data = await file.read()
    if not data:
        raise HTTPException(status_code=400, detail="Empty file")
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="File too large")

    cfg = PipelineConfig(
        mode=mode,
        cluster_threshold=cluster_threshold,
        abstractive_headlines=abstractive,
    )
    pipeline = _get_pipeline()
    pipeline.config = cfg
    pipeline.headline_generator.enabled = abstractive

    from pipelines.preprocessing import parse_bytes

    try:
        docs = parse_bytes(data, file.filename or "upload.csv")
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Could not parse file: {exc}") from exc

    result = pipeline.run(docs)
    return result.to_dict()
