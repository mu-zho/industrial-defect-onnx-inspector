"""FastAPI production serving API for ONNX industrial defect inspection."""

from __future__ import annotations

import base64
import io
from contextlib import asynccontextmanager
from typing import Annotated, Any

from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from PIL import Image, UnidentifiedImageError
from pydantic import BaseModel, Field

from src.features.preprocess import preprocess_image_bytes, render_heatmap_overlay
from src.inference.engine import DefectONNXInspector
from src.utils.config import PROJECT_ROOT, load_config, load_json_file


class TelemetryPayload(BaseModel):
    luminance_mean: float
    luminance_std: float
    contrast_rms: float
    edge_density: float


class InspectResponse(BaseModel):
    filename: str
    defect_logit: float
    defect_prob: float
    decision_zone: str
    peak_anomaly_score: float
    latency_ms: float
    model_name: str
    telemetry: TelemetryPayload
    overlay_png_base64: str | None = None


class BatchInspectResponse(BaseModel):
    count: int
    batch_latency_ms: float
    results: list[InspectResponse]


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    model_name: str
    model_size_mb: float


class ModelInfoResponse(BaseModel):
    model_name: str
    size_mb: float
    input_name: str
    output_names: list[str]
    image_size: int
    default_tau_low: float
    default_tau_high: float
    cpu_model: str = Field(default="CPU")


def _encode_png_base64(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _load_runtime_state() -> dict[str, Any]:
    cfg = load_config()
    metrics_path = PROJECT_ROOT / cfg["paths"]["metrics_summary"]
    model_path = PROJECT_ROOT / cfg["paths"]["app_data_dir"] / "champion_mixed_int8.onnx"

    metrics = load_json_file(metrics_path) if metrics_path.exists() else {}
    thresholds = metrics.get("aoi_cost_triage", {}).get("champion_thresholds", {})
    tau_low = float(thresholds.get("tau_low", 0.01395))
    tau_high = float(thresholds.get("tau_high", 0.02019))

    inspector = DefectONNXInspector(
        model_path=model_path,
        intra_op_num_threads=4,
        image_size=int(cfg["preprocessing"]["image_size"]),
        default_tau_low=tau_low,
        default_tau_high=tau_high,
    )
    return {
        "cfg": cfg,
        "metrics": metrics,
        "inspector": inspector,
        "model_size_mb": round(model_path.stat().st_size / (1024 ** 2), 4),
    }


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.runtime = _load_runtime_state()
    yield


app = FastAPI(
    title="Industrial Defect ONNX Inspector API",
    version="0.1.0",
    description="CPU ONNX Runtime serving service for MVTec AD defect scoring, localization, and 3-zone AOI triage.",
    lifespan=lifespan,
)


def _get_runtime() -> dict[str, Any]:
    if not hasattr(app.state, "runtime"):
        app.state.runtime = _load_runtime_state()
    return app.state.runtime


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    rt = _get_runtime()
    inspector: DefectONNXInspector = rt["inspector"]
    return HealthResponse(
        status="ok",
        model_loaded=True,
        model_name=inspector.model_path.name,
        model_size_mb=rt["model_size_mb"],
    )


@app.get("/model-info", response_model=ModelInfoResponse)
def model_info() -> ModelInfoResponse:
    rt = _get_runtime()
    cfg = rt["cfg"]
    inspector: DefectONNXInspector = rt["inspector"]
    cpu_model = rt["metrics"].get("environment", {}).get("cpu_model", "CPU")
    return ModelInfoResponse(
        model_name=inspector.model_path.name,
        size_mb=rt["model_size_mb"],
        input_name=cfg["onnx_contract"]["input_name"],
        output_names=list(cfg["onnx_contract"]["output_names"]),
        image_size=inspector.image_size,
        default_tau_low=inspector.default_tau_low,
        default_tau_high=inspector.default_tau_high,
        cpu_model=cpu_model,
    )


@app.get("/metrics")
def metrics() -> dict[str, Any]:
    rt = _get_runtime()
    if not rt["metrics"]:
        raise HTTPException(status_code=404, detail="metrics_summary.json not generated yet.")
    return rt["metrics"]


@app.post("/inspect", response_model=InspectResponse)
async def inspect_image(
    file: Annotated[UploadFile, File(...)],
    tau_low: Annotated[float | None, Query(ge=0.0, le=1.0)] = None,
    tau_high: Annotated[float | None, Query(ge=0.0, le=1.0)] = None,
    include_overlay: Annotated[bool, Query()] = False,
) -> InspectResponse:
    rt = _get_runtime()
    inspector: DefectONNXInspector = rt["inspector"]
    low = inspector.default_tau_low if tau_low is None else tau_low
    high = inspector.default_tau_high if tau_high is None else tau_high
    if low > high:
        raise HTTPException(status_code=422, detail="tau_low must be <= tau_high.")

    raw = await file.read()
    try:
        pil_img, _ = preprocess_image_bytes(raw, image_size=inspector.image_size)
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=f"Invalid image payload: {exc}") from exc

    res = inspector.inspect_pil(pil_img, tau_low=low, tau_high=high)
    overlay_b64 = None
    if include_overlay:
        overlay_img = render_heatmap_overlay(pil_img, res["anomaly_map"], alpha=0.45, threshold=0.50)
        overlay_b64 = _encode_png_base64(overlay_img)

    return InspectResponse(
        filename=file.filename or "uploaded_image.png",
        defect_logit=round(res["defect_logit"], 6),
        defect_prob=round(res["defect_prob"], 6),
        decision_zone=res["decision_zone"],
        peak_anomaly_score=round(res["peak_anomaly_score"], 6),
        latency_ms=round(res["latency_ms"], 3),
        model_name=res["model_name"],
        telemetry=TelemetryPayload(**res["telemetry"]),
        overlay_png_base64=overlay_b64,
    )


@app.post("/inspect/batch", response_model=BatchInspectResponse)
async def inspect_batch(
    files: Annotated[list[UploadFile], File(...)],
    tau_low: Annotated[float | None, Query(ge=0.0, le=1.0)] = None,
    tau_high: Annotated[float | None, Query(ge=0.0, le=1.0)] = None,
) -> BatchInspectResponse:
    if not files:
        raise HTTPException(status_code=400, detail="At least one image file is required.")
    if len(files) > 16:
        raise HTTPException(status_code=400, detail="Batch size exceeds maximum limit of 16 images.")

    rt = _get_runtime()
    inspector: DefectONNXInspector = rt["inspector"]
    low = inspector.default_tau_low if tau_low is None else tau_low
    high = inspector.default_tau_high if tau_high is None else tau_high
    if low > high:
        raise HTTPException(status_code=422, detail="tau_low must be <= tau_high.")

    pil_images: list[Image.Image] = []
    filenames: list[str] = []
    for f in files:
        raw = await f.read()
        try:
            pil_img, _ = preprocess_image_bytes(raw, image_size=inspector.image_size)
        except (UnidentifiedImageError, OSError, ValueError) as exc:
            raise HTTPException(
                status_code=400,
                detail=f"Invalid image in batch ({f.filename}): {exc}",
            ) from exc
        pil_images.append(pil_img)
        filenames.append(f.filename or "image.png")

    outputs = inspector.inspect_batch(pil_images, tau_low=low, tau_high=high)
    batch_ms = outputs[0]["batch_latency_ms"] if outputs else 0.0
    items = [
        InspectResponse(
            filename=fname,
            defect_logit=round(res["defect_logit"], 6),
            defect_prob=round(res["defect_prob"], 6),
            decision_zone=res["decision_zone"],
            peak_anomaly_score=round(res["peak_anomaly_score"], 6),
            latency_ms=round(res["latency_ms"], 3),
            model_name=res["model_name"],
            telemetry=TelemetryPayload(**res["telemetry"]),
        )
        for fname, res in zip(filenames, outputs, strict=True)
    ]
    return BatchInspectResponse(
        count=len(items),
        batch_latency_ms=round(float(batch_ms), 3),
        results=items,
    )
