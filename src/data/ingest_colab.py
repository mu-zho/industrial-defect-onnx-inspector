"""Extract Colab GPU bundle, build selective mixed-precision INT8 model, and stage app data."""

from __future__ import annotations

import hashlib
import shutil
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import onnx
from onnxruntime.quantization import (
    CalibrationDataReader,
    CalibrationMethod,
    QuantFormat,
    QuantType,
    quantize_static,
)
from onnxruntime.quantization.shape_inference import quant_pre_process
from PIL import Image, ImageEnhance, ImageFilter

from src.features.preprocess import DEFAULT_IMAGE_SIZE, preprocess_pil_image
from src.inference.engine import DefectONNXInspector
from src.utils.config import PROJECT_ROOT, load_config, load_json_file


class _TrainGoodCalibReader(CalibrationDataReader):
    """Calibration reader built strictly from dedicated train/good images disjoint from test sets."""

    def __init__(self, good_tensors: list[np.ndarray]) -> None:
        self._tensors = good_tensors
        self._pos = 0

    def get_next(self) -> dict[str, np.ndarray] | None:
        if self._pos >= len(self._tensors):
            return None
        batch = {"image": self._tensors[self._pos]}
        self._pos += 1
        return batch

    def rewind(self) -> None:
        self._pos = 0


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_calibration_disjoint_from_test(
    calib_items: list[dict[str, Any]],
    calib_dir: Path,
    test_manifest: list[dict[str, Any]],
    test_samples_dir: Path,
    test_prediction_ids: set[str] | None = None,
) -> None:
    """Fail if any calibration sample ID or image content hash overlaps test or holdout sets."""
    calib_ids = {str(it["sample_id"]) for it in calib_items if it.get("sample_id")}
    manifest_ids = {str(it["sample_id"]) for it in test_manifest if it.get("sample_id")}
    id_overlap = sorted(calib_ids & manifest_ids)
    if id_overlap:
        raise ValueError(
            f"Calibration set overlaps curated test manifest IDs ({len(id_overlap)}): {id_overlap[:5]}"
        )
    if test_prediction_ids:
        pred_overlap = sorted(calib_ids & test_prediction_ids)
        if pred_overlap:
            raise ValueError(
                f"Calibration set overlaps test_predictions IDs ({len(pred_overlap)}): {pred_overlap[:5]}"
            )

    test_hashes = {
        _sha256_file(test_samples_dir / it["image_file"])
        for it in test_manifest
        if (test_samples_dir / it["image_file"]).exists()
    }
    for it in calib_items:
        p = calib_dir / it["image_file"]
        if not p.exists():
            raise FileNotFoundError(f"Calibration image not found: {p}")
        if _sha256_file(p) in test_hashes:
            raise ValueError(f"Calibration image content hash matches test image: {p.name}")


def _build_good_calibration_tensors(
    calib_dir: Path,
    calib_manifest: list[dict[str, Any]],
    image_size: int = DEFAULT_IMAGE_SIZE,
) -> list[np.ndarray]:
    """Build calibration tensors from dedicated train/good samples with zero defect labels."""
    tensors: list[np.ndarray] = []
    good_items = [item for item in calib_manifest if int(item.get("label", 0)) == 0]
    if not good_items:
        raise ValueError("No good (label=0) images found in dedicated train/good calibration manifest.")
    for item in good_items:
        if str(item.get("split", "train/good")) != "train/good":
            raise ValueError(f"Calibration item must originate from train/good, got {item.get('split')!r}")
        img_path = calib_dir / item["image_file"]
        with Image.open(img_path) as raw:
            rgb = raw.convert("RGB")
            tensors.append(preprocess_pil_image(rgb, image_size=image_size))
            tensors.append(
                preprocess_pil_image(
                    ImageEnhance.Contrast(rgb).enhance(1.35),
                    image_size=image_size,
                )
            )
            tensors.append(
                preprocess_pil_image(
                    rgb.filter(ImageFilter.GaussianBlur(radius=1.4)),
                    image_size=image_size,
                )
            )
    return tensors


def ingest_colab_bundle(config: dict[str, Any] | None = None) -> dict[str, Any]:
    """Extract Colab export bundle and produce local sensitivity-guided INT8 artifacts."""
    cfg = config or load_config()
    paths = cfg["paths"]
    bundle_zip = PROJECT_ROOT / paths["colab_bundle_zip"]
    if not bundle_zip.exists():
        raise FileNotFoundError(f"Colab bundle archive not found: {bundle_zip}")

    models_dir = PROJECT_ROOT / paths["local_models_dir"]
    processed_dir = PROJECT_ROOT / "data" / "processed"
    app_data_dir = PROJECT_ROOT / paths["app_data_dir"]
    samples_dir = app_data_dir / "samples"

    models_dir.mkdir(parents=True, exist_ok=True)
    processed_dir.mkdir(parents=True, exist_ok=True)
    samples_dir.mkdir(parents=True, exist_ok=True)

    with zipfile.ZipFile(bundle_zip, "r") as zf:
        for member in zf.infolist():
            if member.is_dir():
                continue
            rel = Path(member.filename)
            if rel.parts[0] == "models":
                target_name = (
                    "student_mnv2_kd_naive_int8.onnx"
                    if rel.name == "student_mnv2_kd_int8.onnx"
                    else rel.name
                )
                dest = models_dir / target_name
            elif rel.parts[0] == "reports":
                dest = processed_dir / rel.name
            elif rel.parts[0] == "samples":
                dest = samples_dir / rel.relative_to("samples")
            else:
                continue
            dest.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(member, "r") as src_f, dest.open("wb") as dst_f:
                shutil.copyfileobj(src_f, dst_f)

    fp32_path = models_dir / "student_mnv2_kd_fp32.onnx"
    prep_path = models_dir / "student_mnv2_kd_prep.onnx"
    a16w8_path = models_dir / "student_mnv2_kd_a16w8.onnx"
    champ_local_path = models_dir / "champion_mixed_int8.onnx"
    champ_app_path = app_data_dir / "champion_mixed_int8.onnx"

    quant_pre_process(str(fp32_path), str(prep_path), skip_symbolic_shape=True)
    model_proto = onnx.load(str(prep_path))

    calib_dir = processed_dir / "calib_train_good"
    calib_manifest_path = calib_dir / "manifest.json"
    if not calib_manifest_path.exists():
        raise ValueError(
            "INT8 static calibration requires a dedicated train/good calibration manifest at "
            f"{calib_manifest_path} disjoint from test_predictions.parquet and app/data/samples/manifest.json."
        )

    calib_manifest = load_json_file(calib_manifest_path)["samples"]
    test_manifest = load_json_file(samples_dir / "manifest.json")["samples"]
    test_pred_ids: set[str] = set()
    test_pred_path = processed_dir / "test_predictions.parquet"
    if test_pred_path.exists():
        import pandas as pd

        test_pred_ids = set(pd.read_parquet(test_pred_path, columns=["sample_id"])["sample_id"].astype(str))

    verify_calibration_disjoint_from_test(
        calib_items=calib_manifest,
        calib_dir=calib_dir,
        test_manifest=test_manifest,
        test_samples_dir=samples_dir,
        test_prediction_ids=test_pred_ids,
    )
    calib_tensors = _build_good_calibration_tensors(
        calib_dir,
        calib_manifest,
        image_size=int(cfg["preprocessing"]["image_size"]),
    )

    quantize_static(
        model_input=str(prep_path),
        model_output=str(a16w8_path),
        calibration_data_reader=_TrainGoodCalibReader(calib_tensors),
        quant_format=QuantFormat.QDQ,
        activation_type=QuantType.QUInt16,
        weight_type=QuantType.QInt8,
        per_channel=True,
        op_types_to_quantize=["Conv"],
        calibrate_method=CalibrationMethod.MinMax,
    )

    # Keep anchor, recon, and 1x1 projection branches in FP32 to protect cosine discrepancy precision;
    # statically quantize the 9 dense FPN + Grad-CAM head Convs to A8W8.
    head_convs = [
        node.name
        for node in model_proto.graph.node
        if node.op_type == "Conv"
        and not node.name.startswith(("/anchor_s", "/recon_s", "/proj"))
    ]
    non_head_nodes = [
        node.name for node in model_proto.graph.node if node.name not in set(head_convs)
    ]

    quantize_static(
        model_input=str(prep_path),
        model_output=str(champ_local_path),
        calibration_data_reader=_TrainGoodCalibReader(calib_tensors),
        quant_format=QuantFormat.QDQ,
        activation_type=QuantType.QUInt8,
        weight_type=QuantType.QInt8,
        per_channel=True,
        op_types_to_quantize=["Conv"],
        nodes_to_exclude=non_head_nodes,
        calibrate_method=CalibrationMethod.MinMax,
    )

    prep_path.unlink(missing_ok=True)
    shutil.copy2(champ_local_path, champ_app_path)

    # Verify ONNX I/O contract and size limit before finishing ingestion.
    DefectONNXInspector(champ_app_path)
    champ_mb = champ_app_path.stat().st_size / (1024 ** 2)
    max_mb = float(cfg["onnx_contract"]["max_champion_mb"])
    if champ_mb > max_mb:
        raise ValueError(f"Champion model ({champ_mb:.2f} MB) exceeds {max_mb:.2f} MB cap.")

    return {
        "models_dir": str(models_dir),
        "processed_dir": str(processed_dir),
        "app_data_dir": str(app_data_dir),
        "head_convs_quantized": len(head_convs),
        "calibration_tensors": len(calib_tensors),
        "champion_size_mb": round(champ_mb, 4),
    }


if __name__ == "__main__":
    summary = ingest_colab_bundle()
    print("Ingested Colab bundle:", summary)
