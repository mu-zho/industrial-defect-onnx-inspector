"""ONNX Runtime CPU inference wrapper with strict I/O contract verification."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
from PIL import Image

from src.features.preprocess import (
    DEFAULT_IMAGE_SIZE,
    compute_decision_zone,
    compute_image_telemetry,
    preprocess_pil_image,
)

EXPECTED_INPUT_NAME = "image"
EXPECTED_OUTPUT_NAMES = ["defect_logit", "anomaly_map", "grad_cam"]


def sigmoid(x: np.ndarray | float) -> np.ndarray:
    """Compute numerically stable logistic sigmoid."""
    arr = np.clip(np.asarray(x, dtype=np.float32), -40.0, 40.0)
    return 1.0 / (1.0 + np.exp(-arr))


class DefectONNXInspector:
    """Stateless CPU ONNX Runtime inspector for image defect scoring and localization."""

    def __init__(
        self,
        model_path: str | Path,
        intra_op_num_threads: int = 4,
        inter_op_num_threads: int = 1,
        image_size: int = DEFAULT_IMAGE_SIZE,
        default_tau_low: float = 0.25,
        default_tau_high: float = 0.75,
    ) -> None:
        self.model_path = Path(model_path)
        if not self.model_path.exists():
            raise FileNotFoundError(f"ONNX model artifact not found: {self.model_path}")

        self.image_size = image_size
        self.default_tau_low = default_tau_low
        self.default_tau_high = default_tau_high

        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        opts.intra_op_num_threads = int(intra_op_num_threads)
        opts.inter_op_num_threads = int(inter_op_num_threads)

        self.session = ort.InferenceSession(
            str(self.model_path),
            sess_options=opts,
            providers=["CPUExecutionProvider"],
        )
        self.verify_io_contract()

    def verify_io_contract(self) -> None:
        """Ensure the loaded ONNX graph matches the unified 1-input, 3-output contract."""
        input_names = [inp.name for inp in self.session.get_inputs()]
        output_names = [out.name for out in self.session.get_outputs()]
        if input_names != [EXPECTED_INPUT_NAME]:
            raise ValueError(
                f"Expected ONNX input [{EXPECTED_INPUT_NAME}], found {input_names}"
            )
        if output_names != EXPECTED_OUTPUT_NAMES:
            raise ValueError(
                f"Expected ONNX outputs {EXPECTED_OUTPUT_NAMES}, found {output_names}"
            )

    def predict_tensor(self, batch_tensor: np.ndarray) -> dict[str, Any]:
        """Run forward inference on an NCHW float32 tensor batch."""
        if batch_tensor.ndim != 4 or batch_tensor.shape[1] != 3:
            raise ValueError(f"Expected NCHW tensor with 3 channels, got {batch_tensor.shape}")
        if batch_tensor.dtype != np.float32:
            batch_tensor = batch_tensor.astype(np.float32, copy=False)

        start = time.perf_counter()
        defect_logit, anomaly_map, grad_cam = self.session.run(
            EXPECTED_OUTPUT_NAMES,
            {EXPECTED_INPUT_NAME: batch_tensor},
        )
        latency_ms = (time.perf_counter() - start) * 1000.0
        defect_prob = sigmoid(defect_logit)

        return {
            "defect_logit": np.asarray(defect_logit, dtype=np.float32),
            "defect_prob": np.asarray(defect_prob, dtype=np.float32),
            "anomaly_map": np.asarray(anomaly_map, dtype=np.float32),
            "grad_cam": np.asarray(grad_cam, dtype=np.float32),
            "latency_ms": float(latency_ms),
        }

    def inspect_pil(
        self,
        img: Image.Image,
        tau_low: float | None = None,
        tau_high: float | None = None,
    ) -> dict[str, Any]:
        """Inspect a single PIL image and return score, heatmaps, zone, and telemetry."""
        low = self.default_tau_low if tau_low is None else float(tau_low)
        high = self.default_tau_high if tau_high is None else float(tau_high)

        tensor = preprocess_pil_image(img, image_size=self.image_size)
        raw = self.predict_tensor(tensor)

        logit = float(raw["defect_logit"][0, 0])
        prob = float(raw["defect_prob"][0, 0])
        anomaly_2d = np.clip(raw["anomaly_map"][0, 0], 0.0, 1.0)
        grad_cam_2d = np.clip(raw["grad_cam"][0, 0], 0.0, 1.0)

        return {
            "defect_logit": logit,
            "defect_prob": prob,
            "decision_zone": compute_decision_zone(prob, low, high),
            "anomaly_map": anomaly_2d,
            "grad_cam": grad_cam_2d,
            "peak_anomaly_score": float(anomaly_2d.max()),
            "latency_ms": raw["latency_ms"],
            "model_name": self.model_path.name,
            "telemetry": compute_image_telemetry(img, image_size=self.image_size),
        }

    def inspect_batch(
        self,
        images: list[Image.Image],
        tau_low: float | None = None,
        tau_high: float | None = None,
    ) -> list[dict[str, Any]]:
        """Run single batched ONNX inference across a list of PIL images."""
        if not images:
            return []

        low = self.default_tau_low if tau_low is None else float(tau_low)
        high = self.default_tau_high if tau_high is None else float(tau_high)

        tensors = [preprocess_pil_image(img, image_size=self.image_size) for img in images]
        batch_tensor = np.ascontiguousarray(np.concatenate(tensors, axis=0), dtype=np.float32)
        raw = self.predict_tensor(batch_tensor)
        per_item_latency = raw["latency_ms"] / len(images)

        results: list[dict[str, Any]] = []
        for idx, img in enumerate(images):
            logit = float(raw["defect_logit"][idx, 0])
            prob = float(raw["defect_prob"][idx, 0])
            anomaly_2d = np.clip(raw["anomaly_map"][idx, 0], 0.0, 1.0)
            grad_cam_2d = np.clip(raw["grad_cam"][idx, 0], 0.0, 1.0)
            results.append(
                {
                    "defect_logit": logit,
                    "defect_prob": prob,
                    "decision_zone": compute_decision_zone(prob, low, high),
                    "anomaly_map": anomaly_2d,
                    "grad_cam": grad_cam_2d,
                    "peak_anomaly_score": float(anomaly_2d.max()),
                    "latency_ms": float(per_item_latency),
                    "batch_latency_ms": raw["latency_ms"],
                    "model_name": self.model_path.name,
                    "telemetry": compute_image_telemetry(img, image_size=self.image_size),
                }
            )
        return results
