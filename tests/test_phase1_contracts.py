"""Phase 1 contract tests: config, shared preprocessing, ONNX I/O, and Colab notebook."""

from __future__ import annotations

import ast
import io
import json
import sys
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper
from PIL import Image

from src.features.preprocess import (
    DEFAULT_IMAGE_SIZE,
    apply_camera_perturbation,
    compute_decision_zone,
    compute_image_telemetry,
    preprocess_image_bytes,
    preprocess_pil_image,
    render_heatmap_overlay,
)
from src.inference.engine import DefectONNXInspector
from src.utils.config import PROJECT_ROOT, load_config


def _make_synthetic_pil(size: tuple[int, int] = (320, 240)) -> Image.Image:
    rng = np.random.default_rng(42)
    arr = rng.integers(40, 200, size=(size[1], size[0], 3), dtype=np.uint8)
    # Add a sharp bright rectangle so edge_density responds clearly to Gaussian blur.
    arr[40:120, 60:180] = 240
    return Image.fromarray(arr, mode="RGB")


def _build_contract_onnx_graph(out_path: Path) -> Path:
    """Create a tiny valid ONNX model matching the 1-input, 3-output inspection contract."""
    x_info = helper.make_tensor_value_info("image", TensorProto.FLOAT, ["batch", 3, 256, 256])
    logit_info = helper.make_tensor_value_info("defect_logit", TensorProto.FLOAT, ["batch", 1])
    amap_info = helper.make_tensor_value_info("anomaly_map", TensorProto.FLOAT, ["batch", 1, 64, 64])
    cam_info = helper.make_tensor_value_info("grad_cam", TensorProto.FLOAT, ["batch", 1, 16, 16])

    conv_w = helper.make_tensor(
        name="conv_w",
        data_type=TensorProto.FLOAT,
        dims=[1, 3, 4, 4],
        vals=np.full((1, 3, 4, 4), 0.02, dtype=np.float32).flatten().tolist(),
    )
    conv_node = helper.make_node(
        "Conv",
        inputs=["image", "conv_w"],
        outputs=["conv_64"],
        kernel_shape=[4, 4],
        strides=[4, 4],
        pads=[0, 0, 0, 0],
    )
    amap_node = helper.make_node("Sigmoid", inputs=["conv_64"], outputs=["anomaly_map"])
    pool_cam = helper.make_node(
        "AveragePool",
        inputs=["anomaly_map"],
        outputs=["grad_cam"],
        kernel_shape=[4, 4],
        strides=[4, 4],
    )
    pool_logit = helper.make_node(
        "GlobalAveragePool",
        inputs=["conv_64"],
        outputs=["gap_4d"],
    )
    squeeze_axes = helper.make_tensor(
        name="squeeze_axes",
        data_type=TensorProto.INT64,
        dims=[2],
        vals=[2, 3],
    )
    squeeze_node = helper.make_node(
        "Squeeze",
        inputs=["gap_4d", "squeeze_axes"],
        outputs=["defect_logit"],
    )

    graph = helper.make_graph(
        nodes=[conv_node, amap_node, pool_cam, pool_logit, squeeze_node],
        name="contract_test_inspector",
        inputs=[x_info],
        outputs=[logit_info, amap_info, cam_info],
        initializer=[conv_w, squeeze_axes],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=8)
    onnx.checker.check_model(model)
    onnx.save(model, str(out_path))
    return out_path


def test_config_loads_all_15_mvtec_categories() -> None:
    cfg = load_config()
    assert len(cfg["dataset"]["categories"]) == 15
    assert len(cfg["dataset"]["object_categories"]) == 10
    assert len(cfg["dataset"]["texture_categories"]) == 5
    assert cfg["onnx_contract"]["max_champion_mb"] <= 10.0
    assert cfg["aoi_cost_triage"]["cost_false_escape"] > cfg["aoi_cost_triage"]["cost_false_scrap"]
    assert cfg["serving_sla"]["min_speedup_vs_teacher"] >= 3.0


def test_preprocess_pil_and_bytes_deterministic() -> None:
    img = _make_synthetic_pil((320, 240))
    tensor_a = preprocess_pil_image(img, image_size=DEFAULT_IMAGE_SIZE)
    tensor_b = preprocess_pil_image(img, image_size=DEFAULT_IMAGE_SIZE)

    assert tensor_a.shape == (1, 3, 256, 256)
    assert tensor_a.dtype == np.float32
    assert np.array_equal(tensor_a, tensor_b)
    assert np.all(np.isfinite(tensor_a))
    assert float(tensor_a.min()) >= -3.0 and float(tensor_a.max()) <= 3.0

    buf = io.BytesIO()
    img.save(buf, format="PNG")
    resized_pil, tensor_bytes = preprocess_image_bytes(buf.getvalue(), image_size=DEFAULT_IMAGE_SIZE)
    assert resized_pil.size == (256, 256)
    assert np.allclose(tensor_a, tensor_bytes, atol=1e-6)


def test_image_telemetry_responds_monotonically_to_perturbations() -> None:
    img = _make_synthetic_pil((256, 256))
    clean_t = compute_image_telemetry(img)
    bright_t = compute_image_telemetry(apply_camera_perturbation(img, "brightness_shift", 0.75))
    blur_t = compute_image_telemetry(apply_camera_perturbation(img, "gaussian_blur", 0.75))

    for val in clean_t.values():
        assert np.isfinite(val)
    assert bright_t["luminance_mean"] > clean_t["luminance_mean"]
    assert blur_t["edge_density"] < clean_t["edge_density"]


def test_camera_perturbations_all_modes_preserve_rgb_size() -> None:
    img = _make_synthetic_pil((256, 256))
    for mode in ["clean", "brightness_shift", "gaussian_blur", "sensor_noise", "jpeg_compression"]:
        out = apply_camera_perturbation(img, mode=mode, severity=0.5, seed=42)
        assert out.mode == "RGB"
        assert out.size == (256, 256)


def test_render_heatmap_overlay_with_and_without_contour() -> None:
    img = _make_synthetic_pil((256, 256))
    hm = np.zeros((64, 64), dtype=np.float32)
    hm[16:40, 20:44] = 0.85

    plain = render_heatmap_overlay(img, hm, alpha=0.45, threshold=None)
    contoured = render_heatmap_overlay(img, hm, alpha=0.45, threshold=0.60)
    assert plain.mode == "RGB" and plain.size == (256, 256)
    assert contoured.mode == "RGB" and contoured.size == (256, 256)
    assert not np.array_equal(np.asarray(plain), np.asarray(contoured))


def test_decision_zone_boundaries_and_validation() -> None:
    assert compute_decision_zone(0.10, 0.25, 0.75) == "auto_pass"
    assert compute_decision_zone(0.25, 0.25, 0.75) == "human_qa_review"
    assert compute_decision_zone(0.75, 0.25, 0.75) == "auto_reject"

    try:
        compute_decision_zone(0.50, 0.80, 0.40)
        raise AssertionError("Expected ValueError for tau_low > tau_high")
    except ValueError:
        pass


def test_onnx_inspector_runs_without_torch(tmp_path: Path) -> None:
    model_path = _build_contract_onnx_graph(tmp_path / "dummy_inspector.onnx")
    inspector = DefectONNXInspector(model_path, intra_op_num_threads=2)

    img = _make_synthetic_pil((256, 256))
    single = inspector.inspect_pil(img)
    assert 0.0 <= single["defect_prob"] <= 1.0
    assert single["anomaly_map"].shape == (64, 64)
    assert single["grad_cam"].shape == (16, 16)
    assert single["decision_zone"] in {"auto_pass", "human_qa_review", "auto_reject"}
    assert single["latency_ms"] >= 0.0

    batch = inspector.inspect_batch([img, img, img])
    assert len(batch) == 3
    assert "torch" not in sys.modules


def test_colab_notebook_valid_syntax_and_clean_copy() -> None:
    nb_path = PROJECT_ROOT / "notebooks" / "colab_t4_train_distill_export.ipynb"
    raw_text = nb_path.read_text(encoding="utf-8")
    assert "\u2014" not in raw_text, "Forbidden em dash found in Colab notebook."
    assert "# Cell 1:" not in raw_text, "Numbered cell banner found in Colab notebook."

    nb = json.loads(raw_text)
    assert nb["nbformat"] == 4
    assert "micguida1/mvtech_anomaly_detection" in raw_text
    assert "foersben/mvtec-ad" in raw_text

    code_cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
    assert len(code_cells) >= 10
    for cell in code_cells:
        lines = [ln for ln in cell["source"] if not ln.lstrip().startswith(("!", "%"))]
        ast.parse("".join(lines))
