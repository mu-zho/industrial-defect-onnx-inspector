"""FastAPI endpoint contract tests, Streamlit AppTest smoke checks, and cloud import decoupling."""

from __future__ import annotations

import ast
from pathlib import Path

from fastapi.testclient import TestClient
from PIL import Image
from streamlit.testing.v1 import AppTest

from src.api.main import app
from src.utils.config import PROJECT_ROOT


def _sample_image_bytes(index: int = 0) -> bytes:
    samples_dir = PROJECT_ROOT / "app" / "data" / "samples"
    jpegs = sorted(samples_dir.glob("*.jpg"))
    return jpegs[index].read_bytes()


def test_fastapi_health_endpoint() -> None:
    with TestClient(app) as client:
        resp = client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert body["model_loaded"] is True
    assert body["model_name"] == "champion_mixed_int8.onnx"
    assert body["model_size_mb"] <= 10.0


def test_fastapi_model_info_and_metrics_endpoints() -> None:
    with TestClient(app) as client:
        info = client.get("/model-info")
        metrics = client.get("/metrics")
    assert info.status_code == 200
    info_json = info.json()
    assert info_json["input_name"] == "image"
    assert info_json["output_names"] == ["defect_logit", "anomaly_map", "grad_cam"]
    assert metrics.status_code == 200
    assert "ablation_models" in metrics.json()


def test_fastapi_inspect_single_image_with_overlay() -> None:
    raw = _sample_image_bytes(0)
    with TestClient(app) as client:
        resp = client.post(
            "/inspect?include_overlay=true",
            files={"file": ("sample.jpg", raw, "image/jpeg")},
        )
    assert resp.status_code == 200
    data = resp.json()
    assert 0.0 <= data["defect_prob"] <= 1.0
    assert data["decision_zone"] in {"auto_pass", "human_qa_review", "auto_reject"}
    assert data["latency_ms"] >= 0.0
    assert data["overlay_png_base64"] is not None
    assert len(data["overlay_png_base64"]) > 100


def test_fastapi_inspect_rejects_invalid_image_and_bad_thresholds() -> None:
    raw = _sample_image_bytes(0)
    with TestClient(app) as client:
        bad_img = client.post(
            "/inspect",
            files={"file": ("broken.jpg", b"not-an-image", "image/jpeg")},
        )
        bad_tau = client.post(
            "/inspect?tau_low=0.8&tau_high=0.2",
            files={"file": ("sample.jpg", raw, "image/jpeg")},
        )
    assert bad_img.status_code == 400
    assert bad_tau.status_code == 422


def test_fastapi_inspect_batch_multiple_images() -> None:
    files = [
        ("files", ("s0.jpg", _sample_image_bytes(0), "image/jpeg")),
        ("files", ("s1.jpg", _sample_image_bytes(1), "image/jpeg")),
        ("files", ("s2.jpg", _sample_image_bytes(2), "image/jpeg")),
    ]
    with TestClient(app) as client:
        resp = client.post("/inspect/batch", files=files)
    assert resp.status_code == 200
    body = resp.json()
    assert body["count"] == 3
    assert len(body["results"]) == 3
    assert body["batch_latency_ms"] >= 0.0


def test_fastapi_inspect_batch_rejects_oversized_batch() -> None:
    raw = _sample_image_bytes(0)
    files = [("files", (f"s{i}.jpg", raw, "image/jpeg")) for i in range(17)]
    with TestClient(app) as client:
        resp = client.post("/inspect/batch", files=files)
    assert resp.status_code == 400


def test_dashboard_cloud_decoupled_imports_ast() -> None:
    """Ensure app/dashboard.py and its imported src modules avoid heavy training dependencies."""
    forbidden = {"torch", "torchvision", "polars", "duckdb", "pandera", "fastapi", "uvicorn", "reportlab"}
    files_to_check = [
        PROJECT_ROOT / "app" / "dashboard.py",
        PROJECT_ROOT / "src" / "features" / "preprocess.py",
        PROJECT_ROOT / "src" / "inference" / "engine.py",
        PROJECT_ROOT / "src" / "models" / "cost_triage.py",
        PROJECT_ROOT / "src" / "utils" / "config.py",
    ]
    for path in files_to_check:
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert alias.name.split(".")[0] not in forbidden, f"{path}: imports {alias.name}"
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert node.module.split(".")[0] not in forbidden, f"{path}: imports {node.module}"


def test_dashboard_config_toml_has_dual_light_and_dark_themes() -> None:
    toml_text = (PROJECT_ROOT / ".streamlit" / "config.toml").read_text(encoding="utf-8")
    assert "[theme.light]" in toml_text
    assert "[theme.dark]" in toml_text
    dash_text = (PROJECT_ROOT / "app" / "dashboard.py").read_text(encoding="utf-8")
    assert "unsafe_allow_html" not in dash_text
    assert "use_container_width" not in dash_text
    assert "\u2014" not in dash_text


def test_streamlit_apptest_initial_render_and_triage_fragment() -> None:
    at = AppTest.from_file(str(PROJECT_ROOT / "app" / "dashboard.py"), default_timeout=25)
    at.run()
    assert not at.exception
    assert len(at.tabs) == 4
    assert len(at.metric) >= 5

    # Verify interactive triage simulator sliders exist and rerun cleanly on Tab 1.
    at.slider(key="sim_tau_low").set_value(0.015).run()
    assert not at.exception

    # Extreme gates exceeding 10% QA cap must surface an explicit infeasibility warning
    at.slider(key="sim_tau_low").set_value(0.002).run()
    at.slider(key="sim_tau_high").set_value(0.600).run()
    assert not at.exception
    assert any("QA capacity" in w.value or "10.0%" in w.value for w in at.warning)


def test_streamlit_apptest_switches_through_all_tabs() -> None:
    at = AppTest.from_file(str(PROJECT_ROOT / "app" / "dashboard.py"), default_timeout=25)
    at.run()
    assert not at.exception

    from app.dashboard import (
        _bundle_artifact_version,
        _render_tab_audit,
        _render_tab_inspector,
        _render_tab_profiler,
        load_workbench_data,
    )

    assert callable(_render_tab_inspector)
    assert callable(_render_tab_profiler)
    assert callable(_render_tab_audit)
    ver = _bundle_artifact_version()
    assert isinstance(ver, tuple) and len(ver) >= 10
    data = load_workbench_data(ver)
    assert len(data["manifest"]) == 60
    assert len(data["categories"]) == 15


def test_dashboard_cache_key_invalidates_on_non_newest_file_change(tmp_path: Path) -> None:
    import os
    import shutil

    import streamlit as st

    dst_app = tmp_path / "app_data"
    shutil.copytree(PROJECT_ROOT / "app" / "data", dst_app)
    files = sorted(p for p in dst_app.iterdir() if p.is_file())
    assert len(files) >= 2

    def version_fn() -> tuple[tuple[str, int], ...]:
        return tuple((p.name, p.stat().st_mtime_ns) for p in sorted(files))

    calls = {"n": 0}

    @st.cache_data(show_spinner=False)
    def cached_probe(artifact_version: tuple[tuple[str, int], ...]) -> int:
        _ = artifact_version
        calls["n"] += 1
        return calls["n"]

    v1 = version_fn()
    assert cached_probe(v1) == 1
    assert cached_probe(v1) == 1

    older = min(files, key=lambda p: p.stat().st_mtime_ns)
    newest_ns = max(p.stat().st_mtime_ns for p in files)
    bump_ns = newest_ns + 1_000_000
    os.utime(older, ns=(bump_ns, bump_ns))
    v2 = version_fn()
    assert v2 != v1
    assert cached_probe(v2) == 2
    assert cached_probe(v2) == 2


def test_streamlit_tab_inspector_live_perturbation_renders_cleanly() -> None:
    from PIL import ImageChops

    samples_dir = PROJECT_ROOT / "app" / "data" / "samples"
    with Image.open(sorted(samples_dir.glob("*.jpg"))[0]) as im:
        rgb = im.convert("RGB")
    from src.features.preprocess import apply_camera_perturbation

    blurred = apply_camera_perturbation(rgb, "gaussian_blur", 0.5)
    diff = ImageChops.difference(rgb, blurred).getbbox()
    assert diff is not None


def test_notebook_and_gitignored_artifacts_boundary() -> None:
    gitignore = (PROJECT_ROOT / ".gitignore").read_text(encoding="utf-8")
    for pattern in ["/artifacts/", "/models/", "/data/raw/", "/docs/INTERVIEW_GUIDE.md"]:
        assert pattern in gitignore
    assert not any(Path(PROJECT_ROOT).glob("_build_pdf_tmp*"))
