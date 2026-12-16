"""Data validation, quantization parity, AOI cost triage, and drift invariants tests."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.data.validate import TEST_PRED_SCHEMA
from src.inference.engine import DefectONNXInspector
from src.models.cost_triage import simulate_aoi_triage
from src.monitoring.drift_audit import compute_psi
from src.utils.config import PROJECT_ROOT, load_config, load_json_file


def test_data_quality_audit_zero_overlap_and_all_categories() -> None:
    cfg = load_config()
    audit = load_json_file(PROJECT_ROOT / cfg["paths"]["data_quality_audit"])
    assert audit["status"] == "passed"
    assert audit["dataset"]["train_good_images"] == 3629
    assert audit["dataset"]["test_total_images"] == 1725
    assert audit["dataset"]["train_test_overlap"] == 0
    assert audit["null_count_test_predictions"] == 0
    assert audit["null_count_train_good_stats"] == 0
    assert audit["curated_samples"]["total"] == 60
    assert audit["curated_samples"]["good"] == 15
    assert audit["curated_samples"]["defect"] == 45
    assert len(audit["onnx_contracts"]) == 6
    assert all(v["io_contract_verified"] for v in audit["onnx_contracts"].values())

    # Verify tracked curated samples, Pandera schema contract, and Champion ONNX I/O in CI.
    samples_dir = PROJECT_ROOT / cfg["paths"]["app_data_dir"] / "samples"
    manifest = load_json_file(samples_dir / "manifest.json")["samples"]
    assert len(manifest) == 60
    for item in manifest:
        assert (samples_dir / item["image_file"]).exists()
        if item["mask_file"]:
            assert (samples_dir / item["mask_file"]).exists()

    DefectONNXInspector(PROJECT_ROOT / cfg["paths"]["app_data_dir"] / "champion_mixed_int8.onnx")

    probe_df = pd.DataFrame(
        [
            {
                "sample_id": "bottle_good_0000",
                "category": "bottle",
                "defect_type": "good",
                "label": 0,
                "teacher_prob": 0.05,
                "student_no_kd_prob": 0.04,
                "student_kd_fp32_prob": 0.02,
                "student_kd_int8_prob": 0.02,
                "luminance_mean": 0.45,
                "luminance_std": 0.18,
                "contrast_rms": 0.16,
                "edge_density": 0.02,
            }
        ]
    )
    TEST_PRED_SCHEMA.validate(probe_df, lazy=True)


def test_champion_mixed_int8_beats_sla_and_preserves_fp32_parity() -> None:
    cfg = load_config()
    metrics = load_json_file(PROJECT_ROOT / cfg["paths"]["metrics_summary"])
    bench = {r["model_key"]: r for r in metrics["benchmarking"]["latency_benchmarks"]}
    parity = {r["model_key"]: r for r in metrics["benchmarking"]["quantization_audit"]}

    champ_b = bench["champion_mixed_int8"]
    champ_p = parity["champion_mixed_int8"]
    naive_p = parity["student_mnv2_kd_naive_int8"]

    assert champ_b["size_mb"] <= cfg["onnx_contract"]["max_champion_mb"]
    assert champ_b["p95_ms"] <= cfg["serving_sla"]["target_p95_ms"]
    assert champ_b["speedup_p95_vs_teacher"] >= cfg["serving_sla"]["min_speedup_vs_teacher"]
    assert champ_p["spearman_rho_vs_fp32"] >= 0.99
    assert champ_p["prob_mae_vs_fp32"] <= 0.01
    assert champ_p["anomaly_map_mae_vs_fp32"] <= 0.01
    assert champ_p["auc_60"] > naive_p["auc_60"]


def test_kd_student_improves_over_no_kd_baseline() -> None:
    cfg = load_config()
    metrics = load_json_file(PROJECT_ROOT / cfg["paths"]["metrics_summary"])
    abl = {r["model_key"]: r for r in metrics["ablation_models"]}
    kd = abl["student_mnv2_kd_fp32"]
    nokd = abl["student_mnv2_no_kd_fp32"]
    teacher = abl["teacher_wrn50_fp32"]

    assert kd["macro_image_auroc"] > nokd["macro_image_auroc"]
    assert kd["overall_pixel_auroc"] > nokd["overall_pixel_auroc"]
    assert kd["overall_pixel_auroc"] > teacher["overall_pixel_auroc"]


def test_preprocessing_parity_zero_skew() -> None:
    cfg = load_config()
    metrics = load_json_file(PROJECT_ROOT / cfg["paths"]["metrics_summary"])
    prep = metrics["benchmarking"]["preprocessing_parity"]
    assert prep["pil_vs_bytes_max_abs_diff"] < 1e-6
    assert prep["telemetry_max_abs_diff"] < 1e-6


def test_aoi_3zone_triage_beats_fixed_threshold_and_respects_slas() -> None:
    cfg = load_config()
    metrics = load_json_file(PROJECT_ROOT / cfg["paths"]["metrics_summary"])
    policies = {p["policy_key"]: p for p in metrics["aoi_cost_triage"]["policies"]}
    fixed = policies["fixed_050"]
    opt2 = policies["optimal_2zone"]
    champ = policies["champion_3zone"]

    assert champ["batch_cost_usd"] < fixed["batch_cost_usd"]
    assert champ["batch_cost_usd"] < opt2["batch_cost_usd"]
    assert champ["defect_capture_rate"] > fixed["defect_capture_rate"]
    assert champ["qa_review_rate"] <= cfg["aoi_cost_triage"]["max_qa_review_rate"]
    assert champ["false_scrap_rate"] <= cfg["aoi_cost_triage"]["max_false_scrap_rate"]
    assert metrics["aoi_cost_triage"]["score_model_id"] == "student_mnv2_kd_fp32"
    assert champ["false_escapes"] == 343
    assert champ["false_scraps"] == 30
    assert champ["qa_reviews"] == 104

    champ_par = next(
        r for r in metrics["benchmarking"]["quantization_audit"] if r["model_key"] == "champion_mixed_int8"
    )
    assert champ_par["zone_agreement_pct"] == 98.33


def test_calibration_disjoint_guard_rejects_test_overlap(tmp_path: Path) -> None:
    import pytest

    from src.data.ingest_colab import verify_calibration_disjoint_from_test

    samples_dir = PROJECT_ROOT / "app" / "data" / "samples"
    test_manifest = load_json_file(samples_dir / "manifest.json")["samples"]
    good_item = next(it for it in test_manifest if int(it["label"]) == 0)

    with pytest.raises(ValueError, match="overlaps"):
        verify_calibration_disjoint_from_test(
            calib_items=[good_item],
            calib_dir=samples_dir,
            test_manifest=test_manifest,
            test_samples_dir=samples_dir,
            test_prediction_ids={good_item["sample_id"]},
        )

    # Also fail on identical image content hash even with a renamed sample_id
    clone_img = tmp_path / "renamed_good.jpg"
    clone_img.write_bytes((samples_dir / good_item["image_file"]).read_bytes())
    with pytest.raises(ValueError, match="content hash"):
        verify_calibration_disjoint_from_test(
            calib_items=[{"sample_id": "train_good_new_0001", "image_file": "renamed_good.jpg", "label": 0}],
            calib_dir=tmp_path,
            test_manifest=test_manifest,
            test_samples_dir=samples_dir,
            test_prediction_ids=set(),
        )


def test_simulate_aoi_triage_exact_scaling_invariants() -> None:
    hold_df = pd.read_parquet(PROJECT_ROOT / "app" / "data" / "holdout_scores.parquet")
    res = simulate_aoi_triage(
        probs=hold_df["defect_prob"].to_numpy(),
        labels=hold_df["label"].to_numpy(),
        tau_low=0.01395,
        tau_high=0.02019,
        cost_escape=120.0,
        cost_scrap=8.0,
        cost_qa=2.5,
        line_volume=10000,
    )
    assert res["n_samples"] == len(hold_df)
    assert res["batch_cost_usd"] > 0.0
    assert 0.0 <= res["qa_review_rate"] <= 0.10


def test_psi_identity_and_shift_detection() -> None:
    cfg = load_config()
    metrics = load_json_file(PROJECT_ROOT / cfg["paths"]["metrics_summary"])
    stress = {
        (r["mode"], r["severity"]): r for r in metrics["camera_drift"]["camera_stress_audit"]
    }
    clean = stress[("clean", 0.0)]
    noisy = stress[("sensor_noise", 0.75)]
    assert noisy["max_telemetry_psi"] > 1.0
    assert noisy["auc_60"] < clean["auc_60"]

    hold_df = pd.read_parquet(PROJECT_ROOT / "app" / "data" / "holdout_scores.parquet")
    vals = hold_df["defect_prob"].to_numpy()
    self_psi = compute_psi(vals, vals)
    shifted_psi = compute_psi(vals, vals + 0.35)
    assert self_psi < 1e-6
    assert shifted_psi > 0.25


def test_cloud_bundle_under_10_mb_and_all_figures_exist() -> None:
    cfg = load_config()
    metrics = load_json_file(PROJECT_ROOT / cfg["paths"]["metrics_summary"])
    assert metrics["cloud_bundle"]["total_bundle_mb"] <= 10.0

    expected_figs = [
        "ablation_quality_pareto.png",
        "aoi_cost_triage_savings.png",
        "mvtec_category_auroc_profile.png",
        "quantization_sensitivity_audit.png",
        "edge_cpu_latency_scaling.png",
        "camera_drift_and_gradcam_grid.png",
    ]
    for fname in expected_figs:
        fpath = PROJECT_ROOT / "reports" / "figures" / fname
        assert fpath.exists(), f"Missing figure: {fpath}"
        assert fpath.stat().st_size > 20_000


def test_metrics_summary_has_all_15_categories() -> None:
    cfg = load_config()
    metrics = load_json_file(PROJECT_ROOT / cfg["paths"]["metrics_summary"])
    cats = [c["category"] for c in metrics["per_category"]]
    assert sorted(cats) == sorted(cfg["dataset"]["categories"])
    assert len(metrics["benchmarking"]["batch_scaling"]) == 8
    assert len(metrics["benchmarking"]["thread_scaling"]) == 3


def test_pdf_case_study_exists_and_has_9_pages() -> None:
    from pypdf import PdfReader

    pdf_path = PROJECT_ROOT / "docs" / "Industrial_Defect_ONNX_Inspector_Case_Study.pdf"
    assert pdf_path.exists()
    reader = PdfReader(str(pdf_path))
    assert len(reader.pages) == 9
    full_text = "\n".join(page.extract_text() or "" for page in reader.pages)
    assert "\u2014" not in full_text
    assert "6.68x" in full_text
    assert "82.58%" in full_text
    assert "3.49" in full_text


def test_readme_single_source_of_truth_parity() -> None:
    readme = (PROJECT_ROOT / "README.md").read_text(encoding="utf-8")
    assert "82.58%" in readme
    assert "87.35%" in readme
    assert "17.73 ms" in readme
    assert "0.99983" in readme
    assert "$344,868" in readme
    assert "4.48 MB" in readme
    assert "MVTec" in readme and "CC BY-NC-SA 4.0" in readme


def test_repo_hygiene_no_torch_reportlab_or_forbidden_tokens() -> None:
    pyproject = (PROJECT_ROOT / "pyproject.toml").read_text(encoding="utf-8").lower()
    reqs = (PROJECT_ROOT / "requirements.txt").read_text(encoding="utf-8").lower()
    assert "torch" not in pyproject and "reportlab" not in pyproject
    assert "torch" not in reqs and "reportlab" not in reqs
    assert not (PROJECT_ROOT.parent / ".git").exists()

    readme = (PROJECT_ROOT / "README.md").read_text(encoding="utf-8")
    assert "\u2014" not in readme
    for banned in ["revolutionary", "cutting edge", "seamless", "game-changer", "next-generation"]:
        assert banned not in readme.lower()
