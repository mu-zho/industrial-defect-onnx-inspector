"""Vision telemetry PSI drift audit, camera stress evaluation, and single-source summary builder."""

from __future__ import annotations

import platform
import sys
from typing import Any

import numpy as np
import onnxruntime as ort
import pandas as pd
from PIL import Image
from scipy.stats import ks_2samp
from sklearn.metrics import roc_auc_score

from src.features.preprocess import (
    apply_camera_perturbation,
    compute_image_telemetry,
    preprocess_pil_image,
)
from src.inference.engine import DefectONNXInspector
from src.utils.config import PROJECT_ROOT, load_config, load_json_file, save_json_atomic

TELEMETRY_FEATURES = ["luminance_mean", "luminance_std", "contrast_rms", "edge_density"]


def compute_psi(reference: np.ndarray, current: np.ndarray, n_bins: int = 10) -> float:
    """Compute Population Stability Index using quantile edges fitted on the reference distribution."""
    ref = np.asarray(reference, dtype=np.float64)
    cur = np.asarray(current, dtype=np.float64)
    quantiles = np.linspace(0.0, 1.0, n_bins + 1)
    edges = np.unique(np.quantile(ref, quantiles))
    if len(edges) < 3:
        return 0.0
    edges[0] = -np.inf
    edges[-1] = np.inf

    ref_counts, _ = np.histogram(ref, bins=edges)
    cur_counts, _ = np.histogram(cur, bins=edges)
    eps = 1e-4
    ref_pct = np.clip(ref_counts / max(len(ref), 1), eps, None)
    cur_pct = np.clip(cur_counts / max(len(cur), 1), eps, None)
    return float(np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct)))


def run_drift_and_build_summary(config: dict[str, Any] | None = None) -> dict[str, Any]:
    """Compute vision PSI, camera perturbation stress curves, and metrics_summary.json."""
    cfg = config or load_config()
    processed_dir = PROJECT_ROOT / "data" / "processed"
    app_data_dir = PROJECT_ROOT / cfg["paths"]["app_data_dir"]
    samples_dir = app_data_dir / "samples"
    seed = int(cfg["project"]["seed"])
    image_size = int(cfg["preprocessing"]["image_size"])
    psi_warn = float(cfg["camera_drift"]["psi_warn_threshold"])
    psi_alert = float(cfg["camera_drift"]["psi_alert_threshold"])

    train_df = pd.read_parquet(processed_dir / "train_good_stats.parquet")
    test_df = pd.read_parquet(processed_dir / "test_predictions.parquet")
    colab_metrics = load_json_file(processed_dir / "colab_training_metrics.json")
    bench_results = load_json_file(processed_dir / "benchmark_results.json")
    triage_results = load_json_file(processed_dir / "triage_results.json")
    audit_results = load_json_file(PROJECT_ROOT / cfg["paths"]["data_quality_audit"])

    # 1. Vision Telemetry PSI & KS Drift: train/good vs test/good vs test/defect
    test_good_df = test_df[test_df["label"] == 0]
    test_defect_df = test_df[test_df["label"] == 1]

    psi_rows: list[dict[str, Any]] = []
    for cohort_name, cohort_df in [("test_good", test_good_df), ("test_defect", test_defect_df)]:
        for feat in TELEMETRY_FEATURES:
            ref_vals = train_df[feat].to_numpy()
            cur_vals = cohort_df[feat].to_numpy()
            psi_val = compute_psi(ref_vals, cur_vals, n_bins=10)
            ks_res = ks_2samp(ref_vals, cur_vals)
            status = "alert" if psi_val >= psi_alert else ("warn" if psi_val >= psi_warn else "stable")
            psi_rows.append(
                {
                    "cohort": cohort_name,
                    "feature": feat,
                    "train_mean": round(float(np.mean(ref_vals)), 5),
                    "current_mean": round(float(np.mean(cur_vals)), 5),
                    "psi": round(psi_val, 5),
                    "ks_stat": round(float(ks_res.statistic), 5),
                    "ks_pvalue": round(float(ks_res.pvalue), 5),
                    "status": status,
                }
            )

    # 2. Live Camera Perturbation Stress Test on 60 curated real holdout images
    manifest = load_json_file(samples_dir / "manifest.json")["samples"]
    clean_pils: list[Image.Image] = []
    labels_60 = np.array([int(item["label"]) for item in manifest], dtype=np.int64)
    for item in manifest:
        with Image.open(samples_dir / item["image_file"]) as opened:
            clean_pils.append(opened.convert("RGB"))

    inspector = DefectONNXInspector(app_data_dir / "champion_mixed_int8.onnx", intra_op_num_threads=4)
    clean_tensors = np.concatenate(
        [preprocess_pil_image(im, image_size=image_size) for im in clean_pils],
        axis=0,
    )
    clean_out = inspector.predict_tensor(clean_tensors)
    clean_probs = clean_out["defect_prob"][:, 0]
    clean_maps = clean_out["anomaly_map"][:, 0]
    clean_auc = float(roc_auc_score(labels_60, clean_probs))
    clean_telem_df = pd.DataFrame([compute_image_telemetry(im, image_size=image_size) for im in clean_pils])

    stress_rows: list[dict[str, Any]] = [
        {
            "mode": "clean",
            "severity": 0.0,
            "auc_60": round(clean_auc, 5),
            "auc_delta": 0.0,
            "mean_prob_shift": 0.0,
            "heatmap_mae_vs_clean": 0.0,
            "max_telemetry_psi": 0.0,
        }
    ]
    for spec in cfg["camera_drift"]["perturbations"]:
        mode = str(spec["mode"])
        for sev in spec["severities"]:
            perturbed = [
                apply_camera_perturbation(im, mode=mode, severity=float(sev), seed=seed + idx)
                for idx, im in enumerate(clean_pils)
            ]
            p_tensors = np.concatenate(
                [preprocess_pil_image(im, image_size=image_size) for im in perturbed],
                axis=0,
            )
            out = inspector.predict_tensor(p_tensors)
            p_probs = out["defect_prob"][:, 0]
            p_maps = out["anomaly_map"][:, 0]
            p_auc = float(roc_auc_score(labels_60, p_probs))
            p_telem = pd.DataFrame([compute_image_telemetry(im, image_size=image_size) for im in perturbed])
            max_psi = max(
                compute_psi(clean_telem_df[col].to_numpy(), p_telem[col].to_numpy(), n_bins=8)
                for col in TELEMETRY_FEATURES
            )
            stress_rows.append(
                {
                    "mode": mode,
                    "severity": float(sev),
                    "auc_60": round(p_auc, 5),
                    "auc_delta": round(p_auc - clean_auc, 5),
                    "mean_prob_shift": round(float(np.mean(np.abs(p_probs - clean_probs))), 5),
                    "heatmap_mae_vs_clean": round(float(np.mean(np.abs(p_maps - clean_maps))), 5),
                    "max_telemetry_psi": round(float(max_psi), 5),
                }
            )

    # 3. Build compact parquet tables for Streamlit Cloud & assemble metrics_summary.json
    bench_map = {row["model_key"]: row for row in bench_results["latency_benchmarks"]}
    parity_map = {row["model_key"]: row for row in bench_results["quantization_audit"]}
    colab_models = colab_metrics["models"]

    ablation_specs = [
        ("teacher_wrn50_fp32", "1. Teacher WRN-50-2 FP32", "teacher_wrn50_fp32", "1725_test"),
        ("student_mnv2_no_kd_fp32", "2. Student MNV2 No-KD FP32", "student_mnv2_no_kd_fp32", "1725_test"),
        ("student_mnv2_kd_fp32", "3. Student MNV2 KD FP32", "student_mnv2_kd_fp32", "1725_test"),
        ("student_mnv2_kd_naive_int8", "4. Naive Full Static INT8", "student_mnv2_kd_int8", "1725_test"),
        ("student_mnv2_kd_a16w8", "5. Root-Cause A16W8 Static QDQ", None, "60_holdout_parity"),
        ("champion_mixed_int8", "6. Champion Mixed-Precision INT8", None, "60_holdout_parity"),
    ]

    ablation_rows: list[dict[str, Any]] = []
    for key, label, colab_key, scope in ablation_specs:
        b = bench_map[key]
        par = parity_map.get(key)
        if colab_key is not None:
            cm = colab_models[colab_key]
            overall_img_auc = round(float(cm["overall_image_auroc"]), 5)
            macro_img_auc = round(float(cm["macro_image_auroc"]), 5)
            overall_pix_auc = round(float(cm["overall_pixel_auroc"]), 5)
            macro_pix_auc = round(float(cm["macro_pixel_auroc"]), 5)
            img_ap = round(float(cm["overall_image_ap"]), 5)
            best_f1 = round(float(cm["best_f1"]), 5)
        else:
            overall_img_auc = None
            macro_img_auc = None
            overall_pix_auc = None
            macro_pix_auc = None
            img_ap = None
            best_f1 = None

        ablation_rows.append(
            {
                "model_key": key,
                "model_label": label,
                "eval_scope": scope,
                "size_mb": b["size_mb"],
                "compression_vs_teacher": b["compression_vs_teacher"],
                "p50_ms": b["p50_ms"],
                "p95_ms": b["p95_ms"],
                "p99_ms": b["p99_ms"],
                "fps": b["fps"],
                "speedup_p95_vs_teacher": b["speedup_p95_vs_teacher"],
                "overall_image_auroc": overall_img_auc,
                "macro_image_auroc": macro_img_auc,
                "overall_pixel_auroc": overall_pix_auc,
                "macro_pixel_auroc": macro_pix_auc,
                "overall_image_ap": img_ap,
                "best_f1": best_f1,
                "auc_60": par["auc_60"] if par else None,
                "spearman_rho_vs_fp32": par["spearman_rho_vs_fp32"] if par else None,
                "prob_mae_vs_fp32": par["prob_mae_vs_fp32"] if par else None,
                "anomaly_map_mae_vs_fp32": par["anomaly_map_mae_vs_fp32"] if par else None,
            }
        )

    # Category-level breakdown comparing Teacher vs Student No-KD vs Student KD FP32
    object_set = set(cfg["dataset"]["object_categories"])
    cat_rows: list[dict[str, Any]] = []
    for cat in cfg["dataset"]["categories"]:
        t_c = colab_models["teacher_wrn50_fp32"]["per_category"][cat]
        b_c = colab_models["student_mnv2_no_kd_fp32"]["per_category"][cat]
        s_c = colab_models["student_mnv2_kd_fp32"]["per_category"][cat]
        n_c = colab_models["student_mnv2_kd_int8"]["per_category"][cat]
        cat_rows.append(
            {
                "category": cat,
                "group": "Object" if cat in object_set else "Texture",
                "n_test": int(s_c["n_test"]),
                "n_defect": int(s_c["n_defect"]),
                "teacher_img_auroc": round(float(t_c["image_auroc"]), 5),
                "no_kd_img_auroc": round(float(b_c["image_auroc"]), 5),
                "kd_fp32_img_auroc": round(float(s_c["image_auroc"]), 5),
                "naive_int8_img_auroc": round(float(n_c["image_auroc"]), 5),
                "teacher_pix_auroc": round(float(t_c["pixel_auroc"]), 5),
                "kd_fp32_pix_auroc": round(float(s_c["pixel_auroc"]), 5),
                "kd_gain_pts": round((float(s_c["image_auroc"]) - float(b_c["image_auroc"])) * 100.0, 2),
            }
        )

    pd.DataFrame(psi_rows).to_parquet(app_data_dir / "vision_psi_audit.parquet", index=False)
    pd.DataFrame(stress_rows).to_parquet(app_data_dir / "camera_stress_audit.parquet", index=False)
    pd.DataFrame(cat_rows).to_parquet(app_data_dir / "category_metrics.parquet", index=False)
    pd.DataFrame(ablation_rows).to_parquet(app_data_dir / "ablation_summary.parquet", index=False)

    # Calculate exact app/data/ bundle footprint after writing all artifacts.
    bundle_files = [p for p in app_data_dir.rglob("*") if p.is_file()]
    total_bundle_bytes = sum(p.stat().st_size for p in bundle_files)
    total_bundle_mb = round(total_bundle_bytes / (1024 ** 2), 4)
    if total_bundle_mb > 10.0:
        raise ValueError(f"Cloud bundle ({total_bundle_mb:.2f} MB) exceeds 10.0 MB limit.")

    test_good_psi_alerts = sum(
        1 for r in psi_rows if r["cohort"] == "test_good" and r["status"] == "alert"
    )
    max_test_good_psi = max(
        (r["psi"] for r in psi_rows if r["cohort"] == "test_good"), default=0.0
    )

    summary = {
        "project": cfg["project"],
        "environment": {
            **bench_results["hardware"],
            "python_version": platform.python_version(),
            "onnxruntime_version": ort.__version__,
            "torch_in_serving_runtime": "torch" in sys.modules,
        },
        "data_quality": audit_results,
        "colab_training": {
            "training_seconds": colab_metrics["training_seconds"],
            "pt_vs_onnx_fp32_max_abs_diff": colab_metrics["quantization"]["pt_vs_onnx_fp32_max_abs_diff"],
        },
        "ablation_models": ablation_rows,
        "per_category": cat_rows,
        "benchmarking": {
            "preprocessing_parity": bench_results["preprocessing_parity"],
            "latency_benchmarks": bench_results["latency_benchmarks"],
            "batch_scaling": bench_results["batch_scaling"],
            "thread_scaling": bench_results["thread_scaling"],
            "quantization_audit": bench_results["quantization_audit"],
        },
        "aoi_cost_triage": triage_results,
        "camera_drift": {
            "psi_warn_threshold": psi_warn,
            "psi_alert_threshold": psi_alert,
            "test_good_psi_alerts": test_good_psi_alerts,
            "max_test_good_psi": round(float(max_test_good_psi), 5),
            "vision_psi_audit": psi_rows,
            "camera_stress_audit": stress_rows,
        },
        "cloud_bundle": {
            "app_data_files": len(bundle_files),
            "total_bundle_mb": total_bundle_mb,
            "champion_onnx_mb": bench_map["champion_mixed_int8"]["size_mb"],
            "curated_samples_count": len(manifest),
        },
    }
    metrics_path = PROJECT_ROOT / cfg["paths"]["metrics_summary"]
    save_json_atomic(summary, metrics_path)
    return summary


if __name__ == "__main__":
    out = run_drift_and_build_summary()
    print(
        f"Drift & summary complete | test/good PSI alerts={out['camera_drift']['test_good_psi_alerts']}/4 "
        f"(max={out['camera_drift']['max_test_good_psi']:.4f}) | "
        f"cloud bundle={out['cloud_bundle']['total_bundle_mb']:.2f} MB"
    )
    for r in out["camera_drift"]["camera_stress_audit"]:
        if r["severity"] in {0.0, 0.75}:
            print(
                f"  Stress {r['mode']:18s} sev={r['severity']:.2f} | AUC60={r['auc_60']:.4f} "
                f"| map_mae={r['heatmap_mae_vs_clean']:.4f} | max_psi={r['max_telemetry_psi']:.4f}"
            )
