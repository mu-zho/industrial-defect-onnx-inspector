"""Local CPU latency, throughput, RAM, batch/thread scaling, and quantization parity profiler."""

from __future__ import annotations

import io
import os
import platform
import subprocess
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import psutil
from PIL import Image
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

from src.features.preprocess import (
    compute_decision_zone,
    compute_image_telemetry,
    preprocess_image_bytes,
    preprocess_pil_image,
)
from src.inference.engine import DefectONNXInspector
from src.utils.config import PROJECT_ROOT, load_config, load_json_file, save_json_atomic


def _detect_cpu_name() -> str:
    """Resolve readable CPU model string on Windows or Linux."""
    if platform.system() == "Windows":
        try:
            out = subprocess.check_output(
                ["powershell", "-NoProfile", "-Command", "(Get-CimInstance Win32_Processor).Name"],
                text=True,
                timeout=5,
            ).strip()
            if out:
                return out.splitlines()[0].strip()
        except Exception:
            pass
    return platform.processor() or platform.machine() or "CPU"


def _benchmark_single_model(
    model_key: str,
    model_label: str,
    model_path: Path,
    probe_batch: np.ndarray,
    warmup_runs: int,
    timed_runs: int,
    threads: int = 4,
) -> dict[str, Any]:
    proc = psutil.Process(os.getpid())
    inspector = DefectONNXInspector(model_path, intra_op_num_threads=threads)
    rss_mb = proc.memory_info().rss / (1024 ** 2)

    single_x = probe_batch[:1]
    for _ in range(warmup_runs):
        inspector.predict_tensor(single_x)

    latencies: list[float] = []
    for _ in range(timed_runs):
        res = inspector.predict_tensor(single_x)
        latencies.append(float(res["latency_ms"]))

    arr = np.array(latencies, dtype=np.float64)
    p50 = float(np.percentile(arr, 50))
    p95 = float(np.percentile(arr, 95))
    p99 = float(np.percentile(arr, 99))
    mean_ms = float(np.mean(arr))

    return {
        "model_key": model_key,
        "model_label": model_label,
        "filename": model_path.name,
        "size_mb": round(model_path.stat().st_size / (1024 ** 2), 4),
        "p50_ms": round(p50, 3),
        "p95_ms": round(p95, 3),
        "p99_ms": round(p99, 3),
        "mean_ms": round(mean_ms, 3),
        "fps": round(1000.0 / max(mean_ms, 1e-6), 2),
        "rss_mb": round(rss_mb, 2),
    }


def _benchmark_batch_scaling(
    model_key: str,
    model_label: str,
    model_path: Path,
    sample_tensors: np.ndarray,
    batch_sizes: list[int],
    threads: int = 4,
) -> list[dict[str, Any]]:
    inspector = DefectONNXInspector(model_path, intra_op_num_threads=threads)
    rows: list[dict[str, Any]] = []
    for bs in batch_sizes:
        repeats = (bs + len(sample_tensors) - 1) // len(sample_tensors)
        tiled = np.ascontiguousarray(np.tile(sample_tensors, (repeats, 1, 1, 1))[:bs], dtype=np.float32)
        for _ in range(5):
            inspector.predict_tensor(tiled)
        times: list[float] = []
        n_runs = 30 if bs <= 4 else 20
        for _ in range(n_runs):
            res = inspector.predict_tensor(tiled)
            times.append(float(res["latency_ms"]))
        arr = np.array(times, dtype=np.float64)
        p50 = float(np.percentile(arr, 50))
        p95 = float(np.percentile(arr, 95))
        mean_ms = float(np.mean(arr))
        rows.append(
            {
                "model_key": model_key,
                "model_label": model_label,
                "batch_size": int(bs),
                "batch_p50_ms": round(p50, 3),
                "batch_p95_ms": round(p95, 3),
                "per_image_p95_ms": round(p95 / bs, 3),
                "throughput_fps": round((1000.0 * bs) / max(mean_ms, 1e-6), 2),
            }
        )
    return rows


def _benchmark_thread_scaling(
    model_path: Path,
    probe_x: np.ndarray,
    thread_counts: list[int],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for n_threads in thread_counts:
        inspector = DefectONNXInspector(model_path, intra_op_num_threads=n_threads)
        for _ in range(10):
            inspector.predict_tensor(probe_x)
        times: list[float] = []
        for _ in range(50):
            t0 = time.perf_counter()
            inspector.predict_tensor(probe_x)
            times.append((time.perf_counter() - t0) * 1000.0)
        arr = np.array(times, dtype=np.float64)
        rows.append(
            {
                "threads": int(n_threads),
                "p50_ms": round(float(np.percentile(arr, 50)), 3),
                "p95_ms": round(float(np.percentile(arr, 95)), 3),
                "fps": round(1000.0 / max(float(np.mean(arr)), 1e-6), 2),
            }
        )
    return rows


def run_benchmarks(config: dict[str, Any] | None = None) -> dict[str, Any]:
    """Execute full CPU latency, scaling, preprocessing, and quantization parity profiling."""
    cfg = config or load_config()
    models_dir = PROJECT_ROOT / cfg["paths"]["local_models_dir"]
    app_data_dir = PROJECT_ROOT / cfg["paths"]["app_data_dir"]
    processed_dir = PROJECT_ROOT / "data" / "processed"
    samples_dir = app_data_dir / "samples"
    image_size = int(cfg["preprocessing"]["image_size"])

    manifest = load_json_file(samples_dir / "manifest.json")["samples"]
    pil_samples: list[Image.Image] = []
    byte_samples: list[bytes] = []
    for item in manifest:
        img_path = samples_dir / item["image_file"]
        raw_bytes = img_path.read_bytes()
        byte_samples.append(raw_bytes)
        with Image.open(io.BytesIO(raw_bytes)) as opened:
            pil_samples.append(opened.convert("RGB"))

    tensors = [preprocess_pil_image(im, image_size=image_size) for im in pil_samples]
    sample_batch = np.ascontiguousarray(np.concatenate(tensors, axis=0), dtype=np.float32)
    labels_60 = np.array([int(item["label"]) for item in manifest], dtype=np.int64)

    # Check offline-vs-online preprocessing parity across PIL and HTTP byte decode paths.
    max_tensor_skew = 0.0
    max_telem_skew = 0.0
    for im, raw_b, t_pil in zip(pil_samples, byte_samples, tensors, strict=True):
        resized_pil, t_bytes = preprocess_image_bytes(raw_b, image_size=image_size)
        max_tensor_skew = max(max_tensor_skew, float(np.max(np.abs(t_pil - t_bytes))))
        tel_a = compute_image_telemetry(im, image_size=image_size)
        tel_b = compute_image_telemetry(resized_pil, image_size=image_size)
        for k in tel_a:
            max_telem_skew = max(max_telem_skew, abs(tel_a[k] - tel_b[k]))

    model_specs = [
        ("teacher_wrn50_fp32", "1. Teacher WRN-50-2 FP32", models_dir / "teacher_wrn50_fp32.onnx", 5, 20),
        ("student_mnv2_no_kd_fp32", "2. Student MNV2 No-KD FP32", models_dir / "student_mnv2_no_kd_fp32.onnx", 15, 80),
        ("student_mnv2_kd_fp32", "3. Student MNV2 KD FP32", models_dir / "student_mnv2_kd_fp32.onnx", 15, 80),
        ("student_mnv2_kd_naive_int8", "4. Naive Full Static INT8", models_dir / "student_mnv2_kd_naive_int8.onnx", 15, 80),
        ("student_mnv2_kd_a16w8", "5. Root-Cause A16W8 Static QDQ", models_dir / "student_mnv2_kd_a16w8.onnx", 15, 80),
        ("champion_mixed_int8", "6. Champion Mixed-Precision INT8", app_data_dir / "champion_mixed_int8.onnx", 15, 80),
    ]

    latency_rows: list[dict[str, Any]] = []
    for key, label, path, warmup, timed in model_specs:
        latency_rows.append(
            _benchmark_single_model(key, label, path, sample_batch, warmup, timed, threads=4)
        )

    teacher_row = latency_rows[0]
    for row in latency_rows:
        row["speedup_p50_vs_teacher"] = round(teacher_row["p50_ms"] / max(row["p50_ms"], 1e-6), 2)
        row["speedup_p95_vs_teacher"] = round(teacher_row["p95_ms"] / max(row["p95_ms"], 1e-6), 2)
        row["compression_vs_teacher"] = round(teacher_row["size_mb"] / max(row["size_mb"], 1e-6), 2)

    batch_rows = _benchmark_batch_scaling(
        "champion_mixed_int8",
        "Champion Mixed-Precision INT8",
        app_data_dir / "champion_mixed_int8.onnx",
        sample_batch,
        cfg["serving_sla"]["batch_sizes"],
        threads=4,
    ) + _benchmark_batch_scaling(
        "student_mnv2_kd_fp32",
        "Student MNV2 KD FP32",
        models_dir / "student_mnv2_kd_fp32.onnx",
        sample_batch,
        cfg["serving_sla"]["batch_sizes"],
        threads=4,
    )

    thread_rows = _benchmark_thread_scaling(
        app_data_dir / "champion_mixed_int8.onnx",
        sample_batch[:1],
        cfg["serving_sla"]["thread_counts"],
    )

    # Quantization parity audit across 60 curated holdout images using real calibrated AOI gates.
    triage_path = PROJECT_ROOT / "data" / "processed" / "triage_results.json"
    if triage_path.exists():
        triage_thresh = load_json_file(triage_path)["champion_thresholds"]
        gate_low = float(triage_thresh["tau_low"])
        gate_high = float(triage_thresh["tau_high"])
    else:
        gate_low, gate_high = 0.01395, 0.02019

    ref_out = DefectONNXInspector(models_dir / "student_mnv2_kd_fp32.onnx").predict_tensor(sample_batch)
    ref_probs = ref_out["defect_prob"][:, 0]
    ref_maps = ref_out["anomaly_map"][:, 0]
    ref_cams = ref_out["grad_cam"][:, 0]
    ref_zones = [compute_decision_zone(float(p), gate_low, gate_high) for p in ref_probs]

    parity_rows: list[dict[str, Any]] = []
    quant_specs = [
        ("student_mnv2_kd_fp32", "Student MNV2 KD FP32 (Ref)", models_dir / "student_mnv2_kd_fp32.onnx"),
        ("student_mnv2_kd_naive_int8", "Naive Full Static INT8 (A8W8)", models_dir / "student_mnv2_kd_naive_int8.onnx"),
        ("student_mnv2_kd_a16w8", "A16W8 Static QDQ (Proof)", models_dir / "student_mnv2_kd_a16w8.onnx"),
        ("champion_mixed_int8", "Champion Mixed-Precision INT8", app_data_dir / "champion_mixed_int8.onnx"),
    ]
    for key, label, path in quant_specs:
        out = DefectONNXInspector(path).predict_tensor(sample_batch)
        probs = out["defect_prob"][:, 0]
        maps = out["anomaly_map"][:, 0]
        cams = out["grad_cam"][:, 0]
        zones = [compute_decision_zone(float(p), gate_low, gate_high) for p in probs]
        zone_agree = sum(a == b for a, b in zip(ref_zones, zones, strict=True)) / len(zones)
        parity_rows.append(
            {
                "model_key": key,
                "model_label": label,
                "size_mb": round(path.stat().st_size / (1024 ** 2), 4),
                "auc_60": round(float(roc_auc_score(labels_60, probs)), 5),
                "spearman_rho_vs_fp32": round(float(spearmanr(ref_probs, probs).statistic), 5),
                "prob_mae_vs_fp32": round(float(np.mean(np.abs(ref_probs - probs))), 5),
                "anomaly_map_mae_vs_fp32": round(float(np.mean(np.abs(ref_maps - maps))), 5),
                "grad_cam_mae_vs_fp32": round(float(np.mean(np.abs(ref_cams - cams))), 5),
                "zone_agreement_pct": round(float(zone_agree * 100.0), 2),
            }
        )

    pd.DataFrame(latency_rows).to_parquet(app_data_dir / "latency_benchmarks.parquet", index=False)
    pd.DataFrame(batch_rows).to_parquet(app_data_dir / "batch_scaling.parquet", index=False)
    pd.DataFrame(thread_rows).to_parquet(app_data_dir / "thread_scaling.parquet", index=False)
    pd.DataFrame(parity_rows).to_parquet(app_data_dir / "quantization_audit.parquet", index=False)

    payload = {
        "hardware": {
            "cpu_model": _detect_cpu_name(),
            "logical_cores": os.cpu_count() or 1,
            "physical_cores": psutil.cpu_count(logical=False) or 1,
            "total_ram_gb": round(psutil.virtual_memory().total / (1024 ** 3), 2),
        },
        "preprocessing_parity": {
            "pil_vs_bytes_max_abs_diff": max_tensor_skew,
            "telemetry_max_abs_diff": max_telem_skew,
        },
        "latency_benchmarks": latency_rows,
        "batch_scaling": batch_rows,
        "thread_scaling": thread_rows,
        "quantization_audit": parity_rows,
    }
    save_json_atomic(payload, processed_dir / "benchmark_results.json")
    return payload


if __name__ == "__main__":
    res = run_benchmarks()
    print("CPU:", res["hardware"]["cpu_model"])
    for row in res["latency_benchmarks"]:
        print(
            f"  {row['model_label']:32s} | {row['size_mb']:6.2f} MB | "
            f"p50={row['p50_ms']:6.2f} ms | p95={row['p95_ms']:6.2f} ms | "
            f"{row['speedup_p95_vs_teacher']:5.2f}x"
        )
    for row in res["quantization_audit"]:
        print(
            f"  [Parity] {row['model_label']:30s} | rho={row['spearman_rho_vs_fp32']:.5f} | "
            f"prob_mae={row['prob_mae_vs_fp32']:.5f} | map_mae={row['anomaly_map_mae_vs_fp32']:.5f} | AUC60={row['auc_60']:.4f}"
        )
