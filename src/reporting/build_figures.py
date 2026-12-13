"""Generate 240-DPI GitHub Light Matplotlib figures from verified metrics and live ONNX outputs."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import FuncFormatter
from PIL import Image

from src.features.preprocess import render_heatmap_overlay
from src.inference.engine import DefectONNXInspector
from src.utils.config import PROJECT_ROOT, load_config, load_json_file

C_BLUE = "#0969DA"
C_GREEN = "#1A7F37"
C_RED = "#CF222E"
C_ORANGE = "#D97706"
C_MUTED = "#57606A"
C_TEXT = "#1F2328"
C_BORDER = "#D0D7DE"
C_BG = "#FFFFFF"


def _apply_github_light_style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": C_BG,
            "axes.facecolor": C_BG,
            "axes.edgecolor": C_BORDER,
            "axes.labelcolor": C_TEXT,
            "axes.titlesize": 12.0,
            "axes.titleweight": "bold",
            "axes.labelsize": 10.5,
            "xtick.color": C_MUTED,
            "ytick.color": C_MUTED,
            "xtick.labelsize": 9.5,
            "ytick.labelsize": 9.5,
            "text.color": C_TEXT,
            "font.family": "DejaVu Sans",
            "grid.color": "#EAECEF",
            "grid.linewidth": 0.8,
        }
    )


def _pct_fmt(x: float, _pos: int) -> str:
    return f"{x:.0f}%"


def _ms_fmt(x: float, _pos: int) -> str:
    return f"{x:.0f} ms"


def _dollar_k_fmt(x: float, _pos: int) -> str:
    return f"${x:.0f}k"


def _fps_fmt(x: float, _pos: int) -> str:
    return f"{x:.0f}"


def _build_pareto_figure(metrics: dict[str, Any], out_path: Path) -> None:
    abl = metrics["ablation_models"]
    fig, ax = plt.subplots(figsize=(7.2, 4.8), dpi=240)

    # Plot 4 full-test evaluated models + annotate Champion Mixed INT8 60-sample parity projection
    full_models = [m for m in abl if m["macro_image_auroc"] is not None]
    offsets = {
        "teacher_wrn50_fp32": (-10, 14, "right"),
        "student_mnv2_no_kd_fp32": (16, -34, "left"),
        "student_mnv2_kd_fp32": (18, -6, "left"),
        "student_mnv2_kd_naive_int8": (12, 8, "left"),
    }
    colors = {
        "teacher_wrn50_fp32": C_MUTED,
        "student_mnv2_no_kd_fp32": C_ORANGE,
        "student_mnv2_kd_fp32": C_BLUE,
        "student_mnv2_kd_naive_int8": C_RED,
    }
    short_names = {
        "teacher_wrn50_fp32": "Teacher WRN-50-2 FP32\n(109.1 MB)",
        "student_mnv2_no_kd_fp32": "Student No-KD FP32\n(3.82 MB)",
        "student_mnv2_kd_fp32": "Student KD FP32\n(3.82 MB)",
        "student_mnv2_kd_naive_int8": "Naive Full INT8\n(1.38 MB, collapsed)",
    }

    for m in full_models:
        k = m["model_key"]
        x = float(m["p95_ms"])
        y = float(m["macro_image_auroc"]) * 100.0
        sz = max(70.0, min(420.0, float(m["size_mb"]) * 3.5))
        ax.scatter(x, y, s=sz, color=colors[k], alpha=0.88, edgecolors=C_TEXT, linewidth=0.8, zorder=4)
        dx, dy, ha = offsets[k]
        ax.annotate(
            f"{short_names[k]}\n{y:.2f}% @ {x:.1f} ms",
            xy=(x, y),
            xytext=(dx, dy),
            textcoords="offset points",
            ha=ha,
            fontsize=8.5,
            color=C_TEXT,
        )

    champ = next(m for m in abl if m["model_key"] == "champion_mixed_int8")
    kd_fp32 = next(m for m in abl if m["model_key"] == "student_mnv2_kd_fp32")
    # Mark Champion Mixed-Precision INT8 operating point (rho=0.99983 parity to KD FP32)
    cx = float(champ["p95_ms"])
    cy = float(kd_fp32["macro_image_auroc"]) * 100.0
    ax.scatter(cx, cy, s=180, marker="*", color=C_GREEN, edgecolors=C_TEXT, linewidth=0.9, zorder=5)
    ax.annotate(
        f"Champion Mixed INT8 (3.49 MB)\nrho=0.9998 @ {cx:.1f} ms p95",
        xy=(cx, cy),
        xytext=(32, 42),
        textcoords="offset points",
        ha="left",
        fontsize=8.5,
        fontweight="bold",
        color=C_GREEN,
        arrowprops={"arrowstyle": "->", "color": C_GREEN, "lw": 1.0},
    )

    ax.axvline(25.0, color=C_GREEN, linestyle="--", linewidth=1.1, alpha=0.75)
    ax.text(26.5, 58.0, "25 ms SLA", color=C_GREEN, fontsize=8.5, fontweight="bold")
    ax.set_xlim(0.0, 134.0)
    ax.set_ylim(55.0, 95.0)
    ax.xaxis.set_major_formatter(FuncFormatter(_ms_fmt))
    ax.yaxis.set_major_formatter(FuncFormatter(_pct_fmt))
    ax.grid(True, alpha=0.6)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_xlabel("Intel i5-9300H CPU p95 Latency (ms)")
    ax.set_ylabel("Macro Image AUROC (%)")
    ax.set_title("Quality vs CPU p95 Latency Pareto Frontier")
    fig.tight_layout()
    fig.savefig(out_path, dpi=240)
    plt.close(fig)


def _build_triage_figure(metrics: dict[str, Any], out_path: Path) -> None:
    policies = metrics["aoi_cost_triage"]["policies"]
    labels = ["Ship All\n(No Inspect)", "Fixed\n(p >= 0.50)", "Optimal\n2-Zone", "Champion\n3-Zone AOI"]
    costs_k = [p["batch_cost_usd"] / 1000.0 for p in policies]
    capture_pct = [p["defect_capture_rate"] * 100.0 for p in policies]
    bar_colors = [C_MUTED, C_RED, C_BLUE, C_GREEN]

    fig, ax1 = plt.subplots(figsize=(7.2, 4.8), dpi=240)
    x = np.arange(len(labels))
    bars = ax1.bar(x, costs_k, width=0.52, color=bar_colors, edgecolor=C_TEXT, linewidth=0.7, alpha=0.90)
    ax1.set_ylim(0, max(costs_k) * 1.18)
    ax1.yaxis.set_major_formatter(FuncFormatter(_dollar_k_fmt))
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels)
    ax1.set_ylabel("Holdout Cost per 10,000 Parts ($k)")
    ax1.grid(True, axis="y", alpha=0.6)
    ax1.spines["top"].set_visible(False)

    for bar, cost_val in zip(bars, costs_k, strict=True):
        ax1.text(
            bar.get_x() + bar.get_width() / 2.0,
            cost_val + 16.0,
            f"${cost_val:.1f}k",
            ha="center",
            va="bottom",
            fontsize=9.0,
            fontweight="bold",
            color=C_TEXT,
        )

    ax2 = ax1.twinx()
    ax2.plot(x, capture_pct, color=C_TEXT, marker="o", linewidth=2.0, markersize=6, label="Defect Capture (%)")
    ax2.set_ylim(0, 100)
    ax2.yaxis.set_major_formatter(FuncFormatter(_pct_fmt))
    ax2.set_ylabel("Defect Capture Rate (%)")
    ax2.spines["top"].set_visible(False)

    for xi, cap_val in zip(x, capture_pct, strict=True):
        ax2.annotate(
            f"{cap_val:.1f}%",
            xy=(xi, cap_val),
            xytext=(0, 8),
            textcoords="offset points",
            ha="center",
            fontsize=8.5,
            color=C_TEXT,
        )

    ax1.set_title("Holdout AOI Inspection Cost vs Defect Capture (n=1,208)")
    fig.tight_layout()
    fig.savefig(out_path, dpi=240)
    plt.close(fig)


def _build_category_profile_figure(metrics: dict[str, Any], out_path: Path) -> None:
    cat_df = pd.DataFrame(metrics["per_category"]).sort_values("kd_fp32_img_auroc", ascending=True)
    cats = cat_df["category"].tolist()
    y = np.arange(len(cats))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 5.0), dpi=240)

    h = 0.26
    ax1.barh(y + h, cat_df["teacher_img_auroc"] * 100.0, height=h, color=C_MUTED, label="Teacher WRN-50-2")
    ax1.barh(y, cat_df["no_kd_img_auroc"] * 100.0, height=h, color=C_ORANGE, label="Student No-KD")
    ax1.barh(y - h, cat_df["kd_fp32_img_auroc"] * 100.0, height=h, color=C_BLUE, label="Student KD")
    ax1.set_yticks(y)
    ax1.set_yticklabels(cats)
    ax1.set_xlim(40.0, 104.0)
    ax1.xaxis.set_major_formatter(FuncFormatter(_pct_fmt))
    ax1.set_xlabel("Image AUROC (%)")
    ax1.set_title("Per-Category Image AUROC Across 15 MVTec AD Lines", pad=26)
    ax1.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=3, frameon=False, fontsize=8.2)
    ax1.grid(True, axis="x", alpha=0.6)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # Panel B: Pixel AUROC & KD Image Gain across Categories
    gain_colors = [C_GREEN if g >= 0 else C_RED for g in cat_df["kd_gain_pts"]]
    ax2.barh(y - 0.16, cat_df["kd_fp32_pix_auroc"] * 100.0, height=0.32, color=C_GREEN, alpha=0.85, label="KD Student Pixel AUROC")
    ax2.barh(y + 0.16, cat_df["teacher_pix_auroc"] * 100.0, height=0.32, color=C_MUTED, alpha=0.75, label="Teacher Pixel AUROC")
    ax2.set_yticks(y)
    ax2.set_yticklabels(cats)
    ax2.set_xlim(45.0, 108.0)
    ax2.xaxis.set_major_formatter(FuncFormatter(_pct_fmt))
    ax2.set_xlabel("Pixel AUROC (%)")
    ax2.set_title("Pixel Localization AUROC & Distillation Gain (+pts)", pad=26)
    ax2.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2, frameon=False, fontsize=8.2)
    ax2.grid(True, axis="x", alpha=0.6)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    for yi, pix_v, g, gc in zip(y, cat_df["kd_fp32_pix_auroc"] * 100.0, cat_df["kd_gain_pts"], gain_colors, strict=True):
        ax2.text(pix_v + 0.8, yi - 0.16, f"{g:+.1f}p", va="center", fontsize=7.8, color=gc, fontweight="bold")

    fig.tight_layout(w_pad=2.4)
    fig.savefig(out_path, dpi=240)
    plt.close(fig)


def _build_quantization_figure(metrics: dict[str, Any], out_path: Path) -> None:
    q_rows = metrics["benchmarking"]["quantization_audit"]
    short = ["FP32\nReference", "Naive Full\nINT8 (A8W8)", "A16W8\nQDQ Proof", "Champion\nMixed INT8"]
    auc_pct = [r["auc_60"] * 100.0 for r in q_rows]
    rho_pct = [r["spearman_rho_vs_fp32"] * 100.0 for r in q_rows]
    prob_mae = [r["prob_mae_vs_fp32"] for r in q_rows]
    map_mae = [r["anomaly_map_mae_vs_fp32"] for r in q_rows]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 5.0), dpi=240)
    x = np.arange(len(short))
    w = 0.34

    b1 = ax1.bar(x - w / 2, auc_pct, width=w, color=C_BLUE, label="60-Sample AUROC (%)")
    b2 = ax1.bar(x + w / 2, rho_pct, width=w, color=C_GREEN, label="Spearman Parity x100")
    ax1.axhline(0.0, color=C_TEXT, linewidth=0.8)
    ax1.set_xticks(x)
    ax1.set_xticklabels(short)
    ax1.set_ylim(-14.0, 122.0)
    ax1.yaxis.set_major_formatter(FuncFormatter(_pct_fmt))
    ax1.set_ylabel("Score / Rank Correlation (%)")
    ax1.set_title("Naive A8W8 Collapse vs Mixed-Precision Recovery")
    ax1.legend(loc="upper center", ncol=2, frameon=True, fontsize=8.5)
    ax1.grid(True, axis="y", alpha=0.6)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    for bar in [*b1, *b2]:
        val = bar.get_height()
        va = "bottom" if val >= 0 else "top"
        dy = 1.5 if val >= 0 else -1.5
        ax1.text(bar.get_x() + bar.get_width() / 2.0, val + dy, f"{val:.1f}%", ha="center", va=va, fontsize=8.2)

    # Panel B: Output drift MAE (Prob MAE & Heatmap MAE)
    b3 = ax2.bar(x[1:] - w / 2, prob_mae[1:], width=w, color=C_RED, label="Probability MAE vs FP32")
    b4 = ax2.bar(x[1:] + w / 2, map_mae[1:], width=w, color=C_ORANGE, label="Anomaly Map MAE vs FP32")
    ax2.set_xticks(x[1:])
    ax2.set_xticklabels(short[1:])
    ax2.set_ylim(0.0, max(prob_mae[1:]) * 1.22)
    ax2.set_ylabel("Mean Absolute Error vs FP32")
    ax2.set_title("Quantization Error: Score & Spatial Heatmap Distortion")
    ax2.legend(loc="upper right", frameon=True, fontsize=8.5)
    ax2.grid(True, axis="y", alpha=0.6)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    for bar in [*b3, *b4]:
        val = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width() / 2.0, val + 0.008, f"{val:.4f}", ha="center", va="bottom", fontsize=8.5)

    fig.tight_layout(w_pad=2.4)
    fig.savefig(out_path, dpi=240)
    plt.close(fig)


def _build_latency_scaling_figure(metrics: dict[str, Any], out_path: Path) -> None:
    lat_rows = metrics["benchmarking"]["latency_benchmarks"]
    batch_df = pd.DataFrame(metrics["benchmarking"]["batch_scaling"])

    labels = [
        "Teacher\nWRN50",
        "Student\nNo-KD",
        "Student\nKD FP32",
        "Naive\nINT8",
        "A16W8\nQDQ",
        "Champion\nMixed INT8",
    ]
    p50 = [r["p50_ms"] for r in lat_rows]
    p95 = [r["p95_ms"] for r in lat_rows]
    colors = [C_MUTED, C_ORANGE, C_BLUE, C_RED, "#8B949E", C_GREEN]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 5.0), dpi=240)
    x = np.arange(len(labels))
    w = 0.36
    ax1.bar(x - w / 2, p50, width=w, color=colors, alpha=0.65, label="p50 (ms)")
    bars_95 = ax1.bar(x + w / 2, p95, width=w, color=colors, edgecolor=C_TEXT, linewidth=0.7, label="p95 (ms)")
    ax1.axhline(25.0, color=C_GREEN, linestyle="--", linewidth=1.2)
    ax1.text(5.35, 27.5, "25 ms SLA", ha="right", color=C_GREEN, fontsize=8.5, fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels)
    ax1.set_ylim(0.0, max(p95) * 1.18)
    ax1.yaxis.set_major_formatter(FuncFormatter(_ms_fmt))
    ax1.set_ylabel("Latency (ms)")
    ax1.set_title("Intel i5-9300H Single-Image Latency (p50 vs p95)")
    ax1.legend(loc="upper right", frameon=True, fontsize=8.5)
    ax1.grid(True, axis="y", alpha=0.6)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    for bar, val in zip(bars_95, p95, strict=True):
        ax1.text(bar.get_x() + bar.get_width() / 2.0, val + 2.5, f"{val:.1f}", ha="center", va="bottom", fontsize=8.2)

    # Panel B: Batch Throughput Scaling (FPS)
    for key, label, col in [
        ("champion_mixed_int8", "Champion Mixed INT8 (3.49 MB)", C_GREEN),
        ("student_mnv2_kd_fp32", "Student KD FP32 (3.82 MB)", C_BLUE),
    ]:
        sub = batch_df[batch_df["model_key"] == key].sort_values("batch_size")
        ax2.plot(sub["batch_size"], sub["throughput_fps"], marker="o", linewidth=2.2, color=col, label=label)
        for bx, by in zip(sub["batch_size"], sub["throughput_fps"], strict=True):
            dy = 9 if key == "champion_mixed_int8" else -15
            ax2.annotate(f"{by:.0f}", xy=(bx, by), xytext=(0, dy), textcoords="offset points", ha="center", fontsize=8.5, color=col)

    ax2.set_xticks([1, 4, 8, 16])
    ax2.set_ylim(30.0, max(batch_df["throughput_fps"]) * 1.22)
    ax2.yaxis.set_major_formatter(FuncFormatter(_fps_fmt))
    ax2.set_xlabel("Batch Size (images per ONNX call)")
    ax2.set_ylabel("Throughput (FPS)")
    ax2.set_title("Edge CPU Batch Throughput Scaling (4 Threads)")
    ax2.legend(loc="lower right", frameon=True, fontsize=8.5)
    ax2.grid(True, alpha=0.6)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    fig.tight_layout(w_pad=2.4)
    fig.savefig(out_path, dpi=240)
    plt.close(fig)


def _build_camera_and_gradcam_figure(
    cfg: dict[str, Any],
    metrics: dict[str, Any],
    out_path: Path,
) -> None:
    stress_df = pd.DataFrame(metrics["camera_drift"]["camera_stress_audit"])
    samples_dir = PROJECT_ROOT / cfg["paths"]["app_data_dir"] / "samples"
    manifest = load_json_file(samples_dir / "manifest.json")["samples"]
    inspector = DefectONNXInspector(
        PROJECT_ROOT / cfg["paths"]["app_data_dir"] / "champion_mixed_int8.onnx"
    )

    # Pick 2 high-confidence diverse defect samples (1 object, 1 texture) for qualitative panel
    defect_items = [it for it in manifest if int(it["label"]) == 1]
    obj_cats = set(cfg["dataset"]["object_categories"])
    tex_cats = set(cfg["dataset"]["texture_categories"])
    obj_pick = max([it for it in defect_items if it["category"] in obj_cats], key=lambda x: x["int8_prob"])
    tex_pick = max([it for it in defect_items if it["category"] in tex_cats], key=lambda x: x["int8_prob"])
    picks = [obj_pick, tex_pick]

    fig = plt.figure(figsize=(14.5, 5.0), dpi=240)
    outer_gs = fig.add_gridspec(1, 2, width_ratios=[1.0, 1.55], wspace=0.28)
    ax_left = fig.add_subplot(outer_gs[0, 0])
    right_gs = outer_gs[0, 1].subgridspec(2, 4, wspace=0.08, hspace=0.22)

    clean_auc = float(stress_df.loc[stress_df["mode"] == "clean", "auc_60"].iloc[0]) * 100.0
    mode_styles = [
        ("brightness_shift", "Brightness Shift", C_GREEN),
        ("gaussian_blur", "Gaussian Blur", C_BLUE),
        ("jpeg_compression", "JPEG Compression", C_ORANGE),
        ("sensor_noise", "Sensor Noise", C_RED),
    ]
    for mode, label, col in mode_styles:
        sub = stress_df[stress_df["mode"] == mode].sort_values("severity")
        sevs = [0.0] + sub["severity"].tolist()
        aucs = [clean_auc] + (sub["auc_60"] * 100.0).tolist()
        ax_left.plot(sevs, aucs, marker="o", linewidth=2.0, color=col, label=label)

    ax_left.axhline(50.0, color=C_MUTED, linestyle=":", linewidth=1.0)
    ax_left.set_xticks([0.0, 0.25, 0.50, 0.75])
    ax_left.set_ylim(44.0, 92.0)
    ax_left.yaxis.set_major_formatter(FuncFormatter(_pct_fmt))
    ax_left.set_xlabel("Camera Perturbation Severity")
    ax_left.set_ylabel("60-Sample Holdout AUROC (%)")
    ax_left.set_title("Camera Stress Degradation Curves")
    ax_left.legend(loc="lower left", frameon=True, fontsize=8.0)
    ax_left.grid(True, alpha=0.6)
    ax_left.spines["top"].set_visible(False)
    ax_left.spines["right"].set_visible(False)

    col_titles = ["Input Image", "GT Mask", "INT8 Heatmap", "Exact Grad-CAM"]
    for row_idx, item in enumerate(picks):
        with Image.open(samples_dir / item["image_file"]) as im:
            rgb = im.convert("RGB")
        with Image.open(samples_dir / item["mask_file"]) as mk:
            mask_arr = np.asarray(mk.convert("L").resize((256, 256), Image.Resampling.NEAREST))

        res = inspector.inspect_pil(rgb)
        hm_overlay = render_heatmap_overlay(rgb, res["anomaly_map"], alpha=0.50, threshold=0.45)
        cam_overlay = render_heatmap_overlay(rgb, res["grad_cam"], alpha=0.50, threshold=None)

        panels = [rgb, mask_arr, hm_overlay, cam_overlay]
        for col_idx, content in enumerate(panels):
            ax = fig.add_subplot(right_gs[row_idx, col_idx])
            if col_idx == 1:
                ax.imshow(content, cmap="gray")
            else:
                ax.imshow(content)
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_edgecolor(C_BORDER)
                sp.set_linewidth(0.8)
            if row_idx == 0:
                ax.set_title(col_titles[col_idx], fontsize=9.5, pad=6)
            if col_idx == 0:
                ax.set_ylabel(
                    f"{item['category']}\n({item['defect_type']})\np={res['defect_prob']:.3f}",
                    fontsize=8.2,
                    rotation=0,
                    labelpad=8,
                    va="center",
                    ha="right",
                )

    fig.subplots_adjust(left=0.06, right=0.99, top=0.90, bottom=0.12)
    fig.savefig(out_path, dpi=240)
    plt.close(fig)


def build_all_figures(config: dict[str, Any] | None = None) -> list[Path]:
    """Generate all 6 static figures in reports/figures/."""
    cfg = config or load_config()
    metrics = load_json_file(PROJECT_ROOT / cfg["paths"]["metrics_summary"])
    fig_dir = PROJECT_ROOT / "reports" / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    _apply_github_light_style()

    outputs = [
        fig_dir / "ablation_quality_pareto.png",
        fig_dir / "aoi_cost_triage_savings.png",
        fig_dir / "mvtec_category_auroc_profile.png",
        fig_dir / "quantization_sensitivity_audit.png",
        fig_dir / "edge_cpu_latency_scaling.png",
        fig_dir / "camera_drift_and_gradcam_grid.png",
    ]
    _build_pareto_figure(metrics, outputs[0])
    _build_triage_figure(metrics, outputs[1])
    _build_category_profile_figure(metrics, outputs[2])
    _build_quantization_figure(metrics, outputs[3])
    _build_latency_scaling_figure(metrics, outputs[4])
    _build_camera_and_gradcam_figure(cfg, metrics, outputs[5])
    return outputs


if __name__ == "__main__":
    paths = build_all_figures()
    for p in paths:
        print(f"Generated {p.relative_to(PROJECT_ROOT)} ({p.stat().st_size / 1024:.1f} KB)")
