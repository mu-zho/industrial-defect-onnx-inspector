"""Interactive 4-tab Streamlit 1.57+ workbench for Industrial Defect ONNX Inspector."""

from __future__ import annotations

import importlib
import sys
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st
from PIL import Image

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import src.features.preprocess as _prep_mod  # noqa: E402
import src.inference.engine as _engine_mod  # noqa: E402
import src.models.cost_triage as _triage_mod  # noqa: E402
import src.utils.config as _cfg_mod  # noqa: E402

if not hasattr(_prep_mod, "render_heatmap_overlay"):
    _prep_mod = importlib.reload(_prep_mod)
if not hasattr(_engine_mod, "DefectONNXInspector"):
    _engine_mod = importlib.reload(_engine_mod)
if not hasattr(_triage_mod, "simulate_aoi_triage"):
    _triage_mod = importlib.reload(_triage_mod)
if not hasattr(_cfg_mod, "load_json_file"):
    _cfg_mod = importlib.reload(_cfg_mod)

apply_camera_perturbation = _prep_mod.apply_camera_perturbation
preprocess_image_bytes = _prep_mod.preprocess_image_bytes
render_heatmap_overlay = _prep_mod.render_heatmap_overlay
DefectONNXInspector = _engine_mod.DefectONNXInspector
simulate_aoi_triage = _triage_mod.simulate_aoi_triage
load_json_file = _cfg_mod.load_json_file

st.set_page_config(
    page_title="Industrial Defect ONNX Inspector",
    page_icon=":material/precision_manufacturing:",
    layout="wide",
)

METRICS_PATH = ROOT_DIR / "reports" / "metrics_summary.json"
AUDIT_PATH = ROOT_DIR / "reports" / "data_quality_audit.json"
APP_DATA_DIR = ROOT_DIR / "app" / "data"
CHAMPION_ONNX_PATH = APP_DATA_DIR / "champion_mixed_int8.onnx"
SAMPLES_DIR = APP_DATA_DIR / "samples"


def _bundle_artifact_version() -> tuple[tuple[str, int], ...]:
    targets = [
        METRICS_PATH,
        AUDIT_PATH,
        CHAMPION_ONNX_PATH,
        SAMPLES_DIR / "manifest.json",
        APP_DATA_DIR / "ablation_summary.parquet",
        APP_DATA_DIR / "category_metrics.parquet",
        APP_DATA_DIR / "latency_benchmarks.parquet",
        APP_DATA_DIR / "batch_scaling.parquet",
        APP_DATA_DIR / "thread_scaling.parquet",
        APP_DATA_DIR / "quantization_audit.parquet",
        APP_DATA_DIR / "triage_policies.parquet",
        APP_DATA_DIR / "triage_sensitivity.parquet",
        APP_DATA_DIR / "holdout_scores.parquet",
        APP_DATA_DIR / "vision_psi_audit.parquet",
        APP_DATA_DIR / "camera_stress_audit.parquet",
    ]
    return tuple((p.name, p.stat().st_mtime_ns) for p in sorted(targets) if p.exists())


@st.cache_data(show_spinner=False)
def load_workbench_data(artifact_version: tuple[tuple[str, int], ...]) -> dict[str, Any]:
    """Load compact evaluation artifacts and curated sample metadata."""
    _ = artifact_version
    return {
        "metrics": load_json_file(METRICS_PATH),
        "audit": load_json_file(AUDIT_PATH),
        "manifest": load_json_file(SAMPLES_DIR / "manifest.json")["samples"],
        "ablation": pd.read_parquet(APP_DATA_DIR / "ablation_summary.parquet"),
        "categories": pd.read_parquet(APP_DATA_DIR / "category_metrics.parquet"),
        "latency": pd.read_parquet(APP_DATA_DIR / "latency_benchmarks.parquet"),
        "batch_scaling": pd.read_parquet(APP_DATA_DIR / "batch_scaling.parquet"),
        "thread_scaling": pd.read_parquet(APP_DATA_DIR / "thread_scaling.parquet"),
        "quant_audit": pd.read_parquet(APP_DATA_DIR / "quantization_audit.parquet"),
        "triage_policies": pd.read_parquet(APP_DATA_DIR / "triage_policies.parquet"),
        "triage_sensitivity": pd.read_parquet(APP_DATA_DIR / "triage_sensitivity.parquet"),
        "holdout_scores": pd.read_parquet(APP_DATA_DIR / "holdout_scores.parquet"),
        "vision_psi": pd.read_parquet(APP_DATA_DIR / "vision_psi_audit.parquet"),
        "camera_stress": pd.read_parquet(APP_DATA_DIR / "camera_stress_audit.parquet"),
    }


@st.cache_resource(show_spinner=False)
def load_champion_inspector(
    artifact_version: tuple[tuple[str, int], ...],
    tau_low: float,
    tau_high: float,
) -> DefectONNXInspector:
    """Load CPU ONNX Runtime session for the sensitivity-guided mixed-precision INT8 champion."""
    _ = artifact_version
    return DefectONNXInspector(
        model_path=CHAMPION_ONNX_PATH,
        intra_op_num_threads=4,
        default_tau_low=tau_low,
        default_tau_high=tau_high,
    )


def _render_header(metrics: dict[str, Any]) -> None:
    dq = metrics["data_quality"]["dataset"]
    bench = metrics["benchmarking"]["latency_benchmarks"]
    champ_bench = next(r for r in bench if r["model_key"] == "champion_mixed_int8")
    triage_champ = next(
        p for p in metrics["aoi_cost_triage"]["policies"] if p["policy_key"] == "champion_3zone"
    )
    kd_fp32 = next(r for r in metrics["ablation_models"] if r["model_key"] == "student_mnv2_kd_fp32")
    champ_par = next(
        r for r in metrics["benchmarking"]["quantization_audit"] if r["model_key"] == "champion_mixed_int8"
    )

    st.title(":material/precision_manufacturing: Industrial Defect ONNX Inspector")
    st.caption(
        "WideResNet-50-2 to MobileNetV2 distillation (3,629 train/good FP32 weights), head-only mixed-precision "
        "ONNX INT8 serving (diagnostic 15-img test calib), live Grad-CAM, and FP32 AOI triage across MVTec AD."
    )
    with st.container(horizontal=True):
        st.badge(
            f"MVTec AD: {dq['categories']} lines | {dq['test_total_images']:,} test",
            icon=":material/dataset:",
            color="blue",
        )
        st.badge(
            f"INT8: {champ_bench['size_mb']:.2f} MB | {champ_bench['p95_ms']:.1f} ms warm",
            icon=":material/speed:",
            color="green",
        )
        st.badge(
            f"KD FP32: {kd_fp32['macro_image_auroc'] * 100:.2f}% | Diag rho={champ_par['spearman_rho_vs_fp32']:.4f}",
            icon=":material/verified:",
            color="green",
        )
        st.badge(
            f"FP32 AOI: {triage_champ['cost_cut_vs_fixed_pct']:.1f}% cut | {metrics['cloud_bundle']['total_bundle_mb']:.2f} MB",
            icon=":material/savings:",
            color="blue",
        )


@st.fragment
def _render_triage_simulator(holdout_df: pd.DataFrame, defaults: dict[str, Any]) -> None:
    st.subheader("Interactive 3-zone AOI cost triage simulator")
    st.caption(
        "Simulated on KD Student FP32 holdout scores (1,208 parts, 72.9% defect prevalence, assuming 100% QA "
        "accuracy, scaled per 10,000 parts). Live inspection still uses the default gates (0.01395 / 0.02019)."
    )
    assump = defaults["cost_assumptions"]
    thresh = defaults["champion_thresholds"]

    c1, c2, c3, c4, c5 = st.columns(5)
    cost_escape = c1.number_input(
        "False escape cost ($)",
        min_value=20.0,
        max_value=500.0,
        value=float(assump["cost_false_escape"]),
        step=10.0,
        key="sim_cost_escape",
    )
    cost_scrap = c2.number_input(
        "False scrap cost ($)",
        min_value=1.0,
        max_value=100.0,
        value=float(assump["cost_false_scrap"]),
        step=1.0,
        key="sim_cost_scrap",
    )
    cost_qa = c3.number_input(
        "Human QA cost ($)",
        min_value=0.5,
        max_value=30.0,
        value=float(assump["cost_human_qa"]),
        step=0.5,
        key="sim_cost_qa",
    )
    tau_low = c4.slider(
        "Auto-pass gate (tau_low)",
        min_value=0.002,
        max_value=0.200,
        value=float(thresh["tau_low"]),
        step=0.001,
        format="%.3f",
        key="sim_tau_low",
    )
    tau_high = c5.slider(
        "Auto-reject gate (tau_high)",
        min_value=float(tau_low),
        max_value=0.600,
        value=max(float(thresh["tau_high"]), float(tau_low)),
        step=0.001,
        format="%.3f",
        key="sim_tau_high",
    )

    probs = holdout_df["defect_prob"].to_numpy()
    labels = holdout_df["label"].to_numpy()
    sim = simulate_aoi_triage(
        probs=probs,
        labels=labels,
        tau_low=tau_low,
        tau_high=tau_high,
        cost_escape=cost_escape,
        cost_scrap=cost_scrap,
        cost_qa=cost_qa,
        line_volume=int(assump["line_volume_per_batch"]),
    )
    fixed = simulate_aoi_triage(
        probs=probs,
        labels=labels,
        tau_low=0.50,
        tau_high=0.50,
        cost_escape=cost_escape,
        cost_scrap=cost_scrap,
        cost_qa=cost_qa,
        line_volume=int(assump["line_volume_per_batch"]),
    )
    savings = fixed["batch_cost_usd"] - sim["batch_cost_usd"]
    cut_pct = (savings / max(fixed["batch_cost_usd"], 1e-6)) * 100.0
    max_qa_cap = float(assump.get("max_qa_review_rate", 0.10))
    max_scrap_cap = float(assump.get("max_false_scrap_rate", 0.10))
    qa_breach = sim["qa_review_rate"] > max_qa_cap + 1e-9
    scrap_breach = sim["false_scrap_rate"] > max_scrap_cap + 1e-9
    is_infeasible = qa_breach or scrap_breach

    if qa_breach:
        st.warning(
            f"Scenario exceeds the {max_qa_cap * 100:.1f}% QA capacity limit "
            f"({sim['qa_review_rate'] * 100:.2f}% QA review rate). Live inspection still uses default gates "
            f"({thresh['tau_low']:.5f} / {thresh['tau_high']:.5f}).",
            title="Infeasible QA capacity",
            icon=":material/warning:",
        )
    if scrap_breach:
        st.warning(
            f"Scenario exceeds the {max_scrap_cap * 100:.1f}% false-scrap SLA "
            f"({sim['false_scrap_rate'] * 100:.2f}% false scrap rate).",
            title="False-scrap SLA breach",
            icon=":material/warning:",
        )

    if is_infeasible:
        cost_delta = "Infeasible (cap breached)"
        cost_delta_color = "off"
    elif savings >= 0:
        cost_delta = f"-${savings:,.0f} ({cut_pct:.1f}% vs fixed 0.50)"
        cost_delta_color = "inverse"
    else:
        cost_delta = f"+${abs(savings):,.0f} vs fixed 0.50"
        cost_delta_color = "inverse"

    with st.container(horizontal=True):
        st.metric(
            "FP32 3-zone cost (10k units)",
            f"${sim['batch_cost_usd']:,.0f}",
            cost_delta,
            delta_color=cost_delta_color,
            border=True,
            height="stretch",
        )
        st.metric(
            "Defect capture rate",
            f"{sim['defect_capture_rate'] * 100:.2f}%",
            f"{(sim['defect_capture_rate'] - fixed['defect_capture_rate']) * 100:+.2f} pts vs fixed 0.50",
            border=True,
            height="stretch",
        )
        st.metric(
            "Human QA review rate",
            f"{sim['qa_review_rate'] * 100:.2f}%",
            f"{sim['qa_reviews']} of {sim['n_samples']} parts",
            delta_arrow="off",
            border=True,
            height="stretch",
        )
        st.metric(
            "False scrap rate",
            f"{sim['false_scrap_rate'] * 100:.2f}%",
            f"{sim['false_scraps']} false scraps",
            delta_arrow="off",
            border=True,
            height="stretch",
        )


def _render_tab_ablation(data: dict[str, Any]) -> None:
    metrics = data["metrics"]
    abl_df = data["ablation"].copy()
    cat_df = data["categories"].copy()
    policies_df = data["triage_policies"].copy()

    teacher_row = abl_df.loc[abl_df["model_key"] == "teacher_wrn50_fp32"].iloc[0]
    nokd_row = abl_df.loc[abl_df["model_key"] == "student_mnv2_no_kd_fp32"].iloc[0]
    kd_row = abl_df.loc[abl_df["model_key"] == "student_mnv2_kd_fp32"].iloc[0]
    champ_row = abl_df.loc[abl_df["model_key"] == "champion_mixed_int8"].iloc[0]
    champ_triage = policies_df.loc[policies_df["policy_key"] == "champion_3zone"].iloc[0]

    with st.container(horizontal=True):
        st.metric(
            "KD Student macro AUROC",
            f"{kd_row['macro_image_auroc'] * 100:.2f}%",
            f"+{(kd_row['macro_image_auroc'] - nokd_row['macro_image_auroc']) * 100:.2f} pts vs No-KD",
            border=True,
            height="stretch",
        )
        st.metric(
            "Overall pixel AUROC",
            f"{kd_row['overall_pixel_auroc'] * 100:.2f}%",
            f"+{(kd_row['overall_pixel_auroc'] - teacher_row['overall_pixel_auroc']) * 100:.2f} pts vs Teacher",
            border=True,
            height="stretch",
        )
        st.metric(
            "Champion p95 latency",
            f"{champ_row['p95_ms']:.2f} ms",
            f"{champ_row['speedup_p95_vs_teacher']:.2f}x faster than Teacher",
            delta_arrow="off",
            border=True,
            height="stretch",
        )
        st.metric(
            "Champion size",
            f"{champ_row['size_mb']:.2f} MB",
            f"{champ_row['compression_vs_teacher']:.1f}x smaller than Teacher",
            delta_arrow="off",
            border=True,
            height="stretch",
        )
        st.metric(
            "FP32 holdout cost (10k)",
            f"${champ_triage['batch_cost_usd']:,.0f}",
            f"-{champ_triage['cost_cut_vs_fixed_pct']:.1f}% vs fixed 0.50",
            delta_color="inverse",
            border=True,
            height="stretch",
        )

    col_left, col_right = st.columns(2)
    with col_left:
        with st.container(border=True):
            st.markdown("**Model ablation: AUROC vs CPU p95 latency**")
            pareto_df = abl_df[abl_df["macro_image_auroc"].notna()].copy()
            pareto_df["macro_img_pct"] = (pareto_df["macro_image_auroc"] * 100.0).round(2)
            pareto_df["pix_pct"] = (pareto_df["overall_pixel_auroc"] * 100.0).round(2)
            st.echarts_chart(
                {
                    "tooltip": {"trigger": "axis"},
                    "legend": {"top": 0},
                    "dataset": {"source": pareto_df},
                    "xAxis": {"type": "category", "axisLabel": {"rotate": 14}},
                    "yAxis": [
                        {"type": "value", "name": "AUROC (%)", "min": 50, "max": 95},
                        {"type": "value", "name": "CPU p95 (ms)"},
                    ],
                    "series": [
                        {
                            "type": "bar",
                            "name": "Macro Image AUROC (%)",
                            "encode": {"x": "model_label", "y": "macro_img_pct"},
                            "tooltip": {"valueFormatter": "%.2f%%"},
                        },
                        {
                            "type": "bar",
                            "name": "Overall Pixel AUROC (%)",
                            "encode": {"x": "model_label", "y": "pix_pct"},
                            "tooltip": {"valueFormatter": "%.2f%%"},
                        },
                        {
                            "type": "line",
                            "name": "CPU p95 (ms)",
                            "yAxisIndex": 1,
                            "encode": {"x": "model_label", "y": "p95_ms"},
                            "tooltip": {"valueFormatter": "%.1f ms"},
                        },
                    ],
                },
                height=340,
                alt="Distilled MobileNetV2 preserves 82.58% macro AUROC at 24.1 ms p95 while naive full INT8 collapses to 61.83%",
            )

    with col_right:
        with st.container(border=True):
            st.markdown("**AOI triage policy cost per 10,000 parts**")
            pol_chart = policies_df.copy()
            pol_chart["batch_cost_k"] = (pol_chart["batch_cost_usd"] / 1000.0).round(2)
            pol_chart["capture_pct"] = (pol_chart["defect_capture_rate"] * 100.0).round(2)
            st.echarts_chart(
                {
                    "tooltip": {"trigger": "axis"},
                    "legend": {"top": 0},
                    "dataset": {"source": pol_chart},
                    "xAxis": {"type": "category", "axisLabel": {"rotate": 12}},
                    "yAxis": [
                        {"type": "value", "name": "Batch Cost ($k)"},
                        {"type": "value", "name": "Capture (%)", "min": 0, "max": 100},
                    ],
                    "series": [
                        {
                            "type": "bar",
                            "name": "Batch Cost ($k)",
                            "encode": {"x": "policy_label", "y": "batch_cost_k"},
                            "tooltip": {"valueFormatter": "$%.1fk"},
                        },
                        {
                            "type": "line",
                            "name": "Defect Capture (%)",
                            "yAxisIndex": 1,
                            "encode": {"x": "policy_label", "y": "capture_pct"},
                            "tooltip": {"valueFormatter": "%.2f%%"},
                        },
                    ],
                },
                height=340,
                alt="Champion 3-zone AOI triage reduces batch inspection cost to $344.9k with 61.1% defect capture",
            )

    with st.container(border=True):
        st.markdown("**Per-category MVTec AD performance (15 industrial lines)**")
        cat_chart = cat_df.sort_values("kd_fp32_img_auroc", ascending=False).copy()
        cat_chart["teacher_pct"] = (cat_chart["teacher_img_auroc"] * 100.0).round(2)
        cat_chart["no_kd_pct"] = (cat_chart["no_kd_img_auroc"] * 100.0).round(2)
        cat_chart["kd_pct"] = (cat_chart["kd_fp32_img_auroc"] * 100.0).round(2)
        st.echarts_chart(
            {
                "tooltip": {"trigger": "axis", "valueFormatter": "%.2f%%"},
                "legend": {"top": 0},
                "dataset": {"source": cat_chart},
                "xAxis": {"type": "category", "axisLabel": {"rotate": 25}},
                "yAxis": {"type": "value", "name": "Image AUROC (%)", "min": 40, "max": 100},
                "series": [
                    {"type": "bar", "name": "Teacher WRN-50-2", "encode": {"x": "category", "y": "teacher_pct"}},
                    {"type": "bar", "name": "Student No-KD", "encode": {"x": "category", "y": "no_kd_pct"}},
                    {"type": "bar", "name": "Student KD", "encode": {"x": "category", "y": "kd_pct"}},
                ],
            },
            height=330,
            alt="Per-category Image AUROC across 15 MVTec AD lines comparing Teacher, Student No-KD, and Student KD",
        )

    st.divider()
    _render_triage_simulator(data["holdout_scores"], metrics["aoi_cost_triage"])


@st.fragment
def _render_tab_inspector(data: dict[str, Any]) -> None:
    metrics = data["metrics"]
    thresh = metrics["aoi_cost_triage"]["champion_thresholds"]
    inspector = load_champion_inspector(
        _bundle_artifact_version(),
        tau_low=float(thresh["tau_low"]),
        tau_high=float(thresh["tau_high"]),
    )
    manifest = data["manifest"]
    st.caption(
        "Runs live mixed-precision INT8 ONNX inference (locally calibrated on 15 normal test images; "
        "59/60 diagnostic zone agreement with FP32 at default gates 0.01395 / 0.02019)."
    )

    source_mode = st.segmented_control(
        "Inspection input source",
        ["Curated MVTec AD holdout", "Upload custom image"],
        default="Curated MVTec AD holdout",
        required=True,
        key="inspect_source_mode",
    )

    pil_img: Image.Image | None = None
    gt_mask_img: Image.Image | None = None
    sample_caption = ""
    sample_meta: dict[str, Any] | None = None

    if source_mode == "Curated MVTec AD holdout":
        categories = sorted({item["category"] for item in manifest})
        ctrl1, ctrl2, ctrl3, ctrl4 = st.columns([1.2, 1.8, 1.3, 1.0])
        selected_cat = ctrl1.selectbox("Category", categories, key="inspect_cat")
        cat_items = [item for item in manifest if item["category"] == selected_cat]
        labels_map = {
            f"{it['defect_type']} ({'defect' if it['label'] == 1 else 'good'}) | {it['sample_id']}": it
            for it in cat_items
        }
        picked_label = ctrl2.selectbox("Holdout sample", list(labels_map.keys()), key="inspect_sample")
        sample_meta = labels_map[picked_label]
        perturb_mode = ctrl3.selectbox(
            "Camera perturbation",
            ["clean", "brightness_shift", "gaussian_blur", "sensor_noise", "jpeg_compression"],
            key="inspect_perturb",
        )
        perturb_sev = ctrl4.slider(
            "Severity",
            min_value=0.0,
            max_value=0.75,
            value=0.0,
            step=0.25,
            disabled=(perturb_mode == "clean"),
            key="inspect_sev",
        )
        with Image.open(SAMPLES_DIR / sample_meta["image_file"]) as raw_im:
            base_pil = raw_im.convert("RGB")
        pil_img = apply_camera_perturbation(base_pil, mode=perturb_mode, severity=perturb_sev, seed=42)
        sample_caption = f"{sample_meta['category']} / {sample_meta['defect_type']} ({perturb_mode}, sev={perturb_sev:.2f})"
        if sample_meta["mask_file"]:
            with Image.open(SAMPLES_DIR / sample_meta["mask_file"]) as mk:
                gt_mask_img = mk.convert("L").resize((256, 256), Image.Resampling.NEAREST)
    else:
        uploaded = st.file_uploader(
            "Upload surface or part image (PNG, JPG, BMP)",
            type=["png", "jpg", "jpeg", "bmp"],
            key="inspect_upload",
        )
        if uploaded is not None:
            pil_img, _ = preprocess_image_bytes(uploaded.getvalue(), image_size=256)
            sample_caption = f"Uploaded file: {uploaded.name}"

    if pil_img is None:
        st.info("Upload a PNG or JPG part image to run live ONNX INT8 defect scoring and Grad-CAM.")
        return

    c_opt1, c_opt2, c_opt3 = st.columns([1.6, 1.0, 1.0])
    overlay_mode = c_opt1.segmented_control(
        "Visualization map",
        ["Spatial anomaly heatmap", "Exact Grad-CAM", "Heatmap + contour", "Original input"],
        default="Spatial anomaly heatmap",
        required=True,
        key="inspect_overlay_mode",
    )
    alpha = c_opt2.slider("Overlay opacity", 0.10, 0.85, 0.45, 0.05, key="inspect_alpha")
    contour_th = c_opt3.slider("Contour threshold", 0.10, 0.90, 0.45, 0.05, key="inspect_contour")

    res = inspector.inspect_pil(pil_img)

    if overlay_mode == "Original input":
        rendered_img = pil_img
    elif overlay_mode == "Exact Grad-CAM":
        rendered_img = render_heatmap_overlay(pil_img, res["grad_cam"], alpha=alpha, threshold=None)
    elif overlay_mode == "Heatmap + contour":
        rendered_img = render_heatmap_overlay(
            pil_img, res["anomaly_map"], alpha=alpha, threshold=contour_th
        )
    else:
        rendered_img = render_heatmap_overlay(pil_img, res["anomaly_map"], alpha=alpha, threshold=None)

    zone_labels = {
        "auto_pass": ("Auto-pass", "green"),
        "human_qa_review": ("Human QA review", "orange"),
        "auto_reject": ("Auto-reject", "red"),
    }
    zone_text, zone_color = zone_labels[res["decision_zone"]]

    with st.container(horizontal=True):
        st.metric(
            "Defect probability",
            f"{res['defect_prob']:.4f}",
            f"Logit {res['defect_logit']:+.2f}",
            delta_arrow="off",
            border=True,
            height="stretch",
        )
        st.metric(
            "Peak anomaly score",
            f"{res['peak_anomaly_score']:.4f}",
            f"Zone: {zone_text}",
            delta_arrow="off",
            border=True,
            height="stretch",
        )
        st.metric(
            "Live CPU latency",
            f"{res['latency_ms']:.2f} ms",
            res["model_name"],
            delta_arrow="off",
            border=True,
            height="stretch",
        )
        st.metric(
            "Edge density",
            f"{res['telemetry']['edge_density']:.4f}",
            f"Luma {res['telemetry']['luminance_mean']:.3f}",
            delta_arrow="off",
            border=True,
            height="stretch",
        )

    st.badge(
        f"Routing verdict: {zone_text} (tau_low={thresh['tau_low']:.4f}, tau_high={thresh['tau_high']:.4f})",
        icon=":material/alt_route:",
        color=zone_color,
    )

    n_cols = 3 if gt_mask_img is not None else 2
    img_cols = st.columns(n_cols)
    with img_cols[0]:
        st.image(
            pil_img,
            caption=f"Input (256x256): {sample_caption}",
            width="stretch",
            alt=f"Input inspection image for {sample_caption}",
        )
    with img_cols[1]:
        st.image(
            rendered_img,
            caption=f"{overlay_mode} (alpha={alpha:.2f})",
            width="stretch",
            alt=f"{overlay_mode} overlay showing defect probability {res['defect_prob']:.4f}",
        )
    if gt_mask_img is not None:
        with img_cols[2]:
            st.image(
                gt_mask_img,
                caption="Ground-truth defect mask (MVTec AD)",
                width="stretch",
                alt="Ground-truth binary defect segmentation mask",
            )


def _render_tab_profiler(data: dict[str, Any]) -> None:
    metrics = data["metrics"]
    env = metrics["environment"]
    lat_df = data["latency"].copy()
    batch_df = data["batch_scaling"].copy()
    thread_df = data["thread_scaling"].copy()

    champ = lat_df.loc[lat_df["model_key"] == "champion_mixed_int8"].iloc[0]
    teacher = lat_df.loc[lat_df["model_key"] == "teacher_wrn50_fp32"].iloc[0]
    b16 = batch_df.loc[(batch_df["model_key"] == "champion_mixed_int8") & (batch_df["batch_size"] == 16)].iloc[0]

    with st.container(horizontal=True):
        st.metric(
            "Champion p50 / p95",
            f"{champ['p50_ms']:.2f} / {champ['p95_ms']:.2f} ms",
            f"{champ['speedup_p95_vs_teacher']:.2f}x faster p95 vs Teacher",
            delta_arrow="off",
            border=True,
            height="stretch",
        )
        st.metric(
            "Single-image throughput",
            f"{champ['fps']:.1f} FPS",
            f"vs {teacher['fps']:.1f} FPS Teacher",
            delta_arrow="off",
            border=True,
            height="stretch",
        )
        st.metric(
            "Batch-16 throughput",
            f"{b16['throughput_fps']:.1f} FPS",
            f"{b16['per_image_p95_ms']:.2f} ms/img p95",
            delta_arrow="off",
            border=True,
            height="stretch",
        )
        st.metric(
            "Host CPU target",
            f"{env['physical_cores']}C / {env['logical_cores']}T",
            env["cpu_model"],
            delta_arrow="off",
            border=True,
            height="stretch",
        )

    c1, c2 = st.columns(2)
    with c1:
        with st.container(border=True):
            st.markdown("**Single-image CPU latency percentiles (ms)**")
            st.echarts_chart(
                {
                    "tooltip": {"trigger": "axis", "valueFormatter": "%.2f ms"},
                    "legend": {"top": 0},
                    "dataset": {"source": lat_df},
                    "xAxis": {"type": "category", "axisLabel": {"rotate": 16}},
                    "yAxis": {"type": "value", "name": "Latency (ms)"},
                    "series": [
                        {"type": "bar", "name": "p50 (ms)", "encode": {"x": "model_label", "y": "p50_ms"}},
                        {"type": "bar", "name": "p95 (ms)", "encode": {"x": "model_label", "y": "p95_ms"}},
                        {"type": "bar", "name": "p99 (ms)", "encode": {"x": "model_label", "y": "p99_ms"}},
                    ],
                },
                height=340,
                alt="CPU p50, p95, and p99 latency across all 6 ONNX models on Intel Core i5-9300H",
            )

    with c2:
        with st.container(border=True):
            st.markdown("**Batch throughput scaling (FPS)**")
            wide_batch = batch_df.pivot(
                index="batch_size", columns="model_label", values="throughput_fps"
            ).reset_index()
            wide_batch["batch_size"] = wide_batch["batch_size"].astype(str)
            st.echarts_chart(
                {
                    "tooltip": {"trigger": "axis", "valueFormatter": "%.1f FPS"},
                    "legend": {"top": 0},
                    "dataset": {"source": wide_batch},
                    "xAxis": {"type": "category", "name": "Batch size"},
                    "yAxis": {"type": "value", "name": "Throughput (FPS)"},
                    "series": [
                        {"type": "line", "name": col, "encode": {"x": "batch_size", "y": col}}
                        for col in wide_batch.columns[1:]
                    ],
                },
                height=340,
                alt="Throughput FPS across batch sizes 1, 4, 8, and 16 for Champion INT8 and FP32 Student",
            )

    with st.container(border=True):
        st.markdown("**Thread scaling and footprint summary**")
        t_col, m_col = st.columns([1.0, 2.0])
        with t_col:
            st.dataframe(
                thread_df,
                hide_index=True,
                width="stretch",
                alt="Champion ONNX INT8 latency across 1, 2, and 4 intra-op CPU threads",
            )
        with m_col:
            st.dataframe(
                lat_df[
                    [
                        "model_label",
                        "size_mb",
                        "p50_ms",
                        "p95_ms",
                        "fps",
                        "speedup_p95_vs_teacher",
                        "rss_mb",
                    ]
                ],
                hide_index=True,
                width="stretch",
                alt="ONNX model size, CPU latency percentiles, throughput FPS, teacher speedup, and RSS memory",
            )


def _render_tab_audit(data: dict[str, Any]) -> None:
    metrics = data["metrics"]
    quant_df = data["quant_audit"].copy()
    stress_df = data["camera_stress"].copy()
    psi_df = data["vision_psi"].copy()
    prep_par = metrics["benchmarking"]["preprocessing_parity"]

    naive = quant_df.loc[quant_df["model_key"] == "student_mnv2_kd_naive_int8"].iloc[0]
    champ = quant_df.loc[quant_df["model_key"] == "champion_mixed_int8"].iloc[0]

    with st.container(horizontal=True):
        st.metric(
            "Mixed INT8 Spearman parity",
            f"{champ['spearman_rho_vs_fp32']:.5f}",
            f"vs {naive['spearman_rho_vs_fp32']:.5f} naive full INT8",
            delta_arrow="off",
            border=True,
            height="stretch",
        )
        st.metric(
            "Mixed INT8 heatmap MAE",
            f"{champ['anomaly_map_mae_vs_fp32']:.5f}",
            f"vs {naive['anomaly_map_mae_vs_fp32']:.5f} naive full INT8",
            delta_arrow="off",
            border=True,
            height="stretch",
        )
        st.metric(
            "Preprocessing skew",
            f"{prep_par['pil_vs_bytes_max_abs_diff']:.2e}",
            "PIL vs HTTP bytes max diff",
            delta_arrow="off",
            border=True,
            height="stretch",
        )
        st.metric(
            "Cloud bundle footprint",
            f"{metrics['cloud_bundle']['total_bundle_mb']:.2f} MB",
            f"{metrics['cloud_bundle']['app_data_files']} files in app/data",
            delta_arrow="off",
            border=True,
            height="stretch",
        )

    c1, c2 = st.columns(2)
    with c1:
        with st.container(border=True):
            st.markdown("**Quantization parity: naive collapse vs mixed-precision fix**")
            q_chart = quant_df.copy()
            q_chart["auc_pct"] = (q_chart["auc_60"] * 100.0).round(2)
            q_chart["rho_pct"] = (q_chart["spearman_rho_vs_fp32"] * 100.0).round(2)
            st.echarts_chart(
                {
                    "tooltip": {"trigger": "axis", "valueFormatter": "%.2f%%"},
                    "legend": {"top": 0},
                    "dataset": {"source": q_chart},
                    "xAxis": {"type": "category", "axisLabel": {"rotate": 12}},
                    "yAxis": {"type": "value", "name": "Score / Parity (%)", "min": -10, "max": 105},
                    "series": [
                        {"type": "bar", "name": "60-Sample AUROC (%)", "encode": {"x": "model_label", "y": "auc_pct"}},
                        {"type": "bar", "name": "Spearman rho x100", "encode": {"x": "model_label", "y": "rho_pct"}},
                    ],
                },
                height=340,
                alt="Naive A8W8 collapses to -2.1% Spearman parity while mixed-precision INT8 restores 99.98% parity",
            )

    with c2:
        with st.container(border=True):
            st.markdown("**Camera perturbation stress test (AUROC across severities)**")
            stress_clean = stress_df[stress_df["mode"] != "clean"].copy()
            stress_clean["auc_pct"] = (stress_clean["auc_60"] * 100.0).round(2)
            wide_stress = stress_clean.pivot(
                index="severity", columns="mode", values="auc_pct"
            ).reset_index()
            wide_stress["severity"] = wide_stress["severity"].astype(str)
            st.echarts_chart(
                {
                    "tooltip": {"trigger": "axis", "valueFormatter": "%.2f%%"},
                    "legend": {"top": 0},
                    "dataset": {"source": wide_stress},
                    "xAxis": {"type": "category", "name": "Perturbation severity"},
                    "yAxis": {"type": "value", "name": "60-Sample AUROC (%)", "min": 40, "max": 85},
                    "series": [
                        {"type": "line", "name": col, "encode": {"x": "severity", "y": col}}
                        for col in wide_stress.columns[1:]
                    ],
                },
                height=340,
                alt="Sensor noise and JPEG artifacts degrade AUROC sharply while brightness shift stays stable",
            )

    with st.container(border=True):
        st.markdown("**Vision telemetry PSI audit (train/good baseline vs test cohorts)**")
        st.dataframe(
            psi_df,
            hide_index=True,
            width="stretch",
            alt="Vision telemetry PSI and KS audit across luminance, contrast, and edge density",
        )


def main() -> None:
    artifact_version = _bundle_artifact_version()
    data = load_workbench_data(artifact_version)
    _render_header(data["metrics"])

    tab_ablation, tab_inspect, tab_profiler, tab_audit = st.tabs(
        [
            "Policy",
            "Inspect",
            "Latency",
            "Drift",
        ],
        on_change="rerun",
    )

    if tab_ablation.open:
        with tab_ablation:
            _render_tab_ablation(data)

    if tab_inspect.open:
        with tab_inspect:
            _render_tab_inspector(data)

    if tab_profiler.open:
        with tab_profiler:
            _render_tab_profiler(data)

    if tab_audit.open:
        with tab_audit:
            _render_tab_audit(data)


if __name__ == "__main__":
    main()
