"""3-zone AOI cost triage optimizer and holdout policy evaluator.

Kept free of Polars, DuckDB, and PyTorch so Streamlit Cloud can import
`simulate_aoi_triage` directly for interactive threshold and cost simulation.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from src.utils.config import PROJECT_ROOT, load_config, save_json_atomic


def simulate_aoi_triage(
    probs: np.ndarray,
    labels: np.ndarray,
    tau_low: float,
    tau_high: float,
    cost_escape: float = 120.0,
    cost_scrap: float = 8.0,
    cost_qa: float = 2.5,
    line_volume: int = 10000,
) -> dict[str, Any]:
    """Evaluate 3-zone routing cost, escape rate, scrap rate, and QA utilization."""
    p = np.asarray(probs, dtype=np.float64)
    y = np.asarray(labels, dtype=np.int64)
    n = len(p)
    if n == 0:
        raise ValueError("Cannot simulate AOI triage on an empty sample array.")

    auto_pass = p < tau_low
    auto_reject = p >= tau_high
    qa_review = (~auto_pass) & (~auto_reject)

    false_escapes = int(np.sum(auto_pass & (y == 1)))
    false_scraps = int(np.sum(auto_reject & (y == 0)))
    qa_reviews = int(np.sum(qa_review))
    total_defects = int(np.sum(y == 1))
    total_good = int(np.sum(y == 0))

    raw_cost = (
        false_escapes * float(cost_escape)
        + false_scraps * float(cost_scrap)
        + qa_reviews * float(cost_qa)
    )
    scale = float(line_volume) / float(n)
    scaled_cost = raw_cost * scale
    cost_per_unit = raw_cost / float(n)

    defect_capture_rate = (
        1.0 - (false_escapes / max(total_defects, 1)) if total_defects > 0 else 1.0
    )
    false_scrap_rate = false_scraps / max(total_good, 1) if total_good > 0 else 0.0
    qa_review_rate = qa_reviews / float(n)

    return {
        "tau_low": round(float(tau_low), 5),
        "tau_high": round(float(tau_high), 5),
        "n_samples": n,
        "false_escapes": false_escapes,
        "false_scraps": false_scraps,
        "qa_reviews": qa_reviews,
        "qa_review_rate": round(float(qa_review_rate), 5),
        "defect_capture_rate": round(float(defect_capture_rate), 5),
        "false_scrap_rate": round(float(false_scrap_rate), 5),
        "cost_per_unit": round(float(cost_per_unit), 4),
        "batch_cost_usd": round(float(scaled_cost), 2),
    }


def optimize_3zone_thresholds(
    probs: np.ndarray,
    labels: np.ndarray,
    cost_escape: float = 120.0,
    cost_scrap: float = 8.0,
    cost_qa: float = 2.5,
    max_qa_rate: float = 0.10,
    max_scrap_rate: float = 0.10,
) -> tuple[float, float, float]:
    """Grid-search optimal (tau_low, tau_high) on calibration set under QA and scrap SLAs."""
    q_candidates = np.quantile(probs, np.linspace(0.0, 1.0, 61))
    fixed_candidates = np.linspace(0.01, 0.99, 50)
    grid = np.unique(np.round(np.concatenate([q_candidates, fixed_candidates]), 5))
    best_cost = float("inf")
    best_pair = (0.015, 0.025)

    for t_low in grid:
        for t_high in grid:
            if t_high < t_low:
                continue
            sim = simulate_aoi_triage(
                probs,
                labels,
                tau_low=float(t_low),
                tau_high=float(t_high),
                cost_escape=cost_escape,
                cost_scrap=cost_scrap,
                cost_qa=cost_qa,
                line_volume=len(probs),
            )
            if (
                sim["qa_review_rate"] <= max_qa_rate + 1e-9
                and sim["false_scrap_rate"] <= max_scrap_rate + 1e-9
                and sim["cost_per_unit"] < best_cost
            ):
                best_cost = sim["cost_per_unit"]
                best_pair = (float(t_low), float(t_high))

    return best_pair[0], best_pair[1], best_cost


def run_cost_triage(config: dict[str, Any] | None = None) -> dict[str, Any]:
    """Calibrate 3-zone AOI thresholds on 30% split and evaluate on 70% strict holdout."""
    from sklearn.model_selection import train_test_split

    cfg = config or load_config()
    seed = int(cfg["project"]["seed"])
    aoi_cfg = cfg["aoi_cost_triage"]
    cost_escape = float(aoi_cfg["cost_false_escape"])
    cost_scrap = float(aoi_cfg["cost_false_scrap"])
    cost_qa = float(aoi_cfg["cost_human_qa"])
    max_qa_rate = float(aoi_cfg["max_qa_review_rate"])
    max_scrap_rate = float(aoi_cfg.get("max_false_scrap_rate", 0.10))
    line_volume = int(aoi_cfg["line_volume_per_batch"])

    processed_dir = PROJECT_ROOT / "data" / "processed"
    app_data_dir = PROJECT_ROOT / cfg["paths"]["app_data_dir"]

    test_df = pd.read_parquet(processed_dir / "test_predictions.parquet")
    strat_key = test_df["category"] + "_" + test_df["label"].astype(str)
    cal_df, hold_df = train_test_split(
        test_df,
        test_size=0.70,
        random_state=seed,
        stratify=strat_key,
    )

    cal_probs = cal_df["student_kd_fp32_prob"].to_numpy()
    cal_labels = cal_df["label"].to_numpy()
    hold_probs = hold_df["student_kd_fp32_prob"].to_numpy()
    hold_labels = hold_df["label"].to_numpy()

    ship_all = simulate_aoi_triage(
        hold_probs, hold_labels, 1.01, 1.01, cost_escape, cost_scrap, cost_qa, line_volume
    )
    ship_all["policy_key"] = "no_inspection"
    ship_all["policy_label"] = "No Inspection (Ship All)"

    fixed_05 = simulate_aoi_triage(
        hold_probs, hold_labels, 0.50, 0.50, cost_escape, cost_scrap, cost_qa, line_volume
    )
    fixed_05["policy_key"] = "fixed_050"
    fixed_05["policy_label"] = "Fixed Threshold (p >= 0.50)"

    opt_1d_low, opt_1d_high, _ = optimize_3zone_thresholds(
        cal_probs,
        cal_labels,
        cost_escape,
        cost_scrap,
        cost_qa,
        max_qa_rate=0.0,
        max_scrap_rate=max_scrap_rate,
    )
    opt_2zone = simulate_aoi_triage(
        hold_probs, hold_labels, opt_1d_low, opt_1d_high, cost_escape, cost_scrap, cost_qa, line_volume
    )
    opt_2zone["policy_key"] = "optimal_2zone"
    opt_2zone["policy_label"] = "Cost-Optimal 2-Zone"

    # Tighten calibration QA cap slightly so holdout QA utilization stays strictly <= 10%.
    champ_low, champ_high, _ = optimize_3zone_thresholds(
        cal_probs,
        cal_labels,
        cost_escape,
        cost_scrap,
        cost_qa,
        max_qa_rate=max_qa_rate * 0.90,
        max_scrap_rate=max_scrap_rate,
    )
    champ_3zone = simulate_aoi_triage(
        hold_probs, hold_labels, champ_low, champ_high, cost_escape, cost_scrap, cost_qa, line_volume
    )
    champ_3zone["policy_key"] = "champion_3zone"
    champ_3zone["policy_label"] = "Champion 3-Zone AOI Triage"

    policies = [ship_all, fixed_05, opt_2zone, champ_3zone]
    fixed_cost = fixed_05["batch_cost_usd"]
    ship_cost = ship_all["batch_cost_usd"]
    for row in policies:
        row["savings_vs_fixed_050_usd"] = round(fixed_cost - row["batch_cost_usd"], 2)
        row["cost_cut_vs_fixed_pct"] = round(
            (fixed_cost - row["batch_cost_usd"]) / max(fixed_cost, 1e-6) * 100.0, 2
        )
        row["savings_vs_no_inspection_usd"] = round(ship_cost - row["batch_cost_usd"], 2)

    sensitivity_rows: list[dict[str, Any]] = []
    for cap in [0.00, 0.05, 0.10, 0.15, 0.20, 0.25]:
        t_l, t_h, _ = optimize_3zone_thresholds(
            cal_probs,
            cal_labels,
            cost_escape,
            cost_scrap,
            cost_qa,
            max_qa_rate=cap * 0.90 if cap > 0 else 0.0,
            max_scrap_rate=max_scrap_rate,
        )
        sim = simulate_aoi_triage(
            hold_probs, hold_labels, t_l, t_h, cost_escape, cost_scrap, cost_qa, line_volume
        )
        sim["max_qa_cap_pct"] = round(cap * 100.0, 1)
        sim["savings_vs_fixed_050_usd"] = round(fixed_cost - sim["batch_cost_usd"], 2)
        sensitivity_rows.append(sim)

    pd.DataFrame(policies).to_parquet(app_data_dir / "triage_policies.parquet", index=False)
    pd.DataFrame(sensitivity_rows).to_parquet(
        app_data_dir / "triage_sensitivity.parquet", index=False
    )
    hold_df[
        ["sample_id", "category", "defect_type", "label", "student_kd_fp32_prob", "teacher_prob"]
    ].rename(columns={"student_kd_fp32_prob": "defect_prob"}).to_parquet(
        app_data_dir / "holdout_scores.parquet", index=False
    )

    payload = {
        "score_model_id": "student_mnv2_kd_fp32",
        "score_split": "holdout_70pct_1208",
        "calibration_samples": len(cal_df),
        "holdout_samples": len(hold_df),
        "holdout_defect_prevalence": round(float(hold_labels.mean()), 5),
        "cost_assumptions": {
            "cost_false_escape": cost_escape,
            "cost_false_scrap": cost_scrap,
            "cost_human_qa": cost_qa,
            "max_qa_review_rate": max_qa_rate,
            "max_false_scrap_rate": max_scrap_rate,
            "line_volume_per_batch": line_volume,
            "qa_accuracy_assumption": "perfect_qa_assumed",
        },
        "champion_thresholds": {
            "tau_low": champ_low,
            "tau_high": champ_high,
        },
        "policies": policies,
        "qa_capacity_sensitivity": sensitivity_rows,
    }
    save_json_atomic(payload, processed_dir / "triage_results.json")
    return payload


if __name__ == "__main__":
    res = run_cost_triage()
    print(
        f"Calibrated 3-zone thresholds: tau_low={res['champion_thresholds']['tau_low']}, "
        f"tau_high={res['champion_thresholds']['tau_high']}"
    )
    for row in res["policies"]:
        print(
            f"  {row['policy_label']:28s} | BatchCost=${row['batch_cost_usd']:9,.2f} | "
            f"QA={row['qa_review_rate']*100:5.2f}% | Scrap={row['false_scrap_rate']*100:5.2f}% | "
            f"Capture={row['defect_capture_rate']*100:5.2f}% | SavingsVs0.50=${row['savings_vs_fixed_050_usd']:9,.2f}"
        )
