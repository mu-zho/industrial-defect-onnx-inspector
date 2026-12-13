"""DuckDB + Pandera data quality, split-hygiene, and ONNX contract audit."""

from __future__ import annotations

from typing import Any

import duckdb
import pandas as pd
import pandera.pandas as pa
from PIL import Image

from src.inference.engine import DefectONNXInspector
from src.utils.config import PROJECT_ROOT, load_config, load_json_file, save_json_atomic

TEST_PRED_SCHEMA = pa.DataFrameSchema(
    {
        "sample_id": pa.Column(str, unique=True, nullable=False),
        "category": pa.Column(str, nullable=False),
        "defect_type": pa.Column(str, nullable=False),
        "label": pa.Column(int, pa.Check.isin([0, 1]), nullable=False),
        "teacher_prob": pa.Column(float, pa.Check.in_range(0.0, 1.0), nullable=False),
        "student_no_kd_prob": pa.Column(float, pa.Check.in_range(0.0, 1.0), nullable=False),
        "student_kd_fp32_prob": pa.Column(float, pa.Check.in_range(0.0, 1.0), nullable=False),
        "student_kd_int8_prob": pa.Column(float, pa.Check.in_range(0.0, 1.0), nullable=False),
        "luminance_mean": pa.Column(float, pa.Check.in_range(0.0, 1.0), nullable=False),
        "luminance_std": pa.Column(float, pa.Check.in_range(0.0, 1.0), nullable=False),
        "contrast_rms": pa.Column(float, pa.Check.in_range(0.0, 1.0), nullable=False),
        "edge_density": pa.Column(float, pa.Check.ge(0.0), nullable=False),
    },
    strict=False,
)

TRAIN_GOOD_SCHEMA = pa.DataFrameSchema(
    {
        "category": pa.Column(str, nullable=False),
        "luminance_mean": pa.Column(float, pa.Check.in_range(0.0, 1.0), nullable=False),
        "luminance_std": pa.Column(float, pa.Check.in_range(0.0, 1.0), nullable=False),
        "contrast_rms": pa.Column(float, pa.Check.in_range(0.0, 1.0), nullable=False),
        "edge_density": pa.Column(float, pa.Check.ge(0.0), nullable=False),
    },
    strict=False,
)


def run_validation(config: dict[str, Any] | None = None) -> dict[str, Any]:
    """Validate processed parquet tables, curated holdout samples, and all ONNX contracts."""
    cfg = config or load_config()
    processed_dir = PROJECT_ROOT / "data" / "processed"
    models_dir = PROJECT_ROOT / cfg["paths"]["local_models_dir"]
    app_data_dir = PROJECT_ROOT / cfg["paths"]["app_data_dir"]
    samples_dir = app_data_dir / "samples"
    audit_path = PROJECT_ROOT / cfg["paths"]["data_quality_audit"]

    test_df = pd.read_parquet(processed_dir / "test_predictions.parquet")
    train_df = pd.read_parquet(processed_dir / "train_good_stats.parquet")
    colab_meta = load_json_file(processed_dir / "colab_training_metrics.json")

    TEST_PRED_SCHEMA.validate(test_df, lazy=True)
    TRAIN_GOOD_SCHEMA.validate(train_df, lazy=True)

    con = duckdb.connect(database=":memory:")
    con.register("test_tbl", test_df)
    con.register("train_tbl", train_df)

    cat_counts = con.execute(
        """
        SELECT
            t.category,
            COUNT(DISTINCT t.sample_id) AS test_count,
            SUM(t.label) AS defect_count,
            COUNT(DISTINCT t.sample_id) - SUM(t.label) AS good_count
        FROM test_tbl t
        GROUP BY t.category
        ORDER BY t.category
        """
    ).fetchdf()

    train_counts = con.execute(
        """
        SELECT category, COUNT(*) AS train_good_count
        FROM train_tbl
        GROUP BY category
        ORDER BY category
        """
    ).fetchdf()
    con.close()

    expected_cats = sorted(cfg["dataset"]["categories"])
    assert sorted(cat_counts["category"].tolist()) == expected_cats
    assert sorted(train_counts["category"].tolist()) == expected_cats

    # Verify curated samples and binary ground-truth masks decode cleanly.
    manifest = load_json_file(samples_dir / "manifest.json")["samples"]
    good_samples = 0
    defect_samples = 0
    for item in manifest:
        img_path = samples_dir / item["image_file"]
        if not img_path.exists():
            raise FileNotFoundError(f"Missing sample image: {img_path}")
        with Image.open(img_path) as im:
            assert im.size == (256, 256)
        if int(item["label"]) == 1:
            defect_samples += 1
            mask_path = samples_dir / item["mask_file"]
            if not mask_path.exists():
                raise FileNotFoundError(f"Missing ground-truth mask: {mask_path}")
            with Image.open(mask_path) as mk:
                assert mk.size == (64, 64)
        else:
            good_samples += 1

    # Verify ONNX I/O contract across all 6 artifacts.
    expected_onnx = [
        models_dir / "teacher_wrn50_fp32.onnx",
        models_dir / "student_mnv2_no_kd_fp32.onnx",
        models_dir / "student_mnv2_kd_fp32.onnx",
        models_dir / "student_mnv2_kd_naive_int8.onnx",
        models_dir / "student_mnv2_kd_a16w8.onnx",
        app_data_dir / "champion_mixed_int8.onnx",
    ]
    onnx_audit: dict[str, dict[str, Any]] = {}
    for model_path in expected_onnx:
        DefectONNXInspector(model_path)
        onnx_audit[model_path.name] = {
            "exists": True,
            "size_mb": round(model_path.stat().st_size / (1024 ** 2), 4),
            "io_contract_verified": True,
        }

    merged_cats = train_counts.merge(cat_counts, on="category", how="inner")
    audit_payload = {
        "dataset": colab_meta["dataset"],
        "pandera_schemas_passed": 2,
        "null_count_test_predictions": int(test_df.isna().sum().sum()),
        "null_count_train_good_stats": int(train_df.isna().sum().sum()),
        "curated_samples": {
            "total": len(manifest),
            "good": good_samples,
            "defect": defect_samples,
        },
        "category_breakdown": merged_cats.to_dict(orient="records"),
        "onnx_contracts": onnx_audit,
        "status": "passed",
    }
    save_json_atomic(audit_payload, audit_path)
    return audit_payload


if __name__ == "__main__":
    result = run_validation()
    print(
        f"Validation passed: {result['dataset']['train_good_images']} train/good, "
        f"{result['dataset']['test_total_images']} test, "
        f"{result['curated_samples']['total']} curated samples."
    )
