from dataclasses import dataclass, asdict
import json
from pathlib import Path
import sqlite3
import numpy as np
import pandas as pd

from src.part_b_churn.features import build_feature_table
from src.part_c_segments_revenue.revenue_model import predict_next_cycle_revenue
from src.part_c_segments_revenue.segments import assign_subscriber_segments


@dataclass
class PartCCheckpoint:
    total_subscribers: int
    segment_count: int
    revenue_cv_mae_inr: float
    revenue_cv_r2: float
    historical_monthly_revenue_inr: float
    predicted_next_cycle_revenue_inr: float
    total_expected_revenue_at_risk_inr: float
    top_100_revenue_at_risk_inr: float
    high_risk_eligible_count: int


def _compute_save_feasibility(df: pd.DataFrame) -> np.ndarray:
    """
    Higher weight when engagement is moderate/high and payment failures are not chronic.
    """
    base = np.where(df["churn_risk_band"] == "High", 0.45, np.where(df["churn_risk_band"] == "Medium", 0.25, 0.10))
    penalty = np.where(df["failed_recharges_6m"] >= 3, -0.15, 0.0)
    engagement_boost = np.where(df["hours_watched_per_week"] >= 15.0, 0.08, 0.0)
    return np.clip(base + penalty + engagement_boost, 0.05, 0.70)


def run_part_c(
    db_path: Path = Path("data/processed/copilot.db"),
    interim_dir: Path = Path("data/interim"),
) -> PartCCheckpoint:
    features_df = build_feature_table(db_path=db_path)

    conn = sqlite3.connect(db_path)
    try:
        preds_df = pd.read_sql_query(
            """
            SELECT subscriber_id, churn_probability, churn_alert, churn_risk_band
            FROM churn_predictions
            """,
            conn,
        )
    finally:
        conn.close()

    merged = features_df.merge(preds_df, on="subscriber_id", how="inner")
    if len(merged) != len(features_df):
        raise ValueError("Mismatch between feature table and churn_predictions row counts")

    seg_result = assign_subscriber_segments(merged)
    df = seg_result.df

    rev_result = predict_next_cycle_revenue(df)
    df["predicted_next_cycle_inr"] = rev_result.predicted_next_cycle_inr
    df["expected_revenue_at_risk_inr"] = np.round(
        df["churn_probability"].astype(float) * df["predicted_next_cycle_inr"].astype(float),
        2,
    )
    df["save_feasibility"] = np.round(_compute_save_feasibility(df), 3)
    df["weighted_save_value_inr"] = np.round(
        df["expected_revenue_at_risk_inr"] * df["save_feasibility"],
        2,
    )

    df = df.sort_values(
        by=["expected_revenue_at_risk_inr", "churn_probability"],
        ascending=[False, False],
    ).reset_index(drop=True)
    df["risk_rank"] = df.index + 1

    output_cols = [
        "risk_rank",
        "subscriber_id",
        "city",
        "plan_id",
        "tenure_months",
        "auto_renew",
        "segment_name",
        "churn_probability",
        "churn_alert",
        "churn_risk_band",
        "failed_recharges_6m",
        "monthly_recharge_inr",
        "predicted_next_cycle_inr",
        "expected_revenue_at_risk_inr",
        "save_feasibility",
        "weighted_save_value_inr",
    ]
    ranked_df = df[output_cols].copy()

    conn = sqlite3.connect(db_path)
    try:
        ranked_df.to_sql("subscriber_risk_scores", conn, if_exists="replace", index=False)
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_risk_scores_sub_id ON subscriber_risk_scores(subscriber_id);"
        )
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_risk_scores_rank ON subscriber_risk_scores(risk_rank);"
        )
        conn.commit()
    finally:
        conn.close()

    interim_dir.mkdir(parents=True, exist_ok=True)
    ranked_df.to_csv(interim_dir / "revenue_at_risk_queue.csv", index=False)
    seg_result.profile_summary.to_csv(interim_dir / "segment_profiles.csv", index=False)

    high_risk_eligible = int(
        ((ranked_df["churn_risk_band"] == "High") | (ranked_df["churn_alert"] == 1)).sum()
    )
    checkpoint = PartCCheckpoint(
        total_subscribers=int(len(ranked_df)),
        segment_count=int(ranked_df["segment_name"].nunique()),
        revenue_cv_mae_inr=rev_result.cv_mae_inr,
        revenue_cv_r2=rev_result.cv_r2,
        historical_monthly_revenue_inr=rev_result.historical_total_inr,
        predicted_next_cycle_revenue_inr=rev_result.predicted_total_inr,
        total_expected_revenue_at_risk_inr=round(
            float(ranked_df["expected_revenue_at_risk_inr"].sum()), 2
        ),
        top_100_revenue_at_risk_inr=round(
            float(ranked_df.head(100)["expected_revenue_at_risk_inr"].sum()), 2
        ),
        high_risk_eligible_count=high_risk_eligible,
    )
    (interim_dir / "part_c_checkpoint.json").write_text(
        json.dumps(asdict(checkpoint), indent=2), encoding="utf-8"
    )
    return checkpoint


if __name__ == "__main__":
    cp = run_part_c()
    print("Part C checkpoint passed:", cp)
