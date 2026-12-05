from dataclasses import dataclass, asdict
import json
from pathlib import Path
import sqlite3
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.part_b_churn.features import build_feature_table
from src.part_b_churn.threshold import find_cost_optimal_threshold

CATEGORICAL_COLS = ["city", "plan_id", "payment_mode", "auto_renew"]
NUMERIC_COLS = [
    "tenure_months",
    "age",
    "add_on_count",
    "monthly_recharge_inr",
    "hours_watched_per_week",
    "hd_hours_per_week",
    "sports_hours_per_week",
    "channels_watched",
    "support_calls_90d",
    "monthly_price_inr",
    "hd_included",
    "channel_count",
    "recharge_attempts_6m",
    "failed_recharges_6m",
    "pending_recharges_6m",
    "success_recharges_6m",
    "days_since_last_success",
    "failed_recharge_rate",
    "hd_share",
]


@dataclass
class PartBCheckpoint:
    total_scored_subscribers: int
    actual_churn_rate: float
    cv_roc_auc_mean: float
    cv_roc_auc_std: float
    cv_pr_auc_mean: float
    cv_pr_auc_std: float
    optimal_threshold: float
    expected_net_value_inr: float
    high_risk_count: int
    medium_risk_count: int
    low_risk_count: int


def make_model_pipeline() -> Pipeline:
    preprocessor = ColumnTransformer(
        transformers=[
            (
                "num",
                Pipeline([
                    ("imputer", SimpleImputer(strategy="median")),
                    ("scaler", StandardScaler()),
                ]),
                NUMERIC_COLS,
            ),
            (
                "cat",
                Pipeline([
                    ("imputer", SimpleImputer(strategy="most_frequent")),
                    ("encoder", OneHotEncoder(handle_unknown="ignore")),
                ]),
                CATEGORICAL_COLS,
            ),
        ]
    )
    return Pipeline(
        steps=[
            ("prep", preprocessor),
            ("clf", LogisticRegression(max_iter=1000, random_state=42)),
        ]
    )


def assign_risk_band(prob: float, high_threshold: float) -> str:
    if prob >= high_threshold:
        return "High"
    if prob >= high_threshold * 0.6:
        return "Medium"
    return "Low"


def run_part_b(
    db_path: Path = Path("data/processed/copilot.db"),
    interim_dir: Path = Path("data/interim"),
) -> PartBCheckpoint:
    df = build_feature_table(db_path=db_path)
    X = df[CATEGORICAL_COLS + NUMERIC_COLS]
    y = df["churned"].astype(int).to_numpy()
    monthly_rev = df["monthly_recharge_inr"].astype(float).to_numpy()

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    oof_probs = np.zeros(len(df), dtype=float)
    roc_scores, pr_scores = [], []

    for train_idx, val_idx in skf.split(X, y):
        pipe = make_model_pipeline()
        pipe.fit(X.iloc[train_idx], y[train_idx])
        val_probs = pipe.predict_proba(X.iloc[val_idx])[:, 1]
        oof_probs[val_idx] = val_probs
        roc_scores.append(roc_auc_score(y[val_idx], val_probs))
        pr_scores.append(average_precision_score(y[val_idx], val_probs))

    decision = find_cost_optimal_threshold(
        y_true=y,
        y_prob=oof_probs,
        monthly_revenue=monthly_rev,
    )

    predictions_df = pd.DataFrame(
        {
            "subscriber_id": df["subscriber_id"],
            "churn_probability": np.round(oof_probs, 4),
            "churn_alert": (oof_probs >= decision.best_threshold).astype(int),
            "churn_risk_band": [
                assign_risk_band(p, decision.best_threshold) for p in oof_probs
            ],
            "failed_recharges_6m": df["failed_recharges_6m"],
        }
    )

    conn = sqlite3.connect(db_path)
    try:
        predictions_df.to_sql("churn_predictions", conn, if_exists="replace", index=False)
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_churn_pred_sub_id ON churn_predictions(subscriber_id);"
        )
        conn.commit()
    finally:
        conn.close()

    band_counts = predictions_df["churn_risk_band"].value_counts().to_dict()
    checkpoint = PartBCheckpoint(
        total_scored_subscribers=int(len(predictions_df)),
        actual_churn_rate=round(float(y.mean()), 4),
        cv_roc_auc_mean=round(float(np.mean(roc_scores)), 4),
        cv_roc_auc_std=round(float(np.std(roc_scores)), 4),
        cv_pr_auc_mean=round(float(np.mean(pr_scores)), 4),
        cv_pr_auc_std=round(float(np.std(pr_scores)), 4),
        optimal_threshold=decision.best_threshold,
        expected_net_value_inr=decision.expected_net_value_inr,
        high_risk_count=int(band_counts.get("High", 0)),
        medium_risk_count=int(band_counts.get("Medium", 0)),
        low_risk_count=int(band_counts.get("Low", 0)),
    )

    interim_dir.mkdir(parents=True, exist_ok=True)
    (interim_dir / "part_b_checkpoint.json").write_text(
        json.dumps(asdict(checkpoint), indent=2), encoding="utf-8"
    )
    return checkpoint


if __name__ == "__main__":
    cp = run_part_b()
    print("Part B checkpoint passed:", cp)
