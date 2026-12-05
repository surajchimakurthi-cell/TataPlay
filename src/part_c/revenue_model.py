from dataclasses import dataclass
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import KFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

REVENUE_CAT_COLS = ["city", "plan_id", "payment_mode", "auto_renew", "segment_name"]
REVENUE_NUM_COLS = [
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
    "success_recharges_6m",
    "days_since_last_success",
    "failed_recharge_rate",
    "hd_share",
]


@dataclass
class RevenueModelResult:
    predicted_next_cycle_inr: np.ndarray
    cv_mae_inr: float
    cv_r2: float
    historical_total_inr: float
    predicted_total_inr: float


def _build_revenue_pipeline() -> Pipeline:
    preprocessor = ColumnTransformer(
        transformers=[
            (
                "num",
                SimpleImputer(strategy="median"),
                REVENUE_NUM_COLS,
            ),
            (
                "cat",
                Pipeline([
                    ("imputer", SimpleImputer(strategy="most_frequent")),
                    ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
                ]),
                REVENUE_CAT_COLS,
            ),
        ]
    )
    return Pipeline(
        steps=[
            ("prep", preprocessor),
            ("reg", HistGradientBoostingRegressor(max_depth=6, learning_rate=0.05, max_iter=200, random_state=42)),
        ]
    )


def predict_next_cycle_revenue(df: pd.DataFrame) -> RevenueModelResult:
    train_mask = (
        df["next_cycle_recharge_inr"].notna()
        & (pd.to_numeric(df["next_cycle_recharge_inr"], errors="coerce") > 0)
    )
    train_df = df[train_mask].copy()
    if len(train_df) < 50:
        raise ValueError("Not enough observed next_cycle_recharge_inr rows to train revenue model")

    X_train = train_df[REVENUE_CAT_COLS + REVENUE_NUM_COLS]
    y_train = pd.to_numeric(train_df["next_cycle_recharge_inr"], errors="coerce").to_numpy(dtype=float)

    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    oof_preds = np.zeros(len(train_df), dtype=float)
    for tr_idx, va_idx in kf.split(X_train):
        pipe = _build_revenue_pipeline()
        pipe.fit(X_train.iloc[tr_idx], y_train[tr_idx])
        oof_preds[va_idx] = pipe.predict(X_train.iloc[va_idx])

    cv_mae = float(mean_absolute_error(y_train, oof_preds))
    cv_r2 = float(r2_score(y_train, oof_preds))

    # Fit final regressor on all observed next-cycle rows and score all subscribers
    full_pipe = _build_revenue_pipeline()
    full_pipe.fit(X_train, y_train)
    all_preds = full_pipe.predict(df[REVENUE_CAT_COLS + REVENUE_NUM_COLS])
    all_preds = np.clip(all_preds, 0.0, None)

    hist_total = float(pd.to_numeric(df["monthly_recharge_inr"], errors="coerce").fillna(0).sum())
    pred_total = float(np.sum(all_preds))

    return RevenueModelResult(
        predicted_next_cycle_inr=np.round(all_preds, 2),
        cv_mae_inr=round(cv_mae, 2),
        cv_r2=round(cv_r2, 4),
        historical_total_inr=round(hist_total, 2),
        predicted_total_inr=round(pred_total, 2),
    )
