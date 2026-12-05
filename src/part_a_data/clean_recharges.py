from dataclasses import dataclass
import pandas as pd


@dataclass
class RechargeCleanResult:
    clean_df: pd.DataFrame
    orphan_df: pd.DataFrame
    raw_count: int
    clean_count: int
    dropped_count: int
    orphan_count: int
    total_amount: float


def clean_recharges(
    raw_df: pd.DataFrame,
    valid_subscriber_ids: set[str],
) -> RechargeCleanResult:
    raw_count = len(raw_df)
    df = raw_df.copy()

    df.columns = [col.strip().lower() for col in df.columns]

    for required in ("subscriber_id", "amount"):
        if required not in df.columns:
            raise ValueError(f"Missing required column: {required}")

    df["subscriber_id"] = df["subscriber_id"].astype(str).str.strip()

    cleaned_amount = (
        df["amount"]
        .astype(str)
        .str.replace(r"[₹,\s]", "", regex=True)
    )
    df["amount"] = pd.to_numeric(cleaned_amount, errors="coerce")

    for date_col in ("recharge_date", "payment_date", "transaction_date", "created_at"):
        if date_col in df.columns:
            df[date_col] = pd.to_datetime(df[date_col], errors="coerce")
            df = df.dropna(subset=[date_col])
            break

    df = df.dropna(subset=["subscriber_id", "amount"])
    df = df[(df["subscriber_id"] != "") & (df["amount"] > 0)]

    dedup_subset = [
        c for c in ("recharge_id", "subscriber_id", "recharge_date", "payment_date", "amount")
        if c in df.columns
    ]
    if dedup_subset:
        df = df.drop_duplicates(subset=dedup_subset, keep="first")

    is_valid_sub = df["subscriber_id"].isin(valid_subscriber_ids)
    orphan_df = df[~is_valid_sub].copy().reset_index(drop=True)
    clean_df = df[is_valid_sub].copy().reset_index(drop=True)

    # Convert timestamps to ISO strings for clean SQLite storage
    for col in clean_df.select_dtypes(include=["datetime64[ns]", "datetimetz"]).columns:
        clean_df[col] = clean_df[col].dt.strftime("%Y-%m-%d %H:%M:%S")
    for col in orphan_df.select_dtypes(include=["datetime64[ns]", "datetimetz"]).columns:
        orphan_df[col] = orphan_df[col].dt.strftime("%Y-%m-%d %H:%M:%S")

    clean_count = len(clean_df)
    orphan_count = len(orphan_df)
    dropped_count = raw_count - clean_count - orphan_count
    total_amount = float(clean_df["amount"].sum()) if clean_count > 0 else 0.0

    return RechargeCleanResult(
        clean_df=clean_df,
        orphan_df=orphan_df,
        raw_count=raw_count,
        clean_count=clean_count,
        dropped_count=dropped_count,
        orphan_count=orphan_count,
        total_amount=round(total_amount, 2),
    )
