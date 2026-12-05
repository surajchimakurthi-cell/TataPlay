from dataclasses import dataclass
import pandas as pd


@dataclass
class SubscriberCleanResult:
    df: pd.DataFrame
    raw_count: int
    clean_count: int
    dropped_count: int


def clean_subscribers(raw_df: pd.DataFrame) -> SubscriberCleanResult:
    raw_count = len(raw_df)
    df = raw_df.copy()

    df.columns = [col.strip().lower() for col in df.columns]

    if "subscriber_id" not in df.columns:
        raise ValueError("Missing required column: subscriber_id")

    df["subscriber_id"] = df["subscriber_id"].astype(str).str.strip()
    df = df[df["subscriber_id"] != "" & df["subscriber_id"].notna()]

    for col in df.select_dtypes(include="object").columns:
        df[col] = df[col].astype(str).str.strip()
        df.loc[df[col].str.lower().isin({"", "nan", "none", "null"}), col] = pd.NA

    for date_col in ("signup_date", "activation_date", "created_at"):
        if date_col in df.columns:
            df[date_col] = pd.to_datetime(df[date_col], errors="coerce")

    # Keep the latest record per subscriber_id when duplicates exist
    sort_cols = [c for c in ("activation_date", "signup_date", "created_at") if c in df.columns]
    if sort_cols:
        df = df.sort_values(by=sort_cols, ascending=True, na_position="first")

    df = df.drop_duplicates(subset=["subscriber_id"], keep="last").reset_index(drop=True)

    clean_count = len(df)
    dropped_count = raw_count - clean_count
    return SubscriberCleanResult(
        df=df,
        raw_count=raw_count,
        clean_count=clean_count,
        dropped_count=dropped_count,
    )
