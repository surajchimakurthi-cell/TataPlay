from pathlib import Path
import sqlite3
import pandas as pd

CUTOFF_DATE = "2026-03-31"

# Columns that leak April 2026 outcome or post-cutoff events
LEAKAGE_COLUMNS = {
    "closure_request_logged",
    "next_cycle_recharge_inr",
}


def build_feature_table(
    db_path: Path = Path("data/processed/copilot.db"),
    cutoff_date: str = CUTOFF_DATE,
) -> pd.DataFrame:
    conn = sqlite3.connect(db_path)
    try:
        subs = pd.read_sql_query("SELECT * FROM subscribers", conn)
        plans = pd.read_sql_query("SELECT * FROM plans", conn)
        recharges = pd.read_sql_query(
            """
            SELECT recharge_id, subscriber_id, recharge_date, amount_inr, status, channel
            FROM recharges
            WHERE recharge_date <= ?
            """,
            conn,
            params=(cutoff_date,),
        )
    finally:
        conn.close()

    # Safety assertion: confirm zero post-cutoff recharge records
    if not recharges.empty:
        assert recharges["recharge_date"].max() <= cutoff_date, "Post-cutoff recharge leakage detected"

    cutoff_ts = pd.Timestamp(cutoff_date)
    recharges["recharge_ts"] = pd.to_datetime(recharges["recharge_date"])

    # Aggregate recharge behavior strictly prior to cutoff
    total_attempts = recharges.groupby("subscriber_id").size().rename("recharge_attempts_6m")
    failed_count = (
        recharges[recharges["status"] == "failed"]
        .groupby("subscriber_id")
        .size()
        .rename("failed_recharges_6m")
    )
    pending_count = (
        recharges[recharges["status"] == "pending"]
        .groupby("subscriber_id")
        .size()
        .rename("pending_recharges_6m")
    )
    success_recharges = recharges[recharges["status"] == "success"]
    success_count = (
        success_recharges.groupby("subscriber_id").size().rename("success_recharges_6m")
    )
    last_success_ts = (
        success_recharges.groupby("subscriber_id")["recharge_ts"]
        .max()
        .rename("last_success_ts")
    )

    df = subs.merge(plans[["plan_id", "monthly_price_inr", "hd_included", "channel_count"]], on="plan_id", how="left")
    df = df.merge(total_attempts, on="subscriber_id", how="left")
    df = df.merge(failed_count, on="subscriber_id", how="left")
    df = df.merge(pending_count, on="subscriber_id", how="left")
    df = df.merge(success_count, on="subscriber_id", how="left")
    df = df.merge(last_success_ts, on="subscriber_id", how="left")

    for count_col in (
        "recharge_attempts_6m",
        "failed_recharges_6m",
        "pending_recharges_6m",
        "success_recharges_6m",
    ):
        df[count_col] = df[count_col].fillna(0).astype(int)

    # Subscribers with no successful recharge before cutoff get 40-day fallback recency
    df["days_since_last_success"] = (
        (cutoff_ts - df["last_success_ts"]).dt.days.fillna(40).astype(int)
    )
    df["failed_recharge_rate"] = (
        df["failed_recharges_6m"] / df["recharge_attempts_6m"].clip(lower=1)
    ).round(4)
    df["hd_share"] = (
        df["hd_hours_per_week"] / df["hours_watched_per_week"].clip(lower=0.1)
    ).round(4)

    # Drop raw timestamp helper and explicit leakage columns
    cols_to_drop = [c for c in ("last_success_ts", *LEAKAGE_COLUMNS) if c in df.columns]
    df = df.drop(columns=cols_to_drop)

    # Final leakage guard
    assert not (set(df.columns) & LEAKAGE_COLUMNS), "Leakage columns remained in feature table"
    return df


if __name__ == "__main__":
    features_df = build_feature_table()
    print(f"Built feature table: rows={len(features_df)}, cols={len(features_df.columns)}")
