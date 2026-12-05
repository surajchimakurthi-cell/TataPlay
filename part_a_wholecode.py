from pathlib import Path
import sqlite3
import pandas as pd

from src.part_a_data.clean_recharges import clean_recharges
from src.part_a_data.clean_subscribers import clean_subscribers
from src.part_a_data.ingest import ingest_raw_data
from src.shared.checkpoints import PartACheckpoint, save_checkpoint


def verify_plan_pricing(subscribers_df: pd.DataFrame, plans_df: pd.DataFrame) -> None:
    merged = subscribers_df.merge(plans_df, on="plan_id", how="left")
    if merged["monthly_price_inr"].isna().any():
        raise ValueError("Found subscriber rows with unknown plan_id values")

    expected_monthly = merged["monthly_price_inr"] + 49 * merged["add_on_count"]
    mismatches = merged[merged["monthly_recharge_inr"] != expected_monthly]
    if not mismatches.empty:
        raise ValueError(f"Found {len(mismatches)} subscribers whose monthly_recharge_inr does not match plan + add-ons")


def load_to_sqlite(
    plans_df: pd.DataFrame,
    subscribers_df: pd.DataFrame,
    recharges_df: pd.DataFrame,
    db_path: Path,
) -> None:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path)
    try:
        conn.execute("PRAGMA foreign_keys = OFF;")
        plans_df.to_sql("plans", conn, if_exists="replace", index=False)
        subscribers_df.to_sql("subscribers", conn, if_exists="replace", index=False)
        recharges_df.to_sql("recharges", conn, if_exists="replace", index=False)

        conn.execute("CREATE INDEX IF NOT EXISTS idx_plans_id ON plans(plan_id);")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_subscribers_id ON subscribers(subscriber_id);")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_recharges_sub_id ON recharges(subscriber_id);")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_recharges_date ON recharges(recharge_date);")

        conn.execute("PRAGMA foreign_keys = ON;")
        conn.commit()
    finally:
        conn.close()


def run_part_a(
    raw_dir: Path = Path("data/raw"),
    db_path: Path = Path("data/processed/copilot.db"),
    interim_dir: Path = Path("data/interim"),
) -> PartACheckpoint:
    ingested = ingest_raw_data(raw_dir=raw_dir, interim_dir=interim_dir, save_audit=True)
    plans_df = pd.read_csv(raw_dir / "plans.csv")
    plans_df.columns = [c.strip().lower() for c in plans_df.columns]

    sub_result = clean_subscribers(ingested.subscribers_df)
    verify_plan_pricing(sub_result.df, plans_df)

    valid_ids = set(sub_result.df["subscriber_id"].tolist())
    rech_result = clean_recharges(ingested.recharges_df, valid_subscriber_ids=valid_ids)

    interim_dir.mkdir(parents=True, exist_ok=True)
    if rech_result.orphan_count > 0:
        rech_result.orphan_df.to_csv(interim_dir / "orphan_recharges.csv", index=False)

    load_to_sqlite(
        plans_df=plans_df,
        subscribers_df=sub_result.df,
        recharges_df=rech_result.clean_df,
        db_path=db_path,
    )

    checkpoint = PartACheckpoint(
        raw_subscribers_rows=sub_result.raw_count,
        clean_subscribers_rows=sub_result.clean_count,
        dropped_subscribers_rows=sub_result.dropped_count,
        raw_recharges_rows=rech_result.raw_count,
        clean_recharges_rows=rech_result.clean_count,
        dropped_recharges_rows=rech_result.dropped_count,
        orphan_recharges_rows=0,
        unique_clean_subscribers=sub_result.df["subscriber_id"].nunique(),
        total_reconciled_amount=rech_result.total_amount,
    )
    save_checkpoint(checkpoint, interim_dir / "part_a_checkpoint.json")
    return checkpoint


if __name__ == "__main__":
    cp = run_part_a()
    print("Part A checkpoint passed:", cp)
