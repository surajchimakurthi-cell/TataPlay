from dataclasses import dataclass, asdict
import json
from pathlib import Path
from typing import Any
import pandas as pd


@dataclass
class RawIngestionResult:
    subscribers_df: pd.DataFrame
    recharges_df: pd.DataFrame
    audit_report: dict[str, Any]


def _profile_dataframe(df: pd.DataFrame, name: str, path: Path) -> dict[str, Any]:
    null_counts = {col: int(cnt) for col, cnt in df.isna().sum().items() if cnt > 0}
    return {
        "name": name,
        "source_path": str(path),
        "row_count": int(len(df)),
        "column_count": int(len(df.columns)),
        "columns": [str(col) for col in df.columns],
        "non_null_null_counts": null_counts,
        "duplicate_rows": int(df.duplicated().sum()),
    }


def _find_csv(raw_dir: Path, expected_name: str, fallback_keyword: str) -> Path:
    exact_path = raw_dir / expected_name
    if exact_path.exists():
        return exact_path

    matches = sorted(raw_dir.glob(f"*{fallback_keyword}*.csv"))
    if matches:
        return matches[0]

    raise FileNotFoundError(
        f"Could not find {expected_name} or any *{fallback_keyword}*.csv in {raw_dir}"
    )


def ingest_raw_data(
    raw_dir: Path = Path("data/raw"),
    interim_dir: Path = Path("data/interim"),
    save_audit: bool = True,
) -> RawIngestionResult:
    subscribers_path = _find_csv(raw_dir, "subscribers.csv", "subscriber")
    recharges_path = _find_csv(raw_dir, "recharges.csv", "recharge")

    # Read as strings first so messy IDs, currencies, and dates are not silently mangled
    subscribers_df = pd.read_csv(subscribers_path, dtype=str, keep_default_na=False)
    recharges_df = pd.read_csv(recharges_path, dtype=str, keep_default_na=False)

    # Normalize empty strings and literal null tokens to pd.NA for accurate profiling
    null_tokens = {"", "na", "n/a", "nan", "none", "null"}
    for df in (subscribers_df, recharges_df):
        for col in df.columns:
            cleaned_col = df[col].str.strip()
            df[col] = cleaned_col.where(~cleaned_col.str.lower().isin(null_tokens), pd.NA)

    audit_report = {
        "subscribers": _profile_dataframe(subscribers_df, "subscribers", subscribers_path),
        "recharges": _profile_dataframe(recharges_df, "recharges", recharges_path),
    }

    if save_audit:
        interim_dir.mkdir(parents=True, exist_ok=True)
        audit_path = interim_dir / "raw_audit.json"
        audit_path.write_text(json.dumps(audit_report, indent=2), encoding="utf-8")

    return RawIngestionResult(
        subscribers_df=subscribers_df,
        recharges_df=recharges_df,
        audit_report=audit_report,
    )


if __name__ == "__main__":
    result = ingest_raw_data()
    print(json.dumps(result.audit_report, indent=2))
