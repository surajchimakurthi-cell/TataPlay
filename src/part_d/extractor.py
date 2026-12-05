from pathlib import Path
import re
from typing import Literal, TypedDict
import pandas as pd

from src.part_d_copilot.classifier import classify_ticket

UrgencyLevel = Literal["low", "medium", "high"]
VALID_URGENCIES: set[str] = {"low", "medium", "high"}


class ExtractedTicket(TypedDict):
    ticket_id: str
    subscriber_id: str
    issue_type: str
    urgency: UrgencyLevel
    mentioned_amount_inr: int | None
    mentioned_plan: str | None
    requested_action: str
    is_readable: bool


def _validate_extracted(item: ExtractedTicket) -> ExtractedTicket:
    if not item["ticket_id"] or not item["subscriber_id"]:
        raise ValueError("Missing ticket_id or subscriber_id in extracted payload")
    if item["urgency"] not in VALID_URGENCIES:
        raise ValueError(f"Invalid urgency value: {item['urgency']}")
    amt = item["mentioned_amount_inr"]
    if amt is not None and (not isinstance(amt, int) or amt <= 0):
        raise ValueError(f"Invalid mentioned_amount_inr: {amt}")
    return item


def extract_ticket_fields(ticket_id: str, subscriber_id: str, text: str) -> ExtractedTicket:
    cleaned = (text or "").strip()
    cls = classify_ticket(ticket_id=ticket_id, subscriber_id=subscriber_id, text=cleaned)
    lower = cleaned.lower()

    is_readable = cls["category"] != "unknown"

    amount_match = re.search(r"\b(?:inr|rs\.?|₹)\s*(\d{2,5})\b", lower)
    mentioned_amount = int(amount_match.group(1)) if amount_match else None

    plan_match = re.search(
        r"\b(basic lite|basic|standard hd|standard|premium plus|premium)\b",
        lower,
    )
    mentioned_plan = plan_match.group(1).title() if plan_match else None

    if any(w in lower for w in ("urgent", "immediately", "third time", "no signal", "charged twice", "deducted")):
        urgency: UrgencyLevel = "high"
    elif any(w in lower for w in ("cancel", "close", "refund", "buffering", "error")):
        urgency = "medium"
    else:
        urgency = "low"

    action_map = {
        "billing": "verify_payment_and_refund_or_credit",
        "signal": "run_box_refresh_or_schedule_visit",
        "plan_change": "process_plan_or_addon_update",
        "cancellation": "trigger_retention_review_and_closure_flow",
        "unknown": "route_to_manual_triage",
    }

    payload = ExtractedTicket(
        ticket_id=ticket_id,
        subscriber_id=subscriber_id,
        issue_type=cls["category"],
        urgency=urgency,
        mentioned_amount_inr=mentioned_amount,
        mentioned_plan=mentioned_plan,
        requested_action=action_map[cls["category"]],
        is_readable=is_readable,
    )
    return _validate_extracted(payload)


def run_ticket_extractor(
    tickets_path: Path = Path("data/raw/tickets.csv"),
    output_path: Path = Path("data/interim/extracted_tickets.csv"),
) -> pd.DataFrame:
    tickets_df = pd.read_csv(tickets_path)
    extracted_rows = [
        extract_ticket_fields(
            ticket_id=str(r["ticket_id"]),
            subscriber_id=str(r["subscriber_id"]),
            text=str(r.get("text", "")),
        )
        for _, r in tickets_df.iterrows()
    ]
    out_df = pd.DataFrame(extracted_rows)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(output_path, index=False)
    return out_df


if __name__ == "__main__":
    df_ext = run_ticket_extractor()
    print(f"Extracted {len(df_ext)} tickets; readable={df_ext['is_readable'].sum()}")
