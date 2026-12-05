from pathlib import Path
import sqlite3
import pandas as pd

from src.part_d_copilot.extractor import extract_ticket_fields
from src.part_d_copilot.policy_rag import PolicyRAGAssistant


def _select_retention_rule(
    risk_band: str,
    tenure_months: int,
    failed_recharges_6m: int,
    rag: PolicyRAGAssistant,
) -> str:
    if risk_band != "High":
        policy = rag.answer_question("When are retention offers made to subscribers?")
        return f"Standard monitoring (churn risk band is {risk_band}). {policy.answer}"

    if failed_recharges_6m >= 3:
        policy = rag.answer_question("What does a High risk subscriber with 3 or more failed recharges get?")
        return f"Offer path: Auto-renew setup call + 7-day grace extension. {policy.answer}"

    if tenure_months >= 12:
        policy = rag.answer_question("Which discount does a long-term subscriber who is likely to leave get?")
        return f"Offer path: 15% loyalty discount on next 3 recharges. {policy.answer}"

    policy = rag.answer_question("What offer does a High risk subscriber with tenure below 12 months get?")
    return f"Offer path: Free add-on pack for 2 months. {policy.answer}"


def build_retention_brief(
    subscriber_id: str,
    db_path: Path = Path("data/processed/copilot.db"),
    tickets_path: Path = Path("data/raw/tickets.csv"),
) -> str:
    conn = sqlite3.connect(db_path)
    try:
        sub_row = pd.read_sql_query(
            """
            SELECT s.*, p.plan_name, p.monthly_price_inr,
                   r.churn_probability, r.churn_alert, r.churn_risk_band,
                   r.segment_name, r.predicted_next_cycle_inr,
                   r.expected_revenue_at_risk_inr, r.risk_rank, r.save_feasibility
            FROM subscribers s
            LEFT JOIN plans p ON s.plan_id = p.plan_id
            LEFT JOIN subscriber_risk_scores r ON s.subscriber_id = r.subscriber_id
            WHERE s.subscriber_id = ?
            """,
            conn,
            params=(subscriber_id,),
        )
        rech_summary = pd.read_sql_query(
            """
            SELECT COUNT(*) AS total_recharges,
                   SUM(CASE WHEN status = 'failed' THEN 1 ELSE 0 END) AS failed_recharges,
                   MAX(recharge_date) AS last_recharge_date
            FROM recharges
            WHERE subscriber_id = ?
            """,
            conn,
            params=(subscriber_id,),
        )
    finally:
        conn.close()

    if sub_row.empty:
        raise ValueError(f"Subscriber {subscriber_id} not found in database")

    s = sub_row.iloc[0]
    rc = rech_summary.iloc[0]

    recent_ticket_line = "No recent support ticket on file."
    if tickets_path.exists():
        t_df = pd.read_csv(tickets_path)
        sub_tickets = t_df[t_df["subscriber_id"] == subscriber_id]
        if not sub_tickets.empty:
            t_last = sub_tickets.iloc[-1]
            ext = extract_ticket_fields(
                ticket_id=str(t_last["ticket_id"]),
                subscriber_id=subscriber_id,
                text=str(t_last.get("text", "")),
            )
            recent_ticket_line = (
                f"{ext['ticket_id']} ({ext['issue_type']}, urgency={ext['urgency']}, "
                f"action={ext['requested_action']}): \"{t_last['text']}\""
            )

    rag = PolicyRAGAssistant()
    tenure = int(s["tenure_months"]) if pd.notna(s["tenure_months"]) else 0
    failed_6m = int(rc["failed_recharges"]) if pd.notna(rc["failed_recharges"]) else 0
    risk_band = str(s["churn_risk_band"]) if pd.notna(s["churn_risk_band"]) else "Low"

    policy_guidance = _select_retention_rule(
        risk_band=risk_band,
        tenure_months=tenure,
        failed_recharges_6m=failed_6m,
        rag=rag,
    )

    brief = "\n".join(
        [
            f"# Retention Brief: {subscriber_id} ({s.get('city', 'Unknown')})",
            f"- **Part A (Account & Recharges):** Plan {s.get('plan_id')} ({s.get('plan_name', 'N/A')}), "
            f"Tenure {tenure} mo, Auto-Renew: {s.get('auto_renew', 'Unknown')}, "
            f"Recharges: {int(rc['total_recharges'] or 0)} (failed: {failed_6m}, last: {rc['last_recharge_date'] or 'N/A'}).",
            f"- **Part B (Churn Risk):** Probability {s.get('churn_probability', 'N/A')} | "
            f"Band: {risk_band} | Alert: {s.get('churn_alert', 'N/A')}.",
            f"- **Part C (Segment & Revenue at Risk):** Segment `{s.get('segment_name', 'N/A')}` | "
            f"Rank #{s.get('risk_rank', 'N/A')} | "
            f"Predicted Next Cycle: INR {s.get('predicted_next_cycle_inr', 'N/A')} | "
            f"Expected Revenue at Risk: INR {s.get('expected_revenue_at_risk_inr', 'N/A')} "
            f"(save feasibility: {s.get('save_feasibility', 'N/A')}).",
            f"- **Part D (Latest Ticket):** {recent_ticket_line}",
            f"- **Part D (Policy Guidance):** {policy_guidance}",
        ]
    )
    return brief


if __name__ == "__main__":
    conn = sqlite3.connect("data/processed/copilot.db")
    try:
        top_sub = pd.read_sql_query(
            "SELECT subscriber_id FROM subscriber_risk_scores ORDER BY risk_rank ASC LIMIT 1",
            conn,
        ).iloc[0]["subscriber_id"]
    finally:
        conn.close()

    print(build_retention_brief(str(top_sub)))
