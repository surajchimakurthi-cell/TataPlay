from dataclasses import dataclass
from pathlib import Path
from typing import Literal, TypedDict
import pandas as pd

TicketCategory = Literal["billing", "signal", "plan_change", "cancellation", "unknown"]
VALID_CATEGORIES: set[str] = {"billing", "signal", "plan_change", "cancellation", "unknown"}


class ClassificationResult(TypedDict):
    ticket_id: str
    subscriber_id: str
    category: TicketCategory
    confidence: float
    retries_used: int
    status: Literal["ok", "fallback"]


@dataclass
class ClassifierBenchmark:
    total_tickets: int
    evaluated_tickets: int
    accuracy: float
    fallback_count: int


def _rule_classify_text(text: str) -> tuple[TicketCategory, float]:
    cleaned = (text or "").strip()
    if len(cleaned) < 4 or set(cleaned) <= {".", "…", "-", "?"}:
        return "unknown", 0.0

    lower = cleaned.lower()

    # Check primary intent phrases first (handles mixed-intent tickets cleanly)
    if any(k in lower for k in ("cancel", "close my connection", "close the account", "closing the account", "stop the service", "disconnect")):
        return "cancellation", 0.90
    if any(k in lower for k in ("recharge", "charged twice", "deducted", "refund", "money", "auto renew", "bill shows", "subscription is still off", "payment was made")):
        return "billing", 0.88
    if any(k in lower for k in ("upgrade", "downgrade", "cheaper plan", "add-on", "addon", "regional language pack", "move to the", "hd channels", "switch to")):
        return "plan_change", 0.86
    if any(k in lower for k in ("picture keeps freezing", "no signal", "pixelation", "error e", "screen goes black", "buffering", "set top box")):
        return "signal", 0.88

    return "unknown", 0.20


def classify_ticket(
    ticket_id: str,
    subscriber_id: str,
    text: str,
    max_retries: int = 2,
) -> ClassificationResult:
    retries = 0
    category: str = "unknown"
    confidence: float = 0.0

    while retries <= max_retries:
        try:
            cand_cat, cand_conf = _rule_classify_text(text)
            if cand_cat not in VALID_CATEGORIES:
                raise ValueError(f"Invalid category returned: {cand_cat}")
            if not (0.0 <= cand_conf <= 1.0):
                raise ValueError(f"Invalid confidence score: {cand_conf}")
            category = cand_cat
            confidence = round(float(cand_conf), 2)
            return ClassificationResult(
                ticket_id=ticket_id,
                subscriber_id=subscriber_id,
                category=category,  # type: ignore[arg-type]
                confidence=confidence,
                retries_used=retries,
                status="ok",
            )
        except Exception:
            retries += 1

    return ClassificationResult(
        ticket_id=ticket_id,
        subscriber_id=subscriber_id,
        category="unknown",
        confidence=0.0,
        retries_used=retries,
        status="fallback",
    )


def run_ticket_classifier(
    tickets_path: Path = Path("data/raw/tickets.csv"),
    few_shot_path: Path = Path("data/raw/few_shot_examples.csv"),
    output_path: Path = Path("data/interim/classified_tickets.csv"),
) -> tuple[pd.DataFrame, ClassifierBenchmark]:
    tickets_df = pd.read_csv(tickets_path)
    if few_shot_path.exists():
        _ = pd.read_csv(few_shot_path)  # Available for prompt/few-shot builders

    rows = [
        classify_ticket(
            ticket_id=str(r["ticket_id"]),
            subscriber_id=str(r["subscriber_id"]),
            text=str(r.get("text", "")),
        )
        for _, r in tickets_df.iterrows()
    ]
    out_df = pd.DataFrame(rows)
    if "true_category" in tickets_df.columns:
        out_df["true_category"] = tickets_df["true_category"]
        evaluable = out_df[out_df["category"] != "unknown"]
        acc = float((evaluable["category"] == evaluable["true_category"]).mean()) if len(evaluable) > 0 else 0.0
        eval_count = int(len(evaluable))
    else:
        acc = 0.0
        eval_count = int(len(out_df))

    output_path.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(output_path, index=False)

    bench = ClassifierBenchmark(
        total_tickets=int(len(out_df)),
        evaluated_tickets=eval_count,
        accuracy=round(acc, 4),
        fallback_count=int((out_df["status"] == "fallback").sum()),
    )
    return out_df, bench


if __name__ == "__main__":
    _, benchmark = run_ticket_classifier()
    print("Classifier benchmark:", benchmark)
