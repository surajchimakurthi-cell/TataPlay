from dataclasses import dataclass
import numpy as np


@dataclass
class ThresholdDecision:
    best_threshold: float
    expected_net_value_inr: float
    precision_at_threshold: float
    recall_at_threshold: float
    predicted_positive_rate: float


def find_cost_optimal_threshold(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    monthly_revenue: np.ndarray,
    outreach_cost_inr: float = 45.0,
    offer_discount_rate: float = 0.15,
    save_probability: float = 0.35,
) -> ThresholdDecision:
    """
    Maximizes net expected retention value:
      - True Positive (actual churner contacted):
          expected_gain = save_probability * (monthly_revenue * (1 - offer_discount_rate)) - outreach_cost_inr
      - False Positive (non-churner contacted):
          expected_loss = outreach_cost_inr + 0.5 * (monthly_revenue * offer_discount_rate)
    """
    best_thr = 0.50
    best_net = -np.inf
    best_metrics = (0.0, 0.0, 0.0)

    for thr in np.linspace(0.10, 0.90, 81):
        preds = (y_prob >= thr).astype(int)
        tp_mask = (preds == 1) & (y_true == 1)
        fp_mask = (preds == 1) & (y_true == 0)

        tp_gain = np.sum(
            save_probability * (monthly_revenue[tp_mask] * (1.0 - offer_discount_rate))
            - outreach_cost_inr
        )
        fp_cost = np.sum(
            outreach_cost_inr + 0.5 * (monthly_revenue[fp_mask] * offer_discount_rate)
        )
        net_value = float(tp_gain - fp_cost)

        if net_value > best_net:
            best_net = net_value
            best_thr = round(float(thr), 3)
            tp = int(tp_mask.sum())
            fp = int(fp_mask.sum())
            fn = int(((preds == 0) & (y_true == 1)).sum())
            precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
            recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
            pos_rate = float(preds.mean())
            best_metrics = (precision, recall, pos_rate)

    return ThresholdDecision(
        best_threshold=best_thr,
        expected_net_value_inr=round(best_net, 2),
        precision_at_threshold=round(best_metrics[0], 4),
        recall_at_threshold=round(best_metrics[1], 4),
        predicted_positive_rate=round(best_metrics[2], 4),
    )
