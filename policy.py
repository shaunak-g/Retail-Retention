import pandas as pd

def evaluate(t, budget, cost, margin, save):
    """Realised profit: a save only counts if the customer really would have left."""
    ev = t.p_churn * save * margin * t.spend_90 - cost
    n = int(budget // cost)
    picks = {
        "A. Recency heuristic": t.sort_values("recency", ascending=False).head(n),
        "B. Churn only": t.sort_values("p_churn", ascending=False).head(n),
        "C. Expected value": t.loc[ev[ev > 0].sort_values(ascending=False).head(n).index],
    }
    rows = []
    for name, s in picks.items():
        spent = len(s) * cost
        profit = (s.churned * save * margin * s.spend_90).sum() - spent
        rows.append({"policy": name, "targeted": len(s), "spent": spent,
                     "net_profit": round(profit, 2), "ROI": round(profit / spent, 2) if spent else 0.0})
    return pd.DataFrame(rows)
