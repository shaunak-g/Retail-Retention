import sys
from pathlib import Path
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.policy import evaluate

t = pd.read_csv(ROOT / "outputs/test_predictions.csv", index_col="Customer ID")
st.title("Who is worth saving?")
st.caption("Out-of-time test window: 90 days from 10 Sep 2011. Spend (GBP) and cost are treated as one currency.")
budget = st.sidebar.slider("Budget per quarter", 0, 20000, 5000, 250)
cost = st.sidebar.slider("Offer cost", 1, 50, 15)
margin = st.sidebar.slider("Gross margin", 0.05, 0.80, 0.30, 0.05)
save = st.sidebar.slider("Save rate", 0.05, 0.80, 0.25, 0.05)

res = evaluate(t, budget, cost, margin, save)
st.dataframe(res, hide_index=True)
st.bar_chart(res.set_index("policy").net_profit)

cid = st.selectbox("Look up a test customer", t.index)
r = t.loc[cid]
ev = r.p_churn * save * margin * r.spend_90 - cost
# Target only if EV is positive AND the customer ranks within the budget
all_ev = t.p_churn * save * margin * t.spend_90 - cost
chosen = all_ev[all_ev > 0].nlargest(int(budget // cost)).index
a, b, c = st.columns(3)
a.metric("Chance of leaving", f"{r.p_churn:.0%}")
b.metric("Expected net value", f"{ev:,.2f}")
c.metric("Decision", "Target" if cid in chosen else "Skip")
