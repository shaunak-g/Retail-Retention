import numpy as np, pandas as pd
from .data import net_sales

DAY = pd.Timedelta(days=1)

def features(df, cutoff, active_only=True):
    """One row per active customer (net purchase in the previous 365 days)."""
    s = net_sales(df, cutoff)
    past = df[df.InvoiceDate < cutoff]
    g = s.groupby("Customer ID")
    f = pd.DataFrame({
        "recency": (cutoff - g.InvoiceDate.max()).dt.days,
        "tenure": (cutoff - g.InvoiceDate.min()).dt.days,
        "orders": g.Invoice.nunique(),
        "spend": g.revenue.sum(),
        "products": g.StockCode.nunique(),
        "country": g.Country.agg(lambda x: x.mode().iat[0]),
    })
    last = s[s.InvoiceDate >= cutoff - 90 * DAY].groupby("Customer ID")
    f["spend_90"] = last.revenue.sum()
    f["orders_90"] = last.Invoice.nunique()
    f["cancel_share"] = past.Quantity.lt(0).groupby(past["Customer ID"]).mean()
    f = f.fillna({"spend_90": 0, "orders_90": 0})
    f["aov"] = f.spend / f.orders
    f["single_order"] = (f.orders == 1).astype(int)
    f["uk"] = (f.country == "United Kingdom").astype(int)
    f["wholesale"] = (f.spend > f.spend.quantile(0.99)).astype(int)
    f["active"] = (f.recency <= 365).astype(int)
    return f[f.active == 1] if active_only else f

def labels(df, cutoff, customers):
    """1 = no net purchase in the 90 days from the cutoff."""
    end = cutoff + 90 * DAY
    s = net_sales(df, end)
    buyers = s.loc[s.InvoiceDate >= cutoff, "Customer ID"].unique()
    return pd.Series((~customers.isin(buyers)).astype(int), index=customers)

X_COLS = ["recency", "tenure", "orders", "spend", "products", "spend_90",
          "orders_90", "aov", "cancel_share", "single_order", "uk", "wholesale"]

def matrix(f):
    x = f[X_COLS].astype(float).copy()
    skew = ["orders", "spend", "products", "spend_90", "orders_90", "aov"]
    x[skew] = np.log1p(x[skew].clip(lower=0))
    return x
