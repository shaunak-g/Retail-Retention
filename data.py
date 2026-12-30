import numpy as np, pandas as pd

def load(path="data/retail.csv.gz"):
    df = pd.read_csv(path, dtype={"Invoice": str, "StockCode": str}, parse_dates=["InvoiceDate"])
    df["revenue"] = df.Quantity * df.Price
    return df

def clean(raw):
    """Each removed row gets exactly one reason; totals must reconcile."""
    cols = [c for c in raw.columns if c != "revenue"]
    # The file is two sheets stacked; the second starts where time jumps back.
    jump = raw.InvoiceDate.diff() < pd.Timedelta(days=-5)
    start = int(jump.to_numpy().argmax()) if jump.any() else len(raw)
    seen = pd.MultiIndex.from_frame(raw.iloc[:start][cols])
    overlap = pd.MultiIndex.from_frame(raw[cols]).isin(seen) & (np.arange(len(raw)) >= start)
    reason = pd.Series("kept", index=raw.index)
    for name, mask in [
        ("sheet overlap", overlap),
        ("non-product code", ~raw.StockCode.str.match(r"^\d{5}")),
        ("zero or negative price", raw.Price <= 0),
        ("missing customer ID", raw["Customer ID"].isna()),
    ]:
        reason[np.asarray(mask) & (reason == "kept")] = name
    kept = raw[reason == "kept"].copy()
    kept["Customer ID"] = kept["Customer ID"].astype(int)
    kind = np.where(kept.Quantity < 0, "kept: cancellations", "kept: sales")
    reason[reason == "kept"] = kind
    report = raw.groupby(reason).revenue.agg(rows="size", revenue="sum")
    assert report.rows.sum() == len(raw)
    assert np.isclose(report.revenue.sum(), raw.revenue.sum())
    report.loc["TOTAL (= raw)"] = [len(raw), raw.revenue.sum()]
    return kept, report.round(2)

def net_sales(df, as_of):
    """Sales as known on `as_of`: only earlier rows exist, so later cancellations are invisible."""
    past = df[df.InvoiceDate < as_of].sort_values("InvoiceDate", kind="stable")
    sales = past[past.Quantity > 0].copy()
    qty = sales.Quantity.to_numpy().copy()
    when = sales.InvoiceDate.to_numpy()
    lines = {}
    for i, key in enumerate(zip(sales["Customer ID"], sales.StockCode, sales.Price)):
        lines.setdefault(key, []).append(i)
    c = past[past.Quantity < 0]
    for cust, code, price, q, t in zip(c["Customer ID"], c.StockCode, c.Price, -c.Quantity, c.InvoiceDate):
        for i in reversed(lines.get((cust, code, price), [])):  # latest matching sale first
            if q == 0:
                break
            if when[i] <= t.to_datetime64():
                used = min(q, qty[i]); qty[i] -= used; q -= used
    sales["Quantity"] = qty
    sales["revenue"] = sales.Quantity * sales.Price
    return sales[sales.Quantity > 0]
