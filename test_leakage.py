import pandas as pd
from src.features import features

CUT = pd.Timestamp("2011-06-01")

def rows(*items):
    df = pd.DataFrame(items, columns=["Invoice", "Quantity", "InvoiceDate"])
    df["InvoiceDate"] = pd.to_datetime(df.InvoiceDate)
    return df.assign(StockCode="10001", Price=2.0, Country="United Kingdom", **{"Customer ID": 1},
                     revenue=df.Quantity * 2.0)

def test_future_rows_cannot_change_features():
    past = [("1", 10, "2011-05-01")]
    future = [("C2", -10, "2011-06-05"), ("3", 99, "2011-06-10"), ("4", 5, "2011-06-01")]
    pd.testing.assert_frame_equal(features(rows(*past), CUT), features(rows(*past, *future), CUT))

def test_cancellation_before_cutoff_is_netted():
    f = features(rows(("1", 10, "2011-05-01"), ("C2", -4, "2011-05-03")), CUT)
    assert f.spend.iloc[0] == 12
