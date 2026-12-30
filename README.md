# Customer retention targeting (UCI Online Retail II)

## Run
    pip install -r requirements.txt
    # put retail.csv.gz (both Excel sheets concatenated) in data/
    python -m src.run
    python -m pytest
    streamlit run app/streamlit_app.py

## Recommendation
Use policy C (expected value): on the Sep-Dec 2011 test window it nets about 4,194 on a spend of 4,995, while recency and churn-only targeting lose the whole spend.
It works by skipping customers with little recent spend, however likely they are to leave.
The biggest risk is the assumed 25% save rate: below about 14% this policy loses money, so run a small holdout trial first.

## Data quality (outputs/data_quality.csv)
Raw: 1,067,371 rows, revenue 19,287,250.57. Removed: sheet overlap 22,523; missing ID 227,090; non-product codes 5,992; price <= 0 5,938.
Kept: 788,187 sales and 17,641 cancellations, net revenue 16,411,916.58.
- Cancellations are matched to the latest earlier sale (same customer, product, price). Unmatched ones are ignored in features.
- Wholesale buyers (top 1% spend at each cutoff) are flagged, not removed.
- Customers in several countries get their most frequent one.
- Other repeated rows within a sheet are kept; they may be genuine repeat scans.

## Backtest
Cutoffs 14 Dec 2010, 14 Mar, 12 Jun, 10 Sep 2011; 90-day non-overlapping horizons; walk-forward training.
Active = net purchase in the previous 365 days (1-order customers included, flagged). Churn = no net purchase in the next 90 days.
**Leakage check:** features are built only from rows dated before the cutoff, so later cancellations are invisible.
tests/test_leakage.py adds future sales and cancellations and asserts the features are unchanged.

## Results, every window
| Test cutoff | Model | PR-AUC | ROC-AUC | Brier |
|---|---|---|---|---|
| 2011-03-14 | recency | 0.785 | 0.715 | 0.221 |
| 2011-03-14 | logistic | 0.821 | 0.769 | 0.189 |
| 2011-06-12 | recency | 0.821 | 0.747 | 0.197 |
| 2011-06-12 | logistic | 0.854 | 0.794 | 0.170 |
| 2011-09-10 | recency | 0.658 | 0.706 | 0.257 |
| 2011-09-10 | logistic | 0.718 | 0.755 | 0.224 |

The recency baseline is a one-feature logistic fit, so it has probabilities for the Brier score.

## Limitations
- The test window is Q4: churn falls to 49% from about 63%, so calibration is worse (see outputs/reliability.png).
- Missing-ID sales cannot be targeted.
- Spend is GBP and cost is USD; no conversion applied.
- Profit assumes a fixed save rate and no effect on customers who would have stayed.
- One test window for profit; no confidence interval.


  ##APPLICATION
  https://retail-retention-ddpvnkevtazqwnk3ge2hgq.streamlit.app/
