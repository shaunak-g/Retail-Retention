import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score, brier_score_loss
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from .data import load, clean
from .features import features, labels, matrix
from .policy import evaluate

CUTOFFS = pd.to_datetime(["2010-12-14", "2011-03-14", "2011-06-12", "2011-09-10"])

def fit(x, y):
    return make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=2000)).fit(x, y)

def main():
    df, report = clean(load())
    report.to_csv("outputs/data_quality.csv"); print(report)
    end = df.InvoiceDate.max() + pd.Timedelta(seconds=1)
    features(df, end, active_only=False).to_csv("outputs/customers.csv")  # one row per customer
    snaps = []
    for c in CUTOFFS:
        f = features(df, c)
        snaps.append((f, matrix(f), labels(df, c, f.index)))
    metrics = []
    for i in range(1, len(CUTOFFS)):  # walk forward: train strictly on earlier windows
        x = pd.concat([s[1] for s in snaps[:i]]); y = pd.concat([s[2] for s in snaps[:i]])
        f, xt, yt = snaps[i]
        for name, cols in [("recency rule", ["recency"]), ("logistic", list(x.columns))]:
            p = fit(x[cols], y).predict_proba(xt[cols])[:, 1]
            metrics.append({"test_cutoff": CUTOFFS[i].date(), "model": name, "n": len(yt),
                            "churn_rate": yt.mean(), "PR_AUC": average_precision_score(yt, p),
                            "ROC_AUC": roc_auc_score(yt, p), "Brier": brier_score_loss(yt, p)})
        if i == len(CUTOFFS) - 1:
            t = f[["recency", "spend_90", "country", "single_order", "wholesale"]].copy()
            t["p_churn"], t["churned"] = p, yt
            t.to_csv("outputs/test_predictions.csv")
            obs, pred = calibration_curve(yt, p, n_bins=10, strategy="quantile")
            plt.plot(pred, obs, "o-", label="logistic"); plt.plot([0, 1], [0, 1], "--", label="ideal")
            plt.xlabel("Predicted churn"); plt.ylabel("Observed churn"); plt.legend()
            plt.savefig("outputs/reliability.png", dpi=120)
    m = pd.DataFrame(metrics).round(4); m.to_csv("outputs/metrics.csv", index=False); print(m.to_string())
    print(evaluate(t, 5000, 15, 0.30, 0.25).to_string())

if __name__ == "__main__":
    main()
