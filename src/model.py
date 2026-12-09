"""Train and test a bank failure early-warning model out of time.

Target:   the bank fails within 365 days of the quarterly report (v_features.fails_within_1y).
Train:    reports from 2006 to 2009 (failures up to end-2010).
Gap:      2010 reports are left out, so no failure is used in both training and testing.
Test A:   reports from 2011 to 2013 (the tail of the 2008-2012 crisis wave).
Test B:   reports from 2014 to Sep 2025 (quiet years plus the 2023 failures).
Baseline: the Texas ratio, a long-used rule of thumb (bad assets / capital and reserves).

Outputs (outputs/): metrics.csv, coefficients.csv, svb_case.csv, test_scores.csv,
                    risk_by_quarter.csv, charts/*.png, summary.json
"""
import json
import sqlite3
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "outputs"
CHARTS = OUT / "charts"
CHARTS.mkdir(parents=True, exist_ok=True)

# One measure per idea: the three capital ratios move together, and so do deposit and asset
# growth, which flips coefficient signs and makes them unreadable. Kept: leverage ratio and
# deposit growth. (Dropped: equity / assets, total capital ratio, asset growth.)
FEATURES = ["leverage_ratio", "roa", "net_interest_margin",
            "cost_of_funds", "noncurrent_loans_pct", "net_chargeoffs_pct", "provisions_to_assets",
            "foreclosed_re_pct", "cre_to_assets", "construction_to_assets", "loans_to_deposits",
            "brokered_dep_pct", "uninsured_dep_pct", "liquid_assets_pct", "deposit_growth_yoy",
            "log_assets"]
LABELS = {
    "equity_to_assets": "Equity / assets", "leverage_ratio": "Leverage ratio", "total_capital_ratio":
    "Total capital ratio", "roa": "Return on assets", "net_interest_margin": "Net interest margin",
    "cost_of_funds": "Cost of funds", "noncurrent_loans_pct": "Noncurrent loans %",
    "net_chargeoffs_pct": "Net charge-offs %", "provisions_to_assets": "Provisions / assets",
    "foreclosed_re_pct": "Foreclosed real estate %", "cre_to_assets": "Commercial real estate / assets",
    "construction_to_assets": "Construction loans / assets", "loans_to_deposits": "Loans / deposits",
    "brokered_dep_pct": "Brokered deposits %", "uninsured_dep_pct": "Uninsured deposits %",
    "liquid_assets_pct": "Cash and securities / assets", "deposit_growth_yoy": "Deposit growth (1 year)",
    "asset_growth_yoy": "Asset growth (1 year)", "log_assets": "Size (log assets)",
}
FLAG_SHARE = 0.05   # share of bank-quarters flagged when measuring precision and recall
SVB_CERT = 24735


def load():
    con = sqlite3.connect(ROOT / "data" / "banks.db")
    df = pd.read_sql("SELECT * FROM v_features WHERE repdte >= '2006-01-01' AND repdte <= '2025-09-30'", con)
    con.close()
    df["log_assets"] = np.log(df["asset"].clip(lower=1))
    df["year"] = df["repdte"].str[:4].astype(int)
    return df


class Prep:
    """Clip each feature at the training 1st/99th percentiles and fill gaps with the training median."""

    def fit(self, X):
        self.lo, self.hi, self.med = X.quantile(0.01), X.quantile(0.99), X.median()
        return self

    def transform(self, X):
        return X.clip(self.lo, self.hi, axis=1).fillna(self.med)


def flag_stats(y, score, share=FLAG_SHARE):
    k = max(1, int(round(share * len(y))))
    top = np.argsort(-score)[:k]
    hits = y[top].sum()
    return hits / k, hits / max(1, y.sum())


def evaluate(name, y, score):
    prec, rec = flag_stats(y, score)
    return dict(model=name, auc=roc_auc_score(y, score), avg_precision=average_precision_score(y, score),
                precision_top5=prec, recall_top5=rec, positives=int(y.sum()), rows=len(y),
                base_rate=float(y.mean()))


def main():
    df = load()
    train = df[df.year.between(2006, 2009)]
    test_a = df[df.year.between(2011, 2013)]
    test_b = df[df.year.between(2014, 2025)]

    prep = Prep().fit(train[FEATURES])
    Xtr = prep.transform(train[FEATURES])
    ytr = train["fails_within_1y"].values

    logit = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, class_weight="balanced", C=0.5))
    logit.fit(Xtr, ytr)
    gbm = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=15,
                                         class_weight="balanced", random_state=42)
    gbm.fit(Xtr, ytr)

    rows, scored = [], {}
    for label, part in (("Test A: 2011-2013", test_a), ("Test B: 2014-2025", test_b)):
        X = prep.transform(part[FEATURES])
        y = part["fails_within_1y"].values
        s_log = logit.predict_proba(X)[:, 1]
        s_gbm = gbm.predict_proba(X)[:, 1]
        s_tex = part["texas_ratio"].fillna(part["texas_ratio"].median()).values
        s_lev = -part["leverage_ratio"].fillna(part["leverage_ratio"].median()).values
        for name, s in (("Logistic regression", s_log), ("Gradient boosting", s_gbm),
                        ("Texas ratio (rule of thumb)", s_tex), ("Low leverage ratio (rule of thumb)", s_lev)):
            rows.append({"test": label, **evaluate(name, y, s)})
        scored[label] = part.assign(score_logit=s_log, score_gbm=s_gbm)
    metrics = pd.DataFrame(rows)
    metrics.to_csv(OUT / "metrics.csv", index=False)

    coef = pd.DataFrame({"feature": FEATURES, "label": [LABELS[f] for f in FEATURES],
                         "coefficient_per_sd": logit[-1].coef_[0]})
    coef["abs"] = coef["coefficient_per_sd"].abs()
    coef = coef.sort_values("abs", ascending=False)
    coef.to_csv(OUT / "coefficients.csv", index=False)

    # Percentile rank of each bank's score within its own quarter (1.00 = riskiest)
    all_scored = pd.concat(scored.values())
    for col in ("score_logit", "score_gbm"):
        all_scored[col + "_pctile"] = all_scored.groupby("repdte")[col].rank(pct=True)
    all_scored["texas_pctile"] = all_scored.groupby("repdte")["texas_ratio"].rank(pct=True)
    all_scored["uninsured_pctile"] = all_scored.groupby("repdte")["uninsured_dep_pct"].rank(pct=True)

    svb = all_scored[(all_scored.cert == SVB_CERT) & (all_scored.repdte >= "2021-12-31")][
        ["repdte", "namefull", "asset", "leverage_ratio", "uninsured_dep_pct", "liquid_assets_pct",
         "deposit_growth_yoy", "texas_ratio", "score_logit", "score_logit_pctile", "score_gbm_pctile",
         "texas_pctile", "uninsured_pctile", "fails_within_1y"]]
    svb.to_csv(OUT / "svb_case.csv", index=False)

    # Failed banks in the tests: how early were they flagged? (top 5% of their quarter)
    failed = all_scored[all_scored.faildate.notna()].copy()
    failed["quarters_before_failure"] = ((pd.to_datetime(failed.faildate) - pd.to_datetime(failed.repdte))
                                         .dt.days // 91)
    lead = failed[failed.quarters_before_failure.between(0, 7)]
    lead_tbl = (lead.assign(flagged=lead.score_logit_pctile >= 1 - FLAG_SHARE)
                .groupby("quarters_before_failure")["flagged"].mean())
    lead_tbl.to_csv(OUT / "flag_rate_by_quarters_before_failure.csv")

    # Dashboard tables (no live bank names: test periods only, and aggregated by quarter)
    keep = ["cert", "repdte", "namefull", "stname", "asset", "score_logit", "score_logit_pctile",
            "fails_within_1y", "faildate"] + FEATURES[:-1] + ["texas_ratio"]
    test_scores = all_scored[all_scored.faildate.notna() | (all_scored.score_logit_pctile >= 0.95)][keep].copy()
    # Names are kept only for banks that actually failed. A high score is not a prediction about a
    # named bank that is still operating, so those rows keep only the FDIC certificate number.
    test_scores.loc[test_scores.faildate.isna(), "namefull"] = None
    test_scores.to_csv(OUT / "test_scores_flagged_or_failed.csv", index=False)
    by_q = all_scored.groupby("repdte").agg(banks=("cert", "count"), failures_next_year=("fails_within_1y", "sum"),
                                           median_score=("score_logit", "median")).reset_index()
    by_q.to_csv(OUT / "risk_by_quarter.csv", index=False)

    # Charts
    fig, ax = plt.subplots(figsize=(7, 4))
    c = coef.head(10).iloc[::-1]
    ax.barh(c["label"], c["coefficient_per_sd"], color=["#C44E52" if v > 0 else "#55A868" for v in c["coefficient_per_sd"]])
    ax.axvline(0, color="#333", lw=0.8)
    ax.set_xlabel("Effect on failure odds per standard deviation (logistic coefficient)")
    ax.set_title("What warns of failure: top 10 signals (red = raises risk)")
    fig.tight_layout()
    fig.savefig(CHARTS / "top_signals.png", dpi=160)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
    for ax, col, title in ((axes[0], "recall_top5", "Failing banks caught in the riskiest 5%"),
                           (axes[1], "avg_precision", "Ranking quality (average precision)")):
        m = metrics.pivot(index="model", columns="test", values=col)
        m.plot.barh(ax=ax, color=["#4C72B0", "#DD8452"], legend=False)
        ax.set_title(title, fontsize=10)
        ax.set_ylabel("")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2, frameon=False)
    fig.suptitle("Model against rules of thumb, on years it never saw")
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(CHARTS / "model_vs_rules.png", dpi=160)
    plt.close(fig)

    summary = dict(
        train_rows=len(train), train_positives=int(ytr.sum()),
        test_a_rows=len(test_a), test_b_rows=len(test_b),
        metrics=metrics.round(4).to_dict("records"),
        top_signals=coef.head(8)[["label", "coefficient_per_sd"]].round(3).to_dict("records"),
        svb=svb.round(4).to_dict("records"),
        flag_rate_by_quarters_before_failure=lead_tbl.round(3).to_dict(),
    )
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2, default=float))
    pd.set_option("display.width", 200)
    print(metrics.round(3).to_string(index=False))
    print(coef.head(10).round(3).to_string(index=False))
    print(svb.round(3).to_string(index=False))
    print(lead_tbl.round(3))


if __name__ == "__main__":
    main()
