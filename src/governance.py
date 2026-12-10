"""Governance pack for the bank failure model: what a model-risk team needs before the model is used.

1. Input drift: Population Stability Index (PSI) of each input, each year, against the
   2006-2009 training data. PSI above 0.25 is the usual "significant shift" threshold.
2. Performance over time: AUC and share of failures caught in the riskiest 5%, year by year.
3. Reasons for each score: the three inputs that push each flagged bank's score up the most
   (logistic contribution = coefficient x standardised value).
4. Review policy: score tiers with a named human action, and an override log template.
5. Retraining test: does adding 2011-2013 data (the feedback loop) improve results on 2015-2025?

Outputs: outputs/governance/*.csv, outputs/charts/drift_heatmap.png,
         outputs/charts/performance_by_year.png, outputs/governance/summary.json
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from model import FEATURES, LABELS, Prep, flag_stats, load

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "outputs" / "governance"
OUT.mkdir(parents=True, exist_ok=True)
CHARTS = ROOT / "outputs" / "charts"
PSI_ALERT, PSI_WATCH = 0.25, 0.10
TIERS = [  # (share of banks from the top, tier, action, owner, deadline)
    (0.01, "Tier 1: Escalate", "Analyst review of the bank's latest filing and supervisory history; "
     "written recommendation to the credit committee", "Named credit analyst", "5 working days"),
    (0.05, "Tier 2: Watchlist", "Add to watchlist; review at next quarterly filing; check funding and "
     "uninsured deposits by hand (the model's known blind spot)", "Portfolio monitoring team", "Next quarter"),
    (1.00, "Tier 3: No action", "None. Model score recorded only", "-", "-"),
]


def fit_logit(X, y):
    m = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, class_weight="balanced", C=0.5))
    return m.fit(X, y)


def psi(expected, actual, bins=10):
    """Population Stability Index using training-data deciles as bins."""
    edges = np.unique(np.quantile(expected, np.linspace(0, 1, bins + 1)))
    if len(edges) < 3:
        return np.nan
    e = np.histogram(np.clip(expected, edges[0], edges[-1]), edges)[0] / len(expected)
    a = np.histogram(np.clip(actual, edges[0], edges[-1]), edges)[0] / len(actual)
    e, a = np.clip(e, 1e-4, None), np.clip(a, 1e-4, None)
    return float(np.sum((a - e) * np.log(a / e)))


def main():
    df = load()
    train = df[df.year.between(2006, 2009)]
    prep = Prep().fit(train[FEATURES])
    Xtr = prep.transform(train[FEATURES])
    model = fit_logit(Xtr, train["fails_within_1y"].values)

    # 1. Drift by year
    rows = []
    for yr in range(2011, 2026):
        cur = prep.transform(df.loc[df.year == yr, FEATURES])
        for f in FEATURES:
            rows.append(dict(year=yr, feature=f, label=LABELS[f], psi=psi(Xtr[f].values, cur[f].values)))
    drift = pd.DataFrame(rows)
    drift["status"] = np.where(drift.psi >= PSI_ALERT, "Alert", np.where(drift.psi >= PSI_WATCH, "Watch", "Stable"))
    drift.to_csv(OUT / "input_drift_psi.csv", index=False)

    # 2. Performance by year
    perf = []
    test = df[df.year.between(2011, 2025)].copy()
    test["score"] = model.predict_proba(prep.transform(test[FEATURES]))[:, 1]
    for yr, g in test.groupby("year"):
        y = g["fails_within_1y"].values
        if y.sum() == 0:
            perf.append(dict(year=yr, failures=0, auc=np.nan, caught_top5=np.nan))
            continue
        _, rec = flag_stats(y, g["score"].values)
        perf.append(dict(year=yr, failures=int(y.sum()), auc=roc_auc_score(y, g["score"]), caught_top5=rec))
    perf = pd.DataFrame(perf)
    perf.to_csv(OUT / "performance_by_year.csv", index=False)

    # 3. Reasons for each flagged score, and 4. review tiers
    scaler, lr = model[0], model[-1]
    z = (prep.transform(test[FEATURES]) - scaler.mean_) / scaler.scale_
    contrib = z * lr.coef_[0]
    test["pctile"] = test.groupby("repdte")["score"].rank(pct=True, ascending=False)
    test["tier"] = np.select([test.pctile <= TIERS[0][0], test.pctile <= TIERS[1][0]],
                             [TIERS[0][1], TIERS[1][1]], TIERS[2][1])
    flagged = test[test.tier != TIERS[2][1]].copy()
    top3 = contrib.loc[flagged.index].apply(lambda r: r.nlargest(3).index.tolist(), axis=1)
    for i in range(3):
        flagged[f"reason_{i + 1}"] = top3.map(lambda x: LABELS[x[i]])
    # Names only for banks that failed: a high score is not a statement about an operating bank
    flagged["bank"] = np.where(flagged.faildate.notna(), flagged.namefull, "Cert " + flagged.cert.astype(int).astype(str))
    keep = ["repdte", "cert", "bank", "tier", "score", "reason_1", "reason_2", "reason_3", "fails_within_1y", "faildate"]
    flagged[keep].to_csv(OUT / "flagged_with_reasons.csv", index=False)
    reasons = (pd.concat([flagged[f"reason_{i}"] for i in (1, 2, 3)]).value_counts() / len(flagged)).rename("share_of_flags")
    reasons.to_csv(OUT / "reason_frequency.csv")

    tier_tbl = pd.DataFrame([dict(tier=t, applies_to=f"Riskiest {int(s * 100)}% of banks each quarter" if s < 1 else "All other banks",
                                  action=a, owner=o, deadline=d) for s, t, a, o, d in TIERS])
    tier_tbl.to_csv(OUT / "review_policy.csv", index=False)
    tier_perf = test.groupby("tier").agg(bank_quarters=("cert", "size"), failures_next_year=("fails_within_1y", "sum"))
    tier_perf["failure_rate"] = tier_perf.failures_next_year / tier_perf.bank_quarters
    tier_perf.to_csv(OUT / "tier_outcomes.csv")
    pd.DataFrame(columns=["date", "cert", "model_tier", "analyst", "decision", "override (yes/no)",
                          "reason for override", "approved_by"]).to_csv(OUT / "override_log_template.csv", index=False)

    # 5. Retraining test: original (2006-2009) vs retrained with 2011-2013 added; both tested on 2015-2025
    later = df[df.year.between(2015, 2025)]
    retrain = df[df.year.between(2006, 2009) | df.year.between(2011, 2013)]
    prep2 = Prep().fit(retrain[FEATURES])
    model2 = fit_logit(prep2.transform(retrain[FEATURES]), retrain["fails_within_1y"].values)
    y = later["fails_within_1y"].values
    s1 = model.predict_proba(prep.transform(later[FEATURES]))[:, 1]
    s2 = model2.predict_proba(prep2.transform(later[FEATURES]))[:, 1]
    retrain_tbl = pd.DataFrame([
        dict(model="Original (trained 2006-2009)", auc=roc_auc_score(y, s1), avg_precision=average_precision_score(y, s1),
             caught_top5=flag_stats(y, s1)[1]),
        dict(model="Retrained (adds 2011-2013)", auc=roc_auc_score(y, s2), avg_precision=average_precision_score(y, s2),
             caught_top5=flag_stats(y, s2)[1]),
    ])
    retrain_tbl["failures_in_test"] = int(y.sum())
    retrain_tbl.to_csv(OUT / "retraining_test.csv", index=False)

    # Charts
    piv = drift.pivot(index="label", columns="year", values="psi")
    piv = piv.loc[piv.max(axis=1).sort_values(ascending=False).index]
    fig, ax = plt.subplots(figsize=(9, 5.5))
    im = ax.imshow(piv.values, cmap="OrRd", vmin=0, vmax=0.5, aspect="auto")
    ax.set_xticks(range(len(piv.columns)), piv.columns, rotation=45, fontsize=8)
    ax.set_yticks(range(len(piv.index)), piv.index, fontsize=8)
    for (i, j), v in np.ndenumerate(piv.values):
        if v >= PSI_ALERT:
            ax.text(j, i, "!", ha="center", va="center", fontsize=8, color="white", fontweight="bold")
    fig.colorbar(im, ax=ax, label="PSI against 2006-2009 training data (! = above 0.25)")
    ax.set_title("Input drift: how far each year's banks differ from the training data")
    fig.tight_layout()
    fig.savefig(CHARTS / "drift_heatmap.png", dpi=160)
    plt.close(fig)

    fig, ax1 = plt.subplots(figsize=(8, 3.6))
    ax1.bar(perf.year, perf.failures, color="#CCCCCC", label="Failures in the next year")
    ax1.set_ylabel("Failures")
    ax2 = ax1.twinx()
    ax2.plot(perf.year, perf.caught_top5 * 100, color="#4C72B0", marker="o", label="Caught in riskiest 5%")
    ax2.set_ylabel("Caught in riskiest 5% (%)")
    ax2.set_ylim(0, 105)
    ax1.set_title("Performance by year: the model is checked every year it is used")
    fig.legend(loc="lower left", frameon=False, fontsize=8, bbox_to_anchor=(0.08, 0.15))
    fig.tight_layout()
    fig.savefig(CHARTS / "performance_by_year.png", dpi=160)
    plt.close(fig)

    alerts = drift[drift.status == "Alert"]
    summary = dict(
        drift_alerts_by_feature=alerts.groupby("label").year.apply(list).to_dict(),
        first_alert_year=int(alerts.year.min()) if len(alerts) else None,
        uninsured_deposits_psi={int(k): round(v, 3) for k, v in
                                drift[drift.feature == "uninsured_dep_pct"].set_index("year").psi.items()},
        performance_by_year=perf.round(3).to_dict("records"),
        tier_outcomes=tier_perf.round(4).reset_index().to_dict("records"),
        reason_frequency=reasons.round(3).head(8).to_dict(),
        retraining=retrain_tbl.round(4).to_dict("records"),
    )
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2, default=float))
    print(json.dumps(summary, indent=2, default=float))


if __name__ == "__main__":
    main()
