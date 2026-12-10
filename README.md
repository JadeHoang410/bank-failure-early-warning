# Bank failure early warning: can quarterly filings flag a failing bank a year ahead?

A SQL and machine learning study of every US insured bank's quarterly regulatory filings from 2005 to 2026 (563,336 bank-quarters, 9,834 banks), tested on years the model never saw, and set against the rules of thumb bank analysts already use.

![Model against rules of thumb](outputs/charts/model_vs_rules.png)

## The question

Using only what a bank reports each quarter, can we tell which banks will fail within the next 12 months, and does a model beat the simple rules analysts already use?

## The answer

- **Yes, for credit-driven failures, and a year ahead.** Flagging the riskiest 5% of banks each quarter catches 81% to 82% of banks that went on to fail in 2014-2025, and 95% to 98% in 2011-2013. 87% of failing banks were already flagged four quarters before they failed.
- **In a crisis, a simple rule is as good.** In 2011-2013, banks with the lowest leverage ratio caught 98% of failures, the same as the best model. By then, failing banks had already lost their capital.
- **In quiet years, the model ranks risk much better.** In 2014-2025, average precision (how well the riskiest banks are put at the top) is 0.28 for gradient boosting and 0.24 for logistic regression, against 0.12 for the Texas ratio and 0.07 for the leverage ratio.
- **But most flags are false alarms.** Failures are rare (0.07% of bank-quarters in 2014-2025), so only about 1 in 85 flagged banks fails within a year. The model is a way to decide where supervisors or credit teams look first, not a verdict.
- **It missed Silicon Valley Bank.** In every 2022 quarter, SVB sat between the 52nd and 68th percentile of risk in the logistic model (76th to 94th in gradient boosting), never in the top 5%. Its uninsured deposits were in the top 0.5% of all banks. The model learned from the 2008-2012 wave, when banks failed through bad loans, so it gave uninsured deposits almost no weight. A deposit run looks different from a credit failure, and a model trained on one will not see the other.

![What warns of failure](outputs/charts/top_signals.png)

## Method

| Step | What it does | File |
|---|---|---|
| 1. Data | FDIC BankFind API: every failed bank, and every insured bank's quarterly call-report figures, Q1 2005 to Q3 2026 | `src/download.py` |
| 2. SQL | Loads the data into SQLite and builds a feature view: capital, earnings, asset quality, concentration and funding ratios, one-year deposit growth (window functions), the Texas ratio, and the label (fails within 365 days) | `src/build_db.py`, `sql/features.sql` |
| 3. Model | Logistic regression and gradient boosting, trained on 2006-2009 reports, tested on 2011-2013 and 2014-2025 | `src/model.py` |
| 4. Baselines | Texas ratio and low leverage ratio, the rules of thumb analysts use | `src/model.py` |
| 5. Case study | Silicon Valley Bank's 2021-2022 filings scored against all banks in the same quarter | `outputs/svb_case.csv` |
| 6. Governance | Drift monitoring, performance by year, reasons for each flag, review tiers, retraining test, model card | `src/governance.py`, `docs/model_card.md` |

**Keeping the test honest:** reports from 2010 are left out, so no bank's failure appears in both the training and the test data. Each feature is clipped at the training data's 1st and 99th percentiles, and missing values are filled with the training median, so nothing from the test years leaks into training. Overlapping measures (three capital ratios, deposit and asset growth) were cut to one each, because together they flipped coefficient signs and made the model unreadable.

## Results in full

| Test | Model | AUC | Average precision | Caught in riskiest 5% | Precision in riskiest 5% |
|---|---|---|---|---|---|
| 2011-2013 (477 failure-quarters) | Gradient boosting | 0.992 | 0.48 | 98% | 10.7% |
| | Logistic regression | 0.989 | 0.41 | 95% | 10.4% |
| | Texas ratio | 0.967 | 0.47 | 94% | 10.3% |
| | Low leverage ratio | 0.991 | 0.38 | 98% | 10.7% |
| 2014-2025 (181 failure-quarters) | Gradient boosting | 0.926 | 0.28 | 82% | 1.2% |
| | Logistic regression | 0.926 | 0.24 | 81% | 1.1% |
| | Texas ratio | 0.860 | 0.12 | 76% | 1.1% |
| | Low leverage ratio | 0.934 | 0.07 | 79% | 1.1% |

## Governance pack: could a bank actually run this model?

Building a model is the easy part. Banks struggle to monitor, explain and control models once they are in use, so this project adds what a model-risk team would ask for (`src/governance.py`, `docs/model_card.md`).

- **Performance is checked every year, and it breaks when failures change type.** From 2011 to 2020 the riskiest 5% caught 50% to 100% of each year's failures, mostly above 90%. On 2022 reports it caught 1 of 14 (7%), the year of the deposit runs (SVB, Signature, First Republic), and on 2024 reports 1 of 9. A model checked once at launch would not have shown this.

![Performance by year](outputs/charts/performance_by_year.png)

- **Input drift is measured against the training data.** The Population Stability Index (PSI) compares each input's spread each year with 2006-2009. Cost of funds and construction lending were above the 0.25 alert level in every year from 2011, so the training years were never typical. Uninsured deposits jumped in 2011-2012, most likely because of temporary unlimited FDIC cover for non-interest-bearing transaction accounts in those years: a change in what the data measures, not in the banks, and the kind of shift monitoring exists to catch.

![Input drift](outputs/charts/drift_heatmap.png)

- **Every flag comes with its reasons.** Each flagged bank lists the three inputs that pushed its score up most. Leverage ratio appears in 97% of flags, noncurrent loans in 64% and return on assets in 53% (`outputs/governance/flagged_with_reasons.csv`).
- **A review policy with named human actions.** The riskiest 1% of banks each quarter go to an analyst within 5 working days; the next 4% go on a watchlist with a manual check of funding, the model's blind spot; nothing happens automatically. In the test years, 11.9% of Tier 1 banks failed within a year, 1.5% of Tier 2 and 0.02% of the rest. Overrides are logged with a reason and an approver.
- **Retraining helps a little, not where it matters.** Adding 2011-2013 data raised average precision on 2015-2025 from 0.23 to 0.26, but it cannot teach the model about deposit runs, because quarterly filings do not capture run risk.

## Limits

- **Failures are rare after 2014**, so the second test rests on 181 failure-quarters. Small differences between models there are not reliable.
- **Quarterly data is slow.** A run like SVB's can happen within days of a filing.
- **Book values hide interest-rate losses.** Securities held to maturity are reported at cost, so SVB's "cash and securities" share looked high and safe.
- **The Texas ratio is approximated** from the FDIC's reported ratios (noncurrent loans and reserves as a share of loans, applied to net loans).
- **No named predictions.** The output files name only banks that actually failed. A high score for a bank that is still operating is not a prediction that it will fail, so those rows carry only the FDIC certificate number.

## How to run

```
pip install -r requirements.txt
bash run_all.sh
```

The FDIC API is public and needs no key. The download is about 370 MB and takes 5 to 10 minutes.

## How AI was used

AI (Claude) drafted the code, the SQL and this README under the author's direction.
