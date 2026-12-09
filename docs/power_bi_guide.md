# Power BI dashboard: build guide (one page, about 1.5 hours)

Load these files from `outputs/` (Home → Get data → Text/CSV), one at a time:

| File | One row per | Use |
|---|---|---|
| `metrics.csv` | Model and test period | Cards and the model comparison |
| `coefficients.csv` | Warning signal | What warns of failure |
| `flag_rate_by_quarters_before_failure.csv` | Quarters before failure | Lead time |
| `svb_case.csv` | SVB quarter, 2021-2022 | The case the model missed |
| `risk_by_quarter.csv` | Quarter | Failures over time |

## Page layout

Title: **Can quarterly bank filings warn of failure a year ahead?**

1. **Four cards** (filter each card to `test` = "Test B: 2014-2025" and `model` = "Gradient boosting"
   in the Filters pane): `recall_top5` (format %), `avg_precision`, `precision_top5` (format %),
   `positives` (Sum).
2. **Clustered bar chart** from `metrics`: Y-axis `model`, X-axis `avg_precision`, Legend `test`.
   Title: *Ranking quality on years the model never saw*.
3. **Line chart** from `flag_rate_by_quarters_before_failure`: X-axis `quarters_before_failure`,
   Y-axis `flagged` (format %). Title: *Share of failing banks already in the riskiest 5%*.
4. **Bar chart** from `coefficients`: Y-axis `label`, X-axis `coefficient_per_sd`, sorted by `abs`
   descending (add `abs` to Tooltips, then Sort axis). Colours: rules >= 0 red, < 0 green
   (Number, not Percent). Title: *What warns of failure*.
5. **Table** from `svb_case`: `repdte`, `score_logit_pctile`, `score_gbm_pctile`, `uninsured_pctile`
   (format all three as %). Title: *Silicon Valley Bank: what the model saw before March 2023*.
6. **Column chart** from `risk_by_quarter`: X-axis `repdte`, Y-axis `failures_next_year`.
   Title: *Banks failing within a year, by report quarter*.

## Check before saving

Cards should read: 82% caught, 0.28 average precision, 1.2% precision, 181 failure-quarters.
