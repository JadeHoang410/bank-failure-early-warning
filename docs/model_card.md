# Model card: bank failure early-warning model

| | |
|---|---|
| **Purpose** | Rank US insured banks each quarter by the chance they fail within 12 months, so analysts know where to look first |
| **Not for** | Deciding that a named bank will fail; credit or supervisory decisions without human review |
| **Model** | Logistic regression on 16 call-report ratios (capital, earnings, asset quality, concentration, funding, size); gradient boosting as a challenger |
| **Training data** | FDIC call reports 2006-2009 (137,080 bank-quarters, 1,079 that failed within a year) |
| **Tested on** | 2011-2013 and 2014-2025, years the model never saw; 2010 left out so no failure appears in both |
| **Performance** | Riskiest 5% catches 81-82% of failures in 2014-2025; average precision 0.24 (logistic), 0.28 (gradient boosting) |
| **Known blind spot** | Deposit runs. It missed Silicon Valley Bank (never above the 68th percentile in 2022) and caught only 1 of 14 failures from 2022 reports in its riskiest 5%. It learned from credit-loss failures |
| **Inputs that have drifted** | Cost of funds and construction lending were outside the training range every year from 2011; bank size, provisions and foreclosed real estate in most years since 2021 (`outputs/governance/input_drift_psi.csv`) |
| **Human oversight** | Tier 1 (riskiest 1%): analyst review within 5 working days. Tier 2 (next 4%): watchlist and manual check of funding and uninsured deposits. No automatic action at any tier. Overrides logged with reason and approver (`outputs/governance/override_log_template.csv`) |
| **Monitoring** | Each quarter: input drift (PSI, alert above 0.25) and, once outcomes are known, share of failures caught in the riskiest 5%. Two consecutive years below 50% caught, or a drift alert on 3+ inputs, triggers a review |
| **Retraining** | Adding 2011-2013 data raised average precision on 2015-2025 from 0.23 to 0.26; it did not fix the deposit-run blind spot, because the inputs do not capture run risk |
| **Owner** | Model owner and validator to be named by the using team; this is a portfolio project |
| **Data** | Public FDIC data; no personal data |
