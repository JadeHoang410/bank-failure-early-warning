-- Feature view: one row per bank per quarter, with warning ratios and the failure label.
-- Built on tables call_reports (FDIC quarterly figures, US$ thousands) and failures.

DROP VIEW IF EXISTS v_features;
CREATE VIEW v_features AS
WITH base AS (
    SELECT
        c.*,
        LAG(dep, 4)   OVER w AS dep_lag4,
        LAG(asset, 4) OVER w AS asset_lag4
    FROM call_reports c
    WINDOW w AS (PARTITION BY cert ORDER BY repdte)
)
SELECT
    b.cert,
    b.repdte,
    b.namefull,
    b.stname,
    b.asset,
    -- Capital
    b.eqv                                              AS equity_to_assets,
    b.rbc1aaj                                          AS leverage_ratio,
    b.rbcrwaj                                          AS total_capital_ratio,
    -- Earnings
    b.roa                                              AS roa,
    b.nimy                                             AS net_interest_margin,
    b.intexpy                                          AS cost_of_funds,
    -- Asset quality
    b.nclnlsr                                          AS noncurrent_loans_pct,
    b.ntlnlsr                                          AS net_chargeoffs_pct,
    b.elnatry                                          AS provisions_to_assets,
    100.0 * b.ore / NULLIF(b.asset, 0)                 AS foreclosed_re_pct,
    -- Texas ratio: (noncurrent loans + foreclosed real estate) / (equity + loan loss reserve)
    100.0 * (b.nclnlsr / 100.0 * b.lnlsnet + b.ore)
        / NULLIF(b.eq + b.lnatresr / 100.0 * b.lnlsnet, 0)     AS texas_ratio,
    -- Concentration
    100.0 * (b.lnrecons + b.lnrenres + b.lnremult) / NULLIF(b.asset, 0) AS cre_to_assets,
    100.0 * b.lnrecons / NULLIF(b.asset, 0)            AS construction_to_assets,
    b.lnlsdepr                                         AS loans_to_deposits,
    -- Funding and liquidity
    100.0 * b.bro / NULLIF(b.dep, 0)                   AS brokered_dep_pct,
    100.0 * b.depunins / NULLIF(b.dep, 0)              AS uninsured_dep_pct,
    100.0 * (b.chbal + b.sc) / NULLIF(b.asset, 0)      AS liquid_assets_pct,
    100.0 * (b.dep / NULLIF(b.dep_lag4, 0) - 1)        AS deposit_growth_yoy,
    100.0 * (b.asset / NULLIF(b.asset_lag4, 0) - 1)    AS asset_growth_yoy,
    -- Label: the bank fails within 365 days after the report date
    f.faildate,
    CASE WHEN f.faildate > b.repdte
          AND julianday(f.faildate) - julianday(b.repdte) <= 365 THEN 1 ELSE 0 END AS fails_within_1y
FROM base b
LEFT JOIN failures f ON f.cert = b.cert
WHERE f.faildate IS NULL OR f.faildate > b.repdte;      -- drop reports filed after failure

-- Check 1: banks and failures by year
-- SELECT substr(repdte,1,4) AS year, COUNT(*) AS bank_quarters, SUM(fails_within_1y) AS positive
-- FROM v_features GROUP BY year;
