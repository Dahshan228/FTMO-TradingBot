-- GDELT sentiment query for the equity bot's news-sentiment track.
-- Paste this into the BigQuery web console (console.cloud.google.com/bigquery)
-- and run. Free-tier scan cost is ~50-150 GB (well under the 1 TB/month limit).
--
-- After it runs:
--   1. Click "SAVE RESULTS" → "CSV (local file)"
--   2. Rename the download to gdelt_sentiment_daily.csv
--   3. Move it to data/gdelt_sentiment_daily.csv in the repo
--   4. Continue from "Step 3 — Run Phase 3" in the operator workflow
--
-- For programmatic re-runs, see scripts/fetch_gdelt_bigquery.py
SELECT
    DATE(_PARTITIONTIME) AS date,
    COUNT(*) AS n_buckets,
    AVG(SAFE_CAST(SPLIT(V2Tone, ',')[SAFE_OFFSET(0)] AS FLOAT64)) AS avg_tone,
    STDDEV(SAFE_CAST(SPLIT(V2Tone, ',')[SAFE_OFFSET(0)] AS FLOAT64)) AS std_tone
FROM `gdelt-bq.gdeltv2.gkg_partitioned`
WHERE _PARTITIONTIME BETWEEN TIMESTAMP('2015-01-01') AND TIMESTAMP('2026-05-15')
  AND (V2Themes LIKE '%ECON_STOCKMARKET%'
       OR V2Themes LIKE '%ECON_INTEREST_RATES%'
       OR V2Themes LIKE '%ECON_CENTRAL_BANK%'
       OR V2Themes LIKE '%ECON_EARNINGS%')
GROUP BY date
ORDER BY date;
