-- analysis.sql  (DuckDB dialect, tested on dummy data with the table layouts below)
-- Tables you create from your own pipeline:
--   tagged(review_id, parent_asin, timestamp, verified_purchase, rating, theme_a, theme_b)   -- theme_a/theme_b = the two independent prompts
--   validation(review_id, human_theme)            -- your blind labels (100 rows)
--   meta(parent_asin, price, store)               -- product metadata
-- Final tag used for analysis = theme_a (decide this in CRITERIA before looking at results).

-- Q1 [CONFIRMATORY] Theme share among 1-2 star reviews by year, with Wilson 95% interval
WITH t AS (
  SELECT year(to_timestamp(timestamp/1000)) AS yr, theme_a AS theme, COUNT(*) AS k
  FROM tagged WHERE rating <= 2 GROUP BY 1, 2),
n AS (SELECT yr, SUM(k) AS n FROM t GROUP BY yr),
s AS (SELECT t.yr, t.theme, t.k, n.n, t.k*1.0/n.n AS p FROM t JOIN n USING (yr))
SELECT yr, theme, k, n, ROUND(p,3) AS share,
  ROUND((p + 1.96*1.96/(2*n) - 1.96*sqrt(p*(1-p)/n + 1.96*1.96/(4*n*n))) / (1 + 1.96*1.96/n), 3) AS ci_low,
  ROUND((p + 1.96*1.96/(2*n) + 1.96*sqrt(p*(1-p)/n + 1.96*1.96/(4*n*n))) / (1 + 1.96*1.96/n), 3) AS ci_high
FROM s ORDER BY yr, share DESC;

-- Q2 [CONFIRMATORY] Same shares, verified vs unverified purchases
SELECT verified_purchase, theme_a AS theme, COUNT(*) AS k,
  ROUND(COUNT(*)*1.0 / SUM(COUNT(*)) OVER (PARTITION BY verified_purchase), 3) AS share
FROM tagged WHERE rating <= 2 GROUP BY 1, 2 ORDER BY 1, share DESC;

-- Q3 Confusion matrix and accuracy vs your blind labels
WITH j AS (SELECT v.human_theme AS human, t.theme_a AS ai FROM validation v JOIN tagged t USING (review_id))
SELECT human, ai, COUNT(*) AS n FROM j GROUP BY 1, 2 ORDER BY 1, n DESC;

WITH j AS (SELECT v.human_theme AS human, t.theme_a AS ai FROM validation v JOIN tagged t USING (review_id))
SELECT COUNT(*) AS n, SUM((human = ai)::INT) AS correct, ROUND(AVG((human = ai)::INT), 3) AS accuracy FROM j;

-- Q4 Cohen's kappa, computed in SQL: kappa = (po - pe) / (1 - pe)
WITH j AS (SELECT v.human_theme AS h, t.theme_a AS a FROM validation v JOIN tagged t USING (review_id)),
tot AS (SELECT COUNT(*) AS n, AVG((h = a)::INT) AS po FROM j),
hm AS (SELECT h AS theme, COUNT(*) AS c FROM j GROUP BY h),
am AS (SELECT a AS theme, COUNT(*) AS c FROM j GROUP BY a),
pe AS (SELECT SUM(COALESCE(hm.c,0) * COALESCE(am.c,0)) AS num
       FROM hm FULL JOIN am USING (theme))
SELECT ROUND(po, 3) AS observed, ROUND(num*1.0/(n*n), 3) AS expected_by_chance,
       ROUND((po - num*1.0/(n*n)) / (1 - num*1.0/(n*n)), 3) AS kappa
FROM tot, pe;

-- Q5 [CONFIRMATORY] Does disagreement between the two prompts flag unreliable tags? (validation set only)
SELECT (t.theme_a <> t.theme_b) AS disputed, COUNT(*) AS n,
       ROUND(AVG((t.theme_a = v.human_theme)::INT), 3) AS accuracy_vs_human
FROM validation v JOIN tagged t USING (review_id) GROUP BY 1 ORDER BY 1;

-- Q6 [EXPLORATORY] Fit/sizing share by price quartile (NTILE window over product price)
WITH p AS (
  SELECT t.review_id, t.theme_a, NTILE(4) OVER (ORDER BY m.price) AS price_q
  FROM tagged t JOIN meta m USING (parent_asin) WHERE t.rating <= 2 AND m.price IS NOT NULL)
SELECT price_q, COUNT(*) AS n, ROUND(AVG((theme_a = 'fit_sizing')::INT), 3) AS fit_share FROM p GROUP BY 1 ORDER BY 1;

-- Q7 [EXPLORATORY] Year-over-year change in each theme's share, using LAG
WITH y AS (
  SELECT year(to_timestamp(timestamp/1000)) AS yr, theme_a AS theme,
         COUNT(*)*1.0 / SUM(COUNT(*)) OVER (PARTITION BY year(to_timestamp(timestamp/1000))) AS share
  FROM tagged WHERE rating <= 2 GROUP BY 1, 2)
SELECT yr, theme, ROUND(share,3) AS share,
       ROUND(share - LAG(share) OVER (PARTITION BY theme ORDER BY yr), 3) AS change_vs_prev_year
FROM y ORDER BY theme, yr;
