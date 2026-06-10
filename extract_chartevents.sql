SELECT
  a.stay_id,
  i.hadm_id,
  i.subject_id,
  b.first_race,
  a.itemid,
  EXTRACT(YEAR FROM a.charttime) AS chartyear,
  EXTRACT(HOUR FROM a.charttime)
    + (FLOOR(EXTRACT(MINUTE FROM a.charttime) / 6) * 0.1) AS charthour,
  TIMESTAMP_DIFF(a.charttime, adm_charttime_min.min_charttime, DAY) AS charttime_diff_days,
  SAFE_CAST(a.valuenum AS FLOAT64) AS valuenum
FROM `physionet-data.mimiciv_3_1_icu.chartevents` AS a
LEFT JOIN (
  SELECT
    stay_id,
    MIN(charttime) AS min_charttime
  FROM `physionet-data.mimiciv_3_1_icu.chartevents`
  GROUP BY stay_id
) AS adm_charttime_min
  ON a.stay_id = adm_charttime_min.stay_id
LEFT JOIN `physionet-data.mimiciv_3_1_icu.icustays` AS i
  ON a.stay_id = i.stay_id
LEFT JOIN (
  SELECT
    subject_id,
    (ARRAY_AGG(race ORDER BY race))[OFFSET(0)] AS first_race
  FROM `physionet-data.mimiciv_3_1_hosp.admissions`
  GROUP BY subject_id
) AS b
  ON i.subject_id = b.subject_id
WHERE a.stay_id IS NOT NULL
  AND a.itemid IN (<list of selected itemids you are interested in>)
ORDER BY a.stay_id, a.charttime;
