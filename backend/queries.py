from sqlalchemy import text

POPULATION_SQL = text("""
WITH per_application AS (
    SELECT
        a.application_id,
        a.rule_score IS NOT NULL AS rule_present,
        a.llm_score IS NOT NULL AS llm_present,
        EXISTS (
            SELECT 1 FROM recruiter_events e
            WHERE e.application_id = a.application_id
              AND e.event_type = 'ai_score_viewed'
              AND (a.decision_at IS NULL OR e.created_at <= a.decision_at)
        ) AS ai_viewed_predecision,
        a.recruiter_decision IS NOT NULL AS outcome_observed,
        a.recruiter_decision IN ('interviewed', 'hired') AS positive
    FROM applications a
)
SELECT
    COUNT(*) AS n_all,
    COUNT(*) FILTER (WHERE rule_present) AS n_rule_present,
    COUNT(*) FILTER (WHERE llm_present) AS n_llm_present,
    COUNT(*) FILTER (WHERE ai_viewed_predecision) AS n_ai_viewed,
    COUNT(*) FILTER (WHERE rule_present AND ai_viewed_predecision) AS n_both,
    COUNT(*) FILTER (WHERE outcome_observed) AS n_observed_outcome,
    COUNT(*) FILTER (WHERE outcome_observed AND positive) AS n_positive
FROM per_application;
""")

APPLICATION_METRICS_SQL = text("""
SELECT
    a.application_id,
    a.rule_score::double precision AS rule_score,
    CASE
        WHEN a.llm_score BETWEEN 0 AND 100 THEN (a.llm_score / 100.0)::double precision
        ELSE NULL
    END AS llm_score,
    CASE
        WHEN a.recruiter_decision IN ('interviewed', 'hired') THEN 1
        WHEN a.recruiter_decision = 'rejected' THEN 0
        ELSE NULL
    END AS positive,
    a.recruiter_decision,
    c.country AS candidate_country,
    j.country AS job_country,
    j.job_family,
    j.seniority,
    a.llm_model_version,
    a.rule_fit,
    c.preferred_job_family,
    c.years_experience,
    c.profile_completeness,
    EXISTS (
        SELECT 1 FROM recruiter_events e
        WHERE e.application_id = a.application_id
          AND e.event_type = 'ai_score_viewed'
          AND (a.decision_at IS NULL OR e.created_at <= a.decision_at)
    ) AS ai_viewed_predecision
FROM applications a
LEFT JOIN candidates c ON a.candidate_id = c.candidate_id
LEFT JOIN jobs j ON a.job_id = j.job_id;
""")

RECRUITER_BEHAVIOUR_SQL = text("""
WITH application_events AS (
    SELECT
        a.application_id,
        a.recruiter_decision,
        COUNT(*) FILTER (WHERE e.event_type = 'profile_opened') AS profile_opened,
        COUNT(*) FILTER (WHERE e.event_type = 'ai_score_viewed') AS ai_score_views,
        COUNT(*) FILTER (WHERE e.event_type = 'shortlisted') AS shortlists
    FROM applications a
    LEFT JOIN recruiter_events e
      ON e.application_id = a.application_id
     AND (a.decision_at IS NULL OR e.created_at <= a.decision_at)
    GROUP BY a.application_id, a.recruiter_decision
)
SELECT
    COUNT(*) AS applications,
    AVG((ai_score_views > 0)::int)::double precision AS ai_view_rate,
    AVG((shortlists > 0)::int)::double precision AS shortlist_rate,
    AVG(CASE WHEN recruiter_decision IN ('interviewed', 'hired') THEN 1.0 ELSE 0.0 END)
        FILTER (WHERE recruiter_decision IS NOT NULL) AS positive_rate
FROM application_events;
""")

RECRUITER_LEVEL_SQL = text("""
WITH decision_recruiter AS (
    SELECT DISTINCT ON (a.application_id)
        a.application_id,
        e.recruiter_id
    FROM applications a
    JOIN recruiter_events e
      ON e.application_id = a.application_id
     AND a.decision_at IS NOT NULL
     AND e.created_at <= a.decision_at
    ORDER BY a.application_id, e.created_at DESC, e.event_id DESC
),
decision_time AS (
    SELECT
        a.application_id,
        dr.recruiter_id,
        EXTRACT(EPOCH FROM (a.decision_at - a.created_at)) / 3600.0 AS decision_hours,
        a.recruiter_decision,
        EXISTS (
            SELECT 1 FROM recruiter_events e
            WHERE e.application_id = a.application_id
              AND e.recruiter_id = dr.recruiter_id
              AND e.event_type = 'ai_score_viewed'
              AND e.created_at <= a.decision_at
        ) AS ai_viewed
    FROM applications a
    JOIN decision_recruiter dr ON dr.application_id = a.application_id
    WHERE a.decision_at > a.created_at
),
recruiter_events_agg AS (
    SELECT
        recruiter_id,
        COUNT(*) AS events,
        COUNT(DISTINCT application_id) AS applications_touched,
        COUNT(*) FILTER (WHERE event_type = 'ai_score_viewed') AS ai_score_views,
        COUNT(*) FILTER (WHERE event_type = 'shortlisted') AS shortlists
    FROM recruiter_events
    GROUP BY recruiter_id
)
SELECT
    r.recruiter_id,
    r.events,
    r.applications_touched,
    r.ai_score_views,
    r.shortlists,
    ROUND(r.ai_score_views::numeric / NULLIF(r.applications_touched, 0), 4)
        AS ai_views_per_application,
    COUNT(d.application_id) AS decisions,
    AVG(d.decision_hours) AS mean_decision_hours,
    PERCENTILE_CONT(0.5) WITHIN GROUP (ORDER BY d.decision_hours) AS median_decision_hours,
    AVG(d.ai_viewed::int)::double precision AS ai_view_rate,
    AVG(CASE WHEN d.recruiter_decision IN ('interviewed', 'hired') THEN 1.0 ELSE 0.0 END)
        AS positive_rate,
    AVG(d.decision_hours) FILTER (WHERE d.ai_viewed) AS mean_hours_ai_viewed,
    PERCENTILE_CONT(0.5) WITHIN GROUP (ORDER BY d.decision_hours) FILTER (WHERE d.ai_viewed)
        AS median_hours_ai_viewed,
    AVG(d.decision_hours) FILTER (WHERE NOT d.ai_viewed) AS mean_hours_no_ai_view,
    PERCENTILE_CONT(0.5) WITHIN GROUP (ORDER BY d.decision_hours) FILTER (WHERE NOT d.ai_viewed)
        AS median_hours_no_ai_view,
    COUNT(d.application_id) FILTER (WHERE d.ai_viewed) AS decisions_ai_viewed,
    COUNT(d.application_id) FILTER (WHERE NOT d.ai_viewed) AS decisions_no_ai_view
FROM recruiter_events_agg r
LEFT JOIN decision_time d ON d.recruiter_id = r.recruiter_id
GROUP BY r.recruiter_id, r.events, r.applications_touched, r.ai_score_views, r.shortlists
ORDER BY r.recruiter_id;
""")

TIME_TO_DECISION_SQL = text("""
WITH per_application AS (
    SELECT
        a.application_id,
        EXTRACT(EPOCH FROM (a.decision_at - a.created_at)) / 3600.0 AS decision_hours,
        EXISTS (
            SELECT 1 FROM recruiter_events e
            WHERE e.application_id = a.application_id
              AND e.event_type = 'ai_score_viewed'
              AND e.created_at <= a.decision_at
        ) AS ai_viewed
    FROM applications a
    WHERE a.decision_at IS NOT NULL AND a.decision_at > a.created_at
)
SELECT
    ai_viewed,
    COUNT(*) AS n,
    AVG(decision_hours) AS mean_hours,
    PERCENTILE_CONT(0.5) WITHIN GROUP (ORDER BY decision_hours) AS median_hours
FROM per_application
GROUP BY ai_viewed
ORDER BY ai_viewed;
""")

SCORE_TIME_SQL = text("""
SELECT
    a.rule_score::double precision AS rule_score,
    CASE
        WHEN a.llm_score BETWEEN 0 AND 100 THEN (a.llm_score / 100.0)::double precision
        ELSE NULL
    END AS llm_score,
    EXTRACT(EPOCH FROM (a.decision_at - a.created_at)) / 3600.0 AS decision_hours,
    EXISTS (
        SELECT 1 FROM recruiter_events e
        WHERE e.application_id = a.application_id
          AND e.event_type = 'ai_score_viewed'
          AND e.created_at <= a.decision_at
    ) AS ai_viewed
FROM applications a
WHERE a.decision_at IS NOT NULL AND a.decision_at > a.created_at;
""")

# Study end for survival analysis is fixed from the observed dataset rather than NOW().
# This avoids making the censoring time change every time the API is called.
SURVIVAL_SQL = text("""
WITH study_end AS (
    SELECT GREATEST(
        COALESCE((SELECT MAX(created_at) FROM applications), TIMESTAMP '1900-01-01'),
        COALESCE((SELECT MAX(created_at) FROM recruiter_events), TIMESTAMP '1900-01-01'),
        COALESCE((SELECT MAX(decision_at) FROM applications), TIMESTAMP '1900-01-01')
    ) AS end_at
),
per_application AS (
    SELECT
        a.application_id,
        a.created_at,
        a.decision_at,
        CASE
            WHEN a.decision_at IS NOT NULL AND a.decision_at >= a.created_at
            THEN EXTRACT(EPOCH FROM (a.decision_at - a.created_at))/3600.0
            ELSE EXTRACT(EPOCH FROM (se.end_at - a.created_at))/3600.0
        END AS duration_hours,
        CASE WHEN a.decision_at IS NOT NULL AND a.decision_at >= a.created_at THEN 1 ELSE 0 END AS event_observed,
        EXISTS (
            SELECT 1 FROM recruiter_events e
            WHERE e.application_id = a.application_id
              AND e.event_type = 'ai_score_viewed'
              AND (a.decision_at IS NULL OR e.created_at <= a.decision_at)
        ) AS ai_viewed_predecision
    FROM applications a
    CROSS JOIN study_end se
    WHERE a.created_at IS NOT NULL
      AND (a.decision_at IS NULL OR a.decision_at >= a.created_at)
      AND (a.decision_at IS NOT NULL OR se.end_at >= a.created_at)
)
SELECT * FROM per_application;
""")

MONTHLY_BEHAVIOUR_SQL = text("""
SELECT
    DATE_TRUNC('month', a.created_at) AS month,
    COUNT(*) AS applications,
    AVG(CASE WHEN EXISTS (
        SELECT 1 FROM recruiter_events re
        WHERE re.application_id = a.application_id
          AND re.event_type = 'ai_score_viewed'
          AND (a.decision_at IS NULL OR re.created_at <= a.decision_at)
    ) THEN 1.0 ELSE 0.0 END) AS ai_view_rate,
    AVG(CASE WHEN EXISTS (
        SELECT 1 FROM recruiter_events re
        WHERE re.application_id = a.application_id
          AND re.event_type = 'shortlisted'
          AND (a.decision_at IS NULL OR re.created_at <= a.decision_at)
    ) THEN 1.0 ELSE 0.0 END) AS shortlist_rate,
    AVG(CASE
        WHEN a.recruiter_decision IN ('interviewed', 'hired') THEN 1.0
        WHEN a.recruiter_decision = 'rejected' THEN 0.0
        ELSE NULL
    END) AS positive_rate
FROM applications a
GROUP BY DATE_TRUNC('month', a.created_at)
ORDER BY month;
""")

SEGMENTS = {
    "job_family": "j.job_family",
    "candidate_country": "c.country",
    "job_country": "j.country",
    "llm_model_version": "a.llm_model_version",
    "seniority": "j.seniority",
    "preferred_job_family": "c.preferred_job_family",
    "rule_fit": "a.rule_fit",
}

SEGMENT_SQL_TEMPLATE = """
SELECT
    {segment} AS segment,
    COUNT(*) AS n,
    AVG(a.rule_score) AS rule_mean,
    AVG(a.llm_score / 100.0) AS llm_mean,
    AVG(CASE
        WHEN a.recruiter_decision IN ('interviewed', 'hired') THEN 1.0
        WHEN a.recruiter_decision = 'rejected' THEN 0.0
        ELSE NULL
    END) AS positive_rate,
    AVG(CASE WHEN EXISTS (
        SELECT 1 FROM recruiter_events e
        WHERE e.application_id = a.application_id
          AND e.event_type = 'ai_score_viewed'
          AND (a.decision_at IS NULL OR e.created_at <= a.decision_at)
    ) THEN 1.0 ELSE 0.0 END) AS ai_view_rate
FROM applications a
LEFT JOIN candidates c ON a.candidate_id = c.candidate_id
LEFT JOIN jobs j ON a.job_id = j.job_id
GROUP BY {segment}
ORDER BY {segment};
"""

# ---------------------------------------------------------------------------
# Reproducible diagnostic checks supporting findings in ANALYSIS.md
# ---------------------------------------------------------------------------

HEALTHCARE_MATCH_AUDIT_SQL = text("""
SELECT
    CASE
        WHEN j.job_family = 'Healthcare'
            THEN 'Healthcare job'
        ELSE 'Non-Healthcare job'
    END AS applied_job_group,
    COUNT(*) AS n,
    AVG(
        CASE
            WHEN a.recruiter_decision IN ('interviewed', 'hired')
                THEN 1.0
            ELSE 0.0
        END
    )::double precision AS positive_rate,
    AVG(a.rule_score)::double precision AS mean_rule_score,
    AVG(a.llm_score / 100.0)::double precision AS mean_llm_score
FROM applications a
JOIN candidates c
    ON c.candidate_id = a.candidate_id
JOIN jobs j
    ON j.job_id = a.job_id
WHERE
    a.recruiter_decision IS NOT NULL
    AND c.preferred_job_family = 'Healthcare'
GROUP BY 1
ORDER BY 1;
""")

MODEL_VERSION_AUDIT_SQL = text("""
SELECT
    a.application_id,
    a.llm_model_version AS model_version,
    (a.llm_score / 100.0)::double precision AS llm_score,
    CASE
        WHEN a.recruiter_decision IN ('interviewed', 'hired') THEN 1
        WHEN a.recruiter_decision = 'rejected' THEN 0
        ELSE NULL
    END AS positive
FROM applications a
WHERE
    a.recruiter_decision IS NOT NULL
    AND a.llm_score IS NOT NULL
    AND a.llm_model_version IS NOT NULL
ORDER BY
    a.llm_model_version,
    a.application_id;
""") 