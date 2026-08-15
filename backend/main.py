import os
from typing import Optional

import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from sqlalchemy import text

from .database import engine
from .metrics import (
    classification_metrics,
    ranking_metrics,
    agreement_metrics,
    continuous_agreement_metrics,
    score_band_relationship,
    kaplan_meier_curve,
)
from .queries import (
    APPLICATION_METRICS_SQL,
    MONTHLY_BEHAVIOUR_SQL,
    POPULATION_SQL,
    RECRUITER_BEHAVIOUR_SQL,
    RECRUITER_LEVEL_SQL,
    SCORE_TIME_SQL,
    SEGMENT_SQL_TEMPLATE,
    SEGMENTS,
    TIME_TO_DECISION_SQL,
    SURVIVAL_SQL,
)


THRESHOLD = float(os.getenv("SCORE_THRESHOLD", "0.70"))
TOP_K = int(os.getenv("TOP_K", "500"))
DIVERGENCE_QUANTILE = float(os.getenv("DIVERGENCE_QUANTILE", "0.80"))


app = FastAPI(
    title="Recruiting Scoring Evaluation API",
    version="1.0.0",
    description=(
        "Evaluation backend for Rule vs LLM recruiting scores "
        "using PostgreSQL."
    ),
)


def read_df(query):
    with engine.connect() as connection:
        return pd.read_sql(query, connection)



@app.get("/health")
def health():
    with engine.connect() as connection:
        connection.execute(text("SELECT 1"))

    return {
        "status": "ok",
        "database": "connected",
    }


@app.get("/api/overview")
def overview():
    population = read_df(POPULATION_SQL).iloc[0].to_dict()
    data = read_df(APPLICATION_METRICS_SQL)

    metrics = []

    for system, col in [
        ("Rule", "rule_score"),
        ("LLM", "llm_score"),
    ]:
        metrics.append(
            {
                "system": system,
                **classification_metrics(
                    data,
                    col,
                    THRESHOLD,
                ),
                **ranking_metrics(
                    data,
                    col,
                    TOP_K,
                ),
            }
        )

    return {
        "ground_truth": {
            "positive": "interviewed or hired",
            "negative": "rejected",
            "pending": "excluded from supervised outcome metrics",
            "limitation": (
                "Recruiter decisions are the best available proxy, "
                "not independent ground truth."
            ),
        },
        "evaluation_strategy": {
            "primary": "continuous and ranking-based evaluation",
            "secondary": (
                f"threshold metrics at {THRESHOLD:.2f} as an analytical "
                "operating point only"
            ),
        },
        "threshold": THRESHOLD,
        "top_k": TOP_K,
        "population": population,
        "effectiveness": metrics,
    }


@app.get("/api/effectiveness")
def effectiveness():
    data = read_df(APPLICATION_METRICS_SQL)

    return {
        "evaluation_strategy": {
            "primary": "ROC-AUC, PR-AUC and ranking metrics",
            "secondary": (
                f"precision/recall/F1/confusion metrics at {THRESHOLD:.2f}"
            ),
        },
        "threshold": THRESHOLD,
        "top_k": TOP_K,
        "metrics": {
            "rule": {
                **classification_metrics(
                    data,
                    "rule_score",
                    THRESHOLD,
                ),
                **ranking_metrics(
                    data,
                    "rule_score",
                    TOP_K,
                ),
            },
            "llm": {
                **classification_metrics(
                    data,
                    "llm_score",
                    THRESHOLD,
                ),
                **ranking_metrics(
                    data,
                    "llm_score",
                    TOP_K,
                ),
            },
        },
    }


@app.get("/api/agreement")
def agreement():
    data = read_df(APPLICATION_METRICS_SQL)
    return {
        "continuous": continuous_agreement_metrics(
            data,
            "rule_score",
            "llm_score",
            "positive",
            DIVERGENCE_QUANTILE,
        ),
        "operating_point": {
            "threshold": THRESHOLD,
            "status": "secondary analytical operating point",
            **agreement_metrics(data, "rule_score", "llm_score", THRESHOLD),
        },
        "interpretation": {
            "primary": "Continuous score comparison preserves the full Rule and LLM information.",
            "threshold": (
                f"{THRESHOLD:.2f} is not treated as an optimal or validated "
                "decision boundary."
            ),
            "outcome": "Recruiter decision is an observational outcome proxy; pending is excluded from outcome metrics.",
        },
    }


@app.get("/api/segments")
def segments(
    dimension: str = Query("job_family"),
):
    if dimension not in SEGMENTS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported dimension: {list(SEGMENTS)}",
        )

    summary = read_df(
        text(
            SEGMENT_SQL_TEMPLATE.format(
                segment=SEGMENTS[dimension]
            )
        )
    )

    data = read_df(APPLICATION_METRICS_SQL)

    rows = []

    for value, group in data.groupby(
        dimension,
        dropna=False,
    ):
        group = group.dropna(
            subset=[
                "positive",
                "rule_score",
                "llm_score",
            ]
        )

        if group.empty:
            continue

        r = classification_metrics(
            group,
            "rule_score",
            THRESHOLD,
        )

        l = classification_metrics(
            group,
            "llm_score",
            THRESHOLD,
        )

        a = agreement_metrics(
            group,
            "rule_score",
            "llm_score",
            THRESHOLD,
        )

        rows.append(
            {
                "segment": (
                    None
                    if pd.isna(value)
                    else str(value)
                ),
                "n": int(len(group)),
                "rule_auc": r.get("auc"),
                "llm_auc": l.get("auc"),
                "rule_pr_auc": r.get("pr_auc"),
                "llm_pr_auc": l.get("pr_auc"),
                "rule_precision": r.get("precision"),
                "llm_precision": l.get("precision"),
                "rule_recall": r.get(
                    "recall_sensitivity"
                ),
                "llm_recall": l.get(
                    "recall_sensitivity"
                ),
                "rule_fpr": r.get(
                    "false_positive_rate"
                ),
                "llm_fpr": l.get(
                    "false_positive_rate"
                ),
                "rule_fnr": r.get(
                    "false_negative_rate"
                ),
                "llm_fnr": l.get(
                    "false_negative_rate"
                ),
                "agreement_rate": a.get(
                    "agreement_rate"
                ),
                "ai_view_rate": float(
                    group[
                        "ai_viewed_predecision"
                    ].mean()
                ),
            }
        )

    return {
        "dimension": dimension,
        "summary": summary.where(
            pd.notna(summary),
            None,
        ).to_dict("records"),
        "effectiveness": rows,
    }


@app.get("/api/recruiter-behaviour")
def recruiter_behaviour():
    with engine.connect() as connection:
        overall = (
            connection
            .execute(RECRUITER_BEHAVIOUR_SQL)
            .mappings()
            .one()
        )

        by_recruiter = (
            connection
            .execute(RECRUITER_LEVEL_SQL)
            .mappings()
            .all()
        )

        monthly = (
            connection
            .execute(MONTHLY_BEHAVIOUR_SQL)
            .mappings()
            .all()
        )

    return {
        "overall": dict(overall),
        "by_recruiter": [
            dict(x)
            for x in by_recruiter
        ],
        "over_time": [
            dict(x)
            for x in monthly
        ],
    }


@app.get("/api/time-to-decision")
def time_to_decision():
    with engine.connect() as connection:
        overall = (
            connection.execute(
                text(
                    """
                    SELECT
                        COUNT(*) AS n,
                        AVG(
                            EXTRACT(
                                EPOCH FROM
                                (decision_at - created_at)
                            ) / 3600.0
                        ) AS mean_hours,
                        PERCENTILE_CONT(0.5)
                        WITHIN GROUP (
                            ORDER BY
                            EXTRACT(
                                EPOCH FROM
                                (decision_at - created_at)
                            ) / 3600.0
                        ) AS median_hours
                    FROM applications
                    WHERE
                        decision_at IS NOT NULL
                        AND decision_at > created_at
                    """
                )
            )
            .mappings()
            .one()
        )

        by_ai = (
            connection
            .execute(TIME_TO_DECISION_SQL)
            .mappings()
            .all()
        )

    return {
        "overall": dict(overall),
        "by_ai_viewed_predecision": [
            dict(x)
            for x in by_ai
        ],
        "caveat": (
            "Observational comparison; AI viewing is a "
            "recruiter choice and is not causal evidence."
        ),
    }


@app.get("/api/score-time")
def score_time():
    data = read_df(SCORE_TIME_SQL)

    if data.empty:
        return {"bins": []}

    bins = [
        0,
        0.2,
        0.4,
        0.6,
        0.8,
        1.000001,
    ]

    labels = [
        "0.0-0.2",
        "0.2-0.4",
        "0.4-0.6",
        "0.6-0.8",
        "0.8-1.0",
    ]

    out = []

    for system, col in [
        ("Rule", "rule_score"),
        ("LLM", "llm_score"),
    ]:
        d = data.copy()

        d["score_bin"] = pd.cut(
            d[col],
            bins=bins,
            labels=labels,
            include_lowest=True,
        )

        grouped = (
            d.groupby(
                "score_bin",
                observed=False,
            )["decision_hours"]
            .agg(
                [
                    "count",
                    "mean",
                    "median",
                ]
            )
            .reset_index()
        )

        for _, row in grouped.iterrows():
            out.append(
                {
                    "system": system,
                    "score_bin": str(
                        row.score_bin
                    ),
                    "n": int(row["count"]),
                    "mean_hours": (
                        None
                        if pd.isna(row["mean"])
                        else float(row["mean"])
                    ),
                    "median_hours": (
                        None
                        if pd.isna(row["median"])
                        else float(row["median"])
                    ),
                }
            )

    return {"bins": out}



@app.get("/api/llm-score-distribution")
def llm_score_distribution():
    """
    Descriptive LLM score distribution by model version and observed outcome.

    Returns quantiles used by the dashboard box plots. Pending applications are
    excluded because the plot is explicitly stratified by recruiter outcome.
    """
    data = read_df(APPLICATION_METRICS_SQL)
    data = data.dropna(
        subset=["llm_score", "llm_model_version", "recruiter_decision"]
    ).copy()

    data = data[
        data["recruiter_decision"].isin(
            ["rejected", "interviewed", "hired"]
        )
    ]

    groups = []
    for (model_version, outcome), group in data.groupby(
        ["llm_model_version", "recruiter_decision"],
        dropna=False,
    ):
        score = pd.to_numeric(group["llm_score"], errors="coerce").dropna()
        if score.empty:
            continue

        groups.append(
            {
                "model_version": str(model_version),
                "outcome": str(outcome),
                "n": int(len(score)),
                "p10": float(score.quantile(0.10)),
                "p25": float(score.quantile(0.25)),
                "median": float(score.quantile(0.50)),
                "p75": float(score.quantile(0.75)),
                "p90": float(score.quantile(0.90)),
            }
        )

    return {
        "score_scale": "0-1 normalized",
        "groups": groups,
    }


@app.get("/api/llm-score-bands")
def llm_score_bands():
    """
    Empirical positive recruiter-outcome rate by LLM score band and model version.

    Pending applications are excluded from the outcome rate. This is a
    descriptive calibration-style view, not a threshold analysis.
    """
    data = read_df(APPLICATION_METRICS_SQL)

    bands = score_band_relationship(
        data,
        score_col="llm_score",
        positive_col="positive",
        model_col="llm_model_version",
    )

    # Keep the dashboard response naming stable.
    for row in bands:
        if "llm_model_version" in row:
            row["model_version"] = row.pop("llm_model_version")

    return {
        "score_scale": "0-1 normalized",
        "bands": bands,
    }


@app.get("/api/kaplan-meier")
def kaplan_meier():
    """
    Global application-level Kaplan-Meier time-to-decision analysis.

    Applications without a recruiter decision are administratively censored at
    the fixed dataset end. AI-viewed vs not-viewed is observational, not causal.
    Recruiter-specific curves are intentionally not exposed because multiple
    recruiters can interact with the same application.
    """
    data = read_df(SURVIVAL_SQL)

    if data.empty:
        return {
            "t0": "application_created",
            "event": "recruiter_decision",
            "groups": {},
            "curves": {},
            "caveat": "No survival data available.",
        }

    km_groups = kaplan_meier_curve(
        data,
        duration_col="duration_hours",
        event_col="event_observed",
        group_col="ai_viewed_predecision",
    )

    curve_data = {"ai_viewed": [], "ai_not_viewed": []}
    group_data = {
        "ai_viewed": {
            "n": 0,
            "events": 0,
            "censored": 0,
            "median_hours": None,
        },
        "ai_not_viewed": {
            "n": 0,
            "events": 0,
            "censored": 0,
            "median_hours": None,
        },
    }

    for result in km_groups:
        raw_group = str(result.get("group", "")).strip().lower()
        is_viewed = raw_group in {"true", "1", "1.0"}
        key = "ai_viewed" if is_viewed else "ai_not_viewed"

        group_data[key] = {
            "n": int(result.get("n", 0)),
            "events": int(result.get("events", 0)),
            "censored": int(result.get("censored", 0)),
            "median_hours": result.get("median_hours"),
        }

        for point in result.get("survival_curve", []):
            curve_data[key].append(
                {
                    "time_hours": float(point["time_hours"]),
                    "survival_probability": float(point["survival"]),
                    "at_risk": int(point["at_risk"]),
                    "events": int(point["events"]),
                    "censored": int(point["censored"]),
                }
            )

    return {
        "t0": "application_created",
        "event": "recruiter_decision",
        "study_end": (
            "fixed analytical dataset end "
            "(administrative censoring for missing decisions)"
        ),
        "groups": group_data,
        "curves": curve_data,
        "caveat": (
            "Observational comparison; AI viewing is a recruiter choice and "
            "should not be interpreted as a causal effect on decision speed."
        ),
    }

@app.get("/api/calibration")
def calibration():
    """
    Empirical score reliability for Rule and LLM scores.

    Returns observed positive recruiter-outcome rates by score band.
    Pending applications are excluded because no supervised outcome is available.

    The score values are treated as ranking/match scores rather than validated
    probabilities, so calibration gaps are descriptive rather than probabilistic
    calibration claims.
    """
    data = read_df(APPLICATION_METRICS_SQL)

    rule_bands = score_band_relationship(
        data,
        score_col="rule_score",
        positive_col="positive",
        model_col=None,
    )

    llm_bands = score_band_relationship(
        data,
        score_col="llm_score",
        positive_col="positive",
        model_col=None,
    )

    llm_model_bands = score_band_relationship(
        data,
        score_col="llm_score",
        positive_col="positive",
        model_col="llm_model_version",
    )

    for row in llm_model_bands:
        if "llm_model_version" in row:
            row["model_version"] = row.pop("llm_model_version")

    def summarize(bands):
        if not bands:
            return {
                "n": 0,
                "weighted_absolute_gap": None,
            }

        total_n = sum(int(row["n"]) for row in bands)

        weighted_gap = (
            sum(
                int(row["n"]) * abs(float(row["calibration_gap"]))
                for row in bands
            )
            / total_n
            if total_n
            else None
        )

        return {
            "n": total_n,
            "weighted_absolute_gap": weighted_gap,
        }

    return {
        "interpretation": {
            "positive": "interviewed or hired",
            "negative": "rejected",
            "pending": "excluded",
            "caveat": (
                "Scores are treated as ranking or match scores rather than "
                "validated probabilities. Calibration gaps are therefore "
                "descriptive score-reliability diagnostics."
            ),
        },
        "rule": {
            "summary": summarize(rule_bands),
            "bands": rule_bands,
        },
        "llm": {
            "summary": summarize(llm_bands),
            "bands": llm_bands,
        },
        "llm_by_model_version": llm_model_bands,
    }
 