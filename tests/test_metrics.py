import pandas as pd
import pytest

from backend.metrics import (
    agreement_metrics,
    classification_metrics,
    continuous_agreement_metrics,
    kaplan_meier_curve,
    ranking_metrics,
    score_band_relationship,
)


def sample():
    return pd.DataFrame(
        {
            "rule_score": [0.9, 0.8, 0.2, 0.1],
            "llm_score": [0.8, 0.3, 0.7, 0.2],
            "positive": [1, 1, 0, 0],
        }
    )


def test_classification_metrics():
    result = classification_metrics(sample(), "rule_score", 0.7)

    assert result["tp"] == 2
    assert result["tn"] == 2
    assert result["fp"] == 0
    assert result["fn"] == 0
    assert result["precision"] == 1.0
    assert result["recall_sensitivity"] == 1.0
    assert result["specificity"] == 1.0


def test_classification_metrics_with_false_positives_and_negatives():
    df = pd.DataFrame(
        {
            "score": [0.9, 0.8, 0.6, 0.2],
            "positive": [1, 0, 1, 0],
        }
    )

    result = classification_metrics(df, "score", 0.7)

    assert result["tp"] == 1
    assert result["tn"] == 1
    assert result["fp"] == 1
    assert result["fn"] == 1
    assert result["precision"] == 0.5
    assert result["recall_sensitivity"] == 0.5


def test_classification_metrics_excludes_pending_outcomes():
    df = pd.DataFrame(
        {
            "score": [0.9, 0.8, 0.2],
            "positive": [1, None, 0],
        }
    )

    result = classification_metrics(df, "score", 0.7)

    assert result["n"] == 2
    assert result["tp"] == 1
    assert result["tn"] == 1
    assert result["positive_rate"] == 0.5


def test_auc_single_class_is_none():
    df = pd.DataFrame(
        {
            "score": [0.1, 0.2, 0.3],
            "positive": [1, 1, 1],
        }
    )

    result = classification_metrics(df, "score")

    assert result["auc"] is None
    assert result["pr_auc"] is None 


def test_ranking_metrics():
    result = ranking_metrics(sample(), "rule_score", 2)

    assert result["k"] == 2
    assert result["precision_at_k"] == 1.0
    assert result["recall_at_k"] == 1.0
    assert result["lift_at_k"] == 2.0


def test_ranking_metrics_with_k_larger_than_dataset():
    result = ranking_metrics(sample(), "rule_score", 10)

    assert result["k"] == 4
    assert result["precision_at_k"] == 0.5
    assert result["recall_at_k"] == 1.0
    assert result["lift_at_k"] == 1.0


def test_agreement_metrics():
    result = agreement_metrics(sample(), threshold=0.7)

    assert result["agreement_n"] == 2
    assert result["disagreement_n"] == 2
    assert result["agreement_rate"] == 0.5


def test_agreement_uses_pending_for_score_agreement_but_not_outcome_alignment():
    df = pd.DataFrame(
        {
            "rule_score": [0.9, 0.2, 0.9],
            "llm_score": [0.8, 0.8, 0.2],
            "positive": [1, None, 0],
        }
    )

    result = agreement_metrics(df, threshold=0.7)

    # All three rows have both scores, so all three contribute to agreement.
    assert result["n"] == 3
    assert result["agreement_n"] == 1
    assert result["disagreement_n"] == 2

    # Only one disagreement has an observed recruiter outcome.
    assert result["n_disagreement_with_observed_outcome"] == 1
    assert result["rule_matches_outcome_proxy_in_disagreement"] == 0.0
    assert result["llm_matches_outcome_proxy_in_disagreement"] == 1.0


def test_continuous_agreement_includes_pending_but_directional_outcomes_do_not():
    df = pd.DataFrame(
        {
            "rule_score": [0.1, 0.2, 0.8, 0.9, 0.5],
            "llm_score": [0.9, 0.7, 0.3, 0.1, 0.6],
            "positive": [1, None, 0, 0, 1],
        }
    )

    result = continuous_agreement_metrics(
        df,
        divergence_quantile=0.75,
    )

    # Continuous score-to-score statistics use every row with both scores.
    assert result["n"] == 5

    divergence = result["directional_divergence"]
    assert divergence["tail_share"] == pytest.approx(0.25)
    assert divergence["llm_favored"]["n"] >= 1
    assert divergence["rule_favored"]["n"] >= 1
    assert divergence["llm_favored"]["positive_rate"] is not None
    assert divergence["rule_favored"]["positive_rate"] is not None


def test_score_band_relationship_places_exact_one_in_final_band():
    df = pd.DataFrame(
        {
            "score": [0.0, 0.09, 0.85, 0.99, 1.0],
            "positive": [0, 1, 1, 0, 1],
        }
    )

    result = score_band_relationship(
        df,
        "score",
        model_col="missing_model_column",
        band_width=0.1,
    )

    final_band = next(
        row
        for row in result
        if row["score_min"] == pytest.approx(0.9)
        and row["score_max"] == pytest.approx(1.0)
    )

    assert final_band["n"] == 2
    assert final_band["positive_rate"] == pytest.approx(0.5)


def test_score_band_relationship_excludes_pending_outcomes():
    df = pd.DataFrame(
        {
            "score": [0.15, 0.16, 0.17],
            "positive": [1, None, 0],
        }
    )

    result = score_band_relationship(
        df,
        "score",
        model_col="missing_model_column",
        band_width=0.1,
    )

    assert len(result) == 1
    assert result[0]["n"] == 2
    assert result[0]["positive_rate"] == pytest.approx(0.5)

def test_score_band_relationship_adds_mean_score_and_calibration_gap():
    df = pd.DataFrame(
        {
            "score": [0.21, 0.29],
            "positive": [0, 1],
        }
    )

    result = score_band_relationship(
        df,
        "score",
        model_col="missing_model_column",
        band_width=0.1,
    )

    assert len(result) == 1

    band = result[0]
    assert band["n"] == 2
    assert band["mean_score"] == pytest.approx(0.25)
    assert band["positive_rate"] == pytest.approx(0.5)
    assert band["calibration_gap"] == pytest.approx(0.25)


def test_score_band_relationship_groups_by_model_version():
    df = pd.DataFrame(
        {
            "score": [0.61, 0.69, 0.62, 0.68],
            "positive": [1, 1, 0, 0],
            "model_version": ["v1", "v1", "v2", "v2"],
        }
    )

    result = score_band_relationship(
        df,
        "score",
        model_col="model_version",
        band_width=0.1,
    )

    assert len(result) == 2

    v1 = next(row for row in result if row["model_version"] == "v1")
    v2 = next(row for row in result if row["model_version"] == "v2")

    assert v1["n"] == 2
    assert v1["positive_rate"] == pytest.approx(1.0)
    assert v1["mean_score"] == pytest.approx(0.65)
    assert v1["calibration_gap"] == pytest.approx(0.35)

    assert v2["n"] == 2
    assert v2["positive_rate"] == pytest.approx(0.0)
    assert v2["mean_score"] == pytest.approx(0.65)
    assert v2["calibration_gap"] == pytest.approx(-0.65)


def test_kaplan_meier_curve_handles_censoring_and_groups():
    df = pd.DataFrame(
        {
            "duration_hours": [1, 2, 2, 4, 5, 6],
            "event_observed": [1, 1, 0, 1, 0, 1],
            "ai_viewed": [True, True, True, False, False, False],
        }
    )

    result = kaplan_meier_curve(
        df,
        "duration_hours",
        "event_observed",
        "ai_viewed",
    )

    assert len(result) == 2
    assert all("survival_curve" in group for group in result)
    assert all(group["n"] == 3 for group in result)

    viewed = next(x for x in result if x["group"] == "True")
    assert viewed["events"] == 2
    assert viewed["censored"] == 1
    assert viewed["median_hours"] == 2.0
    assert viewed["survival_curve"][-1]["survival"] == pytest.approx(1 / 3)


def test_kaplan_meier_curve_group_without_events():
    df = pd.DataFrame(
        {
            "duration_hours": [1, 2, 3],
            "event_observed": [0, 0, 0],
            "ai_viewed": [True, True, True],
        }
    )

    result = kaplan_meier_curve(
        df,
        "duration_hours",
        "event_observed",
        "ai_viewed",
    )

    assert len(result) == 1

    group = result[0]
    assert group["n"] == 3
    assert group["events"] == 0
    assert group["censored"] == 3
    assert group["median_hours"] is None
    assert group["survival_curve"][-1]["survival"] == 1.0
