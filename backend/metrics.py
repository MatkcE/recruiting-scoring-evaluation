from typing import Optional

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


DEFAULT_THRESHOLD = 0.70
DEFAULT_TOP_K = 500
DEFAULT_DIVERGENCE_QUANTILE = 0.80


def _safe_float(value):
    return None if pd.isna(value) else float(value)


def classification_metrics(
    df: pd.DataFrame,
    score_col: str,
    threshold: float = DEFAULT_THRESHOLD,
):
    """
    Evaluate a continuous score against the recruiter-outcome proxy.

    Primary metrics are threshold-independent:
      - ROC-AUC
      - PR-AUC / average precision

    Secondary metrics describe a configured operating point:
      - precision, recall, specificity, F1, balanced accuracy
      - FPR / FNR and confusion-matrix counts

    Pending applications are excluded because they do not have an observed
    recruiter outcome. The threshold is an analytical operating point only;
    it is not assumed to be optimal or validated.
    """
    d = df[[score_col, "positive"]].copy()
    d[score_col] = pd.to_numeric(d[score_col], errors="coerce")
    d["positive"] = pd.to_numeric(d["positive"], errors="coerce")
    d = d.dropna(subset=[score_col, "positive"])

    if d.empty:
        return {"n": 0}

    y_true = d["positive"].astype(int)
    y_score = d[score_col].astype(float)
    binary = y_true.nunique() == 2

    auc = float(roc_auc_score(y_true, y_score)) if binary else None
    pr_auc = float(average_precision_score(y_true, y_score)) if binary else None

    y_pred = (y_score >= float(threshold)).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()

    specificity = tn / (tn + fp) if (tn + fp) else np.nan

    return {
        "n": int(len(d)),
        "positive_rate": float(y_true.mean()),
        # Primary, threshold-independent metrics.
        "auc": auc,
        "pr_auc": pr_auc,
        # Secondary operating-point metrics.
        "threshold": float(threshold),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall_sensitivity": float(recall_score(y_true, y_pred, zero_division=0)),
        "specificity": float(specificity) if np.isfinite(specificity) else None,
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "false_positive_rate": float(fp / (fp + tn)) if (fp + tn) else None,
        "false_negative_rate": float(fn / (fn + tp)) if (fn + tp) else None,
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def ranking_metrics(
    df: pd.DataFrame,
    score_col: str,
    k: int = DEFAULT_TOP_K,
):
    """Evaluate a continuous score as a ranking signal without thresholding."""
    cols = [score_col, "positive"]
    if "application_id" in df.columns:
        cols.insert(0, "application_id")

    d = df[cols].copy()
    d[score_col] = pd.to_numeric(d[score_col], errors="coerce")
    d["positive"] = pd.to_numeric(d["positive"], errors="coerce")
    d = d.dropna(subset=[score_col, "positive"])

    if d.empty:
        return {
            "n": 0,
            "k": 0,
            "precision_at_k": None,
            "recall_at_k": None,
            "lift_at_k": None,
        }

    # application_id is used only as a deterministic tie-breaker for equal scores.
    # Keep the fallback for unit-test DataFrames that do not contain an ID.
    if "application_id" in d.columns:
        d = d.sort_values(
            [score_col, "application_id"],
            ascending=[False, True],
            kind="mergesort",
        )
    else:
        d = d.sort_values(score_col, ascending=False, kind="mergesort")

    k = min(max(int(k), 0), len(d))

    if k == 0:
        return {
            "n": int(len(d)),
            "k": 0,
            "precision_at_k": None,
            "recall_at_k": None,
            "lift_at_k": None,
        }

    top = d.head(k)
    baseline = d["positive"].mean()
    total_positive = d["positive"].sum()

    return {
        "n": int(len(d)),
        "k": int(k),
        "precision_at_k": float(top["positive"].mean()),
        "recall_at_k": (
            float(top["positive"].sum() / total_positive)
            if total_positive
            else None
        ),
        "lift_at_k": (
            float(top["positive"].mean() / baseline)
            if baseline
            else None
        ),
    }


def continuous_agreement_metrics(
    df,
    rule_col="rule_score",
    llm_col="llm_score",
    outcome_col="positive",
    divergence_quantile=0.80,
):
    """
    Compare Rule and LLM as continuous scores.

    Score-vs-score statistics use all rows with both scores, including pending
    applications. Outcome-based divergence statistics use only rows with an
    observed outcome proxy.

    Directional divergence is defined separately in each direction:
    - strong LLM-favored: upper tail of (LLM - Rule)
    - strong Rule-favored: lower tail of (LLM - Rule)

    The quantile is descriptive and is not a validated business cutoff.
    """
    cols = [rule_col, llm_col]
    scores = df[cols].copy()

    for col in cols:
        scores[col] = pd.to_numeric(scores[col], errors="coerce")

    scores = scores.dropna(subset=cols)

    if scores.empty:
        return {"n": 0}

    scores["score_gap"] = scores[llm_col] - scores[rule_col]
    scores["abs_score_gap"] = scores["score_gap"].abs()

    pearson = scores[rule_col].corr(scores[llm_col], method="pearson")
    spearman = scores[rule_col].corr(scores[llm_col], method="spearman")

    result = {
        "n": int(len(scores)),
        "pearson_correlation": None if pd.isna(pearson) else float(pearson),
        "spearman_correlation": None if pd.isna(spearman) else float(spearman),
        "mean_score_gap_llm_minus_rule": float(scores["score_gap"].mean()),
        "median_score_gap_llm_minus_rule": float(scores["score_gap"].median()),
        "mean_absolute_gap": float(scores["abs_score_gap"].mean()),
        "gap_p10": float(scores["score_gap"].quantile(0.10)),
        "gap_p25": float(scores["score_gap"].quantile(0.25)),
        "gap_p75": float(scores["score_gap"].quantile(0.75)),
        "gap_p90": float(scores["score_gap"].quantile(0.90)),
    }

    outcome = df[[rule_col, llm_col, outcome_col]].copy()
    for col in [rule_col, llm_col, outcome_col]:
        outcome[col] = pd.to_numeric(outcome[col], errors="coerce")

    outcome = outcome.dropna(subset=[rule_col, llm_col, outcome_col])
    tail = 1.0 - float(divergence_quantile)

    if outcome.empty or tail <= 0 or tail >= 0.5:
        result["directional_divergence"] = {
            "definition": "upper and lower tails of LLM-minus-Rule score gap",
            "tail_share": tail,
            "llm_favored": {"n": 0, "gap_cutoff": None, "positive_rate": None},
            "rule_favored": {"n": 0, "gap_cutoff": None, "positive_rate": None},
        }
        return result

    outcome["score_gap"] = outcome[llm_col] - outcome[rule_col]
    lower_cutoff = outcome["score_gap"].quantile(tail)
    upper_cutoff = outcome["score_gap"].quantile(divergence_quantile)

    rule_favored = outcome[outcome["score_gap"] <= lower_cutoff].copy()
    llm_favored = outcome[outcome["score_gap"] >= upper_cutoff].copy()

    result["directional_divergence"] = {
        "definition": (
            "direction-specific tails of LLM-minus-Rule score gap; "
            "descriptive, not a validated decision cutoff"
        ),
        "tail_share": float(tail),
        "llm_favored": {
            "n": int(len(llm_favored)),
            "gap_cutoff": float(upper_cutoff),
            "mean_gap": float(llm_favored["score_gap"].mean()) if len(llm_favored) else None,
            "positive_rate": float(llm_favored[outcome_col].mean()) if len(llm_favored) else None,
        },
        "rule_favored": {
            "n": int(len(rule_favored)),
            "gap_cutoff": float(lower_cutoff),
            "mean_gap": float(rule_favored["score_gap"].mean()) if len(rule_favored) else None,
            "positive_rate": float(rule_favored[outcome_col].mean()) if len(rule_favored) else None,
        },
    }
    return result

def agreement_metrics(
    df: pd.DataFrame,
    rule_col: str = "rule_score",
    llm_col: str = "llm_score",
    threshold: float = DEFAULT_THRESHOLD,
):
    """
    Compare Rule and LLM at the configured operating point.

    Agreement/disagreement counts use every application with both scores,
    including pending applications, because score-to-score agreement does not
    require an observed outcome. Outcome alignment within disagreements uses
    only applications with an observed recruiter decision.

    This is secondary to the continuous comparison above.
    """
    cols = [rule_col, llm_col]
    if "positive" in df.columns:
        cols.append("positive")

    d = df[cols].copy()
    d[rule_col] = pd.to_numeric(d[rule_col], errors="coerce")
    d[llm_col] = pd.to_numeric(d[llm_col], errors="coerce")
    if "positive" in d.columns:
        d["positive"] = pd.to_numeric(d["positive"], errors="coerce")

    d = d.dropna(subset=[rule_col, llm_col])
    if d.empty:
        return {"n": 0}

    d["rule_high"] = (d[rule_col] >= float(threshold)).astype(int)
    d["llm_high"] = (d[llm_col] >= float(threshold)).astype(int)
    d["agreement"] = d["rule_high"] == d["llm_high"]

    dis = d.loc[~d["agreement"]].copy()
    dis_observed = (
        dis.dropna(subset=["positive"]).copy()
        if "positive" in dis.columns
        else dis.iloc[0:0].copy()
    )

    rule_match = (
        float((dis_observed["rule_high"] == dis_observed["positive"]).mean())
        if len(dis_observed)
        else None
    )
    llm_match = (
        float((dis_observed["llm_high"] == dis_observed["positive"]).mean())
        if len(dis_observed)
        else None
    )

    agreement_observed = (
        d.loc[d["agreement"]].dropna(subset=["positive"])
        if "positive" in d.columns
        else d.iloc[0:0].copy()
    )

    return {
        "n": int(len(d)),
        "threshold": float(threshold),
        "agreement_n": int(d["agreement"].sum()),
        "disagreement_n": int((~d["agreement"]).sum()),
        "agreement_rate": float(d["agreement"].mean()),
        "disagreement_rate": float((~d["agreement"]).mean()),
        "rule_high_llm_low": int(
            ((d["rule_high"] == 1) & (d["llm_high"] == 0)).sum()
        ),
        "rule_low_llm_high": int(
            ((d["rule_high"] == 0) & (d["llm_high"] == 1)).sum()
        ),
        "n_disagreement_with_observed_outcome": int(len(dis_observed)),
        "positive_rate_agreement": (
            float(agreement_observed["positive"].mean())
            if len(agreement_observed)
            else None
        ),
        "positive_rate_disagreement": (
            float(dis_observed["positive"].mean())
            if len(dis_observed)
            else None
        ),
        "rule_matches_outcome_proxy_in_disagreement": rule_match,
        "llm_matches_outcome_proxy_in_disagreement": llm_match,
        # Backward compatibility for the current dashboard.
        "rule_correct_in_disagreement": rule_match,
        "llm_correct_in_disagreement": llm_match,
    }


def score_band_relationship(
    df: pd.DataFrame,
    score_col: str,
    positive_col: str = "positive",
    model_col: str = "model_version",
    band_width: float = 0.10,
):
    """Empirical observed positive rate by continuous score band."""
    d = df.dropna(subset=[score_col, positive_col]).copy()
    d[score_col] = pd.to_numeric(d[score_col], errors="coerce")
    d[positive_col] = pd.to_numeric(d[positive_col], errors="coerce")
    d = d.dropna(subset=[score_col, positive_col])
    d = d[d[score_col].between(0.0, 1.0, inclusive="both")].copy()

    if d.empty:
        return []

    width = float(band_width)
    if width <= 0 or width > 1:
        raise ValueError("band_width must be in (0, 1]")

    band_index = np.floor(d[score_col] / width).astype(int)
    max_index = int(np.floor((1.0 - 1e-12) / width))
    d["band_index"] = np.minimum(band_index, max_index)
    d["score_min"] = d["band_index"] * width
    d["score_max"] = np.minimum(d["score_min"] + width, 1.0)
    d["score_mid"] = (d["score_min"] + d["score_max"]) / 2

    group_cols = ["score_min", "score_max", "score_mid"]
    if model_col in d.columns:
        group_cols.insert(0, model_col)

    grouped = (
    d.groupby(group_cols, dropna=False)
    .agg(
        n=(positive_col, "size"),
        mean_score=(score_col, "mean"),
        positive_rate=(positive_col, "mean"),
    )
    .reset_index()
    .sort_values(group_cols)
)

    grouped["calibration_gap"] = (
        grouped["positive_rate"] - grouped["mean_score"]
)

    return grouped.to_dict(orient="records") 


def continuous_score_relationship(
    df: pd.DataFrame,
    score_col: str,
    positive_col: str = "positive",
):
    """Return observed score/outcome pairs for optional visualization."""
    d = df.dropna(subset=[score_col, positive_col]).copy()
    d[score_col] = pd.to_numeric(d[score_col], errors="coerce")
    d[positive_col] = pd.to_numeric(d[positive_col], errors="coerce")
    d = d.dropna(subset=[score_col, positive_col])
    return d.to_dict(orient="records")


def kaplan_meier_curve(
    df: pd.DataFrame,
    duration_col: str = "duration_hours",
    event_col: str = "event_observed",
    group_col: Optional[str] = None,
):
    """
    Return JSON-friendly Kaplan-Meier curves.

    Event=1 means a recruiter decision was observed. Event=0 is right-censored
    at the analytical study end. Optional[str] keeps Python 3.9 compatibility.
    """
    d = df.copy()
    d[duration_col] = pd.to_numeric(d[duration_col], errors="coerce")
    d[event_col] = pd.to_numeric(d[event_col], errors="coerce").fillna(0).astype(int)
    d = d.dropna(subset=[duration_col])
    d = d[d[duration_col] >= 0]

    grouped = [(None, d)] if group_col is None else list(
        d.groupby(group_col, dropna=False, sort=True)
    )

    results = []
    for group, g in grouped:
        g = g.sort_values(duration_col)
        n = len(g)
        if n == 0:
            continue

        times = np.sort(g[duration_col].unique())
        at_risk = n
        survival = 1.0
        curve = [
            {
                "time_hours": 0.0,
                "survival": 1.0,
                "at_risk": int(n),
                "events": 0,
                "censored": 0,
            }
        ]
        median = None

        for t in times:
            events = int(((g[duration_col] == t) & (g[event_col] == 1)).sum())
            censored = int(((g[duration_col] == t) & (g[event_col] == 0)).sum())

            if at_risk > 0 and events:
                survival *= 1.0 - events / at_risk

            curve.append(
                {
                    "time_hours": float(t),
                    "survival": float(survival),
                    "at_risk": int(at_risk),
                    "events": events,
                    "censored": censored,
                }
            )

            if median is None and survival <= 0.5:
                median = float(t)

            at_risk -= events + censored

        results.append(
            {
                "group": None if group is None or pd.isna(group) else str(group),
                "n": int(n),
                "events": int(g[event_col].sum()),
                "censored": int((g[event_col] == 0).sum()),
                "median_hours": median,
                "survival_curve": curve,
            }
        )

    return results
 