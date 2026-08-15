"""Reproduce deeper diagnostic findings reported in ANALYSIS.md."""

import os

import pandas as pd
from sklearn.metrics import roc_auc_score

from backend.database import engine
from backend.metrics import classification_metrics
from backend.queries import (
    HEALTHCARE_MATCH_AUDIT_SQL,
    MODEL_VERSION_AUDIT_SQL,
)


THRESHOLD = float(os.getenv("SCORE_THRESHOLD", "0.70"))

def read_df(query) -> pd.DataFrame:
    with engine.connect() as connection:
        return pd.read_sql(query, connection)


def print_healthcare_audit() -> None:
    df = read_df(HEALTHCARE_MATCH_AUDIT_SQL)

    print("\n" + "=" * 72)
    print("HEALTHCARE PREFERENCE × APPLIED JOB FAMILY")
    print("=" * 72)

    display = df.copy()

    for col in ["positive_rate", "mean_rule_score", "mean_llm_score"]:
        display[col] = display[col].round(3)

    print(display.to_string(index=False))


def print_model_version_audit() -> None:
    df = read_df(MODEL_VERSION_AUDIT_SQL)

    print("\n" + "=" * 72)
    print("LLM MODEL-VERSION STABILITY")
    print("=" * 72)

    rows = []

    for model_version, group in df.groupby("model_version"):
        metrics = classification_metrics(
            group,
            score_col="llm_score",
            threshold=THRESHOLD,
        )

        rows.append(
            {
                "model_version": model_version,
                "n": len(group),
                "positive_rate": group["positive"].mean(),
                "mean_llm_score": group["llm_score"].mean(),
                "median_llm_score": group["llm_score"].median(),
                "share_score_ge_0_70": (group["llm_score"] >= THRESHOLD).mean(),
                "roc_auc": roc_auc_score(
                    group["positive"],
                    group["llm_score"],
                ),
                "precision_at_0_70": metrics["precision"],
                "recall_at_0_70": metrics["recall_sensitivity"],
                "fpr_at_0_70": metrics["false_positive_rate"],
            }
        )

    result = pd.DataFrame(rows)

    numeric_cols = [
        "positive_rate",
        "mean_llm_score",
        "median_llm_score",
        "share_score_ge_0_70",
        "roc_auc",
        "precision_at_0_70",
        "recall_at_0_70",
        "fpr_at_0_70",
    ]

    result[numeric_cols] = result[numeric_cols].round(3)

    print(result.to_string(index=False))


def main() -> None:
    print_healthcare_audit()
    print_model_version_audit()


if __name__ == "__main__":
    main()