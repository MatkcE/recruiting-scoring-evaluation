import os
from typing import Any, Dict, Optional

import pandas as pd
import plotly.graph_objects as go
import requests
import streamlit as st

API_BASE = os.getenv("RECRUITING_API_URL", "http://127.0.0.1:8000").rstrip("/")

st.set_page_config(
    page_title="Recruiting AI Quality",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .block-container { padding-top: 2rem; padding-bottom: 3rem; }
    .hero {
        padding: 1.2rem 1.4rem;
        border: 1px solid rgba(128,128,128,.22);
        border-radius: 14px;
        margin-bottom: 1.2rem;
    }
    .hero h1 { margin-bottom: .2rem; }
    .hero p { margin: 0; color: #666; }
    .finding {
        padding: 1rem 1.1rem;
        border-radius: 12px;
        border-left: 5px solid #d97706;
        background: rgba(217,119,6,.08);
        margin: .5rem 0 1rem 0;
    }
    .finding strong { display: block; margin-bottom: .25rem; }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data(ttl=60)
def get_json(path: str, params: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    response = requests.get(f"{API_BASE}{path}", params=params, timeout=15)
    response.raise_for_status()
    return response.json()


def safe_get(path: str, params=None):
    try:
        return get_json(path, params)
    except Exception as exc:
        st.error(f"Could not load {path}: {exc}")
        return None


def pct(x):
    if x is None or pd.isna(x):
        return "—"
    return f"{100 * float(x):.1f}%"


def num(x, digits=3):
    if x is None or pd.isna(x):
        return "—"
    return f"{float(x):.{digits}f}"


def chart(fig, height=380):
    fig.update_layout(
        height=height,
        margin=dict(l=20, r=20, t=55, b=30),
        legend=dict(orientation="h", yanchor="bottom", y=1.02),
    )
    st.plotly_chart(fig, use_container_width=True, config={"displaylogo": False})


def dataframe(df, height=None):
    # Explicit integer width avoids the Streamlit width-type error seen with
    # some Streamlit/pandas combinations when use_container_width=True is used.
    kwargs = {"hide_index": True, "width": 1000}
    if height is not None:
        kwargs["height"] = height
    st.dataframe(df, **kwargs)


def metric_table(items):
    rows = []
    for item in items:
        rows.append({
            "System": item.get("system"),
            "ROC-AUC": item.get("auc"),
            "PR-AUC": item.get("pr_auc"),
            "Precision": item.get("precision"),
            "Recall": item.get("recall_sensitivity"),
            "Specificity": item.get("specificity"),
            "F1": item.get("f1"),
        })
    df = pd.DataFrame(rows)
    if not df.empty:
        dataframe(df.style.format({c: "{:.3f}" for c in df.columns[1:]}))


# ------------------------------------------------------------
# LOAD CORE DATA
# ------------------------------------------------------------

overview = safe_get("/api/overview")
agreement = safe_get("/api/agreement")
effectiveness = safe_get("/api/effectiveness")
recruiters = safe_get("/api/recruiter-behaviour")
llm_distribution = safe_get("/api/llm-score-distribution")
score_bands = safe_get("/api/llm-score-bands")
calibration = safe_get("/api/calibration")

if not overview or not effectiveness:
    st.stop()

pop = overview.get("population", {})
eff = effectiveness.get("metrics", {})

if eff:
    rule = eff.get("rule", {})
    llm = eff.get("llm", {})
else:
    items = overview.get("effectiveness", [])
    rule = next((x for x in items if x.get("system", "").lower() == "rule"), {})
    llm = next((x for x in items if x.get("system", "").lower() == "llm"), {})


# ------------------------------------------------------------
# HEADER — deliberately BEFORE tabs/content
# ------------------------------------------------------------

st.markdown(
    """
    <div class="hero">
        <h1>Recruiting AI Quality Dashboard</h1>
        <p>Evaluating the deterministic rule matcher and advisory LLM scorer against recruiter decisions.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

st.caption(
    "Ground truth proxy: interviewed + hired = positive; rejected = negative. "
    "Pending applications are excluded from outcome-based metrics."
)


tabs = st.tabs([
    "Overview",
    "Effectiveness",
    "Agreement",
    "Segments",
    "Recruiters",
    "Time to Decision",
])


# ============================================================
# OVERVIEW
# ============================================================

with tabs[0]:
    st.subheader("Executive overview")

    n_all = pop.get("n_all", 0)
    n_viewed = pop.get("n_ai_viewed", 0)
    n_outcomes = pop.get("n_observed_outcome", 0)
    n_positive = pop.get("n_positive", 0)

    c = st.columns(5)
    c[0].metric("Applications", f"{n_all:,}")
    c[1].metric("AI score viewed", pct(n_viewed / n_all if n_all else None))
    c[2].metric("Observed outcomes", f"{n_outcomes:,}")
    c[3].metric("Positive outcomes", f"{n_positive:,}")
    c[4].metric("Positive rate", pct(n_positive / n_outcomes if n_outcomes else None))

    st.divider()
    st.subheader("The headline result")

    a, b = st.columns(2)
    with a:
        st.metric("Rule ROC-AUC", num(rule.get("auc")))
        st.metric("Rule PR-AUC", num(rule.get("pr_auc")))
    with b:
        st.metric("LLM ROC-AUC", num(llm.get("auc")))
        st.metric("LLM PR-AUC", num(llm.get("pr_auc")))

    if agreement:
        cont = agreement.get("continuous", {})
        op = agreement.get("operating_point", {})
        st.markdown(
            f"""
            <div class="finding">
                <strong>Rule and LLM are related, but not interchangeable</strong>
                Spearman correlation across the full continuous scores is
                <b>{num(cont.get('spearman_correlation'))}</b>.
                At the secondary {num(op.get('threshold'), 2)} operating point,
                agreement is {pct(op.get('agreement_rate'))}.
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.subheader("Rule vs. LLM")
    metric_table([rule, llm])

    # --------------------------------------------------------
    # SCORE DISTRIBUTION
    # --------------------------------------------------------

    st.subheader("LLM score distribution by model version")

    if llm_distribution:
        distribution_rows = llm_distribution.get("groups", [])
        if distribution_rows:
            fig = go.Figure()
            outcome_order = ["rejected", "interviewed", "hired"]
            model_order = ["scorer-v1", "scorer-v2"]

            for model in model_order:
                for outcome in outcome_order:
                    row = next(
                        (
                            x for x in distribution_rows
                            if x.get("model_version") == model
                            and x.get("outcome") == outcome
                        ),
                        None,
                    )
                    if not row:
                        continue

                    fig.add_trace(
                        go.Box(
                            name=f"{model} · {outcome}",
                            q1=[row["p25"]],
                            median=[row["median"]],
                            q3=[row["p75"]],
                            lowerfence=[row["p10"]],
                            upperfence=[row["p90"]],
                            boxpoints=False,
                            orientation="h",
                            hovertemplate=(
                                f"<b>{model}</b><br>"
                                f"Outcome: {outcome}<br>"
                                f"n={row['n']}<br>"
                                f"P10={row['p10']:.3f}<br>"
                                f"P25={row['p25']:.3f}<br>"
                                f"Median={row['median']:.3f}<br>"
                                f"P75={row['p75']:.3f}<br>"
                                f"P90={row['p90']:.3f}<extra></extra>"
                            ),
                        )
                    )

            fig.update_layout(
                title="LLM score distribution by model version and recruiter outcome",
                xaxis=dict(title="LLM score", range=[0, 1]),
                yaxis=dict(title=""),
                boxmode="group",
                showlegend=False,
            )
            chart(fig, 520)
            st.caption(
                "Boxes show P25–P75, the center line is the median, and whiskers show P10–P90. "
                "Scores are normalized to 0–1. n is shown on hover."
            )

    # --------------------------------------------------------
    # SCORE BANDS — now inside the Overview tab
    # --------------------------------------------------------

    st.subheader("Empirical outcome rate by LLM score")

    if score_bands:
        bands_df = pd.DataFrame(score_bands.get("bands", []))

        if not bands_df.empty:
            bands_df["score_min"] = pd.to_numeric(bands_df["score_min"], errors="coerce")
            bands_df["score_max"] = pd.to_numeric(bands_df["score_max"], errors="coerce")
            bands_df["positive_rate"] = pd.to_numeric(bands_df["positive_rate"], errors="coerce")
            bands_df["n"] = pd.to_numeric(bands_df["n"], errors="coerce")
            bands_df["score_mid"] = (bands_df["score_min"] + bands_df["score_max"]) / 2

            for model_version in sorted(bands_df["model_version"].dropna().unique()):
                model_df = (
                    bands_df[bands_df["model_version"] == model_version]
                    .sort_values("score_mid")
                )

                st.markdown(f"### {model_version}")

                fig = go.Figure()
                fig.add_trace(
                    go.Scatter(
                        x=model_df["score_mid"],
                        y=model_df["positive_rate"],
                        mode="lines+markers",
                        name="Positive outcome",
                        customdata=model_df[["n"]].values,
                        hovertemplate=(
                            "Score: %{x:.1f}"
                            "<br>Positive outcome: %{y:.1%}"
                            "<br>N: %{customdata[0]}"
                            "<extra></extra>"
                        ),
                    )
                )
                fig.update_yaxes(
                    tickformat=".0%",
                    range=[0, 1],
                    title="Positive outcome rate",
                )
                fig.update_xaxes(
                    tickformat=".1f",
                    title="LLM score",
                )
                chart(fig, 420)

                display_df = (
                    model_df[["score_min", "score_max", "n", "positive_rate"]]
                    .rename(
                        columns={
                            "score_min": "Score min",
                            "score_max": "Score max",
                            "n": "N",
                            "positive_rate": "Positive outcome",
                        }
                    )
                )
                dataframe(
                    display_df.style.format(
                        {
                            "Score min": "{:.1f}",
                            "Score max": "{:.1f}",
                            "Positive outcome": "{:.1%}",
                        }
                    )
                )
        else:
            st.info("No score-band data available.")
    else:
        st.info("Score-band endpoint is not available.")

    st.subheader("Most important interpretation")
    if agreement:
        cont = agreement.get("continuous", {})
        op = agreement.get("operating_point", {})
        st.write(
            f"The LLM has the higher overall ROC-AUC ({num(llm.get('auc'))} vs {num(rule.get('auc'))}). "
            f"Across the full scores, Rule and LLM have a Spearman correlation of "
            f"{num(cont.get('spearman_correlation'))}. "
            f"At the secondary {num(op.get('threshold'), 2)} operating point, the disagreement rate is "
            f"{pct(op.get('disagreement_rate'))}."
        )

    limitation = overview.get("ground_truth", {}).get("limitation")
    if limitation:
        st.info("Ground-truth limitation: " + limitation)


# ============================================================
# EFFECTIVENESS
# ============================================================

with tabs[1]:
    st.subheader("Effectiveness vs. recruiter outcomes")
    st.info(
        "ROC-AUC measures ranking quality across thresholds. Precision/recall/FPR/FNR describe "
        "the configured operating point. Precision@k evaluates the top-ranked applications."
    )

    cols = st.columns(2)
    for col, item in zip(cols, [rule, llm]):
        with col:
            st.markdown(f"### {item.get('system', '').title()}")
            m = st.columns(3)
            m[0].metric("ROC-AUC", num(item.get("auc")))
            m[1].metric("PR-AUC", num(item.get("pr_auc")))
            m[2].metric("F1", num(item.get("f1")))
            st.metric("Precision @ k", num(item.get("precision_at_k")))
            st.metric("Lift @ k", num(item.get("lift_at_k")))

    st.subheader("Operating-point comparison")
    metric_df = pd.DataFrame(
        [
            [
                "Rule",
                rule.get("precision"),
                rule.get("recall_sensitivity"),
                rule.get("specificity"),
                rule.get("false_positive_rate"),
                rule.get("false_negative_rate"),
            ],
            [
                "LLM",
                llm.get("precision"),
                llm.get("recall_sensitivity"),
                llm.get("specificity"),
                llm.get("false_positive_rate"),
                llm.get("false_negative_rate"),
            ],
        ],
        columns=["System", "Precision", "Recall", "Specificity", "FPR", "FNR"],
    )
    dataframe(metric_df.style.format({c: "{:.3f}" for c in metric_df.columns[1:]}))

    threshold = effectiveness.get("threshold")
    top_k = effectiveness.get("top_k")
    st.caption(
        f"Configured threshold: {threshold}. Ranking metric: top k = {top_k}. "
        "LLM scores are 0–100 in the source data and are normalized to the same "
        "0–1 scale for threshold evaluation."
    )

    st.subheader("What the numbers say")
    if (
        llm.get("recall_sensitivity") is not None
        and llm.get("false_positive_rate") is not None
    ):
        st.warning(
            "At the configured 0.7 operating point, the LLM has "
            f"{pct(llm.get('recall_sensitivity'))} recall but an FPR of "
            f"{pct(llm.get('false_positive_rate'))}. This means the threshold does not separate "
            "positives and negatives effectively, even though the LLM has useful ranking signal "
            "according to ROC-AUC."
        )

    st.divider()

    st.subheader("Score reliability")

    st.caption(
        "Higher scores should correspond to stronger observed recruiter outcomes. "
        "Because Rule and LLM scores are match scores rather than validated "
        "probabilities, this is an empirical reliability diagnostic rather than "
        "a probabilistic calibration claim."
    )

    if calibration:
        rule_cal = pd.DataFrame(
            calibration.get("rule", {}).get("bands", [])
        )
        llm_cal = pd.DataFrame(
            calibration.get("llm", {}).get("bands", [])
        )

        if not rule_cal.empty and not llm_cal.empty:
            fig = go.Figure()

            fig.add_trace(
                go.Scatter(
                    x=rule_cal["mean_score"],
                    y=rule_cal["positive_rate"],
                    mode="lines+markers",
                    name="Rule",
                    customdata=rule_cal[["n"]].values,
                    hovertemplate=(
                        "Mean score: %{x:.3f}"
                        "<br>Positive outcome: %{y:.1%}"
                        "<br>N: %{customdata[0]}"
                        "<extra></extra>"
                    ),
                )
            )

            fig.add_trace(
                go.Scatter(
                    x=llm_cal["mean_score"],
                    y=llm_cal["positive_rate"],
                    mode="lines+markers",
                    name="LLM",
                    customdata=llm_cal[["n"]].values,
                    hovertemplate=(
                        "Mean score: %{x:.3f}"
                        "<br>Positive outcome: %{y:.1%}"
                        "<br>N: %{customdata[0]}"
                        "<extra></extra>"
                    ),
                )
            )

            fig.update_xaxes(
                title="Mean score within band",
                range=[0, 1],
            )
            fig.update_yaxes(
                title="Observed positive outcome rate",
                tickformat=".0%",
                range=[0, 1],
            )

            chart(fig, 430)

            rule_gap = (
                calibration.get("rule", {})
                .get("summary", {})
                .get("weighted_absolute_gap")
            )
            llm_gap = (
                calibration.get("llm", {})
                .get("summary", {})
                .get("weighted_absolute_gap")
            )

            c1, c2 = st.columns(2)
            c1.metric(
                "Rule weighted absolute gap",
                num(rule_gap),
            )
            c2.metric(
                "LLM weighted absolute gap",
                num(llm_gap),
            )

            st.caption(
                "The weighted absolute gap summarizes the average absolute "
                "difference between mean score and observed positive outcome "
                "rate across score bands. Lower values indicate closer empirical "
                "alignment, but the measure should not be interpreted as formal "
                "probability calibration."
            ) 
        st.subheader("LLM score reliability by model version")

        model_cal = pd.DataFrame(
            calibration.get("llm_by_model_version", [])
        )

        if not model_cal.empty:
            fig = go.Figure()

            for model_version in sorted(
                model_cal["model_version"].dropna().unique()
            ):
                model_df = (
                    model_cal[
                        model_cal["model_version"] == model_version
                    ]
                    .sort_values("mean_score")
                )

                fig.add_trace(
                    go.Scatter(
                        x=model_df["mean_score"],
                        y=model_df["positive_rate"],
                        mode="lines+markers",
                        name=model_version,
                        customdata=model_df[["n"]].values,
                        hovertemplate=(
                            "Mean score: %{x:.3f}"
                            "<br>Positive outcome: %{y:.1%}"
                            "<br>N: %{customdata[0]}"
                            "<extra></extra>"
                        ),
                    )
                )

            fig.update_xaxes(
                title="Mean LLM score within band",
                range=[0, 1],
            )
            fig.update_yaxes(
                title="Observed positive outcome rate",
                tickformat=".0%",
                range=[0, 1],
            )

            chart(fig, 430)

            st.caption(
                "Comparing model versions at similar score levels helps identify "
                "whether the meaning of an LLM score is stable across scorer releases. "
                "Very small score bands should be interpreted cautiously."
            )    

# ============================================================
# AGREEMENT
# ============================================================

with tabs[2]:
    st.subheader("Agreement & disagreement")
    if not agreement:
        st.warning("Agreement endpoint is not available.")
    else:
        cont = agreement.get("continuous", {})
        op = agreement.get("operating_point", {})
        directional = cont.get("directional_divergence", {})

        st.markdown("### Continuous score comparison")
        c = st.columns(4)
        c[0].metric("Spearman correlation", num(cont.get("spearman_correlation")))
        c[1].metric("Pearson correlation", num(cont.get("pearson_correlation")))
        c[2].metric(
            "Median LLM − Rule gap",
            num(cont.get("median_score_gap_llm_minus_rule")),
        )
        c[3].metric("Mean absolute gap", num(cont.get("mean_absolute_gap")))

        st.caption(
            "These measures use the full 0–1 scores and do not require a decision threshold."
        )

        if directional:
            st.subheader("Where the scores diverge most")
            llm_favored = directional.get("llm_favored", {})
            rule_favored = directional.get("rule_favored", {})

            divergence_df = pd.DataFrame([
                {
                    "Direction": "LLM scores much higher",
                    "N": llm_favored.get("n"),
                    "Mean LLM − Rule gap": llm_favored.get("mean_gap"),
                    "Positive outcome rate": llm_favored.get("positive_rate"),
                },
                {
                    "Direction": "Rule scores much higher",
                    "N": rule_favored.get("n"),
                    "Mean LLM − Rule gap": rule_favored.get("mean_gap"),
                    "Positive outcome rate": rule_favored.get("positive_rate"),
                },
            ])

            fig = go.Figure([
                go.Bar(
                    x=divergence_df["Direction"],
                    y=divergence_df["Positive outcome rate"],
                    text=[pct(x) for x in divergence_df["Positive outcome rate"]],
                    textposition="auto",
                )
            ])
            fig.update_layout(
                title="Outcome proxy in the strongest directional score divergences",
                yaxis_title="Positive outcome rate",
                yaxis_tickformat=".0%",
                yaxis_range=[0, 1],
            )
            chart(fig, 340)

            dataframe(
                divergence_df.style.format({
                    "Mean LLM − Rule gap": lambda x: "—" if pd.isna(x) else f"{x:.3f}",
                    "Positive outcome rate": lambda x: "—" if pd.isna(x) else f"{x:.1%}",
                })
            )
            st.caption(
                "Directional tails are descriptive. They identify the applications where "
                "the continuous scores differ most; they are not business decision cutoffs."
            )

        with st.expander(
            f"Secondary operating-point view @ {num(op.get('threshold'), 2)}",
            expanded=False,
        ):
            c = st.columns(4)
            c[0].metric("Agreement", pct(op.get("agreement_rate")))
            c[1].metric("Disagreement", pct(op.get("disagreement_rate")))
            c[2].metric(
                "Rule high / LLM low",
                f'{op.get("rule_high_llm_low", 0):,}',
            )
            c[3].metric(
                "Rule low / LLM high",
                f'{op.get("rule_low_llm_high", 0):,}',
            )

            fig = go.Figure([
                go.Bar(
                    x=["Agreement", "Rule high / LLM low", "Rule low / LLM high"],
                    y=[
                        op.get("agreement_n", 0),
                        op.get("rule_high_llm_low", 0),
                        op.get("rule_low_llm_high", 0),
                    ],
                    text=[
                        f'{op.get("agreement_n", 0):,}',
                        f'{op.get("rule_high_llm_low", 0):,}',
                        f'{op.get("rule_low_llm_high", 0):,}',
                    ],
                    textposition="auto",
                )
            ])
            fig.update_layout(
                title="Threshold agreement as additional operating-point context",
                yaxis_title="Applications",
            )
            chart(fig)

            d = pd.DataFrame({
                "Group": ["Agreement", "Disagreement"],
                "Positive outcome rate": [
                    op.get("positive_rate_agreement"),
                    op.get("positive_rate_disagreement"),
                ],
            })
            fig = go.Figure([
                go.Bar(
                    x=d["Group"],
                    y=d["Positive outcome rate"],
                    text=[pct(x) for x in d["Positive outcome rate"]],
                    textposition="auto",
                )
            ])
            fig.update_layout(
                title="Positive recruiter outcome rate",
                yaxis_tickformat=".0%",
                yaxis_range=[0, 1],
            )
            chart(fig, 330)

            st.caption(
                "This threshold view is secondary. The configured threshold is an "
                "analytical operating point, not a validated decision boundary."
            )


# ============================================================
# SEGMENTS
# ============================================================

with tabs[3]:
    st.subheader("Segment analysis")
    dimension_labels = {
        "job_family": "Job family",
        "job_country": "Job country",
        "candidate_country": "Candidate country",
        "llm_model_version": "LLM model version",
        "preferred_job_family": "Candidate preferred job family",
        "seniority": "Job seniority",
        "rule_fit": "Rule fit",
    }
    dimension = st.selectbox(
        "Segment dimension",
        list(dimension_labels.keys()),
        format_func=lambda x: dimension_labels[x],
    )

    seg = safe_get("/api/segments", {"dimension": dimension})
    if seg:
        sdf = pd.DataFrame(seg.get("effectiveness", []))
        if sdf.empty:
            st.warning("No segment data available.")
        else:
            sdf["auc_gap_llm_minus_rule"] = sdf["llm_auc"] - sdf["rule_auc"]
            weakest_rule = sdf.loc[sdf["rule_auc"].idxmin()]
            strongest_llm_advantage = sdf.loc[sdf["auc_gap_llm_minus_rule"].idxmax()]

            st.markdown(
                f"""
                <div class="finding">
                    <strong>Largest segment weakness</strong>
                    {dimension_labels[dimension]}: <b>{weakest_rule['segment']}</b>.
                    Rule AUC = <b>{weakest_rule['rule_auc']:.3f}</b>;
                    LLM AUC = <b>{weakest_rule['llm_auc']:.3f}</b>.
                    """
                + (
                    f" The largest LLM-over-Rule AUC gap is <b>{strongest_llm_advantage['segment']}</b> "
                    f"({strongest_llm_advantage['auc_gap_llm_minus_rule']:.3f})."
                    if strongest_llm_advantage["segment"] != weakest_rule["segment"]
                    else ""
                )
                + "</div>",
                unsafe_allow_html=True,
            )

            chart_df = sdf.sort_values("rule_auc", ascending=True)
            fig = go.Figure()
            fig.add_trace(go.Bar(name="Rule AUC", x=chart_df["segment"], y=chart_df["rule_auc"]))
            fig.add_trace(go.Bar(name="LLM AUC", x=chart_df["segment"], y=chart_df["llm_auc"]))
            fig.update_layout(barmode="group", title=f"ROC-AUC by {dimension_labels[dimension]}", yaxis_range=[0, 1])
            chart(fig)

            st.subheader("Segment metrics")
            display_cols = [
                "segment", "n", "rule_auc", "llm_auc", "rule_pr_auc", "llm_pr_auc",
                "rule_precision", "llm_precision", "rule_recall", "llm_recall",
                "agreement_rate", "ai_view_rate",
            ]
            display_cols = [c for c in display_cols if c in sdf.columns]
            dataframe(
                sdf[display_cols].style.format({
                    c: "{:.3f}"
                    for c in display_cols
                    if c not in ["segment", "n"] and pd.api.types.is_numeric_dtype(sdf[c])
                })
            )
            st.caption(
                "Small segments should be interpreted cautiously. AUC and rate differences are descriptive "
                "and do not establish statistical significance or causality."
            )


# ============================================================
# RECRUITER BEHAVIOUR
# ============================================================

with tabs[4]:
    st.subheader("Recruiter behaviour")

    if not recruiters:
        st.warning("Recruiter behaviour endpoint is not available.")
    else:
        overall = recruiters.get("overall", [])
        overall_row = overall[0] if isinstance(overall, list) and overall else (overall if isinstance(overall, dict) else {})

        c = st.columns(4)
        c[0].metric("AI-view rate", pct(overall_row.get("ai_view_rate")))
        c[1].metric("Shortlist rate", pct(overall_row.get("shortlist_rate")))
        c[2].metric("Positive rate", pct(overall_row.get("positive_rate")))
        c[3].metric("Applications", f'{overall_row.get("applications", 0):,}')

        rdf = pd.DataFrame(recruiters.get("by_recruiter", []))
        if not rdf.empty:
            st.subheader("Recruiter differences")
            dataframe(
                rdf.style.format({
                    column: "{:.3f}"
                    for column in rdf.columns
                    if column != "recruiter_id" and pd.api.types.is_numeric_dtype(rdf[column])
                })
            )

            fig = go.Figure()
            if "ai_view_rate" in rdf.columns:
                fig.add_trace(go.Bar(name="AI-view rate", x=rdf["recruiter_id"], y=rdf["ai_view_rate"]))
            if "positive_rate" in rdf.columns:
                fig.add_trace(go.Bar(name="Positive rate", x=rdf["recruiter_id"], y=rdf["positive_rate"]))
            fig.update_layout(
                barmode="group",
                title="Recruiter-level behaviour",
                yaxis_tickformat=".0%",
                yaxis_range=[0, 1],
                xaxis_title="Recruiter",
                yaxis_title="Rate",
            )
            chart(fig)

        monthly_df = pd.DataFrame(recruiters.get("over_time", []))
        if not monthly_df.empty:
            monthly_df["month"] = pd.to_datetime(monthly_df["month"])
            monthly_df = monthly_df.sort_values("month")

            st.subheader("Recruiter behaviour over time")
            fig_monthly = go.Figure()
            for column, label in [
                ("ai_view_rate", "AI-view rate"),
                ("shortlist_rate", "Shortlist rate"),
                ("positive_rate", "Positive outcome rate"),
            ]:
                if column in monthly_df.columns:
                    fig_monthly.add_trace(
                        go.Scatter(
                            x=monthly_df["month"],
                            y=monthly_df[column],
                            mode="lines+markers",
                            name=label,
                        )
                    )
            fig_monthly.update_layout(
                title="Monthly recruiter behaviour",
                xaxis_title="Month",
                yaxis_title="Rate",
                yaxis_tickformat=".0%",
                yaxis_range=[0, 1],
                hovermode="x unified",
            )
            chart(fig_monthly)
            st.caption(
                "Positive outcome rate excludes pending applications. AI-view and shortlist "
                "rates describe recruiter behaviour and are not outcome labels."
            )
        else:
            st.info("No monthly recruiter behaviour data available.")

        st.caption(
            "Recruiter differences are descriptive. Recruiters may receive different application mixes, "
            "so these figures should not be interpreted as causal effects of AI usage."
        )


# ============================================================
# TIME TO DECISION
# ============================================================

with tabs[5]:
    st.subheader("Time to decision")
    st.info(
        "Kaplan-Meier uses application creation as T0 and recruiter decision as the event. "
        "Applications without a decision by the observed study end are censored."
    )

    selected_km = safe_get("/api/kaplan-meier")

    if selected_km:
        groups = selected_km.get("groups", {})
        viewed = groups.get("ai_viewed", {})
        not_viewed = groups.get("ai_not_viewed", {})

        c = st.columns(2)
        viewed_median = viewed.get("median_hours")
        not_viewed_median = not_viewed.get("median_hours")
        c[0].metric(
            "Median — AI viewed",
            f"{viewed_median:.1f} h" if viewed_median is not None else "Not reached",
        )
        c[1].metric(
            "Median — AI not viewed",
            f"{not_viewed_median:.1f} h" if not_viewed_median is not None else "Not reached",
        )

        summary_df = pd.DataFrame([
            {
                "Group": "AI score viewed",
                "N": viewed.get("n", 0),
                "Events": viewed.get("events", 0),
                "Censored": viewed.get("censored", 0),
                "Median hours": viewed_median,
            },
            {
                "Group": "AI score not viewed",
                "N": not_viewed.get("n", 0),
                "Events": not_viewed.get("events", 0),
                "Censored": not_viewed.get("censored", 0),
                "Median hours": not_viewed_median,
            },
        ])
        dataframe(
            summary_df.style.format({
                "Median hours": lambda x: "—" if pd.isna(x) else f"{x:.1f}"
            })
        )

        curves = selected_km.get("curves", {})
        fig = go.Figure()
        for key, label in [
            ("ai_viewed", "AI score viewed"),
            ("ai_not_viewed", "AI score not viewed"),
        ]:
            curve = curves.get(key, [])
            if not curve:
                continue
            kdf = pd.DataFrame(curve)

            # main.py now returns `survival_probability`.
            y_col = (
                "survival_probability"
                if "survival_probability" in kdf.columns
                else "survival"
                if "survival" in kdf.columns
                else None
            )
            if y_col is None or "time_hours" not in kdf.columns:
                st.warning(
                    f"Kaplan-Meier curve '{key}' has an unexpected format: "
                    f"{list(kdf.columns)}"
                )
                continue

            fig.add_trace(
                go.Scatter(
                    x=kdf["time_hours"],
                    y=kdf[y_col],
                    mode="lines",
                    name=label,
                    line_shape="hv",
                )
            )

        fig.update_layout(
            title="Probability of remaining undecided",
            xaxis_title="Hours since application creation",
            yaxis_title="P(not yet decided)",
            yaxis_range=[0, 1.05],
        )
        chart(fig, 460)

        st.caption(
            "Global application-level analysis. Recruiter-specific Kaplan-Meier curves are "
            "not shown because multiple recruiters can touch the same application and the "
            "dataset does not identify a definitive decision-maker. Interpretation is associational."
        )
    else:
        st.warning("Kaplan-Meier endpoint is not available.")


# ------------------------------------------------------------
# SIDEBAR
# ------------------------------------------------------------

with st.sidebar:
    st.header("Dashboard")
    st.code(API_BASE)
    if st.button("Refresh data", use_container_width=True):
        st.cache_data.clear()
        st.rerun()
    st.divider()
    st.caption("AI Quality Dashboard\nPostgreSQL → FastAPI → Streamlit")
 