# Analysis

## Evaluation context

We evaluate both scoring approaches against the best available outcome proxy in the dataset. Applications that were interviewed or hired are treated as positive outcomes, rejected applications as negative outcomes, and pending applications are excluded from supervised outcome metrics. This leaves 5,496 observed outcomes from 6,000 applications, of which 2,876 are positive. Rule scores are already expressed on a 0–1 scale, while LLM scores are normalized from 0–100 to the same range.

Because the dataset does not provide a validated business cutoff, we primarily evaluate both approaches as continuous ranking signals using ROC-AUC, PR-AUC and ranking metrics. The configured threshold of 0.70 is retained as an additional operating-point view rather than interpreted as an optimal decision boundary.

Recruiter interaction provides additional context for interpreting the scoring results. AI scores were viewed for 63.2% of applications and 41.1% were shortlisted, with visible differences in usage across recruiters and over time. To examine how long applications remain unresolved, we treated the application process as time-to-event data and computed Kaplan-Meier estimates. Application creation defines the start time, a recruiter decision is the event, and applications still pending at the end of the observation window are censored, allowing them to contribute their observed time without assuming a decision afterwards. The resulting curves show that median time to decision is similar for AI-viewed and non-viewed applications, at 433.5 and 443.7 hours respectively.

## 1. Ranking performance shows a trade-off between global discrimination and top-of-ranking quality

Across the full ranking, the LLM achieves a higher ROC-AUC than Rule, at 0.724 compared with 0.689. ROC-AUC captures how consistently applications with positive recruiter outcomes are ranked above applications with negative outcomes across all possible score thresholds. This suggests that the LLM provides better discrimination across the complete applicant pool.

The picture changes toward the top of the ranking. Rule achieves a PR-AUC of 0.748 compared with 0.738 for the LLM, and Precision@500 is 0.936 for Rule versus 0.858 for the LLM. This means that 93.6% of Rule's top 500 applications received a positive recruiter outcome, compared with 85.8% of the LLM's top 500. Relative to the overall positive outcome rate, Lift@500 reaches approximately 1.79 for Rule and 1.64 for the LLM.

The two scorers therefore have different strengths: the LLM performs better at ordering the complete applicant pool, while Rule is particularly effective at producing a small, high-confidence review set. Rather than optimizing only for global discrimination, scorer evaluation should therefore include Precision@k and Lift@k at realistic recruiter review capacities.

## 2. A fixed operating point is not stable across scorers or LLM model versions

At the configured 0.70 operating point, Rule reaches 87.6% precision and 28.9% recall, whereas the LLM reaches 73.3% precision and 53.9% recall. Rule therefore creates a smaller and more selective candidate pool, while the LLM captures substantially more of the positive applications. This comes at the cost of more false positives, with the LLM reaching a false-positive rate of 21.5% compared with approximately 4.5% for Rule.

The LLM results also show that the operational meaning of the same numerical threshold is not stable across model versions. For `scorer-v1`, the mean LLM score is 0.608 and 29.6% of applications score at least 0.70. For `scorer-v2`, the mean rises to 0.685 and 48.8% of applications score at least 0.70. At the same 0.70 threshold, recall increases from 44.0% to 65.0%, but precision falls from 76.8% to 70.9% and the false-positive rate increases from 14.2% to 30.3%.

This large operational shift occurs even though ranking performance is similar: ROC-AUC is 0.731 for `scorer-v1` and 0.727 for `scorer-v2`, while the observed positive outcome rate changes only modestly from 51.6% to 53.2%. The model versions correspond to different time periods in the dataset, so these differences should not be interpreted as a causal effect of the model update alone. Nevertheless, the directly observed score-distribution shift shows that a fixed numerical threshold would have produced substantially different selection behaviour across the two periods.

This suggests that scorer releases should be monitored not only for ranking quality but also for score-distribution and operating-point stability. Production cutoffs should be tied to explicit recruiting objectives such as review capacity, required recall or an acceptable false-positive rate rather than assuming that the same numerical score has stable operational meaning across scorer versions.

## 3. Rule and LLM contain complementary information

Looking at the relative ordering of applications rather than exact score values, the Spearman correlation between Rule and LLM is 0.446, indicating moderate agreement between the rankings while still leaving substantial room for disagreement. This is consistent with a Pearson correlation of 0.438, while the median difference between the normalized LLM and Rule scores is +0.119. At the additional 0.70 operating point, the two approaches agree on 72.7% of applications and disagree on roughly 27.4%.

Among applications in the strongest LLM-favoured tail, where the normalized LLM score is substantially higher than Rule, the observed positive outcome rate is 53.4%. More broadly, large score differences do not consistently favour the same scorer. This suggests that the two approaches capture partly different information rather than one simply reproducing the other.

Large positive and negative `LLM − Rule` gaps should therefore be maintained as dedicated evaluation slices. Tracking these disagreement cases by outcome, candidate characteristics, job characteristics and scorer version would give both scorer teams a repeatable diagnostic for identifying cases in which one approach may capture information missed by the other.

## 4. The Rule scorer shows a Healthcare-specific matching failure

The clearest systematic weakness in the Rule scorer appears among candidates whose preferred job family is Healthcare. Across 994 applications with observed outcomes in this preference segment, Rule reaches a ROC-AUC of only 0.490, compared with 0.718 for the LLM.

A deeper breakdown suggests a specific matching failure rather than generally weak performance. Among Healthcare-preferring candidates applying to non-Healthcare jobs, the positive outcome rate is 44.0%, the mean Rule score is 0.516 and the mean LLM score is 0.603. When Healthcare-preferring candidates apply to Healthcare jobs, the positive outcome rate rises sharply to 86.2%. The LLM score moves in the expected direction as well, increasing to a mean of 0.809. The Rule score, however, moves in the opposite direction and falls to only 0.197.

This reversal is consistent with a feature, mapping or weighting issue in the deterministic matching logic. It is especially notable because the recruiter-outcome signal and the LLM score both move strongly in the expected direction while the Rule score reverses.

The Rule scorer team should therefore inspect how Healthcare preference and job-family matches are encoded before making broader model changes. This is a higher-priority diagnostic than optimizing aggregate Rule performance because a localized implementation or feature issue could otherwise remain hidden behind acceptable population-level metrics.

## 5. Recruiter behaviour provides important operational context but does not establish causal impact

The AI score is already a substantial part of the observed recruiter workflow, but its use is not uniform. Recruiters viewed the AI score for 63.2% of applications, while 41.1% were shortlisted. AI usage also varies across recruiters and over the observation period.

The time-to-decision analysis adds a second operational perspective. The aggregate Kaplan-Meier medians are close, with 433.5 hours for AI-viewed applications and 443.7 hours for applications where the score was not viewed. The observed difference is therefore only about ten hours against a typical decision period of roughly eighteen days.

This should be interpreted as an observational workflow comparison rather than evidence that viewing the AI score causes faster or slower decisions. Recruiters may choose to view scores for systematically different applications, and AI usage itself changes across recruiters and over time.

Model-quality monitoring should therefore be complemented with AI-view rate, shortlist rate and time-to-decision by scorer version, time period and recruiter. This would help identify whether scorer changes coincide with changes not only in predictive performance but also in how the AI signal is incorporated into the recruiting workflow.

## Overall implication

The aggregate metrics alone do not capture the most important quality risks in the scoring system. The LLM provides stronger discrimination across the complete ranking, while Rule performs particularly well at the top of the ranking. At the same time, deeper diagnostics reveal a likely Healthcare-specific failure in the deterministic matching logic and a substantial shift in LLM score semantics across model-version periods despite similar ranking performance.

The two approaches should therefore not be evaluated solely on which scorer has the higher aggregate metric. A next iteration should prioritize investigation of the Healthcare Rule logic, evaluate both scorers at realistic recruiter review capacities, monitor score reliability and operating-point stability across model versions and key segments, and use scorer disagreement as a recurring diagnostic slice. Together, these checks would make systematic scorer problems more visible before they translate into production recruiting behaviour. 