# Recruiting AI Quality Evaluation

This project evaluates the quality of two recruiting scoring systems: a deterministic Rule-based matcher and an advisory LLM scorer.

The goal is to assess how well both systems align with observed recruiter outcomes, identify systematic weaknesses across segments, understand where the scorers disagree, and examine how recruiters interact with the AI output.

The solution consists of a PostgreSQL data layer, a FastAPI evaluation backend, a Streamlit dashboard, automated tests for the metric logic, reproducible diagnostic checks for selected findings, Docker Compose for reproducible execution, and a written summary of the main findings in `ANALYSIS.md`.

## Project structure

```text
.
├── backend/
│   ├── __init__.py
│   ├── database.py
│   ├── main.py
│   ├── metrics.py
│   └── queries.py
├── dashboard/
│   └── dashboard.py
├── data/
│   ├── applications.csv
│   ├── candidates.csv
│   ├── jobs.csv
│   └── recruiter_events.csv
├── scripts/
│   ├── analysis_checks.py
│   └── load_data.py
├── tests/
│   └── test_metrics.py
├── ANALYSIS.md
├── README.md
├── Dockerfile.backend
├── Dockerfile.dashboard
├── docker-compose.yml
├── pytest.ini
└── requirements.txt
```

## Architecture

```text
CSV source data
      ↓
PostgreSQL
      ↓
SQL queries
      ↓
Metric logic
      ↓
FastAPI
      ↓
Streamlit dashboard
```

The four provided CSV files are loaded into a relational PostgreSQL schema using `scripts/load_data.py`.

The backend queries PostgreSQL directly. SQL is used for joins, population definitions, event aggregation, segment-level data preparation, and targeted diagnostic queries where appropriate. More complex statistical evaluation logic is implemented separately in `backend/metrics.py`.

The Streamlit frontend consumes the FastAPI service and does not read the CSV files directly.

Selected deeper findings reported in `ANALYSIS.md` are additionally reproducible through `scripts/analysis_checks.py`, which queries the same PostgreSQL data layer and reuses the application's metric implementation.

## Evaluation approach

Recruiter decisions are used as the best available proxy for ground truth. Applications marked as `interviewed` or `hired` are treated as positive outcomes, while `rejected` applications are treated as negative outcomes. Pending applications are excluded from supervised outcome metrics.

This proxy has an important limitation: recruiter decisions are operational outcomes rather than independent ground truth and may themselves be related to recruiter behaviour and exposure to the scoring systems.

The evaluation prioritizes continuous and ranking-based metrics such as ROC-AUC, PR-AUC, Precision@k, Recall@k, and Lift@k. ROC-AUC and PR-AUC assess overall ranking quality without requiring a single production cutoff. Precision@k, Recall@k, and Lift@k complement these metrics with a product-oriented view: in recruiting, review capacity is limited, so the quality of the highest-ranked applications is operationally important.

Threshold-based precision, recall, specificity, F1, false-positive rate, false-negative rate, and confusion-matrix metrics are evaluated separately at an analytical operating point of `0.70`. This threshold is used for comparison and should not be interpreted as an optimized production threshold.

Rule scores are stored on a `0–1` scale. LLM scores are stored on a `0–100` scale in the source data and are normalized to `0–1` before direct score and threshold comparisons.

Score reliability is additionally evaluated using empirical outcome rates across score bands. For each band, the analysis compares the mean score with the observed positive recruiter-outcome rate and supports separate views by LLM model version. Because the scores represent match or ranking signals rather than validated probabilities, these results are interpreted as descriptive score-reliability diagnostics rather than formal probability calibration.

## Requirements

The easiest way to run the full project is with Docker Compose.

### Docker setup

- Docker
- Docker Compose

### Manual setup

- Python 3.12+
- PostgreSQL
- Python dependencies listed in `requirements.txt`

## Quick start with Docker Compose

The full application stack can be started from the project root with:

```bash
docker compose up --build
```

Docker Compose starts the services in dependency order:

```text
PostgreSQL
    ↓
CSV data loader
    ↓
FastAPI backend
    ↓
Streamlit dashboard
```

The loader creates the PostgreSQL schema, loads the four provided CSV files, and validates the expected row counts before the backend starts.

After startup, the services are available at:

- API: `http://localhost:8000`
- FastAPI documentation: `http://localhost:8000/docs`
- Health check: `http://localhost:8000/health`
- Dashboard: `http://localhost:8501`

The API health check can also be verified from the terminal:

```bash
curl http://localhost:8000/health
```

A successful response is:

```json
{"status":"ok","database":"connected"}
```

To stop the application:

```bash
docker compose down
```

The PostgreSQL data is stored in a Docker volume. To additionally remove the volume and rebuild the database from scratch:

```bash
docker compose down -v
docker compose up --build
```

## Manual setup

Create and activate a virtual environment:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
```

Install the dependencies:

```bash
pip install -r requirements.txt
```

Create an empty PostgreSQL database:

```bash
createdb takehome
```

Set the database connection:

```bash
export DATABASE_URL='postgresql+psycopg2://USER:PASSWORD@localhost:5432/takehome'
```

Depending on the local PostgreSQL authentication configuration, the connection string may not require a password.

Load the provided source data into PostgreSQL:

```bash
python scripts/load_data.py
```

The loader creates the relational schema, applies primary-key, foreign-key and data-integrity constraints, creates supporting indexes, loads all four CSV files, and validates the resulting row counts.

A successful load should report:

```text
Loaded rows:
  candidates: 1,500
  jobs: 80
  applications: 6,000
  recruiter_events: 11,758

Data load completed successfully.
```

## Run the backend

From the project root:

```bash
uvicorn backend.main:app --reload
```

The API is available at `http://127.0.0.1:8000`, with interactive FastAPI documentation at `http://127.0.0.1:8000/docs`.

The database connection can be verified with:

```bash
curl http://127.0.0.1:8000/health
```

A successful response is:

```json
{"status":"ok","database":"connected"}
```

## Run the dashboard

Keep the backend running and open a second terminal from the project root.

Activate the virtual environment:

```bash
source .venv/bin/activate
```

Start Streamlit:

```bash
streamlit run dashboard/dashboard.py
```

The dashboard is available by default at `http://localhost:8501`.

The dashboard expects the API at `http://127.0.0.1:8000`. A different API location can be configured with:

```bash
export RECRUITING_API_URL='http://127.0.0.1:8000'
```

## Dashboard views

The dashboard is organized around the main evaluation questions:

- **Overview** — headline population and quality metrics for both scoring systems.
- **Effectiveness** — continuous, ranking-based, and threshold-based outcome performance, plus empirical score reliability overall and by LLM model version.
- **Agreement** — score agreement, disagreement, and directional divergence between the Rule and LLM scorers.
- **Segments** — performance across job family, country, model version, and candidate dimensions.
- **Recruiters** — recruiter interaction with AI scores and downstream behaviour.
- **Time to Decision** — observational decision-time analysis, including Kaplan-Meier estimates.

The drill-down views are intended to make systematic weaknesses visible rather than relying only on global averages.

## API endpoints

The main API endpoints are:

```text
GET /health
GET /api/overview
GET /api/effectiveness
GET /api/agreement
GET /api/segments
GET /api/recruiter-behaviour
GET /api/time-to-decision
GET /api/score-time
GET /api/llm-score-distribution
GET /api/llm-score-bands
GET /api/kaplan-meier
GET /api/calibration
```

## Reproducing deeper diagnostic findings

Selected deeper diagnostic findings from `ANALYSIS.md` can be reproduced directly against PostgreSQL from the project root:

```bash
python -m scripts.analysis_checks
```

The script reproduces two targeted checks:

- the relationship between Healthcare candidate preference, applied job family, recruiter outcomes, and both scorer values;
- LLM score and operating-point stability across model-version periods.

The checks use the same PostgreSQL data layer and metric implementation as the application rather than reimplementing the analysis separately.

`DATABASE_URL` must be configured before running the script. The analytical operating point defaults to `0.70` and can optionally be changed through `SCORE_THRESHOLD`.

## Tests

The non-trivial metric logic is covered by automated unit tests.

Run the test suite from the project root:

```bash
pytest -v
```

The tests cover effectiveness and ranking metrics, pending-outcome handling, agreement and disagreement logic, score-band reliability and model-version grouping, single-class edge cases, and Kaplan-Meier censoring behaviour.

## Analysis

The main findings and data-driven improvement proposals are documented in `ANALYSIS.md`.

The analysis focuses on scorer effectiveness, operating-point and model-version stability, scorer disagreement, systematic segment weaknesses, and recruiter interaction with the AI output. In particular, it investigates a Healthcare-specific weakness in the Rule scorer and a substantial shift in LLM score behaviour across model-version periods that is not visible from aggregate ranking performance alone.

## Configuration

The database connection is configured through `DATABASE_URL`.

The evaluation operating point and ranking cutoff can optionally be configured through:

```bash
export SCORE_THRESHOLD=0.70
export TOP_K=500
```

The dashboard API location can be configured through `RECRUITING_API_URL`.

## Limitations

Recruiter decisions are used as the outcome proxy and should not be interpreted as independent labels of candidate-job quality. Recruiter behaviour, scorer exposure, and other operational factors may influence these decisions.

Recruiter interaction analyses are observational. Differences in decision time or outcome rates between AI-viewed and non-viewed applications therefore describe associations and should not be interpreted as causal effects of viewing the AI score.

Model-version comparisons are also observational because the LLM model versions correspond to different time periods in the dataset. Differences across versions therefore describe changes in observed score and operating behaviour but cannot isolate the causal effect of the model update from other changes over time.

Segment-level metrics can be less stable when sample sizes are small and should therefore be interpreted together with their population sizes.

## What I would do next

With more time, I would extend the disagreement analysis with multivariate regression to better understand which candidate and job characteristics are associated with systematic differences between the Rule and LLM scores. In particular, I would model the normalized score gap (`LLM score - Rule score`) using factors such as job family, country, seniority, candidate experience, and profile completeness. This would help distinguish isolated segment effects from patterns that remain after controlling for other observed characteristics.

I would extend the current score-reliability analysis into a production monitoring framework. Score distributions and empirical outcome rates could be tracked by scorer, model version, and key segments over time, with release-level quality gates for material deterioration or changes in the operational meaning of score ranges.

I would also investigate the Healthcare Rule-scoring anomaly at feature and implementation level, including the encoding and weighting of candidate preferred job family relative to the applied job family. This would help determine whether the observed reversal is caused by a localized mapping or feature-engineering issue.

On the engineering side, I would add database-level integration tests and CI checks covering the full data-loading and API pipeline.