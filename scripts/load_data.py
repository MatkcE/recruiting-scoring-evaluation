import os
from pathlib import Path

import pandas as pd
from sqlalchemy import create_engine, text


BASE_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = BASE_DIR / "data"

DATABASE_URL = os.getenv("DATABASE_URL")

if not DATABASE_URL:
    raise RuntimeError(
        "DATABASE_URL is not set. "
        "Set it to a valid PostgreSQL connection string before loading the data."
    )

engine = create_engine(DATABASE_URL, pool_pre_ping=True)


SCHEMA_SQL = """
DROP TABLE IF EXISTS recruiter_events CASCADE;
DROP TABLE IF EXISTS applications CASCADE;
DROP TABLE IF EXISTS jobs CASCADE;
DROP TABLE IF EXISTS candidates CASCADE;

CREATE TABLE candidates (
    candidate_id TEXT PRIMARY KEY,
    country TEXT NOT NULL CHECK (country IN ('DE', 'AT')),
    years_experience INTEGER NOT NULL,
    preferred_job_family TEXT NOT NULL CHECK (
        preferred_job_family IN (
            'Healthcare',
            'IT',
            'Logistics',
            'Manufacturing',
            'Office & Admin'
        )
    ),
    profile_completeness DOUBLE PRECISION NOT NULL CHECK (
        profile_completeness BETWEEN 0 AND 1
    )
);

CREATE TABLE jobs (
    job_id TEXT PRIMARY KEY,
    country TEXT NOT NULL CHECK (country IN ('DE', 'AT')),
    job_family TEXT NOT NULL CHECK (
        job_family IN (
            'Healthcare',
            'IT',
            'Logistics',
            'Manufacturing',
            'Office & Admin'
        )
    ),
    seniority TEXT NOT NULL CHECK (
        seniority IN ('junior', 'mid', 'senior')
    ),
    created_at TIMESTAMP NOT NULL
);

CREATE TABLE applications (
    application_id TEXT PRIMARY KEY,
    job_id TEXT NOT NULL REFERENCES jobs(job_id),
    candidate_id TEXT NOT NULL REFERENCES candidates(candidate_id),
    created_at TIMESTAMP NOT NULL,
    rule_score DOUBLE PRECISION NOT NULL CHECK (
        rule_score BETWEEN 0 AND 1
    ),
    rule_fit TEXT NOT NULL CHECK (
        rule_fit IN ('low', 'medium', 'good')
    ),
    llm_score DOUBLE PRECISION NOT NULL CHECK (
        llm_score BETWEEN 0 AND 100
    ),
    llm_model_version TEXT NOT NULL CHECK (
        llm_model_version IN ('scorer-v1', 'scorer-v2')
    ),
    recruiter_decision TEXT CHECK (
        recruiter_decision IN ('rejected', 'interviewed', 'hired')
    ),
    decision_at TIMESTAMP
);

CREATE TABLE recruiter_events (
    event_id TEXT PRIMARY KEY,
    application_id TEXT NOT NULL REFERENCES applications(application_id),
    recruiter_id TEXT NOT NULL,
    event_type TEXT NOT NULL CHECK (
        event_type IN (
            'profile_opened',
            'ai_score_viewed',
            'shortlisted'
        )
    ),
    created_at TIMESTAMP NOT NULL
);

CREATE INDEX idx_applications_job_id
    ON applications(job_id);

CREATE INDEX idx_applications_candidate_id
    ON applications(candidate_id);

CREATE INDEX idx_applications_decision
    ON applications(recruiter_decision);

CREATE INDEX idx_recruiter_events_application_id
    ON recruiter_events(application_id);

CREATE INDEX idx_recruiter_events_type
    ON recruiter_events(event_type);
"""


def read_source_data():
    """Read the four source CSV files."""
    candidates = pd.read_csv(DATA_DIR / "candidates.csv")
    jobs = pd.read_csv(DATA_DIR / "jobs.csv")
    applications = pd.read_csv(DATA_DIR / "applications.csv")
    recruiter_events = pd.read_csv(DATA_DIR / "recruiter_events.csv")

    return candidates, jobs, applications, recruiter_events


def prepare_data(candidates, jobs, applications, recruiter_events):
    """Prepare timestamp columns for PostgreSQL."""

    jobs["created_at"] = pd.to_datetime(
        jobs["created_at"], errors="raise"
    )

    applications["created_at"] = pd.to_datetime(
        applications["created_at"], errors="raise"
    )
    applications["decision_at"] = pd.to_datetime(
        applications["decision_at"], errors="coerce"
    )

    recruiter_events["created_at"] = pd.to_datetime(
        recruiter_events["created_at"], errors="raise"
    )

    return candidates, jobs, applications, recruiter_events


def create_schema(connection):
    """Create the relational PostgreSQL schema."""
    connection.execute(text(SCHEMA_SQL))


def load_data(
    connection,
    candidates,
    jobs,
    applications,
    recruiter_events,
):
    """Load the prepared source data into PostgreSQL."""

    candidates.to_sql(
        "candidates",
        connection,
        if_exists="append",
        index=False,
        method="multi",
    )

    jobs.to_sql(
        "jobs",
        connection,
        if_exists="append",
        index=False,
        method="multi",
    )

    applications.to_sql(
        "applications",
        connection,
        if_exists="append",
        index=False,
        method="multi",
    )

    recruiter_events.to_sql(
        "recruiter_events",
        connection,
        if_exists="append",
        index=False,
        method="multi",
    )


def validate_load(connection):
    """Validate row counts after loading."""

    expected_counts = {
        "candidates": 1500,
        "jobs": 80,
        "applications": 6000,
        "recruiter_events": 11758,
    }

    print("\nLoaded rows:")

    for table, expected in expected_counts.items():
        count = connection.execute(
            text(f"SELECT COUNT(*) FROM {table}")
        ).scalar_one()

        print(f"  {table}: {count:,}")

        if count != expected:
            raise RuntimeError(
                f"Unexpected row count for {table}: "
                f"expected {expected:,}, got {count:,}"
            )


def main():
    print("Reading source CSV files...")
    data = read_source_data()
    data = prepare_data(*data)

    print("Creating PostgreSQL schema...")

    with engine.begin() as connection:
        create_schema(connection)

        print("Loading data...")
        load_data(connection, *data)

        print("Validating load...")
        validate_load(connection)

    print("\nData load completed successfully.")


if __name__ == "__main__":
    main()