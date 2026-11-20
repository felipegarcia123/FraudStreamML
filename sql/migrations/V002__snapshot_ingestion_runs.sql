CREATE TABLE IF NOT EXISTS snapshot_ingestion_runs (
    run_id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    source_sha256 CHAR(64) NOT NULL,
    status TEXT NOT NULL CHECK (
        status IN ('running', 'completed', 'partial', 'failed', 'interrupted')
    ),
    expected_row_count BIGINT NOT NULL CHECK (expected_row_count >= 0),
    rows_read BIGINT NOT NULL DEFAULT 0 CHECK (rows_read >= 0),
    transaction_rows_inserted BIGINT NOT NULL DEFAULT 0
        CHECK (transaction_rows_inserted >= 0),
    label_rows_inserted BIGINT NOT NULL DEFAULT 0 CHECK (label_rows_inserted >= 0),
    policy_rows_inserted BIGINT NOT NULL DEFAULT 0 CHECK (policy_rows_inserted >= 0),
    started_at TIMESTAMPTZ NOT NULL DEFAULT clock_timestamp(),
    finished_at TIMESTAMPTZ,
    failure_class TEXT,
    CONSTRAINT snapshot_ingestion_runs_snapshot_fk
        FOREIGN KEY (source_sha256)
        REFERENCES warehouse_snapshots (source_sha256)
        ON DELETE RESTRICT,
    CONSTRAINT snapshot_ingestion_runs_progress_ck
        CHECK (
            rows_read <= expected_row_count
            AND transaction_rows_inserted <= rows_read
            AND label_rows_inserted <= rows_read
            AND policy_rows_inserted <= rows_read
        ),
    CONSTRAINT snapshot_ingestion_runs_finished_ck
        CHECK (
            (status = 'running' AND finished_at IS NULL)
            OR (status <> 'running' AND finished_at IS NOT NULL)
        )
);

COMMENT ON TABLE snapshot_ingestion_runs IS
    'Per-attempt counts and status for resumable snapshot ingestion; one row per invocation.';
COMMENT ON COLUMN snapshot_ingestion_runs.rows_read IS
    'Rows processed by this attempt, including rows already present from an earlier attempt.';
COMMENT ON COLUMN snapshot_ingestion_runs.transaction_rows_inserted IS
    'New transaction rows inserted by this attempt; idempotent replays may insert zero.';

CREATE INDEX IF NOT EXISTS snapshot_ingestion_runs_source_started_idx
    ON snapshot_ingestion_runs (source_sha256, started_at DESC);
CREATE UNIQUE INDEX IF NOT EXISTS snapshot_ingestion_runs_one_active_idx
    ON snapshot_ingestion_runs (source_sha256)
    WHERE status = 'running';
