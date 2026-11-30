CREATE TABLE prediction_batches (
    batch_id CHAR(64) PRIMARY KEY
        CHECK (batch_id ~ '^[0-9a-f]{64}$'),
    model_run_id TEXT NOT NULL CHECK (length(model_run_id) > 0),
    selection_id CHAR(64) NOT NULL
        CHECK (selection_id ~ '^[0-9a-f]{64}$'),
    experiment_id TEXT NOT NULL CHECK (length(experiment_id) > 0),
    model_sha256 CHAR(64) NOT NULL
        CHECK (model_sha256 ~ '^[0-9a-f]{64}$'),
    input_sha256 CHAR(64) NOT NULL
        CHECK (input_sha256 ~ '^[0-9a-f]{64}$'),
    manifest_sha256 CHAR(64) NOT NULL
        CHECK (manifest_sha256 ~ '^[0-9a-f]{64}$'),
    predictions_sha256 CHAR(64) NOT NULL
        CHECK (predictions_sha256 ~ '^[0-9a-f]{64}$'),
    feature_variant TEXT NOT NULL CHECK (length(feature_variant) > 0),
    feature_config_sha256 CHAR(64) NOT NULL
        CHECK (feature_config_sha256 ~ '^[0-9a-f]{64}$'),
    protocol_version TEXT NOT NULL CHECK (length(protocol_version) > 0),
    threshold DOUBLE PRECISION NOT NULL CHECK (threshold BETWEEN 0 AND 1),
    expected_rows BIGINT NOT NULL CHECK (expected_rows > 0),
    provenance JSONB NOT NULL CHECK (jsonb_typeof(provenance) = 'object'),
    persisted_at TIMESTAMPTZ NOT NULL DEFAULT clock_timestamp(),
    CONSTRAINT prediction_batches_identity_uq
        UNIQUE (batch_id, model_run_id, selection_id)
);

COMMENT ON TABLE prediction_batches IS
    'Verified immutable batch provenance; one row per published batch_id.';
COMMENT ON COLUMN prediction_batches.provenance IS
    'Allowlisted manifest provenance only; excludes local paths, credentials, and transaction data.';

CREATE TABLE transaction_predictions (
    batch_id CHAR(64) NOT NULL,
    source_sha256 CHAR(64) NOT NULL,
    source_record_number BIGINT NOT NULL CHECK (source_record_number >= 1),
    model_run_id TEXT NOT NULL,
    selection_id CHAR(64) NOT NULL,
    risk_score DOUBLE PRECISION NOT NULL CHECK (risk_score BETWEEN 0 AND 1),
    threshold DOUBLE PRECISION NOT NULL CHECK (threshold BETWEEN 0 AND 1),
    is_flagged BOOLEAN NOT NULL,
    persisted_at TIMESTAMPTZ NOT NULL DEFAULT clock_timestamp(),
    CONSTRAINT transaction_predictions_pk
        PRIMARY KEY (batch_id, source_sha256, source_record_number),
    CONSTRAINT transaction_predictions_source_fk
        FOREIGN KEY (source_sha256, source_record_number)
        REFERENCES transactions (source_sha256, source_record_number)
        ON DELETE RESTRICT,
    CONSTRAINT transaction_predictions_batch_fk
        FOREIGN KEY (batch_id, model_run_id, selection_id)
        REFERENCES prediction_batches (batch_id, model_run_id, selection_id)
        ON DELETE RESTRICT,
    CONSTRAINT transaction_predictions_threshold_ck
        CHECK (is_flagged = (risk_score >= threshold))
);

COMMENT ON TABLE transaction_predictions IS
    'Immutable model scores linked to the exact source snapshot row and verified batch.';
COMMENT ON COLUMN transaction_predictions.source_record_number IS
    'One-based row ordinal in the source snapshot identified by source_sha256.';
COMMENT ON COLUMN transaction_predictions.risk_score IS
    'Model risk score; not represented as a calibrated probability.';

CREATE INDEX transaction_predictions_transaction_idx
    ON transaction_predictions (source_sha256, source_record_number, persisted_at DESC);
CREATE INDEX transaction_predictions_model_idx
    ON transaction_predictions (model_run_id, selection_id, persisted_at DESC);
