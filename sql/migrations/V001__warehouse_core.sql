CREATE TABLE IF NOT EXISTS warehouse_snapshots (
    source_sha256 CHAR(64) PRIMARY KEY
        CHECK (source_sha256 ~ '^[0-9a-f]{64}$'),
    source_file_name TEXT NOT NULL CHECK (length(source_file_name) > 0),
    source_schema_version TEXT NOT NULL CHECK (length(source_schema_version) > 0),
    source_record_count BIGINT NOT NULL CHECK (source_record_count >= 0),
    registered_at TIMESTAMPTZ NOT NULL DEFAULT clock_timestamp()
);

COMMENT ON TABLE warehouse_snapshots IS
    'Metadata for an immutable source file; source_sha256 is the snapshot identity.';
COMMENT ON COLUMN warehouse_snapshots.registered_at IS
    'Database registration time, not a simulated PaySim event time.';

CREATE TABLE IF NOT EXISTS transactions (
    source_sha256 CHAR(64) NOT NULL,
    source_record_number BIGINT NOT NULL CHECK (source_record_number >= 1),
    step INTEGER NOT NULL CHECK (step >= 1),
    type TEXT NOT NULL CHECK (type IN ('PAYMENT', 'TRANSFER', 'CASH_OUT', 'DEBIT', 'CASH_IN')),
    amount NUMERIC(20, 2) NOT NULL CHECK (amount >= 0),
    name_orig TEXT NOT NULL CHECK (length(name_orig) > 0),
    oldbalance_org NUMERIC(20, 2) NOT NULL CHECK (oldbalance_org >= 0),
    newbalance_orig NUMERIC(20, 2) NOT NULL CHECK (newbalance_orig >= 0),
    name_dest TEXT NOT NULL CHECK (length(name_dest) > 0),
    oldbalance_dest NUMERIC(20, 2) NOT NULL CHECK (oldbalance_dest >= 0),
    newbalance_dest NUMERIC(20, 2) NOT NULL CHECK (newbalance_dest >= 0),
    ingested_at TIMESTAMPTZ NOT NULL DEFAULT clock_timestamp(),
    CONSTRAINT transactions_source_record_pk
        PRIMARY KEY (source_sha256, source_record_number),
    CONSTRAINT transactions_snapshot_fk
        FOREIGN KEY (source_sha256)
        REFERENCES warehouse_snapshots (source_sha256)
        ON DELETE RESTRICT
);

COMMENT ON TABLE transactions IS
    'PaySim source attributes excluding label and policy signal; balances and account names are retained as source data, not initial model features.';
COMMENT ON COLUMN transactions.source_record_number IS
    'One-based transaction-record ordinal after the header in the exact CSV identified by source_sha256; not a global business transaction ID.';
COMMENT ON COLUMN transactions.step IS
    'PaySim simulated hour index; not a calendar timestamp.';
COMMENT ON COLUMN transactions.ingested_at IS
    'Database insertion time; distinct from the PaySim step index.';

CREATE INDEX IF NOT EXISTS transactions_step_idx ON transactions (step);
CREATE INDEX IF NOT EXISTS transactions_type_idx ON transactions (type);

CREATE TABLE IF NOT EXISTS transaction_labels (
    source_sha256 CHAR(64) NOT NULL,
    source_record_number BIGINT NOT NULL,
    is_fraud BOOLEAN NOT NULL,
    label_available_at TIMESTAMPTZ,
    label_recorded_at TIMESTAMPTZ NOT NULL DEFAULT clock_timestamp(),
    CONSTRAINT transaction_labels_pk
        PRIMARY KEY (source_sha256, source_record_number),
    CONSTRAINT transaction_labels_transaction_fk
        FOREIGN KEY (source_sha256, source_record_number)
        REFERENCES transactions (source_sha256, source_record_number)
        ON DELETE RESTRICT
);

COMMENT ON TABLE transaction_labels IS
    'Target labels kept outside transaction attributes available to inference.';
COMMENT ON COLUMN transaction_labels.label_available_at IS
    'Nullable until a real label availability time is supplied; never inferred from step.';
COMMENT ON COLUMN transaction_labels.label_recorded_at IS
    'Database recording time, not the time the label became available.';

CREATE TABLE IF NOT EXISTS transaction_policy_signals (
    source_sha256 CHAR(64) NOT NULL,
    source_record_number BIGINT NOT NULL,
    is_flagged_fraud BOOLEAN NOT NULL,
    signal_observed_at TIMESTAMPTZ,
    signal_recorded_at TIMESTAMPTZ NOT NULL DEFAULT clock_timestamp(),
    CONSTRAINT transaction_policy_signals_pk
        PRIMARY KEY (source_sha256, source_record_number),
    CONSTRAINT transaction_policy_signals_transaction_fk
        FOREIGN KEY (source_sha256, source_record_number)
        REFERENCES transactions (source_sha256, source_record_number)
        ON DELETE RESTRICT
);

COMMENT ON TABLE transaction_policy_signals IS
    'Existing policy output kept separate from target labels and inference features.';
COMMENT ON COLUMN transaction_policy_signals.signal_observed_at IS
    'Nullable; the source file does not provide an observation timestamp.';

CREATE OR REPLACE VIEW inference_features_v1 AS
SELECT step, type, amount
FROM transactions;

COMMENT ON VIEW inference_features_v1 IS
    'Initial feature allowlist: step, type, amount only; excludes balances, account identifiers, target and policy signal.';
