-- File: migrations/0027_create_traces.sql
-- Purpose: Level 23 - the stored money traces of a bank, and the hold requests a trace sent to other banks.
--
-- The story in plain English:
--   * A complaint, or a hold request from another bank, starts one trace. The row in traces is written first, with
--     everything the walk needs (which payments, how much of each, and the moment it looks at). So when the database
--     connection drops half way, the next attempt starts from this row and sees exactly the same ledger.
--   * status 'running' means not finished yet, 'interrupted' that an attempt lost its connection and will be tried
--     again, 'complete' that result is final, and 'failed' that the bank's rows did not add up; failure_reason says
--     which. A failed trace never has a result, so nobody can mistake a guess for a finding.
--   * result is one JSON document: the accounts, every hop with its amounts under BOTH allocation rules, and where
--     the money ended. It is written once, together with the holds and liens it led to.
--   * trace_holds has one row per payment that left for another bank. The unique key is what makes a second hold for
--     the same payment and complaint impossible, however often a trace is repeated.
--   * held_paise is money kept from leaving, never money given back to the victim (issue L3).
--
-- Idempotent: every CREATE uses IF NOT EXISTS and each policy is dropped before it is created.

-- ---------------------------------------------------------------------------
-- 1. Table: traces
-- ---------------------------------------------------------------------------
-- origin_ref is '' for the bank's own complaint. For a hold request it is the payment the other bank named, so two
-- requests about one complaint make two traces. from_bank_id is the bank that asked and gets the answer. as_of is event time: rows after it are not part of the trace.
CREATE TABLE IF NOT EXISTS traces (
  id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
  run_id TEXT NOT NULL,
  bank_id TEXT NOT NULL,
  complaint_id TEXT NOT NULL,
  origin TEXT NOT NULL CHECK (origin IN ('complaint', 'hold_request')),
  origin_ref TEXT NOT NULL,
  from_bank_id TEXT NULL,
  seeds JSONB NOT NULL CHECK (jsonb_typeof(seeds) = 'array' AND jsonb_array_length(seeds) >= 1),
  as_of TIMESTAMPTZ NOT NULL,
  status TEXT NOT NULL DEFAULT 'running' CHECK (status IN ('running', 'interrupted', 'complete', 'failed')),
  attempts INTEGER NOT NULL DEFAULT 0 CHECK (attempts >= 0),
  failure_reason TEXT NULL,
  result JSONB NULL,
  created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
  CONSTRAINT uq_traces_origin UNIQUE (run_id, bank_id, complaint_id, origin, origin_ref),
  CONSTRAINT ck_traces_origin_ref CHECK ((origin = 'complaint') = (origin_ref = '')),
  CONSTRAINT ck_traces_from_bank CHECK ((origin = 'hold_request') = (from_bank_id IS NOT NULL)),
  CONSTRAINT ck_traces_result CHECK ((status = 'complete') = (result IS NOT NULL)),
  CONSTRAINT ck_traces_failure CHECK ((status = 'failed') = (failure_reason IS NOT NULL))
);

CREATE INDEX IF NOT EXISTS idx_traces_unfinished ON traces (bank_id, id) WHERE status IN ('running', 'interrupted');

-- ---------------------------------------------------------------------------
-- 2. Table: trace_holds
-- ---------------------------------------------------------------------------
-- requested_paise is the traced amount under the trace's hold rule. The answer columns stay empty until the other
-- bank answers; a hold that landed after the money left is 'too_late' and holds nothing.
CREATE TABLE IF NOT EXISTS trace_holds (
  id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
  trace_id BIGINT NOT NULL REFERENCES traces (id),
  run_id TEXT NOT NULL,
  bank_id TEXT NOT NULL,
  complaint_id TEXT NOT NULL,
  payment_id TEXT NOT NULL,
  to_bank_id TEXT NOT NULL,
  requested_paise BIGINT NOT NULL CHECK (requested_paise > 0),
  requested_at TIMESTAMPTZ NOT NULL,
  status TEXT NOT NULL DEFAULT 'requested' CHECK (status IN ('requested', 'applied', 'too_late', 'missed')),
  held_paise BIGINT NULL,
  answered_at TIMESTAMPTZ NULL,
  CONSTRAINT uq_trace_holds_payment UNIQUE (run_id, bank_id, complaint_id, payment_id),
  CONSTRAINT ck_trace_holds_answer CHECK ((status = 'requested') = (held_paise IS NULL AND answered_at IS NULL)),
  CONSTRAINT ck_trace_holds_held CHECK (held_paise IS NULL OR held_paise BETWEEN 0 AND requested_paise),
  CONSTRAINT ck_trace_holds_nothing_held CHECK (status NOT IN ('too_late', 'missed') OR held_paise = 0),
  CONSTRAINT ck_trace_holds_time CHECK (answered_at IS NULL OR answered_at >= requested_at)
);

CREATE INDEX IF NOT EXISTS idx_trace_holds_trace ON trace_holds (trace_id);

-- ---------------------------------------------------------------------------
-- 3. Role privileges for ashfall_bank_api
-- ---------------------------------------------------------------------------
-- UPDATE covers only what changes later: the state of a trace and the answer to a hold. What a trace was started with
-- can never be rewritten. national_outbox gets INSERT, so a hold request is staged in the same transaction as the
-- trace that asked for it; the role reads back only event_id, which ON CONFLICT needs.
DO $$
BEGIN
  EXECUTE format('GRANT SELECT, INSERT ON TABLE %I.traces, %I.trace_holds TO ashfall_bank_api;', current_schema(), current_schema());
  EXECUTE format('GRANT UPDATE (status, attempts, failure_reason, result) ON TABLE %I.traces TO ashfall_bank_api;', current_schema());
  EXECUTE format('GRANT UPDATE (status, held_paise, answered_at) ON TABLE %I.trace_holds TO ashfall_bank_api;', current_schema());
  EXECUTE format('GRANT INSERT, SELECT (event_id) ON TABLE %I.national_outbox TO ashfall_bank_api;', current_schema());
END
$$;

-- ---------------------------------------------------------------------------
-- 4. Row level security, the same policy as migration 0025
-- ---------------------------------------------------------------------------
ALTER TABLE traces ENABLE ROW LEVEL SECURITY;
DROP POLICY IF EXISTS bank_isolation_traces ON traces;
CREATE POLICY bank_isolation_traces ON traces
  FOR ALL TO ashfall_bank_api
  USING (bank_id = current_setting('app.bank_id', true))
  WITH CHECK (bank_id = current_setting('app.bank_id', true));

ALTER TABLE trace_holds ENABLE ROW LEVEL SECURITY;
DROP POLICY IF EXISTS bank_isolation_trace_holds ON trace_holds;
CREATE POLICY bank_isolation_trace_holds ON trace_holds
  FOR ALL TO ashfall_bank_api
  USING (bank_id = current_setting('app.bank_id', true))
  WITH CHECK (bank_id = current_setting('app.bank_id', true));
