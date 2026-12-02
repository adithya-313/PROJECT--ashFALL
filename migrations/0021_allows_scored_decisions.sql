-- File: migrations/0021_allows_scored_decisions.sql
-- Purpose: Level 19e2a - let a stored decision be scored, and store what produced it (A-076 (e), (f)).
--
-- Every bank still answers "unscored" (config/bank_api.yaml), so this migration only widens what the table accepts.
-- New columns are NULL-able on purpose: an "unscored" row has no score, no path and no reason codes, and the rows
-- written today stay byte-identical.

-- 1. Widen the decision CHECK. 0007 named this constraint only implicitly, so Postgres generated
--    "bank_decision_requests_decision_check"; dropping that exact name makes the file safe to repeat.
ALTER TABLE bank_decision_requests
  DROP CONSTRAINT IF EXISTS bank_decision_requests_decision_check;

ALTER TABLE bank_decision_requests
  ADD CONSTRAINT bank_decision_requests_decision_check
  CHECK (decision IN ('unscored', 'allow', 'warn', 'hold'));

-- 2. Which path answered the decision: the switch itself ("unscored"), the model, or the rules fallback.
ALTER TABLE bank_decision_requests
  ADD COLUMN IF NOT EXISTS decision_path TEXT NULL;

ALTER TABLE bank_decision_requests
  DROP CONSTRAINT IF EXISTS bank_decision_requests_decision_path_check;

ALTER TABLE bank_decision_requests
  ADD CONSTRAINT bank_decision_requests_decision_path_check
  CHECK (decision_path IN ('unscored', 'model', 'rules'));

-- 3. The two scores. Cutoffs apply to score_raw (score_scale "raw", config/decision_thresholds.yaml), and
--    score_calibrated is the model's calibrated probability as returned to the bank (A-076 (f)).
ALTER TABLE bank_decision_requests
  ADD COLUMN IF NOT EXISTS score_raw DOUBLE PRECISION NULL;

ALTER TABLE bank_decision_requests
  ADD COLUMN IF NOT EXISTS score_calibrated DOUBLE PRECISION NULL;

-- 4. Why the rules answered instead of the model (A-076 (b): model errors fall back and are counted).
ALTER TABLE bank_decision_requests
  ADD COLUMN IF NOT EXISTS fallback_reason TEXT NULL;

-- 5. The A-074 reason codes that fired, so a stored decision can be explained without recomputing features.
ALTER TABLE bank_decision_requests
  ADD COLUMN IF NOT EXISTS reason_codes JSONB NULL;

-- 6. Per-stage timings for the decision path (features, scoring, total). NULL-able: a row written outside the
--    latency-instrumented path has no stage times, and replay never records time as evidence (A-076 (b)).
ALTER TABLE feature_log
  ADD COLUMN IF NOT EXISTS stage_times_ms JSONB NULL;
