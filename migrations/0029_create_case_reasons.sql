-- File: migrations/0029_create_case_reasons.sql
-- Purpose: Level 25a - keep, for every case, the facts that pushed the account's score up (closes issue 20-1).
--
-- The story in plain English:
--   * A case is opened because of an account score. The score alone does not say why it is high.
--   * A job beside the decisions (decisions/case_reason_worker.py) puts the facts of that score through the same model
--     again, checks that the same score comes out, and stores the strongest reasons here. Once: a row never changes.
--   * 'verified' means that the score came out the same, so the reasons belong to it.
--     'not_verified' means that it did not, or that the facts are gone. Then there are no reasons, only the problem in
--     words. A reader must be told so; the reasons are never guessed.
--   * checked_against says how strong the check was. 'raw_score' compared with the model's own number. 'probability'
--     compared only with the calibrated probability of the decision, because the raw score had left Redis. Several raw
--     scores can share one probability, so that check is weaker.
--
-- Idempotent: IF NOT EXISTS, and the policy is dropped before it is created.

CREATE TABLE IF NOT EXISTS case_reasons (
  case_id BIGINT PRIMARY KEY REFERENCES analyst_cases (id),
  run_id TEXT NOT NULL,
  bank_id TEXT NOT NULL,
  account_id TEXT NOT NULL,
  status TEXT NOT NULL CHECK (status IN ('verified', 'not_verified')),
  problem TEXT NULL,
  checked_against TEXT NULL CHECK (checked_against IS NULL OR checked_against IN ('raw_score', 'probability')),
  recomputed_score DOUBLE PRECISION NULL CHECK (recomputed_score IS NULL OR recomputed_score BETWEEN 0 AND 1),
  model_sha256 TEXT NOT NULL CHECK (model_sha256 ~ '^[0-9a-f]{64}$'),
  reasons JSONB NOT NULL CHECK (jsonb_typeof(reasons) = 'array'),
  facts JSONB NULL CHECK (facts IS NULL OR jsonb_typeof(facts) = 'object'),
  created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
  -- A verified row has everything; a row that is not verified gives no reasons and no facts that could be quoted.
  CONSTRAINT ck_case_reasons_complete CHECK (
    (status = 'verified' AND problem IS NULL AND num_nonnulls(checked_against, recomputed_score, facts) = 3)
    OR (
      status = 'not_verified' AND problem IS NOT NULL AND checked_against IS NULL AND facts IS NULL
      AND jsonb_array_length(reasons) = 0
    )
  )
);

-- The API role may add and read rows, but not change them.
DO $$
BEGIN
  EXECUTE format('GRANT SELECT, INSERT ON TABLE %I.case_reasons TO ashfall_bank_api;', current_schema());
END
$$;

-- Row-level security: a bank sees and writes only its own rows.
ALTER TABLE case_reasons ENABLE ROW LEVEL SECURITY;
DROP POLICY IF EXISTS bank_isolation_case_reasons ON case_reasons;
CREATE POLICY bank_isolation_case_reasons ON case_reasons
  FOR ALL TO ashfall_bank_api
  USING (bank_id = current_setting('app.bank_id', true))
  WITH CHECK (bank_id = current_setting('app.bank_id', true));
