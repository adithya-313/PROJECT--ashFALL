-- File: migrations/0030_create_case_explanations.sql
-- Purpose: Level 25a - keep the copilot's explanation of a case together with the result of its check.
--
-- The story in plain English:
--   * An explanation belongs to the decision that opened the case. It is written once and never changes, so it says the
--     same after the account got newer scores.
--   * 'grounded' means that every value in it was found again in its stored record. Only such a text may be shown.
--     'not_grounded' and 'bad_answer' are kept for the evaluation: they count how often the model fails.
--     When the language model cannot be reached, nothing is stored and the case is tried again.
--   * sentences and cautions are lists of sentences, each a list of pieces {text, fact}. A piece with a fact is a
--     stored value; the others are words. cautions are written by our own code and are always there to be shown.
--   * claims says for every value where it was read and whether it is verified.
--
-- Idempotent: IF NOT EXISTS, and the policy is dropped before it is created.

CREATE TABLE IF NOT EXISTS case_explanations (
  case_id BIGINT PRIMARY KEY REFERENCES analyst_cases (id),
  run_id TEXT NOT NULL,
  bank_id TEXT NOT NULL,
  status TEXT NOT NULL CHECK (status IN ('grounded', 'not_grounded', 'bad_answer')),
  problem TEXT NULL,
  sentences JSONB NOT NULL CHECK (jsonb_typeof(sentences) = 'array'),
  cautions JSONB NOT NULL CHECK (jsonb_typeof(cautions) = 'array'),
  claims JSONB NOT NULL CHECK (jsonb_typeof(claims) = 'array'),
  prompt_name TEXT NOT NULL,
  prompt_version INTEGER NOT NULL CHECK (prompt_version >= 1),
  prompt_sha256 TEXT NOT NULL CHECK (prompt_sha256 ~ '^[0-9a-f]{64}$'),
  model TEXT NULL,
  prompt_tokens INTEGER NULL CHECK (prompt_tokens >= 0),
  answer_tokens INTEGER NULL CHECK (answer_tokens >= 0),
  seconds DOUBLE PRECISION NULL CHECK (seconds >= 0),
  call_id TEXT NULL,
  created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
  -- A shown text has sentences and the cost of its call; every other row says what went wrong.
  CONSTRAINT ck_case_explanations_complete CHECK (
    (
      status = 'grounded' AND problem IS NULL AND jsonb_array_length(sentences) >= 1
      AND num_nonnulls(model, prompt_tokens, answer_tokens, seconds, call_id) = 5
    )
    OR (status <> 'grounded' AND problem IS NOT NULL)
  )
);

-- The API role may add and read rows, but not change them.
DO $$
BEGIN
  EXECUTE format('GRANT SELECT, INSERT ON TABLE %I.case_explanations TO ashfall_bank_api;', current_schema());
END
$$;

-- Row-level security: a bank sees and writes only its own rows.
ALTER TABLE case_explanations ENABLE ROW LEVEL SECURITY;
DROP POLICY IF EXISTS bank_isolation_case_explanations ON case_explanations;
CREATE POLICY bank_isolation_case_explanations ON case_explanations
  FOR ALL TO ashfall_bank_api
  USING (bank_id = current_setting('app.bank_id', true))
  WITH CHECK (bank_id = current_setting('app.bank_id', true));
