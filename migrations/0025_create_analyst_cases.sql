-- File: migrations/0025_create_analyst_cases.sql
-- Purpose: Level 22a - the cases a reviewer works through, and who resolved an approval task and why.
--
-- The story in plain English:
--   * Some account decisions need a second look. Each of them gets one row in analyst_cases, which stays 'open'
--     until a reviewer gives a verdict and then becomes 'closed'.
--   * The row keeps two harms copied from the decision, because the queue needs both. no_action_harm_paise is
--     the harm while nothing is in force. action_harm_paise is the harm left once the chosen action works. Which
--     one applies can change while the case waits (an approval arrives, an appeal releases the action), so the
--     queue picks between them when it is read and nothing here has to be updated.
--   * A verdict fills closed_at, verdict, reason and reviewer together. A case can therefore never be closed
--     without saying what was decided, when, why and by whom.
--   * approval_tasks gains the same reason and reviewer. They are nullable because tasks resolved before this
--     migration have neither.
--
-- Idempotent: every CREATE and ADD COLUMN uses IF NOT EXISTS, and the policy is dropped before it is created.

-- ---------------------------------------------------------------------------
-- 1. Table: analyst_cases
-- ---------------------------------------------------------------------------
-- UNIQUE decision_id gives one case per decision, so opening the same case twice cannot make a second row.
-- reviewer separates a real person from the simulated analyst, so simulated work is always labelled as such.
CREATE TABLE IF NOT EXISTS analyst_cases (
  id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
  decision_id BIGINT NOT NULL UNIQUE REFERENCES decisions (id),
  run_id TEXT NOT NULL,
  bank_id TEXT NOT NULL,
  account_id TEXT NOT NULL,
  no_action_harm_paise BIGINT NOT NULL CHECK (no_action_harm_paise >= 0),
  action_harm_paise BIGINT NOT NULL CHECK (action_harm_paise >= 0),
  status TEXT NOT NULL DEFAULT 'open' CHECK (status IN ('open', 'closed')),
  opened_at TIMESTAMPTZ NOT NULL,
  closed_at TIMESTAMPTZ NULL,
  verdict TEXT NULL CHECK (verdict IS NULL OR verdict IN ('fraud', 'not_fraud')),
  reason TEXT NULL CHECK (reason IS NULL OR length(btrim(reason)) BETWEEN 1 AND 1000),
  reviewer TEXT NULL CHECK (reviewer IS NULL OR reviewer IN ('person', 'simulated_analyst')),
  CONSTRAINT ck_analyst_cases_closed CHECK (
    (status = 'open' AND num_nonnulls(closed_at, verdict, reason, reviewer) = 0)
    OR (status = 'closed' AND num_nonnulls(closed_at, verdict, reason, reviewer) = 4)
  ),
  CONSTRAINT ck_analyst_cases_closed_after_open CHECK (closed_at IS NULL OR closed_at >= opened_at)
);

-- The queue is always read for one bank, one run and one status.
CREATE INDEX IF NOT EXISTS idx_analyst_cases_queue ON analyst_cases (bank_id, run_id, status);

-- ---------------------------------------------------------------------------
-- 2. Table: approval_tasks, reason and reviewer
-- ---------------------------------------------------------------------------
ALTER TABLE approval_tasks
  ADD COLUMN IF NOT EXISTS reason TEXT NULL CHECK (reason IS NULL OR length(btrim(reason)) BETWEEN 1 AND 1000),
  ADD COLUMN IF NOT EXISTS reviewer TEXT NULL CHECK (reviewer IS NULL OR reviewer IN ('person', 'simulated_analyst'));

-- ---------------------------------------------------------------------------
-- 3. Role privileges for ashfall_bank_api
-- ---------------------------------------------------------------------------
-- UPDATE is granted on the verdict columns only. The harms, the account and the opening time are a record of what
-- was known when the case opened, so the bank role cannot rewrite them.
DO $$
BEGIN
  EXECUTE format('GRANT SELECT, INSERT ON TABLE %I.analyst_cases TO ashfall_bank_api;', current_schema());
  EXECUTE format('GRANT UPDATE (status, closed_at, verdict, reason, reviewer) ON TABLE %I.analyst_cases TO ashfall_bank_api;', current_schema());
END
$$;

-- ---------------------------------------------------------------------------
-- 4. Row level security, the same policy as migration 0023
-- ---------------------------------------------------------------------------
ALTER TABLE analyst_cases ENABLE ROW LEVEL SECURITY;
DROP POLICY IF EXISTS bank_isolation_analyst_cases ON analyst_cases;
CREATE POLICY bank_isolation_analyst_cases ON analyst_cases
  FOR ALL TO ashfall_bank_api
  USING (bank_id = current_setting('app.bank_id', true))
  WITH CHECK (bank_id = current_setting('app.bank_id', true));
