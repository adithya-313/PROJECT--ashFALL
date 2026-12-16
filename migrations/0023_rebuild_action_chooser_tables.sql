-- File: migrations/0023_rebuild_action_chooser_tables.sql
-- Purpose: Level 21a - rebuild the four action-chooser tables in the agreed shape, with row-level security.
--
-- The story in plain English:
--   * Migration 0022 created decisions, actions, approval_tasks and appeals in a first shape. That shape is
--     missing the agreed case snapshot columns (account, case kind, probabilities, complaint list, candidate
--     snapshot, cost-file hash, decision times), has no row-level security, and hangs approval tasks and
--     appeals off a decision instead of one action row.
--   * The 0022 tables hold only test data, so this migration drops the four tables and creates them again
--     in the agreed shape. No rows are copied across.
--   * One decision is one row in decisions. The money rows it writes are in actions. An action that needs an
--     analyst writes one row in approval_tasks and waits with status 'pending_approval'. A customer or bank
--     may appeal one active action in appeals, at most one open appeal per action.
--   * Rows are audit records, so no row carries ON DELETE CASCADE: a decision or action that has children
--     cannot be deleted by accident.
--   * Row-level security, the isolation policy and the grants to role ashfall_bank_api follow migration
--     0007_bank_api_requests_and_records.sql, so a bank-scoped transaction sees only its own rows.
--
-- Idempotent: the DROP TABLE IF EXISTS ... CASCADE removes any earlier copy of the four tables, and every
-- CREATE uses IF NOT EXISTS, so applying this file again leaves the same four empty tables.

-- ---------------------------------------------------------------------------
-- 0. Drop the 0022 tables (test data only)
-- ---------------------------------------------------------------------------
DROP TABLE IF EXISTS appeals, approval_tasks, actions, decisions CASCADE;

-- ---------------------------------------------------------------------------
-- 1. Table: decisions
-- ---------------------------------------------------------------------------
-- One row per case per run. The row is a snapshot of the case and the chooser's answer, so a later reader can
-- check the answer without the original case. UNIQUE (run_id, bank_id, case_id) makes a repeated save a no-op
-- instead of a doubled decision.
CREATE TABLE IF NOT EXISTS decisions (
  id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
  run_id TEXT NOT NULL,
  bank_id TEXT NOT NULL,
  case_id TEXT NOT NULL,
  account_id TEXT NOT NULL,
  case_kind TEXT NOT NULL CHECK (case_kind IN ('payment', 'account')),
  account_type TEXT NOT NULL CHECK (account_type IN ('person', 'shop')),
  mule_probability DOUBLE PRECISION NOT NULL CHECK (mule_probability >= 0 AND mule_probability <= 1),
  balance_paise BIGINT NOT NULL CHECK (balance_paise >= 0),
  payment_amount_paise BIGINT NULL CHECK (payment_amount_paise IS NULL OR payment_amount_paise >= 0),
  complaint_ids TEXT[] NOT NULL,
  chosen_action TEXT NOT NULL,
  needs_approval BOOLEAN NOT NULL,
  expected_harm_paise BIGINT NOT NULL CHECK (expected_harm_paise >= 0),
  reasons JSONB NOT NULL CHECK (jsonb_typeof(reasons) = 'array'),
  candidates JSONB NOT NULL CHECK (jsonb_typeof(candidates) = 'array'),
  costs_sha256 TEXT NOT NULL CHECK (costs_sha256 ~ '^[0-9a-f]{64}$'),
  decided_at TIMESTAMPTZ NOT NULL,
  expires_at TIMESTAMPTZ NOT NULL CHECK (expires_at > decided_at),
  created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
  CONSTRAINT uq_decisions_run_bank_case UNIQUE (run_id, bank_id, case_id)
);

CREATE INDEX IF NOT EXISTS idx_decisions_bank_run_decided
  ON decisions (bank_id, run_id, decided_at);

-- ---------------------------------------------------------------------------
-- 2. Table: actions
-- ---------------------------------------------------------------------------
-- The rows the winning action really writes, not the eight candidates it compared. A lien writes one row per
-- complaint ("lien_<complaint_id>"), a hold writes one row per police-screened complaint
-- ("hold_<complaint_id>"), and any other action writes one row with no complaint and no encumbrance.
-- status starts as 'pending_approval' when an analyst must review it, otherwise 'active'. It moves to
-- 'rejected', 'released' or (from a later level) 'expired'. released_at is filled exactly when the row is
-- 'released', which the CHECK keeps true.
CREATE TABLE IF NOT EXISTS actions (
  id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
  decision_id BIGINT NOT NULL REFERENCES decisions (id),
  run_id TEXT NOT NULL,
  bank_id TEXT NOT NULL,
  account_id TEXT NOT NULL,
  action TEXT NOT NULL,
  complaint_id TEXT NULL,
  encumbrance_id TEXT NULL,
  amount_paise BIGINT NOT NULL CHECK (amount_paise >= 0),
  status TEXT NOT NULL CHECK (status IN ('pending_approval', 'active', 'rejected', 'released', 'expired')),
  starts_at TIMESTAMPTZ NOT NULL,
  expires_at TIMESTAMPTZ NOT NULL CHECK (expires_at > starts_at),
  released_at TIMESTAMPTZ NULL,
  CONSTRAINT ck_actions_released_at CHECK ((status = 'released') = (released_at IS NOT NULL)),
  CONSTRAINT uq_actions_decision_complaint UNIQUE (decision_id, complaint_id)
);

-- UNIQUE (decision_id, complaint_id) cannot stop a second row for the same decision when complaint_id is NULL,
-- because in SQL two NULLs are never equal. An action that is not tied to a complaint must still appear at most
-- once per decision.
CREATE UNIQUE INDEX IF NOT EXISTS uq_actions_decision_without_complaint
  ON actions (decision_id)
  WHERE complaint_id IS NULL;

CREATE INDEX IF NOT EXISTS idx_actions_bank_account_status
  ON actions (bank_id, account_id, status);

-- ---------------------------------------------------------------------------
-- 3. Table: approval_tasks
-- ---------------------------------------------------------------------------
-- One analyst review per action row: action_id is UNIQUE. A task starts 'open' with resolved_at NULL, and is
-- 'approved' or 'rejected' with resolved_at filled, which the CHECK keeps true.
CREATE TABLE IF NOT EXISTS approval_tasks (
  id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
  action_id BIGINT NOT NULL UNIQUE REFERENCES actions (id),
  run_id TEXT NOT NULL,
  bank_id TEXT NOT NULL,
  status TEXT NOT NULL CHECK (status IN ('open', 'approved', 'rejected')),
  created_at TIMESTAMPTZ NOT NULL,
  resolved_at TIMESTAMPTZ NULL,
  CONSTRAINT ck_approval_tasks_resolved_at CHECK ((status = 'open') = (resolved_at IS NULL))
);

CREATE INDEX IF NOT EXISTS idx_approval_tasks_bank_status
  ON approval_tasks (bank_id, status);

-- ---------------------------------------------------------------------------
-- 4. Table: appeals
-- ---------------------------------------------------------------------------
-- A customer or bank may appeal one action row. A reason must hold 1 to 1000 non-blank characters. An appeal
-- starts 'open' with resolved_at NULL, and ends 'upheld' or 'released' with resolved_at filled. The partial
-- unique index allows only one open appeal per action, while keeping the closed appeals as history.
CREATE TABLE IF NOT EXISTS appeals (
  id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
  action_id BIGINT NOT NULL REFERENCES actions (id),
  run_id TEXT NOT NULL,
  bank_id TEXT NOT NULL,
  reason TEXT NOT NULL CHECK (length(btrim(reason)) BETWEEN 1 AND 1000),
  status TEXT NOT NULL CHECK (status IN ('open', 'upheld', 'released')),
  opened_at TIMESTAMPTZ NOT NULL,
  resolved_at TIMESTAMPTZ NULL,
  CONSTRAINT ck_appeals_resolved_at CHECK ((status = 'open') = (resolved_at IS NULL))
);

CREATE UNIQUE INDEX IF NOT EXISTS uq_appeals_open_action
  ON appeals (action_id)
  WHERE status = 'open';

-- ---------------------------------------------------------------------------
-- 5. Role Privileges for ashfall_bank_api
-- ---------------------------------------------------------------------------
-- Copied from migration 0007 section 7. Every table here is written and updated by a bank-scoped transaction:
-- a decision is inserted once, an action and its approval task move through statuses, and an appeal is
-- opened and resolved. The store also reads rows back under the same role.
DO $$
BEGIN
  EXECUTE format('GRANT SELECT, INSERT, UPDATE ON TABLE %I.decisions TO ashfall_bank_api;', current_schema());
  EXECUTE format('GRANT SELECT, INSERT, UPDATE ON TABLE %I.actions TO ashfall_bank_api;', current_schema());
  EXECUTE format('GRANT SELECT, INSERT, UPDATE ON TABLE %I.approval_tasks TO ashfall_bank_api;', current_schema());
  EXECUTE format('GRANT SELECT, INSERT, UPDATE ON TABLE %I.appeals TO ashfall_bank_api;', current_schema());
END
$$;

-- ---------------------------------------------------------------------------
-- 6. Row Level Security Policies
-- ---------------------------------------------------------------------------
-- Copied from migration 0007 section 8: a bank-scoped transaction sets app.bank_id, and the policy hides every
-- row that belongs to another bank and refuses an insert or update that would give a row another bank's id.
ALTER TABLE decisions ENABLE ROW LEVEL SECURITY;
DROP POLICY IF EXISTS bank_isolation_decisions ON decisions;
CREATE POLICY bank_isolation_decisions ON decisions
  FOR ALL TO ashfall_bank_api
  USING (bank_id = current_setting('app.bank_id', true))
  WITH CHECK (bank_id = current_setting('app.bank_id', true));

ALTER TABLE actions ENABLE ROW LEVEL SECURITY;
DROP POLICY IF EXISTS bank_isolation_actions ON actions;
CREATE POLICY bank_isolation_actions ON actions
  FOR ALL TO ashfall_bank_api
  USING (bank_id = current_setting('app.bank_id', true))
  WITH CHECK (bank_id = current_setting('app.bank_id', true));

ALTER TABLE approval_tasks ENABLE ROW LEVEL SECURITY;
DROP POLICY IF EXISTS bank_isolation_approval_tasks ON approval_tasks;
CREATE POLICY bank_isolation_approval_tasks ON approval_tasks
  FOR ALL TO ashfall_bank_api
  USING (bank_id = current_setting('app.bank_id', true))
  WITH CHECK (bank_id = current_setting('app.bank_id', true));

ALTER TABLE appeals ENABLE ROW LEVEL SECURITY;
DROP POLICY IF EXISTS bank_isolation_appeals ON appeals;
CREATE POLICY bank_isolation_appeals ON appeals
  FOR ALL TO ashfall_bank_api
  USING (bank_id = current_setting('app.bank_id', true))
  WITH CHECK (bank_id = current_setting('app.bank_id', true));
