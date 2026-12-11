-- File: migrations/0022_create_action_chooser_tables.sql
-- Purpose: Level 21a - store what the action chooser decided, what it placed, and what a human must review.
--
-- One decision is one row in decisions. The money-level rows it writes are in actions: one row per complaint for a
-- lien or a hold, and one row with no complaint for an action that is not tied to a complaint. An action that needs an
-- analyst writes one row in approval_tasks instead of acting. A customer who appeals a decision writes one row in
-- appeals.
--
-- These tables belong to the analyst side, not to the bank API, so they get no grant and no row-level security here.
-- A later level that exposes them to a bank must add both, the way 0007 and 0020 do.

-- ---------------------------------------------------------------------------
-- 1. Table: decisions
-- ---------------------------------------------------------------------------
-- One row per case per run. UNIQUE (run_id, bank_id, case_id) makes a repeated save of the same case fail instead of
-- doubling the decision, and lets a reader find the one decision for a case.
CREATE TABLE IF NOT EXISTS decisions (
  id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
  run_id TEXT NOT NULL,
  bank_id TEXT NOT NULL,
  case_id TEXT NOT NULL,
  chosen_action TEXT NOT NULL,
  expected_harm_paise BIGINT NOT NULL CHECK (expected_harm_paise >= 0),
  needs_approval BOOLEAN NOT NULL,
  expires_at_minute BIGINT NOT NULL CHECK (expires_at_minute >= 0),
  reasons TEXT[] NOT NULL,
  created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
  CONSTRAINT uq_decisions_run_bank_case UNIQUE (run_id, bank_id, case_id)
);

CREATE INDEX IF NOT EXISTS idx_decisions_case
  ON decisions (bank_id, case_id);

-- ---------------------------------------------------------------------------
-- 2. Table: actions
-- ---------------------------------------------------------------------------
-- The actions the decision really wrote, not the eight candidates it compared. amount_paise is the money the row
-- protects, which is the complaint's disputed amount for a lien and a hold, and zero for an action that protects by
-- stopping something rather than by naming an amount. encumbrance_id is the name the world uses for the lien or hold,
-- "lien_<complaint_id>" or "hold_<complaint_id>" (world/hold_replay.py).
CREATE TABLE IF NOT EXISTS actions (
  id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
  decision_id BIGINT NOT NULL REFERENCES decisions (id) ON DELETE CASCADE,
  action TEXT NOT NULL,
  complaint_id TEXT NULL,
  encumbrance_id TEXT NULL,
  amount_paise BIGINT NOT NULL DEFAULT 0 CHECK (amount_paise >= 0),
  created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
  CONSTRAINT uq_actions_decision_complaint UNIQUE (decision_id, complaint_id)
);

-- UNIQUE (decision_id, complaint_id) cannot stop a second row for the same decision when complaint_id is NULL,
-- because in SQL two NULLs are never equal. An action that is not tied to a complaint must still appear at most once.
CREATE UNIQUE INDEX IF NOT EXISTS uq_actions_decision_without_complaint
  ON actions (decision_id)
  WHERE complaint_id IS NULL;

CREATE INDEX IF NOT EXISTS idx_actions_decision
  ON actions (decision_id);

-- ---------------------------------------------------------------------------
-- 3. Table: approval_tasks
-- ---------------------------------------------------------------------------
-- An action that needs an analyst writes one task here and does not act. One decision has at most one task, so a
-- repeated save cannot create a second review of the same decision.
CREATE TABLE IF NOT EXISTS approval_tasks (
  id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
  decision_id BIGINT NOT NULL REFERENCES decisions (id) ON DELETE CASCADE,
  action TEXT NOT NULL,
  status TEXT NOT NULL DEFAULT 'pending' CHECK (status IN ('pending', 'approved', 'rejected')),
  created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
  CONSTRAINT uq_approval_tasks_decision UNIQUE (decision_id)
);

CREATE INDEX IF NOT EXISTS idx_approval_tasks_status
  ON approval_tasks (status);

-- ---------------------------------------------------------------------------
-- 4. Table: appeals
-- ---------------------------------------------------------------------------
-- A customer or bank may appeal one decision. The decision itself is never edited: the appeal records the outcome
-- next to it, so the history stays readable.
CREATE TABLE IF NOT EXISTS appeals (
  id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
  decision_id BIGINT NOT NULL REFERENCES decisions (id) ON DELETE CASCADE,
  status TEXT NOT NULL DEFAULT 'open' CHECK (status IN ('open', 'upheld', 'overturned')),
  reason TEXT NULL CHECK (reason IS NULL OR length(reason) <= 1000),
  created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
  CONSTRAINT uq_appeals_decision UNIQUE (decision_id)
);
