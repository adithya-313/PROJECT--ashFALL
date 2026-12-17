-- File: migrations/0024_decisions_insert_only.sql
-- Purpose: Level 21b - make the decisions table insert-only for the bank role.
--
-- The story in plain English:
--   * A decisions row is an audit record: the case snapshot and the chooser's answer, written once when the
--     case is decided. No code ever updates a decisions row.
--   * Migration 0023 granted the bank role SELECT, INSERT, UPDATE on decisions. UPDATE is not needed and must
--     not be allowed, because an audit record that can be edited cannot be trusted as a record.
--   * This migration takes UPDATE away from ashfall_bank_api and keeps SELECT and INSERT. The other three
--     action-chooser tables keep their grants from 0023.
--
-- Idempotent: REVOKE of a privilege the role does not hold does nothing, so applying this file again leaves the
-- same grants.

DO $$
BEGIN
  EXECUTE format('REVOKE UPDATE ON TABLE %I.decisions FROM ashfall_bank_api;', current_schema());
END
$$;
