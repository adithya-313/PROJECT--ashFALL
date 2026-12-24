-- File: migrations/0028_decisions_risk_source.sql
-- Purpose: Level 23d - a decision remembers which account score it was made with, and when that score was made.
--
-- The story in plain English:
--   * An account has two kinds of scores: one from the day close at midnight, and, with live account risk switched
--     on, one after each of its events (amendment A-079). The mule_probability of a decision does not say which of the
--     two it came from, so nobody could check later whether a lien rested on a fresh score or on yesterday's.
--   * risk_source is 'day_close' or 'live'. risk_scored_at is the moment the score looked at, in event time.
--   * Both are NULL for a payment case, whose probability comes from the payment model, and for every decision that
--     was stored before this migration. NULL means "not recorded". It is never filled in afterwards, because a
--     decisions row is an audit record (migration 0024).
--
-- Idempotent: the columns use IF NOT EXISTS, and the constraint is dropped before it is created.

ALTER TABLE decisions ADD COLUMN IF NOT EXISTS risk_source TEXT NULL;
ALTER TABLE decisions ADD COLUMN IF NOT EXISTS risk_scored_at TIMESTAMPTZ NULL;

-- One without the other says nothing, a payment case has neither, and a score is always older than the decision.
ALTER TABLE decisions DROP CONSTRAINT IF EXISTS ck_decisions_risk_source;
ALTER TABLE decisions ADD CONSTRAINT ck_decisions_risk_source CHECK (
  (risk_source IS NULL AND risk_scored_at IS NULL)
  OR (
    case_kind = 'account' AND risk_source IN ('day_close', 'live') AND risk_scored_at IS NOT NULL
    AND risk_scored_at < decided_at + interval '1 minute'
  )
);
