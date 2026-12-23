-- File: migrations/0026_create_shadow_log_view.sql
-- Purpose: Level 22b - one line per decision with the outcome the bank has learned since, as a view.
--
-- The story in plain English:
--   * shadow_log answers "what did we decide, and was it right?" for every decision of a bank. It is a view, not a
--     table: every fact it shows is already stored. bank_decision_requests holds the payment decisions, feature_log
--     the features they were made on (Level 15c), decisions the account decisions, and labels the outcomes. Storing
--     them again would add a write to the decision path and a second copy that could disagree with the first.
--   * Because it is a view, an outcome completes a line by itself: as soon as the label is stored, the next read
--     shows it.
--   * decision_kind 'payment': the outcome is the newest label that names the payment. The label belongs to the bank
--     of the RECEIVING account. When that is another bank, this bank cannot see the label and the outcome stays
--     empty. That is the rule that each bank sees only its own data, not a missing join.
--   * decision_kind 'account': the outcome is the newest label about the account that arrived at or after the
--     decision. Earlier labels are the evidence the decision was made on, not its outcome.
--   * A label the bank has withdrawn (label_status_changes 'revoked') is no outcome.
--
-- SECURITY: security_invoker = true is required. A view normally reads its tables with the rights of its OWNER, and
-- row-level security does not apply to the owner, so a plain view would show every bank's rows to every bank. With
-- this setting the tables are read with the rights of the caller and each bank sees its own rows only.
-- tests/integration/test_shadow_log.py fails if the setting is removed.
--
-- Idempotent: CREATE OR REPLACE keeps the same columns, and repeating a GRANT changes nothing.

CREATE OR REPLACE VIEW shadow_log WITH (security_invoker = true) AS
WITH standing_labels AS (
  SELECT l.run_id, l.bank_id, l.account_id, l.payment_ids, l.source, l.label_id, l.verdict, l.arrival_time
  FROM labels l
  WHERE NOT EXISTS (
    SELECT 1
    FROM label_status_changes s
    WHERE s.bank_id = l.bank_id
      AND s.source = l.source
      AND s.label_id = l.label_id
      AND s.account_id = l.account_id
      AND s.change = 'revoked'
  )
),
payment_outcomes AS (
  -- One row per payment: the newest label that names it. Built once and joined, so a read does not search the labels
  -- again for every decision.
  SELECT DISTINCT ON (l.bank_id, named.payment_id)
         l.bank_id, named.payment_id, l.source, l.verdict, l.arrival_time
  FROM standing_labels l
  CROSS JOIN LATERAL unnest(l.payment_ids) AS named (payment_id)
  ORDER BY l.bank_id, named.payment_id, l.arrival_time DESC, l.source, l.label_id
)
SELECT 'payment'::text AS decision_kind,
       r.bank_id,
       split_part(r.payment_id, '-', 1) AS run_id,
       r.payment_id AS reference,
       r.request->>'sender_account_id' AS account_id,
       (r.request->>'event_time')::timestamptz AS decided_at,
       r.decision AS answer,
       r.decision_path,
       r.score_calibrated AS probability,
       features.status AS feature_status,
       o.verdict AS outcome,
       o.source AS outcome_source,
       o.arrival_time AS outcome_arrived_at
FROM bank_decision_requests r
LEFT JOIN LATERAL (
  SELECT f.status
  FROM feature_log f
  WHERE f.bank_id = r.bank_id AND f.payment_id = r.payment_id
  ORDER BY f.decision_time DESC
  LIMIT 1
) features ON TRUE
LEFT JOIN payment_outcomes o
  ON o.bank_id = r.bank_id AND o.payment_id = r.payment_id
UNION ALL
SELECT 'account'::text,
       d.bank_id,
       d.run_id,
       d.case_id,
       d.account_id,
       d.decided_at,
       d.chosen_action,
       NULL::text,
       d.mule_probability,
       NULL::text,
       o.verdict,
       o.source,
       o.arrival_time
FROM decisions d
LEFT JOIN LATERAL (
  SELECT l.verdict, l.source, l.arrival_time
  FROM standing_labels l
  WHERE l.bank_id = d.bank_id
    AND l.run_id = d.run_id
    AND l.account_id = d.account_id
    AND l.arrival_time >= d.decided_at
  ORDER BY l.arrival_time DESC, l.source, l.label_id
  LIMIT 1
) o ON TRUE
WHERE d.case_kind = 'account';

DO $$
BEGIN
  EXECUTE format('GRANT SELECT ON %I.shadow_log TO ashfall_bank_api;', current_schema());
END
$$;
