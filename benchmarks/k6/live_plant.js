// File: benchmarks/k6/live_plant.js
// Purpose: Plays the banks during a load run: decisions, payments and complaints at a fixed pace (Level 24b).
//
// What k6 is
//   A program that sends HTTP requests and measures the answers. It reads this file, written in JavaScript.
//   benchmarks/load_run.py starts it inside Docker's network, next to the API, and gives it its numbers.
//
// The most important idea: requests arrive at a fixed pace
//   Real customers do not wait for each other. When the server gets slow, the next payments still come. A test that
//   sends the next request only after the last answer would slow down together with the server and look healthy.
//   So every "scenario" below starts a set number of requests per second, whatever the server does. A "virtual user"
//   (VU) is one waiting caller. When all of them are waiting, k6 cannot start a request in time and counts it as
//   "dropped": that number must be 0, otherwise the pace was not kept and the run says nothing.
//
// The scenarios
//   ramp_up     the pace rises to the first step
//   step_<n>    n requests per second for a while. The numbers of the report come from here. The first step is the
//               festival peak; the later ones look for the most the plant can do
//   beyond      far more than the plant can do, to see the overload switch
//   ramp_down   the pace falls back to the start
//   after       the first step once more: decisions must be made by the model again
//   feed        completed payments, the way banks report them, during all of the above
//   complaints  victims complain about payments of the feed. They start the money tracer
//
// To change the numbers: config/load_test.yaml. This file holds no rate or time of its own.

import http from 'k6/http';
import crypto from 'k6/crypto';
import exec from 'k6/execution';
import { Counter, Trend } from 'k6/metrics';

// load_run.py writes this file: the plan, the API key and the signing secret of bank_0, and the id of this run.
const run = JSON.parse(open(__ENV.LOAD_SETTINGS));
const plan = run.plan;
const BANK = 'bank_0';

const answers = new Counter('decision_answers');
const decisionTime = new Trend('decision_ms', true);

// The rates of the steps, for example [4, 8, 16]. The festival peak is the first and the smallest.
const firstRate = plan.step_rates[0];
const lastRate = plan.step_rates[plan.step_rates.length - 1];

function steady(rate, seconds, startAfter, work) {
  return {
    executor: 'constant-arrival-rate', exec: work, rate: rate, timeUnit: '1s', duration: `${seconds}s`,
    startTime: `${startAfter}s`, preAllocatedVUs: plan.waiting_callers, maxVUs: plan.waiting_callers,
    gracefulStop: '30s',
  };
}

function changing(from, to, startAfter) {
  return {
    executor: 'ramping-arrival-rate', exec: 'decide', startRate: from, timeUnit: '1s',
    stages: [{ target: to, duration: `${plan.ramp_seconds}s` }], startTime: `${startAfter}s`,
    preAllocatedVUs: plan.waiting_callers, maxVUs: plan.waiting_callers, gracefulStop: '30s',
  };
}

// The parts follow each other. "clock" is the second at which the next one starts.
let clock = 0;
const scenarios = { ramp_up: changing(1, firstRate, clock) };
clock += plan.ramp_seconds;
for (const rate of plan.step_rates) {
  scenarios[`step_${rate}`] = steady(rate, plan.step_seconds, clock, 'decide');
  clock += plan.step_seconds;
}
scenarios.beyond = steady(plan.beyond_rate, plan.beyond_seconds, clock, 'decide');
clock += plan.beyond_seconds;
scenarios.ramp_down = changing(lastRate, firstRate, clock);
clock += plan.ramp_seconds;
scenarios.after = steady(firstRate, plan.step_seconds, clock, 'decide');
clock += plan.step_seconds;
const total = clock;
if (run.feed) {
  scenarios.feed = steady(plan.feed_rate, total, 0, 'pay');
}
if (run.complaints) {
  scenarios.complaints = {
    executor: 'constant-arrival-rate', exec: 'complain', rate: 1, timeUnit: `${plan.seconds_between_complaints}s`,
    duration: `${total}s`, preAllocatedVUs: 4, maxVUs: 4, gracefulStop: '30s',
  };
}

// k6 only reports a number per scenario when a threshold (a pass mark) names it. "count>=0" always passes: the
// judging is done by load_run.py, which has the budget. These lines only make k6 write the numbers down.
const thresholds = {};
for (const name of Object.keys(scenarios)) {
  thresholds[`decision_ms{scenario:${name}}`] = ['max>=0'];
  thresholds[`dropped_iterations{scenario:${name}}`] = ['count>=0'];
  for (const kind of run.answer_kinds) {
    thresholds[`decision_answers{scenario:${name},kind:${kind}}`] = ['count>=0'];
  }
}

export const options = {
  scenarios: scenarios,
  thresholds: thresholds,
  summaryTrendStats: ['count', 'med', 'p(95)', 'p(99)', 'max'],
};

// A random id. Every request needs a new one, so that the API can refuse a copy.
function newId() {
  const bytes = new Uint8Array(crypto.randomBytes(16));
  let text = '';
  for (const byte of bytes) {
    text += byte.toString(16).padStart(2, '0');
  }
  return text;
}

// Sends one signed request. The text that is signed must equal build_canonical_request in api/v1/signing.py.
function signedPost(path, body, what) {
  const text = JSON.stringify(body);
  const seconds = Math.floor(Date.now() / 1000);
  const nonce = newId();
  const canonical = [run.signature_scheme, 'POST', path, '', seconds, nonce, crypto.sha256(text, 'hex')].join('\n');
  return http.post(`${run.api_url}${path}`, text, {
    headers: {
      'Content-Type': 'application/json', 'Idempotency-Key': newId(), 'X-Ashfall-Key': run.api_key,
      'X-Ashfall-Timestamp': `${seconds}`, 'X-Ashfall-Nonce': nonce,
      'X-Ashfall-Signature': crypto.hmac('sha256', run.signing_secret, canonical, 'hex'),
    },
    timeout: `${plan.caller_gives_up_seconds}s`,
    tags: { what: what },
  });
}

function account(number) {
  return `acc_load_${number % plan.accounts}`;
}

// One decision request. Its answer becomes "model", "rules_<reason>" or "lost".
export function decide() {
  const number = exec.scenario.iterationInTest + Math.floor(Math.random() * plan.accounts);
  const response = signedPost('/v1/decisions', {
    payment_id: `${run.run_id}-${newId()}`, sender_account_id: account(number), receiver_bank_id: BANK,
    receiver_vpa: account(number + 1), amount_paise: 1000 + (number % 100000), event_time: new Date().toISOString(),
    channel: 'upi_app', payee_type: 'person',
  }, 'decision');
  let kind = 'lost';
  if (response.status === 200) {
    const answer = response.json();
    kind = answer.decision_path === 'model' ? 'model' : `rules_${answer.fallback_reason}`;
  }
  answers.add(1, { kind: run.answer_kinds.includes(kind) ? kind : 'other' });
  // A request without an answer has no duration worth averaging. It is counted as lost instead.
  if (kind !== 'lost') {
    decisionTime.add(response.timings.duration);
  }
}

// One completed payment: the sender's bank reports the debit and the receiver's bank the credit. Both are bank_0.
function reportPayment(paymentId, sender, receiver, amount) {
  const now = new Date().toISOString();
  const both = {
    payment_id: paymentId, sender_bank_id: BANK, receiver_bank_id: BANK, counterparty_bank_id: BANK,
    amount_paise: amount, event_time: now, status: 'success', payee_type: 'person', channel: 'upi_app',
  };
  signedPost('/v1/transactions', Object.assign({ side: 'debit', account_id: sender, balance_after_paise: 0 }, both),
    'transaction');
  signedPost('/v1/transactions',
    Object.assign({ side: 'credit', account_id: receiver, balance_after_paise: amount }, both), 'transaction');
}

export function pay() {
  const number = exec.scenario.iterationInTest;
  reportPayment(`${run.run_id}-${newId()}`, account(number), account(number * 7 + 3), 1000 + (number % 100000));
}

// A victim pays, notices the fraud and complains. The payment is reported first, because a complaint about an unknown
// payment has nothing to trace.
export function complain() {
  const number = exec.scenario.iterationInTest;
  const paymentId = `${run.run_id}-${newId()}`;
  const victim = `acc_victim_${number}`;
  const mule = account(number * 11 + 5);
  reportPayment(paymentId, victim, mule, 500000);
  signedPost('/v1/complaints', {
    complaint_id: `${run.run_id}-c-${newId()}`, complainant_account: victim, reported_account: mule,
    reported_bank_id: BANK, payment_ids: [paymentId], claimed_type: 'investment_scam',
    received_at: new Date().toISOString(),
  }, 'complaint');
}

// Called once at the end. Writes every number into a file for load_run.py.
export function handleSummary(data) {
  return { [__ENV.LOAD_SUMMARY]: JSON.stringify(data) };
}
