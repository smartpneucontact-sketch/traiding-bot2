# Operations log — dated, append-only

Live-behavior changes, incidents, and alignment fixes for the running
paper slots. This file is NOT a protocol amendment (PROTOCOL.md's
amendment rule governs the protocols themselves); it is the operational
disclosure record the periodic checkpoints cite. Newest entries at the
bottom. Entries are never edited after the fact — corrections are new
entries.

---

## 2026-08-30 — Gate-cadence alignment fix (whipsaw fix), retroactive log

**Prior entries (recorded retroactively today for completeness):**
- 2026-07-15: tier-scale base fix — live tiers sold `f × equity` where the
  validated rule (stop_grid TIER_F) sells to `f × day-start book`; fixed
  with day-anchored semantics. (Incident: ~$98k sold where ~$60k was
  validated.)
- 2026-07-20: protocol sha binding repaired — Dockerfile never COPYied the
  protocol files; per-slot binding shipped the same day with git-provable
  shas.
- 2026-07-25: exec_* slot-config passthrough fix — exec_style /
  exec_limit_buffer_bps in slot JSON were silently ignored by the config
  loader; caught before the marketable-limit flip would have no-op'd.
- 2026-08-29: Aug 18-28 silent outage closed — MIN_STOCKS_REQUIRED=500 sat
  at the normal post-filter universe count (497-499); every August
  rebalance aborted for 9 days with no operator-visible alarm. Fixed:
  threshold 400 (env-overridable), consecutive-abort counter, /ready 503
  alarm at >=2.

**Today's change — daily gate re-evaluation (core/gate_update.py):**
The validated backtests apply the drawdown gates DAILY
(validation/book_gate.py prices `base_daily * g_t`); the live bot sampled
the gate only inside compute_weights() at each 21-day rebalance. Between
rebalances the tier scanner could CUT exposure but nothing could RAISE it.
Consequence, measured from live state today: the primary carried
multiplier 0.3372 baked in on 2026-07-20 (book_dd −23.9% that day) and
Candidate X 0.4653 (2026-07-21) through six weeks that included a full
recovery — the validated gate would have re-levered within days. This is
an alignment TO the validated construction (same class as the 07-15 tier
fix), not a strategy change:

- Daily pass on non-rebalance pipeline runs: recompute the identical gate
  stack (same functions/config fields, keyed to the HELD book per
  book_gate.py semantics) and pro-rata scale the book toward the new
  multiplier when it moved >= GATE_UPDATE_BAND (default 0.10), both
  directions. Market orders, tier-layer convention; sells get the full
  instrumentation pass.
- State: `applied_exposure_multiplier` (scanner-owned) written by the
  rebalance path, the daily pass, and the tier scaler (multiplied by the
  fraction kept on tier cuts).
- Ungated configs (process slot) are structurally unaffected; the pass
  no-ops for them. Data-guard-thin days skip the pass without trading.
- Env: GATE_DAILY_UPDATE=0 disables; GATE_UPDATE_BAND tunes the band.

Also shipped in this pass:
- Universe churn monitor (core/universe_monitor.py): daily usable-bars
  count + name churn on the volume, early warning below 450 (above the
  400 hard guard), surfaced in /api/status.
- Spec-manifest invariant checker (core/invariants.py +
  spec_manifest.json): running slot configs, protocol sha bindings, tier
  fractions, and guard thresholds are compared against the committed spec
  at every pipeline start; violations log CRITICAL, persist to the
  volume, show in /api/status, and turn /ready 503. Never halts trading.
- Program calendar (program_calendar.json): checkpoint/verdict/decision
  deadlines surfaced on the dashboard; overdue decisions render red.
- Dashboard: Program Health + Program Calendar tiles; per-slot gate
  posture in /api/status; /api/invariants endpoint.

Disclosure: the daily gate pass changes live behavior of running
forward tests toward their validated reference. It will be disclosed in
the 3-month checkpoint documents alongside the Aug 18-28 outage.

## 2026-08-31 — Adversarial audit of the 08-30 pass: 1 critical + 10 majors fixed

An 81-agent adversarial audit (8 review lenses, 2-refuter verification per
finding, completeness critic) of Saturday's Tier A-D code confirmed 43
findings (many duplicates across lenses). Unique defects fixed today,
BEFORE the first live daily gate pass (Tue 09:35):

1. CRITICAL — daily gate pass dead on arrival: get_positions() returns
   {symbol: {...}} with no 'symbol' key in the values; the pass raised
   KeyError on every real book, swallowed it, and returned without
   trading — the whipsaw fix was inert. Masked by test mocks that
   injected the key. Fixed (symbol injected from dict key; mocks now
   mirror the real shape); dot-form Alpaca symbols (BRK.B) also mapped
   back to the universe's dash-form for the book-DD lookup.
2. Tier anchor inflated after a buying-power-capped re-lever (stale
   pre-cap delta) — could disable the soft stop for the day. Anchors and
   multiplier commits now derive from SUBMITTED notional only; zero
   placed orders commit nothing.
3. Lost-update race: the pass could overwrite a concurrent tier cut's
   multiplier write. Final write is now compositional (fresh disk value ×
   achieved factor) with a pre-trade abort on stop-trip/state-change.
4. Tier cuts are now STICKY until the next rebalance
   (tier_floor_multiplier; stop_grid semantics) — a recovered gate no
   longer re-buys a tier stop's risk reduction.
5. Applied multiplier now records the REALIZED rebalance scaling
   (gross_final/gross_pre_gate, includes the gross cap + dust filter) and
   the daily pass re-applies the cap via gate_ref — effective leverage
   can no longer exceed design when the cap binds.
6. Raw gate ~0 now liquidates fully and clears last_rebalance (validated
   g=0 + re-entry through the normal rebalance the day the gate
   re-opens); the history bootstrap (which ignored interim tier cuts) is
   removed.
7. Gate/tier/cutloss rows are excluded from the protocol-facing slippage
   calibration (K2 reads rebalance execution only).
8. Invariants: fts-without-bound-sha now FAILS (the July half-bound
   state was silently skipped); per-slot gate enablement checked against
   the bundle; checker errors are 'degraded' (no more transient 503s);
   protocol binding computes the sha before setting the clock.
9. Universe monitor: same-day re-runs no longer clobber the day's churn
   baseline; corrupt-file recovery; atomic writes (also state files and
   invariants status — torn-read fix for out-of-process readers).
10. data_guard_aborts writes are locked+targeted (no more clobbering
    scanner state); universe snapshots skipped on partial downloads.
11. Calendar: ET clock (was UTC), overdue covers ALL unresolved past
    events (was decisions only); invariant warnings visible on the tile
    and in /ready's 200 payload.

Tests: 249 passing (40 in tests/test_improvements_ad.py, rewritten with
production-shape mocks). Refuted by verification: 3 findings. Remaining
accepted-risk notes live in the audit result (task w6aw0s0mk).

## 2026-09-26 — September review: gate pass verified live; one glitch class closed

First month of the daily gate cadence (live since 2026-09-01, audit-fixed
build). Verified from the container's gate_update_history (19 sessions):
- Primary: 3 scaling events — re-lever 2026-09-10 (0.792→0.899), de-lever
  2026-09-15 (0.899→0.781), re-lever 2026-09-18 (0.781→0.916); 16 holds
  within the 0.10 band. Book drawdown healed −15.1% → −9.8%; gate target
  reached 1.0 on 2026-09-22.
- Candidate X: 1 re-lever (2026-09-10, 0.809→0.911); target 1.0 from
  2026-09-22, held within band since.
- Process: correctly skipped every day (ungated).
- No tier stops, no portfolio stops, no freeze, no data-guard aborts;
  universe stable at 499 names (one-day dip to 498 on 09-10); invariants
  31/31 PASS every run.
Performance 2026-08-31 → 2026-09-25 (Alpaca equity): primary +13.09%
(maxDD −6.5%), Candidate X +11.14% (−5.6%), process +11.43% (−4.7%);
SPY +0.81%. Since forward-test start: primary +13.9% vs SPY +4.2%,
Candidate X +10.6% vs +3.3%, process +9.4% vs +4.6% (all within their
1-sigma tracking bands).

FINDING + FIX — gate silently opened on a data glitch: on 2026-09-23 the
gate trace shows book_dd=null with target=1.0. Cause: a trailing all-NaN
price row (pre-open partial bar) made _book_drawdown return None, and the
combination rule treated a missing book gate as spy-only = 1.0. Harmless
that day (applied 0.916, within band), but with a deeply gated book it
would have re-levered to 1.0 on bad data. Fixed in core/gate_update.py:
trailing all-NaN rows are dropped before the drawdown read (daily-pass
only; compute_weights untouched), and an uncomputable book drawdown now
SKIPS the pass instead of defaulting to open. Two regression tests.

Also: Candidate X tracking view was blind ("bundle has no
geo_monthly_return reference") since 2026-07-21 — a display bug, fixed by
deriving geo from mean and sigma (labeled expected_geo_derived=true) in
core/tracking.py. Freeze-ablation report #2 written 5 days late (clean
null; research repo). The session-scoped daily /ready probe expired
2026-09-07 (7-day cron cap) — an external uptime monitor is still the
durable answer.

## 2026-10-15 — Oct 7-15 drawdown review: why no stop fired, and four fixes

Drawdown: primary −11.1% close-to-close / −17.7% intraday from the Oct 6
close peak to the Oct 15 09:55 ET low; Candidate X ≈ −16%; process −19.4%
intraday. SPY −1%, IWM −3.5% — a mid-cap momentum crash, not plumbing.

Why the tiers did not fire (verified by 3 adversarial reviewers against
code, state and Alpaca 5-min history): the tier stop measures ONE session
vs the previous close (anchor = last_equity) with Tier 1 at −8.0%
(−4.0 × 2.0 leverage), as the validated stop grid prescribes. Worst
sessions vs anchor: Oct 14 −5.85/−5.87/−6.58%, Oct 15 (09:55 low)
−6.95/−6.87/−7.85% (primary/X/process). The process slot had NO scanner
at all. The book-DD gate reached −12.95% at 09:35 on Oct 15; with
gross_pre_gate 1.167 under the 1.0 cap it cannot cut until −14.6% (same
in the validated construction), and the live absolute 0.10 band would
have waited until −16.4%. Proof nothing fired: applied/tier_floor
unchanged, empty October journal, stale trip flag.

Findings beyond the question:
1. Rebalance pre-flight compared the ENTIRE target book to buying_power,
   so the Sep 29 rebalance from a full book auto-scaled to ~0.75 of
   design: both gated slots have run ~1.6x (primary 0.671 of design,
   X 0.694) since Sep 29, while the gate state recorded 0.857 — the
   daily pass would have mis-scaled every trade. (Cushioned this week;
   at 2x the primary would have printed −7.9% on Oct 15.)
2. Process slot enable_cutloss=false since its 2026-07-21 activation,
   contradicting its template and protocol_process.json; manifest did not
   pin it, so invariants could not see it.
3. No scanner heartbeat / session-minimum drawdown anywhere.
4. Gate band absolute (12-33% slack deep in a drawdown); book_dd keyed to
   drifted MV weights (validated: decision-date target weights).

Fixes shipped (tests 264 passing, adversarially reviewed before deploy):
- core/orders.py: pre-flight sizes on INCREMENTAL buys (new + up-sizes);
  only the buy side is ever scaled; exits/trims execute in full.
- core/gate_update.py: rebalance records the REALIZED multiplier and a
  sticky tier floor when the broker funds <97% of design; one-time
  reconciliation of pre-fix bookkeeping from the last rebalance record
  (expected 2026-10-16 09:35: primary applied 0.857→~0.671 floor ~0.783,
  X →~0.694 floor ~0.810, both HOLD, no trades); relative symmetric band
  3.5% of applied (was absolute 0.10); today-row guard; book_dd keyed to
  the last rebalance's target weights.
- core/risk.py: heartbeat every tick, session minimum DD persisted,
  NEAR-MISS warning within 2pp of Tier 1, one anchor INFO line per
  session. dashboard: /ready 503 on a stale heartbeat in market hours;
  /api/status cutloss block; tile shows today's min DD.
- core/config.py: CUTLOSS_CALIBRATION_VERSION 2026-10-riskfix-v2 enables
  the process slot's tiers via the standard volume-config migration;
  spec_manifest pins cutloss for all three slots.

Decision recorded: design leverage (2x) returns at the next scheduled
rebalance (~2026-10-28) through the fixed pre-flight — NOT via a daily
re-lever into the drawdown (the shortfall is treated as a sticky floor,
like a tier cut). The validated path would be at 2x now; this is a
deliberate, disclosed, conservative deviation for ~9 sessions. What no
layer covers, by validated design: a multi-day drawdown from peak. The
research's P=−8 choice accepted a −14.5% worst day and −49.6% MaxDD;
whether that profile is the one the owner wants is the open question for
the 3-month checkpoints (Oct 20/21/27).

Review round 2 (adversarial, 10 agents, 7 confirmed / 0 refuted) before
deploy: the one-time reconciliation now COMPOSES onto the current applied
multiplier (overwriting it would have dropped a same-cycle tier cut from
applied but kept it in the floor and sold the cut twice); the sticky floor
is set only on broker FUNDING evidence (auto-scale fired, rejections,
unfilled, fill rate <97%) — untraded drift inside the 10% hold rule moves
applied, never the floor; scaled up-sizes keep their reserved budget;
heartbeat also on the Tier-3 trip-flag path; /ready grace covers the
session open; migration wording cites the slot template only (the process
protocol has no tier clause — tiers are an operational-safety decision,
PK1 stays pre-registered without them). From the live Sep 29 record
(achieved $140,970 on equity $88,248, auto-scale fired) the primary's
reconciliation lands at applied ≈ 0.685, floor ≈ 0.80. Tests: 270.

## 2026-10-15 (later) — Opening-auction execution built, shipped DARK

Owner asked for the "best setup" and to implement it. Decisions:
- The three live tests stay at their pre-registered 2x (a leverage change
  mid-test would flag MODIFIED_AFTER_START). The evidence-based setup for
  real money / the next cycle is 1.75x with the full validated stack
  (LEV1 table: each leverage step buys less return and more drawdown;
  Calmar falls monotonically from 0.91 at 1x to 0.80 at 2x).
- Opening-auction execution is the largest free gain (~0.4 pp/mo of drift
  the backtest never paid: 2026-09-29 vs-open cost +72/+119/+9 bp/side).

Built: exec_style="auction" (core/orders.py submit_auction_orders /
finalize_auction_orders; core/runner.py stage="auction"; dashboard cron
"auction_pipeline" 09:06 ET; core/market.is_auction_window 09:00-09:27).
Stage 1 submits the rebalance as whole-share limit-on-open orders at
prev_close ± 100 bp and records them as pending; the normal 09:35 run
journals the fills with slippage vs the official open (exec_style
"auction_loo"), cancels leftovers, and completes shortfalls at
marketable-limit. No slot is on "auction" yet — ships dark; measurement
pre-registered in the research repo (results/v7/execution/
AUCTION1_PREREG.md, sha 56cf9965…) on combo_v2_process for its next three
rebalances with a frozen adopt/revert rule. Enablement follows as a
versioned config migration once the dark deploy is verified. 278 tests.
Honest answer recorded for the owner: lower leverage and auction fills
shrink weeks like Oct 7-15 (≈ −12% at 1.75x vs −17% at 2x) — they do not
prevent momentum crashes; no validated layer does.

Auction build — adversarial review rounds (2026-10-15): round 1 confirmed 25
findings (stale pre-open snapshot anchor -> now yesterday's official close
from the bot's own panel; completion leg fell to plain market -> now
marketable-limit tagged auction_completion; split run_ids -> one per
rebalance day; fills orphaned by early returns -> finalize runs first and
for any date after 09:31 ET; sells now market-on-open; the 09:35 run
completes the STORED 09:06 plan; main run waits for a running stage; stage
bookkeeping separated from the main run's). Round 2 confirmed 16 more
(plan-based fill rate so re-bought residues never double-count — the naive
rate would have fired a false K3a; a skipped stage-1 day never inherits an
earlier day's plan; no completion while auction orders are live;
data-guard reset main-only; unreadable orders stay pending; atomic run
guard; skip flag cleared on success; auction-stage errors visible in
/ready). 283 tests. Still DARK: no slot on exec_style="auction".

Review round 3 (adversarial, 10 confirmed + 4 nits, 2 refuted), fixed before
enablement: one unreadable order no longer defers the whole completion
(three polled reads with backoff; after 09:31 ET the completion runs
regardless — every opg order is terminal by then and the completion is
delta-based against live positions; unreadable leftovers stay pending for
journaling retries only); per-order isolation in finalize (one malformed
payload never drops the rest, and an exception keeps the pending list for
the next attempt); earlier sessions' unread remainders travel as `orphans`
and are drained by every later finalize; a completed plan is stamped
`completed_at` so a forced same-day re-run re-plans on fresh signals and
never re-merges the auction leg; the data guard and the empty-target abort
are bypassed when today's stored plan exists (the completion needs no
fresh universe); the auction fill rate is measured at the anchor price
(shares executed × previous close) so a gap-down morning never reads as an
unfilled residue; a late finalize carries no reference open (excluded from
the vs-open cost); the 09:35 main run waits for a running stage until
15:30 ET instead of 900 s; /ready demotes a stage error to a warning once
a main run has succeeded and flags a deferred completion; completion rows
are tagged `auction_completion` only when a stored plan is being completed
(a rebalance of an auction slot with no plan is an ordinary
marketable-limit row); the auction stage skips the whole yfinance data
phase on the 20 of 21 sessions when no auction slot is due. 290 tests.
Still DARK — enablement (migration + manifest pin) follows once this
deploy is verified. The AUCTION1 pre-registration received a dated
appended amendment (sells market-on-open, anchor-priced fill rate,
holiday-corrected measurement days 2026-10-28 / 11-27 / 12-28).

## 2026-10-15 (evening) — Opening-auction execution ENABLED on combo_v2_process (AUCTION1)

Dark build with the round-3 fixes verified live first (deploy 7df7b2fd,
commit 831739b; the first build attempt 17d37d63 failed on Railway's
builder disk — "no space left on device" — and was rebuilt from source):
all three slots still on marketable_limit, invariants 34/34, state intact.

Enablement = versioned config migration `2026-10-auction-v1`
(core/config.py `_migrate_exec_style`): the ENABLED combo_v2_process slot
moves to exec_style "auction" with exec_auction_buffer_bps 100 (its
completion leg keeps exec_limit_buffer_bps 10); disabled slots and the
primary / Candidate X slots are untouched; one-shot — a later REVERT per
the frozen rule is never re-applied. spec_manifest.json pins exec_style
"auction" + exec_auction_buffer_bps 100.0 on the process slot (35 checks;
a silent flip back turns /ready red). program_calendar.json carries Oct 16
(first stage fire, expected no-op), Oct 28 / Nov 27 / Dec 28 (AUCTION1
days 1-3) and Dec 29 (decision report due).

What changes live from tomorrow: the 09:06 ET auction stage fires every
weekday; on the 20 of 21 sessions when no auction slot is due it stamps
auction_last_run and skips the data phase. On Oct 28 (the process slot's
next rebalance under the weekday-count cadence from Sep 29) it submits
whole-share opg orders — market-on-open sells, limit-on-open buys at the
previous official close +100 bp — before 09:27 ET and stores the plan;
the 09:35 run finalizes the fills (journal rows exec_style "auction_loo",
slippage vs the official open), completes residues at marketable-limit
under the same run_id, and merges both legs into the reconciliation
(plan-based fill rate). The primary and Candidate X stay on
marketable-limit as same-day controls. Operational execution change of
the 2026-07-25 class, not a protocol amendment: protocol_process.json is
untouched and its bound sha unchanged. Measurement and adopt/revert rule
frozen in the research repo (results/v7/execution/AUCTION1_PREREG.md,
amended 2026-10-15 before any auction order; sha b1d91cbe…). Verification
prompts scheduled for Oct 16 09:53 ET (first stage fire) and Oct 28 09:52
ET (day 1/3). 292 tests.

## 2026-10-15 (night) — Auction execution: review round 4 (19 agents, 32 confirmed / 3 refuted) fixed

Live impact before Oct 28: none beyond the 09:06 stage no longer creating
a log file on no-op mornings. Fixed, all with regression tests (322 total):
- MAJOR (critic): a shared data-phase failure at 09:35 on an auction day
  skipped the completion and would have submitted a SECOND auction plan
  the next morning. Now the main run finishes TODAY's stored plan with no
  panel at all (plan short-circuits the data/macro guards and the whole
  prediction block; run_pipeline's data-phase exits run plan-bearing
  slots on the stored plan), and a failed completion flags /ready.
- finalize: a cancel whose final read fails keeps the entry pending (a
  partial fill may exist); HTTP 404 is terminal ("not_found", typed
  AlpacaHTTPError); journal-append failure keeps the entry pending and
  counts nothing; rows already journaled (restart between appends and the
  state save) are counted, never re-appended; per-order isolation now
  really exercised (a malformed fill price keeps the entry pending and
  OUT of the submitted notional); no sleep after the last retry; 90 s
  wall-clock budget; orphans retried for 7 days then dropped loudly; a
  retry pass ACCUMULATES into the day's summary (used to replace it).
- reference open: today's official open from the bot's own panel when
  its last bar is dated today, else the IEX snapshot bar only when dated
  today (stale pre-open bars rejected), none for earlier sessions; the
  source mix is recorded per day. Rows carry qty_submitted and the
  anchor-priced submitted notional, so a share-based fill rate can be
  rebuilt from rows after a partial fill.
- submission: deterministic client_order_id per (day, symbol, run) and
  recovery by GET v2/orders:by_client_order_id when a POST's response is
  lost; names whose last bar is not the prior session's close are left to
  the completion ("stale_close"); a stale panel skips the stage.
- runner: a live stored plan is always "due" (a forced stage on a non-due
  day no longer strands the plan); the stage never drains orphans before
  the 09:27 cutoff (the main run does); the completion's regime exposure
  / diagnostics describe the executed 09:06 plan; the data-guard abort
  counter resets only when the panel really passed; the auction path is
  keyed on the New York session date (an evening manual run no longer
  mislabels same-session fills as late); per-slot failures now raise at
  the end of run_pipeline so the dashboard and /ready see them.
- dashboard: a single-slot manual run no longer clears the dropped-cron
  alarm; an auction stage that yielded to a manual/dry run leaves a
  "skipped" trace (a /ready problem when a slot was due); manual non-dry
  runs are refused inside 09:00-09:27 ET when an auction slot is due and
  not yet submitted; /ready's "today" alarms use the ET session date.
- tests: a session conftest forces DATA_DIR to a temp dir (one test used
  to run the real exec-style migration and could overwrite a live config);
  mocks now mirror the client (rejected POST raises; poll never raises).
Calendar label for Dec 28 corrected (21st weekday after Nov 27; no
holiday skip involved).

## 2026-10-16 (early) — Auction execution: review round 5 (19 agents, 27 confirmed / 8 refuted + 4 gaps) fixed

Two findings mattered beyond the auction path:
- The rebalance result never carried the account equity, so the realized
  shortfall / sticky funding-floor logic shipped on 2026-10-15 was DEAD
  in production (_shortfall_from_result returned nothing) — and the
  one-time reconciliation the gated slots were about to run at the next
  daily pass would have been a no-op. rebalance_portfolio now writes
  portfolio_value into its result. (The Sep 29 history entries still lack
  it; the reconciliation falls back to the book's achieved_leverage if
  the Oct 16 gate pass shows it did not apply — verify.)
- A container restart straddling 09:35 ET silently lost the day's main
  run (the in-memory job store computes the next fire from boot; misfire
  grace never applied). Boot-time catch-up now re-fires a missed main
  run (09:35-15:45 ET, any slot without a main run today or with an open
  auction plan) and a missed auction stage (09:06-09:19 ET, a due slot
  with no stage record); /ready flags a plan not completed by 10:00 ET.

Auction path: the stage writes a provisional 'submitting' record before
the first POST and persists every accepted order as it is submitted; a
run that died mid-loop is never resubmitted and the 09:35 run adopts
whatever the venue holds under today's client_order_id prefix; LOO buys
are sized at the limit price so reserved buying power never exceeds the
allocation; dot-form exits (BRK.B) match the stale-close and panel-open
lookups; after a cancel only a TERMINAL state is journaled (anything
else stays pending with cancel_sent); the vw cost is merged across
finalize passes by the dollars it was measured over; the journal never
glues a row onto a truncated line and the dedupe scan recovers ids from
one; an unmeasured auction leg sets the merged fill rate to NA (the
protocol's K3a must not read the completion's ~100%), and a later first
measurement repairs the completed run's history entry; the deferred-
completion branch wins over 'market closed' for a pre-open manual run;
dry runs never drive the data-guard outage counter; today's official
opens for the auction rows are fetched for the pending names (the 09:35
panel ends at the prior session); pre-check decisions are replayed into
the run's log file; per-slot failures raise a typed SlotFailures and the
dashboard marks only the failed slot. Dashboard: the auction stage waits
for a concurrent manual/dry run until its 09:20 start cutoff instead of
yielding; due-ness is recorded at skip time; only a full-slot main run
can "recover" an errored/skipped stage; manual runs — dry included — are
refused in the 09:00-09:27 window while an auction slot is due and the
stage has not run; the stale-name count reports target names only.
Tests: 346 (session conftest makes the suite runnable under bare pytest
and cleans its temp dir).

## 2026-10-16 (pre-open) — Auction execution: review round 6 (19 agents, 36 confirmed / 2 refuted + 5 gaps) fixed

Two majors were in my own round-5 catch-up logic:
- The boot catch-up would have RE-RUN a rebalance that a redeploy/OOM
  interrupted mid-submission while the dead run's DAY limit orders were
  still resting at the venue (second buy on top of a resting buy). Every
  non-auction rebalance now sweeps and cancels resting non-opg orders and
  waits for them to settle BEFORE sizing deltas (core/orders.py
  cancel_open_orders), which also covers manual re-runs.
- A same-day dry run stamped last_run, so a restart straddling 09:35 after
  a morning dry run would still have lost the day: dry runs now stamp
  last_dry_run only; the catch-up keys on live runs.
Also: catch-up one-shots carry a real misfire grace (900 s / 300 s) and a
missed/failed catch-up is a /ready problem; a boot after 09:19 on a due
day records the lost auction stage (auction_skipped_due) instead of
silently rebalancing via marketable-limit; the catch-up never collides with
a cron about to fire; NYSE early closes (13:00) are modelled
(core/market.py EARLY_CLOSE_DATES / session_close) and bound the catch-up
window and the main run's wait cutoff; a dead 'submitting' record is
preserved (never overwritten by a repeat stage) and the stage resubmits
only when the venue is provably empty; the 09:35 run reconciles EVERY
submitted/submitting record with the venue once (lost-response orders
whose by-id lookup also failed are adopted), a failed listing keeps the
record open for retry, adopted records get a synthesized run_id (so the
completion closes the plan and merges the leg), recovered orders get their
anchor from the panel/snapshot; the merge reads NA when nothing anchor-
priced was measured and keeps the completion leg's own rate across a
repair; the repair works the next day; recovered buys use the slot's
buffer; a cancel is counted only when it took effect; the equity used by
the shortfall derivation is read at the same moment as the achieved book
(portfolio_value_after); the one-time gate reconciliation retries up to 3
passes instead of stamping None forever; yfinance single-ticker frames
and dot-form symbols are handled; a SlotFailures run whose failed slot is
the auction slot never reads as a full run. Tests: 370; two tests that
depended on the wall clock (one hung the suite before 09:20 ET) are
pinned.

## 2026-10-16 (05:00 ET) — Auction execution: review round 7 (18 of 19 agents, 21 confirmed / 0 refuted) fixed; one earlier claim corrected

CORRECTION to the 2026-10-16 round-5 entry: the rebalance result DID carry
the account equity all along — core/alpaca.get_account() writes
portfolio_value / cash / buying_power into report.data["rebalance"], which
IS the result dict. The round-5 finding ("shortfall / sticky-floor logic
dead in production") came from mocks that replaced get_account without
that side effect; the live Sep 29 records carry portfolio_value (primary
$88,248.34, Candidate X $110,851.23). The round-5 line and the
achieved-leverage fallback are harmless and kept. Today's reconciliation
is expected to land at applied 0.685 / floor 0.799 (primary) and 0.712 /
0.831 (Candidate X), bookkeeping only.

Round-7 fixes (one cross-cutting critic agent did not run — spend limit):
- Pre-existing, on today's branch: a gate pass that writes
  last_rebalance=None (book gated ~flat / full de-lever re-entry request)
  was overwritten by the runner's merged save with the stale value; the
  not-due branch now adopts the disk value after the gate pass.
- Live since the round-6 deploy: the boot catch-up listener recorded EVERY
  scheduler job (the 60 s scanner grew bot_status each minute, and a
  single scanner misfire would have turned /ready red until restart). It
  now records only the catch-up one-shots and is registered only when one
  was scheduled.
- The resting-order sweep now ABORTS the rebalance (slot stays due, /ready
  flags it) when a resting limit order will not cancel or an in-flight
  market order (the scanner's) does not settle within 20 s, instead of
  sizing on top of a live order; a failed settle listing is retried; a
  cancel is counted only on a confirmed terminal state; a failed initial
  listing (3 tries) proceeds as before the sweep existed.
- The post-trade equity read no longer overwrites the result's pre-trade
  cash / buying power.
- _after_open_et uses the session close (13:00 on early closes): opg
  orders are terminal after a half-day close.
- The auction stage checks the submission window before touching the
  venue, and a dead 'submitting' record is never overwritten by a skip.
- Venue reconciliation keys "known" orders on every id the record ever
  held (persistent order_ids + journal rows), so a retry after a failed
  listing never re-adopts already-finalized orders; only a changed record
  is re-counted.
- Recovered anchors use the snapshot's previous close only when the
  snapshot's daily bar is the record's own session.
- The auction merge is idempotent (completion-only flow snapshotted once,
  merged flow rebuilt in place) and re-runs on every measuring pass after
  the completion, so a late or venue-adopted order reaches the completed
  run's reconciliation exactly once.
- A forced re-run after a completed plan is marked
  auction_rerun_after_completion, not auction_stage_missed; a missed stage
  carries the stage's own outcome.
- Lost-stage detection at boot now covers the whole window in which a
  non-auction rebalance of the due slot will still happen (it stopped at
  09:50).
Tests: 388.

## 2026-10-16 (05:45 ET) — Compact review round 8 (7 agents, 8 confirmed / 2 refuted) fixed

The walk-through of today's runs (09:06 stage with no slot due; 09:35 gate
passes with the one-time reconciliation; process slot not due) found
nothing that affects today. No slot is due before 2026-10-28, so the
resting-order sweep does not run today.
- MAJOR (my round-7 design): one unsettled order (e.g. the scanner's market
  sell on a halted name) aborted the WHOLE book with no same-day retry; on
  an auction day it would have left the book half-rebalanced. The guard is
  now per-symbol: names with a live order at the venue are left untouched
  this run and the rest of the book is rebalanced (rebalance_blocked_symbols
  -> /ready warning). Only when every planned order is blocked is the run
  aborted (slot stays due, /ready problem). Any non-limit open order type
  (market, stop, trailing_stop, unknown) is waited on and blocks its name;
  the bot never cancels a non-limit order.
- An aborted completion no longer receives the auction merge (it would have
  entered history as a funded rebalance with an auction-only fill rate);
  the protocol scorer, /api/reconciliation and the gate's last-funded
  reader skip aborted and deferred entries; auction_run_id is stamped on
  history only for a completion that ran.
- A dead 'submitting' record keeps a running submitted notional (persist
  callback) and its outcome is decided from every order it ever held, so a
  retry after a failed listing no longer turns an executed morning into
  'nothing submitted / $0'.
- A dead record is replaced by the stage's own outcome when the venue was
  proven clear (replaced_dead_record), instead of masquerading as "died
  before submitting".
- The lost-measurement-day alarm is persisted (auction_stage_missed_date)
  so it survives a container restart; a failed venue reconciliation today
  is a /ready warning.
Tests: 398.

## 2026-10-16 (06:15 ET) — Compact review round 9 (7 agents, 9 confirmed / 1 refuted; regression critic: none) fixed

- Names with a live order at the venue now come out of the plan BEFORE the
  buying-power pre-flight (a blocked buy's reservation is already out of
  buying power; counting it again auto-scaled the other buys and set a
  false sticky funding floor on gated slots). A held blocked name is pinned
  at its market value in the book target; an unheld one is dropped.
- An auction completion whose whole residue is blocked still completes the
  plan (the auction leg already traded the book); only an ordinary
  rebalance with every name blocked aborts.
- A cancel that fails transiently is re-sent inside the 20 s settle loop
  (at most 3 tries).
- A missed-stage rebalance (re-planned at marketable-limit) spends today's
  stage record, so a venue order adopted later can never resurrect the
  morning plan and trade the book back to it; a same-day completion never
  clears today's missed-stage alarm.
- The blocked-names warning stays on /ready until a later rebalance trades
  without any (it used to expire at midnight and never clear on a clean
  re-run). Accepted limitation: blocked names are NOT retried automatically
  — the operator re-runs the slot once the order settles, otherwise the
  next scheduled rebalance corrects them; this needs a live order on a
  planned name at 09:35 on a rebalance day (rare).
Tests: 404.

## 2026-10-16 (06:20 ET) — Narrow verification round 10 (4 agents, 3 confirmed / 2 refuted; regression critic: none) fixed

- A dead 'submitting' record not yet reconciled with the venue now counts as
  live auction orders until 09:31 ET, so a main run in the 09:30 minute can
  never size a marketable-limit rebalance on top of hidden opg orders
  (needs a crash in the sub-second window between an accepted POST and its
  persist callback, plus a manual run in that minute).
- A live order on a name outside the plan is reported and keeps the
  /ready warning up (it was silent and cleared the earlier warning).
- The live-orders warning never advises the dashboard's forced re-run while
  a stop, re-entry cool-down or freeze holds the book flat (a forced run
  overrides the cool-down).
The regression critic confirmed the normal path (no open orders at the
venue) trades exactly as before the round-9 changes. Review loop closed for
now: rounds 9-10 produced no unrefuted defect that can occur without a
compound failure. Tests: 407.

## 2026-12-30 (pre-open) — AUCTION1 REVERT applied; stop-loss baseline corrected (frozen TECH); one scaling per tier crossing

Three changes, one deploy, before the 2026-12-30 open. No protocol is
amended. Evidence for every number below: research repo
results/v7/execution/AUCTION1_REPORT.md + auction1_evidence/, and the
read-only probes of 2026-12-29/30 (account, position and order payloads
of all three paper accounts; scanner logs since 2026-10-28).

**1. AUCTION1 closed: REVERT (config migration 2026-12-auction-revert-v1).**
The frozen rule reverts the auction slot when the auction fill rate is
below 70% on two of three measurement days. Measured: 1.3% (Oct 28), 1.3%
(Nov 27), 10.6% (Dec 28) of the planned notional. Alpaca's paper venue
accepts opening-auction (opg) orders and lets them expire: it does not
simulate the auction, so this measurement can never succeed on paper. The
09:35 completion traded the remainder at marketable-limit on each day, so
no rebalance was lost. `combo_v2_process` goes back to
exec_style="marketable_limit" (buffer 10 bp, unchanged); spec_manifest
pins it; no slot uses "auction"; the 09:06 ET stage stays scheduled and
does nothing. The auction code stays in the tree, dark.

**2. The session baseline of the stop-loss was wrong for 17 sessions
(2026-12-04 → 2026-12-29).** TECH was taken out by a cash merger at $73
(effective 2026-12-02). Paper never booked it: the position sits in all
three accounts at $72.99 with the asset inactive (orders are refused,
HTTP 422). From the 2026-12-03 close Alpaca's `last_equity` and its daily
equity history LEAVE THAT POSITION OUT, while the live `equity` still
counts it ($8,774 primary / $11,915 X / $19,292 process). The scanner
measures the session drawdown as equity / last_equity − 1, so every
session started about +12-15% / +14-17% / +22-30% "up" and Tier 1 (−8%)
needed a true one-day loss of about −20% / −21% / −28%. No tier level was
truly crossed in the window: the worst session was 2026-12-10, true low
−5.4% / −5.3% / −7.0% (primary / X / process; Alpaca 5-minute equity
against the corrected previous close; lows at the close) — a near miss on
the process slot that the scanner could not see. Checked intraday: Dec 4,
7, 8, 10, 11, 22, 23; every other session closed better than −2.4%. So no
stop was missed, but for 17 sessions the tiers protected nothing, and
/ready stayed green throughout.

Fix (core/risk.py `_resolve_session_anchor`): at the session's first
tick the scanner compares the broker's own numbers,
`gap = (equity − last_equity) − Σ unrealized_intraday_pl`. A material
gap (> max(0.5% of last_equity, $50)) is accepted ONLY when it is
explained, within 25%, by held positions whose price has not moved and
whose asset the broker itself reports as not tradable (asset endpoint),
or by such positions having disappeared since the last session (the
corporate action finally booked). The baseline is then last_equity + that
value — never more than the gap the two books show (+ tolerance). What
the frozen value does not account for is kept as `residual`. A gap that
is more than 25% away from everything verified adds NOTHING and is
flagged whole. A check that is not settled (an asset lookup failed, the
lookup budget of 8 a tick ran out, or nothing explains the gap — the two
broker reads are a moment apart) is repeated on the next ticks, five
looks at most, each asking only about names not yet confirmed tradable.
Across those looks a name the broker confirmed as not tradable stays
confirmed without being asked again, the correction never shrinks (unless
the broker now says a name it had not answered for does trade), a look
that errors leaves the earlier one standing, and a name is taken out of
the day-start book once. The looks stop as soon as the account's holdings
change (an order filled): from then on `equity` carries realized intraday
P&L that the positions no longer show, so the two books cannot be
compared any more that day, and the record is closed as it stands. One
exception: when the earlier looks verified nothing only because the
broker could not be asked (asset lookups failed) and `last_equity` is
still the number those looks saw, ONE more look is taken across the
trade, measured against the gap the first look saw before the trade; it
is the last look unless it settles the check, and because no second look
can confirm it, it takes a correction only of four tolerances (2% of
last_equity) or more. A stored record with a
field of the wrong type (a damaged state file) is sanitised where the
scanner reads it and can no longer abort a tick. A gap
that stays unexplained is logged and shown on /ready: ERROR and a /ready
problem when the unaccounted part — the whole gap when nothing was added
— is ≥ 2% of last_equity, a warning below; "not checked" states are
warned about too. Verified non-tradable positions — and names verified at
an earlier session that are still stuck — are left out of the tier book,
of every sell loop (tiers, Tier-3 liquidation and its retry, per-position
stops) and of the daily gate pass. The dashboard's day P&L uses the same
corrected baseline.

Dry check against the live accounts (2026-12-30 02:16 ET, read-only: the
final function run inside the deployed container on the real payloads,
nothing written): baselines $58,500.08 → $67,274.17 (primary),
$71,824.00 → $83,738.99 (X), $70,672.83 → $89,964.42 (process), TECH
verified and in the baseline at the first look in all three. Overnight
the broker's own books
differ by a further $556 / $383 / $1,113 (0.5-1.6% of last_equity)
because position-level previous closes roll before the account-level one;
at the open both refer to the same close.

Replay before the deploy (2026-12-30 03:10 ET). The three slots' stored
state files and their real account, position, open-order and asset
payloads (captured read-only, GET requests only) were run locally through
the complete scanner tick — the new code and the deployed code side by
side — with last_equity set to what the broker reports once it has
rolled to the 12-29 close (that close less TECH, as on every session
since 12-04). First tick, new code: one asset lookup (TECH), baselines
$67,830.21 / $84,122.30 / $91,077.24, each equal to the true 12-29 close
to the cent, no order. A true −10% session: the deployed code reads +3.4%
/ +4.9% / +14.2% and does nothing; the new code reads −10.0%, places 51 /
55 / 71 sells (none for TECH), places nothing more while they work, and
the tradable book lands on 60.0% of the day book. A true −20% session:
the deployed code reads −8.1% / −6.8% / +1.5% (a Tier 1 on the primary,
nothing on the other two); the new code trips Tier 3 and liquidates every
tradable position. Asset endpoint down at the first tick: flagged,
retried, corrected at the second. In all three accounts TECH is the only
position whose asset the broker reports as not tradable.

**3. One scaling per tier crossing (the 2026-10-30 over-sale).** That
morning the accounts opened 8-9% down and Tier 1 fired at 09:30. The
market sells took 77-173 s to fill (max 242 s); each 60 s tick recomputed
the excess from positions that had not shrunk yet and sold it again (3
passes on the primary, 2 on the others). On the two gated slots the 09:35
gate pass then REPLACED the day anchor with the already-cut book, and the
next tick cut another 40%. Sold: $129,224 / $136,325 / $132,290, where
the validated rule (to 60% of the morning book) sells $54,705 / $71,033 /
$69,397. The bookkeeping multipliers were compounded on every pass as
well.

Fix (core/risk.py `_soft_scale_portfolio`, core/gate_update.py,
core/state.py, core/runner.py):
- sell orders still working at the venue are netted out of each position
  before the excess is computed; the open-order list is read first and
  the positions are read again after it, so a sell that fills between
  two reads is never counted as "unsold and not working";
- a tier level acts once per session (state["cutloss_tier_session"]) — a
  further pass only tops up a shortfall above 2% of the day-start book,
  three passes at most; the level closes when the book is at target and
  nothing material is still in flight (seen by a tick that could read the
  venue), or five minutes after its own pass (a market sell unfilled by
  then sits on a halted name);
- when the order list cannot be read within 300 s of a pass, a further
  pass at the same level is skipped; a pass that must go out blind (a
  deeper level's first pass, or any pass after that window) is capped so
  that all tier sells of the day never exceed, in dollars, what the
  level's rule sells from the morning book (the cap follows the anchor
  when the gate pass rescales it); a first pass is never held back;
- the gate multipliers are written once per crossing;
- the daily gate pass stands down while more than $50 of sells are
  working, and when the order list is unreadable within 300 s of a tier
  pass; on a day a tier sold it sizes its scale on positions read again
  after the order check; after a gate scale the morning anchor is
  RESCALED by the executed factor instead of being replaced;
- rebalance days: the validated order is rebalance first, tier check
  after, on the post-rebalance book. The runner now marks "this slot's
  rebalance is trading" (in-process, set under the scanner's lock,
  expires after 15 min, cleared in a `finally`, never touched by a dry
  run) and the scanner HOLDS Tier 1 and Tier 2 for that window — never
  Tier 3. After the rebalance the day anchor is the achieved book, the
  tier record is cleared, and the tiers apply at the next tick.

Replay of 2026-10-30 in the tests (pinned clock, simulated venue that
fills late): the code that was live that day sells 120% of the book in
three passes; the new code sells 40.0% once, and the 09:35 gate pass
stands down.

**4. Found on the way (live since 2026-12-08): the frozen position inside
the rebalance bookkeeping.** The post-rebalance reconciliation counts
every position, so with TECH on top of the tradable book the gate
bookkeeping recorded 103.4% of design "achieved" on the primary (Dec 8)
and 104.5% on X (Dec 9), and wrote that as the applied multiplier (1.0094
/ 0.9115). The next morning's gate pass therefore saw a book above its
target and sold $5,021 (primary, Dec 9) and $7,558 (X, Dec 10).
`set_gate_state_at_rebalance` now takes the verified non-tradable value
out of the achieved gross, and takes the refused TECH exit out of the
rejected list and of the order total the fill rate is measured against
(it is not "the broker could not fund the book"). Replayed on the two
stored records: without TECH the tradable books read 95.4% / 94.7% of
design at the moment of the reconciliation, with 11 / 12 orders still
unconfirmed (fill rate 0.79 as stored; 0.86 / 0.87 without TECH's own
exit). By the existing rule a book more than 3% short with a fill rate
below 97% is written as the applied multiplier AND as the sticky floor
(0.9315 / 0.9541 primary, 0.8261 / 0.9468 X); applied and floor carry the
same factor, so both next-morning passes would have HELD instead of
selling. Effective from the next rebalance (≈ Jan 6 / Jan 7); the
multipliers on disk are not rewritten. Not changed: the reconciliation
still runs while orders are unconfirmed (every rebalance since August
shows a fill rate of 0.49-0.93 at that moment), so a floor of this kind
can be written from a book that is still filling — an open design
question, listed below.

**Review.** Four independent review rounds and a narrow confirmation of
the last delta before the deploy, each asked to break the change with
reproductions rather than to read it.
Round 1 (first version) reproduced ten scenarios — read skew between the
account and position reads, fills landing between the positions read and
the order list, a sell stuck on a halted name, an unreadable order list
at a Tier 2 crossing, a tier pass while the slot's rebalance trades (book
left at 81% / 36.7% of the post-rebalance book where the rule says 60%,
Tier 2 at 18% instead of 30%, a cut bought back by the next morning's
gate pass), a partly verified gap never looked at again, and item 4.
Every one has a test in tests/test_dec29_fixes.py section 4; with the
fixes the same scripts land on the rule (60.0% / 30.0%).
Round 2 (fixed version): no blocker, one serious defect. A re-check of an
unsettled baseline could take back what the first look had verified:
after a tier pass between two looks the realized loss shrinks the gap, so
the baseline fell back by $8,774 (13%), the frozen set emptied, Tier 2 at
a true −15.2% placed no order and Tier 3 at −20.2% never tripped; the
same happened when the asset endpoint failed after the first tick, and a
name could be subtracted twice from the day-start book (Tier 1 would then
over-sell 4.4%). Fixed as described in 2; on the fixed code the same
scripts give a baseline off by $0.00, 21 orders at Tier 2 and a Tier 3
trip. Also from round 2: the unaccounted part is the whole gap when
nothing was added (a 7.8% gap had been reported as 1.8%); a tier day
without a frozen name no longer raises a false BASELINE UNVERIFIED; the
blind cap had gone to zero after a gate scale-down; the fill rate in item
4; the marker clears. Its other measurements, re-run on the final code:
against the deployed code, 300 random quiet sessions and 300 gaps through
Tier 3 trade and write state identically (0 differences); on Tier-1 days
with fills inside the minute the totals sold differ by at most 0.2% of
the morning book (the deployed code re-sold every small drift above
target each minute; the new code tops up only a shortfall above 2%); 200
random gate passes without a frozen name are identical; a 20,000-account
fuzz of the baseline check never raised and never added more than the
two books show; 3,000 random tier sessions show no over-sale when the
venue is readable.
Round 3 (the round-2 fixes): no blocker, one should-fix. The rule "stop
looking once the holdings change" also closed a check that had verified
NOTHING yet: on the first session of a newly frozen name, an
asset-endpoint failure at 09:30 followed by any fill (the 09:35 gate
pass, a tier sale) left the uncorrected last_equity for the whole
session — flagged ERROR and on /ready, but with the tiers 13% late.
Fixed with the one look across the trade described in 2. On the
reviewer's reproduction the baseline is exact ($67,274.09) and Tier 1
fires at a true −10%; with the endpoint down on a true −20.5% open,
Tier 1 fires on the uncorrected baseline (it reads −8.6%), the look
after its fills restores the baseline and the session trips Tier 3. On
12,000 random sessions (the reviewer's sequence fuzz: failed reads,
failed lookups, outside trades, tier passes) the final code is never
further from the true previous close than the code it replaces and
closer in 236, with no baseline above the true one, no false tier
trigger and no exception. Also from round 3: a stored baseline record
with a field of the wrong type raised inside the tick, every tick, i.e.
no stops for that slot (23 raising cases in the reviewer's script, 0
now).
Round 4 (the round-3 fix): no blocker; the reviewer could not make
today's books — TECH only, left OUT of last_equity — end above the true
baseline. One note was taken at once. The look across a trade could put
the baseline too HIGH in one narrow shape: a small non-tradable name
that the broker DOES count in last_equity, a read skew of about its size
at the first look, a failed lookup on that look and a trade before the
next (a $900 name with a $700 skew raised the baseline 1.5% and fired
Tier 1 at a true −6.8%). That look now takes only corrections of four
tolerances or more. On the reviewer's fuzz with counted names of $600 -
$1,150 (all below that floor) the new path adds no case any more: 131
sessions with a tick above the truth and 27 early triggers in 4,000
engineered sequences, identical to the code before the round-3 fix
(they are the first-look exposure listed below). The price: in 45 of
the 12,000 random sessions (all with a small frozen name found only
across a trade) the baseline ends 1.5% low and flagged instead of
exact. Also taken: an integer too large for a float in a stored record
is read as missing instead of raising.
Confirmation of that last delta (round 5): the reproduction ends on the
true baseline with no order; tick by tick over 16,000 sequences the
delta changes 53, every one at the across-trade tick and every one a
small name no longer added; an ordinary look cannot reach the floor
(180,000 direct calls identical); nothing in it raises; the "booked"
branch behaves like the "explained" one (at most 2% low, never early).
It also measured where the floor stops: a counted non-tradable name
worth 2% of last_equity or more is still added by the across-trade look
when the first look's skew was 1.5% of last_equity or more — the
mistake an ordinary first look makes with the same skew (listed below).
Mutation runs: 86 mutants of the whole change (16 survived in round 2;
the tests they pointed at are added) and 54 mutants of the round-2 to
round-4 logic, all killed. The eleven round-2 scripts give byte-identical
output on the code before and after the round-3 fix.
Full suite: 564 passed on Python 3.13; on Python 3.11 with the
container's exact library versions one test that this change does not
touch fails, on the deployed code too (see the last known limit).

Known and deliberately left alone:
- The rebalance still plans an exit for a non-tradable position and gets
  one refusal per rebalance (the existing blocked-names mechanism has
  "live order" semantics and would raise misleading /ready warnings).
- The correction is capped at what the broker's two books show. When the
  gap falls short of the frozen value (a sale earlier the same day, or
  the two reads a moment apart) the baseline is low by that shortfall
  minus the tolerance: the stop then triggers that much late, never
  early. Above 2% of last_equity it is raised on /ready.
- The 25% rule is strict: a gap further than that from the verified value
  adds nothing (flagged). A frozen name that the broker still flags as
  marginable and that was not verified at an earlier session is asked
  about only when its value fits the gap within the tolerance; if the two
  reads stay further apart than that for all five looks it is not found
  that day (flagged ERROR, /ready problem). TECH is flagged non-marginable
  and, from the second session, is a known name.
- The check runs at the session's first ticks only. Once it is closed
  (settled, five looks, or holdings changed) nothing re-checks the
  baseline that day, also not after a container restart. The session's
  FIRST tick must therefore be made by this code: deployed before the
  open; a session that the previous code had already opened would keep
  its uncorrected baseline until the next day.
- The one look across a trade trusts the gap of the first look. If that
  look's two broker reads were a moment apart, the correction inherits
  the difference (in the fuzz: 20 of the 232 sessions it settled end up
  to 0.9% low, not flagged).
  It never adds more than the value of positions the broker itself
  confirms as not tradable, and nothing below four tolerances: a small
  frozen name found only across a trade leaves the baseline low by its
  value (under 2%) for that session, flagged; it is corrected at the
  next session's first look.
- A first look takes a correction on a single measurement. A non-tradable
  name that the broker DOES count in last_equity, together with a read
  skew of about its size between the account read and the positions read
  of that same look, is added although nothing is missing: the baseline
  is then high by the name's value and a tier can fire that much early
  (the reviewer's case: a $900 name, 1.5% of equity, with a $700 skew —
  Tier 1 at a true −6.8%). Bounded by the name's value; needs a skew
  above the tolerance. In today's accounts TECH is the only non-tradable
  name, it is left out of last_equity, and the same mistake would need a
  skew of $6,581 or more. The look across a trade shares this exposure
  for a counted name worth 2% of last_equity or more (it then needs a
  first-look skew of at least 1.5% of last_equity, a failed lookup on
  that look and a trade before the next); below 2% its floor closes it.
  Fix proposed by the review, not made here: a name not known from an
  earlier session is added only when two looks agree.
- When a frozen name is first verified after a gate pass has already
  rescaled the day anchor, the day-start book ends short by (1 − factor)
  × its value ($439, 0.4% of the book, in the reproduction with a 5%
  trim): the tiers then leave that much less in the book.
- If no scanner tick completes before the 09:35 run (a gate pass or a
  rebalance) creates the day-book anchor, a frozen name not yet verified
  that day is inside that anchor and the first look does not take it
  out: Tier 1 then leaves 60% of the name's value more in the book than
  the rule ($5,264 on the primary). Needs five minutes without a
  completed tick. Fix proposed by the review, not made here: on a
  new-session look, subtract the frozen values from an anchor that
  already carries the day's date.
- The count of the day's tier sells is rescaled with the anchor by the
  gate's factor. That is exact when those sells had filled before the
  gate scaled. If the gate scaled while tier sells were still working —
  possible only when its own order-list read fails more than 300 s after
  the tier pass — and a deeper level then goes out blind, the cap is too
  loose by (1 − factor) × the unfilled part.
- At most 8 asset lookups a tick: with nine or more previously frozen
  names, the ones not asked about stay frozen for that look.
- A tier pass that goes out blind (order list unreadable) while an earlier
  level's sells are still unfilled is capped in day-start dollars, not in
  shares: after a further fall it can leave the book below the level's
  target (worst simulated: 23% of the day-start book instead of 30%). It
  never sells more dollars than the rule sells from the morning book, and
  the venue refuses a sell for shares already committed to an open order.
- A rebalance after a Tier 1 rebuilds the book to design and the tier
  then cuts it again if the session is still below the level (the
  validated order). The gate pass has no such hold, and a tier pass does
  not net the gate pass's working BUY orders.
- The rebalance hold is in-process: a rebalance started from a separate
  process (a manual run in a shell) is not seen by the scanner.
- The process slot's 2026-12-28 rebalance (its last auction day) left the
  tradable book at $187,381 against a $178,572 target (104.9%, about
  2.10x) on top of TECH; nothing trades it back before the next
  rebalance (≈ Jan 26). Not touched here.
- Alpaca's daily equity history carries the same omission, so
  core/tracking.py — the series the pre-registered kill criteria (K1,
  XK1, PK1) and the dashboard's performance views are scored on — has
  read $8,774 / $11,915 / $19,292 low since the 2026-12-03 close. As
  scored at the 2026-12-28 close: max drawdown from the forward-test peak
  −43.2% / −43.8% / −49.9% (bars −45 / −40 / −45, i.e. XK1 and PK1 read
  as breached). With the position restored: −33.8% / −33.6% / −35.9%;
  cumulative since forward-test start −12.8% / −16.3% / −0.6% instead of
  −24.2% / −28.2% / −21.9% (at the 2026-12-29 close: −12.0% / −15.7% /
  +0.8%). NOT changed in this deploy: it alters what the pre-registered
  scorer reads and is the owner's decision. No KILL is recorded here on
  the strength of the uncorrected series. (Alpaca stamps each daily close
  with the NEXT day's UTC date; month tables must shift the labels back
  by one session.)
- Open design questions, not touched: the sticky floor written from a
  reconciliation that runs while orders are still unconfirmed (item 4);
  no per-name weight cap, no floor on the volatility the sleeves divide
  by, and no filter for announced cash deals: TECH (average cost $72.83
  - $72.86, cashed out at $73) was the LARGEST weight in all three books
  at the November rebalances — 12.7% of the process slot's weights (5.4
  times the next name), 7.1% of X's, 4.7% of the primary's — because a
  stock pinned at an offer price has almost no volatility and the
  dual-momentum and adaptive sleeves weight by 1/volatility
  (core/combo_strategy.py). The position had no upside and carried the
  whole deal-break risk.
- Alpaca paper can simulate neither the opening auction nor corporate
  actions. Both limits are now measured facts of this test bed.
- Environment. Until this deploy every library requirement was a floor
  (`>=`), so each image rebuild installed whatever was newest, and this
  is the first rebuild since 2026-10-15. requirements.txt is now pinned
  to the 54 exact versions the container has been running (read from it
  with `pip freeze`: Python 3.11.17, numpy 2.4.6, pandas 3.0.6, scipy
  1.17.1, yfinance 1.7.0, ...; a dry-run resolve for linux x86_64 /
  Python 3.11.17 installs exactly that set), so this rebuild reproduces
  the running environment instead of upgrading it together with the risk
  layer. Local tests run on Python 3.13 with numpy 2.1.3 / pandas 2.2.3.
  On Python 3.11 with the container's versions the suite passes except
  test_primary_bundle_weights_byte_identical (29 weights differ from the
  golden file in the last bit; identical failure on the deployed code) —
  pre-existing and unrelated, but "byte identical" holds per library
  build only. core/combo_strategy.py calls `pct_change()` with pandas'
  default fill, which pads gaps on pandas 2.x and does not on 3.x: it
  only touches the volatility estimate of names with missing bars, but
  research (2.x) and the container (3.x) are not on the same rule. Not
  changed here.

Calendar: AUCTION1 items resolved; added the process slot's first live
annual re-selection (process_spec_v2: cutoff 2026-12-31), which was not
tracked anywhere.

## 2026-12-30 (after the close) — Performance series corrected for the frozen TECH position (owner decision); post-open check of the pre-open deploy

**Decision.** The pre-open entry above left one thing open: Alpaca's DAILY
equity history — the series `core/tracking.py`, the protocol scorer and
every dashboard performance view are computed on — leaves the frozen TECH
position out from the 2026-12-03 close on, exactly as `last_equity` does.
The owner was asked on 2026-12-30 whether to correct the series and
answered yes. This entry records the correction. No protocol file is
touched (all three bindings stay intact); no criterion, threshold,
checkpoint or window changes. What changes is that the account value the
criteria are scored on now includes a position the account really holds
and the broker's live equity counts. The broker's own figures stay on
every payload next to the corrected ones. The stop-loss scanner and the
slot state are not touched by this deploy (core/risk.py and core/state.py
are byte-identical to ef6f937).

**How a close is measured.** Alpaca's intraday portfolio history
(`period=30D&timeframe=15Min&extended_hours=false`) is the live equity
sampled through the session; its mark at the close (16:00 New York, 13:00
on a half day) counts every position the account holds. Read-only, all
three accounts, 2026-12-30:

| | primary | X | process |
|---|---|---|---|
| closing mark − daily close, 12-01 | +$9.67 | +$8.57 | +$32.02 |
| closing mark − daily close, 12-02 | −$0.06 | +$1.67 | −$0.08 |
| the same on each of the 18 closes 12-03..12-29, minus TECH's value | −$15.70 .. +$21.84 | −$20.02 .. +$28.10 | −$37.54 .. +$42.79 |
| TECH position (shares × $72.99) | $8,774.09 | $11,914.99 | $19,291.59 |

So for every session: left out of the daily close = closing mark − daily
close, from the broker's own two series, as soon as the daily close
exists. It does not depend on the closes around it or on the account
value hours later, and it sees a position the day it freezes and the day
it is paid out. Further evidence: the raw daily series loses 9.9% / 12.4%
/ 18.2% on 2026-12-03 alone while the accounts gained 3.0% / 1.6% / 4.2%;
the TECH asset is `inactive`, not tradable, not marginable; last TECH fill
2026-12-01 (primary, X) and 2026-11-27 (process), no order and no merger
activity since, so the amount is constant; the scanner's first-tick check
of 2026-12-30 measured the same amounts against the 12-29 close to within
$1.50.

**What was built (core/equity_ledger.py).**
- `decide`: closing mark and daily close within max($100, 0.25% of the
  close) → clean. Otherwise only positions KNOWN not to trade are put
  back, at THEIR OWN VALUE, never the measured difference:
  (a) positions the stop-loss scanner held as not tradable that morning
  and found missing from the close before (a stuck position the broker
  counts is not one of them), when the difference is their value give or
  take 5% of it — or MORE than their value (a second position froze that
  day, a bad mark, cash that left after 16:00): they stand, the rest is
  reported;
  (b) positions left out of a neighbouring close (reviewed file or an
  earlier measurement) — the nearest earlier close that says anything
  (closes nobody measured or could explain are looked past, a clean close
  ends the spell), or the very next one — when the difference is their
  value within the clean band, so a new position of about the same size
  is not mistaken for one that was just paid out;
  (c) positions the scanner's check found left out of THIS close (its
  record of the next morning, matched to the close by its `last_equity`
  to the cent): the set of them closest to what the mark shows (its
  record can list a position the broker does count), or all of them when
  the mark shows at least their value.
  (a) and (b) are what is known on the evening of the close. Once the
  scanner's check of that close has been seen it has the last word and is
  kept with the reading (`checked`): only what it found is put back; if
  it found the close complete, nothing is — and a difference the mark
  still shows stays reported; what it found and the mark does not show is
  not added but listed. A difference nothing known accounts for is never
  added: it is reported with its size — for good when it is 0.5% of the
  close or more, for ten sessions when smaller. The same holds for the
  other direction: where more was put back than the mark shows (inside
  the 5%), the close is listed as possibly reading high. And a close that
  does NOT show a position held that morning (paid out that day — or a
  mark that missed it) is listed until the scanner's check settles it.
- `measure` keeps each close's measurement in a per-slot ledger,
  DATA_DIR/equity_ledger/<slot>.json (the daily close it was made against,
  the closing mark, the verdict, the scanner's holdings and finding). It
  is written only by this module and is not part of the slot state. The
  intraday history reaches 30 days back, so a session is measured on the
  first read after its daily close exists (the dashboard's own reads, and
  a background read after each day's main run); one intraday read covers
  every unmeasured session; the same set of sessions is not asked for
  again for 15 minutes after a failed read, an hour after one that did
  not serve their marks. A session's closing mark is read ONCE: a later
  read that shows another number for it is kept next to it and reported,
  and replaces it only when the scanner's own check of that close agrees
  with the later number and not with the first (a first read that missed
  the position is not kept for good; a series that later drops the
  position from its past is not followed). A close the broker later moves
  by less than the clean band is the same close (the verdict stands); one
  moved further is decided afresh from its stored mark (a close restated
  to hold the position is clean).
- The scanner's record is only READ (state key `cutloss_anchor_check`,
  written by the scanner since ef6f937). Until the scanner's check of a
  close has been seen, a reading keeps what it names and can only gain
  names.
- A reviewed file, equity_corrections.json (repo root, copied into the
  image, sha256-pinned in spec_manifest.json "files", validated entry by
  entry by core/invariants.py — unusable entries, a key written twice,
  weekend dates, unknown slots): the 18 closes 2026-12-03..2026-12-29 of
  each account. Where it speaks it is used instead of the measurement
  (it can raise, lower or withdraw one). An amount — "nothing" included —
  that differs from what the close's own mark shows is used and reported
  as differing, unless the entry states that difference itself
  (`"mark_shows"`). The measurements of those 54 closes equal the file's
  amounts to the cent.
- A close with no verdict (the closing mark could not be read) is left as
  the broker reports it and is reported: in the payloads
  (`series_problems`), under the scoreboards and slot cards, on /ready,
  in the run report.
- The scanner's verdict on the latest close is also compared with what
  the series shows for it (reviewed file included); a disagreement is
  reported.
- A ledger file that cannot be read is not overwritten (and reported);
  readings that could not be stored are kept in the process's memory.
- Nothing in the module raises into a caller; on any internal error the
  broker's series is used as it came and the payload says so.

**What reads the corrected closes.** dashboard `_fetch_equity_history`
(performance panel, live-vs-backtest tracking, protocol scoreboards incl.
the relative legs, compare, sleeve attribution, the day-P&L fallback),
`/api/history` and `/api/v1/equity` (the slot cards' 7-day / 30-day return
and 30-day drawdown, the equity charts; each close takes its amount from
the slot's full corrected series, read again when the window holds a
close that series does not have yet; `profit_loss`, `profit_loss_pct` and
`base_value` recomputed where a correction touches them),
core/tracking.py `fetch_forward_equity` (run report). Tracking, protocol,
compare, performance and sleeves payloads carry `series_note`,
`series_problems`, `series_correction` and the broker's figures
(`raw_series`, `raw_max_drawdown_pct`); the history routes carry
`equity_raw`; a shadow slot's scoreboard also carries what is wrong with
its baseline's series. A window that had to be served without the full
history, or that holds a close the full history does not confirm, says
so. A slot with nothing to correct and nothing wrong gets byte-identical
payloads.

**The figures (scorer's own window, 2026-12-29 close).**

| | primary | X | process |
|---|---|---|---|
| max drawdown, broker series | −43.24% | −43.76% | −49.86% |
| max drawdown, corrected | −33.81% | −33.59% | −35.93% |
| cumulative, broker series | −23.48% | −27.79% | −20.72% |
| cumulative, corrected | −12.12% | −15.88% | +0.59% |
| kill bar | K1 −45 | XK1 −40 | PK1 −45 |

XK1 and PK1 read KILL on the broker's series and PASS on the corrected
one; K1 passes on both.

**Verification.**
- Tests: tests/test_equity_ledger.py, 114 tests — the three accounts'
  real daily and intraday histories as captured on 2026-12-30
  (tests/fixtures), the rules, every review finding as a scenario, the
  wiring, the dashboard routes and the run report. Full suite 678 passed
  on Python 3.13; on 3.11 with the container's library versions 677
  passed plus the known environmental failure
  (test_primary_bundle_weights_byte_identical, see the pre-open entry).
- Mutation run: 164 deliberate breakages of the new code; 163 make the
  tests fail; the one left (the auction stage starting the daily read as
  well) changes nothing.
- Real data: the reviewed file alone, the measurements alone and both
  give the same series, with this morning's real scanner records. Played
  through the production sequence (tonight; the 12-30 close arriving; the
  12-31 first-tick check): 18 closes corrected, then 19; no warning line.
- Read-only probes of the running bot, 2026-12-30: all 41 closing marks
  of each account identical between a read at ~16:35 and one at 19:42 ET;
  `last_equity` (unrounded) equals the daily close within half a cent;
  the daily point of a session appears only with the broker's overnight
  roll (12-29's was not there at 23:51 ET on 12-29; 12-30's not at 19:42
  ET on 12-30), so the first close measured by the bot itself is 12-30,
  some time before the 12-31 open. Expected daily values $58,783.58 /
  $71,881.21 / $71,781.20 (the 16:00 marks $67,557.67 / $83,796.20 /
  $91,072.79 less TECH), to within the usual few dollars.
- Independent adversarial review (subagents working on copies, each
  finding reproduced by a script and re-run after the fix). Round 1 broke
  the first design (a scanner hook plus a provisional rule on the live
  account value: misread after-hours moves in both directions) — replaced
  by the measurement against the broker's closing marks. Round 2 found
  that an unnamed difference put back "as measured" could raise a close
  (removed: nothing unnamed is ever added) and 21 further items; a
  confirmation pass on the fixes found three more (a bad first read kept
  for good and silent on its evening; a mistaken reviewed "nothing" not
  compared with the mark; a later name reaching back across silent
  sessions), fixed as described above. A final narrow check of that last
  change found nothing reading high, and nothing reading low without a
  line, on realistic inputs for the three accounts; what remains needs
  two things to go wrong at once and is listed under the limits.
  What the reviews held throughout: payloads of a slot with nothing to
  correct byte-identical to ef6f937 (78 routes x 3 variants); 3,396 window
  closes consistent across equity / profit_loss / profit_loss_pct /
  base_value; 34 damaged payload shapes x 6 routes without a new raise;
  ~9,800 requests with 15% broker failures and a close arriving mid-run:
  no exception, no close served high.
- The verification of this deploy on the running bot (public routes,
  /ready, an in-container read-only probe, and the first close the bot
  measures itself) is recorded in the next entry.

**Open finding, NOT changed here (owner's decision): where the scored
window starts.** `compute_tracking` keeps the history points whose UTC
date is on or after `forward_test_start`. Alpaca stamps a close at 20:00
New York, i.e. the NEXT UTC day, so for a test that started Tuesday to
Friday the window begins at the close before the start day (as intended),
but for one that started on a Monday it begins at the start day's own
close (the Friday close carries Saturday's date) and the first session is
not scored. Primary (Mon 2026-07-20): first session +0.14%, immaterial
(−12.00% instead of −12.12%). Process (Mon 2026-07-27): the account was in
cash at $96,367.71 until its first funded rebalance that morning and
closed the day at $90,545.12 (−6.04%); the scored window starts there.
Counted from the close before: cumulative −5.49% instead of +0.59%, geo
−1.08%/mo instead of +0.11%/mo; max drawdown unchanged (−35.93%).
Candidate X (Tue 2026-07-21) is scored from the close before, as intended.
Same labelling in `/api/sleeves` (equity keyed one session later than the
price bars; read, not run). Reported to the owner 2026-12-30.

**Known limits (documented, not fixed here).**
- The first evening of a freeze reads low by the NEW position and says
  so: nobody can name it until the scanner's check the next morning. A
  position frozen for one close only and paid before the next open is
  never named — that close stays as the broker has it, listed, until a
  reviewed entry.
- A session whose closing mark cannot be read within 30 days stays
  unmeasured: it reads low by whatever was frozen — never high — and is
  reported until a reviewed entry is added (new manifest pin, log entry).
  A mark that was wrong on the day it was read is replaced only when a
  later read AND the scanner's check of that close agree against it;
  otherwise it stays, listed.
- The 16:00 mark and the daily close are a few dollars apart on every
  session (max $43 of 63 measured); a known position is put back at its
  own value, so that noise never enters the series. A frozen position
  worth less than the clean band (max($100, 0.25% of the close)) is not
  seen; a difference under 0.5% of the close is listed for ten sessions
  only.
- A close can read too HIGH only when cash leaves after 16:00, or a
  closing mark is wrong, by at least the value of a position held as not
  tradable that morning and paid out that same day (or within the clean
  band of one named next door) — and then until the scanner's check of
  that close the next morning, unless that check fails or is missed too.
  A name carried from an EARLIER close reaches across closes nobody
  measured; one named LATER only reaches the close next door.
  The accounts have shown neither event in the 63 closes measured.
  Randomised runs (1,500 three-week histories per profile, with such
  debits on 8% of days and wrong marks on 6%, sized to collide with
  position values): no close too high in 187,493 (close, evening) pairs
  without those events; 17 and 22 such coincidences with them (42 of
  172,771 and 48 of 171,598 pairs), all but seven for the single evening
  before the scanner's check.
- A credit after 16:00 larger than 5% of the frozen value (none seen)
  drops the correction for that close: it reads low, listed.
- A first read of a closing mark that missed the position, on a day the
  scanner left no record of the morning's holdings, reads low without a
  line until a check of that close is seen; with the record it is listed
  that evening and put right at the first intraday read after the check.
- The later-reading rule follows the scanner's check: a check that is
  wrong AND a later read that is wrong the same way would be followed.
- When the morning record carries no usable finding about the close
  before (a stale previous-close figure), every position it holds as not
  tradable is a candidate that evening, one the broker counts included.
- On a real payout day the "held that morning, not missing" line appears
  that evening and clears at the next first-tick check; without a check
  the next session it stays until a reviewed entry.
- A scanner check that wrongly finds a close complete removes the names
  taken the evening before; the difference stays listed. One that
  wrongly finds a position missing cannot raise a close above what its
  mark shows by more than 5% of that position.
- If the broker's intraday series ever stops counting a frozen position
  (it counts it today), marks and daily closes agree, the measurement
  reads "nothing left out" and new closes fall back to the broker's
  figures; closes already measured keep their marks. Nothing is added on
  the scanner's word alone; every such close is listed ("the stop-loss
  check found a position left out that the closing mark does not show")
  until a reviewed entry settles it.
- The ledger lives on the volume. If it is lost, the last 30 days are
  measured again; older closes outside the reviewed file's range would be
  unmeasured (reported, when a verdict exists before them) — copy the
  ledger's amounts into the reviewed file from time to time.
- /ready does not call the broker for this itself: it reports from the
  last read of the series (the daily background read, or any performance
  view), with its age when older than six hours, and starts a background
  read when it has none.
- TECH is carried at its last price $72.99, as the broker's live equity
  does; the deal pays $73.00 ($1.20 / $1.63 / $2.64 more).
- Reports written before today (research repo) quote the broker's series.

**Post-open check of the pre-open deploy (2026-12-30 09:41 ET, read-only).**
As expected in all three accounts: baseline check `explained` on the first
tick (09:30:32), TECH verified with one lookup, baselines $67,830.21 /
$84,122.30 / $91,077.23 = broker previous close $59,056.12 / $72,207.31 /
$71,785.64 + TECH (residual −$0.70 / +$0.57 / −$1.44); TECH kept out of
the tier book and of the 09:35 gate pass (X scaled ×1.0398: 54 market
buys, all filled, none failed; primary held; process ungated); no order
for TECH; no ERROR line in any log; process slot on marketable-limit;
/ready green with the three intended notes. With the old baseline Tier 1
would have needed a true one-day loss of 19.9% / 21.0% / 27.5%.

## 2026-12-31 (after the close) — Check of the 12-30 evening deploy on the running bot; the broker booked the TECH merger on 12-30

No code or configuration change in this entry. It is the record promised
in the entry above: the verification of commit `24f79ea` on the running
bot, including the first close the bot measured by itself. Everything
below was read through public routes, `/ready`, `/health`, the service
logs and in-container read-only probes (GET requests and file reads,
`persist=False`); nothing was written to the bot or its volume.

**Result.** The corrected series is right on all three accounts, no
warning line is open, and no kill bar reads as breached. One thing
happened that the entry above did not expect: the broker booked the TECH
cash merger dated 2026-12-30, so the 12-30 close was already complete in
the broker's own figures and the bot, correctly, added nothing to it.

**Right after the deploy (2026-12-30, 20:20–20:22 ET).** Pushed 20:16 ET;
new process up 20:19:45 ET. Public 1M windows corrected (last close
$67,830.21 / $84,122.30 / $91,077.23 with the broker's $59,056.12 /
$72,207.31 / $71,785.64 alongside), 18 closes applied from the reviewed
file, notes present, no problems. `/ready` ready, 0 problems, the three
intended notes about the non-tradable position, no series line. In the
container: `equity_corrections.json` sha256 equal to the manifest pin,
manifest frozen 2026-12-30, code hashes equal to the commit
(`core/risk.py` and `core/state.py` unchanged from `ef6f937`), ledger
files written by the dashboard itself (20 sessions 12-01..12-29: 2
clean, 18 omitted, 12-29 carrying the morning check's finding).
Corrected max drawdown −33.81% / −33.59% / −35.93% and cumulative
−12.12% / −15.88% / +0.59%, against −43.24 / −43.76 / −49.86 and
−23.48 / −27.79 / −20.72 on the broker's series. 89 log lines after the
restart, no ERROR or Traceback.

**What the broker did.** Account activities of type `MA` / `CMA`
("Cash Merger $73 per share"), dated 2026-12-30, in all three accounts:

| | primary | X | process |
|---|---|---|---|
| shares removed | 120.20951968 | 163.241377968 | 264.304556684 |
| cash credited | $8,775.29 | $11,916.62 | $19,294.23 |
| more than the position's last value at $72.99 | $1.20 | $1.63 | $2.64 |

The booking was not there at 19:42 ET on 12-30 (closing marks read then)
and was there before the overnight roll — 28 days after the deal's
effective date. No TECH position is left in any account; the asset stays
`inactive`. The money was always part of the true account value; what
changed is that it is cash now (a smaller margin loan) and that the
broker's own figures count it again.

**What that did to the figures (read 10:26 ET and again 19:46 ET).**
- Daily close of 12-30, published with the overnight roll: $67,580.97 /
  $83,821.28 / $91,100.96 — within $22.10 / $23.45 / $25.53 of the 16:00
  mark, so the ledger stored the close as `clean` and nothing was added.
  The value is $23–$28 above what the entry above predicted for the true
  close ($67,557.67 / $83,796.20 / $91,072.79): the cent per share plus
  the move between 16:00 and the 20:00 stamp.
- The broker's raw series therefore jumps +14.44% / +16.08% / +26.91% on
  12-30 (the omission ending). The corrected series moves −0.37% / −0.36%
  / +0.03% that day, and every view reads that: the 1W windows show a day
  result of −$249.24 / −$301.02 / +$23.73, the performance cards a 1d
  return of −0.37% / −0.36% / +0.03%.
- The 18 closes 2026-12-03..12-29 are still left out in the broker's
  history, unchanged to the cent, and stay corrected from the reviewed
  file (`file: 18`, nothing unused, nothing restated). The correction is
  permanent for the drawdown figures: the raw series keeps a worst
  drawdown of −43.24% / −43.76% / −49.86% for good, past XK1 and PK1,
  although the money was never gone.
- First-tick stop-loss check of 12-31 (09:30:45 ET): `consistent`, no
  non-tradable position, nothing added, gap −$2.77 / +$2.36 / −$2.68;
  baselines are the broker's previous close again ($67,580.97 /
  $83,821.28 / $91,100.96; Tier 1 at $62,174 / $77,116 / $83,813). The
  ledger took that check as the verdict on the 12-30 close
  (`checked: {}`).
- `/ready`: ready, 0 problems, 0 warnings — the three notes about the
  non-tradable position ended by themselves.
- The note under the scoreboards now reads in the past tense: "Account
  value included $8,774 that the broker's daily history left out (TECH;
  sessions 2026-12-03 to 2026-12-29)."

| official close 2026-12-30 | primary | X | process |
|---|---|---|---|
| account value (broker = corrected) | $67,580.97 | $83,821.28 | $91,100.96 |
| cumulative, as scored | −12.44% | −16.18% | +0.61% |
| max drawdown, corrected | −33.81% | −33.59% | −35.93% |
| max drawdown, broker's series | −43.24% | −43.76% | −49.86% |
| below its peak now | −27.36% | −28.50% | −21.76% |
| kill bar | K1 −45 | XK1 −40 | PK1 −45 |

Ledger on the volume: 21 sessions 12-01..12-30 per slot (3 clean, 18
omitted). Invariants at 09:35 ET: 36 of 36 pass, the pinned file
included. Code hashes as deployed.

**What this check did and did not exercise.** Exercised in production:
a close measured by the bot against its closing mark and found complete;
the morning check read as the verdict on that close; the 18 reviewed
closes; the change from "left out" to "complete" without a false line
and without a jump in any view. NOT exercised in production: the bot
putting a left-out position back from its own measurement — the broker
ended the omission first. That branch stays covered by the replay on the
18 real closes (measuring alone reproduces the reviewed file) and by the
tests, not by a live close.

**One measured fact to add to the entry above.** Closing marks are not
strictly fixed: the booking re-marked the whole of 12-30 by the cent per
share (16:00 and 13:00 marks each +$1.20 / +$1.63 / +$2.64 against the
read at 19:42 ET on 12-30; the other 39 closing marks per account
identical). Far inside the clean band, so nothing depends on it; a
corporate action booked late could move a day's marks by more, which is
what the stored first reading and the "mark changed" line are for.

**Session of 2026-12-31.** Logs from 09:20 ET to 19:47 ET (3,917 lines):
no ERROR, no Traceback, no failed request; one known WARNING (the
Nasdaq-100 constituents table changed layout — the S&P 500 list covers
the universe). 09:35 run: success; no rebalance due in any slot (17 /
16 / 3 weekdays of 21 since 12-08 / 12-09 / 12-28; next due 2027-01-06 /
01-07 / 01-26); gate pass inside its band (primary applied 0.9877
against target 1.0000, X 0.9267 against 0.9213), so no order was sent
in any account all day (0 orders at the broker); no stop event.
16:00 marks: $66,367.66 / $82,469.01 / $89,607.01, a day of −1.80% /
−1.61% / −1.64%; the official close appears with the overnight roll and
should be stored as `clean`.

**Seen on the way, not changed.** The run log's "Skipping - last
rebalance 22d ago, next in -1d" counts calendar days; the rule itself
(`should_rebalance`) counts weekdays, 17 of 21 that morning. Wording
only.

**Still the owner's to decide.** Where the scored window starts (process
slot: −5.5% from its true start against +0.6% as scored; entry above);
the process slot's annual re-selection, due now (calendar 2026-12-31;
the slot's next rebalance is 2027-01-26); Norgate; the sizing rule that
made TECH the largest weight in every book.

## 2027-01-01 (market holiday) — Process slot: selection for 2027 deployed (same three picks); scoreboards measured from the close before each test's first day

Two owner decisions of 2027-01-01, deployed together while the market is
closed (next session 2027-01-04). No protocol file is touched; all three
bindings stay intact.

### 1. Annual re-selection of the process slot (P_SWAP)

**Result.** The selection for 2027 (cutoff 2026-12-31) is the same three
sleeves as the 2026 bootstrap, in the same order: `dual_momentum_vol`
1.0546, `xs_momentum_top30` 0.9713, `xs_momentum_12_1` 0.9209 (full-
history Sharpe at 1x; fourth `xs_momentum_multi` 0.8980). Nothing trades
differently, and no rebalance is due at the year boundary. Deployed on
day 0 of the ten trading days P_SWAP allows.

**Research side** (repo `Traiding 11`, branch `traiding-11-research`):
- The frozen research panel ends 2026-03-27, so the selection needed
  data the spec does not say how to obtain. The rule was written and
  pushed before any bar was fetched (`5c4a573`), amended twice after
  looking at prices only, each time before any score existed (`9fe3862`,
  `2e30092`): `results/v7/wf/PANEL_EXTENSION_2026-12-31_PREREG.md`.
  Append only — every frozen cell unchanged, same 1,040 tickers and 22
  macro series, bars after 2026-03-27 chain-linked per ticker to its
  last frozen bar from one Yahoo fetch.
- Extended panel: 192 sessions appended; 1,011 tickers to 2026-12-31,
  28 ending with the frozen panel (left the market or changed symbol),
  1 cut by the 80% rule (MRNA); sha256 `13bd66e3…a952`; code `ac57d84`.
- Selection: `results/v7/wf/selections/selection_2027.json`, file
  sha256 `3cef1be7f623d19491d1ddf9c1543ed8dc177b05d70fa3702fc513abc1b1fabb`,
  seal `e64ca686…e774`, commit `5dba58b`; 21 scoring runs ledgered under
  `wf_score_v2`; report `results/v7/wf/SELECTION_2027_REPORT.md`.
  `wf_select.py` refuses a second run for this cutoff.

**Bundle.** `model/combo_v2_process/model.pkl` is now
`combo_v2_process.2027.3cef1be7` (sha256 `04bc1689…16ac`), replacing
`combo_v2_process.2026.eab69a50`. Built by `scripts/build_variant.py
--variant process --selection-json <selection_2027.json>
--reference-json scripts/process_reference.json`.
- Construction identical to the 2026 bundle: every `ComboConfig` field
  equal, the pickled strategy's config equal, `backtest_reference`
  equal. On the same inputs (500 names, 420 sessions to 2026-12-31) the
  two bundles return the same 69 weights, largest difference 0.
- `scripts/process_reference.json` (new) is the reference block the 2026
  bundle carries — the walk-forward PROCESS curve, the same for every
  annual build. Kept in the repo so the build can be repeated.
- Builder, provenance only: the bundle now carries the selection file's
  full sha256 and its seal, and reads the Sharpes and data-revision
  hashes under the keys `wf_select.py` writes (the 2026 bundle has null
  in both). No knob of the construction changed.
- Loads under Python 3.11 with the container's library versions.

**Swap record.** P_SWAP says the selection sha256 and bundle version are
logged in the slot's state at the swap; nothing did that. New:
`core/protocol.note_bundle_version`, called by the runner after the
state load on a live main run. The first run on a bundle version writes
one row to `state["bundle_history"]` (date, version, the version it
replaced, and for a process bundle the selection's year, cutoff, picks,
file sha256 and seal). It is saved with the run's own state save — on
the rebalance, "no rebalance due", stop and cool-down paths; a run that
aborts before saving records it on the next run. It changes no other
key and cannot raise. All three slots get their first
row at the 2027-01-04 run. The process slot's row will show no previous
version, because the 2026 bundle was never recorded: this entry is the
record that it replaced `combo_v2_process.2026.eab69a50`.

**Limits of the data the selection ran on** (in the research report):
survivors-only universe as before; the 28 names that left between April
and December end in March in the panel, several of them taken over at a
premium; one fetch from one source; the third pick leads the fourth by
0.023 of Sharpe, and the rule asks for no margin.

### 2. Where a test's scored window starts

**What was wrong.** `compute_tracking` kept the equity points whose UTC
date was on or after `forward_test_start`. Alpaca stamps a daily close
at 20:00 New York — already the next day in UTC. A test that started
Tuesday to Friday was therefore scored from the close before its first
day, as intended. A test that started on a Monday lost its Friday
baseline (UTC date Saturday) and was scored from the start day's own
close: its first trading day was missing. The primary started Monday
2026-07-20 (+0.14% that day), the process slot Monday 2026-07-27, in
cash until its first rebalance that morning and −6.04% by the close.

**What changed.** `core/tracking.window_points`: the window is the last
close BEFORE the start date plus everything from the start date on, and
a close belongs to its New York session date. The same rule selects the
SPY window, and `/api/tracking` now asks for SPY bars from ten days
before the start so that close is there. `as_of` and the path dates are
session dates (they read one day ahead). Every caller goes through
`compute_tracking`: tracking, the protocol scoreboards, the relative
legs (both slots from the same close), the run report.

| at the official 2026-12-30 close, corrected series | primary | X | process |
|---|---|---|---|
| start day | Mon 07-20 | Tue 07-21 | Mon 07-27 |
| measured from the close of | 07-17 | 07-20 | 07-24 |
| cumulative, new rule | −12.32% | −16.18% | −5.47% |
| cumulative, old rule | −12.44% | −16.18% | +0.61% |
| geometric per month, new rule | −2.37% | −3.20% | −1.07% |
| max drawdown (unchanged) | −33.81% | −33.59% | −35.93% |

What this does to the pre-registered legs: nothing for the drawdown
legs and kill bars. P12-GEO of the process slot (≥ 1.65%/mo at twelve
months) is now read against −1.07%/mo instead of +0.12%/mo. The
primary's return legs move by a tenth of a point of cumulative return
(−2.37%/mo instead of −2.42%/mo); Candidate X's do not move. The
criteria, thresholds and checkpoints are as bound.

Not changed: the account-inception windows of the performance cards
(`_compute_performance`), the equity ledger, the stop-loss scanner
(`core/risk.py`, `core/state.py` byte-identical).

### Verification before the deploy

704 tests on Python 3.13, 703 + the one known environmental failure on
3.11 with the container's library versions. New: `tests/
test_scored_window.py` (Monday start, the other weekdays unchanged
against the old reading, holiday week, winter time, half day, SPY window,
unsorted and empty input), `tests/test_bundle_swap.py` (record once per
version, swap, damaged history, cap, the three real bundles, both runner
paths), the SPY fetch start in `tests/test_equity_ledger.py`; pinned
real-account figures updated to the new rule (−12.00% and −5.49% at the
2026-12-29 close).

### Check on the running bot (2027-01-01, 18:38 ET, read-only)

Pushed 18:36 ET (`a9ed932`, `902c6bd`, `c43d221`); new process up
18:36:59 ET, no ERROR or Traceback in its log, `/ready` ready with no
problem and no warning. In the container: every deployed file's hash
equals the commit's; `core/risk.py`, `core/state.py` and
`core/equity_ledger.py` unchanged; the three protocol files unchanged
and each slot's bound hash still matching; the process bundle is
`combo_v2_process.2027.3cef1be7` (sha256 `04bc1689…`); the corrections
file matches its pin; the last invariant sweep (09:35 that morning)
passed 36 of 36.

The broker had published the 2026-12-31 close ($66,364.56 / $82,471.65
/ $89,603.31); the ledger stored it as clean, within $4 of the closing
marks. Scored by the deployed code at that close:

| official close 2026-12-31 | primary | X | process |
|---|---|---|---|
| measured from | $77,077.52 (07-17) | $100,000.00 (07-20) | $96,367.71 (07-24) |
| cumulative | −13.90% | −17.53% | −7.02% |
| geometric per month | −2.67% | −3.46% | −1.37% |
| max drawdown | −33.81% | −33.59% | −35.93% |
| below its peak | −28.66% | −29.65% | −23.04% |

Path dates begin 2026-07-17 / 07-20 / 07-24 and `as_of` reads
2026-12-31. No slot state holds a `bundle_history` yet; the rows are
written at the 2027-01-04 run.

One correction the same evening, found in that check: Candidate X's
provenance has a `selection` entry of another kind (its decision rule,
no picks), which would have left a block of nulls in X's row. The block
is now written only for a bundle that has picks. Deployed with this
paragraph; the process and primary rows are unaffected.

Expected at the 2027-01-04 run: one `[BUNDLE]` line per slot, no
rebalance in any slot (due 01-06 / 01-07 / 01-26).

## 2027-01-01 (evening) — Finding: the bot trades the S&P 500 only; what the three constructions earn on it

No code or configuration change. Two facts for whoever reads the
scoreboards, both established today and written up in the research repo
(`results/v7/wf/SELECTION_2027_REPORT.md`, `results/v7/pit/PIT2_REPORT.md`).

**1. The live universe is the S&P 500 alone.** `core/universe.py`
documents S&P 500 + Nasdaq 100 + Russell 1000, about a thousand names.
What it gets: 503 from the S&P page and nothing from the other two. The
Nasdaq-100 table changed layout (a warning is logged each run); the
Russell-1000 loop finds no `Ticker`/`Symbol` column and logs "0 symbols"
with no warning. The union of 502 is above `MIN_HEALTHY_UNIVERSE` (400),
so it counts as healthy and overwrites the cache. `universe_churn.json`
holds 497–499 names on every day since its record began on 2026-08-31.
Not changed here: it is what the three pre-registered tests have been
trading, and changing the universe changes what they measure.

**2. On that universe the constructions do not beat the index.**
Research measurement PIT2 (rule committed before any run; 20 runs;
point-in-time S&P 500 membership to 2026-12-31; sleeves and overlays as
the bundles carry them; tier stops not modelled):

| 2016-04 to 2026-12, geometric per month / max drawdown | research universe (1,040 names) | S&P 500, point in time |
|---|---|---|
| primary, as live, 2x | 2.69% / −64% | 0.90% / −51% |
| Candidate X, as live, 2x | 2.79% / −61% | 0.92% / −48% |
| process (2026/27 picks), 2x | 3.24% / −71% | 1.05% / −63% |
| S&P 500 index, 1x / 2x | | 1.11% / −34% and 1.45% / −59% |

At 1x the constructions make 0.78% / 0.77% / 0.97% a month on
point-in-time membership. These are upper bounds (members that left the
market have no bars); the index figure is not. Between 77% and 79% of
the research-universe books' weight sits on names that were not index
members on the decision date.

Consequence for reading this bot: the references on the scoreboards
(3.68%, 3.27% and 3.40% a month) were measured on the research universe
and do not describe what the accounts trade. Over the live windows the
constructions lost 25–30% on point-in-time membership at 2x; the
accounts lost 13.9% / 17.5% / 7.0%.

Open, owner's decision (calendar item 2027-01-04): which universe the
bot should trade and what the accounts are scored against; whether 2x is
worth keeping (on this universe it adds about 0.1 point a month and
roughly doubles the drawdown); the Norgate run, which is the only way to
check the wider universe where all of the backtested excess sits.

## 2027-01-02 — Owner decision: no Norgate run. What to expect per month

No code or configuration change.

**Decision.** The owner declined the Norgate purchase (calendar item
2026-08-30, open since August, now resolved). The run that would have
re-measured the constructions on a survivorship-free wider universe
will not happen. The 2027-01-04 item stays open for what remains: the
universe to trade, what the accounts are scored against, and leverage.

**Figures given to the owner the same day** (research repo:
`report_expect.py` writes `results/v7/pit/expect_2027-01-02.json`; a
section was added to `results/v7/pit/PIT2_REPORT.md`; reporting
arithmetic on the PIT2 curves, not pre-registered):

- On the S&P 500 stocks the bot trades, as live at 2x, 129 months: a
  month has a standard deviation of about 10%; 55–57% of months are
  above zero; eight months in ten fall between about −12% and +13%; one
  month in seven or eight loses 10% or more; 29–35% of 12-month windows
  end below zero.
- The constructions are market exposure with nothing added: 1.7 to 2.1
  times the index at the 2x setting (2.7–2.9 times from 2023 on), with
  a remainder of −0.7 to −0.85% a month, not distinguishable from zero.
  Expectation stated to the owner: about 0.5–1% a month, the lower end
  in a market that returns its long-run 10% a year.
- In an average market the constructions are not expected to compound
  faster at 2x than at 1x (rough estimate 0.35–0.42% against 0.49–0.66%
  a month). The index held at 2x over 1994–2026 made 0.89% a month
  against 0.84% unlevered, with a 90% drawdown against 55%.
- The research-universe books carry 2.1 to 3 times the index's moves at
  2x (3.5–4.1 from 2023 on); their remainder over that exposure is +0.9
  to +1.2% a month with t about 1.
- Pass marks: from the 2026-12-31 close the primary needs +44% by
  2027-07-20 for M12-GEO and the process +31% by 2027-07-27 for P12-GEO;
  windows that strong make up 6% and 22% of the point-in-time curves.
  The kill levels are a further 23% / 15% / 29% down (primary / X /
  process); 22% / 36% / 18% of windows of that length touch them.

**Recommendation on the table, owner's decision:** run the three slots
at 1x. That changes the pre-registered tests (leverage is part of what
the protocols describe) and is not made here.
