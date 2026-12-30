# AUCTION1 DECISION REPORT — opening-auction execution measurement

Written 2026-12-29, the due date (session after the third measurement day).
Executes the frozen rule of `AUCTION1_PREREG.md` (sha256
`b3b9acbb7d271d0477f897c7974361087fd801f60b278ce1d8764375e65d8fdc`, both
amendments included, commit `775a133`).

Live build on all three measurement days: combo-v2-bot `e7457ca`
(deployed 2026-10-16, unchanged since). Slot under measurement:
`combo_v2_process`, `exec_style="auction"`, buy limit = previous close
+100 bp. Controls: `combo_v2` (primary) and `combo_v2_exp` (Candidate X),
marketable-limit.

Evidence: `auction1_evidence/` holds the journal rows, the broker order
records and the official opens used here; `auction1_evidence/metrics.py`
rebuilds every table below (`metrics_output.txt` is its output). All data
were pulled read-only from the live system on 2026-12-29; nothing on the
live system was changed.

Times are US Eastern. Costs are in basis points per side, weighted by
filled notional; positive = cost (a buy above, or a sell below, the
reference open).

## 1. Decision

**REVERT `combo_v2_process` to marketable-limit execution.**

Frozen clause: "REVERT the auction slot to marketable-limit if the fill
rate is < 70% on 2 of 3 days". The auction fill rate was **1.3%, 1.3% and
10.6%** — below 70% on 3 of 3 days.

What this result means, and what it does not:

- It shows that the opening-auction path cannot work on the Alpaca paper
  venue. The venue accepted every order, then expired 89–99% of the
  submitted notional unfilled within six minutes of the open —
  including market-on-open sells, which execute in full in a real
  opening cross.
- It does **not** show that opening-auction execution is bad with real
  money. The paper venue does not run an opening cross (section 7), so
  the question the experiment was built to answer — does auction
  execution remove the open-to-fill drift — is still open.

Status: the decision is recorded here but **not yet applied**. The live
slot still has `exec_style="auction"`. Its next scheduled rebalance is
about 2027-01-26. Applying the revert needs a versioned config migration,
the manifest pin, an OPS_LOG entry and a deploy of the bot.

## 2. The three measurement days

All three days count. No guard that turns a day into a "non-auction day"
(amendment 2, item 6) tripped: no stale panel, no skipped stage, no stage
error. The holiday shifts happened exactly as amendment 1 predicted
(due on Thanksgiving → ran Friday Nov 27; due on Christmas → ran Monday
Dec 28).

| | Oct 28 | Nov 27 | Dec 28 |
|---|---|---|---|
| Stage fired, invariants 35/35 | 09:06:00 | 09:06:00 | 09:06:00 |
| Orders submitted | 65 ($102,179) | 87 ($116,735) | 85 ($130,435) |
| — buys, limit-on-open | 49 | 73 | 48 |
| — sells, market-on-open | 16 | 14 | 37 |
| Skipped at the stage | 6 | 6 | 6 (5 sub-share, TECH: no previous close) |
| Accepted by the venue | 09:06:34–09:06:37 | 09:06:28–09:06:31 | 09:06:43–09:06:51 |
| Venue outcome: full / partial / no fill | 0 / 4 / 61 | 1 / 2 / 84 | 6 / 5 / 74 |
| Unfilled remainder expired by the venue | 09:30:32–09:32:43 | 09:30:30–09:33:42 | 09:30:34–09:35:16 |
| Finalize (one journal row per order) | 09:40:51, 65 rows | 09:36:09, 87 rows | 09:36:23, 85 rows |
| Still-open orders the bot had to cancel | 0 | 0 | 0 |
| Completion leg (marketable-limit, same plan, same run id) | 70 orders, 09:40:52–09:43:09 | 92 orders, 09:36:10–09:39:19 | 87 orders, 09:36:24–09:41:42 |
| Tier anchor refreshed after completion | $120,819 → $189,878 | $34,276 → $142,306 | $173,262 → $206,673 |

The bot's side behaved as designed on every item: due-check, order types
(whole shares, deterministic client order ids), submission 22 minutes
before the venue's 09:28 cutoff, one finalize pass, completion on the
morning's plan without re-planning. The failure is entirely on the
venue's side: orders went `accepted` → `expired`.

On Oct 28 the completion started five minutes later than on the other
days because the three slots run one after another and the two control
slots rebalanced first.

## 3. Metric 2 — auction fill rate (the metric that decides)

Anchor-priced as pre-declared: shares executed × previous official close
over shares submitted × previous official close, from journal rows.

| Day | Side | Orders | Submitted | Filled | Fill rate |
|---|---|---|---|---|---|
| Oct 28 | buys (limit-on-open) | 49 | $82,691 | $599 | 0.72% |
| | sells (market-on-open) | 16 | $19,488 | $753 | 3.86% |
| | **all** | 65 | $102,179 | $1,352 | **1.32%** |
| Nov 27 | buys (limit-on-open) | 73 | $112,537 | $1,463 | 1.30% |
| | sells (market-on-open) | 14 | $4,198 | $0 | 0.00% |
| | **all** | 87 | $116,735 | $1,463 | **1.25%** |
| Dec 28 | buys (limit-on-open) | 48 | $79,162 | $11,460 | 14.48% |
| | sells (market-on-open) | 37 | $51,273 | $2,371 | 4.62% |
| | **all** | 85 | $130,435 | $13,831 | **10.60%** |

Share of the slot's executed rebalance notional that was done in the
auction: 1.4%, 1.4%, 12.5% from journal rows (1.3%, 1.1%, 9.7% from
broker records, which include completion fills the journal recorded as
unconfirmed — section 8, item 4).

Amendment 1 stated that "sells fill at the open in full". On this venue
that was false: market-on-open sells filled 3.9%, 0.0% and 4.6%.

## 4. Metric 1 — cost versus the open

Two reference opens are reported, as amendment 2 requires: "journal" is
the reference stored on each row at the time (the bot's panel for
auction rows, the Alpaca IEX snapshot for marketable-limit rows);
"official" re-prices every row against the official daily open.

### Day 1 (Oct 28) — the only day with same-day controls

| Leg | Side | Fills | Notional | Journal bp | Official bp |
|---|---|---|---|---|---|
| Process, auction rows | all | 4 | $1,364 | −124.0 | +32.4 |
| Process, completion rows | all | 59 | $94,816 | −0.8 | +1.9 |
| **Process, combined** | buy | 47 | $78,077 | +5.1 | +5.2 |
| | sell | 16 | $18,104 | −35.4 | −10.1 |
| | **all** | 63 | $96,181 | **−2.6** | **+2.3** |
| Control, primary | all | 52 | $94,964 | +46.3 | +51.6 |
| Control, Candidate X | all | 45 | $90,756 | +7.0 | +17.4 |
| **Controls, combined** | buy | 72 | $132,802 | +6.7 | +9.1 |
| | sell | 25 | $52,918 | +78.5 | +99.6 |
| | **all** | 97 | $185,720 | **+27.1** | **+34.9** |

The process slot's combined cost was 29.7 bp/side (journal) or 32.6
bp/side (official) lower than the controls'. **This gap is not an
auction effect.** 98.6% of the process slot's executed notional went
through the same marketable-limit mechanism as the controls, about three
to five minutes later (09:41 against 09:38 and 09:35). The gap is the
market's movement between those times. The broker-record cross-check
shows the same pattern (process −16.3, controls +38.5).

### Days 2 and 3 — no same-day control

| Day | Leg | Fills | Notional | Journal bp | Official bp |
|---|---|---|---|---|---|
| Nov 27 | Process, auction rows | 3 | $1,467 | +190.9 | +35.8 |
| | Process, completion rows | 78 | $101,133 | −22.6 | −19.7 |
| | **Process, combined** | 81 | $102,600 | **−19.5** | **−18.9** |
| Dec 28 | Process, auction rows | 11 | $13,856 | +67.0 | +38.5 |
| | Process, completion rows | 72 | $96,601 | +10.0 | +16.3 |
| | **Process, combined** | 83 | $110,457 | **+17.1** | **+19.1** |

The control slots did not rebalance on Nov 27 or Dec 28 (section 8,
item 1), so the comparison the pre-registration asks for cannot be made
on those days.

## 5. Metric 3 — residual completion cost

Cost versus the open of the completion rows alone:

| Day | Journal bp | Official bp | Broker records, official bp |
|---|---|---|---|
| Oct 28 | −0.8 | +1.9 | −17.0 |
| Nov 27 | −22.6 | −19.7 | −29.3 |
| Dec 28 | +10.0 | +16.3 | +11.8 |

Because the auction filled almost nothing, the "residual" completion was
in practice the whole rebalance, executed a few minutes later than a
normal run.

## 6. Rule evaluation

| Clause | Oct 28 | Nov 27 | Dec 28 | Result |
|---|---|---|---|---|
| ADOPT needs fill rate ≥ 85% | 1.3% ✗ | 1.3% ✗ | 10.6% ✗ | fails on 3 of 3 |
| ADOPT needs combined cost ≥ 15 bp/side below controls | yes (−32.6) | no control | no control | 1 of 3 at most |
| **ADOPT (both, on ≥ 2 of 3 days)** | | | | **not met** |
| **REVERT if fill rate < 70% on 2 of 3 days** | yes | yes | yes | **met, 3 of 3** |
| REVERT if combined cost above controls on 2 of 3 days | no | no control | no control | not met |
| Extend (otherwise) | | | | not applicable |

The decision rests only on the fill-rate clause, which needs no controls
and is unambiguous under either price basis.

## 7. Why this says nothing about real opening auctions

Three observations from the broker's own order records:

1. Market-on-open sells went unfilled: 14 of 16, 14 of 14 and 33 of 37
   received no fill at all. In a real opening cross a market-on-open
   order in a liquid S&P 500 stock executes in full at the opening
   price.
2. The fills that did happen were not at the official open. Of the 18
   auction orders that received any fill, 1 printed at the official open
   and 4 printed outside the stock's official high–low range for the
   whole day. Measured against the official open, the auction fills cost
   +32.4, +35.8 and +38.5 bp/side — a real auction fill costs zero by
   construction.
3. Fill sizes were odd fragments (1 of 6 shares, 2 of 25, 2 of 35).

The reading that fits all three — an inference, not something Alpaca
documents here — is that the paper venue matches on-open orders against
its own quote feed in the first seconds of trading and expires the
rest, instead of simulating the exchange's opening cross.

The pre-registration disclosed a paper-realism risk in the opposite
direction (every order filling at exactly the open). The actual artefact
was the reverse, and it is just as disqualifying: the measurement
contains no information about auction execution quality.

## 8. Deviations from the pre-registration, and limits

1. **Same-day controls exist only on day 1.** The control slots left the
   shared 21-day cycle after Oct 30: tier stops fired on all three slots
   that morning (section 10.2), the daily gate then scaled the two gated
   slots to almost flat, which clears their rebalance clock, and they
   re-entered through full rebalances on Nov 9 (primary) and Nov 10
   (Candidate X). Their next rebalances fell on Dec 8 and Dec 9. The cost
   clauses of the rule are therefore not evaluable on days 2 and 3.
2. **The day-1 verification was not done on time.** The check scheduled
   for Oct 28 could not read the live system because the Railway login
   had expired that day, and it was not repeated until Dec 29. The
   fill-rate failure was visible in the slot state from 09:41 on Oct 28.
   The frozen rule would not have allowed an earlier revert (it needs two
   of three days), but two further auction days ran without anyone
   knowing the venue could not support the test.
3. **Reference opens.** The journal's reference for auction rows was the
   bot's panel fetched at 09:36–09:41, a provisional value that differed
   from the final official open by more than 100 bp on some names; this
   is why the journal figure for the few auction fills (−124, +191, +67)
   differs so much from the official one. Official opens are Yahoo daily
   bars without dividend adjustment. Two corrections: SNDK rows before
   its 8-for-1 split are scaled by 8; TECH uses Alpaca IEX daily bars
   because the stock was delisted on Dec 2 and Yahoo no longer serves it.
   Two TECH fills on the control slots' off-cycle dates have no official
   open and drop out of the "official" column in section 9 only.
4. **The journal under-records completion fills.** 12, 16 and 24
   completion orders were journalled as unconfirmed and most filled
   later. Journal-confirmed fills were 83.9%, 78.3% and 74.6% of planned
   completion notional; broker-filled notional was 93.8%, 101.1% and
   99.2%. The pre-declared metrics use journal rows; the broker-record
   cross-check is shown next to them and leads to the same decision.
5. **Paper-simulation caveat**, in the unexpected direction (section 7).

## 9. Descriptive: how large is the drift the auction was meant to remove?

Not a pre-declared metric; post-hoc and descriptive. Open-to-fill cost of
marketable-limit execution on the nine slot-days in this window, official
basis:

| Day | Slot | Notional | Official bp |
|---|---|---|---|
| Oct 28 | primary | $94,964 | +51.6 |
| Oct 28 | Candidate X | $90,756 | +17.4 |
| Oct 28 | process (completion) | $94,816 | +1.9 |
| Nov 9 | primary | $38,076 | +61.3 |
| Nov 10 | Candidate X | $36,032 | −19.4 |
| Nov 27 | process (completion) | $101,133 | −19.7 |
| Dec 8 | primary | $87,313 | +8.7 |
| Dec 9 | Candidate X | $102,408 | +46.7 |
| Dec 28 | process (completion) | $96,601 | +16.3 |

Notional-weighted mean +18.1 bp/side; simple mean +18.3, standard
deviation 29.6, range −19.7 to +61.3. The drift is positive on average
but varies widely from day to day, and nine observations do not pin it
down. The pre-registration's motivating figure (+72 / +119 / +9 on buys
on Sep 29) was at the high end of what has been seen since.

## 10. Other findings from the verification

These are not part of the AUCTION1 decision. They are recorded here
because the verification surfaced them and several affect the live
system now.

### 10.1 Stop-loss anchors have been wrong since the Dec 3 close (live, unresolved)

TECH (Bio-Techne) was acquired for $73.00 cash per share, effective
2026-12-02 (Alpaca corporate-actions feed). The stock was halted on
Dec 2 and is `inactive` and untradable since Dec 3. The paper accounts
never received the cash. They still show the shares, marked at $72.99:

| | primary | Candidate X | process |
|---|---|---|---|
| TECH shares | 120.21 | 163.24 | 264.30 |
| Marked value | $8,774 | $11,915 | $19,292 |
| Share of account equity | 12.9% | 14.1% | 21.1% |

From the Dec 3 close the broker's previous-close equity (`last_equity`)
leaves this position out, while live `equity` still includes it. The
Dec 3 closing equity was $70,061 / $86,292 / $89,813; the next morning's
anchors were $61,287 / $74,374 / $70,521. The differences equal the TECH
values to within $4.

The stop scanner measures the day's drawdown as `equity / last_equity −
1`. Since Dec 4 it has therefore seen every session as roughly +15%,
+17% and +27% before any market move. With the Dec 29 figures, Tier 1
(−8%) would need a true one-session loss of about −20%, −21% and −28%.
**The tier stops have been effectively switched off on all three slots
for 17 sessions and still are.**

No stop was missed in that time. On 5-minute equity data the worst true
session was Dec 10: −5.4%, −5.3% and −7.0% (process), all short of −8%.
The process slot should have logged a near-miss warning that day and did
not.

Side effects of the same cause: the dashboard shows a day gain of
+16% to +29% every day; the daily gate pass and every rebalance try to
trade TECH and fail; the process slot carries the unsellable position on
top of its 2x book, and its paper margin requirement ($109,867) exceeds
its equity ($91,300) because an inactive asset is not marginable. The
daily gate itself is not affected: its drawdown is computed from prices
and weights, not from account equity. The 35 invariant checks do not
cover this case and still pass.

### 10.2 On Oct 30 the tier stops fired and sold about twice what the rule asks

On Oct 30 the three accounts opened 8–9% below the previous close. Tier 1
fired at 09:30 on the primary
(−9.06%) and the process slot (−8.96%), and at 09:31 on Candidate X
(−8.15%). The validated rule sells 40% of the morning book once.

| | primary | Candidate X | process |
|---|---|---|---|
| Morning book | $136,761 | $177,582 | $173,493 |
| Rule: sell 40% | $54,705 | $71,033 | $69,397 |
| Actually sold by 09:37 (tier passes, plus the 09:35 gate cut on the gated slots) | $129,224 | $136,325 | $132,290 |
| Share of the book sold | 94% | 77% | 76% |
| Book left, as a multiple of equity | 0.11x | 0.47x | 0.50x |

Two mechanisms, both visible order by order in the broker records:

- The market sells sent in the first seconds of the session took a
  median of 77–173 seconds to fill (up to 242 seconds). The scanner
  re-reads positions every 60 seconds, still saw the unsold quantity,
  and sold the same excess again — two passes on the process slot,
  three on the primary, two on Candidate X.
- On the two gated slots, the 09:35 gate pass then re-anchored the
  "morning book" to the already-cut book ($12,510 and $68,469). The next
  scanner tick applied "60% of the morning book" to that smaller base
  and cut another 40%.

Consequences: the process slot stayed at about 0.5x until its Nov 27
rebalance (tier cuts are sticky until the next rebalance; its book
before that rebalance was $34,276). The gated slots were scaled further
by the daily gate until they were almost flat on Nov 6, and re-entered
on Nov 9 and Nov 10. The market kept falling in early November (the
gate's book drawdown went from about −14% on Oct 30 to −24% for the
primary on Nov 5 and −29% for Candidate X on Nov 6), so the over-sale
reduced losses this time. That was an accident of the
path, not the validated behaviour; in a rebound it would have cost the
same amount. The defect is still in the live code.

The process slot also had a correct, single-pass Tier 1 on Oct 16 (sold
37.8% at −8.07%).

### 10.3 A badly filled rebalance becomes a month-long exposure cap

Candidate X's Nov 10 rebalance ran into broker rate limits (HTTP 429);
the journal recorded a 49% fill rate with 35 orders unconfirmed. The next
gate pass recorded the shortfall as a floor of 0.59 that stays until the
following rebalance. From Nov 11 to Dec 8 Candidate X's exposure was
0.59 × whatever the gate allowed (for example gate 0.61 → target 0.36 on
Dec 3). The backtest has no such cap. This is the reconciliation shipped
on Oct 15 working as written; whether a transient order-entry failure
should cap exposure for a full cycle is a design question.

### 10.4 The paper venue books corporate actions late, or not at all

Besides TECH: SNDK split 8-for-1 effective Nov 20 (Yahoo); the paper
venue booked the split on Nov 30. In between it valued the old share
counts at the new price, understating equity by about $510–$800 per
account (0.7–1.0%), and the process slot's Nov 27 exit sold its SNDK at
one eighth of its value (made whole when the split was booked).

### 10.5 One stock was given 12.7% of the book

The Nov 27 plan gave TECH a weight of 12.66% of the unlevered book
(rank 1; most names 0.7–1.8%), which is why the frozen position is so
large. TECH had traded pinned just under the $73 offer price since at
least Nov 9, so its volatility was near zero; the weight is consistent
with inverse-volatility sizing scaling up a stock whose volatility had
collapsed. No per-name cap stopped it.

### 10.6 Completion-leg execution quality

At the 120-second timeout 14, 43 and 68 completion orders were still
unfilled. The burst of cancel-and-replace calls that follows ran into
HTTP 429 on Oct 28 and Nov 27 and into "quantity held for orders"
rejections on Dec 28, which is what left orders unconfirmed. The bot
reported plan-based fill rates of 84.1%, 77.5% and 63.0%; at 09:41 on
Dec 28 it reported gross at 115.7% of target (2.31x) because exits were
still pending and TECH counts in the book. By the close the pending
orders had filled; on Dec 29 the book without TECH is 1.98x equity. One
unintended position remains (BRO, $956).

## 11. Follow-ups that need an owner decision

1. Apply the REVERT (config migration setting `combo_v2_process` back to
   `marketable_limit`, manifest pin, OPS_LOG entry, calendar item
   resolved).
2. Restore the stop anchors: measure the session drawdown like for like
   when the account holds an untradable position, keep such positions
   out of order plans, and add an invariant that fails when live equity
   and previous-close equity disagree by more than a market move can
   explain.
3. Stop the tier re-fire: net unfilled sell orders out of the excess
   before selling again, and do not re-apply a tier that already fired
   in the session after the morning book is re-anchored.
4. Decide whether a rebalance shortfall should cap exposure until the
   next rebalance (10.3), and whether a per-name weight cap is wanted
   (10.5).
5. The real-money question stays open. It can only be tested on a venue
   that simulates the opening cross, or with real money at small size.
   The existing code path stays in the repository, dark, for that.
