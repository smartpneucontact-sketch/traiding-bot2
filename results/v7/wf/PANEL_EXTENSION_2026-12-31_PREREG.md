# Panel extension for the 2027 selection — rule fixed BEFORE any scoring

Written 2027-01-01, before a single bar is fetched and before any score
for the 2027 leg exists. Committed on its own so the order is provable.

## Why this is needed

`process_spec_v2.json` (sha `162bdb25…`) scores every pool name on "all
history to date" at the Dec-31 cutoff. The frozen input panel
`data_cache.pkl` (sha256 `53d148f1…e5c0`) ends on 2026-03-27. Run as it
stands, the 2026-12-31 selection would silently ignore the last nine
months. The spec says nothing about how the panel reaches the cutoff; the
selection file only records which panel was used. This note fixes the
one procedure that will be used. Nothing in the spec changes: same pool,
same metric, same engine settings, k=3, equal blend, leverage 2.0.

## Rule: append only, history frozen

1. **History is not touched.** Every value of the frozen panel (five
   fields, 1,040 tickers, 22 macro series, 2016-04-01..2026-03-27) stays
   bit-identical in the extended panel. Checked with an exact comparison
   before scoring; a single differing cell stops the run.
2. **Universe is not touched.** Exactly the frozen panel's 1,040 tickers
   and 22 macro series. No name is added. The sector map is reused as is.
3. **Source.** Yahoo via yfinance, `auto_adjust=True`, daily bars — the
   source and setting the frozen bars were downloaded with (2026-03-28,
   Trading bot 6 `scripts/download_yfinance.py`). Macro symbols as there
   (`VIX` = `^VIX`, `SP500` = `^GSPC`). Fetch window 2026-02-02 to
   2026-12-31, in batches of 50; symbols that return nothing are retried
   singly, up to three passes.
4. **Splice.** Adjusted prices fetched today differ from the frozen ones
   by a constant factor per ticker (dividends and splits after March).
   For each ticker: take its last 10 frozen bars that also exist in the
   fetch (at least 5 required); price factor `f` = median of
   frozen close / fetched close over them; volume factor `g` = median of
   frozen volume / fetched volume over those of them where both are
   positive (`g` = 1 when there are fewer than 3). Appended bars are the
   fetched bars dated after 2026-03-27, with open/high/low/close × `f`
   and volume × `g`.
5. **Splice gate.** If any of those ratios differs from `f` by more than
   0.2%, or there are fewer than 5 common bars, the ticker is NOT
   extended: its series ends where the frozen panel ends. No manual
   repair, no substitute symbol, no renamed-ticker mapping.
6. **Names that stop trading.** A ticker whose fetched bars end before
   2026-12-31 keeps what exists and is empty afterwards. No terminal
   return is invented. The engine's default applies (a held position
   earns zero from its last bar until the strategy's next rebalance drops
   it).
7. **Outlier rule, point in time.** The frozen panel was built with the
   loader's full-window rule (a single |daily close-to-close return|
   above 80% removes the ticker altogether). Applying that to new bars
   would delete names from the past, so for appended bars the loader's
   point-in-time variant is used: the series is cut before the first
   appended bar that moves more than 80% from the previous close.
8. **Calendar.** Appended dates are the sessions present in the fetched
   SPY series after 2026-03-27 and up to 2026-12-31.
9. **Macro series** are spliced the same way on their close. A macro
   series that fails the gate or does not reach 2026-12-31 stops the run.
10. **Stop condition.** If more than 31 tickers (3% of 1,040) are left
    unextended by rule 5, the run stops before scoring and the cause is
    examined. Any change to this rule is a dated addendum to this file,
    committed before scoring.

## Code changes that go with it (no change to any strategy)

- `panel_extend.py` (new): fetch, splice, checks, manifest, writes
  `data_cache_2026-12-31.pkl` next to the frozen file. The frozen file is
  never opened for writing.
- `exp_lib.py`: the panel file can be named through the environment
  variable `WF_PANEL_FILE`; unset, behaviour is unchanged. Weight frames
  built on a non-default panel are cached in their own folder keyed by
  the panel's sha256, so a frame built on the frozen panel can never be
  served for the extended one.
- `wf_select.py`: records the panel actually used, the frozen panel it
  extends and the extension manifest; refuses to select when the panel
  ends more than four days before the cutoff.
- `strategies.py`, `strategies_v2.py`, `ensemble.py`: untouched. Their
  hash must still be `d96673b28e`, the one sealed in `selection_2026.json`.

## Checks before scoring (none of them looks at a score)

- Exact identity of the history (rule 1).
- Counts: extended to 2026-12-31, ended early, unextended and why, cut by
  the outlier rule; spread of `f` and `g`.
- Sanity of the appended window: the extended SPY, QQQ and IWM closes of
  2026-12-30, taken back to quoted prices, against the closes the live
  bot logged from its own download on 2026-12-31 (729.61 / 669.63 /
  262.45); equal-weight universe return against IWM over the window.
- Weight frames of all 21 pool names built on the extended panel equal
  the frames cached from the frozen panel on every decision date up to
  2026-03-27 (tolerance 1e-10, the spec's own). A difference means the
  extension changed the past and stops the run.

## Then, once

`WF_PANEL_FILE=data_cache_2026-12-31.pkl python wf_select.py --spec
results/v7/wf/process_spec_v2.json --cutoff 2026-12-31`. Scores are
ledgered under `wf_score_v2`. `selection_2027.json` is written once and
never rewritten; `wf_select.py` refuses a second run.

## Known limits, accepted

- The universe stays the survivors-only snapshot of March 2026. Names
  that entered the index since are absent; names Yahoo no longer serves
  end in March instead of on their real last day (typically missing an
  acquisition premium).
- Renamed tickers are treated as ended.
- Appended prices carry reinvested dividends on the frozen basis, so
  they differ from quoted prices by the dividend factor. Returns are the
  adjusted returns; every pool strategy works on returns, rolling highs
  and ranks of one consistent series.
- Yahoo's data for the appended window is a single fetch on 2027-01-01.
  The raw fetch and its sha256 are kept locally; data files are not
  committed (repo convention), the manifest is.

---

## Addendum 1 — 2027-01-01, before any scoring

Written after the fetch and the first build attempt, which stopped on
rules 9 and 10 exactly as intended. At this point no score for the 2027
leg exists: there is no `results/v7/trials/wf_score_v2.csv`, no
`results/v7/wf/scores_v2.csv`, no weight frame built on an extended
panel, and no extended panel file. What was looked at is price data
only.

### What stopped the run

57 tickers unextended (limit 31) and 7 macro series failing the gate:

- 13 tickers Yahoo serves nothing for, 15 it serves one stray bar or a
  later symbol's bars for. These 28 left the market or changed symbol
  between April and December (EA, KVUE, HOLX, EXAS, TECH, …). They end
  with the frozen panel, as rule 5 and the known limits say. Unchanged.
- 29 series (22 tickers, 7 sector ETFs that are also macro series)
  failed the splice gate. **Cause, established for all 29:** each has
  exactly one step in its frozen/fetched price ratio, downward, dated
  2026-03-23 to 2026-03-27, and each step equals — to three decimals —
  a cash dividend that went ex on that very date (MO 1.648%, BBY 1.5%,
  XLU 0.694%, …; SOXS and TZA after undoing their later 1:10 reverse
  split). The frozen bars were downloaded on 2026-03-28, when Yahoo had
  not yet worked the last week's dividends into its adjusted prices.
  There is no step anywhere else in the overlap back to 2026-02-02.

So the gate of rule 5 was refusing series for a property of the frozen
download, not for bad data. And rule 4's factor — a median over ten
bars — was slightly wrong for every series with such a step that stayed
under the gate (QQQ, XLK, XLY, XLC, XLI and small payers): it sat
between the two ratio levels and would have put a spurious move of up
to half the dividend on the first appended day.

### Rules 4 and 5 as amended (everything else stands)

4′. **Splice factor.** `f` = frozen close / fetched close **on the
    ticker's last frozen bar**, i.e. the appended bars are chain-linked
    to the frozen series at the point where it ends. That bar must exist
    in the fetch, and at least 5 of the last 10 frozen bars must. The
    volume factor `g` is unchanged (median over those bars).
5′. **Splice gate.** Over the price ratios of those last 10 bars, in
    date order, every change from one bar to the next must be within
    ±0.05%, except that **one** drop of at most 5% is allowed (a cash
    dividend not yet in the frozen prices). A rise above 0.05%, a drop
    above 5%, or a second drop: not extended, as before.

The stop condition of rule 10 (more than 31 unextended) and rule 9
(every macro series must extend to 2026-12-31) are unchanged and are
applied to the rebuilt panel.

### Also recorded

- Rule 1 is checked on values: every frozen cell exactly equal, empty
  cells in the same places, same dates and index type, same columns in
  the same order. Volume columns that the frozen panel stores as
  integers are stored as floats in the extended panel, because a column
  that may end must be able to hold an empty cell; every such integer is
  below 2^53, so the values are exactly equal. The count is written to
  the manifest.
- One series was cut by rule 7: MRNA, before 2026-08-19.
- The frozen panel therefore books those late-March dividends as price
  losses on their ex-dates (0.1%–1.7%, one day, 29 series plus smaller
  ones). That is a property of the frozen record and stays.

---

## Addendum 2 — 2027-01-01, before any scoring

The panel was rebuilt under addendum 1 and passed rules 1, 9 and 10:
192 sessions appended (2026-03-30..2026-12-31); 1,011 tickers extended
to the last session, 1 cut by rule 7 (MRNA, a real +177% day on
2026-08-19), 28 unextended (13 not served, 15 one stray bar); all 22
macro series extended; 52 series chain-linked across a late-March
dividend; extended panel sha256 `13bd66e3…a952`. Quoted SPY / QQQ / IWM
closes of 2026-12-30 recovered from the extended panel equal the bot's
logged closes to the cent. Still no score exists.

### Result of the weight-frame check

20 of the 21 pool names: the frame built on the extended panel equals
the frame cached from the frozen panel on every decision date up to
2026-03-27, exactly (largest difference 0). That also shows the
integer-to-float storage of volume changes nothing.

One name differs, on two dates: `calendar_tom`, 2026-03-25 and
2026-03-26. By the wording above that stops the run, so the cause was
examined before going on. `calendar_tom` holds on "the last 3 trading
days of each month", taken from the dates present in the panel. The
frozen panel ends on 2026-03-27, so it took 03-25, 03-26 and 03-27 for
March's last three days. March's real last three sessions are 03-27,
03-30 and 03-31, which is what the extended panel gives. The frozen
frame's two days are an artifact of where that panel stops; the
extended frame is the strategy as defined. The extension did not change
the past — no price before 2026-03-28 differs (rule 1).

The extended panel ends on 2026-12-31, which is a month end, so the
same artifact does not exist at the cutoff.

### What follows

- The check's pass condition is stated precisely: exact equality on
  every decision date up to 2026-03-27 for all 21 names, except
  `calendar_tom` on 2026-03-25 and 2026-03-26, where the frozen frame
  is the artifact. Met.
- Scoring uses the extended-panel frames for all 21 names, as planned.
  No rule changes. `calendar_tom` ranked 14th of 21 in the 2026 leg
  (Sharpe 0.74 against 1.02 for the third pick).
- For the record, not acted on: the frozen evaluation therefore carries
  the same end-of-panel artifact in `calendar_tom`'s last two days.
