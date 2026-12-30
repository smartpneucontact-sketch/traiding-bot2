"""Intraday cut-loss scanner — runs every minute during market hours.

Three stop layers, applied in order per slot every 60s:

  1. Portfolio-level **soft tiered** stop (replaces the legacy hard
     "liquidate all at -3% DD" rule):
       Tier 1 (DD ≤ pstop):       scale to 60% of the DAY-START gross book
       Tier 2 (DD ≤ pstop·5/3):   scale to 30% of the DAY-START gross book
       Tier 3 (DD ≤ pstop·7/3):   liquidate to 0% + trip flag
     Tier targets are fractions of the MORNING book (the validated
     `validation/stop_grid.py` TIER_F={1:0.6, 2:0.3, 3:0.0} semantics),
     NOT of current equity: on 2026-07-15 the old `equity × f` target
     over-sold a ~$150k gross book against ~$79k equity at the Tier-1
     trigger — ~$98k sold where the validated rule sells ~$60k.
     `pstop` is the configured `cutloss_portfolio_stop` scaled by
     `target_leverage` (unless `cutloss_scale_by_leverage=False`), so the
     thresholds keep their *underlying-move* meaning at any leverage —
     a -3% configured stop trips at -6% levered equity on a 2x book.
     After Tier 3, re-entry waits `cutloss_reentry_delay_days` trading
     days (the 2026-06-05 cascade re-bought the full book the very next
     morning and was stopped out again the day after).

  2. Per-position **hard stop**: sell if down `cutloss_hard_stop`%
     from average entry price.

  3. Per-position **trailing stop**: sell if down `cutloss_trailing_stop`%
     from the position's peak price since entry.

After hard/trailing stops fire, `_redistribute_after_cutloss` replaces
sold positions with the model's next-best picks, sized from the actual
stop-sale proceeds and capped at each name's own target weight (the
2026-06-10 incident put 30% of equity into one stock because sizing
used the account's whole cash pile / a shrinking divisor). Names already
stopped out today are never re-bought the same day. The "topup" pattern
(adding freed cash pro-rata to surviving positions, which caused the
2026-05-01 / 2026-05-07 redistribute death spirals) remains removed —
leftover cash sits as cash until the next scheduled rebalance.

State (peak prices, daily equity + book anchors, trip flag, today's
stop-sales, re-entry cool-down) is persisted per-slot in `mc.state_path`
so it survives Railway redeploys.
"""

from __future__ import annotations

import hashlib
import json
import time
from datetime import date, datetime, timedelta, timezone
from typing import TYPE_CHECKING

from core.alpaca import _to_alpaca_symbol, alpaca_request, fetch_snapshots
from core.config import get_active_models
from core.journal import TradeJournal, TradeRecord
from core.logging_setup import get_cutloss_logger
from core.market import is_market_open
from core.orders import poll_order_status
from core.state import load_state, rebalance_trading, save_state, state_lock

# stop_grid.py TIER_F — the validated tier targets as fractions of the
# DAY-START gross book. Lifted to a module constant (2026-08-30) so the
# spec-manifest invariant checker (core/invariants.py) can verify the
# value the scanner actually trades with. Tier 3 is the full liquidation.
TIER_FRACTIONS = {1: 0.60, 2: 0.30, 3: 0.0}

# ── Session-baseline consistency (2026-12-29) ───────────────────────────
# The session drawdown is `equity / last_equity - 1`. Alpaca's `last_equity`
# silently LEAVES OUT a position whose asset has gone inactive, while the
# live `equity` keeps counting it at its last price. TECH (cash merger at
# $73, effective 2026-12-02, never booked on paper) sat frozen in all three
# accounts from 2026-12-03: every session then started +15% / +17% / +27%
# "up", so Tier 1 needed a true one-day loss of about -20% / -21% / -28%
# instead of -8%. Seventeen sessions ran like that before it was noticed.
#
# At the session's first tick the scanner now checks the broker's own
# numbers against each other:
#     gap = (equity - last_equity) - sum(unrealized_intraday_pl)
# which is ~0 when `last_equity` and the positions describe the same book.
# A material gap is accepted only when it is explained by held positions
# whose asset the broker itself reports as not tradable (or by such
# positions disappearing overnight, i.e. the corporate action finally
# booked); the baseline then becomes `last_equity + that value`, like for
# like with `equity` — and never more than the gap the two books show. A
# gap nothing explains adds NOTHING (the baseline stays `last_equity` plus
# whatever part WAS verified) and is raised on /ready. A check that is not
# settled — a failed lookup, the lookup budget spent, or no explanation at
# all (the two broker reads are a moment apart) — is repeated on the next
# ticks. Across those looks a name the broker confirmed as not tradable
# stays confirmed and the correction never shrinks; and the looks stop as
# soon as the account's holdings change (an order filled): from then on
# `equity` carries realized intraday P&L that the positions no longer show,
# so the two books cannot be compared any more that day.
_ANCHOR_GAP_TOL_FRAC = 0.005      # |gap| within 0.5% of last_equity = consistent
_ANCHOR_GAP_TOL_MIN_USD = 50.0
_ANCHOR_EXPLAIN_REL = 0.25        # gap must match the frozen value within 25%
ANCHOR_GAP_ALARM_FRAC = 0.02      # unaccounted part above 2% → /ready problem
_ANCHOR_MAX_ASSET_LOOKUPS = 8     # per attempt (each <= _ANCHOR_LOOKUP_TIMEOUT_S)
_ANCHOR_LOOKUP_TIMEOUT_S = 4.0
_ANCHOR_LOOKUP_BUDGET_S = 12.0    # the scanner holds the state lock meanwhile
_ANCHOR_MAX_ATTEMPTS = 5          # ticks an unsettled check is repeated
# The one look taken ACROSS a trade (first_gap) is never confirmed by a
# second measurement: it only corrects the baseline by this many
# tolerances or more (4 x 0.5% = the 2% alarm level).
_ANCHOR_STALE_MIN_TOLS = 4.0

# ── One scaling per tier crossing (2026-12-29) ──────────────────────────
# 2026-10-30: the accounts opened 8-9% down, Tier 1 fired at 09:30, and the
# market sells took 77-173s (max 242s) to fill. Each 60s tick recomputed
# the excess from positions that had not shrunk yet and sold it again (3
# passes on the primary, 2 on the others); on the gated slots the 09:35
# gate pass then re-anchored the day book to the already-cut book and the
# next tick cut another 40%. The rule sells 40% of the morning book; 94% /
# 77% / 76% was sold. Now: sells still working at the venue are netted out
# of the book before any further pass, a tier level acts once per session,
# a gate scale rescales the morning anchor instead of replacing it, and
# Tier 1/2 are held while the slot's own rebalance is trading
# (core.state.rebalance_trading).
_TIER_MAX_PASSES = 3              # sell passes per tier level per session
_TIER_DONE_TOL_FRAC = 0.02        # top-up only above 2% of the day-start book
_TIER_BLIND_WINDOW_S = 300.0      # same-level blind re-sell barred this long
                                  # after a pass; a level's own sells are
                                  # considered settled (or stuck) after it
_TIER_INFLIGHT_EPS_USD = 25.0     # below this nothing is "in flight"

if TYPE_CHECKING:
    from core.config import ModelConfig


# A single lock serialises read-modify-write windows on the state file —
# shared with the daily pipeline via core.state so a 9:35 ET rebalance
# can't clobber scanner-written keys. The old name is kept because
# pipeline.py re-exports it.
_cutloss_state_lock = state_lock


def _effective_portfolio_stop(mc: "ModelConfig") -> float | None:
    """Tier-1 threshold on *levered* equity drawdown, in negative percent.
    None means the portfolio stop is disabled.

    The configured `cutloss_portfolio_stop` is expressed as an underlying
    market move (the v7-era tuning assumed a ~1x book). On a levered book
    the same underlying move produces `leverage`× the equity drawdown, so
    the equity-space threshold is scaled by `target_leverage` unless the
    slot opts out via `cutloss_scale_by_leverage=False`.

    Sign-safe: a positive configured value is treated as its negative (a
    positive threshold would otherwise liquidate on every scan); 0/None
    disables the tiers.
    """
    raw = getattr(mc, "cutloss_portfolio_stop", None)
    if not raw:
        return None
    pstop = -abs(float(raw))
    if getattr(mc, "cutloss_scale_by_leverage", True):
        pstop *= max(1.0, float(getattr(mc, "target_leverage", 1.0) or 1.0))
    return pstop


class _DebugTickLogger:
    """Proxy that demotes `.info()` to `.debug()`.

    Used for the routine positions/account fetches the 60s scan makes on
    every tick, so a no-action scan writes nothing at INFO (apscheduler
    already logs the job firing). Triggers, tier events, warnings and
    errors keep their real levels — only `.info` is demoted.
    """

    def __init__(self, logger):
        self._logger = logger

    def info(self, *args, **kwargs):
        self._logger.debug(*args, **kwargs)

    def __getattr__(self, name):
        return getattr(self._logger, name)


def _add_trading_days(start_iso: str, n: int) -> str:
    """ISO date `n` Mon–Fri days after `start_iso` (holidays not subtracted,
    matching core.state.trading_days_between — overshooting is harmless)."""
    d = date.fromisoformat(start_iso[:10])
    added = 0
    while added < n:
        d += timedelta(days=1)
        if d.weekday() < 5:
            added += 1
    return d.isoformat()


def _num(v) -> float | None:
    """float(v), or None for a missing / unparseable / non-finite value."""
    try:
        x = float(v)
    except (TypeError, ValueError, OverflowError):
        return None
    if x != x or x in (float("inf"), float("-inf")):
        return None
    return x


def _pos_mv(p: dict) -> float:
    return _num((p or {}).get("market_value")) or 0.0


def _holdings_fingerprint(positions) -> str:
    """What the account holds — symbols and share counts — as a short
    string: two reads give the same string exactly when no position's
    quantity changed between them, i.e. nothing filled. Prices do not
    enter. "" when it cannot be computed (compares equal: no effect)."""
    try:
        rows = sorted((str(p.get("symbol")), round(float(p.get("qty") or 0.0), 6))
                      for p in positions or [])
        return hashlib.sha1(json.dumps(rows).encode()).hexdigest()[:16]
    except Exception:
        return ""


def frozen_symbols_today(state: dict | None,
                         today_iso: str | None = None) -> set[str]:
    """Alpaca-form symbols this session's baseline check found NOT TRADABLE
    at the broker (see _resolve_session_anchor). They cannot be sold, so
    they are left out of the tier book, of every sell loop, and of the
    daily gate pass's scale. Empty before the session's first scanner tick
    and for any other day's record. Never raises."""
    try:
        chk = (state or {}).get("cutloss_anchor_check") or {}
        if chk.get("date") != (today_iso or datetime.now().strftime("%Y-%m-%d")):
            return set()
        return {str(s) for s in (chk.get("frozen") or {})}
    except Exception:
        return set()


def frozen_positions_today(state: dict | None,
                           today_iso: str | None = None) -> dict[str, float]:
    """{Alpaca-form symbol: market value} of the positions this session's
    baseline check found not tradable (see frozen_symbols_today). Empty
    for any other day's record. Never raises."""
    try:
        chk = (state or {}).get("cutloss_anchor_check") or {}
        if chk.get("date") != (today_iso or datetime.now().strftime("%Y-%m-%d")):
            return {}
        return {str(s): float(v or 0.0)
                for s, v in (chk.get("frozen") or {}).items()}
    except Exception:
        return {}


def _frozen_value_today(state: dict | None, today_iso: str) -> float:
    return float(sum(frozen_positions_today(state, today_iso).values()))


def tier_pass_age_s(state: dict | None, now: datetime | None = None,
                    today_iso: str | None = None) -> float | None:
    """Seconds since today's last tier sell pass (any level), or None when
    there was none today / the record is unreadable. Never raises."""
    try:
        sess = (state or {}).get("cutloss_tier_session") or {}
        if sess.get("date") != (today_iso or datetime.now().strftime("%Y-%m-%d")):
            return None
        ts = sess.get("last_pass_ts")
        if not ts:
            return None
        lp = datetime.fromisoformat(str(ts))
        if lp.tzinfo is None:
            lp = lp.replace(tzinfo=timezone.utc)
        return ((now or datetime.now(timezone.utc)) - lp).total_seconds()
    except Exception:
        return None


def _asset_untradable(mc: "ModelConfig", symbol: str, logger=None) -> bool | None:
    """True when Alpaca reports the asset inactive / not tradable (or does
    not know it at all), False when it trades, None when the lookup itself
    failed. Short timeout on purpose: the caller holds the state lock."""
    try:
        import requests
        from core.alpaca import _make_alpaca_headers
        url = f"{mc.alpaca_base_url}/v2/assets/{_to_alpaca_symbol(symbol)}"
        resp = requests.get(url, headers=_make_alpaca_headers(mc),
                            timeout=_ANCHOR_LOOKUP_TIMEOUT_S)
        if resp.status_code == 404:
            return True
        if resp.status_code != 200:
            return None
        asset = resp.json() or {}
        return bool(asset.get("status") != "active"
                    or not asset.get("tradable", True))
    except Exception as e:
        if logger:
            logger.warning(f"[CUTLOSS] {mc.name}: asset lookup failed for "
                           f"{symbol}: {e}")
        return None


def _resolve_session_anchor(mc: "ModelConfig", acct: dict, positions: list,
                            prior_frozen: dict | None, logger,
                            lookup=None, cleared=None, verified=None,
                            first_gap: float | None = None) -> dict:
    """The session's drawdown baseline, checked against the broker's own
    position data (see the module constants for the 2026-12 incident).

    Returns a record:
      anchor        the baseline to measure the session drawdown from
      last_equity   the broker's previous-close equity
      gap           (equity - last_equity) - sum(unrealized_intraday_pl)
      status        "consistent"        gap within tolerance: last_equity
                    "explained"         gap = value of held positions the
                                        broker reports as not tradable:
                                        last_equity + that value
                    "explained_booked"  gap = value of positions frozen at
                                        the previous session that are gone
                                        (corporate action booked overnight)
                    "unexplained"       material gap, no verified cause:
                                        last_equity kept, raised on /ready
                    "lookup_failed"     an asset lookup failed and (part of)
                                        the gap is still open — the caller
                                        retries; whatever WAS verified is
                                        already in the anchor
                    "unchecked"         payload without intraday P&L
                    "no_baseline"       no usable last_equity
      frozen        {symbol: value} verified not tradable today
      added         dollars added to last_equity to form the anchor —
                    never more than gap + tolerance
      residual      what the check could not account for: gap minus the
                    value of the positions that explain it (negative when
                    the gap falls short of them) — the WHOLE gap when
                    nothing was added
      cleared       symbols the broker confirmed TRADABLE during this
                    session's attempts — a retry does not ask about them
                    again, so each attempt's lookup budget goes to names
                    not asked about yet
      verified      symbols the broker confirmed NOT tradable during this
                    session's attempts — a retry counts them without
                    asking again (a later failed lookup cannot un-verify
                    what the broker already said)

    `prior_frozen` is the previous session's `frozen` map; `cleared` and
    `verified` the previous attempt's lists (same session only). `lookup`
    is injectable for tests (defaults to the Alpaca asset endpoint).
    `first_gap` is the gap an earlier look of this session measured BEFORE
    the account traded: once orders have filled, `equity` carries realized
    intraday P&L that the positions no longer show, so the gap computed
    from today's two reads is no longer "what the broker left out". The
    caller passes it only for the one look described there; the names are
    still judged by the broker, today, and that look corrects the baseline
    only by _ANCHOR_STALE_MIN_TOLS tolerances or more (it cannot be
    confirmed by a second measurement). Never raises: on any internal
    error the caller falls back to last_equity.
    """
    lookup = lookup or _asset_untradable
    equity = _num((acct or {}).get("equity")) or 0.0
    last_equity = _num((acct or {}).get("last_equity")) or 0.0
    out: dict = {
        "status": "consistent",
        "anchor": last_equity if last_equity > 0 else equity,
        "last_equity": last_equity,
        "gap": None,
        "frozen": {},
        "frozen_value": 0.0,
        "added": 0.0,
    }
    if last_equity <= 0 or equity <= 0:
        out["status"] = "no_baseline"
        return out
    prior = {str(k): (_num(v) or 0.0) for k, v in (prior_frozen or {}).items()}
    cleared_now = {str(x) for x in (cleared or ())}
    verified_now = {str(x) for x in (verified or ())}
    known = set(prior) | verified_now      # stuck names known before this look
    out["cleared"] = sorted(cleared_now)
    out["verified"] = sorted(verified_now)

    def _done() -> dict:
        out["cleared"] = sorted(cleared_now)
        out["verified"] = sorted(verified_now)
        return out

    intraday = 0.0
    for p in positions or []:
        v = _num(p.get("unrealized_intraday_pl"))
        if v is None:
            # Not a full Alpaca position row — nothing to compare against.
            out["status"] = "unchecked"
            return out
        intraday += v
    gap = (equity - last_equity) - intraday
    if _num(first_gap) is not None:
        gap = float(_num(first_gap))
    tol = max(_ANCHOR_GAP_TOL_FRAC * last_equity, _ANCHOR_GAP_TOL_MIN_USD)
    out["gap"] = round(gap, 2)
    out["tolerance"] = round(tol, 2)

    def _unchanged(p: dict) -> bool:
        cur, prev = _num(p.get("current_price")), _num(p.get("lastday_price"))
        return (cur is not None and prev is not None and prev > 0
                and abs(cur - prev) <= 1e-9)

    held = {str(p.get("symbol")): p for p in positions or []}
    deadline = time.monotonic() + _ANCHOR_LOOKUP_BUDGET_S
    lookups = 0
    failed = False

    def _verdict(sym: str) -> bool | None:
        nonlocal lookups, failed
        if sym in verified_now:
            return True                   # the broker said so earlier today
        if lookups >= _ANCHOR_MAX_ASSET_LOOKUPS or time.monotonic() > deadline:
            failed = True
            return None
        lookups += 1
        try:
            v = lookup(mc, sym, logger)
        except Exception:
            v = None
        if v is None:
            failed = True
        elif v is False:
            cleared_now.add(sym)          # it trades: never asked again today
        else:
            verified_now.add(sym)         # it does not: stands for the session
        return v

    if abs(gap) <= tol:
        # Books agree. Names verified not tradable at an earlier session and
        # still stuck at the same price stay out of the sell loops (their
        # orders would only fail); a failed re-check keeps the old verdict.
        for sym in sorted(known):
            p = held.get(sym)
            if p is None or not _unchanged(p) or sym in cleared_now:
                continue
            v = _verdict(sym)
            if v is True or v is None:
                out["frozen"][sym] = round(_pos_mv(p), 2)
        out["frozen_value"] = round(sum(out["frozen"].values()), 2)
        return _done()

    frozen: dict[str, float] = {}
    total = 0.0

    def _fits(v: float) -> bool:
        # The acceptance test's own relative tolerance. The gap can fall
        # SHORT of a frozen position's value: the positions and the account
        # are two reads a moment apart (a falling open moves equity between
        # them), and a sale earlier today leaves its realized loss in the
        # gap. Admitting only `v <= gap + tol` dropped the frozen name in
        # both cases and left the baseline uncorrected all session (review
        # 2026-12-30).
        return v <= gap + max(tol, _ANCHOR_EXPLAIN_REL * v)

    def _likely(p: dict) -> bool:
        # Verified at an earlier session or an earlier look today, or
        # reported non-marginable — as every frozen asset seen so far is.
        return (str(p.get("symbol")) in known
                or p.get("asset_marginable") is False)

    def _admits(p: dict, so_far: float) -> bool:
        # A likely name may overshoot the gap inside the acceptance band;
        # an ordinary unmoved name must fit what is left outright. (At
        # 09:30:05 a third of the book has not traded yet: asking the
        # broker about every one of those that "roughly fits" spent the
        # whole lookup budget on names that trade — live dry check,
        # 2026-12-30 01:04 ET.)
        v = so_far + _pos_mv(p)
        return _fits(v) if _likely(p) else v <= gap + tol

    if gap > tol:
        # A position the broker left out of last_equity is worth about the
        # gap and has not moved since the previous close. Likeliest first:
        # known from the last session, not marginable, value closest to the
        # gap — normally ONE lookup settles it.
        cands = [p for p in positions or []
                 if _unchanged(p) and _pos_mv(p) > 0.0 and _admits(p, 0.0)
                 and str(p.get("symbol")) not in cleared_now]
        cands.sort(key=lambda p: (str(p.get("symbol")) not in known,
                                  p.get("asset_marginable") is not False,
                                  abs(_pos_mv(p) - gap)))
        for p in cands:
            sym, value = str(p.get("symbol")), _pos_mv(p)
            if not _admits(p, total):
                continue
            v = _verdict(sym)
            if v is None and sym in prior:
                v = True          # verified before; today's lookup failed
            if v:
                frozen[sym] = round(value, 2)
                total += value
                if abs(gap - total) <= tol:
                    break
    # Names verified not tradable at an earlier session (or an earlier look
    # today) and still stuck at the same price stay out of the sell loops
    # whatever this look's gap says about the baseline (their orders could
    # only fail, and counting them in the tier book would cut the rest of
    # it deeper to compensate). They add nothing to the anchor here.
    for sym in sorted(known):
        p = held.get(sym)
        if (sym in frozen or sym in cleared_now or p is None
                or not _unchanged(p)):
            continue
        v = _verdict(sym)
        if v is True or v is None:
            frozen[sym] = round(_pos_mv(p), 2)
    out["frozen"] = frozen
    out["frozen_value"] = round(total, 2)
    out["residual"] = round(gap - total, 2)   # what nothing accounts for

    # A look across a trade (first_gap) cannot be repeated — the next one
    # could only compare today's books, polluted by realized P&L — so the
    # correction it makes is never confirmed by a second measurement. A
    # small one is therefore not taken: a name the broker DOES count in
    # last_equity, plus a read skew of about its size at that first look,
    # would raise the baseline and fire a tier early (review 2026-12-30,
    # round 4: $900 name, $700 skew, Tier 1 at a true -6.8%). Below the
    # alarm level the name only leaves the sell loops; the baseline is then
    # at most that much low — late, never early — and flagged.
    floor = (_ANCHOR_STALE_MIN_TOLS * tol
             if _num(first_gap) is not None else 0.0)

    if (total > 0 and total >= floor
            and abs(gap - total) <= max(tol, _ANCHOR_EXPLAIN_REL * total)):
        # Never add more than the two books actually differ by.
        added = min(total, gap + tol)
        out.update(added=round(added, 2), anchor=last_equity + added)
        # Part of the gap still open AND a lookup failed: another frozen
        # name may be hiding behind the failure. The verified part is in
        # the baseline already; the caller retries for the rest.
        out["status"] = ("lookup_failed" if (failed and gap - total > tol)
                         else "explained")
        return _done()

    # The corporate action was booked overnight: a position frozen at the
    # last session is gone and cash took its place — today's equity has the
    # cash, yesterday's last_equity still lacks the position.
    gone = {s: v for s, v in prior.items() if s not in held and v > 0}
    gone_total = sum(gone.values())
    if (gap > tol and gone_total > 0 and total + gone_total >= floor
            and abs(gap - total - gone_total)
            <= max(tol, _ANCHOR_EXPLAIN_REL * (total + gone_total))):
        # Capped at what the books show: the cash that replaced the
        # position can be less than its last mark.
        added = min(total + gone_total, gap + tol)
        out.update(status="explained_booked", booked=gone,
                   added=round(added, 2), anchor=last_equity + added,
                   residual=round(gap - total - gone_total, 2))
        return _done()

    # Nothing was added: the baseline can be off by the WHOLE gap, whatever
    # part of it a verified name would cover (review 2026-12-30: reporting
    # only the remainder understated a 7.8% gap as 1.8%).
    out["residual"] = round(gap, 2)
    out["status"] = "lookup_failed" if (failed and gap > tol) else "unexplained"
    return _done()


def _clean_anchor_record(rec) -> dict:
    """The stored baseline record with every field the scanner reads in the
    type it expects. The scanner writes the record itself, so any other
    type means a damaged or hand-edited state file — and a TypeError on it
    aborted the tick, every tick: no stop at all for the slot for as long
    as the record stayed (review 2026-12-30, round 3). A field of the
    wrong type is read as "not known"; the rest of the record is kept.
    Never raises."""
    out = dict(rec) if isinstance(rec, dict) else {}
    for key in ("frozen", "prior_frozen", "booked"):
        v = out.get(key)
        # the NAMES matter (a known stuck name stays out of the sell loops
        # even when its lookup fails); an unreadable value counts as $0
        out[key] = ({str(sym): (_num(val) or 0.0) for sym, val in v.items()}
                    if isinstance(v, dict) else {})
    for key in ("cleared", "verified"):
        v = out.get(key)
        out[key] = ([x for x in v if isinstance(x, str)]
                    if isinstance(v, (list, tuple)) else [])
    v = out.get("book_out")
    out["book_out"] = ([x for x in v if isinstance(x, str)]
                       if isinstance(v, (list, tuple)) else None)
    try:
        n = int(out.get("attempts", 1) or 1)
    except (TypeError, ValueError, OverflowError):
        n = 1
    out["attempts"] = max(n, 1)
    if not isinstance(out.get("holdings"), str):
        out["holdings"] = None
    return out


def _keep_earlier_look(prev: dict, check: dict) -> dict:
    """A later look of the same session can add to the baseline, never take
    away from it.

    - A look that could not be made at all (it errored, or the broker's
      payload was unusable) leaves the earlier record standing.
    - Otherwise, when the broker's last_equity is the same number as at the
      earlier look and this look does not find the two books in agreement,
      the correction is at least what the earlier look had verified and
      added (a read skew or a failed lookup on this look must not un-correct
      the baseline for a tick, or for the rest of the session) — unless
      the broker has meanwhile said that one of the names behind it trades
      again: then this look's own result stands.
    Returns the record to store. Never raises."""
    try:
        if check.get("status") in ("check_error", "unchecked", "no_baseline"):
            return dict(prev)
        le = _num(check.get("last_equity")) or 0.0
        same_close = abs(le - (_num(prev.get("last_equity")) or 0.0)) < 0.01
        floor = _num(prev.get("added")) or 0.0
        released = set(prev.get("frozen") or {}) & set(check.get("cleared") or [])
        if (same_close and not released and check.get("status") != "consistent"
                and floor > (_num(check.get("added")) or 0.0)):
            check["added"] = round(floor, 2)
            check["anchor"] = le + floor
            check["frozen_value"] = max(_num(check.get("frozen_value")) or 0.0,
                                        _num(prev.get("frozen_value")) or 0.0)
            if _num(check.get("gap")) is not None:
                check["residual"] = round(float(check["gap"]) - floor, 2)
    except Exception:
        pass
    return check


def _log_anchor_check(mc: "ModelConfig", check: dict, logger) -> None:
    """One line describing the baseline check's outcome when it is anything
    other than 'books agree at the first look'."""
    try:
        status = check.get("status")
        le = float(check.get("last_equity") or 0.0)
        gap = check.get("gap")
        anchor = float(check.get("anchor") or 0.0)
        added = float(check.get("added") or 0.0)
        attempts = int(check.get("attempts") or 1)
        names = ", ".join(f"{s} ${float(v):,.2f}"
                          for s, v in sorted((check.get("frozen") or {}).items()))
        resid = _num(check.get("residual")) or 0.0
        left = (f"; ${resid:+,.2f} of it is not accounted for"
                if abs(resid) > (_num(check.get("tolerance")) or 0.0) else "")
        if check.get("closed"):
            if check.get("residual") is None:
                resid = (_num(gap) or 0.0) - added
            big = le > 0 and abs(resid) >= ANCHOR_GAP_ALARM_FRAC * le
            (logger.error if big else logger.warning)(
                f"[CUTLOSS] {mc.name}: baseline check closed at attempt "
                f"{attempts} — the account's holdings changed since the last "
                f"look (orders filled), so the broker's two books can no "
                f"longer be compared today. Baseline ${anchor:,.2f} stays"
                + (f", ${added:,.2f} of it verified ({names})" if added > 0
                   else " (the broker's last_equity as reported)")
                + f"; it may be off by ${resid:+,.2f}."
            )
            return
        if status == "explained":
            logger.warning(
                f"[CUTLOSS] {mc.name}: BASELINE CORRECTED — the broker's "
                f"last_equity ${le:,.2f} leaves out position(s) it reports "
                f"as not tradable ({names}) while live equity counts them; "
                f"the session drawdown is measured from ${anchor:,.2f} "
                f"(gap between the two books: ${float(gap):,.2f}{left})."
            )
        elif status == "explained_booked":
            booked = ", ".join(f"{s} ${float(v):,.2f}" for s, v in
                               sorted((check.get("booked") or {}).items()))
            logger.warning(
                f"[CUTLOSS] {mc.name}: BASELINE CORRECTED — position(s) "
                f"frozen at the last session are gone (booked overnight: "
                f"{booked}) and last_equity ${le:,.2f} still lacks them; "
                f"the session drawdown is measured from ${anchor:,.2f} "
                f"(gap: ${float(gap):,.2f}{left})."
            )
        elif status == "lookup_failed":
            logger.warning(
                f"[CUTLOSS] {mc.name}: baseline check incomplete — equity "
                f"and last_equity differ from the positions' own intraday "
                f"P&L by ${float(gap):+,.2f} and an asset lookup failed"
                + (f" (${added:,.2f} of it is verified: {names})" if added > 0 else "")
                + f"; retrying at the next tick (attempt {attempts}/"
                f"{_ANCHOR_MAX_ATTEMPTS}). Baseline ${anchor:,.2f} meanwhile."
            )
        elif status == "unexplained":
            pct = (float(gap) / le * 100.0) if le > 0 else 0.0
            if attempts < _ANCHOR_MAX_ATTEMPTS:
                logger.warning(
                    f"[CUTLOSS] {mc.name}: baseline check open — equity and "
                    f"last_equity differ from the positions' own intraday "
                    f"P&L by ${float(gap):+,.2f} ({pct:+.2f}% of last_equity) "
                    f"and no non-tradable position explains it yet; checking "
                    f"again at the next tick (attempt {attempts}/"
                    f"{_ANCHOR_MAX_ATTEMPTS}). Baseline ${anchor:,.2f} meanwhile."
                )
            else:
                if check.get("residual") is None:
                    resid = float(gap) - added
                # ERROR when the unaccounted part is big enough to move the
                # tiers (the /ready problem threshold), WARNING below it.
                big = le > 0 and abs(resid) >= ANCHOR_GAP_ALARM_FRAC * le
                (logger.error if big else logger.warning)(
                    f"[CUTLOSS] {mc.name}: BASELINE UNVERIFIED — equity and "
                    f"last_equity differ from the positions' own intraday "
                    f"P&L by ${float(gap):+,.2f} ({pct:+.2f}% of last_equity) "
                    + (f"of which ${added:,.2f} is verified ({names}); "
                       if added > 0 else "and no non-tradable position "
                                         "explains it. ")
                    + f"The session drawdown is measured from ${anchor:,.2f} "
                    f"and may be off by ${resid:+,.2f} — check the account."
                )
        elif status == "consistent" and names:
            logger.info(
                f"[CUTLOSS] {mc.name}: non-tradable position(s) still held "
                f"({names}) — left out of the tier book and sell loops; "
                f"the broker's last_equity now agrees with the positions."
            )
        elif status == "consistent" and attempts > 1:
            logger.info(
                f"[CUTLOSS] {mc.name}: baseline check settled at attempt "
                f"{attempts}: the broker's last_equity and its positions "
                f"agree (the earlier gap was a difference between two "
                f"reads a moment apart)."
            )
    except Exception:
        pass


def sum_open_sells(rows, prices: dict | None = None) -> dict[str, float]:
    """Unfilled dollars of every open SELL order, per Alpaca-form symbol.

    `rows` is the venue's open-order list. A notional order still owes
    `notional - filled_qty x filled_avg_price`; a share order owes
    `(qty - filled_qty) x price` (its limit price, else the caller's last
    price for the symbol). Malformed rows are skipped. Pure — no I/O."""
    out: dict[str, float] = {}
    for o in rows or []:
        try:
            if str(o.get("side") or "").lower() != "sell":
                continue
            sym = str(o.get("symbol") or "")
            if not sym:
                continue
            filled_qty = _num(o.get("filled_qty")) or 0.0
            notional = _num(o.get("notional"))
            if notional is not None and notional > 0:
                remaining = notional - filled_qty * (
                    _num(o.get("filled_avg_price")) or 0.0)
            else:
                px = (_num(o.get("limit_price"))
                      or _num((prices or {}).get(sym)) or 0.0)
                remaining = ((_num(o.get("qty")) or 0.0) - filled_qty) * px
            if remaining > 0:
                out[sym] = out.get(sym, 0.0) + remaining
        except Exception:
            continue
    return out


def _open_sell_notional(mc: "ModelConfig", logger,
                        prices: dict | None = None) -> tuple[dict, bool]:
    """({symbol: unfilled sell dollars}, True), or ({}, False) when the
    venue's open-order list could not be read. Never raises."""
    try:
        rows = alpaca_request("GET", "v2/orders?status=open&limit=500", mc,
                              logger=logger)
    except Exception:
        return {}, False
    if not isinstance(rows, list):
        return {}, False
    return sum_open_sells(rows, prices), True


def _reread_positions(mc: "ModelConfig", logger) -> list | None:
    """A fresh positions list, or None when it could not be read."""
    try:
        rows = alpaca_request("GET", "v2/positions", mc,
                              logger=_DebugTickLogger(logger))
    except Exception:
        return None
    return rows if isinstance(rows, list) else None


def rescale_daily_book_anchor(mc: "ModelConfig", factor: float,
                              fallback_gross: float | None = None,
                              logger=None) -> float | None:
    """After a daily GATE scale: multiply today's day-start book anchor by
    the factor the gate actually executed.

    The tier targets are fractions of the MORNING book. The gate pass used
    to REPLACE the anchor with the post-scale gross — on 2026-10-30 that
    gross was the book Tier 1 had already cut to 60%, so the next tick's
    target became 60% of 60% and Tier 1 sold another 40%. Scaling the
    morning anchor instead keeps the tier arithmetic intact: with no tier
    today the result equals the post-scale gross (up to five minutes of
    price drift); with a tier already applied the target moves with the
    gate and the same level never re-applies.

    With no anchor for today (the scanner has not ticked yet) the
    post-scale gross is used, as before. A zero factor (full de-lever)
    keeps the morning anchor: the book is ~flat and no tier can sell.
    Returns the new anchor, or None when nothing was written. Never raises.
    """
    today_iso = datetime.now().strftime("%Y-%m-%d")
    new: float | None = None
    prev = None
    how = ""
    try:
        factor = float(factor)
        with _cutloss_state_lock:
            state = load_state(mc)
            prev = _num(state.get("daily_book_start"))
            if (state.get("daily_book_start_date") == today_iso
                    and prev is not None and prev > 0 and factor > 0):
                new = prev * factor
                how = f"morning anchor x {factor:.4f}"
                # The tier record counts today's tier sells in the anchor's
                # own dollars (it is what caps a pass that has to go out
                # blind): it moves with the anchor. Left in pre-scale
                # dollars, a gate scale-down pushed that cap to zero and a
                # blind Tier 2 could not sell at all (review 2026-12-30).
                sess = state.get("cutloss_tier_session")
                if isinstance(sess, dict) and sess.get("date") == today_iso:
                    sold = _num(sess.get("day_sold_usd"))
                    if sold is not None and sold > 0:
                        sess["day_sold_usd"] = round(sold * factor, 2)
            elif fallback_gross is not None and float(fallback_gross) > 0:
                new = float(fallback_gross)
                how = "post-scale gross (no anchor yet today)"
            if new is not None:
                state["daily_book_start"] = new
                state["daily_book_start_date"] = today_iso
                save_state(state, mc)
    except Exception as e:
        if logger:
            logger.warning(f"[CUTLOSS] {mc.name}: day-start book anchor "
                           f"rescale failed (anchor kept): {e}")
        return None
    if logger:
        if new is None:
            logger.info(f"[CUTLOSS] {mc.name}: day-start book anchor kept "
                        f"after the gate scale (factor {factor:.4f}).")
        else:
            logger.info(
                f"[CUTLOSS] {mc.name}: day-start book anchor rescaled after "
                f"the gate scale: ${float(prev or 0):,.2f} → ${new:,.2f} "
                f"({how}; tier targets stay fractions of the morning book)."
            )
    return new


def refresh_daily_book_anchor_after_rebalance(mc: "ModelConfig",
                                              rb_data: dict | None,
                                              logger=None) -> float | None:
    """Re-anchor the tier scaler's day-start book to the POST-REBALANCE gross.

    stop_grid.py semantics: the validated backtest applies the scheduled
    rebalance at the top of the day (`w = w_new` BEFORE any tier check),
    so the TIER_F targets ({1: 0.6, 2: 0.3, 3: 0.0} × book) are fractions
    of THAT day's post-rebalance book. Live, the scanner initializes
    `daily_book_start` on its first in-hours tick (~09:30) — the
    overnight, PRE-rebalance book — and the same-day guard in
    `_cutloss_scan_model` deliberately never re-anchors. On rebalance
    days (09:35 pipeline) the tiers would therefore scale against the
    WRONG base, so `core.runner` calls this right after a successful
    funded rebalance.

    Anchor source, in order:
      1. rb_data["reconciliation"]["book"]["achieved_gross_usd"] — the
         measured post-rebalance gross (one get_positions call made by
         the reconciliation block in core.orders.rebalance_portfolio);
      2. rb_data["target_gross_usd"] — the sum of target notionals
         (post auto-scale), when the book-level reconciliation failed.

    Returns the new anchor, or None when no usable gross was found (the
    morning anchor is kept and a warning is logged). Writes go through
    the same locked load→mutate→save path the scanner uses, so the two
    writers can never interleave, and the keys are in
    core.state.SCANNER_OWNED_KEYS so the pipeline's merged save adopts
    the disk value instead of clobbering it.

    2026-12-29/30: (a) the MEASURED gross counts every position,
    including one the broker will not trade (see frozen_symbols_today) —
    its value is taken out, because the tier book the scanner compares
    against the anchor leaves it out too; (b) a full rebalance starts a
    new book, so the tier session record is ALWAYS cleared here —
    stop_grid rebalances first and checks the tiers after, against the
    post-rebalance book. No tier pass can land while the rebalance trades:
    the runner holds Tier 1/2 for that window
    (core.state.set_rebalance_trading). (The daily gate pass no longer
    calls this: it rescales the morning anchor via
    rescale_daily_book_anchor.)
    """
    achieved: float | None = None
    measured = False
    try:
        book = ((rb_data or {}).get("reconciliation") or {}).get("book") or {}
        val = book.get("achieved_gross_usd")
        if val is not None and float(val) > 0:
            achieved = float(val)
            measured = True
    except (TypeError, ValueError):
        achieved = None
    if achieved is None:
        try:
            val = (rb_data or {}).get("target_gross_usd")
            if val is not None and float(val) > 0:
                achieved = float(val)
        except (TypeError, ValueError):
            achieved = None
    if achieved is None:
        if logger:
            logger.warning(
                f"[CUTLOSS] {mc.name}: day-start book anchor NOT refreshed "
                f"after rebalance — no achieved/target gross in rebalance "
                f"data; tier targets keep the morning (pre-rebalance) "
                f"anchor for today."
            )
        return None

    today_iso = datetime.now().strftime("%Y-%m-%d")
    frozen_value = 0.0
    tier_level = None
    with _cutloss_state_lock:
        state = load_state(mc)
        prev = state.get("daily_book_start")
        if measured:
            frozen_value = _frozen_value_today(state, today_iso)
            if 0.0 < frozen_value < achieved:
                achieved -= frozen_value
            else:
                frozen_value = 0.0
        state["daily_book_start"] = achieved
        state["daily_book_start_date"] = today_iso
        sess = state.pop("cutloss_tier_session", None)
        if (isinstance(sess, dict) and sess.get("date") == today_iso
                and int(sess.get("level", 0) or 0) > 0):
            tier_level = sess.get("level")
        save_state(state, mc)
    if logger:
        logger.info(
            f"[CUTLOSS] {mc.name}: day-start book anchor refreshed after "
            f"rebalance: ${float(prev or 0):,.2f} → ${achieved:,.2f} "
            f"(stop_grid TIER_F tiers scale against the post-rebalance book"
            + (f"; ${frozen_value:,.2f} of non-tradable positions left out"
               if frozen_value else "")
            + ")."
        )
        if tier_level:
            logger.warning(
                f"[CUTLOSS] {mc.name}: Tier {tier_level} had acted today "
                f"before this rebalance — its record is cleared and the "
                f"tiers apply again to the post-rebalance book (stop_grid "
                f"order: rebalance, then tier check)."
            )
    return achieved


# ═══════════════════════════════════════════════════════════════════════════
# Top-level scan entry point — called every 60s by the dashboard scheduler.
# ═══════════════════════════════════════════════════════════════════════════

def cutloss_scan() -> None:
    """Scan all cutloss-enabled models and execute stops if triggered.

    No-ops outside market hours. Each model's exceptions are caught
    individually so one slot's API failure doesn't disable scans for the
    others.
    """
    if not is_market_open():
        return

    logger = get_cutloss_logger()
    models = get_active_models()
    cutloss_models = [mc for mc in models if mc.enable_cutloss]
    if not cutloss_models:
        return

    for mc in cutloss_models:
        try:
            _cutloss_scan_model(mc, logger)
        except Exception as e:
            logger.error(f"[CUTLOSS] {mc.name}: scan error: {e}")


# ═══════════════════════════════════════════════════════════════════════════
# Per-model scan: portfolio-tier scaler + per-position stops + redistribute
# ═══════════════════════════════════════════════════════════════════════════

def _cutloss_scan_model(mc: "ModelConfig", logger, top_n: int = 20) -> None:
    """Run cut-loss checks for a single model.

    `top_n` is used only in the redistribute summary log and is passed
    through to `_redistribute_after_cutloss`.
    """
    today_iso = datetime.now().strftime("%Y-%m-%d")
    # Routine per-tick API fetches log at DEBUG (no-action ticks used to
    # write INFO lines every 60s); triggers keep their real levels.
    tick_logger = _DebugTickLogger(logger)

    with _cutloss_state_lock:
        state = load_state(mc)

        # Trip-flag short-circuit: portfolio_stop already fired today.
        # Don't return blindly — if the Tier-3 liquidation partially
        # failed (per-position close errors are swallowed), the leftovers
        # would otherwise sit unprotected all session with every stop
        # layer disabled. Retry until flat.
        if state.get("portfolio_stop_tripped_date") == today_iso:
            # Heartbeat on the trip-flag path too (review 2026-10-15):
            # /ready must not false-alarm for the rest of a liquidation day.
            state["cutloss_last_tick_ts"] = datetime.now(timezone.utc).isoformat()
            save_state(state, mc)
            try:
                leftovers = alpaca_request("GET", "v2/positions", mc,
                                           logger=tick_logger)
            except Exception:
                return
            # A position the broker will not trade can never be closed:
            # retrying it every 60s would only log failures all session.
            _stuck = frozen_symbols_today(state, today_iso)
            if _stuck and isinstance(leftovers, list):
                leftovers = [p for p in leftovers
                             if p.get("symbol") not in _stuck]
            if leftovers:
                logger.warning(
                    f"[CUTLOSS] {mc.name}: Tier-3 tripped today but "
                    f"{len(leftovers)} positions remain — retrying liquidation."
                )
                _liquidate_all(mc, leftovers, "portfolio_stop", logger)
            return

        try:
            positions = alpaca_request("GET", "v2/positions", mc,
                                       logger=tick_logger)
        except Exception as e:
            logger.warning(f"[CUTLOSS] {mc.name}: failed to fetch positions: {e}")
            return

        if not positions:
            # Heartbeat even on an empty book (2026-10-15): the scanner
            # looked, there was nothing to protect.
            state["cutloss_last_tick_ts"] = datetime.now(timezone.utc).isoformat()
            save_state(state, mc)
            return

        n_positions = len(positions)

        try:
            acct = alpaca_request("GET", "v2/account", mc, logger=tick_logger)
            current_equity = float(acct.get("equity", 0))
            last_equity = float(acct.get("last_equity", 0))
        except Exception as e:
            logger.error(f"[CUTLOSS] {mc.name}: failed to fetch account: {e}")
            return

        # Initialise the session baseline on date change. last_equity is
        # yesterday's close from Alpaca and is stable all day, so any
        # intraday restart still measures drawdown from the same baseline.
        # 2026-12-29: the baseline is first checked against the broker's
        # own position data (_resolve_session_anchor) — last_equity left a
        # frozen position out for 17 sessions and hid every loss short of
        # -20%. An unsettled check is repeated on the next few ticks;
        # nothing else ever moves the baseline intraday.
        state_dirty = False
        prev_check = _clean_anchor_record(state.get("cutloss_anchor_check"))
        same_day_check = prev_check.get("date") == today_iso
        new_session = state.get("daily_portfolio_start_date") != today_iso
        # An unsettled check ("lookup_failed", or "unexplained" — the two
        # broker reads it compares are a moment apart, and on a falling
        # open that alone can open a gap) is repeated on the next ticks.
        retry_lookup = (
            not new_session and same_day_check
            and prev_check.get("status") in ("lookup_failed", "unexplained")
            and not prev_check.get("closed")
            and prev_check["attempts"] < _ANCHOR_MAX_ATTEMPTS)
        holdings = _holdings_fingerprint(positions)
        _held_then = prev_check.get("holdings")
        _traded_since = bool(retry_lookup and holdings and _held_then
                             and _held_then != holdings)
        # One look is still owed across a trade: when the earlier looks
        # verified NOTHING only because the broker could not be asked
        # ("lookup_failed", nothing added). Closing there left the
        # uncorrected last_equity for the whole session after an outage at
        # the open followed by the 09:35 run, a stop on one name, or a
        # Tier 1 on a crash open (review 2026-12-30, round 3). That look
        # measures against the gap the earlier look saw BEFORE the trade
        # (today's is polluted by realized P&L; the broker's last_equity
        # must still be the same number), can only add a name the broker
        # itself now reports as not tradable, and is the last look of the
        # session unless it settles the check.
        _first_gap = None
        if (_traded_since and prev_check.get("status") == "lookup_failed"
                and (_num(prev_check.get("added")) or 0.0) <= 0.0
                and abs((_num(prev_check.get("last_equity")) or 0.0)
                        - last_equity) < 0.01):
            _first_gap = _num(prev_check.get("gap"))
        if _traded_since and _first_gap is None:
            # The account has traded since the last look (a tier pass on
            # that very tick, the 09:35 run): `equity` now carries realized
            # intraday P&L that the positions no longer show, so the gap is
            # no longer "what the broker left out of last_equity". Looking
            # again would compare two different things — it used to throw
            # away the correction the first look had verified, on the day
            # the deeper tiers matter (review 2026-12-30). The check is
            # closed as it stands: what was verified stays in the baseline.
            retry_lookup = False
            prev_check = dict(prev_check)
            prev_check["closed"] = "holdings_changed"
            if prev_check.get("status") == "lookup_failed":
                prev_check["status"] = "unexplained"
            state["cutloss_anchor_check"] = prev_check
            state_dirty = True
            _log_anchor_check(mc, prev_check, logger)
        if new_session or retry_lookup:
            if same_day_check:
                prior_frozen = dict(prev_check.get("prior_frozen") or {})
            else:
                prior_frozen = dict(prev_check.get("frozen") or {})
                if prev_check.get("status") not in (
                        "consistent", "explained", "explained_booked"):
                    # The last session never reached a clean verdict: what
                    # the session before it had verified is still the best
                    # knowledge of which names are stuck.
                    for _s, _v in (prev_check.get("prior_frozen") or {}).items():
                        prior_frozen.setdefault(_s, _v)
            _fallback = last_equity if last_equity > 0 else current_equity
            try:
                check = _resolve_session_anchor(
                    mc, acct, positions, prior_frozen, logger,
                    cleared=(prev_check.get("cleared")
                             if retry_lookup else None),
                    verified=(prev_check.get("verified")
                              if retry_lookup else None),
                    first_gap=_first_gap)
            except Exception as e:
                logger.error(
                    f"[CUTLOSS] {mc.name}: session baseline check errored "
                    f"({e}) — "
                    + ("keeping the earlier look's baseline" if retry_lookup
                       else "using the broker's last_equity"))
                check = {"status": "check_error", "anchor": _fallback,
                         "last_equity": last_equity, "gap": None,
                         "frozen": {}, "frozen_value": 0.0, "added": 0.0,
                         "cleared": []}
            if retry_lookup:
                check = _keep_earlier_look(prev_check, check)
            if (_first_gap is not None and check.get("status") not in (
                    "explained", "explained_booked")):
                # The look across a trade (see above) is the session's last
                # unless it settled the check: the next one could only
                # compare today's books, polluted by realized P&L. Whatever
                # it verified (a name in the baseline, or a name merely
                # known to be stuck) is kept.
                check["closed"] = "holdings_changed"
                if check.get("status") == "lookup_failed":
                    check["status"] = "unexplained"
            check["date"] = today_iso
            check["attempts"] = (prev_check["attempts"] + 1
                                 if retry_lookup else 1)
            check["prior_frozen"] = prior_frozen
            check["holdings"] = holdings
            if (check["status"] == "lookup_failed"
                    and check["attempts"] >= _ANCHOR_MAX_ATTEMPTS):
                check["status"] = "unexplained"
            anchor = float(check.get("anchor") or 0.0)
            if anchor > 0:
                state["daily_portfolio_start"] = anchor
                state["daily_portfolio_start_date"] = today_iso
                state["cutloss_anchor_check"] = check
                state_dirty = True
                # `book_out`: the names the day-start book anchor already
                # leaves out — those frozen at the first look (the anchor
                # is taken without them) and those subtracted since. It
                # is what makes the subtraction below happen ONCE per
                # name (review 2026-12-30: a look that lost TECH and the
                # next one that found it again subtracted it twice, and
                # Tier 1 would have sold 4.4% more than the rule).
                _frozen_now = check.get("frozen") or {}
                _out: set = set()
                if retry_lookup:
                    _out = set(prev_check["book_out"]
                               if prev_check.get("book_out") is not None
                               else (prev_check.get("frozen") or {}))
                    if state.get("daily_book_start_date") == today_iso:
                        # The first tick anchored the day book before these
                        # names were known to be stuck: take them out of it.
                        _newly = sum(float(v or 0.0)
                                     for s, v in _frozen_now.items()
                                     if s not in _out)
                        if _newly > 0:
                            state["daily_book_start"] = max(
                                float(state.get("daily_book_start") or 0.0) - _newly,
                                0.0)
                check["book_out"] = sorted(_out | set(_frozen_now))
                status_changed = check["status"] != prev_check.get("status")
                # One INFO line per session (2026-10-15): the anchor and
                # the tier levels, so a day's stop behaviour is auditable
                # from the log instead of only from Alpaca history.
                _p = _effective_portfolio_stop(mc)
                if _p is not None and (new_session or status_changed):
                    _basis = "prev close"
                    if float(check.get("added") or 0.0) > 0:
                        _basis = (f"prev close ${last_equity:,.2f} + "
                                  f"${float(check['added']):,.2f} the broker "
                                  f"leaves out of it")
                    logger.info(
                        f"[CUTLOSS] {mc.name}: session anchor "
                        f"${anchor:,.2f} ({_basis}); Tier 1 at "
                        f"${anchor * (1 + _p / 100):,.0f} ({_p:+.2f}%), "
                        f"Tier 2 at ${anchor * (1 + _p * 5 / 3 / 100):,.0f}, "
                        f"Tier 3 at ${anchor * (1 + _p * 7 / 3 / 100):,.0f}"
                    )
                _final_unverified = (
                    retry_lookup and check["status"] == "unexplained"
                    and check["attempts"] >= _ANCHOR_MAX_ATTEMPTS)
                if new_session or status_changed or _final_unverified:
                    _log_anchor_check(mc, check, logger)
        start_equity = state.get("daily_portfolio_start", last_equity)
        # Positions the broker will not trade (verified at the baseline
        # check): out of the tier book and of every sell loop below.
        frozen_syms = frozen_symbols_today(state, today_iso)
        # Heartbeat (2026-10-15): proves the scanner ticked, not just that
        # it anchored once at the open.
        state["cutloss_last_tick_ts"] = datetime.now(timezone.utc).isoformat()
        state_dirty = True

        # Day-anchored gross book (sum of position market values): the
        # base the validated tier rule scales against — stop_grid.py's
        # TIER_F targets are fractions of the MORNING book, not of
        # equity (the 2026-07-15 over-sale). Re-anchored on date change;
        # after a mid-day deploy restart the first scan initializes it
        # from current positions (best available proxy). Same-day tier
        # sells do NOT move the anchor, so sequential Tier1→Tier2
        # crossings scale against the same morning base. On rebalance
        # days the runner refreshes this anchor to the achieved
        # POST-rebalance gross right after the 09:35 pipeline trades
        # (refresh_daily_book_anchor_after_rebalance) — stop_grid
        # rebalances before its tier checks, so the ~09:30 overnight
        # anchor would be the wrong base for the rest of the day.
        # Non-tradable positions are not part of this book: they cannot
        # be scaled, so counting them would make the tiers cut the rest
        # of the book deeper to compensate.
        current_book = sum(
            float(p.get("market_value", 0) or 0) for p in positions
            if p.get("symbol") not in frozen_syms
        )
        if state.get("daily_book_start_date") != today_iso and current_book > 0:
            state["daily_book_start"] = current_book
            state["daily_book_start_date"] = today_iso
            state_dirty = True
        daily_book_start = float(state.get("daily_book_start") or current_book)

        # ── Portfolio-level soft tiered scaler ───────────────────────
        # None disables the tiers; e.g. -4.0 configured → -8.0 effective
        # on a 2x book.
        pstop = _effective_portfolio_stop(mc)
        if pstop is not None and start_equity > 0 and current_equity > 0:
            daily_drawdown_pct = (current_equity / start_equity - 1) * 100

            # Session minimum drawdown (2026-10-15): persisted so a near
            # miss is visible on the dashboard and in the 3-month
            # checkpoint evidence without replaying intraday history.
            if state.get("cutloss_daily_min_dd_date") != today_iso:
                state["cutloss_daily_min_dd_pct"] = min(0.0, daily_drawdown_pct)
                state["cutloss_daily_min_dd_date"] = today_iso
                state["cutloss_daily_min_dd_ts"] = state["cutloss_last_tick_ts"]
            elif daily_drawdown_pct < float(state.get("cutloss_daily_min_dd_pct", 0.0) or 0.0):
                state["cutloss_daily_min_dd_pct"] = daily_drawdown_pct
                state["cutloss_daily_min_dd_ts"] = state["cutloss_last_tick_ts"]
            # Near-miss warning: within 2pp of Tier 1, once per session.
            if (daily_drawdown_pct <= pstop + 2.0
                    and state.get("cutloss_near_miss_warned_date") != today_iso):
                state["cutloss_near_miss_warned_date"] = today_iso
                logger.warning(
                    f"[CUTLOSS] {mc.name}: NEAR MISS — daily DD "
                    f"{daily_drawdown_pct:+.2f}% is within 2pp of Tier 1 "
                    f"({pstop:+.2f}%); equity ${current_equity:,.2f} vs "
                    f"anchor ${start_equity:,.2f}"
                )

            if daily_drawdown_pct <= pstop * (7.0 / 3.0):
                # Tier 3 — hard liquidation, preserves original behavior.
                logger.warning(
                    f"[CUTLOSS] {mc.name}: PORTFOLIO STOP TIER 3! "
                    f"Daily drawdown: {daily_drawdown_pct:.2f}% <= "
                    f"{pstop * 7.0 / 3.0:.2f}% "
                    f"(configured {mc.cutloss_portfolio_stop}% × leverage). "
                    f"Liquidating ALL {n_positions} positions "
                    f"(equity=${current_equity:,.2f})."
                )
                state["portfolio_stop_tripped_date"] = today_iso
                state["peak_prices"] = {}
                state["last_rebalance"] = None
                # Re-entry cool-down: wiping last_rebalance alone forced a
                # full re-levered rebuy at the very next session's cron
                # (2026-06-05 → 06-08 → stopped out again 06-09). The
                # runner now waits this many trading days before
                # rebuilding the book.
                reentry_days = int(getattr(mc, "cutloss_reentry_delay_days", 2))
                state["reentry_cooldown_until"] = _add_trading_days(
                    today_iso, reentry_days
                )
                save_state(state, mc)
                _closable = [p for p in positions
                             if p.get("symbol") not in frozen_syms]
                _liquidate_all(mc, _closable, "portfolio_stop", logger)
                logger.warning(
                    f"[CUTLOSS] {mc.name}: SUMMARY — liquidated all "
                    f"{len(_closable)} tradable positions, "
                    f"0/{len(_closable)} remaining"
                    + (f" ({len(positions) - len(_closable)} non-tradable "
                       f"left in place: {sorted(frozen_syms)})"
                       if len(_closable) != len(positions) else "")
                    + f", equity=${current_equity:,.2f}"
                )
                return

            elif daily_drawdown_pct <= pstop and rebalance_trading(mc.name):
                # Tier 1/2 held: this slot's rebalance is trading. The
                # validated order is rebalance first, tier check after,
                # against the post-rebalance book; a pass now would size
                # its sale on the pre-rebalance anchor against a book that
                # is being resized (2026-12-30). Tier 3 above is never held.
                logger.warning(
                    f"[CUTLOSS] {mc.name}: daily DD {daily_drawdown_pct:+.2f}% "
                    f"is at a tier level but this slot's rebalance is "
                    f"trading — Tier 1/2 held until it finishes (they then "
                    f"apply to the post-rebalance book; Tier 3 stays armed)."
                )

            elif daily_drawdown_pct <= pstop * (5.0 / 3.0):
                # Tier 2 — scale to 30% of the day-start gross book
                # (stop_grid TIER_F, NOT 30% of equity). No trip flag.
                n_scaled = _soft_scale_portfolio(
                    mc, positions, daily_book_start,
                    book_fraction=TIER_FRACTIONS[2],
                    tier="Tier2", dd_pct=daily_drawdown_pct, logger=logger,
                    state=state,
                )
                # Already at/below the tier target on later ticks → DEBUG,
                # not a repeated WARN every 60s.
                log_fn = logger.warning if n_scaled else logger.debug
                log_fn(
                    f"[CUTLOSS] {mc.name}: SOFT SCALE TIER 2 — daily DD "
                    f"{daily_drawdown_pct:+.2f}% <= {pstop * 5.0 / 3.0:+.2f}%; "
                    f"scaled {n_scaled} positions pro-rata to 30% of the "
                    f"day-start book (${daily_book_start:,.2f} gross; "
                    f"stop_grid TIER_F semantics). "
                    f"Trip flag NOT set; trailing stops still active."
                )

            elif daily_drawdown_pct <= pstop:
                # Tier 1 — scale to 60% of the day-start gross book
                # (stop_grid TIER_F, NOT 60% of equity — the 2026-07-15
                # over-sale). No trip flag.
                n_scaled = _soft_scale_portfolio(
                    mc, positions, daily_book_start,
                    book_fraction=TIER_FRACTIONS[1],
                    tier="Tier1", dd_pct=daily_drawdown_pct, logger=logger,
                    state=state,
                )
                log_fn = logger.warning if n_scaled else logger.debug
                log_fn(
                    f"[CUTLOSS] {mc.name}: SOFT SCALE TIER 1 — daily DD "
                    f"{daily_drawdown_pct:+.2f}% <= {pstop:+.2f}%; "
                    f"scaled {n_scaled} positions pro-rata to 60% of the "
                    f"day-start book (${daily_book_start:,.2f} gross; "
                    f"stop_grid TIER_F semantics). Trip flag NOT set."
                )

        # ── Per-position hard + trailing stops ───────────────────────
        # None (or 0) disables a stop. The 2026-06 calibration ships both
        # disabled: every trailing value tested on the 10-yr backtest cost
        # 0.6-2.3pp/mo, and hard stops were dominated by the portfolio
        # tiers (validation/STOP_GRID_REPORT.md).
        hard_stop = mc.cutloss_hard_stop or None
        trailing_stop = mc.cutloss_trailing_stop or None

        peak_prices = state.setdefault("peak_prices", {})
        held_symbols = {p["symbol"] for p in positions}
        # Prune peaks for positions no longer held.
        for sym in list(peak_prices.keys()):
            if sym not in held_symbols:
                del peak_prices[sym]
                state_dirty = True

        symbols_to_sell: list[tuple[str, float, str, float]] = []

        for p in positions:
            sym = p["symbol"]
            if sym in frozen_syms:
                continue  # the broker will not trade it: a stop cannot act
            qty = float(p.get("qty", 0))
            avg_entry = float(p.get("avg_entry_price", 0))
            current_price = float(p.get("current_price", 0))

            if avg_entry <= 0 or current_price <= 0 or qty <= 0:
                continue

            prev_peak = peak_prices.get(sym, avg_entry)
            current_peak = max(prev_peak, current_price)
            if peak_prices.get(sym) != current_peak:
                peak_prices[sym] = current_peak
                state_dirty = True

            # Hard stop: down X% from entry
            pct_from_entry = (current_price / avg_entry - 1) * 100
            if hard_stop is not None and pct_from_entry <= hard_stop:
                logger.warning(
                    f"[CUTLOSS] {mc.name}: HARD STOP on {sym}! "
                    f"{pct_from_entry:.2f}% from entry (threshold: {hard_stop}%)"
                )
                symbols_to_sell.append((sym, qty, "hard_stop", pct_from_entry))
                continue

            # Trailing stop: down X% from peak
            pct_from_peak = (current_price / current_peak - 1) * 100
            if trailing_stop is not None and pct_from_peak <= trailing_stop:
                logger.warning(
                    f"[CUTLOSS] {mc.name}: TRAILING STOP on {sym}! "
                    f"{pct_from_peak:.2f}% from peak ${current_peak:.2f} "
                    f"(threshold: {trailing_stop}%)"
                )
                symbols_to_sell.append((sym, qty, "trailing_stop", pct_from_peak))
                continue

        # Execute the sells — risk reduction first, same rule as the
        # soft-scale and Tier-3 paths: every close order goes onto the
        # wire BEFORE any instrumentation network call. The decision-
        # price snapshot used to be fetched HERE, ahead of the sells —
        # up to ~15s of data-API latency on a risk-reduction path. It now
        # runs inside `_instrument_and_journal_sells` after placement, so
        # the "arrival"/open/prev-close reference prices are sampled a
        # few seconds AFTER the decision. That skew is acceptable for
        # slippage instrumentation (it slightly understates measured
        # slippage on a falling tape) and buys back the placement delay.
        #
        # When the fill poll can't resolve a price (rate-limited bursts
        # during exactly the sessions where stops batch), fall back to
        # the position's last market value so the redistribution budget
        # isn't silently zeroed.
        mv_estimate = {p["symbol"]: float(p.get("market_value", 0) or 0)
                       for p in positions}

        sold_symbols: list[str] = []
        sold_proceeds = 0.0
        stop_records: list[TradeRecord] = []
        for sym, qty, reason, pct in symbols_to_sell:
            logger.info(
                f"[CUTLOSS] {mc.name}: SELLING {sym} qty={qty:.2f} "
                f"reason={reason} ({pct:.2f}%)"
            )
            try:
                stop_records.append(
                    _place_position_close(mc, sym, qty, reason, logger)
                )
                sold_symbols.append(sym)
                if peak_prices.pop(sym, None) is not None:
                    state_dirty = True
            except Exception as e:
                logger.error(f"[CUTLOSS] {mc.name}: failed to sell {sym}: {e}")

        # All stop sells placed — bounded, failure-tolerant fill poll +
        # decision-price snapshot + journal, then size redistribution
        # from the backfilled fill notionals.
        if stop_records:
            _instrument_and_journal_sells(
                mc, stop_records, TradeJournal(mc.name), logger
            )
            for record in stop_records:
                notional = float(record.notional_usd or 0.0)
                if notional <= 0 and mv_estimate.get(record.symbol, 0) > 0:
                    notional = mv_estimate[record.symbol]
                    logger.warning(
                        f"[CUTLOSS] {mc.name}: {record.symbol} fill unknown — "
                        f"using market-value estimate ${notional:,.2f} for "
                        f"proceeds"
                    )
                sold_proceeds += notional

        # Ledger of everything stopped out today — redistribution must never
        # re-buy these the same day (on 2026-06-09 seven just-stopped names
        # were re-bought and re-stopped within two hours).
        if sold_symbols:
            ledger = state.get("cutloss_sold_today") or {}
            if ledger.get("date") != today_iso:
                ledger = {"date": today_iso, "symbols": []}
            ledger["symbols"] = sorted(set(ledger["symbols"]) | set(sold_symbols))
            state["cutloss_sold_today"] = ledger
            state_dirty = True

        if state_dirty:
            save_state(state, mc)

    # Summary + redistribute (outside the lock — pure logging + new API calls)
    if sold_symbols:
        remaining = n_positions - len(sold_symbols)
        logger.info(
            f"[CUTLOSS] {mc.name}: SUMMARY — sold {len(sold_symbols)} "
            f"({', '.join(sold_symbols)}), {remaining}/{n_positions} positions remaining, "
            f"equity=${current_equity:,.2f}"
        )
        try:
            _redistribute_after_cutloss(
                mc, sold_symbols, logger, top_n=top_n, proceeds=sold_proceeds
            )
        except Exception as e:
            logger.error(f"[CUTLOSS] {mc.name}: redistribution failed: {e}")


# ═══════════════════════════════════════════════════════════════════════════
# Redistribute freed cash into model's next-best picks (NOT into survivors).
# ═══════════════════════════════════════════════════════════════════════════

def _redistribute_after_cutloss(mc: "ModelConfig", sold_symbols: list[str],
                                logger, top_n: int = 20,
                                proceeds: float | None = None) -> None:
    """Replace sold positions with the model's next-best picks, sized from
    the actual stop-sale proceeds and capped at each name's target weight.

    Flow:
      1. Wait briefly for sells to settle.
      2. Skip-guard: if drawdown is already within 1.5pp of the (leverage-
         scaled) portfolio_stop, do nothing — the next 60s scan will likely
         liquidate anyway.
      3. Look up the model's last run from state. Direct-weights strategies
         store their ranking under "weights"; ML rankers under
         "predictions" — read whichever exists (the old code read only
         "predictions", so combo_v2 always fell through to arbitrary
         set-order picks).
      4. Pick replacements (top-ranked, not held, not stopped out today).
      5. Size each buy as its share of THIS scan's sale proceeds, capped at
         the name's own target allocation (equity × weight × leverage).
         The old sizing — (total account cash − 1% buffer) ÷ (held +
         replacements), buying only the replacements — concentrated 30% of
         equity into one stock on 2026-06-10 and grew per-buy size as the
         book shrank.
      6. Any leftover cash sits as cash until the next scheduled rebalance
         (the legacy topup-into-survivors path was removed after the
         2026-05-01 / 2026-05-07 cascades).
    """
    time.sleep(2)  # let sells settle on Alpaca's side

    try:
        positions = alpaca_request("GET", "v2/positions", mc, logger=logger)
        account = alpaca_request("GET", "v2/account", mc, logger=logger)
    except Exception as e:
        logger.error(f"[REDISTRIBUTE] {mc.name}: failed to fetch positions/account: {e}")
        return

    # Skip-guard — see docstring. Widened from 1.0pp to 1.5pp after the
    # cascades showed the brake firing too late. Uses the leverage-scaled
    # stop so the guard and the tier scaler measure the same thing, and
    # scales the buffer by the same factor (a fixed 1.5pp would be only
    # 0.75pp of underlying move at 2x — half the intended brake).
    pstop_eff = _effective_portfolio_stop(mc)
    try:
        current_eq = float(account.get("equity", 0))
        last_eq = float(account.get("last_equity", 0))
    except (TypeError, ValueError):
        current_eq = last_eq = 0
    if pstop_eff is not None and current_eq > 0 and last_eq > 0:
        drawdown_pct = (current_eq / last_eq - 1) * 100
        buffer_scale = (max(1.0, float(getattr(mc, "target_leverage", 1.0) or 1.0))
                        if getattr(mc, "cutloss_scale_by_leverage", True) else 1.0)
        buffer_pp = 1.5 * buffer_scale
        skip_threshold = pstop_eff + buffer_pp
        if drawdown_pct <= skip_threshold:
            logger.warning(
                f"[REDISTRIBUTE] {mc.name}: SKIPPED — daily drawdown {drawdown_pct:+.2f}% "
                f"is within {buffer_pp:.1f}pp of portfolio_stop ({pstop_eff:+.1f}% effective); "
                f"funnelling cash into a sinking portfolio is counterproductive."
            )
            return

    cash = float(account.get("cash", 0))
    buying_power = float(account.get("buying_power", 0))
    available = min(cash, buying_power)
    equity = float(account.get("equity", 0))
    buffer = equity * 0.01  # keep 1% of equity in cash to avoid over-allocating
    available = max(0, available - buffer)

    # Deploy only what THIS scan's stop-sales freed up, never the whole
    # cash pile (which may hold days of accumulated stop proceeds that the
    # next scheduled rebalance owns). Fail-closed: a caller that can't
    # attest proceeds gets a zero budget, not the cash pile.
    budget = max(0.0, min(available, float(proceeds or 0.0)))

    if budget < 50:
        logger.info(f"[REDISTRIBUTE] {mc.name}: only ${budget:.2f} available, skipping")
        return

    held_symbols: set[str] = set()
    for p in positions:
        sym = p["symbol"]
        if sym not in sold_symbols:
            held_symbols.add(sym)

    n_to_replace = len(sold_symbols)

    # Locked read (2026-08-31 audit): this runs OUTSIDE the scan's lock
    # scope, and save_state is atomic now, but the lock also serializes
    # against an in-flight locked read-modify-write in the same process.
    with _cutloss_state_lock:
        state = load_state(mc)
    history = state.get("history", [])

    # Never re-buy a name that any scan stopped out today — not just the
    # ones from this scan.
    today_iso = datetime.now().strftime("%Y-%m-%d")
    ledger = state.get("cutloss_sold_today") or {}
    stopped_today = set(ledger.get("symbols", [])) if ledger.get("date") == today_iso else set()
    excluded = held_symbols | stopped_today | set(sold_symbols)

    leverage = max(1.0, float(getattr(mc, "target_leverage", 1.0) or 1.0))
    replacements: list[tuple[str, float]] = []
    weight_map: dict[str, float] = {}

    if history:
        latest = history[-1]
        # Target sizing per name: conviction_weights are the run's actual
        # target weights (pre-leverage fractions of equity); "weights" is
        # the direct-weights ranking (same fractions); "predictions" are
        # ML scores (ranking only, no sizing meaning).
        weight_map = (latest.get("conviction_weights")
                      or latest.get("weights") or {})
        ranking_map = weight_map or latest.get("predictions") or {}
        ranked = sorted(ranking_map.items(), key=lambda x: x[1], reverse=True)

        for sym, score in ranked:
            if sym in excluded:
                continue
            replacements.append((sym, float(score)))
            if len(replacements) >= n_to_replace:
                break

    if not replacements:
        logger.info(
            f"[REDISTRIBUTE] {mc.name}: no eligible replacement candidates "
            f"(not held, not stopped today, present in the last run's ranking); "
            f"${budget:.2f} stays in cash until the next rebalance."
        )
        return

    logger.info(
        f"[REDISTRIBUTE] {mc.name}: replacing {n_to_replace} sold position(s) "
        f"with {len(replacements)} new: {', '.join(r[0] for r in replacements)} "
        f"(budget ${budget:.2f} from stop proceeds)"
    )

    journal = TradeJournal(mc.name)
    n_bought = 0
    deployed = 0.0

    # Equal-weight fallback cap when the run carries no weight info
    # (legacy ML run with target_weights=None).
    n_book = max(len(held_symbols) + n_to_replace, top_n, 1)
    fallback_w = 1.0 / n_book

    share = budget / len(replacements)
    for sym, score in replacements:
        # Cap at the strategy's own target allocation for this name —
        # redistribution must never build a bigger position than the
        # rebalance itself would.
        target_cap = equity * weight_map.get(sym, fallback_w) * leverage
        alloc = round(min(share, target_cap), 2)
        if alloc < 10:
            continue
        bought = _place_redistribute_buy(
            mc, sym, alloc, "replacement", score, journal, logger
        )
        n_bought += bought
        if bought:
            deployed += alloc

    leftover = available - deployed

    # NOTE: prior versions topped up surviving positions with leftover.
    # That created the redistribute death spiral. Leftover cash now sits
    # idle until the next scheduled rebalance.
    if leftover > 50:
        logger.info(
            f"[REDISTRIBUTE] {mc.name}: ${leftover:.2f} held as cash until next "
            f"rebalance (topup-existing disabled to prevent procyclical averaging "
            f"down on losers)."
        )

    logger.info(
        f"[REDISTRIBUTE] {mc.name}: completed — {n_bought} buys placed, "
        f"${deployed:.2f} deployed (${leftover:.2f} held cash), "
        f"{len(held_symbols) + len(replacements)}/{top_n} target positions"
    )


def _place_redistribute_buy(mc: "ModelConfig", symbol: str, alloc: float,
                            action: str, score: float,
                            journal, logger) -> int:
    """Place a single redistribution buy order. Returns 1 on success, 0 on failure."""
    order_data = {
        "symbol": _to_alpaca_symbol(symbol),
        "notional": str(alloc),
        "side": "buy",
        "type": "market",
        "time_in_force": "day",
    }

    try:
        result = alpaca_request("POST", "v2/orders", mc, data=order_data, logger=logger)
        order_id = result.get("id", "?")
        order_status = result.get("status", "submitted")
        label = f"NEW {symbol}" if action == "replacement" else f"TOP-UP {symbol}"
        logger.info(
            f"[REDISTRIBUTE] {mc.name}: {label} ${alloc:.2f}"
            f"{f' (score={score:.4f})' if score else ''} → {order_status}"
        )

        fill_price = None
        filled_qty = 0
        if order_id and order_id != "?" and order_status not in ("rejected", "canceled", "expired"):
            try:
                final = poll_order_status(order_id, mc, logger)
                order_status = final.get("status", order_status)
                fq = final.get("filled_qty")
                fp = final.get("filled_avg_price")
                if fq and fq != "0":
                    filled_qty = float(fq)
                if fp and fp != "0":
                    fill_price = float(fp)
            except Exception:
                pass

        record = TradeRecord(
            trade_id=f"{mc.name}_redist_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}_{symbol}",
            run_id=f"{mc.name}_cutloss_{datetime.now(timezone.utc).strftime('%Y%m%d')}",
            model=mc.name,
            timestamp=datetime.now(timezone.utc).isoformat(),
            symbol=symbol,
            side="buy",
            action=f"redistribute_{action}",
            order_type="market",
            time_in_force="day",
            notional_usd=alloc,
            order_status=order_status,
            order_id=order_id,
            shares=filled_qty,
            fill_price=fill_price,
        )
        journal.log_trade(record)
        return 1

    except Exception as e:
        logger.error(f"[REDISTRIBUTE] {mc.name}: failed to buy {symbol}: {e}")
        return 0


# ═══════════════════════════════════════════════════════════════════════════
# Per-position sell + portfolio-level liquidation + soft pro-rata scaling.
# ═══════════════════════════════════════════════════════════════════════════

def _execute_cutloss_sell(mc: "ModelConfig", symbol: str, qty: float,
                          reason: str, pct: float, logger,
                          snap: dict | None = None) -> float:
    """Execute a market sell to close a position triggered by a cut-loss rule.

    LEGACY — no longer on the scan path. The hard/trailing stop path now
    places all closes first via `_place_position_close` and instruments
    them afterwards with `_instrument_and_journal_sells` (risk reduction
    before any instrumentation network call). Retained because
    pipeline.py re-exports it and it remains a correct single-symbol
    close+journal primitive for manual/operator use.

    Uses `DELETE /v2/positions/<symbol>` which closes the entire position
    atomically — handles fractional shares cleanly and never half-fills.
    Caller owns peak-price tracking; we deliberately do not touch state here.

    `snap` is the pre-fetched decision-price snapshot for this symbol
    ({"arrival", "day_open", "prev_close"} from `fetch_snapshots`); when
    provided the journal row carries decision_price / reference_open /
    prev_close and slippage_bps (sell sign convention, like core.orders).
    Instrumentation is best-effort — a missing/failed snapshot leaves the
    fields None and never affects the sell.

    Returns the filled notional in dollars (0.0 if the fill is unknown) so
    the caller can size redistribution from actual proceeds.
    """
    logger.info(
        f"[CUTLOSS] {mc.name}: SELLING {symbol} qty={qty:.2f} "
        f"reason={reason} ({pct:.2f}%)"
    )

    alpaca_sym = _to_alpaca_symbol(symbol)
    try:
        result = alpaca_request(
            "DELETE", f"v2/positions/{alpaca_sym}", mc, logger=logger,
        ) or {}
        order_id = result.get("id", "?")
        order_status = result.get("status", "accepted")

        if order_status in ("rejected", "canceled", "expired"):
            logger.error(
                f"[CUTLOSS] {mc.name}: {symbol} close order {order_status}: "
                f"{result.get('reject_reason', 'unknown')}"
            )
        else:
            logger.info(
                f"[CUTLOSS] {mc.name}: {symbol} close order placed: {order_id}, "
                f"status={order_status}"
            )

        fill_price = None
        filled_qty = qty
        if order_id and order_id != "?" and order_status not in ("rejected", "canceled", "expired"):
            try:
                final = poll_order_status(order_id, mc, logger)
                order_status = final.get("status", order_status)
                fq = final.get("filled_qty")
                fp = final.get("filled_avg_price")
                if fq and fq != "0":
                    filled_qty = float(fq)
                if fp and fp != "0":
                    fill_price = float(fp)
                logger.info(
                    f"[CUTLOSS] {mc.name}: {symbol} final status={order_status}, "
                    f"filled_qty={filled_qty}, fill_price={fill_price}"
                )
            except Exception:
                pass

        # Notional for the journal: Alpaca's `DELETE /v2/positions/<sym>`
        # doesn't return a notional, so we compute it ourselves from the
        # post-poll fill data. Falls back to 0 if either is unknown.
        notional = round(filled_qty * fill_price, 2) if (filled_qty and fill_price) else 0.0

        journal = TradeJournal(mc.name)
        record = TradeRecord(
            trade_id=f"{mc.name}_cutloss_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}_{symbol}",
            run_id=f"{mc.name}_cutloss_{datetime.now(timezone.utc).strftime('%Y%m%d')}",
            model=mc.name,
            timestamp=datetime.now(timezone.utc).isoformat(),
            symbol=symbol,
            side="sell",
            action=reason,
            order_type="market",
            time_in_force="day",
            notional_usd=notional,
            order_status=order_status,
            order_id=order_id,
            error_message=result.get("reject_reason") if order_status in ("rejected", "canceled", "expired") else None,
            shares=filled_qty,
            fill_price=fill_price,
        )
        _stamp_slippage(record, snap)
        journal.log_trade(record)
        return notional

    except Exception as e:
        logger.error(f"[CUTLOSS] {mc.name}: order failed for {symbol}: {e}")
        raise


def _stamp_slippage(record: TradeRecord, snap: dict | None) -> None:
    """Stamp decision prices + slippage on a journal record.

    Same sign convention as core.orders: +1 buy / -1 sell, so positive
    bps = execution cost either direction (a sell filling ABOVE the
    reference is favorable → negative). Best-effort — any failure leaves
    the fields None (readers treat None as "not captured", never as
    zero slippage).
    """
    try:
        snap = snap or {}
        if record.decision_price is None:
            record.decision_price = snap.get("arrival")
        if record.reference_open is None:
            record.reference_open = snap.get("day_open")
        if record.prev_close is None:
            record.prev_close = snap.get("prev_close")
        if record.fill_price:
            sign = 1.0 if record.side == "buy" else -1.0
            if record.reference_open:
                record.slippage_bps = round(
                    sign * (record.fill_price / record.reference_open - 1.0)
                    * 1e4, 2)
            if record.decision_price:
                record.slippage_vs_arrival_bps = round(
                    sign * (record.fill_price / record.decision_price - 1.0)
                    * 1e4, 2)
    except Exception:
        pass  # instrumentation must never break the journal row


def _place_position_close(mc: "ModelConfig", symbol: str, qty: float,
                          reason: str, logger) -> TradeRecord:
    """Place `DELETE /v2/positions/<sym>` and build its journal record
    WITHOUT polling or journaling.

    Batch risk-reduction paths (Tier-3 liquidation and the per-position
    hard/trailing stop batch) must get every close order onto the wire
    before any instrumentation network call —
    `_instrument_and_journal_sells` finishes the records afterwards.
    Raises if the close request itself fails (caller logs and continues
    with the remaining positions).
    """
    alpaca_sym = _to_alpaca_symbol(symbol)
    result = alpaca_request(
        "DELETE", f"v2/positions/{alpaca_sym}", mc, logger=logger,
    ) or {}
    order_id = result.get("id", "?")
    order_status = result.get("status", "accepted")

    if order_status in ("rejected", "canceled", "expired"):
        logger.error(
            f"[CUTLOSS] {mc.name}: {symbol} close order {order_status}: "
            f"{result.get('reject_reason', 'unknown')}"
        )
    else:
        logger.info(
            f"[CUTLOSS] {mc.name}: {symbol} close order placed: {order_id}, "
            f"status={order_status}"
        )

    return TradeRecord(
        trade_id=f"{mc.name}_cutloss_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}_{symbol}",
        run_id=f"{mc.name}_cutloss_{datetime.now(timezone.utc).strftime('%Y%m%d')}",
        model=mc.name,
        timestamp=datetime.now(timezone.utc).isoformat(),
        symbol=symbol,
        side="sell",
        action=reason,
        order_type="market",
        time_in_force="day",
        notional_usd=0.0,  # backfilled from the fill in the instrument pass
        order_status=order_status,
        order_id=order_id,
        error_message=result.get("reject_reason") if order_status in ("rejected", "canceled", "expired") else None,
        shares=qty,
    )


def _instrument_and_journal_sells(mc: "ModelConfig", records: list,
                                  journal, logger,
                                  total_budget: float = 25.0) -> None:
    """Best-effort fill + decision-price capture for ALREADY-PLACED stop
    sells, then journal every record.

    WHY: the 2026-07-15 soft-scale rows were journalled straight from the
    submit response (order_status=pending_new, fill_price=None) — the
    day's stop trades were blind. This pass runs strictly AFTER every
    order is placed (risk reduction first) and adds:
      1. one batched `fetch_snapshots` call → decision_price /
         reference_open / prev_close,
      2. a fill poll per order under a shared deadline (like the
         core.orders rebalance poll, but budgeted for the batch),
      3. slippage stamping via `_stamp_slippage` (sign -1 for sells).

    NOTE: the snapshot here runs AFTER the sells are placed, so the
    reference prices carry a few seconds of skew vs the true decision
    moment — acceptable for slippage instrumentation, and the price of
    never delaying a risk-reduction order (2026-07 review, finding 2).

    Latency: bounded by `total_budget` — HARD wall-clock enforcement.
    The deadline is checked before every per-order poll; each poll gets
    only the remaining budget with `final_fetch=False` (a timed-out poll
    can never add a trailing status request), and once the budget is
    exhausted the remaining records skip polling entirely. Residual
    overshoot is bounded by one in-flight HTTP request (15s socket
    timeout) started just before the deadline. This matters because the
    caller holds the global cutloss state lock for the duration —
    typically <2s in practice, since market sells fill almost instantly
    and the snapshot is one request.

    Every step is failure-tolerant: on any error the fields stay None
    and the row is journalled anyway.
    """
    if not records:
        return
    deadline = time.monotonic() + total_budget

    snapshots: dict[str, dict] = {}
    try:
        syms = sorted({r.symbol for r in records})
        snapshots = fetch_snapshots(syms, mc, logger) or {}
    except Exception as e:
        logger.warning(
            f"[CUTLOSS] {mc.name}: decision-price snapshot failed: {e} — "
            f"journaling sells without price fields"
        )
        snapshots = {}

    budget_exhausted = False
    for i, record in enumerate(records):
        try:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                if not budget_exhausted:
                    budget_exhausted = True
                    logger.warning(
                        f"[CUTLOSS] {mc.name}: instrumentation budget "
                        f"({total_budget:.0f}s) exhausted — journaling the "
                        f"remaining {len(records) - i} sell(s) without fill "
                        f"polling (orders were already placed)."
                    )
            elif (record.order_id and record.order_id != "?"
                    and record.order_status not in (
                        "rejected", "canceled", "expired", "failed")):
                final = poll_order_status(record.order_id, mc, logger,
                                          max_wait=min(remaining, 8.0),
                                          final_fetch=False)
                record.order_status = final.get("status", record.order_status)
                fq = final.get("filled_qty")
                fp = final.get("filled_avg_price")
                if fq and fq != "0":
                    record.shares = float(fq)
                if fp and fp != "0":
                    record.fill_price = float(fp)
                # `DELETE /v2/positions` responses carry no notional —
                # backfill it from the fill so downstream stats aren't 0.
                if (not record.notional_usd and record.shares
                        and record.fill_price):
                    record.notional_usd = round(
                        record.shares * record.fill_price, 2)
        except Exception:
            pass  # instrumentation must never block the journal row
        _stamp_slippage(record, snapshots.get(record.symbol))
        try:
            journal.log_trade(record)
        except Exception:
            pass  # journal failure shouldn't block the remaining records


def _liquidate_all(mc: "ModelConfig", positions: list, reason: str, logger) -> None:
    """Liquidate every position for a model (Tier 3 portfolio stop).

    Caller is responsible for wiping `state["peak_prices"]` and persisting
    the trip flag *before* calling this — so the flag + empty peak dict
    are committed atomically even if a sell fails midway through.

    Risk reduction comes first: every close order is placed before ANY
    instrumentation network call. Fill polling + decision-price capture
    run afterwards in one bounded, failure-tolerant pass (the old
    per-symbol place-then-poll loop could stall up to 8s between closes
    during exactly the sessions where liquidations batch).
    """
    logger.warning(
        f"[CUTLOSS] {mc.name}: LIQUIDATING ALL {len(positions)} positions ({reason})"
    )
    journal = TradeJournal(mc.name)
    records: list[TradeRecord] = []
    for p in positions:
        sym = p["symbol"]
        qty = float(p.get("qty", 0))
        if qty > 0:
            try:
                records.append(
                    _place_position_close(mc, sym, qty, reason, logger)
                )
            except Exception as e:
                logger.error(f"[CUTLOSS] {mc.name}: failed to liquidate {sym}: {e}")
    _instrument_and_journal_sells(mc, records, journal, logger)


def _soft_scale_portfolio(mc: "ModelConfig", positions: list,
                          daily_book_start: float, book_fraction: float,
                          tier: str, dd_pct: float, logger,
                          state: dict | None = None) -> int:
    """Scale gross exposure down to `book_fraction` of the DAY-START book
    by selling pro-rata across positions. Used by Tier 1 (0.60) and
    Tier 2 (0.30) of the soft portfolio stop.

    Validated semantics (validation/stop_grid.py, TIER_F={1:0.6, 2:0.3,
    3:0.0}): each tier crossing scales the book to `f` of the MORNING
    gross (`w = w_morning * f`), so sequential same-day crossings sell
    down against the same anchor — NOT `f` × current equity and NOT `f` ×
    the already-scaled book. WHY: on 2026-07-15 the old
    `target_mv = equity × f` rule over-sold — book ~$150k gross, equity
    ~$79k at the Tier-1 trigger → live sold ~$98k where the validated
    rule sells ~$60k (0.4 × the morning book).

    `daily_book_start` is the scanner's day-anchored gross book; a
    missing/zero anchor (mid-day restart before the anchor logic ran)
    falls back to the current book.

    Each position is partial-sold using `notional` market orders so the
    portfolio's relative weights stay roughly intact (no "let the winners
    run" bias against the model's intended shape).

    ONE SCALING PER TIER CROSSING (2026-12-29/30; the 2026-10-30 over-sale
    — see the module constants). A tier level acts once per session:
      - sells still working at the venue are netted out of every position
        before the excess is computed, so a 60s re-scan never re-sells
        what an earlier pass already sent (market sells took 1-4 minutes
        to fill that morning);
      - ORDER OF READS: the open-order list is read FIRST and the
        positions are read again AFTER it. The other order (the caller's
        positions, then the list) counts a sell that fills between the
        two reads as "not sold and not working" and sells it a second
        time; this order can only under-count the book for one tick;
      - when the open-order list cannot be read within
        `_TIER_BLIND_WINDOW_S` of a pass, a further pass AT THE SAME LEVEL
        is skipped rather than sold blind;
      - a pass that has to go out blind (a deeper level's first pass, or
        any pass once that window is over) is capped so that the tier
        notional sent today never exceeds what the level's rule sells
        from the day-start book ((1 - fraction) × base); a FIRST pass of
        the day is therefore never held back by a failed list. The cap is
        in day-start dollars: when an earlier level's sells are still
        unfilled AND prices have fallen since the open, a blind pass can
        leave the book below the level's target by that price move (worst
        simulated case: 23% of the morning book left instead of 30%). It
        never sells more dollars than the rule does;
      - a further pass at the same level only tops up a shortfall above
        `_TIER_DONE_TOL_FRAC` of the day-start book (rejected orders), at
        most `_TIER_MAX_PASSES` passes in all;
      - once the book is within that tolerance of the target, the level is
        closed for the session as soon as no more than the same tolerance
        is still in flight — or, when the level's own sells went out more
        than `_TIER_BLIND_WINDOW_S` ago, regardless of what is still
        working (a market sell that has not filled by then sits on a
        halted name). Price drift never triggers another sale.
    The session record lives in state["cutloss_tier_session"]. Positions
    the broker will not trade (frozen_symbols_today) are not part of the
    book and get no order.

    Risk reduction comes first: every sell order is placed before ANY
    instrumentation network call; fill polling + decision-price capture
    then run in one bounded, failure-tolerant pass (see
    `_instrument_and_journal_sells` — ~25s worst-case added tick latency).

    Returns the count of positions partially-or-fully sold.
    """
    if not positions:
        return 0
    now = datetime.now(timezone.utc)
    today_iso = datetime.now().strftime("%Y-%m-%d")

    # LOCKING: the scanner's tier calls happen INSIDE _cutloss_state_lock
    # (acquiring it here would deadlock — the lock is non-reentrant), so
    # locked callers MUST pass their own `state` dict: it is mutated in
    # place (their later saves keep the update) and saved through
    # immediately. The `state=None` fallback does a bare load-modify-save
    # for direct callers that hold no lock (tests). A state that cannot be
    # read never blocks the sale: the pass then runs without a session
    # record, exactly like the pre-2026-12 scaler.
    try:
        target = state if state is not None else load_state(mc)
    except Exception as e:
        logger.error(f"[CUTLOSS] {mc.name}: tier state unreadable ({e}) — "
                     f"scaling without a session record")
        target = None

    level = 2 if str(tier).strip().lower().endswith("2") else 1
    sess = (target or {}).get("cutloss_tier_session")
    if not isinstance(sess, dict) or sess.get("date") != today_iso:
        sess = {"date": today_iso, "level": 0}
    sess_level = int(sess.get("level", 0) or 0)
    if sess_level > level:
        return 0  # a deeper tier already acted today
    if sess_level == level and sess.get("done"):
        return 0  # this crossing is complete — one scaling per level
    new_crossing = sess_level < level
    last_pass_ts = sess.get("last_pass_ts")           # any level, today
    day_sold = _num(sess.get("day_sold_usd")) or 0.0  # every tier pass today
    age = tier_pass_age_s({"cutloss_tier_session": sess}, now)
    recent_pass = age is not None and age < _TIER_BLIND_WINDOW_S

    # The venue's working sells FIRST, the positions AFTER (see ORDER OF
    # READS above). When the second read fails the caller's positions
    # (taken just before the list) are used — except right after a pass,
    # when a sell that filled between the two reads would be counted as
    # unsold: that tick is treated as blind.
    frozen = frozen_symbols_today(target, today_iso)
    prices = {p.get("symbol"): _num(p.get("current_price")) or 0.0
              for p in positions}
    pending, listed = _open_sell_notional(mc, logger, prices)
    fresh = _reread_positions(mc, logger)
    if fresh is not None:
        positions = fresh
    elif recent_pass:
        listed = False

    live = [p for p in positions
            if p.get("symbol") not in frozen and _pos_mv(p) > 0]
    total_mv = sum(_pos_mv(p) for p in live)
    if total_mv <= 0:
        return 0
    book_base = (daily_book_start
                 if daily_book_start and daily_book_start > 0 else total_mv)
    target_mv = book_base * book_fraction

    if new_crossing:
        sess = {"date": today_iso, "level": level, "passes": 0,
                "done": False, "base": round(book_base, 2),
                "fraction": book_fraction, "sold_usd": 0.0,
                "started_ts": now.isoformat(),
                **({"last_pass_ts": last_pass_ts} if last_pass_ts else {}),
                **({"day_sold_usd": round(day_sold, 2)} if day_sold else {})}

    def _persist() -> None:
        if target is None:
            return
        try:
            target["cutloss_tier_session"] = sess
            save_state(target, mc)
        except Exception as e:
            logger.error(f"[CUTLOSS] {mc.name}: tier session write failed: {e}")

    blind_cap = None
    if not listed:
        if recent_pass and not new_crossing:
            logger.warning(
                f"[CUTLOSS] {mc.name}: {tier} — the venue's open orders "
                f"(or the positions behind them) are unreadable "
                f"{age:.0f}s after a tier pass; not selling blind, retrying "
                f"at the next tick."
            )
            return 0
        pending = {}
        blind_cap = max((1.0 - book_fraction) * book_base - day_sold, 0.0)

    eff = {p.get("symbol"): max(_pos_mv(p) - float(pending.get(p.get("symbol"), 0.0)), 0.0)
           for p in live}
    total_eff = sum(eff.values())
    in_flight = max(total_mv - total_eff, 0.0)
    excess_mv = total_eff - target_mv
    if blind_cap is not None and excess_mv > blind_cap:
        logger.warning(
            f"[CUTLOSS] {mc.name}: {tier} — open orders unreadable; this "
            f"pass is capped at ${blind_cap:,.2f} (the level's rule sells "
            f"{(1.0 - book_fraction) * 100:.0f}% of the day-start book "
            f"${book_base:,.2f} in all; ${day_sold:,.2f} of tier sells "
            f"already went out today) instead of ${excess_mv:,.2f}."
        )
        excess_mv = blind_cap
    tol = max(_TIER_DONE_TOL_FRAC * book_base, _TIER_INFLIGHT_EPS_USD)

    if excess_mv <= (0.0 if new_crossing else tol) or total_eff <= 0:
        # At (or within tolerance of) the tier target once the working
        # sells are counted. Close the level — only on a tick that could
        # see the venue — when nothing material is still in flight, or
        # when this level's own sells are older than the blind window
        # (whatever still works by then is stuck; the level has ordered
        # all it is going to). Otherwise wait for the fills.
        own_passes = int(sess.get("passes", 0) or 0)
        settled = in_flight <= tol or (own_passes > 0 and not recent_pass)
        if listed and settled and not sess.get("done"):
            sess["done"] = True
            sess["done_ts"] = now.isoformat()
            _persist()
            if int(sess.get("passes", 0) or 0) > 0:
                logger.info(
                    f"[CUTLOSS] {mc.name}: {tier} complete — book "
                    f"${total_mv:,.2f} vs target ${target_mv:,.2f} "
                    f"({book_fraction*100:.0f}% of the day-start book "
                    f"${book_base:,.2f}) after {sess.get('passes')} pass(es); "
                    f"level closed for the session."
                )
        return 0

    if int(sess.get("passes", 0) or 0) >= _TIER_MAX_PASSES:
        logger.error(
            f"[CUTLOSS] {mc.name}: {tier} still ${excess_mv:,.2f} above "
            f"target after {_TIER_MAX_PASSES} passes — giving up at this "
            f"level for the session (deeper tiers stay armed)."
        )
        sess["done"] = True
        sess["gave_up"] = True
        sess["done_ts"] = now.isoformat()
        _persist()
        return 0

    fraction_to_sell = min(max(excess_mv / total_eff, 0.0), 1.0)
    journal = TradeJournal(mc.name)
    reason = f"soft_scale_{tier.lower()}"
    records: list[TradeRecord] = []
    n_failed = 0

    # Phase 1 — place EVERY sell order (no instrumentation network calls
    # until the whole batch is on the wire).
    for p in live:
        sym = p["symbol"]
        mv_eff = eff.get(sym, 0.0)
        if mv_eff <= 0:
            continue
        sell_notional = round(mv_eff * fraction_to_sell, 2)
        if sell_notional < 5.0:
            continue  # skip dust slices
        alpaca_sym = _to_alpaca_symbol(sym)
        try:
            resp = alpaca_request(
                "POST", "v2/orders", mc,
                data={
                    "symbol": alpaca_sym,
                    "notional": sell_notional,
                    "side": "sell",
                    "type": "market",
                    "time_in_force": "day",
                },
                logger=logger,
            ) or {}
            status = resp.get("status", "submitted")
            logger.info(
                f"[CUTLOSS] {mc.name}: {tier} partial-sell {sym} "
                f"${sell_notional:.2f} ({fraction_to_sell*100:.1f}% of "
                f"position) reason={reason} status={status}"
            )
            ts = datetime.now(timezone.utc)
            records.append(TradeRecord(
                trade_id=f"{mc.name}_softscale_{ts.strftime('%Y%m%d_%H%M%S')}_{sym}",
                run_id=f"{mc.name}_softscale_{ts.strftime('%Y%m%d')}",
                model=mc.name,
                timestamp=ts.isoformat(),
                symbol=sym,
                side="sell",
                action=reason,
                order_type="market",
                time_in_force="day",
                notional_usd=sell_notional,
                order_id=resp.get("id"),
                order_status=status,
                current_price=float(p.get("current_price", 0) or 0),
            ))
        except Exception as e:
            n_failed += 1
            logger.error(
                f"[CUTLOSS] {mc.name}: {tier} partial-sell failed for {sym}: {e}"
            )

    if records:
        # The pass is on the wire: record it BEFORE the (up to ~25s)
        # instrumentation step so the next tick knows about it.
        placed_usd = sum(float(r.notional_usd or 0.0) for r in records)
        sess["passes"] = int(sess.get("passes", 0) or 0) + 1
        sess["last_pass_ts"] = datetime.now(timezone.utc).isoformat()
        sess["sold_usd"] = round(
            float(sess.get("sold_usd", 0.0) or 0.0) + placed_usd, 2)
        sess["day_sold_usd"] = round(day_sold + placed_usd, 2)
        if target is not None and not sess.get("bookkeeping_done"):
            # Gate-cadence bookkeeping (core/gate_update.py): the tier cut
            # shrinks the book by (1 - fraction_to_sell) relative to what
            # the gate had applied — record it so tomorrow's daily gate
            # pass scales against the book's TRUE cumulative multiplier.
            # Written ONCE per crossing (a top-up pass completes the same
            # cut; it used to compound the multipliers on every pass).
            # Optimistic (before fills confirm), same convention as the
            # tier targets; the next rebalance resets it. Tier cuts are
            # STICKY until then (stop_grid semantics, 2026-08-31 audit):
            # the floor caps the daily gate pass's target so a recovered
            # gate never re-buys this cut.
            try:
                applied = target.get("applied_exposure_multiplier")
                if applied is not None and float(applied) > 0:
                    # The share of the pre-crossing book this crossing
                    # keeps. Equal to 1 - fraction_to_sell on a normal
                    # pass; on a capped blind pass the book it cuts from
                    # is target + cap, not the (not yet shrunk) positions.
                    cut_from = target_mv + excess_mv
                    kept = (target_mv / cut_from if cut_from > 0
                            else 1.0 - fraction_to_sell)
                    target["applied_exposure_multiplier"] = round(
                        float(applied) * kept, 4)
                    floor = float(target.get("tier_floor_multiplier", 1.0) or 1.0)
                    target["tier_floor_multiplier"] = round(floor * kept, 4)
                sess["bookkeeping_done"] = True
            except Exception as e:
                logger.error(
                    f"[CUTLOSS] {mc.name}: gate-multiplier update failed: {e}")
        _persist()
    elif n_failed == 0:
        # Nothing was sellable (every slice below the $5 dust floor):
        # the level is as complete as it can get.
        sess["done"] = True
        sess["done_ts"] = now.isoformat()
        _persist()
        return 0

    # Phase 2 — all sells placed: best-effort fill poll + decision-price
    # snapshot, then journal (rows are written even if every capture
    # step fails — never blocks or precedes risk reduction).
    _instrument_and_journal_sells(mc, records, journal, logger)

    n_sold = len(records)
    logger.info(
        f"[CUTLOSS] {mc.name}: {tier} scaled {n_sold} positions pro-rata "
        f"(sold ~{fraction_to_sell*100:.1f}% of each, ${excess_mv:,.2f} "
        f"excess over {book_fraction*100:.0f}% of the day-start book "
        f"${book_base:,.2f} — stop_grid TIER_F), DD was {dd_pct:+.2f}%"
        + (f"; ${in_flight:,.2f} of earlier sells still working were "
           f"netted out" if in_flight > _TIER_INFLIGHT_EPS_USD else "")
        + (f"; pass {sess.get('passes')}/{_TIER_MAX_PASSES} at this level"
           if records else "")
        + (f"; {n_failed} order(s) failed" if n_failed else "")
        + "."
    )
    return n_sold
