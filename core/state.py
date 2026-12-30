"""Per-model run state — JSON-on-disk, one file per model.

State persists between runs (cron-driven daily pipeline). Tracks the last
rebalance time, the run counter, and the rolling history of past run
summaries. The cutloss scanner also stores its peak-prices and
portfolio-stop trip flag here under separate keys.

Schema is intentionally untyped (`dict`) — both this module and the
cutloss scanner add keys to it freely, and a strict schema would just
ratchet up coupling for no real safety win.
"""

from __future__ import annotations

import json
import os
import threading
import time
from datetime import datetime, timedelta
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:  # avoid circular import at runtime
    from pipeline import ModelConfig


# Serialises read-modify-write windows on the state file between the 60s
# cutloss scanner and the daily pipeline (both run in the dashboard
# process). Lives here so both core.risk and core.runner can share it
# without an import cycle.
state_lock = threading.Lock()

# Keys owned by the cutloss scanner. The pipeline holds its loaded state
# dict across a multi-minute rebalance; before saving it must re-read the
# disk copy and adopt these keys, or a stop that fired mid-rebalance gets
# erased (trip flag, cool-down, sold-today ledger, peaks, daily anchors).
#
# daily_book_start / daily_book_start_date have TWO writers — the
# scanner's ~09:30 first-tick anchor and the runner's post-rebalance
# refresh (core.risk.refresh_daily_book_anchor_after_rebalance) — but
# both write straight to disk under state_lock, so the disk copy is
# always the authoritative one to adopt here. Before these keys were
# listed, a pipeline run whose Step-2 snapshot predated the scanner's
# anchor would silently drop it at the merged save.
SCANNER_OWNED_KEYS = (
    "peak_prices",
    "daily_portfolio_start",
    "daily_portfolio_start_date",
    "daily_book_start",
    "daily_book_start_date",
    "portfolio_stop_tripped_date",
    "reentry_cooldown_until",
    "cutloss_sold_today",
    # Gate-cadence tracking (core/gate_update.py): the applied multiplier
    # is written straight to disk under the lock by THREE writers — the
    # rebalance path, the daily gate pass, and the tier scaler — so the
    # pipeline's merged save must always adopt the disk copy.
    # tier_floor_multiplier: cumulative tier-cut fraction for the current
    # rebalance cycle (stop_grid cuts persist to the next rebalance —
    # 2026-08-31 audit); gate_ref: rebalance-time {gross_pre_gate,
    # max_gross_exposure} so the daily pass can re-apply the gross cap;
    # gate_data_skips: consecutive thin-data gate-pass skips (stall alarm).
    "applied_exposure_multiplier",
    "tier_floor_multiplier",
    "gate_ref",
    "gate_data_skips",
    "gate_update_history",
    # Scanner heartbeat + session minimum drawdown (2026-10-15): written
    # every tick so 'did the stop look, and how close did it come?' is
    # auditable from state instead of from Alpaca's intraday history.
    "cutloss_last_tick_ts",
    "cutloss_daily_min_dd_pct",
    "cutloss_daily_min_dd_date",
    "cutloss_daily_min_dd_ts",
    "cutloss_near_miss_warned_date",
    # 2026-12-29. cutloss_anchor_check: the session baseline check's
    # record ({date, status, anchor, last_equity, gap, frozen: {symbol:
    # value}, added, ...}) — which positions the broker will not trade
    # today and what was added to last_equity because of them.
    # cutloss_tier_session: {date, level, passes, done, last_pass_ts, ...}
    # — the one-scaling-per-tier-crossing record. A pipeline save that
    # dropped it mid-rebalance would let the same tier sell a second time
    # (the 2026-10-30 over-sale).
    "cutloss_anchor_check",
    "cutloss_tier_session",
)

# ── "This slot's rebalance is trading" marker (2026-12-30) ──────────────
# The validated stop grid rebalances FIRST and checks the tiers AFTER,
# against the post-rebalance book. Live, the 60s scanner kept ticking
# while a rebalance traded: a Tier 1/2 pass in that window sized its sale
# against the morning (pre-rebalance) anchor on a book the rebalance was
# still resizing — under-cut, over-cut, or a cut the rebalance's own
# bookkeeping then erased (review 2026-12-30, four reproduced outcomes).
# The runner sets this marker just before a non-dry rebalance starts
# trading and clears it after the post-rebalance anchor refresh and gate
# bookkeeping; while it is set the scanner holds Tier 1 and Tier 2 (never
# Tier 3 — a full liquidation is right on any book). The tier then acts at
# the first tick after the rebalance, against the new anchor.
# In-process on purpose: scanner and pipeline share the dashboard process,
# and a marker that dies with the process can never be left behind by a
# crash. A marker older than REBALANCE_HOLD_MAX_S is ignored.
REBALANCE_HOLD_MAX_S = 900.0
_rebalance_trading: dict[str, float] = {}
_rebalance_trading_lock = threading.Lock()


def set_rebalance_trading(name: str, on: bool) -> None:
    """Mark (or clear) that slot `name`'s rebalance is trading. Never raises."""
    try:
        with _rebalance_trading_lock:
            if on:
                _rebalance_trading[str(name)] = time.monotonic()
            else:
                _rebalance_trading.pop(str(name), None)
    except Exception:
        pass


def rebalance_trading(name: str) -> bool:
    """True while slot `name`'s rebalance is trading (marker set and
    younger than REBALANCE_HOLD_MAX_S). Never raises."""
    try:
        with _rebalance_trading_lock:
            since = _rebalance_trading.get(str(name))
            if since is None:
                return False
            if time.monotonic() - since > REBALANCE_HOLD_MAX_S:
                _rebalance_trading.pop(str(name), None)
                return False
            return True
    except Exception:
        return False


def load_state(mc: "ModelConfig") -> dict:
    """Load pipeline state from JSON for a specific model.

    Returns a fresh empty-history dict if the state file doesn't exist
    (first run for this slot).
    """
    mc.state_path.parent.mkdir(parents=True, exist_ok=True)
    if mc.state_path.exists():
        return json.loads(mc.state_path.read_text())
    return {"last_rebalance": None, "last_run": None, "run_count": 0, "history": []}


def save_state(state: dict, mc: "ModelConfig") -> None:
    """Save pipeline state to JSON for a specific model.

    Atomic (write-to-temp + os.replace, 2026-08-31 audit): the dashboard
    and other processes read these files without the in-process lock, so
    a plain write_text could hand them a torn file mid-write."""
    mc.state_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = mc.state_path.with_name(mc.state_path.name + ".tmp")
    tmp.write_text(json.dumps(state, indent=2, default=str))
    os.replace(tmp, mc.state_path)


def merge_scanner_state(state: dict, mc: "ModelConfig") -> dict:
    """Adopt the scanner-owned keys from the on-disk state into `state`.

    Call (under `state_lock`) right before the pipeline saves a state dict
    it has held across a long-running rebalance. If a Tier-3 portfolio
    stop tripped while the pipeline was working, also honor the scanner's
    last_rebalance=None so the post-cool-down re-entry still happens.
    """
    disk = load_state(mc)
    for key in SCANNER_OWNED_KEYS:
        if key in disk:
            state[key] = disk[key]
        else:
            state.pop(key, None)
    today_iso = datetime.now().strftime("%Y-%m-%d")
    if disk.get("portfolio_stop_tripped_date") == today_iso:
        state["last_rebalance"] = disk.get("last_rebalance")
    return state


def trading_days_between(start: datetime, end: datetime) -> int:
    """Count Mon–Fri days strictly between `start` and `end`.

    Holidays aren't subtracted — overshooting by a day on the rebalance
    cadence is harmless and avoids importing the holiday calendar here.
    Same-day returns 0.
    """
    if end <= start:
        return 0
    days = 0
    cur = start.date() + timedelta(days=1)
    end_date = end.date()
    while cur <= end_date:
        if cur.weekday() < 5:
            days += 1
        cur = cur + timedelta(days=1)
    return days


def should_rebalance(state: dict, horizon_days: int, force: bool = False) -> bool:
    """Return True if `horizon_days` trading days have passed since the
    last rebalance (or if `force` is set, or if it's never run).

    `horizon_days` is passed in (instead of imported from pipeline.HORIZON)
    so this module stays decoupled from the pipeline-level config.
    """
    if force:
        return True
    last = state.get("last_rebalance")
    if last is None:
        return True
    last_date = datetime.fromisoformat(last)
    return trading_days_between(last_date, datetime.now()) >= horizon_days
