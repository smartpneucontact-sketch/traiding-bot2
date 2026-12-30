"""Tests for the 2026-12-29 risk-layer fixes (AUCTION1 report section 10).

1. SESSION BASELINE. Alpaca's `last_equity` left a frozen position (TECH,
   cash merger never booked on paper) out of the previous close while the
   live `equity` kept counting it: from 2026-12-04 the scanner saw every
   session start +15% / +17% / +27% "up" and Tier 1 needed a true one-day
   loss of about -20% / -21% / -28%. The baseline is now checked against
   the broker's own position data and corrected only by the value of
   positions the broker itself reports as not tradable.

2. ONE SCALING PER TIER CROSSING. On 2026-10-30 Tier 1 fired at 09:30, the
   market sells took 1-4 minutes to fill, and every 60s tick re-sold the
   same excess; the 09:35 gate pass then replaced the day anchor with the
   already-cut book and the tier cut it again. $129,224 of a $136,761 book
   was sold where the rule sells $54,704.

3. REVIEW ROUND (2026-12-30, before the deploy). An independent review of
   1 and 2 reproduced ten more scenarios — two broker reads a moment
   apart, fills landing between them, a sell stuck on a halted name, an
   unreadable order list at a Tier 2 crossing, a tier pass while the
   slot's rebalance trades, the frozen position inside the rebalance
   bookkeeping. Each has its test in section 4.

Every scanner test runs on a pinned clock (`Clock`): nothing here depends
on the wall clock or on the time of day the suite runs.

Run:  /opt/anaconda3/bin/python3 -m pytest tests/test_dec29_fixes.py -v
"""
from __future__ import annotations

import logging
import os
import sys
import tempfile
from datetime import datetime, timedelta, timezone
from pathlib import Path

os.environ.setdefault("DATA_DIR", os.environ.get("DATA_DIR") or tempfile.mkdtemp(prefix="combo_test_data_"))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd
import pytest

from core.alpaca import AlpacaHTTPError
from core.combo_strategy import ComboConfig
from core.config import ModelConfig
import core.gate_update as gu
import core.risk as risk_mod
import core.state as state_mod
from core.state import (SCANNER_OWNED_KEYS, load_state, merge_scanner_state,
                        rebalance_trading, save_state, set_rebalance_trading)

logger = logging.getLogger("test_dec29")

TODAY = "2026-12-30"


# ───────────────────────────── harness ──────────────────────────────────

class Clock(datetime):
    """A datetime whose now() is whatever the test says it is."""
    current = datetime(2026, 12, 30, 14, 30, 5, tzinfo=timezone.utc)   # 09:30:05 ET

    @classmethod
    def now(cls, tz=None):
        if tz is None:
            return cls.current.replace(tzinfo=None)
        return cls.current.astimezone(tz)

    @classmethod
    def advance(cls, seconds: float) -> None:
        cls.current = cls.current + timedelta(seconds=seconds)


@pytest.fixture(autouse=True)
def pinned_clock(monkeypatch):
    Clock.current = datetime(2026, 12, 30, 14, 30, 5, tzinfo=timezone.utc)
    monkeypatch.setattr(risk_mod, "datetime", Clock)
    monkeypatch.setattr(gu, "datetime", Clock)
    state_mod._rebalance_trading.clear()
    yield
    state_mod._rebalance_trading.clear()


def make_mc(tmp_path, **kw) -> ModelConfig:
    defaults = dict(name="combo_v2", model_path=Path("/nonexistent/model.pkl"),
                    feature_version="combo", alpaca_key="k", alpaca_secret="s",
                    state_path=tmp_path / "state.json", enable_cutloss=True,
                    target_leverage=2.0, cutloss_portfolio_stop=-4.0,   # Tier 1 at -8%
                    cutloss_scale_by_leverage=True,
                    cutloss_hard_stop=None, cutloss_trailing_stop=None)
    defaults.update(kw)
    return ModelConfig(**defaults)


class StubJournal:
    jsonl_path = "/dev/null"

    def __init__(self, *a, **kw):
        self.records = []

    def log_trade(self, record):
        self.records.append(record)


def _seed(mc, **keys):
    st = load_state(mc)
    st.update(keys)
    save_state(st, mc)
    return st


class Broker:
    """A paper venue small enough to reason about.

    Positions carry the fields Alpaca really sends (lastday_price,
    unrealized_intraday_pl, change_today, asset_marginable). Notional
    market sells stay WORKING until the test fills them — the property of
    the real venue that the 2026-10-30 over-sale turned on. `last_equity`
    is whatever the test says the broker reports (it may leave a frozen
    position out, as Alpaca did for TECH).
    """

    def __init__(self, positions: dict, cash: float, last_equity: float,
                 inactive=()):
        # symbol -> {"qty", "price", "lastday", "marginable"}
        self.pos = {s: dict(p) for s, p in positions.items()}
        self.cash = float(cash)
        self.last_equity = float(last_equity)
        self.inactive = set(inactive)
        self.working: list[dict] = []
        self.placed: list[dict] = []        # every accepted order
        self.attempts: list[str] = []       # every POST / close, accepted or not
        self.reject: set[str] = set()       # symbols whose orders fail
        self.listing_fails = False
        self.list_calls = 0
        self.lookups: list[str] = []
        self.lookup_fails = False
        self.lookup_fail_syms: set[str] = set()
        # One-shot callbacks around the open-order read: the venue moves
        # between two reads of the same tick (fills land, prices move).
        self.before_list = None
        self.after_list = None
        # The positions read that FOLLOWS an open-order read fails.
        self.reread_fails = False
        self._list_read = False
        self.position_reads = 0
        # Dollars the ACCOUNT read is ahead of (+) or behind (-) the
        # positions read of the same tick (two reads a moment apart).
        self.account_skew = 0.0
        self._n = 0

    # ── what Alpaca would answer ──
    def book(self, exclude=()) -> float:
        return sum(p["qty"] * p["price"] for s, p in self.pos.items()
                   if s not in exclude and p["qty"] > 0)

    def equity(self) -> float:
        return self.cash + self.book()

    def positions_payload(self) -> list[dict]:
        rows = []
        for s, p in self.pos.items():
            if p["qty"] <= 0:
                continue
            rows.append({
                "symbol": s, "qty": str(p["qty"]),
                "avg_entry_price": str(p.get("entry", p["lastday"])),
                "current_price": str(p["price"]),
                "lastday_price": str(p["lastday"]),
                "market_value": str(p["qty"] * p["price"]),
                "unrealized_intraday_pl": str(p["qty"] * (p["price"] - p["lastday"])),
                "change_today": str(p["price"] / p["lastday"] - 1.0),
                "asset_marginable": p.get("marginable", True),
            })
        return rows

    def request(self, method, path, mc, data=None, logger=None, **kw):
        if method == "GET" and path == "v2/positions":
            self.position_reads += 1
            after_list, self._list_read = self._list_read, False
            if after_list and self.reread_fails:
                raise AlpacaHTTPError("Alpaca GET v2/positions: 504 timeout", status_code=504)
            return self.positions_payload()
        if method == "GET" and path == "v2/account":
            return {"equity": str(self.equity() + self.account_skew),
                    "last_equity": str(self.last_equity), "buying_power": "1000000"}
        if method == "GET" and path.startswith("v2/orders?status=open"):
            self.list_calls += 1
            self._list_read = True
            if self.before_list:
                cb, self.before_list = self.before_list, None
                cb()
            if self.listing_fails:
                raise AlpacaHTTPError("Alpaca GET v2/orders: 429 rate limit", status_code=429)
            rows = [dict(o) for o in self.working]
            if self.after_list:
                cb, self.after_list = self.after_list, None
                cb()
            return rows
        if method == "POST" and path == "v2/orders":
            sym = data["symbol"]
            self.attempts.append(sym)
            if sym in self.inactive:
                raise AlpacaHTTPError(
                    f'Alpaca POST v2/orders: 422 {{"code":40010001,"message":"asset {sym} is not active"}}',
                    status_code=422)
            if sym in self.reject:
                raise AlpacaHTTPError("Alpaca POST v2/orders: 403 insufficient qty", status_code=403)
            self._n += 1
            order = {"id": f"o{self._n}", "symbol": sym, "side": data["side"],
                     "type": data["type"], "notional": str(data["notional"]), "qty": None,
                     "filled_qty": "0", "filled_avg_price": None, "status": "accepted"}
            self.placed.append(dict(order))
            self.working.append(order)
            return dict(order)
        if method == "DELETE" and path.startswith("v2/positions/"):
            sym = path.rsplit("/", 1)[1]
            self.attempts.append(sym)
            if sym in self.inactive:
                raise AlpacaHTTPError(
                    f'Alpaca DELETE v2/positions/{sym}: 422 {{"code":40010001,"message":"asset {sym} is not active"}}',
                    status_code=422)
            self._n += 1
            self.placed.append({"id": f"o{self._n}", "symbol": sym, "side": "sell", "close": True})
            p = self.pos[sym]
            self.cash += p["qty"] * p["price"]
            p["qty"] = 0.0
            return {"id": f"o{self._n}", "status": "accepted"}
        raise AssertionError(f"unexpected call {method} {path}")

    def lookup(self, mc, sym, logger=None):
        """Stand-in for the Alpaca asset endpoint."""
        self.lookups.append(sym)
        if self.lookup_fails or sym in self.lookup_fail_syms:
            return None
        return sym in self.inactive

    # ── what the test does to the venue ──
    def fill(self, fraction: float = 1.0, only=None) -> None:
        """Fill `fraction` of what each working sell still owes (`only`:
        just these symbols — the others keep working, like a sell on a
        halted name)."""
        still = []
        for o in self.working:
            if only is not None and o["symbol"] not in only:
                still.append(o)
                continue
            p = self.pos[o["symbol"]]
            done_usd = float(o["filled_qty"]) * float(o["filled_avg_price"] or 0.0)
            owed = float(o["notional"]) - done_usd
            take = owed * fraction
            p["qty"] -= take / p["price"]
            self.cash += take
            new_qty = float(o["filled_qty"]) + take / p["price"]
            o["filled_qty"] = str(new_qty)
            o["filled_avg_price"] = str((done_usd + take) / new_qty) if new_qty else None
            if fraction < 1.0 - 1e-12:
                o["status"] = "partially_filled"
                still.append(o)
        self.working = still

    def move(self, pct: float, exclude=()) -> None:
        for s, p in self.pos.items():
            if s not in exclude:
                p["price"] *= (1.0 + pct)

    def sold(self) -> float:
        return sum(float(o["notional"]) for o in self.placed if "notional" in o)


def wire(monkeypatch, broker: Broker) -> StubJournal:
    journal = StubJournal()
    monkeypatch.setattr(risk_mod, "alpaca_request", broker.request)
    monkeypatch.setattr(risk_mod, "_asset_untradable", broker.lookup)
    monkeypatch.setattr(risk_mod, "fetch_snapshots", lambda *a, **kw: {})
    monkeypatch.setattr(risk_mod, "poll_order_status",
                        lambda oid, mc_, lg, **kw: {"status": "accepted"})
    monkeypatch.setattr(risk_mod, "TradeJournal", lambda name: journal)
    return journal


def tick(mc, seconds: float = 60.0) -> None:
    risk_mod._cutloss_scan_model(mc, logger)
    Clock.advance(seconds)


# The primary slot on 2026-12-29, simplified to three tradable names: true
# previous close $67,274.09, of which TECH (frozen, 120.20951968 sh at
# $72.99) is $8,774.09 — the part Alpaca's last_equity ($58,500.00) omits.
TECH_QTY, TECH_PX = 120.20951968, 72.99
TECH_MV = TECH_QTY * TECH_PX


def december_broker(move_pct: float = 0.0, **kw) -> Broker:
    b = Broker(
        positions={
            "AAA": {"qty": 600.0, "price": 100.0, "lastday": 100.0},
            "BBB": {"qty": 400.0, "price": 100.0, "lastday": 100.0},
            "CCC": {"qty": 200.0, "price": 100.0, "lastday": 100.0},
            "TECH": {"qty": TECH_QTY, "price": TECH_PX, "lastday": TECH_PX,
                     "marginable": False},
        },
        cash=-61_500.0,
        last_equity=120_000.0 - 61_500.0,        # 58,500.00: TECH left out
        inactive={"TECH"}, **kw)
    b.move(move_pct, exclude={"TECH"})
    return b


TRUE_PREV_CLOSE = 58_500.0 + TECH_MV             # 67,274.09


# ═══════════════════ 1. the session baseline ════════════════════════════

def test_frozen_position_is_added_to_the_baseline(tmp_path, monkeypatch, caplog):
    """A -1.0% morning. The old baseline read it as +13.8%."""
    mc = make_mc(tmp_path)
    b = december_broker(move_pct=-672.74 / 120_000.0)        # true -1.00%
    wire(monkeypatch, b)
    caplog.set_level(logging.INFO)
    tick(mc)
    st = load_state(mc)
    chk = st["cutloss_anchor_check"]
    assert chk["status"] == "explained" and chk["date"] == TODAY
    assert list(chk["frozen"]) == ["TECH"]
    assert chk["frozen"]["TECH"] == pytest.approx(TECH_MV, abs=0.01)
    assert chk["added"] == pytest.approx(TECH_MV, abs=0.01)
    assert chk["gap"] == pytest.approx(TECH_MV, abs=0.01)
    assert st["daily_portfolio_start"] == pytest.approx(TRUE_PREV_CLOSE, abs=0.01)
    assert st["cutloss_daily_min_dd_pct"] == pytest.approx(-1.0, abs=0.01)
    # what the old code measured the same morning from
    assert b.equity() / b.last_equity - 1.0 == pytest.approx(0.138, abs=0.002)
    # one lookup settled it (TECH sorts first: not marginable, value = gap)
    assert b.lookups == ["TECH"]
    # the tier book leaves the frozen position out
    assert st["daily_book_start"] == pytest.approx(b.book(exclude={"TECH"}), abs=0.01)
    msgs = [r.message for r in caplog.records]
    assert any("session anchor" in m and "the broker leaves out" in m for m in msgs)
    assert any("BASELINE CORRECTED" in m and "TECH" in m for m in msgs)
    assert not b.placed


def test_a_true_minus_nine_percent_day_now_reaches_tier1(tmp_path, monkeypatch):
    """Tradable book -5% → true drawdown -8.92%. From the broker's
    last_equity the same morning reads +4.7%: no tier, as on the 17
    sessions of December. Tier 1 now fires, on the tradable book only."""
    mc = make_mc(tmp_path)
    b = december_broker(move_pct=-0.05)
    assert b.equity() / TRUE_PREV_CLOSE - 1.0 == pytest.approx(-0.0892, abs=0.0002)
    assert b.equity() / b.last_equity - 1.0 == pytest.approx(0.0474, abs=0.0002)
    wire(monkeypatch, b)
    tick(mc)
    st = load_state(mc)
    assert st["cutloss_daily_min_dd_pct"] == pytest.approx(-8.92, abs=0.02)
    # 40% of each TRADABLE position; nothing even attempted on TECH
    by_sym = {o["symbol"]: float(o["notional"]) for o in b.placed}
    assert by_sym == pytest.approx({"AAA": 22_800.0, "BBB": 15_200.0, "CCC": 7_600.0})
    assert "TECH" not in b.attempts
    assert st["cutloss_tier_session"]["level"] == 1


def test_consistent_books_need_no_lookup(tmp_path, monkeypatch):
    """The ordinary day: last_equity and the positions agree. No asset
    lookup, no correction, baseline = last_equity exactly as before."""
    mc = make_mc(tmp_path)
    b = Broker({"AAA": {"qty": 600.0, "price": 98.0, "lastday": 100.0},
                "BBB": {"qty": 400.0, "price": 99.0, "lastday": 100.0}},
               cash=-50_000.0, last_equity=50_000.0)
    wire(monkeypatch, b)
    tick(mc)
    st = load_state(mc)
    assert st["cutloss_anchor_check"]["status"] == "consistent"
    assert st["cutloss_anchor_check"]["gap"] == pytest.approx(0.0, abs=0.01)
    assert st["daily_portfolio_start"] == pytest.approx(50_000.0)
    assert b.lookups == [] and not st["cutloss_anchor_check"]["frozen"]


def test_small_gap_inside_tolerance_is_ignored(tmp_path, monkeypatch):
    """An overnight dividend credit (0.3% of equity) is not a frozen
    position: within the 0.5% tolerance nothing is looked up or added."""
    mc = make_mc(tmp_path)
    b = Broker({"AAA": {"qty": 1000.0, "price": 100.0, "lastday": 100.0}},
               cash=-50_000.0 + 150.0, last_equity=50_000.0)
    wire(monkeypatch, b)
    tick(mc)
    chk = load_state(mc)["cutloss_anchor_check"]
    assert chk["status"] == "consistent" and chk["gap"] == pytest.approx(150.0, abs=0.01)
    assert load_state(mc)["daily_portfolio_start"] == pytest.approx(50_000.0)
    assert b.lookups == []


def test_unexplained_gap_changes_nothing_and_is_loud(tmp_path, monkeypatch, caplog):
    """A material gap no non-tradable position explains: the baseline
    stays last_equity (no guess is ever traded on). The check is repeated
    on the next ticks — the two broker reads it compares are a moment
    apart — and when the gap still stands after five, an ERROR is logged."""
    mc = make_mc(tmp_path)
    b = Broker({"AAA": {"qty": 600.0, "price": 100.0, "lastday": 100.0},
                "BBB": {"qty": 400.0, "price": 99.0, "lastday": 100.0},
                "SML": {"qty": 40.0, "price": 100.0, "lastday": 100.0}},
               cash=-54_000.0 + 5_000.0, last_equity=50_000.0)     # +$5k unexplained
    wire(monkeypatch, b)
    caplog.set_level(logging.INFO)
    tick(mc)
    st = load_state(mc)
    chk = st["cutloss_anchor_check"]
    assert chk["status"] == "unexplained" and chk["attempts"] == 1
    assert chk["gap"] == pytest.approx(5_000.0, abs=0.01)
    assert chk["added"] == 0.0 and not chk["frozen"]
    assert st["daily_portfolio_start"] == pytest.approx(50_000.0)
    # AAA has not moved either, but at $60k it cannot be what a $5k gap
    # left out: only the small unmoved name is asked about — and it trades.
    assert b.lookups == ["SML"]
    assert any("baseline check open" in r.message for r in caplog.records)
    assert not any("BASELINE UNVERIFIED" in r.message for r in caplog.records)
    for _ in range(7):
        tick(mc)
    st = load_state(mc)
    chk = st["cutloss_anchor_check"]
    assert chk["status"] == "unexplained" and chk["attempts"] == risk_mod._ANCHOR_MAX_ATTEMPTS
    assert b.lookups == ["SML"]        # it trades: the re-checks do not ask about it again
    assert st["daily_portfolio_start"] == pytest.approx(50_000.0)
    loud = [r for r in caplog.records
            if r.levelno == logging.ERROR and "BASELINE UNVERIFIED" in r.message]
    assert len(loud) == 1


def test_negative_gap_is_never_attributed_to_a_frozen_position(tmp_path, monkeypatch):
    mc = make_mc(tmp_path)
    b = december_broker()
    b.last_equity = TRUE_PREV_CLOSE + 4_000.0       # broker baseline too HIGH
    wire(monkeypatch, b)
    tick(mc)
    chk = load_state(mc)["cutloss_anchor_check"]
    assert chk["status"] == "unexplained" and chk["gap"] < 0
    assert load_state(mc)["daily_portfolio_start"] == pytest.approx(b.last_equity)
    assert b.lookups == []


def test_gap_must_match_the_frozen_value(tmp_path, monkeypatch):
    """A verified non-tradable position worth $3k cannot explain a $9k
    gap: nothing is added to the baseline. The position still stays out
    of the sell loops (its orders could only fail)."""
    mc = make_mc(tmp_path)
    b = Broker({"AAA": {"qty": 1000.0, "price": 99.0, "lastday": 100.0},
                "DEAD": {"qty": 100.0, "price": 30.0, "lastday": 30.0, "marginable": False}},
               cash=-50_000.0, last_equity=50_000.0 + 3_000.0 - 9_000.0,
               inactive={"DEAD"})
    wire(monkeypatch, b)
    tick(mc)
    st = load_state(mc)
    chk = st["cutloss_anchor_check"]
    assert chk["gap"] == pytest.approx(9_000.0, abs=0.01)
    assert chk["status"] == "unexplained" and chk["added"] == 0.0
    assert st["daily_portfolio_start"] == pytest.approx(b.last_equity)
    assert list(chk["frozen"]) == ["DEAD"]
    assert risk_mod.frozen_symbols_today(st, TODAY) == {"DEAD"}


def test_failed_lookup_is_retried_then_corrected(tmp_path, monkeypatch, caplog):
    """The asset endpoint is down at 09:30:05. The baseline stays
    last_equity for that tick only; the next tick's lookup succeeds, the
    baseline is corrected and the frozen value comes out of the day book."""
    mc = make_mc(tmp_path)
    b = december_broker(move_pct=-0.01)
    b.lookup_fails = True
    wire(monkeypatch, b)
    caplog.set_level(logging.INFO)
    tick(mc)
    st = load_state(mc)
    assert st["cutloss_anchor_check"]["status"] == "lookup_failed"
    assert st["cutloss_anchor_check"]["attempts"] == 1
    assert st["daily_portfolio_start"] == pytest.approx(58_500.0)
    assert st["daily_book_start"] == pytest.approx(b.book(), abs=0.01)       # TECH still in
    b.lookup_fails = False
    tick(mc)
    st = load_state(mc)
    assert st["cutloss_anchor_check"]["status"] == "explained"
    assert st["cutloss_anchor_check"]["attempts"] == 2
    assert st["daily_portfolio_start"] == pytest.approx(TRUE_PREV_CLOSE, abs=0.01)
    assert st["daily_book_start"] == pytest.approx(b.book(exclude={"TECH"}), abs=0.01)
    # settled: later ticks never look again, the baseline never moves again
    n = len(b.lookups)
    tick(mc); tick(mc)
    assert len(b.lookups) == n
    assert load_state(mc)["daily_portfolio_start"] == pytest.approx(TRUE_PREV_CLOSE, abs=0.01)


def test_failed_lookup_gives_up_after_five_ticks(tmp_path, monkeypatch, caplog):
    mc = make_mc(tmp_path)
    b = december_broker(move_pct=-0.01)
    b.lookup_fails = True
    wire(monkeypatch, b)
    caplog.set_level(logging.INFO)
    for _ in range(8):
        tick(mc)
    chk = load_state(mc)["cutloss_anchor_check"]
    assert chk["status"] == "unexplained" and chk["attempts"] == risk_mod._ANCHOR_MAX_ATTEMPTS
    assert load_state(mc)["daily_portfolio_start"] == pytest.approx(58_500.0)
    assert len(b.lookups) == risk_mod._ANCHOR_MAX_ATTEMPTS     # 5 tries, then silence
    assert any("BASELINE UNVERIFIED" in r.message for r in caplog.records)


def test_a_position_verified_yesterday_survives_a_failed_lookup(tmp_path, monkeypatch):
    """Day 2 onwards: TECH was verified not tradable at the last session.
    If today's asset lookup fails, yesterday's verdict stands — the
    correction must not depend on one API call succeeding every morning."""
    mc = make_mc(tmp_path)
    _seed(mc, cutloss_anchor_check={"date": "2026-12-29", "status": "explained",
                                    "frozen": {"TECH": round(TECH_MV, 2)}})
    b = december_broker(move_pct=-0.01)
    b.lookup_fails = True
    wire(monkeypatch, b)
    tick(mc)
    st = load_state(mc)
    assert st["cutloss_anchor_check"]["status"] == "explained"
    assert st["daily_portfolio_start"] == pytest.approx(TRUE_PREV_CLOSE, abs=0.01)


def test_corporate_action_booked_overnight(tmp_path, monkeypatch, caplog):
    """The day Alpaca finally books the merger: the position is gone and
    cash sits in its place, but last_equity is still yesterday's close
    WITHOUT it. Yesterday's record explains the gap; no false +13% day."""
    mc = make_mc(tmp_path)
    _seed(mc, cutloss_anchor_check={"date": "2026-12-29", "status": "explained",
                                    "frozen": {"TECH": round(TECH_MV, 2)}})
    b = december_broker(move_pct=-0.01)
    b.cash += TECH_QTY * 73.0                       # $73.00 merger cash
    del b.pos["TECH"]
    wire(monkeypatch, b)
    caplog.set_level(logging.INFO)
    tick(mc)
    st = load_state(mc)
    chk = st["cutloss_anchor_check"]
    assert chk["status"] == "explained_booked" and not chk["frozen"]
    assert chk["booked"] == {"TECH": pytest.approx(TECH_MV, abs=0.01)}
    assert st["daily_portfolio_start"] == pytest.approx(TRUE_PREV_CLOSE, abs=0.01)
    assert st["cutloss_daily_min_dd_pct"] == pytest.approx(-1.78, abs=0.05)   # -1% on a 1.78x book
    assert any("booked overnight" in r.message for r in caplog.records)
    # ... and the day after, the books simply agree again.
    Clock.advance(86_400)
    b.last_equity = b.equity()
    for p in b.pos.values():
        p["lastday"] = p["price"]
    tick(mc)
    chk2 = load_state(mc)["cutloss_anchor_check"]
    assert chk2["status"] == "consistent" and chk2["date"] == "2026-12-31"
    assert load_state(mc)["daily_portfolio_start"] == pytest.approx(b.last_equity)


def test_broker_starts_counting_the_frozen_position_again(tmp_path, monkeypatch):
    """If Alpaca's last_equity starts including TECH, nothing is added —
    but a name still verified not tradable stays out of the sell loops."""
    mc = make_mc(tmp_path)
    _seed(mc, cutloss_anchor_check={"date": "2026-12-29", "status": "explained",
                                    "frozen": {"TECH": round(TECH_MV, 2)}})
    b = december_broker(move_pct=-0.01)
    b.last_equity = TRUE_PREV_CLOSE
    wire(monkeypatch, b)
    tick(mc)
    st = load_state(mc)
    chk = st["cutloss_anchor_check"]
    assert chk["status"] == "consistent" and chk["added"] == 0.0
    assert st["daily_portfolio_start"] == pytest.approx(TRUE_PREV_CLOSE, abs=0.01)
    assert list(chk["frozen"]) == ["TECH"] and b.lookups == ["TECH"]


def test_a_once_frozen_name_that_trades_again_is_released(tmp_path, monkeypatch):
    mc = make_mc(tmp_path)
    _seed(mc, cutloss_anchor_check={"date": "2026-12-29", "status": "explained",
                                    "frozen": {"TECH": round(TECH_MV, 2)}})
    b = december_broker(move_pct=-0.01)
    b.last_equity = TRUE_PREV_CLOSE
    b.inactive = set()                              # the asset is active again
    wire(monkeypatch, b)
    tick(mc)
    assert not load_state(mc)["cutloss_anchor_check"]["frozen"]


def test_rows_without_intraday_fields_are_left_unchecked(tmp_path, monkeypatch):
    """Not a full Alpaca position row (older fixtures, partial payloads):
    no arithmetic is attempted, baseline = last_equity."""
    mc = make_mc(tmp_path)
    rows = [{"symbol": "AAA", "qty": "100", "avg_entry_price": "100",
             "current_price": "100", "market_value": "10000"}]

    def req(method, path, mc_, data=None, logger=None):
        if path == "v2/positions":
            return rows
        if path == "v2/account":
            return {"equity": "60000", "last_equity": "50000"}
        raise AssertionError(path)
    monkeypatch.setattr(risk_mod, "alpaca_request", req)
    monkeypatch.setattr(risk_mod, "_asset_untradable",
                        lambda *a, **kw: pytest.fail("no lookup expected"))
    risk_mod._cutloss_scan_model(mc, logger)
    st = load_state(mc)
    assert st["cutloss_anchor_check"]["status"] == "unchecked"
    assert st["daily_portfolio_start"] == pytest.approx(50_000.0)


def test_lookups_are_bounded(tmp_path, monkeypatch):
    """Twenty unmoved names and an unexplainable gap: at most
    _ANCHOR_MAX_ASSET_LOOKUPS asset calls on a tick (the scanner holds the
    state lock while it asks)."""
    mc = make_mc(tmp_path)
    b = Broker({f"S{i:02d}": {"qty": 10.0, "price": 100.0, "lastday": 100.0} for i in range(20)},
               cash=5_000.0, last_equity=20_000.0)
    wire(monkeypatch, b)
    tick(mc)
    assert len(b.lookups) == risk_mod._ANCHOR_MAX_ASSET_LOOKUPS
    assert load_state(mc)["cutloss_anchor_check"]["status"] == "lookup_failed"


def test_resolve_session_anchor_never_adds_more_than_the_gap(tmp_path):
    """Two verified non-tradable names, a gap equal to one of them: only
    the one that fits is added (candidates that would overshoot the gap
    are skipped)."""
    mc = make_mc(tmp_path)
    rows = Broker({"AAA": {"qty": 500.0, "price": 99.0, "lastday": 100.0},
                   "D1": {"qty": 100.0, "price": 40.0, "lastday": 40.0, "marginable": False},
                   "D2": {"qty": 100.0, "price": 35.0, "lastday": 35.0, "marginable": False}},
                  cash=0.0, last_equity=0.0).positions_payload()
    equity = 49_500.0 + 4_000.0 + 3_500.0
    acct = {"equity": str(equity), "last_equity": str(50_000.0 + 3_500.0)}   # D1 left out
    out = risk_mod._resolve_session_anchor(mc, acct, rows, {}, logger,
                                           lookup=lambda mc_, s, lg: s in ("D1", "D2"))
    assert out["status"] == "explained" and out["frozen"] == {"D1": 4_000.0}
    assert out["anchor"] == pytest.approx(57_500.0)


# ═══════════════ 2. one scaling per tier crossing ═══════════════════════

def october_broker() -> Broker:
    """The primary slot at 09:30 on 2026-10-30: morning book $136,761,
    account -9.06% on the day."""
    b = Broker({"AAA": {"qty": 716.25, "price": 100.0, "lastday": 100.0},
                "BBB": {"qty": 429.75, "price": 100.0, "lastday": 100.0},
                "CCC": {"qty": 286.50, "price": 100.0, "lastday": 100.0}},
               cash=-71_625.0, last_equity=71_625.0)
    b.move(-0.0453)
    return b


def test_oct30_replay_slow_fills_are_sold_once(tmp_path, monkeypatch, caplog):
    """Tier 1 at 09:30, fills arriving over four minutes. The rule sells
    40% of the morning book — $54,704 — ONCE. (Live that morning: three
    passes, $129,224.)"""
    mc = make_mc(tmp_path)
    _seed(mc, applied_exposure_multiplier=0.85, tier_floor_multiplier=1.0)
    b = october_broker()
    morning = b.book()
    assert morning == pytest.approx(136_761, abs=1.0)
    assert b.equity() / b.last_equity - 1.0 == pytest.approx(-0.0906, abs=0.0002)
    wire(monkeypatch, b)
    caplog.set_level(logging.INFO)

    tick(mc)                                   # 09:30 — pass 1 goes out
    assert len(b.placed) == 3
    assert b.sold() == pytest.approx(0.4 * morning, abs=0.05)
    st = load_state(mc)
    assert st["cutloss_tier_session"]["passes"] == 1
    assert not st["cutloss_tier_session"]["done"]
    assert st["applied_exposure_multiplier"] == pytest.approx(0.85 * 0.6, abs=1e-4)
    assert st["tier_floor_multiplier"] == pytest.approx(0.6, abs=1e-4)

    tick(mc)                                   # 09:31 — nothing has filled yet
    assert len(b.placed) == 3, "the unfilled sells were sold a second time"
    b.fill(0.5)
    tick(mc)                                   # 09:32 — half filled
    assert len(b.placed) == 3
    b.fill(1.0)
    tick(mc)                                   # 09:33 — all filled: level closed
    st = load_state(mc)
    assert st["cutloss_tier_session"]["done"] is True
    assert b.book() == pytest.approx(0.6 * morning, abs=0.5)
    b.move(+0.015)                             # prices drift up; still -8% on the day
    lists_before = b.list_calls
    tick(mc); tick(mc)
    assert len(b.placed) == 3, "price drift re-triggered a closed tier"
    assert b.list_calls == lists_before        # a closed level costs no API call
    st = load_state(mc)
    assert b.sold() == pytest.approx(54_704, abs=1.0)
    # bookkeeping moved exactly once
    assert st["applied_exposure_multiplier"] == pytest.approx(0.51, abs=1e-4)
    assert st["tier_floor_multiplier"] == pytest.approx(0.6, abs=1e-4)
    assert st["daily_book_start"] == pytest.approx(morning, abs=0.01)
    assert any("Tier1 complete" in r.message for r in caplog.records)


def test_listing_failure_right_after_a_pass_never_sells_blind(tmp_path, monkeypatch, caplog):
    mc = make_mc(tmp_path)
    b = october_broker()
    wire(monkeypatch, b)
    caplog.set_level(logging.INFO)
    tick(mc)
    assert len(b.placed) == 3
    b.listing_fails = True
    tick(mc); tick(mc)                         # 60s and 120s after the pass
    assert len(b.placed) == 3
    assert any("not selling blind" in r.message for r in caplog.records)
    b.listing_fails = False
    b.fill(1.0)
    tick(mc)
    assert load_state(mc)["cutloss_tier_session"]["done"] is True
    assert len(b.placed) == 3


def test_listing_failure_never_holds_back_a_first_pass(tmp_path, monkeypatch):
    """Risk reduction first: with no pass sent today there is nothing of
    ours that could be in flight, so an unreadable order list must not
    delay the cut."""
    mc = make_mc(tmp_path)
    b = october_broker()
    b.listing_fails = True
    wire(monkeypatch, b)
    tick(mc)
    assert len(b.placed) == 3
    assert b.sold() == pytest.approx(0.4 * 136_760.78, abs=0.5)


def test_blind_window_expires(tmp_path, monkeypatch):
    """Five minutes after a pass an unreadable list no longer blocks a
    top-up: whatever that pass sent has long settled."""
    mc = make_mc(tmp_path)
    b = october_broker()
    b.reject = {"AAA"}                         # half the book's order is refused
    wire(monkeypatch, b)
    tick(mc)
    assert {o["symbol"] for o in b.placed} == {"BBB", "CCC"}
    b.fill(1.0)
    b.listing_fails = True
    b.reject = set()
    tick(mc, seconds=1)                        # 60s after the pass: skip
    assert len(b.placed) == 2
    Clock.advance(risk_mod._TIER_BLIND_WINDOW_S)
    tick(mc)                                   # > 5 min later: tops up
    assert len(b.placed) == 5


def test_rejected_orders_are_topped_up_once_and_booked_once(tmp_path, monkeypatch):
    """Pass 1: the order for the largest name is refused. The book sits
    20% of the morning book above target with nothing in flight, so pass 2
    sells exactly that shortfall — and the gate multipliers still move
    once, by 0.6."""
    mc = make_mc(tmp_path)
    _seed(mc, applied_exposure_multiplier=1.0, tier_floor_multiplier=1.0)
    b = october_broker()
    morning = b.book()
    b.reject = {"AAA"}
    wire(monkeypatch, b)
    tick(mc)
    b.fill(1.0)
    b.reject = set()
    tick(mc)                                   # top-up
    b.fill(1.0)
    tick(mc)                                   # closes the level
    st = load_state(mc)
    assert st["cutloss_tier_session"]["passes"] == 2 and st["cutloss_tier_session"]["done"]
    assert b.book() == pytest.approx(0.6 * morning, abs=0.5)
    assert b.sold() == pytest.approx(0.4 * morning, abs=0.5)
    assert st["tier_floor_multiplier"] == pytest.approx(0.6, abs=1e-4)
    assert st["applied_exposure_multiplier"] == pytest.approx(0.6, abs=1e-4)
    tick(mc)
    assert len(b.placed) == 5


def test_small_shortfall_is_not_chased(tmp_path, monkeypatch):
    """A refused order worth 1% of the morning book leaves the book inside
    the 2% tolerance: the level closes, nobody trades the crumbs."""
    mc = make_mc(tmp_path)
    b = Broker({"AAA": {"qty": 975.0, "price": 95.4, "lastday": 100.0},
                "TINY": {"qty": 25.0, "price": 95.4, "lastday": 100.0}},
               cash=-50_000.0, last_equity=50_000.0)
    assert b.equity() / b.last_equity - 1.0 == pytest.approx(-0.092, abs=1e-4)   # Tier 1
    b.reject = {"TINY"}
    wire(monkeypatch, b)
    tick(mc)
    assert b.sold() == pytest.approx(0.4 * 975 * 95.4, abs=0.01)
    b.fill(1.0)
    shortfall = b.book() - 0.6 * 95_400.0
    assert shortfall == pytest.approx(0.4 * 25 * 95.4, abs=0.01)                 # $954 = 1.0%
    tick(mc)
    st = load_state(mc)
    assert st["cutloss_tier_session"]["level"] == 1
    assert st["cutloss_tier_session"]["passes"] == 1 and st["cutloss_tier_session"]["done"]
    assert [o["symbol"] for o in b.placed] == ["AAA"]


def test_gives_up_after_three_passes(tmp_path, monkeypatch, caplog):
    mc = make_mc(tmp_path)
    b = october_broker()
    b.reject = {"AAA"}                         # never sellable
    wire(monkeypatch, b)
    caplog.set_level(logging.INFO)
    for _ in range(8):
        tick(mc)
        b.fill(1.0)
    st = load_state(mc)
    assert st["cutloss_tier_session"]["passes"] == risk_mod._TIER_MAX_PASSES
    assert st["cutloss_tier_session"]["done"] and st["cutloss_tier_session"]["gave_up"]
    assert any("giving up at this level" in r.message for r in caplog.records)
    n = len(b.placed)
    tick(mc)
    assert len(b.placed) == n


def test_total_order_failure_is_retried_not_counted(tmp_path, monkeypatch):
    """Every order refused (venue outage at the moment of the crossing):
    no pass is counted and no multiplier moves — the next tick simply
    tries again. Three outage minutes must not cancel the stop for the day."""
    mc = make_mc(tmp_path)
    _seed(mc, applied_exposure_multiplier=1.0, tier_floor_multiplier=1.0)
    b = october_broker()
    b.reject = {"AAA", "BBB", "CCC"}
    wire(monkeypatch, b)
    for _ in range(5):
        tick(mc)
    st = load_state(mc)
    assert not b.placed and "cutloss_tier_session" not in st
    assert st["tier_floor_multiplier"] == 1.0
    b.reject = set()
    tick(mc)
    assert len(b.placed) == 3
    assert load_state(mc)["tier_floor_multiplier"] == pytest.approx(0.6, abs=1e-4)


def test_tier2_nets_the_tier1_sells_still_working(tmp_path, monkeypatch):
    """Tier 1 at 09:30 (unfilled), Tier 2 at 09:31. Tier 2 must sell down
    to 30% of the morning book counting what Tier 1 already sent: another
    30% of the book — not 70% on top of the working 40%."""
    mc = make_mc(tmp_path)
    _seed(mc, applied_exposure_multiplier=1.0, tier_floor_multiplier=1.0)
    b = october_broker()
    morning = b.book()
    wire(monkeypatch, b)
    tick(mc)
    assert b.sold() == pytest.approx(0.4 * morning, abs=0.5)
    b.move(-0.035)                             # -15.8% on the day: Tier 2 (-13.33%)
    assert -0.1867 < b.equity() / b.last_equity - 1.0 < -0.1333
    tick(mc)
    # The 40% already working is counted as gone. Tier 2 sells the rest of
    # the way to 30% of the MORNING anchor — on a book that has fallen a
    # further 3.5% since, that is a little under 30% of the anchor.
    live_now = b.book()
    tier2_sold = b.sold() - 0.4 * morning
    assert tier2_sold == pytest.approx(live_now - 0.7 * morning, abs=1.0)
    assert tier2_sold < 0.3 * morning
    b.fill(1.0)
    st = load_state(mc)
    assert st["cutloss_tier_session"]["level"] == 2
    assert b.book() == pytest.approx(0.3 * morning, abs=1.0)
    assert st["tier_floor_multiplier"] == pytest.approx(
        0.6 * (0.3 * morning) / (live_now - 0.4 * morning), abs=2e-3)
    tick(mc)
    assert load_state(mc)["cutloss_tier_session"]["done"] is True
    # recovery into the Tier-1 band later the same day sells nothing more
    b.move(+0.20)
    n = len(b.placed)
    tick(mc)
    assert len(b.placed) == n


def test_yesterdays_tier_record_does_not_block_today(tmp_path, monkeypatch):
    mc = make_mc(tmp_path)
    _seed(mc, cutloss_tier_session={"date": "2026-12-29", "level": 2, "passes": 1, "done": True})
    b = october_broker()
    wire(monkeypatch, b)
    tick(mc)
    assert len(b.placed) == 3
    assert load_state(mc)["cutloss_tier_session"]["date"] == TODAY


def test_dust_only_excess_closes_the_level_without_orders(tmp_path, monkeypatch):
    """Excess so small every slice is under the $5 floor: nothing to sell,
    the level closes instead of polling the order list every minute."""
    mc = make_mc(tmp_path)
    b = Broker({"AAA": {"qty": 100.0, "price": 100.0, "lastday": 100.0},
                "BBB": {"qty": 100.0, "price": 100.0, "lastday": 100.0}},
               cash=0.0, last_equity=1.0)
    rows = b.positions_payload()
    monkeypatch.setattr(risk_mod, "alpaca_request", b.request)
    monkeypatch.setattr(risk_mod, "TradeJournal", lambda name: StubJournal())
    n = risk_mod._soft_scale_portfolio(mc, rows, 33_325.0, 0.60, "Tier1", -8.5, logger)
    assert n == 0 and not b.placed                 # excess $5 → $2.50 a name
    assert load_state(mc)["cutloss_tier_session"]["done"] is True


def test_tier_record_survives_the_pipelines_merged_save(tmp_path, monkeypatch):
    """The pipeline holds a state dict across a multi-minute run. If its
    save dropped the tier record, the next tick would treat the crossing
    as new and sell again — so both new keys must be scanner-owned."""
    assert "cutloss_tier_session" in SCANNER_OWNED_KEYS
    assert "cutloss_anchor_check" in SCANNER_OWNED_KEYS
    mc = make_mc(tmp_path)
    stale = load_state(mc)                         # the pipeline's early snapshot
    b = october_broker()
    wire(monkeypatch, b)
    tick(mc)
    merged = merge_scanner_state(stale, mc)
    save_state(merged, mc)
    assert load_state(mc)["cutloss_tier_session"]["passes"] == 1
    assert load_state(mc)["cutloss_anchor_check"]["date"] == TODAY
    tick(mc)
    assert len(b.placed) == 3


def test_tier3_and_the_retry_path_leave_a_frozen_position_alone(tmp_path, monkeypatch, caplog):
    """Tier 3 closes every TRADABLE position. The frozen one is never
    attempted — and never retried every 60s for the rest of the session."""
    mc = make_mc(tmp_path)
    b = december_broker(move_pct=-0.11)             # true -19.6%: Tier 3 at -18.67%
    wire(monkeypatch, b)
    caplog.set_level(logging.INFO)
    tick(mc)
    st = load_state(mc)
    assert st["portfolio_stop_tripped_date"] == TODAY
    assert sorted(o["symbol"] for o in b.placed) == ["AAA", "BBB", "CCC"]
    assert "TECH" not in b.attempts
    n = len(b.attempts)
    tick(mc); tick(mc)                              # trip-flag path: only TECH is left
    assert len(b.attempts) == n
    assert not any("retrying liquidation" in r.message for r in caplog.records)


# ───────────────────── anchors: gate scale and rebalance ────────────────

def test_gate_scale_rescales_the_anchor_and_tier1_does_not_refire(tmp_path, monkeypatch):
    """2026-10-30 on the gated slots: Tier 1 cut the book to 60%, then the
    gate pass REPLACED the day anchor with that cut book and Tier 1 cut it
    again. The anchor is now multiplied by the gate's factor: the tier
    target moves with the gate and the same level never re-applies."""
    mc = make_mc(tmp_path)
    b = october_broker()
    morning = b.book()
    wire(monkeypatch, b)
    tick(mc)
    b.fill(1.0)
    tick(mc)
    assert load_state(mc)["cutloss_tier_session"]["done"] is True
    # the 09:35 gate pass halves the book (what it executed: factor 0.5)
    for p in b.pos.values():
        b.cash += 0.5 * p["qty"] * p["price"]
        p["qty"] *= 0.5
    out = risk_mod.rescale_daily_book_anchor(mc, 0.5, fallback_gross=b.book(), logger=logger)
    assert out == pytest.approx(0.5 * morning, abs=0.01)
    st = load_state(mc)
    assert st["daily_book_start"] == pytest.approx(0.5 * morning, abs=0.01)
    assert st["cutloss_tier_session"]["done"] is True       # record untouched
    n = len(b.placed)
    tick(mc); tick(mc)
    assert len(b.placed) == n, "Tier 1 re-applied after the gate scale"
    # A later Tier 2 still works, against the gate-scaled morning book.
    b.move(-0.14)
    assert -0.1867 < b.equity() / b.last_equity - 1.0 < -0.1333
    live_now = b.book()
    tick(mc)
    tier2_sold = sum(float(o["notional"]) for o in b.placed[n:])
    assert tier2_sold == pytest.approx(live_now - 0.3 * 0.5 * morning, abs=1.0)


def test_rescale_without_an_anchor_today_uses_the_post_scale_gross(tmp_path):
    mc = make_mc(tmp_path)
    _seed(mc, daily_book_start=100_000.0, daily_book_start_date="2026-12-29")
    assert risk_mod.rescale_daily_book_anchor(mc, 0.8, fallback_gross=77_000.0) == pytest.approx(77_000.0)
    st = load_state(mc)
    assert st["daily_book_start"] == pytest.approx(77_000.0) and st["daily_book_start_date"] == TODAY


def test_rescale_on_full_delever_keeps_the_morning_anchor(tmp_path):
    mc = make_mc(tmp_path)
    _seed(mc, daily_book_start=100_000.0, daily_book_start_date=TODAY)
    assert risk_mod.rescale_daily_book_anchor(mc, 0.0, fallback_gross=0.0) is None
    assert load_state(mc)["daily_book_start"] == pytest.approx(100_000.0)


def test_rescale_never_raises(tmp_path, monkeypatch):
    mc = make_mc(tmp_path)
    assert risk_mod.rescale_daily_book_anchor(mc, "not a number", 1.0, logger) is None
    monkeypatch.setattr(risk_mod, "load_state", lambda mc_: (_ for _ in ()).throw(OSError("disk")))
    assert risk_mod.rescale_daily_book_anchor(mc, 0.9, 1.0, logger) is None


def test_rebalance_before_which_a_tier_acted_clears_the_record(tmp_path, monkeypatch):
    """stop_grid order: rebalance, then tier check. A Tier 1 that acted at
    09:31 is undone by the 09:35 rebalance (which rebuilds the full book),
    so the tier must be free to act on the post-rebalance book — measured
    without the position the broker will not trade."""
    mc = make_mc(tmp_path)
    b = december_broker(move_pct=-0.05)
    wire(monkeypatch, b)
    tick(mc)
    b.fill(1.0)
    tick(mc)
    assert load_state(mc)["cutloss_tier_session"]["done"] is True
    Clock.advance(300)                                 # the rebalance begins AFTER the pass
    rb = {"reconciliation": {"book": {"achieved_gross_usd": 114_000.0 + TECH_MV}}}
    assert risk_mod.refresh_daily_book_anchor_after_rebalance(mc, rb, logger) == pytest.approx(114_000.0, abs=0.01)
    st = load_state(mc)
    assert "cutloss_tier_session" not in st
    assert st["daily_book_start"] == pytest.approx(114_000.0, abs=0.01)
    # the rebalance rebuilt the tradable book to $114,000
    for s, mv in (("AAA", 57_000.0), ("BBB", 38_000.0), ("CCC", 19_000.0)):
        delta = mv - b.pos[s]["qty"] * b.pos[s]["price"]
        b.pos[s]["qty"] += delta / b.pos[s]["price"]
        b.cash -= delta
    n = len(b.placed)
    tick(mc)
    assert sum(float(o["notional"]) for o in b.placed[n:]) == pytest.approx(0.4 * 114_000.0, abs=0.5)


def test_refresh_always_clears_the_tier_record(tmp_path):
    """A full rebalance starts a new book: whatever a tier did to the old
    one, the record goes (no tier pass can land WHILE it trades — the
    scanner holds Tier 1/2 for that window, see section 4)."""
    mc = make_mc(tmp_path)
    _seed(mc, cutloss_tier_session={"date": TODAY, "level": 1, "passes": 1, "done": True,
                                    "last_pass_ts": Clock.now(timezone.utc).isoformat()})
    risk_mod.refresh_daily_book_anchor_after_rebalance(mc, {"target_gross_usd": 90_000.0}, logger)
    st = load_state(mc)
    assert "cutloss_tier_session" not in st and st["daily_book_start"] == pytest.approx(90_000.0)
    # ... a stale day's record just as well
    _seed(mc, cutloss_tier_session={"date": "2026-12-29", "level": 2, "passes": 1, "done": True})
    risk_mod.refresh_daily_book_anchor_after_rebalance(mc, {"target_gross_usd": 91_000.0}, logger)
    assert "cutloss_tier_session" not in load_state(mc)


def test_refresh_fallback_gross_is_not_reduced_by_the_frozen_value(tmp_path):
    """The fallback is the sum of TARGET notionals — it never contained
    the frozen position, so nothing is subtracted from it."""
    mc = make_mc(tmp_path)
    _seed(mc, cutloss_anchor_check={"date": TODAY, "status": "explained",
                                    "frozen": {"TECH": 8_774.09}})
    assert risk_mod.refresh_daily_book_anchor_after_rebalance(
        mc, {"target_gross_usd": 120_000.0}, logger) == pytest.approx(120_000.0)


# ──────────────────────────── the gate pass ─────────────────────────────

def _synthetic(n_days=400, n_syms=40, seed=7):
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2024-01-02", periods=n_days)
    return {f"S{i:03d}": pd.DataFrame({"close": 100 * np.cumprod(1 + rng.normal(0.0005, 0.001, n_days))}, index=idx)
            for i in range(n_syms)}


def _gate_positions(mvs):
    return {s: {"qty": mv / 100.0, "market_value": mv, "current_price": 100.0,
                "unrealized_pl": 0.0, "unrealized_pl_pct": 0.0, "avg_entry": 100.0,
                "side": "long"} for s, mv in mvs.items()}


def _wire_gate(monkeypatch, orders, positions, open_orders=None, listing_fails=False, mult=0.5):
    def req(method, endpoint, mc, data=None, logger=None, **kw):
        if endpoint == "v2/account":
            return {"buying_power": "1000000"}
        if method == "GET" and endpoint.startswith("v2/orders?status=open"):
            if listing_fails:
                raise AlpacaHTTPError("429", status_code=429)
            return list(open_orders or [])
        if method == "POST" and endpoint == "v2/orders":
            if data["symbol"] == "TECH":
                raise AlpacaHTTPError("422 asset TECH is not active", status_code=422)
            orders.append(dict(data))
            return {"id": f"o{len(orders)}", "status": "accepted"}
        raise AssertionError(f"unexpected call {method} {endpoint}")
    monkeypatch.setattr(gu, "alpaca_request", req)
    monkeypatch.setattr(gu, "is_market_open", lambda: True)
    monkeypatch.setattr(gu, "get_positions", lambda mc, logger: positions)
    monkeypatch.setattr(gu, "compute_live_gate_multiplier",
                        lambda *a, **kw: {"multiplier": mult, "spy_gate": 1.0,
                                          "book_gate": mult, "book_dd": -0.22})
    monkeypatch.setattr(risk_mod, "fetch_snapshots", lambda *a, **kw: {})
    monkeypatch.setattr(risk_mod, "poll_order_status", lambda *a, **kw: None)


def _run_gate(mc):
    return gu.maybe_daily_gate_update(
        mc, {"combo_config": ComboConfig()}, "direct_weights", _synthetic(), {},
        StubJournal(), logger, report=None, min_stocks_required=5, dry_run=False)


GATE_REF = {"gross_pre_gate": 1.0, "max_gross_exposure": 1.0, "rebalance_shortfall": 1.0}


def test_gate_pass_rescales_the_morning_anchor(tmp_path, monkeypatch):
    """End to end through the real pass: Tier 1 already acted today
    (applied 0.6, floor 0.6, book at 60% of the $100k morning anchor); the
    gate falls to 0.5 → target 0.30 → the pass sells half. The anchor
    becomes $50k (morning x 0.5), NOT the $30k post-scale gross that made
    Tier 1 fire a second time on 2026-10-30."""
    mc = make_mc(tmp_path)
    _seed(mc, applied_exposure_multiplier=0.6, tier_floor_multiplier=0.6, gate_ref=GATE_REF,
          daily_book_start=100_000.0, daily_book_start_date=TODAY,
          cutloss_tier_session={"date": TODAY, "level": 1, "passes": 1, "done": True})
    orders: list = []
    _wire_gate(monkeypatch, orders, _gate_positions({"S000": 36_000.0, "S001": 24_000.0}))
    info = _run_gate(mc)
    assert info["action"] == "scaled" and info["achieved_factor"] == pytest.approx(0.5, abs=1e-3)
    assert sum(float(o["notional"]) for o in orders) == pytest.approx(30_000.0, abs=0.05)
    st = load_state(mc)
    assert st["daily_book_start"] == pytest.approx(50_000.0, abs=1.0)
    assert st["cutloss_tier_session"]["done"] is True
    assert st["applied_exposure_multiplier"] == pytest.approx(0.30, abs=1e-3)
    # Tier-1 target is now 60% of $50k = the $30k the book holds: nothing to cut.
    assert 0.6 * st["daily_book_start"] == pytest.approx(30_000.0, abs=1.0)


def test_gate_pass_stands_down_while_sells_are_working(tmp_path, monkeypatch):
    """Tier sells from the last minutes have not left the positions the
    pass just read: scaling that book would stack on top of them."""
    mc = make_mc(tmp_path)
    _seed(mc, applied_exposure_multiplier=0.6, tier_floor_multiplier=0.6, gate_ref=GATE_REF)
    orders: list = []
    working = [{"symbol": "S000", "side": "sell", "notional": "24000", "qty": None,
                "filled_qty": "0", "filled_avg_price": None, "status": "accepted"}]
    _wire_gate(monkeypatch, orders, _gate_positions({"S000": 60_000.0, "S001": 40_000.0}),
               open_orders=working)
    info = _run_gate(mc)
    assert info["skipped"] == "sell_orders_in_flight"
    assert info["in_flight_usd"] == pytest.approx(24_000.0)
    assert not orders
    assert load_state(mc)["applied_exposure_multiplier"] == pytest.approx(0.6)


def test_gate_pass_proceeds_when_the_order_list_is_unreadable(tmp_path, monkeypatch):
    """No evidence is not evidence of orders: an API hiccup must not stall
    the daily gate cadence."""
    mc = make_mc(tmp_path)
    _seed(mc, applied_exposure_multiplier=0.6, tier_floor_multiplier=0.6, gate_ref=GATE_REF)
    orders: list = []
    _wire_gate(monkeypatch, orders, _gate_positions({"S000": 60_000.0}), listing_fails=True)
    info = _run_gate(mc)
    assert info["action"] == "scaled" and len(orders) == 1


def test_gate_pass_ignores_working_buys(tmp_path, monkeypatch):
    mc = make_mc(tmp_path)
    _seed(mc, applied_exposure_multiplier=0.6, tier_floor_multiplier=0.6, gate_ref=GATE_REF)
    orders: list = []
    _wire_gate(monkeypatch, orders, _gate_positions({"S000": 60_000.0}),
               open_orders=[{"symbol": "S000", "side": "buy", "notional": "9000",
                             "filled_qty": "0", "status": "accepted"}])
    assert _run_gate(mc)["action"] == "scaled"


def test_gate_pass_leaves_a_frozen_position_out(tmp_path, monkeypatch):
    """TECH cannot be scaled: no order is sent for it (it used to fail
    with a 422 on every scale) and the factor applies to the tradable book."""
    mc = make_mc(tmp_path)
    _seed(mc, applied_exposure_multiplier=1.0, tier_floor_multiplier=1.0, gate_ref=GATE_REF,
          cutloss_anchor_check={"date": TODAY, "status": "explained",
                                "frozen": {"TECH": 8_774.09}, "frozen_value": 8_774.09})
    orders: list = []
    _wire_gate(monkeypatch, orders,
               _gate_positions({"S000": 60_000.0, "S001": 40_000.0, "TECH": 8_774.09}))
    info = _run_gate(mc)
    assert info["action"] == "scaled" and info["non_tradable_excluded"] == ["TECH"]
    assert sorted(o["symbol"] for o in orders) == ["S000", "S001"]
    assert info["scale"]["book_before"] == pytest.approx(100_000.0)
    assert info["scale"]["failed"] == 0


def test_yesterdays_frozen_record_is_not_used_by_the_gate(tmp_path, monkeypatch):
    """The record is per session: before today's first scanner tick the
    pass has no verified set and behaves exactly as before."""
    mc = make_mc(tmp_path)
    _seed(mc, applied_exposure_multiplier=1.0, tier_floor_multiplier=1.0, gate_ref=GATE_REF,
          cutloss_anchor_check={"date": "2026-12-29", "status": "explained",
                                "frozen": {"TECH": 8_774.09}})
    orders: list = []
    _wire_gate(monkeypatch, orders, _gate_positions({"S000": 60_000.0, "TECH": 8_774.09}))
    info = _run_gate(mc)
    assert "non_tradable_excluded" not in info and info["scale"]["failed"] == 1


# ───────────────────────── small pure pieces ────────────────────────────

def test_sum_open_sells():
    rows = [
        {"symbol": "AAA", "side": "sell", "notional": "1000", "filled_qty": "0", "filled_avg_price": None},
        {"symbol": "AAA", "side": "sell", "notional": "500", "filled_qty": "2", "filled_avg_price": "100"},
        {"symbol": "BBB", "side": "sell", "qty": "10", "filled_qty": "4", "limit_price": "50", "notional": None},
        {"symbol": "CCC", "side": "sell", "qty": "3", "filled_qty": "0", "notional": None},   # market, by shares
        {"symbol": "DDD", "side": "buy", "notional": "9999", "filled_qty": "0"},
        {"symbol": "EEE", "side": "sell", "notional": "100", "filled_qty": "1", "filled_avg_price": "100"},  # done
        {"side": "sell", "notional": "77"},                                                    # no symbol
        "garbage", None,
    ]
    out = risk_mod.sum_open_sells(rows, {"CCC": 20.0})
    assert out == pytest.approx({"AAA": 1300.0, "BBB": 300.0, "CCC": 60.0})
    assert risk_mod.sum_open_sells(None) == {} and risk_mod.sum_open_sells([]) == {}


def test_open_sell_notional_reports_an_unreadable_list(tmp_path, monkeypatch):
    mc = make_mc(tmp_path)
    monkeypatch.setattr(risk_mod, "alpaca_request",
                        lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("down")))
    assert risk_mod._open_sell_notional(mc, logger) == ({}, False)
    monkeypatch.setattr(risk_mod, "alpaca_request", lambda *a, **kw: {"message": "weird"})
    assert risk_mod._open_sell_notional(mc, logger) == ({}, False)
    monkeypatch.setattr(risk_mod, "alpaca_request", lambda *a, **kw: [])
    assert risk_mod._open_sell_notional(mc, logger) == ({}, True)


def test_frozen_symbols_today_is_per_session_and_never_raises():
    st = {"cutloss_anchor_check": {"date": TODAY, "frozen": {"TECH": 1.0}}}
    assert risk_mod.frozen_symbols_today(st, TODAY) == {"TECH"}
    assert risk_mod.frozen_symbols_today(st, "2026-12-31") == set()
    assert risk_mod.frozen_symbols_today(st) == {"TECH"}            # pinned clock
    for junk in (None, {}, {"cutloss_anchor_check": "x"}, {"cutloss_anchor_check": {"date": TODAY, "frozen": 7}}):
        assert risk_mod.frozen_symbols_today(junk, TODAY) == set()


def test_asset_untradable_reads_the_asset_endpoint(tmp_path, monkeypatch):
    mc = make_mc(tmp_path)
    import requests

    class R:
        def __init__(self, code, body=None):
            self.status_code, self._b = code, body

        def json(self):
            return self._b
    seen = []

    def fake_get(url, headers=None, timeout=None):
        seen.append((url, timeout))
        return answers.pop(0)
    monkeypatch.setattr(requests, "get", fake_get)
    answers = [R(200, {"status": "inactive", "tradable": False}),
               R(200, {"status": "active", "tradable": True}),
               R(200, {"status": "active", "tradable": False}),
               R(404), R(429)]
    assert risk_mod._asset_untradable(mc, "TECH") is True
    assert risk_mod._asset_untradable(mc, "AAPL") is False
    assert risk_mod._asset_untradable(mc, "HALT") is True
    assert risk_mod._asset_untradable(mc, "GONE") is True
    assert risk_mod._asset_untradable(mc, "BRK-B") is None
    assert seen[0][0].endswith("/v2/assets/TECH") and seen[-1][0].endswith("/v2/assets/BRK.B")
    assert all(t == risk_mod._ANCHOR_LOOKUP_TIMEOUT_S for _, t in seen)
    monkeypatch.setattr(requests, "get", lambda *a, **kw: (_ for _ in ()).throw(TimeoutError()))
    assert risk_mod._asset_untradable(mc, "TECH", logger) is None


# ═══════════════════ 3. dashboard: /ready and the day figure ════════════

def _dash(monkeypatch, tmp_path, mc):
    import dashboard
    monkeypatch.setattr(dashboard.pipeline, "get_active_models", lambda: [mc])
    monkeypatch.setattr("core.market.is_market_open", lambda: False)   # heartbeat check off
    monkeypatch.setattr(dashboard, "STATE_DIR", tmp_path)
    monkeypatch.setitem(dashboard.bot_status, "last_run_status", "success")
    monkeypatch.setitem(dashboard.bot_status, "last_run_at",
                        datetime.now(timezone.utc).isoformat())
    monkeypatch.setattr(dashboard, "_load_model_state", lambda name: load_state(mc))
    monkeypatch.setattr(dashboard, "DASHBOARD_AUTH_TOKEN", None)
    monkeypatch.setattr(dashboard, "_et_today_iso", lambda: TODAY)
    (tmp_path / "x.json").write_text("{}")                             # non-empty state dir
    return dashboard


def _ready(dashboard):
    body = dashboard.app.test_client().get("/ready").get_json()
    mine = [p for p in body["problems"] if "baseline" in p]
    notes = [w for w in body["warnings"] if "baseline" in w or "non-tradable" in w]
    return mine, notes


def test_ready_reports_an_unverified_baseline(tmp_path, monkeypatch):
    """A gap big enough to move the tiers (>= 2% of last_equity) that
    nothing explains is a readiness PROBLEM once the scanner has stopped
    re-checking it; a smaller one is a warning."""
    mc = make_mc(tmp_path)
    dashboard = _dash(monkeypatch, tmp_path, mc)
    final = risk_mod._ANCHOR_MAX_ATTEMPTS
    _seed(mc, cutloss_anchor_check={"date": TODAY, "status": "unexplained", "attempts": final,
                                    "last_equity": 50_000.0, "gap": 5_000.0, "residual": 5_000.0,
                                    "anchor": 50_000.0, "frozen": {}, "added": 0.0})
    problems, notes = _ready(dashboard)
    assert len(problems) == 1 and "UNVERIFIED" in problems[0] and "+10.0%" in problems[0]
    _seed(mc, cutloss_anchor_check={"date": TODAY, "status": "unexplained", "attempts": final,
                                    "last_equity": 50_000.0, "gap": 600.0, "residual": 600.0,
                                    "anchor": 50_000.0, "frozen": {}, "added": 0.0})
    problems, notes = _ready(dashboard)
    assert not problems and len(notes) == 1 and "UNVERIFIED" in notes[0]
    # an earlier session's record says nothing about today (a date far
    # from both the pinned session date and the real clock's date)
    _seed(mc, cutloss_anchor_check={"date": "2026-11-02", "status": "unexplained",
                                    "last_equity": 50_000.0, "gap": 5_000.0})
    assert _ready(dashboard) == ([], [])


def test_ready_notes_a_handled_frozen_position_without_alarming(tmp_path, monkeypatch):
    """TECH sits there for weeks: a standing 503 would train everyone to
    ignore /ready. Handled = a note in the warnings, never a problem."""
    mc = make_mc(tmp_path)
    dashboard = _dash(monkeypatch, tmp_path, mc)
    _seed(mc, cutloss_anchor_check={"date": TODAY, "status": "explained",
                                    "last_equity": 58_500.0, "gap": 8_774.09,
                                    "anchor": 67_274.09, "frozen": {"TECH": 8_774.09},
                                    "frozen_value": 8_774.09, "added": 8_774.09})
    problems, notes = _ready(dashboard)
    assert not problems
    assert len(notes) == 1 and "TECH" in notes[0] and "corrected by $8,774" in notes[0]
    _seed(mc, cutloss_anchor_check={"date": TODAY, "status": "consistent",
                                    "last_equity": 50_000.0, "gap": 3.0, "anchor": 50_000.0,
                                    "frozen": {}, "added": 0.0})
    assert _ready(dashboard) == ([], [])


def test_day_figure_uses_the_corrected_baseline(tmp_path, monkeypatch):
    """The dashboard showed +16% / +17% / +29% 'today' on every tile for
    four weeks. It now reuses the scanner's verified correction."""
    mc = make_mc(tmp_path)
    dashboard = _dash(monkeypatch, tmp_path, mc)
    today_real = datetime.now().strftime("%Y-%m-%d")
    _seed(mc, cutloss_anchor_check={"date": today_real, "status": "explained",
                                    "last_equity": 58_500.08, "gap": 8_774.09,
                                    "anchor": 67_274.17, "frozen": {"TECH": 8_774.09},
                                    "frozen_value": 8_774.09, "added": 8_774.09})
    le, src = dashboard._resolve_last_equity(mc, "58500.08", None)
    assert le == pytest.approx(67_274.17) and src == "alpaca+frozen"
    day = dashboard._day_pl_fields(67_925.96, le)
    assert day["day_pl_pct"] == pytest.approx(0.97, abs=0.01)             # was +16.1%
    assert dashboard._day_pl_fields(67_925.96, 58_500.08)["day_pl_pct"] == pytest.approx(16.11, abs=0.01)
    # after the close last_equity rolls to the new close, still without
    # TECH: the value still held is added to whatever the broker reports
    le2, src2 = dashboard._resolve_last_equity(mc, "59151.87", None)
    assert le2 == pytest.approx(59_151.87 + 8_774.09) and src2 == "alpaca+frozen"


def test_day_figure_is_untouched_without_a_verified_correction(tmp_path, monkeypatch):
    mc = make_mc(tmp_path)
    dashboard = _dash(monkeypatch, tmp_path, mc)
    assert dashboard._resolve_last_equity(mc, "50000", None) == (50_000.0, "alpaca")
    today_real = datetime.now().strftime("%Y-%m-%d")
    for rec in (
        {"date": today_real, "status": "unexplained", "last_equity": 50_000.0,
         "frozen": {"X": 3_000.0}, "frozen_value": 3_000.0, "added": 0.0},
        {"date": today_real, "status": "consistent", "last_equity": 50_000.0,
         "frozen": {"X": 3_000.0}, "frozen_value": 3_000.0, "added": 0.0},
        {"date": (datetime.now() - timedelta(days=9)).strftime("%Y-%m-%d"), "status": "explained",
         "last_equity": 50_000.0, "frozen": {"X": 3_000.0}, "frozen_value": 3_000.0, "added": 3_000.0},
        {"date": "garbage", "status": "explained", "added": 3_000.0},
        "not a dict",
    ):
        _seed(mc, cutloss_anchor_check=rec)
        assert dashboard._resolve_last_equity(mc, "50000", None) == (50_000.0, "alpaca"), rec


# ═══════════ 4. review round 2026-12-30 (before the deploy) ═════════════
#
# Each test below is one scenario the independent review reproduced
# against the first version of these fixes.

# ──────────────────────────── the baseline ──────────────────────────────

@pytest.mark.parametrize("short_by", [600.0, 1_500.0])
def test_gap_short_of_the_frozen_value_still_finds_it(tmp_path, monkeypatch, short_by):
    """The positions and the account are two reads a moment apart (on a
    falling open the account is already lower than the position rows
    imply), and a losing sale earlier in the day leaves its realized loss
    in the gap. Either way the gap falls SHORT of TECH's value by more
    than the tolerance. TECH used to be dropped as "too big for the gap"
    and the baseline stayed uncorrected all session; it is now found, and
    the correction is capped at what the two books actually show."""
    mc = make_mc(tmp_path)
    b = december_broker(move_pct=-0.01)
    b.cash -= short_by                 # in equity, in no position's intraday P&L
    wire(monkeypatch, b)
    tick(mc)
    st = load_state(mc)
    chk = st["cutloss_anchor_check"]
    tol = 0.005 * 58_500.0
    assert chk["status"] == "explained" and list(chk["frozen"]) == ["TECH"]
    assert chk["gap"] == pytest.approx(TECH_MV - short_by, abs=0.01)
    assert chk["frozen_value"] == pytest.approx(TECH_MV, abs=0.01)
    assert chk["added"] == pytest.approx(TECH_MV - short_by + tol, abs=0.01)
    assert chk["added"] <= chk["gap"] + tol + 0.01            # never above the books
    assert chk["residual"] == pytest.approx(-short_by, abs=0.01)
    assert st["daily_portfolio_start"] == pytest.approx(58_500.0 + chk["added"], abs=0.01)
    # TECH is out of the tier book and of every sell loop
    assert risk_mod.frozen_symbols_today(st, TODAY) == {"TECH"}
    assert st["daily_book_start"] == pytest.approx(b.book(exclude={"TECH"}), abs=0.01)
    # settled at the first look: no re-check on later ticks
    n = len(b.lookups)
    tick(mc); tick(mc)
    assert len(b.lookups) == n


def test_gap_far_from_the_frozen_value_is_not_forced_to_fit(tmp_path, monkeypatch):
    """A gap more than 25% away from TECH's value is not "TECH": nothing
    is added, and the mismatch is raised."""
    mc = make_mc(tmp_path)
    b = december_broker(move_pct=-0.01)
    b.cash -= 2_600.0
    wire(monkeypatch, b)
    for _ in range(6):
        tick(mc)
    st = load_state(mc)
    chk = st["cutloss_anchor_check"]
    assert chk["status"] == "unexplained" and chk["added"] == 0.0
    assert st["daily_portfolio_start"] == pytest.approx(58_500.0)


def test_a_transient_read_skew_settles_on_the_next_tick(tmp_path, monkeypatch, caplog):
    """Tick 1: the account read is $600 behind the position rows (a moment
    apart on a fast open) — a gap nothing explains. It used to stand all
    day as BASELINE UNVERIFIED; the next tick's reads agree and the check
    closes without any alarm."""
    mc = make_mc(tmp_path)
    b = Broker({"AAA": {"qty": 600.0, "price": 99.0, "lastday": 100.0},
                "BBB": {"qty": 400.0, "price": 99.0, "lastday": 100.0}},
               cash=-50_000.0, last_equity=50_000.0)
    b.cash -= 600.0
    wire(monkeypatch, b)
    caplog.set_level(logging.INFO)
    tick(mc)
    assert load_state(mc)["cutloss_anchor_check"]["status"] == "unexplained"
    b.cash += 600.0
    tick(mc)
    chk = load_state(mc)["cutloss_anchor_check"]
    assert chk["status"] == "consistent" and chk["attempts"] == 2
    assert load_state(mc)["daily_portfolio_start"] == pytest.approx(50_000.0)
    assert any("settled at attempt 2" in r.message for r in caplog.records)
    assert not any(r.levelno >= logging.ERROR for r in caplog.records)
    tick(mc); tick(mc)
    assert load_state(mc)["cutloss_anchor_check"]["attempts"] == 2      # no further re-check


def test_live_overnight_shape_one_lookup_and_no_alarm(tmp_path, monkeypatch, caplog):
    """The primary slot as the broker reported it on 2026-12-30 01:04 ET:
    TECH left out ($8,774.09), a further $556 the positions do not show,
    and 21 other names whose price has not moved (worth $2-4k each). The
    first version of the looser candidate rule asked the broker about
    those too, spent the whole lookup budget and called the check failed;
    an ordinary unmoved name must now fit what is LEFT of the gap."""
    mc = make_mc(tmp_path)
    pos = {"TECH": {"qty": TECH_QTY, "price": TECH_PX, "lastday": TECH_PX, "marginable": False},
           "MOVED": {"qty": 500.0, "price": 100.6194, "lastday": 100.0}}        # +$309.70 today
    for i in range(21):
        pos[f"U{i:02d}"] = {"qty": 20.0 + i, "price": 100.0, "lastday": 100.0}   # $2,000 .. $4,000
    book = sum(p["qty"] * p["price"] for p in pos.values())
    last_equity = 58_500.08
    b = Broker(pos, cash=last_equity + TECH_MV + 309.70 + 556.03 - book,
               last_equity=last_equity, inactive={"TECH"})
    wire(monkeypatch, b)
    caplog.set_level(logging.INFO)
    tick(mc)
    st = load_state(mc)
    chk = st["cutloss_anchor_check"]
    assert chk["status"] == "explained" and b.lookups == ["TECH"]
    assert chk["gap"] == pytest.approx(TECH_MV + 556.03, abs=0.02)
    assert chk["added"] == pytest.approx(TECH_MV, abs=0.01)
    assert chk["residual"] == pytest.approx(556.03, abs=0.02)
    assert st["daily_portfolio_start"] == pytest.approx(last_equity + TECH_MV, abs=0.01)
    assert any("$+556.0" in r.message and "not accounted for" in r.message for r in caplog.records)
    tick(mc); tick(mc)
    assert b.lookups == ["TECH"]                       # settled: no re-check
    # 0.95% of last_equity: a note on /ready, not an alarm
    dashboard = _dash(monkeypatch, tmp_path, mc)
    problems, notes = _ready(dashboard)
    assert not problems and len(notes) == 1 and "corrected by $8,774" in notes[0]


def test_an_ordinary_unmoved_name_that_fits_is_still_asked_about(tmp_path, monkeypatch):
    """A frozen asset the broker still flags as marginable is found when
    its value fits the gap outright."""
    mc = make_mc(tmp_path)
    b = Broker({"AAA": {"qty": 1000.0, "price": 99.0, "lastday": 100.0},
                "ODD": {"qty": 100.0, "price": 30.0, "lastday": 30.0}},      # marginable, inactive
               cash=-50_000.0, last_equity=50_000.0 - 1_000.0 + 0.0, inactive={"ODD"})
    b.last_equity = b.equity() - (-1_000.0) - 3_000.0                        # ODD left out
    wire(monkeypatch, b)
    tick(mc)
    chk = load_state(mc)["cutloss_anchor_check"]
    assert chk["status"] == "explained" and chk["frozen"] == {"ODD": 3_000.0}


def test_retries_spend_their_lookups_on_names_not_asked_about_yet(tmp_path, monkeypatch, caplog):
    """The process slot overnight: TECH left out, a further $1,113 the
    positions do not show, and 20 unmoved names small enough to fit that
    remainder. Eight lookups a tick: TECH and seven of them at 09:30,
    the next seven at 09:31, the last six at 09:32 — then every unmoved
    name that could be part of the gap has been asked about, none is
    frozen, and the check closes as explained (it used to ask about the
    same seven five times and end as BASELINE UNVERIFIED)."""
    mc = make_mc(tmp_path)
    pos = {"TECH": {"qty": TECH_QTY, "price": TECH_PX, "lastday": TECH_PX, "marginable": False},
           "MOVED": {"qty": 500.0, "price": 101.0, "lastday": 100.0}}
    for i in range(20):
        pos[f"U{i:02d}"] = {"qty": 10.0 + 0.2 * i, "price": 100.0, "lastday": 100.0}   # $1,000 .. $1,380
    book = sum(p["qty"] * p["price"] for p in pos.values())
    last_equity = 70_672.83
    b = Broker(pos, cash=last_equity + TECH_MV + 500.0 + 1_112.81 - book,
               last_equity=last_equity, inactive={"TECH"})
    wire(monkeypatch, b)
    caplog.set_level(logging.INFO)
    tick(mc)
    st = load_state(mc)
    assert st["cutloss_anchor_check"]["status"] == "lookup_failed"
    assert st["daily_portfolio_start"] == pytest.approx(last_equity + TECH_MV, abs=0.01)   # TECH in at once
    assert len(b.lookups) == risk_mod._ANCHOR_MAX_ASSET_LOOKUPS
    tick(mc); tick(mc)
    chk = load_state(mc)["cutloss_anchor_check"]
    assert chk["status"] == "explained" and chk["attempts"] == 3
    assert chk["frozen"] == {"TECH": pytest.approx(TECH_MV, abs=0.01)}
    assert chk["residual"] == pytest.approx(1_112.81, abs=0.02)
    asked = [x for x in b.lookups if x != "TECH"]
    assert sorted(asked) == sorted(f"U{i:02d}" for i in range(20))        # each exactly once
    assert len(chk["cleared"]) == 20
    assert load_state(mc)["daily_portfolio_start"] == pytest.approx(last_equity + TECH_MV, abs=0.01)
    assert not any("BASELINE UNVERIFIED" in r.message for r in caplog.records)
    n = len(b.lookups)
    tick(mc); tick(mc)
    assert len(b.lookups) == n                         # settled


def two_frozen_broker() -> Broker:
    """Two frozen names ($8,000 and $1,500), both left out of last_equity."""
    return Broker(
        positions={
            "AAA": {"qty": 600.0, "price": 99.0, "lastday": 100.0},
            "BBB": {"qty": 400.0, "price": 99.0, "lastday": 100.0},
            "F1": {"qty": 100.0, "price": 80.0, "lastday": 80.0, "marginable": False},
            "F2": {"qty": 100.0, "price": 15.0, "lastday": 15.0, "marginable": False},
        },
        cash=-50_000.0, last_equity=50_000.0, inactive={"F1", "F2"})


def test_partly_verified_gap_is_retried_for_the_rest(tmp_path, monkeypatch, caplog):
    """F1 verifies, the lookup for F2 fails. The first version called that
    "explained" (within 25% of F1) and never looked again: the baseline
    stayed $1,500 short. Now the verified part goes into the baseline at
    once and the check is repeated for the rest."""
    mc = make_mc(tmp_path)
    b = two_frozen_broker()
    b.lookup_fail_syms = {"F2"}
    wire(monkeypatch, b)
    caplog.set_level(logging.INFO)
    tick(mc)
    st = load_state(mc)
    chk = st["cutloss_anchor_check"]
    assert chk["status"] == "lookup_failed" and chk["frozen"] == {"F1": 8_000.0}
    assert chk["added"] == pytest.approx(8_000.0) and chk["residual"] == pytest.approx(1_500.0)
    assert st["daily_portfolio_start"] == pytest.approx(58_000.0)
    assert st["daily_book_start"] == pytest.approx(b.book(exclude={"F1"}), abs=0.01)
    assert any("$8,000.00 of it is verified" in r.message for r in caplog.records)
    b.lookup_fail_syms = set()
    tick(mc)
    st = load_state(mc)
    chk = st["cutloss_anchor_check"]
    assert chk["status"] == "explained" and chk["attempts"] == 2
    assert chk["frozen"] == {"F1": 8_000.0, "F2": 1_500.0}
    assert st["daily_portfolio_start"] == pytest.approx(59_500.0)
    assert st["daily_book_start"] == pytest.approx(b.book(exclude={"F1", "F2"}), abs=0.01)


def test_partly_verified_gap_that_never_resolves_keeps_the_verified_part(tmp_path, monkeypatch, caplog):
    mc = make_mc(tmp_path)
    b = two_frozen_broker()
    b.lookup_fail_syms = {"F2"}
    wire(monkeypatch, b)
    caplog.set_level(logging.INFO)
    for _ in range(8):
        tick(mc)
    st = load_state(mc)
    chk = st["cutloss_anchor_check"]
    assert chk["status"] == "unexplained" and chk["attempts"] == risk_mod._ANCHOR_MAX_ATTEMPTS
    assert st["daily_portfolio_start"] == pytest.approx(58_000.0)          # F1 stays in
    assert risk_mod.frozen_symbols_today(st, TODAY) == {"F1"}
    loud = [r.message for r in caplog.records if "BASELINE UNVERIFIED" in r.message]
    assert len(loud) == 1 and "$8,000.00 is verified" in loud[0] and "$+1,500.00" in loud[0]


def test_booked_corporate_action_adds_no_more_than_the_books_show(tmp_path, monkeypatch):
    """The merger books at $60.00 a share against a last mark of $72.99:
    $7,212.57 of cash replaces a position last valued $8,774.09. The
    baseline is raised by what the books show (the cash, plus tolerance) —
    not by the old mark, which would open the day 2.3% "down"."""
    mc = make_mc(tmp_path)
    _seed(mc, cutloss_anchor_check={"date": "2026-12-29", "status": "explained",
                                    "frozen": {"TECH": round(TECH_MV, 2)}})
    b = december_broker(move_pct=-0.01)
    cash_in = TECH_QTY * 60.0
    b.cash += cash_in
    del b.pos["TECH"]
    wire(monkeypatch, b)
    tick(mc)
    st = load_state(mc)
    chk = st["cutloss_anchor_check"]
    tol = 0.005 * 58_500.0
    assert chk["status"] == "explained_booked"
    assert chk["gap"] == pytest.approx(cash_in, abs=0.01)
    assert chk["added"] == pytest.approx(cash_in + tol, abs=0.01)
    assert chk["added"] < TECH_MV
    assert chk["residual"] == pytest.approx(cash_in - TECH_MV, abs=0.01)
    assert st["daily_portfolio_start"] == pytest.approx(58_500.0 + cash_in + tol, abs=0.01)


def test_yesterdays_unsettled_check_does_not_forget_a_known_frozen_name(tmp_path, monkeypatch):
    """Yesterday's check never settled (asset endpoint down all morning),
    so its own `frozen` is empty — but the session before had verified
    TECH. Today the endpoint is still down: the older verdict stands."""
    mc = make_mc(tmp_path)
    _seed(mc, cutloss_anchor_check={"date": "2026-12-29", "status": "unexplained", "attempts": 5,
                                    "frozen": {}, "prior_frozen": {"TECH": round(TECH_MV, 2)}})
    b = december_broker(move_pct=-0.01)
    b.lookup_fails = True
    wire(monkeypatch, b)
    tick(mc)
    st = load_state(mc)
    assert st["cutloss_anchor_check"]["status"] == "explained"
    assert st["daily_portfolio_start"] == pytest.approx(TRUE_PREV_CLOSE, abs=0.01)
    # ... whereas a CLEAN verdict yesterday with nothing frozen is final
    mc2 = make_mc(tmp_path / "b")
    (tmp_path / "b").mkdir()
    _seed(mc2, cutloss_anchor_check={"date": "2026-12-29", "status": "consistent",
                                     "frozen": {}, "prior_frozen": {"TECH": round(TECH_MV, 2)}})
    b2 = december_broker(move_pct=-0.01)
    b2.lookup_fails = True
    wire(monkeypatch, b2)
    tick(mc2)
    assert load_state(mc2)["cutloss_anchor_check"]["status"] == "lookup_failed"


def test_a_known_frozen_name_stays_out_of_the_sell_loops_when_the_gap_does_not_fit(tmp_path, monkeypatch):
    """TECH was verified yesterday. Today the books disagree by an amount
    that is not TECH's value (so the baseline is left alone and the
    mismatch is raised) — but TECH is still not tradable: it stays out of
    the tier book and gets no order."""
    mc = make_mc(tmp_path)
    _seed(mc, cutloss_anchor_check={"date": "2026-12-29", "status": "explained",
                                    "frozen": {"TECH": round(TECH_MV, 2)}})
    b = december_broker(move_pct=-0.05)             # true -8.9%: Tier 1
    b.cash -= 3_000.0                               # gap = TECH - $3,000: not a fit
    wire(monkeypatch, b)
    tick(mc)
    st = load_state(mc)
    chk = st["cutloss_anchor_check"]
    assert chk["status"] == "unexplained" and chk["added"] == 0.0
    assert st["daily_portfolio_start"] == pytest.approx(58_500.0)
    assert risk_mod.frozen_symbols_today(st, TODAY) == {"TECH"}
    assert st["daily_book_start"] == pytest.approx(b.book(exclude={"TECH"}), abs=0.01)
    # and with a negative gap just the same
    mc2 = make_mc(tmp_path / "n")
    (tmp_path / "n").mkdir()
    _seed(mc2, cutloss_anchor_check={"date": "2026-12-29", "status": "explained",
                                     "frozen": {"TECH": round(TECH_MV, 2)}})
    b2 = december_broker(move_pct=-0.01)
    b2.last_equity = TRUE_PREV_CLOSE + 4_000.0
    wire(monkeypatch, b2)
    tick(mc2)
    st2 = load_state(mc2)
    assert st2["cutloss_anchor_check"]["status"] == "unexplained"
    assert risk_mod.frozen_symbols_today(st2, TODAY) == {"TECH"}


# ─────────────────────── the tier, read by read ─────────────────────────

def test_fills_landing_before_the_order_list_is_read_are_not_sold_twice(tmp_path, monkeypatch):
    """09:31. The scanner reads the positions (pass 1 still unfilled); the
    sells fill; THEN the order list is read — empty. Sized on that first
    read, the whole excess looked unsold and not working, and went out a
    second time. The positions are now read again after the list."""
    mc = make_mc(tmp_path)
    b = october_broker()
    morning = b.book()
    wire(monkeypatch, b)
    tick(mc)
    assert b.sold() == pytest.approx(0.4 * morning, abs=0.5)
    b.before_list = lambda: b.fill(1.0)
    tick(mc)
    assert len(b.placed) == 3, "the filled sells were sold a second time"
    assert b.book() == pytest.approx(0.6 * morning, abs=0.5)
    assert load_state(mc)["cutloss_tier_session"]["done"] is True


def test_fills_landing_after_the_order_list_is_read_only_delay_the_close(tmp_path, monkeypatch):
    """The other interleaving: the list still shows the sells working, they
    fill, and the positions read after it already shows them gone. The
    book is under-counted for one tick (safe side): nothing is sold, the
    level closes a tick later."""
    mc = make_mc(tmp_path)
    b = october_broker()
    morning = b.book()
    wire(monkeypatch, b)
    tick(mc)
    b.after_list = lambda: b.fill(1.0)
    tick(mc)
    assert len(b.placed) == 3
    assert not load_state(mc)["cutloss_tier_session"]["done"]
    tick(mc)
    assert len(b.placed) == 3
    assert load_state(mc)["cutloss_tier_session"]["done"] is True
    assert b.book() == pytest.approx(0.6 * morning, abs=0.5)


def test_positions_unreadable_right_after_a_pass_is_treated_as_blind(tmp_path, monkeypatch, caplog):
    """The second read fails 60s after a pass: the positions in hand are
    older than the order list, so a fill between the two would read as
    unsold. That tick sells nothing."""
    mc = make_mc(tmp_path)
    b = october_broker()
    b.reject = {"AAA"}                         # leaves a real shortfall to top up
    wire(monkeypatch, b)
    caplog.set_level(logging.INFO)
    tick(mc)
    assert len(b.placed) == 2
    b.fill(1.0)
    b.reject = set()
    b.reread_fails = True
    tick(mc)
    assert len(b.placed) == 2
    assert any("not selling blind" in r.message for r in caplog.records)
    b.reread_fails = False
    tick(mc)                                   # readable again: the top-up goes out
    assert len(b.placed) == 5


def test_a_failed_second_read_never_holds_back_a_first_pass(tmp_path, monkeypatch):
    mc = make_mc(tmp_path)
    b = october_broker()
    b.reread_fails = True
    wire(monkeypatch, b)
    tick(mc)
    assert len(b.placed) == 3
    assert b.sold() == pytest.approx(0.4 * 136_760.78, abs=0.5)


def test_a_sell_stuck_on_a_halted_name_does_not_keep_the_level_open(tmp_path, monkeypatch):
    """AAA's $27k sell never fills (the name is halted). The level used to
    stay open for as long as that order worked — and every tick of that
    time a 2% upward drift would have sold again. It now closes five
    minutes after its own pass; drift after that sells nothing."""
    mc = make_mc(tmp_path)
    b = october_broker()
    b.move(-0.021)                             # -13.1% on the day: deep in the Tier 1 band
    assert -0.1333 < b.equity() / b.last_equity - 1.0 < -0.13
    morning = b.book()
    wire(monkeypatch, b)
    tick(mc)
    assert len(b.placed) == 3
    b.fill(1.0, only={"BBB", "CCC"})
    tick(mc)                                   # 60s: AAA still working, level open
    st = load_state(mc)
    assert not st["cutloss_tier_session"]["done"] and len(b.placed) == 3
    Clock.advance(risk_mod._TIER_BLIND_WINDOW_S)
    tick(mc)                                   # > 5 min after the pass: closed
    assert load_state(mc)["cutloss_tier_session"]["done"] is True
    assert len(b.working) == 1                 # AAA's sell is still sitting there
    b.move(+0.03)                              # +3% drift: 2.4% of the morning book above target
    assert b.equity() / b.last_equity - 1.0 < -0.08
    stuck = float(b.working[0]["notional"])
    assert b.book() - stuck - 0.6 * morning > risk_mod._TIER_DONE_TOL_FRAC * morning
    tick(mc); tick(mc)
    assert len(b.placed) == 3, "drift re-opened a closed tier"


def test_a_level_that_sold_nothing_itself_waits_for_others_orders(tmp_path, monkeypatch):
    """Someone else's sells (the gate pass's) are working and, counted as
    gone, they already bring the book to the Tier 1 target. The level must
    not close on the strength of orders that can still be cancelled
    unfilled: it stays open, and acts when they are."""
    mc = make_mc(tmp_path)
    b = october_broker()
    morning = b.book()
    for sym, p in b.pos.items():               # a gate sell of 40% is working
        b.working.append({"id": f"g{sym}", "symbol": sym, "side": "sell", "type": "limit",
                          "notional": str(0.4 * p["qty"] * p["price"]), "qty": None,
                          "filled_qty": "0", "filled_avg_price": None, "status": "accepted"})
    wire(monkeypatch, b)
    tick(mc)
    Clock.advance(risk_mod._TIER_BLIND_WINDOW_S)
    tick(mc)
    assert not b.placed
    assert "cutloss_tier_session" not in load_state(mc)      # nothing recorded, nothing closed
    b.working.clear()                          # the gate's limits are cancelled unfilled
    tick(mc)
    assert b.sold() == pytest.approx(0.4 * morning, abs=0.5)


def test_tier2_with_an_unreadable_order_list_goes_out_capped(tmp_path, monkeypatch, caplog):
    """Tier 1 at 09:30 (unfilled). The venue's order list stops answering
    and the account falls through Tier 2 at 09:31. The first version held
    Tier 2 for the five-minute blind window and then sold it without
    netting anything. Now it goes out at once, capped: all tier sells of
    the day together never exceed what the level's rule sells from the
    morning book (70%)."""
    mc = make_mc(tmp_path)
    _seed(mc, applied_exposure_multiplier=1.0, tier_floor_multiplier=1.0)
    b = october_broker()
    morning = b.book()
    wire(monkeypatch, b)
    caplog.set_level(logging.INFO)
    tick(mc)
    assert b.sold() == pytest.approx(0.4 * morning, abs=0.5)
    b.listing_fails = True
    b.move(-0.035)
    assert -0.1867 < b.equity() / b.last_equity - 1.0 < -0.1333
    live_now = b.book()
    tick(mc)
    assert b.sold() == pytest.approx(0.7 * morning, abs=1.0)            # 40% + a capped 30%
    assert any("capped at" in r.message for r in caplog.records)
    st = load_state(mc)
    assert st["cutloss_tier_session"]["level"] == 2 and st["cutloss_tier_session"]["passes"] == 1
    assert st["cutloss_tier_session"]["day_sold_usd"] == pytest.approx(0.7 * morning, abs=1.0)
    # bookkeeping: this crossing keeps 30/(30+30) of the book it cuts from
    assert st["tier_floor_multiplier"] == pytest.approx(0.6 * 0.5, abs=2e-3)
    b.fill(1.0)
    assert b.book() == pytest.approx(live_now - 0.7 * morning, abs=1.0)
    assert b.book() > 0.25 * morning                                   # not an emptied book
    tick(mc)                                   # still unreadable, 60s after the pass: skip
    b.listing_fails = False
    tick(mc)
    assert load_state(mc)["cutloss_tier_session"]["done"] is True
    assert len(b.placed) == 6


def test_blind_passes_never_exceed_the_levels_rule(tmp_path, monkeypatch):
    """Order list down for the whole morning, nothing fills: Tier 1 sends
    its 40% once. After the blind window a further blind pass would be
    allowed — and is capped at zero, because the rule's amount is out."""
    mc = make_mc(tmp_path)
    b = october_broker()
    morning = b.book()
    b.listing_fails = True
    wire(monkeypatch, b)
    tick(mc)
    assert b.sold() == pytest.approx(0.4 * morning, abs=0.5)
    for _ in range(3):
        Clock.advance(risk_mod._TIER_BLIND_WINDOW_S)
        tick(mc)
    assert b.sold() == pytest.approx(0.4 * morning, abs=0.5)
    assert len(b.placed) == 3


# ─────────────────── the tier and the slot's rebalance ──────────────────

def test_tier1_is_held_while_the_slots_rebalance_is_trading(tmp_path, monkeypatch, caplog):
    """stop_grid: rebalance first, tier check after, on the post-rebalance
    book. A tier pass landing WHILE the rebalance traded was sized on the
    morning anchor against a book in motion (the review reproduced an
    81%-of-book result where the rule says 60%, a Tier 2 at 18% instead of
    30%, and a cut the next morning's gate pass bought back). The scanner
    now holds Tier 1/2 for that window."""
    mc = make_mc(tmp_path)
    b = october_broker()
    wire(monkeypatch, b)
    caplog.set_level(logging.INFO)
    set_rebalance_trading(mc.name, True)
    tick(mc); tick(mc)
    assert not b.placed and "cutloss_tier_session" not in load_state(mc)
    assert any("Tier 1/2 held" in r.message for r in caplog.records)
    # the rebalance finishes: new book measured, anchor refreshed, marker off
    for p in b.pos.values():                   # it rebuilt the book 10% larger
        b.cash -= 0.10 * p["qty"] * p["price"]
        p["qty"] *= 1.10
    new_book = b.book()
    risk_mod.refresh_daily_book_anchor_after_rebalance(
        mc, {"reconciliation": {"book": {"achieved_gross_usd": new_book}}}, logger)
    set_rebalance_trading(mc.name, False)
    assert b.equity() / b.last_equity - 1.0 < -0.08
    tick(mc)                                   # first tick after: Tier 1 on the NEW book
    assert b.sold() == pytest.approx(0.4 * new_book, abs=0.5)
    b.fill(1.0)
    tick(mc)
    assert b.book() == pytest.approx(0.6 * new_book, abs=0.5)
    assert load_state(mc)["cutloss_tier_session"]["done"] is True


def test_tier2_is_held_too_but_tier3_never(tmp_path, monkeypatch):
    mc = make_mc(tmp_path)
    b = october_broker()
    b.move(-0.035)                             # Tier 2 territory
    assert -0.1867 < b.equity() / b.last_equity - 1.0 < -0.1333
    wire(monkeypatch, b)
    set_rebalance_trading(mc.name, True)
    tick(mc)
    assert not b.placed
    b.move(-0.03)                              # through Tier 3 (-18.67%)
    assert b.equity() / b.last_equity - 1.0 < -0.1867
    tick(mc)
    assert load_state(mc)["portfolio_stop_tripped_date"] == TODAY
    assert sorted(o["symbol"] for o in b.placed) == ["AAA", "BBB", "CCC"]


def test_another_slots_rebalance_holds_nothing(tmp_path, monkeypatch):
    mc = make_mc(tmp_path)
    b = october_broker()
    wire(monkeypatch, b)
    set_rebalance_trading("combo_v2_exp", True)
    tick(mc)
    assert len(b.placed) == 3


def test_rebalance_marker_expires_and_never_raises(monkeypatch):
    now = [1_000.0]
    monkeypatch.setattr(state_mod.time, "monotonic", lambda: now[0])
    set_rebalance_trading("x", True)
    assert rebalance_trading("x") and not rebalance_trading("y")
    now[0] += state_mod.REBALANCE_HOLD_MAX_S - 1
    assert rebalance_trading("x")
    now[0] += 2                                # a run that died without clearing it
    assert not rebalance_trading("x")
    set_rebalance_trading("x", True)
    set_rebalance_trading("x", False)
    set_rebalance_trading("never-set", False)
    assert not rebalance_trading("x")
    assert rebalance_trading(None) is False


# ───────────── the frozen position in the rebalance bookkeeping ─────────

class _Cfg:
    max_gross_exposure = 1.0


_DIAG = {"exposure_multiplier": 1.0, "gross_pre_gate": 1.0, "gross_final": 1.0}


def _rebalance_result(equity, achieved_tradable, tech, n_rejected=1,
                      traded=60_000.0, unfilled=0.0):
    """Shaped like the stored live results: the refused TECH exit is in the
    order total (its notional is the position's value), so the RAW fill
    rate is below 97% even when every order that could fill did."""
    orders = traded + (tech if n_rejected else 0.0)
    filled = traded - unfilled
    return {"portfolio_value": equity, "portfolio_value_after": equity,
            "target_gross_usd": 2.0 * equity,
            "reconciliation": {
                "book": {"achieved_gross_usd": round(achieved_tradable + tech, 2)},
                "flow": {"orders_notional_usd": round(orders, 2),
                         "filled_notional_usd": round(filled, 2),
                         "fill_rate_notional": round(filled / orders, 4),
                         "n_rejected": n_rejected,
                         "rejected_symbols": ["TECH"] * n_rejected, "n_unfilled_cancelled": 0}}}


def test_rebalance_bookkeeping_leaves_the_frozen_position_out(tmp_path, monkeypatch):
    """Live, 2026-12-08/09: the rebalance built the tradable book to
    design, the reconciliation counted TECH on top, and the gate
    bookkeeping recorded 103.4% / 104.5% "achieved" — the next morning's
    pass then trimmed the tradable book to compensate. With TECH taken
    out, a book at design reads as design, and that pass holds."""
    mc = make_mc(tmp_path)
    equity, tech = 67_274.09, 8_774.09
    design = 2.0 * equity
    _seed(mc, cutloss_anchor_check={"date": TODAY, "status": "explained",
                                    "frozen": {"TECH": tech}, "added": tech})
    rb = _rebalance_result(equity, design, tech)
    gu.set_gate_state_at_rebalance(mc, dict(_DIAG), _Cfg(), logger, result=rb, leverage=2.0)
    st = load_state(mc)
    assert st["applied_exposure_multiplier"] == pytest.approx(1.0, abs=1e-4)
    assert st["tier_floor_multiplier"] == 1.0
    assert st["gate_ref"]["rebalance_shortfall"] == pytest.approx(1.0, abs=1e-4)
    # the caller's record is not rewritten
    assert rb["reconciliation"]["book"]["achieved_gross_usd"] == pytest.approx(design + tech, abs=0.01)
    assert rb["reconciliation"]["flow"]["n_rejected"] == 1
    # next morning: gate unchanged at 1.0 → the pass holds (it sold ~6% before)
    Clock.advance(86_400)
    _seed(mc, cutloss_anchor_check={"date": "2026-12-31", "status": "explained",
                                    "frozen": {"TECH": tech}, "added": tech})
    orders: list = []
    _wire_gate(monkeypatch, orders,
               _gate_positions({"S000": 0.6 * design, "S001": 0.4 * design, "TECH": tech}), mult=1.0)
    info = _run_gate(mc)
    assert info["action"] == "hold" and not orders


def test_rebalance_bookkeeping_without_a_verified_frozen_name_is_unchanged(tmp_path):
    """No record for today (the scanner has not ticked): exactly the old
    arithmetic — nothing is assumed about any position."""
    mc = make_mc(tmp_path)
    equity, tech = 67_274.09, 8_774.09
    _seed(mc, cutloss_anchor_check={"date": "2026-12-29", "status": "explained",
                                    "frozen": {"TECH": tech}, "added": tech})
    gu.set_gate_state_at_rebalance(mc, dict(_DIAG), _Cfg(), logger,
                                   result=_rebalance_result(equity, 2.0 * equity, tech), leverage=2.0)
    assert load_state(mc)["applied_exposure_multiplier"] == pytest.approx(1.0652, abs=1e-3)


def test_frozen_exit_rejection_is_not_a_funding_issue(tmp_path):
    """Every order that could fill did, and the tradable book landed at 90%
    of design through untraded drift — that moves `applied`, never the
    sticky floor. The TECH exit is refused at every rebalance: counted as
    a rejection, or left in the order total the fill rate is measured
    against (raw 87%), it would have turned that 90% into a floor until
    the next rebalance."""
    mc = make_mc(tmp_path)
    equity, tech = 67_274.09, 8_774.09
    design = 2.0 * equity
    _seed(mc, cutloss_anchor_check={"date": TODAY, "status": "explained",
                                    "frozen": {"TECH": tech}, "added": tech})
    rb = _rebalance_result(equity, 0.90 * design, tech)
    assert rb["reconciliation"]["flow"]["fill_rate_notional"] < 0.97          # raw, TECH counted
    gu.set_gate_state_at_rebalance(mc, dict(_DIAG), _Cfg(), logger, result=rb, leverage=2.0)
    st = load_state(mc)
    assert st["applied_exposure_multiplier"] == pytest.approx(0.90, abs=1e-4)
    assert st["tier_floor_multiplier"] == 1.0
    # orders that COULD fill and did not are still a funding issue
    short = _rebalance_result(equity, 0.90 * design, tech, unfilled=6_000.0)
    gu.set_gate_state_at_rebalance(mc, dict(_DIAG), _Cfg(), logger, result=short, leverage=2.0)
    assert load_state(mc)["tier_floor_multiplier"] == pytest.approx(0.90, abs=1e-4)
    # a rejection on a TRADABLE name is still a funding issue
    rb = _rebalance_result(equity, 0.90 * design, tech)
    rb["reconciliation"]["flow"].update(n_rejected=2, rejected_symbols=["TECH", "AAA"])
    gu.set_gate_state_at_rebalance(mc, dict(_DIAG), _Cfg(), logger, result=rb, leverage=2.0)
    assert load_state(mc)["tier_floor_multiplier"] == pytest.approx(0.90, abs=1e-4)


def test_result_without_frozen_never_raises(tmp_path, monkeypatch):
    mc = make_mc(tmp_path)
    assert gu._result_without_frozen(mc, None) == ({}, 0.0)
    _seed(mc, cutloss_anchor_check={"date": TODAY, "frozen": {"TECH": 100.0}})
    assert gu._result_without_frozen(mc, None) == ({}, 0.0)
    res, usd = gu._result_without_frozen(mc, {"reconciliation": {"book": None, "flow": None}})
    assert usd == 0.0 and res["reconciliation"]["book"] == {}
    # a frozen value larger than the achieved book is not subtracted
    res, usd = gu._result_without_frozen(
        mc, {"reconciliation": {"book": {"achieved_gross_usd": 50.0}}})
    assert usd == 0.0 and res["reconciliation"]["book"]["achieved_gross_usd"] == 50.0
    monkeypatch.setattr(gu, "load_state", lambda mc_: (_ for _ in ()).throw(OSError("disk")))
    assert gu._result_without_frozen(mc, {"a": 1}) == ({"a": 1}, 0.0)


# ───────────────────── the gate pass after a tier pass ──────────────────

def _tier_record(seconds_ago: float) -> dict:
    ts = (Clock.now(timezone.utc) - timedelta(seconds=seconds_ago)).isoformat()
    return {"date": TODAY, "level": 1, "passes": 1, "done": True, "last_pass_ts": ts}


def test_gate_pass_stands_down_when_orders_are_unreadable_right_after_a_tier_pass(tmp_path, monkeypatch):
    """"Unreadable" is not "clear" two minutes after Tier 1 sold: its
    market sells may still be working."""
    mc = make_mc(tmp_path)
    _seed(mc, applied_exposure_multiplier=0.6, tier_floor_multiplier=0.6, gate_ref=GATE_REF,
          cutloss_tier_session=_tier_record(120))
    orders: list = []
    _wire_gate(monkeypatch, orders, _gate_positions({"S000": 60_000.0}), listing_fails=True)
    info = _run_gate(mc)
    assert info["skipped"] == "orders_unreadable_after_tier_pass" and not orders
    assert load_state(mc)["applied_exposure_multiplier"] == pytest.approx(0.6)
    # ... ten minutes after the pass an unreadable list no longer blocks
    _seed(mc, cutloss_tier_session=_tier_record(600))
    info = _run_gate(mc)
    assert info["action"] == "scaled" and len(orders) == 1


def test_gate_pass_sizes_on_positions_read_after_the_order_check(tmp_path, monkeypatch):
    """Tier 1 sold four minutes ago. The pass read the positions at its
    top (before the last fills landed), then finds the order list clean.
    Scaling the first read would sell half of a $100k book that is in fact
    $60k. The positions are read again after the order check."""
    mc = make_mc(tmp_path)
    _seed(mc, applied_exposure_multiplier=0.6, tier_floor_multiplier=0.6, gate_ref=GATE_REF,
          daily_book_start=100_000.0, daily_book_start_date=TODAY,
          cutloss_tier_session=_tier_record(240))
    orders: list = []
    stale = _gate_positions({"S000": 60_000.0, "S001": 40_000.0})
    settled = _gate_positions({"S000": 36_000.0, "S001": 24_000.0})
    _wire_gate(monkeypatch, orders, stale)
    reads = [stale, settled]
    monkeypatch.setattr(gu, "get_positions", lambda mc_, lg: reads.pop(0) if len(reads) > 1 else reads[0])
    info = _run_gate(mc)
    assert info["action"] == "scaled"
    assert info["scale"]["book_before"] == pytest.approx(60_000.0)
    assert sum(float(o["notional"]) for o in orders) == pytest.approx(30_000.0, abs=0.05)


def test_gate_pass_stands_down_when_positions_cannot_be_read_again(tmp_path, monkeypatch):
    mc = make_mc(tmp_path)
    _seed(mc, applied_exposure_multiplier=0.6, tier_floor_multiplier=0.6, gate_ref=GATE_REF,
          cutloss_tier_session=_tier_record(240))
    orders: list = []
    _wire_gate(monkeypatch, orders, _gate_positions({"S000": 60_000.0}))
    reads = [_gate_positions({"S000": 60_000.0})]

    def flaky(mc_, lg):
        if reads:
            return reads.pop(0)
        raise AlpacaHTTPError("504", status_code=504)
    monkeypatch.setattr(gu, "get_positions", flaky)
    info = _run_gate(mc)
    assert info["skipped"] == "positions_unreadable_after_tier_pass" and not orders


def test_gate_pass_reads_positions_once_on_a_day_without_a_tier(tmp_path, monkeypatch):
    """No tier today: the pass is exactly what it was — one positions read."""
    mc = make_mc(tmp_path)
    _seed(mc, applied_exposure_multiplier=0.6, tier_floor_multiplier=0.6, gate_ref=GATE_REF,
          cutloss_tier_session={"date": "2026-12-29", "level": 1, "passes": 1, "done": True,
                                "last_pass_ts": "2026-12-29T14:31:00+00:00"})
    orders: list = []
    _wire_gate(monkeypatch, orders, _gate_positions({"S000": 60_000.0}))
    n = []
    monkeypatch.setattr(gu, "get_positions",
                        lambda mc_, lg: (n.append(1), _gate_positions({"S000": 60_000.0}))[1])
    assert _run_gate(mc)["action"] == "scaled" and len(n) == 1


def test_tier_pass_age_is_per_session_and_never_raises():
    now = Clock.now(timezone.utc)
    st = {"cutloss_tier_session": {"date": TODAY,
                                   "last_pass_ts": (now - timedelta(seconds=90)).isoformat()}}
    assert risk_mod.tier_pass_age_s(st) == pytest.approx(90.0, abs=0.01)
    assert risk_mod.tier_pass_age_s(st, today_iso="2026-12-31") is None
    naive = {"cutloss_tier_session": {"date": TODAY,
                                      "last_pass_ts": (now - timedelta(seconds=30)).replace(tzinfo=None).isoformat()}}
    assert risk_mod.tier_pass_age_s(naive) == pytest.approx(30.0, abs=0.01)
    for junk in (None, {}, {"cutloss_tier_session": "x"},
                 {"cutloss_tier_session": {"date": TODAY}},
                 {"cutloss_tier_session": {"date": TODAY, "last_pass_ts": "garbage"}}):
        assert risk_mod.tier_pass_age_s(junk) is None


def test_frozen_positions_today_is_per_session_and_never_raises():
    st = {"cutloss_anchor_check": {"date": TODAY, "frozen": {"TECH": 8_774.09, "X": None}}}
    assert risk_mod.frozen_positions_today(st) == {"TECH": 8_774.09, "X": 0.0}
    assert risk_mod.frozen_positions_today(st, "2026-12-31") == {}
    for junk in (None, {}, {"cutloss_anchor_check": "x"},
                 {"cutloss_anchor_check": {"date": TODAY, "frozen": 7}}):
        assert risk_mod.frozen_positions_today(junk, TODAY) == {}


# ─────────────────────────────── /ready ─────────────────────────────────

def test_ready_only_warns_while_the_baseline_is_still_being_rechecked(tmp_path, monkeypatch):
    """A 10% gap at 09:30:05 may be two reads a moment apart: while the
    scanner is still re-checking it (five ticks), /ready warns; it turns
    into a problem only when the re-checks are exhausted."""
    mc = make_mc(tmp_path)
    dashboard = _dash(monkeypatch, tmp_path, mc)
    _seed(mc, cutloss_anchor_check={"date": TODAY, "status": "unexplained", "attempts": 2,
                                    "last_equity": 50_000.0, "gap": 5_000.0, "residual": 5_000.0,
                                    "anchor": 50_000.0, "frozen": {}, "added": 0.0})
    problems, notes = _ready(dashboard)
    assert not problems and len(notes) == 1 and "re-checking, attempt 2/5" in notes[0]


def test_ready_reports_a_partly_verified_baseline(tmp_path, monkeypatch):
    mc = make_mc(tmp_path)
    dashboard = _dash(monkeypatch, tmp_path, mc)
    # still retrying: F1 is in the baseline, F2 is not known yet
    _seed(mc, cutloss_anchor_check={"date": TODAY, "status": "lookup_failed", "attempts": 2,
                                    "last_equity": 50_000.0, "gap": 9_500.0, "residual": 1_500.0,
                                    "anchor": 58_000.0, "frozen": {"F1": 8_000.0}, "added": 8_000.0})
    problems, notes = _ready(dashboard)
    assert not problems and len(notes) == 1
    assert "$8,000 of it verified" in notes[0] and "off by $+1,500" in notes[0]
    # final: 3% of last_equity unaccounted for → problem
    _seed(mc, cutloss_anchor_check={"date": TODAY, "status": "unexplained", "attempts": 5,
                                    "last_equity": 50_000.0, "gap": 9_500.0, "residual": 1_500.0,
                                    "anchor": 58_000.0, "frozen": {"F1": 8_000.0}, "added": 8_000.0})
    problems, notes = _ready(dashboard)
    assert len(problems) == 1 and "off by $+1,500" in problems[0]
    # "explained" within the 25% band, but the leftover alone is 3%: problem + the note
    _seed(mc, cutloss_anchor_check={"date": TODAY, "status": "explained", "attempts": 1,
                                    "last_equity": 50_000.0, "gap": 9_500.0, "residual": 1_500.0,
                                    "anchor": 58_000.0, "frozen": {"F1": 8_000.0}, "added": 8_000.0})
    problems, notes = _ready(dashboard)
    assert len(problems) == 1 and "only partly verified" in problems[0] and "+3.0%" in problems[0]
    assert len(notes) == 1 and "corrected by $8,000" in notes[0]


def test_ready_reports_a_gap_that_falls_well_short_of_the_frozen_value(tmp_path, monkeypatch):
    """TECH is found, the correction is capped at what the books show —
    and the $1,500 by which the books fall short of TECH's value (2.6% of
    last_equity) is raised: something else moved equity."""
    mc = make_mc(tmp_path)
    dashboard = _dash(monkeypatch, tmp_path, mc)
    b = december_broker(move_pct=-0.01)
    b.cash -= 1_500.0
    wire(monkeypatch, b)
    tick(mc)
    assert load_state(mc)["cutloss_anchor_check"]["status"] == "explained"
    problems, notes = _ready(dashboard)
    assert len(problems) == 1 and "only partly verified" in problems[0] and "$-1,500" in problems[0]
    assert len(notes) == 1 and "TECH" in notes[0]
    # a $600 shortfall (1.0%) is inside the alarm threshold: note only
    mc2 = make_mc(tmp_path / "s")
    (tmp_path / "s").mkdir()
    b2 = december_broker(move_pct=-0.01)
    b2.cash -= 600.0
    wire(monkeypatch, b2)
    tick(mc2)
    monkeypatch.setattr(dashboard.pipeline, "get_active_models", lambda: [mc2])
    monkeypatch.setattr(dashboard, "_load_model_state", lambda name: load_state(mc2))
    problems, notes = _ready(dashboard)
    assert not problems and len(notes) == 1


@pytest.mark.parametrize("status", ["unchecked", "check_error", "no_baseline"])
def test_ready_says_when_the_baseline_was_not_checked(tmp_path, monkeypatch, status):
    """These three ran silently: the drawdown is measured from last_equity
    as reported, with nobody told that nothing verified it."""
    mc = make_mc(tmp_path)
    dashboard = _dash(monkeypatch, tmp_path, mc)
    _seed(mc, cutloss_anchor_check={"date": TODAY, "status": status, "last_equity": 50_000.0,
                                    "gap": None, "anchor": 50_000.0, "frozen": {}, "added": 0.0})
    problems, notes = _ready(dashboard)
    assert not problems and len(notes) == 1 and "NOT CHECKED" in notes[0] and status in notes[0]


def test_day_figure_uses_the_verified_part_of_a_partly_verified_baseline(tmp_path, monkeypatch):
    mc = make_mc(tmp_path)
    dashboard = _dash(monkeypatch, tmp_path, mc)
    today_real = datetime.now().strftime("%Y-%m-%d")
    _seed(mc, cutloss_anchor_check={"date": today_real, "status": "unexplained", "attempts": 5,
                                    "last_equity": 50_000.0, "gap": 9_500.0, "residual": 1_500.0,
                                    "anchor": 58_000.0, "frozen": {"F1": 8_000.0},
                                    "frozen_value": 8_000.0, "added": 8_000.0})
    assert dashboard._resolve_last_equity(mc, "50000", None) == (58_000.0, "alpaca+frozen")


# ═══════════ 5. second review round 2026-12-30 (before the deploy) ══════
#
# What the second review reproduced: a baseline re-check that runs AFTER
# the account has traded (a tier pass on the first tick). The sale's
# realized intraday loss stays in `equity` and leaves the positions' own
# intraday P&L, so the broker's two books no longer differ by the frozen
# value — and the re-check threw away the correction the first look had
# verified, on exactly the day the deeper tiers matter.

def _primary_like(move_pct=-0.055):
    """The primary slot's shape: TECH frozen and left out of last_equity,
    twenty tradable names, one small name that has not traded yet."""
    names = {f"N{i:02d}": {"qty": 54.74576, "price": 100.0, "lastday": 100.0}
             for i in range(20)}
    pos = dict(names)
    pos["SML"] = {"qty": 5.0, "price": 100.0, "lastday": 100.0}
    pos["TECH"] = {"qty": TECH_QTY, "price": TECH_PX, "lastday": TECH_PX,
                   "marginable": False}
    book = sum(q["qty"] * q["price"] for q in pos.values())
    le = 58_500.08
    b = Broker(pos, cash=le + TECH_MV - book, last_equity=le, inactive={"TECH"})
    b.move(move_pct, exclude={"TECH", "SML"})
    return b, le + TECH_MV


@pytest.mark.parametrize("filled", [1.0, 0.35])
def test_recheck_after_a_tier_pass_keeps_the_verified_baseline(tmp_path, monkeypatch,
                                                               caplog, filled):
    """Tick 1: TECH verified and in the baseline, one other lookup times
    out and the account read is $400 ahead of the positions ("lookup
    failed": to be re-checked). The day is -8.4%: Tier 1 sells on that
    same tick. When the sells fill, the broker's books carry their
    realized loss — the re-check must not un-correct the baseline."""
    mc = make_mc(tmp_path)
    b, true_close = _primary_like()
    wire(monkeypatch, b)
    b.lookup_fail_syms = {"SML"}
    b.account_skew = 400.0
    caplog.set_level(logging.INFO)
    assert (b.equity() / true_close - 1) * 100 < -8.0
    tick(mc)
    st = load_state(mc)
    assert st["cutloss_anchor_check"]["status"] == "lookup_failed"
    assert st["daily_portfolio_start"] == pytest.approx(true_close, abs=0.01)
    assert st["cutloss_tier_session"]["level"] == 1 and len(b.placed) == 21
    b.account_skew = 0.0
    b.fill(filled)
    for _ in range(5):
        tick(mc)
    st = load_state(mc)
    chk = st["cutloss_anchor_check"]
    assert st["daily_portfolio_start"] == pytest.approx(true_close, abs=0.01)
    assert chk["added"] == pytest.approx(TECH_MV, abs=0.01)
    assert list(chk["frozen"]) == ["TECH"]
    assert chk["closed"] == "holdings_changed" and chk["attempts"] == 1
    assert chk["status"] == "unexplained"            # the final form of "lookup_failed"
    assert risk_mod.frozen_symbols_today(st, TODAY) == {"TECH"}
    assert len(b.placed) == 21                       # Tier 1 once, nothing else
    assert sum("baseline check closed" in r.getMessage() for r in caplog.records) == 1
    assert not any("BASELINE UNVERIFIED" in r.getMessage() for r in caplog.records)
    # the deeper tiers still see the true day
    b.fill(1.0)
    while (b.equity() / true_close - 1) * 100 > -14.0:
        b.move(-0.005, exclude={"TECH", "SML"})
    n = len(b.placed)
    tick(mc)
    assert load_state(mc)["cutloss_tier_session"]["level"] == 2
    assert len(b.placed) > n and "TECH" not in b.attempts


def test_recheck_goes_on_while_the_tier_sells_have_not_filled(tmp_path, monkeypatch):
    """Same morning, but the market sells are still working at tick 2 (on
    2026-10-30 they took up to four minutes): nothing has been realized
    yet, the books are still comparable, and the re-check settles."""
    mc = make_mc(tmp_path)
    b, true_close = _primary_like()
    wire(monkeypatch, b)
    b.lookup_fail_syms = {"SML"}
    b.account_skew = 400.0
    tick(mc)
    assert load_state(mc)["cutloss_anchor_check"]["status"] == "lookup_failed"
    assert len(b.placed) == 21 and len(b.working) == 21
    b.account_skew = 0.0
    b.lookup_fail_syms = set()
    tick(mc)                                          # nothing filled yet
    st = load_state(mc)
    chk = st["cutloss_anchor_check"]
    assert chk["status"] == "explained" and chk["attempts"] == 2
    assert not chk.get("closed")
    assert st["daily_portfolio_start"] == pytest.approx(true_close, abs=0.01)
    b.fill(1.0)
    tick(mc)                                          # settled: not looked at again
    assert load_state(mc)["cutloss_anchor_check"]["attempts"] == 2


def test_a_verified_name_survives_a_recheck_whose_lookups_all_fail(tmp_path, monkeypatch, caplog):
    """Day 1 (no earlier record). Tick 1 verifies TECH; the re-checks'
    asset lookups all time out. What the broker confirmed at tick 1
    stands: the name is not asked about again and stays in the baseline.
    The $400 left over is 0.7% of last_equity: the final line is a
    WARNING, not an ERROR."""
    mc = make_mc(tmp_path)
    b, true_close = _primary_like(move_pct=-0.01)
    wire(monkeypatch, b)
    b.lookup_fail_syms = {"SML"}
    b.account_skew = 400.0
    caplog.set_level(logging.INFO)
    tick(mc)
    assert load_state(mc)["cutloss_anchor_check"]["verified"] == ["TECH"]
    b.lookup_fails = True                             # the asset endpoint is down
    asked = len(b.lookups)
    for _ in range(4):
        tick(mc)
    st = load_state(mc)
    chk = st["cutloss_anchor_check"]
    assert "TECH" not in b.lookups[asked:]            # verified once: not asked again
    assert chk["frozen"] == {"TECH": pytest.approx(TECH_MV, abs=0.01)}
    assert chk["added"] == pytest.approx(TECH_MV, abs=0.01)
    assert st["daily_portfolio_start"] == pytest.approx(true_close, abs=0.01)
    assert chk["attempts"] == risk_mod._ANCHOR_MAX_ATTEMPTS and chk["status"] == "unexplained"
    final = [r for r in caplog.records if "BASELINE UNVERIFIED" in r.getMessage()]
    assert len(final) == 1 and final[0].levelno == logging.WARNING
    assert "$8,774.09 is verified" in final[0].getMessage() and "$+400.00" in final[0].getMessage()


def test_a_later_look_never_lowers_what_an_earlier_one_added(tmp_path, monkeypatch):
    """Nothing trades between the looks; the second one reads the account
    $3,000 behind the positions (the gap no longer fits TECH). The
    verified correction stays; the third look settles."""
    mc = make_mc(tmp_path)
    b, true_close = _primary_like(move_pct=-0.01)
    wire(monkeypatch, b)
    b.lookup_fail_syms = {"SML"}
    b.account_skew = 400.0
    tick(mc)
    assert load_state(mc)["daily_portfolio_start"] == pytest.approx(true_close, abs=0.01)
    b.account_skew = -3_000.0
    b.lookup_fail_syms = set()
    tick(mc)
    st = load_state(mc)
    assert st["cutloss_anchor_check"]["status"] == "unexplained"
    assert st["cutloss_anchor_check"]["added"] == pytest.approx(TECH_MV, abs=0.01)
    assert st["daily_portfolio_start"] == pytest.approx(true_close, abs=0.01)
    assert risk_mod.frozen_symbols_today(st, TODAY) == {"TECH"}
    b.account_skew = 0.0
    tick(mc)
    st = load_state(mc)
    assert st["cutloss_anchor_check"]["status"] == "explained"
    assert st["cutloss_anchor_check"]["attempts"] == 3
    assert st["daily_portfolio_start"] == pytest.approx(true_close, abs=0.01)


def test_price_moves_alone_do_not_close_the_recheck(tmp_path, monkeypatch):
    """Only a change in what is HELD ends the re-check; prices moving
    between the looks do not."""
    mc = make_mc(tmp_path)
    b, true_close = _primary_like(move_pct=-0.01)
    wire(monkeypatch, b)
    b.lookup_fail_syms = {"SML"}
    b.account_skew = 400.0
    tick(mc)
    first = load_state(mc)["cutloss_anchor_check"]["holdings"]
    b.move(-0.004, exclude={"TECH"})
    b.account_skew = 0.0
    b.lookup_fail_syms = set()
    tick(mc)
    chk = load_state(mc)["cutloss_anchor_check"]
    assert chk["holdings"] == first and not chk.get("closed")
    assert chk["status"] == "explained" and chk["attempts"] == 2


def test_recheck_without_a_frozen_name_closes_quietly_after_a_tier_pass(tmp_path, monkeypatch,
                                                                        caplog):
    """No frozen name at all. Tick 1 reads the account $300 behind the
    positions ("unexplained", to be re-checked) on a -9.2% day: Tier 1
    sells. The re-check used to see the sale's realized loss, alarm
    "BASELINE UNVERIFIED" at ERROR and put a PROBLEM on /ready — on a
    tier day, about a baseline that was right."""
    mc = make_mc(tmp_path)
    b = Broker({"AAA": {"qty": 600.0, "price": 100.0, "lastday": 100.0},
                "BBB": {"qty": 400.0, "price": 100.0, "lastday": 100.0}},
               cash=-50_000.0, last_equity=50_000.0)
    b.move(-0.046)
    wire(monkeypatch, b)
    b.account_skew = -300.0
    caplog.set_level(logging.INFO)
    tick(mc)
    assert load_state(mc)["cutloss_anchor_check"]["status"] == "unexplained"
    assert len(b.placed) == 2
    b.account_skew = 0.0
    b.fill(1.0)
    for _ in range(5):
        tick(mc)
    st = load_state(mc)
    chk = st["cutloss_anchor_check"]
    assert st["daily_portfolio_start"] == pytest.approx(50_000.0)
    assert chk["closed"] == "holdings_changed" and chk["attempts"] == 1
    assert chk["residual"] == pytest.approx(-300.0, abs=0.01)
    closed = [r for r in caplog.records if "baseline check closed" in r.getMessage()]
    assert len(closed) == 1 and closed[0].levelno == logging.WARNING
    assert not any(r.levelno >= logging.ERROR and "baseline" in r.getMessage().lower()
                   for r in caplog.records)
    dashboard = _dash(monkeypatch, tmp_path, mc)
    problems, notes = _ready(dashboard)
    assert problems == []
    assert len(notes) == 1 and "UNVERIFIED" in notes[0] and "re-checking" not in notes[0]


def test_unaccounted_part_is_the_whole_gap_when_nothing_was_added(tmp_path, monkeypatch,
                                                                  caplog):
    """A verified non-tradable name worth 6% of last_equity; the gap is
    30% bigger than it, so it is NOT accepted as the explanation and
    nothing is added. The baseline can then be off by the whole gap
    (7.8%), not by the $900 the name leaves over: /ready must say so, as
    a problem."""
    mc = make_mc(tmp_path)
    le = 50_000.0
    b = Broker({"AAA": {"qty": 1000.0, "price": 99.0, "lastday": 100.0},
                "DEAD": {"qty": 100.0, "price": 30.0, "lastday": 30.0, "marginable": False}},
               cash=0.0, last_equity=le, inactive={"DEAD"})
    b.cash = le + 3_900.0 - 1_000.0 - b.book()        # gap 3,900: DEAD 3,000 + 900 more
    wire(monkeypatch, b)
    caplog.set_level(logging.INFO)
    for _ in range(6):
        tick(mc)
    st = load_state(mc)
    chk = st["cutloss_anchor_check"]
    assert chk["status"] == "unexplained" and chk["added"] == 0.0
    assert st["daily_portfolio_start"] == pytest.approx(le)
    assert chk["residual"] == pytest.approx(3_900.0, abs=0.01)
    assert chk["frozen"] == {"DEAD": 3_000.0}         # still out of the sell loops
    final = [r for r in caplog.records if "BASELINE UNVERIFIED" in r.getMessage()]
    assert len(final) == 1 and "$+3,900.00" in final[0].getMessage()
    dashboard = _dash(monkeypatch, tmp_path, mc)
    problems, notes = _ready(dashboard)
    assert len(problems) == 1 and "$+3,900" in problems[0] and "+7.8%" in problems[0]


def test_holdings_fingerprint_follows_share_counts_only():
    rows = [{"symbol": "AAA", "qty": "10.5", "current_price": "100"},
            {"symbol": "BBB", "qty": "3", "current_price": "50"}]
    same = [{"symbol": "BBB", "qty": "3.0", "current_price": "49"},
            {"symbol": "AAA", "qty": "10.500000", "current_price": "101"}]
    sold = [{"symbol": "AAA", "qty": "10.4", "current_price": "100"},
            {"symbol": "BBB", "qty": "3", "current_price": "50"}]
    fp = risk_mod._holdings_fingerprint
    assert fp(rows) and fp(rows) == fp(same)
    assert fp(rows) != fp(sold) and fp(rows) != fp(rows[:1])
    assert fp([{"symbol": "AAA", "qty": "n/a"}]) == ""       # unusable: no verdict


def test_an_unusable_fingerprint_never_closes_the_recheck(tmp_path, monkeypatch):
    mc = make_mc(tmp_path)
    b, true_close = _primary_like(move_pct=-0.01)
    wire(monkeypatch, b)
    b.lookup_fail_syms = {"SML"}
    b.account_skew = 400.0
    tick(mc)
    monkeypatch.setattr(risk_mod, "_holdings_fingerprint", lambda positions: "")
    b.account_skew = 0.0
    b.lookup_fail_syms = set()
    tick(mc)
    chk = load_state(mc)["cutloss_anchor_check"]
    assert not chk.get("closed") and chk["status"] == "explained" and chk["attempts"] == 2


def test_a_recheck_that_errors_leaves_the_earlier_look_standing(tmp_path, monkeypatch, caplog):
    """The re-check itself raises (a malformed payload). The first look's
    verified correction stays; the error is logged."""
    mc = make_mc(tmp_path)
    b, true_close = _primary_like(move_pct=-0.01)
    wire(monkeypatch, b)
    b.lookup_fail_syms = {"SML"}
    b.account_skew = 400.0
    tick(mc)
    assert load_state(mc)["daily_portfolio_start"] == pytest.approx(true_close, abs=0.01)

    def boom(*a, **kw):
        raise RuntimeError("payload")
    monkeypatch.setattr(risk_mod, "_resolve_session_anchor", boom)
    caplog.set_level(logging.INFO)
    for _ in range(5):
        tick(mc)
    st = load_state(mc)
    chk = st["cutloss_anchor_check"]
    assert st["daily_portfolio_start"] == pytest.approx(true_close, abs=0.01)
    assert chk["added"] == pytest.approx(TECH_MV, abs=0.01) and list(chk["frozen"]) == ["TECH"]
    assert chk["attempts"] == risk_mod._ANCHOR_MAX_ATTEMPTS and chk["status"] == "unexplained"
    assert any("keeping the earlier look" in r.getMessage() for r in caplog.records)


def test_rebalance_bookkeeping_on_the_stored_december_8_record(tmp_path, monkeypatch):
    """The primary's 2026-12-08 rebalance exactly as the bot stored it: 68
    orders, 56 filled, 11 unconfirmed when the reconciliation ran, TECH's
    exit refused. The deployed code recorded 103.4% of design "achieved"
    (TECH counted on top) and the next morning's pass sold $5,021 of the
    tradable book. Without TECH the book reads as what it was at that
    moment — 95.4% of design — and, because orders that could fill had
    not, that shortfall is the sticky floor (the existing rule). Applied
    and floor carry the same factor, so the next morning's pass holds."""
    mc = make_mc(tmp_path)
    tech = 8_774.09
    _seed(mc, cutloss_anchor_check={"date": TODAY, "status": "explained",
                                    "frozen": {"TECH": tech}, "added": tech})
    rb = {"portfolio_value": 67_687.92, "portfolio_value_after": 67_581.66,
          "target_gross_usd": 110_145.30, "auto_scaled_to_buying_power": False,
          "reconciliation": {
              "book": {"achieved_gross_usd": 113_693.20, "achieved_leverage": 1.6797,
                       "target_gross_usd": 110_145.30},
              "flow": {"fill_rate_notional": 0.7904, "filled_notional_usd": 87_321.49,
                       "orders_notional_usd": 110_483.73, "n_filled": 56, "n_orders": 68,
                       "n_rejected": 1, "n_unconfirmed": 11, "n_unfilled_cancelled": 0,
                       "rejected_symbols": ["TECH"]}}}
    diag = {"exposure_multiplier": 0.9764, "gross_pre_gate": 0.8333, "gross_final": 0.8136}
    gu.set_gate_state_at_rebalance(mc, diag, _Cfg(), logger, result=rb, leverage=2.0)
    st = load_state(mc)
    assert st["applied_exposure_multiplier"] == pytest.approx(0.9315, abs=2e-4)   # deployed code: 1.0094
    assert st["tier_floor_multiplier"] == pytest.approx(0.9541, abs=2e-4)
    assert st["gate_ref"]["rebalance_shortfall"] == pytest.approx(0.9541, abs=2e-4)
    res, usd = gu._result_without_frozen(mc, rb)
    assert usd == pytest.approx(tech)
    assert res["reconciliation"]["flow"]["fill_rate_notional"] == pytest.approx(0.8585, abs=1e-4)
    assert res["reconciliation"]["flow"]["n_rejected"] == 0
    assert rb["reconciliation"]["flow"]["fill_rate_notional"] == 0.7904           # stored record untouched
    assert rb["reconciliation"]["flow"]["orders_notional_usd"] == 110_483.73
    # next morning, the gate where it was at the rebalance: the pass holds
    Clock.advance(86_400)
    _seed(mc, cutloss_anchor_check={"date": "2026-12-31", "status": "explained",
                                    "frozen": {"TECH": tech}, "added": tech})
    orders: list = []
    _wire_gate(monkeypatch, orders,
               _gate_positions({"S000": 60_000.0, "S001": 44_919.11, "TECH": tech}), mult=0.9764)
    info = _run_gate(mc)
    assert info["action"] == "hold" and not orders


def test_blind_tier2_after_a_gate_scale_down_can_still_sell(tmp_path, monkeypatch):
    """Tier 1 at 09:30 sells 40% of the morning book; the 09:35 gate pass
    halves the book, and the day anchor with it. Later the session reaches
    Tier 2 while the venue's order list is unreadable. The cap on a blind
    pass counts today's tier sells in the ANCHOR's dollars — left in
    pre-scale dollars it came out negative and Tier 2 could not sell at
    all until the list came back."""
    mc = make_mc(tmp_path)
    b = Broker({"AAA": {"qty": 600.0, "price": 100.0, "lastday": 100.0},
                "BBB": {"qty": 400.0, "price": 100.0, "lastday": 100.0}},
               cash=-50_000.0, last_equity=50_000.0)
    _seed(mc, applied_exposure_multiplier=1.0, tier_floor_multiplier=1.0)
    wire(monkeypatch, b)
    b.move(-0.045)                                    # -9% on equity: Tier 1
    tick(mc); b.fill(1.0); tick(mc)
    st = load_state(mc)
    morning = st["daily_book_start"]
    assert st["cutloss_tier_session"]["day_sold_usd"] == pytest.approx(0.4 * morning, abs=0.5)
    for q in b.pos.values():                          # the gate pass: half of every position
        b.cash += 0.5 * q["qty"] * q["price"]
        q["qty"] *= 0.5
    risk_mod.rescale_daily_book_anchor(mc, 0.5, b.book(), logger)
    st = load_state(mc)
    assert st["daily_book_start"] == pytest.approx(0.5 * morning)
    assert st["cutloss_tier_session"]["day_sold_usd"] == pytest.approx(0.2 * morning, abs=0.5)
    Clock.advance(400)                                # well past the blind window
    b.move((50_000.0 * 0.85 - b.equity()) / b.book())  # session -15%: Tier 2
    b.listing_fails = True
    n = len(b.placed)
    tick(mc)
    assert len(b.placed) - n == 2                     # sold on the first blind tick
    b.fill(1.0)
    assert b.book() == pytest.approx(0.3 * 0.5 * morning, rel=0.005)
    # a zero factor (full de-lever) leaves the record alone
    before = load_state(mc)["cutloss_tier_session"]["day_sold_usd"]
    risk_mod.rescale_daily_book_anchor(mc, 0.0, 0.0, logger)
    assert load_state(mc)["cutloss_tier_session"]["day_sold_usd"] == before


# ─────────── gaps the second review's mutation run exposed ──────────────

def test_the_likeliest_name_is_asked_first_whatever_its_ticker(tmp_path, monkeypatch):
    """Ten small names have not traded yet and each would fit the gap; the
    frozen one is called ZZZ. It is asked FIRST (non-marginable, value
    closest to the gap): one lookup settles the check. Alphabetical order
    would spend the whole lookup budget on names that trade."""
    mc = make_mc(tmp_path)
    pos = {f"A{i:02d}": {"qty": 5.0, "price": 100.0, "lastday": 100.0} for i in range(10)}
    pos["MOVER"] = {"qty": 900.0, "price": 99.0, "lastday": 100.0}
    pos["ZZZ"] = {"qty": 50.0, "price": 100.0, "lastday": 100.0, "marginable": False}
    le = 50_000.0
    b = Broker(pos, cash=0.0, last_equity=le, inactive={"ZZZ"})
    b.cash = le + 5_000.0 - 900.0 - b.book()          # gap = ZZZ's $5,000
    wire(monkeypatch, b)
    tick(mc)
    chk = load_state(mc)["cutloss_anchor_check"]
    assert b.lookups == ["ZZZ"]
    assert chk["status"] == "explained" and chk["frozen"] == {"ZZZ": 5_000.0}
    # among ordinary names, the one whose value is closest to the gap goes first
    mc2 = make_mc(tmp_path / "o")
    (tmp_path / "o").mkdir()
    pos2 = {"AAA": {"qty": 1.0, "price": 100.0, "lastday": 100.0},
            "BBB": {"qty": 3.0, "price": 100.0, "lastday": 100.0},
            "ODD": {"qty": 9.0, "price": 100.0, "lastday": 100.0},      # $900, inactive, marginable
            "MOVER": {"qty": 900.0, "price": 99.0, "lastday": 100.0}}
    b2 = Broker(pos2, cash=0.0, last_equity=le, inactive={"ODD"})
    b2.cash = le + 900.0 - 900.0 - b2.book()
    wire(monkeypatch, b2)
    tick(mc2)
    assert b2.lookups == ["ODD"]
    # a non-marginable name goes before an ordinary one whose value is closer
    mc3 = make_mc(tmp_path / "m")
    (tmp_path / "m").mkdir()
    pos3 = {"AAA": {"qty": 52.5, "price": 100.0, "lastday": 100.0},     # $5,250: closest to the gap
            "ZZZ": {"qty": 50.0, "price": 100.0, "lastday": 100.0, "marginable": False},
            "MOVER": {"qty": 900.0, "price": 99.0, "lastday": 100.0}}
    b3 = Broker(pos3, cash=0.0, last_equity=le, inactive={"ZZZ"})
    b3.cash = le + 5_300.0 - 900.0 - b3.book()                          # gap = ZZZ + $300
    wire(monkeypatch, b3)
    tick(mc3)
    chk3 = load_state(mc3)["cutloss_anchor_check"]
    assert b3.lookups == ["ZZZ"]
    assert chk3["status"] == "explained" and chk3["residual"] == pytest.approx(300.0, abs=0.01)


def test_cleared_names_are_asked_again_at_the_next_session(tmp_path, monkeypatch):
    """"The broker said it trades" holds for the session it was said in.
    The next morning the same name is frozen and left out of last_equity:
    it must be asked about again."""
    mc = make_mc(tmp_path)
    le = 50_000.0
    b = Broker({"MOVER": {"qty": 900.0, "price": 99.0, "lastday": 100.0},
                "NNN": {"qty": 5.0, "price": 100.0, "lastday": 100.0}},
               cash=0.0, last_equity=le)
    b.cash = le - 900.0 - b.book()                    # the books agree ...
    b.account_skew = 600.0                            # ... but the account read is $600 ahead
    wire(monkeypatch, b)
    for _ in range(6):
        tick(mc)
    chk = load_state(mc)["cutloss_anchor_check"]
    assert chk["cleared"] == ["NNN"] and b.lookups == ["NNN"]      # asked once, then remembered
    # next session: NNN is inactive and the broker leaves it out of last_equity
    Clock.advance(86_400 - 360)
    b.account_skew = 0.0
    b.inactive = {"NNN"}
    b.last_equity = b.equity() - b.pos["NNN"]["qty"] * 100.0 + 900.0
    asked = len(b.lookups)
    tick(mc)
    st = load_state(mc)
    chk = st["cutloss_anchor_check"]
    assert chk["date"] == "2026-12-31" and b.lookups[asked:] == ["NNN"]
    assert chk["status"] == "explained" and chk["frozen"] == {"NNN": 500.0}
    assert st["daily_portfolio_start"] == pytest.approx(b.last_equity + 500.0)


def test_a_level_is_not_closed_on_a_tick_that_cannot_see_the_venue(tmp_path, monkeypatch):
    """Tier 1 sold and filled; ten minutes later the book is at target but
    the order list is unreadable. The level is closed only by a tick that
    could see the venue."""
    mc = make_mc(tmp_path)
    b = october_broker()
    wire(monkeypatch, b)
    tick(mc)
    b.fill(1.0)
    Clock.advance(600)
    b.listing_fails = True
    tick(mc)
    sess = load_state(mc)["cutloss_tier_session"]
    assert sess["level"] == 1 and not sess.get("done") and len(b.placed) == 3
    b.listing_fails = False
    tick(mc)
    assert load_state(mc)["cutloss_tier_session"]["done"] is True and len(b.placed) == 3


def test_a_failed_lookup_never_releases_a_name_verified_before(tmp_path, monkeypatch):
    """The asset endpoint is down this morning. A name verified at the last
    session stays out of the sell loops — when the broker's books agree,
    and when they disagree by an amount that is not its value."""
    # (a) books agree: the broker's last_equity includes TECH today
    mc = make_mc(tmp_path)
    _seed(mc, cutloss_anchor_check={"date": "2026-12-29", "status": "explained",
                                    "frozen": {"TECH": round(TECH_MV, 2)}})
    b = december_broker(move_pct=-0.01)
    b.last_equity = TRUE_PREV_CLOSE
    b.lookup_fails = True
    wire(monkeypatch, b)
    tick(mc)
    st = load_state(mc)
    assert st["cutloss_anchor_check"]["status"] == "consistent"
    assert risk_mod.frozen_symbols_today(st, TODAY) == {"TECH"}
    assert st["daily_portfolio_start"] == pytest.approx(TRUE_PREV_CLOSE)
    # (b) books disagree by $4,000 the other way: nothing fits, TECH still out
    mc2 = make_mc(tmp_path / "n")
    (tmp_path / "n").mkdir()
    _seed(mc2, cutloss_anchor_check={"date": "2026-12-29", "status": "explained",
                                     "frozen": {"TECH": round(TECH_MV, 2)}})
    b2 = december_broker(move_pct=-0.01)
    b2.last_equity = TRUE_PREV_CLOSE + 4_000.0
    b2.lookup_fails = True
    wire(monkeypatch, b2)
    tick(mc2)
    st2 = load_state(mc2)
    assert st2["cutloss_anchor_check"]["status"] == "unexplained"
    assert risk_mod.frozen_symbols_today(st2, TODAY) == {"TECH"}
    assert st2["daily_book_start"] == pytest.approx(b2.book(exclude={"TECH"}), abs=0.01)


def test_gate_pass_leaves_the_frozen_name_out_of_the_positions_it_reads_again(tmp_path, monkeypatch):
    """A tier sold today, so the pass reads the positions a second time —
    and that second read must leave TECH out too: no order for it, and its
    value is not part of the book that is scaled."""
    mc = make_mc(tmp_path)
    tech = 8_774.09
    _seed(mc, applied_exposure_multiplier=0.6, tier_floor_multiplier=0.6, gate_ref=GATE_REF,
          daily_book_start=100_000.0, daily_book_start_date=TODAY,
          cutloss_tier_session=_tier_record(240),
          cutloss_anchor_check={"date": TODAY, "status": "explained",
                                "frozen": {"TECH": tech}, "added": tech})
    orders: list = []
    held = _gate_positions({"S000": 36_000.0, "S001": 24_000.0, "TECH": tech})
    _wire_gate(monkeypatch, orders, held)
    info = _run_gate(mc)
    assert info["action"] == "scaled" and info["non_tradable_excluded"] == ["TECH"]
    assert info["scale"]["book_before"] == pytest.approx(60_000.0)
    assert {o["symbol"] for o in orders} == {"S000", "S001"}
    assert sum(float(o["notional"]) for o in orders) == pytest.approx(30_000.0, abs=0.05)
    assert not info["scale"].get("failed")


def test_day_figure_after_the_roll_and_with_a_capped_correction(tmp_path, monkeypatch):
    """What the scanner ADDED (capped at what the two books showed) is used
    while the broker's last_equity is the number the scanner saw; once it
    has rolled to a new close, the value of the non-tradable positions
    still held is used. A record in which nothing was added corrects
    nothing — before or after the roll."""
    mc = make_mc(tmp_path)
    dashboard = _dash(monkeypatch, tmp_path, mc)
    today_real = datetime.now().strftime("%Y-%m-%d")
    _seed(mc, cutloss_anchor_check={"date": today_real, "status": "explained",
                                    "last_equity": 58_500.08, "gap": 8_174.09,
                                    "frozen": {"TECH": 8_774.09}, "frozen_value": 8_774.09,
                                    "added": 8_466.59})
    assert dashboard._resolve_last_equity(mc, "58500.08", None) == (
        pytest.approx(58_500.08 + 8_466.59), "alpaca+frozen")
    assert dashboard._resolve_last_equity(mc, "59151.87", None) == (
        pytest.approx(59_151.87 + 8_774.09), "alpaca+frozen")
    _seed(mc, cutloss_anchor_check={"date": today_real, "status": "unexplained",
                                    "last_equity": 50_000.0, "gap": 3_900.0,
                                    "frozen": {"DEAD": 3_000.0}, "frozen_value": 3_000.0,
                                    "added": 0.0})
    assert dashboard._resolve_last_equity(mc, "50000", None) == (50_000.0, "alpaca")
    assert dashboard._resolve_last_equity(mc, "50700", None) == (50_700.0, "alpaca")


def test_a_frozen_name_is_taken_out_of_the_day_book_once(tmp_path, monkeypatch):
    """The record of an earlier look no longer lists TECH as frozen but
    says the day-start book already leaves it out (`book_out`). The next
    look finds it again: its value is not subtracted a second time."""
    mc = make_mc(tmp_path)
    b, true_close = _primary_like(move_pct=-0.01)
    wire(monkeypatch, b)
    b.lookup_fail_syms = {"SML"}
    b.account_skew = 400.0
    tick(mc)
    st = load_state(mc)
    book0 = st["daily_book_start"]
    assert book0 == pytest.approx(b.book(exclude={"TECH"}), abs=0.01)
    assert st["cutloss_anchor_check"]["book_out"] == ["TECH"]
    rec = dict(st["cutloss_anchor_check"])
    rec.update(frozen={}, verified=[], added=0.0, anchor=rec["last_equity"])   # a look that lost it
    _seed(mc, cutloss_anchor_check=rec, daily_portfolio_start=rec["last_equity"])
    b.lookup_fail_syms = set()
    b.account_skew = 0.0
    tick(mc)
    st = load_state(mc)
    assert st["cutloss_anchor_check"]["frozen"] == {"TECH": pytest.approx(TECH_MV, abs=0.01)}
    assert st["daily_portfolio_start"] == pytest.approx(true_close, abs=0.01)
    assert st["daily_book_start"] == pytest.approx(book0)          # not subtracted again
    # a name that is NEW to the record is still taken out, once
    rec = dict(st["cutloss_anchor_check"])
    rec.update(status="lookup_failed", attempts=2, frozen={}, verified=[], book_out=[])
    _seed(mc, cutloss_anchor_check=rec)
    tick(mc)
    st = load_state(mc)
    assert st["daily_book_start"] == pytest.approx(book0 - TECH_MV, abs=0.01)
    assert st["cutloss_anchor_check"]["book_out"] == ["TECH"]


def test_a_name_the_broker_now_says_trades_gives_its_correction_back(tmp_path, monkeypatch):
    """PPP was verified yesterday. This morning its lookup times out — it
    keeps yesterday's verdict and its value is in the baseline. At the next
    look the broker answers: PPP trades again. By the rule only a position
    the broker reports as NOT tradable may explain a gap, so this look's
    own result stands (nothing added, flagged), exactly as if the broker
    had answered at the first look."""
    mc = make_mc(tmp_path)
    le = 50_000.0
    _seed(mc, cutloss_anchor_check={"date": "2026-12-29", "status": "explained",
                                    "frozen": {"PPP": 5_000.0}, "verified": ["PPP"]})
    b = Broker({"MOVER": {"qty": 900.0, "price": 99.0, "lastday": 100.0},
                "PPP": {"qty": 50.0, "price": 100.0, "lastday": 100.0, "marginable": False}},
               cash=0.0, last_equity=le)                      # PPP is NOT in `inactive`: it trades
    b.cash = le + 5_000.0 - 900.0 - b.book()                  # gap = PPP's value
    b.account_skew = 400.0
    b.lookup_fail_syms = {"PPP"}
    wire(monkeypatch, b)
    tick(mc)
    st = load_state(mc)
    assert st["cutloss_anchor_check"]["status"] == "lookup_failed"
    assert st["daily_portfolio_start"] == pytest.approx(le + 5_000.0)
    b.lookup_fail_syms = set()
    tick(mc)
    st = load_state(mc)
    chk = st["cutloss_anchor_check"]
    assert chk["cleared"] == ["PPP"] and chk["frozen"] == {} and chk["added"] == 0.0
    assert st["daily_portfolio_start"] == pytest.approx(le)
    assert risk_mod.frozen_symbols_today(st, TODAY) == set()


# ═══════════ 6. third review round (2026-12-30): a look across a trade ═══
#
# The round-2 rule "stop looking once the account has traded" also closed a
# check that had verified NOTHING yet, because the broker could not be
# asked at the first tick. On the first session of a new frozen name (TECH
# today: no earlier record knows it) that left the uncorrected last_equity
# for the whole day. One look is now taken across the trade, measured
# against the gap the first look saw BEFORE the trade.

def _outside_trade(mc, b, fraction, exclude=("TECH",)):
    """What the 09:35 gate pass does: sells `fraction` of every tradable
    name at the current price and rescales the day anchor."""
    for sym, q in b.pos.items():
        if sym in exclude or q["qty"] <= 0:
            continue
        dq = q["qty"] * fraction
        q["qty"] -= dq
        b.cash += dq * q["price"]
    risk_mod.rescale_daily_book_anchor(mc, 1.0 - fraction, b.book(), logger)


def _first_look_cannot_ask(tmp_path, monkeypatch, broker):
    """First session on the new code: the frozen name is not known from an
    earlier record and the asset endpoint does not answer at tick 1."""
    mc = make_mc(tmp_path)
    wire(monkeypatch, broker)
    broker.lookup_fails = True
    tick(mc)
    st = load_state(mc)
    chk = st["cutloss_anchor_check"]
    assert chk["status"] == "lookup_failed" and chk["added"] == 0.0 and chk["frozen"] == {}
    assert st["daily_portfolio_start"] == pytest.approx(broker.last_equity)
    return mc


def test_outage_at_the_open_then_the_gate_pass_still_finds_the_frozen_name(tmp_path, monkeypatch,
                                                                         caplog):
    """09:30: the asset endpoint is down. 09:35: the gate pass trims the
    book by 5% (the account's holdings change). 09:36: Alpaca answers. The
    baseline is corrected — exactly, although the sells' realized loss has
    since moved the broker's two books $60 closer — and a true -10% day
    reaches Tier 1."""
    b = december_broker(move_pct=-0.01)
    mc = _first_look_cannot_ask(tmp_path, monkeypatch, b)
    book_at_open = load_state(mc)["daily_book_start"]
    _outside_trade(mc, b, 0.05)
    b.lookup_fails = False
    caplog.set_level(logging.INFO)
    tick(mc)
    st = load_state(mc)
    chk = st["cutloss_anchor_check"]
    assert chk["status"] == "explained" and chk["attempts"] == 2 and not chk.get("closed")
    assert chk["frozen"] == {"TECH": pytest.approx(TECH_MV, abs=0.01)}
    assert chk["gap"] == pytest.approx(TECH_MV, abs=0.01)            # the gap seen BEFORE the trade
    assert chk["residual"] == pytest.approx(0.0, abs=0.01)
    assert st["daily_portfolio_start"] == pytest.approx(TRUE_PREV_CLOSE, abs=0.01)
    assert risk_mod.frozen_symbols_today(st, TODAY) == {"TECH"}
    # the day book: the rescaled morning anchor, less TECH (once)
    assert st["daily_book_start"] == pytest.approx(0.95 * book_at_open - TECH_MV, abs=0.01)
    assert st["daily_book_start"] == pytest.approx(b.book(exclude={"TECH"}), rel=0.005)
    assert any("BASELINE CORRECTED" in r.getMessage() for r in caplog.records)
    # a true -10% day now reaches Tier 1
    b.move((0.90 * TRUE_PREV_CLOSE - b.equity()) / b.book(exclude={"TECH"}), exclude={"TECH"})
    n = len(b.attempts)
    tick(mc)
    st = load_state(mc)
    assert st["cutloss_tier_session"]["level"] == 1 and len(b.placed) == 3
    assert "TECH" not in b.attempts[n:]
    # nothing looks again: the check is settled
    asked = len(b.lookups)
    for _ in range(4):
        tick(mc)
    assert len(b.lookups) == asked and len(b.placed) == 3


def test_crash_open_with_the_asset_endpoint_down_is_corrected_once_tier1_has_filled(tmp_path,
                                                                                  monkeypatch):
    """The asset endpoint is down at 09:30 on a true -20.5% open. Measured
    from the uncorrected last_equity that reads -8.6%: Tier 1. Its sells
    realize a $5,500 loss, so the broker's two books now differ by $3,300,
    nowhere near TECH's $8,774 — judged on today's books the frozen name
    would never be found again. Judged on the gap of the first look it is:
    the baseline is exact and the session trips Tier 3."""
    b, true_close = _primary_like(move_pct=-0.126)
    assert (b.equity() / b.last_equity - 1) * 100 == pytest.approx(-8.58, abs=0.05)
    assert (b.equity() / true_close - 1) * 100 < -20.0
    mc = _first_look_cannot_ask(tmp_path, monkeypatch, b)
    st = load_state(mc)
    assert st["cutloss_tier_session"]["level"] == 1 and len(b.placed) == 21
    tech_attempts = b.attempts.count("TECH")          # not known yet: Tier 1 tried it once
    b.fill(1.0)
    b.lookup_fails = False
    # today's two books, for the record: polluted far beyond the 25% band
    gap_now = ((b.equity() - b.last_equity)
               - sum(q["qty"] * (q["price"] - q["lastday"]) for q in b.pos.values()))
    assert gap_now < 0.75 * TECH_MV - 1_000.0
    tick(mc)
    st = load_state(mc)
    chk = st["cutloss_anchor_check"]
    assert chk["status"] == "explained" and list(chk["frozen"]) == ["TECH"]
    assert st["daily_portfolio_start"] == pytest.approx(true_close, abs=0.01)
    assert st["portfolio_stop_tripped_date"] == TODAY           # Tier 3, on the true day
    assert b.attempts.count("TECH") == tech_attempts            # and TECH is left alone
    assert b.book(exclude={"TECH"}) == pytest.approx(0.0, abs=0.01)


def test_a_look_across_a_trade_that_still_cannot_ask_closes_the_check(tmp_path, monkeypatch,
                                                                      caplog):
    """The endpoint is still down after the trade: nothing is verified,
    the check is closed and flagged, and nothing looks again."""
    b = december_broker(move_pct=-0.01)
    mc = _first_look_cannot_ask(tmp_path, monkeypatch, b)
    _outside_trade(mc, b, 0.05)
    caplog.set_level(logging.INFO)
    tick(mc)
    asked = len(b.lookups)
    b.lookup_fails = False
    for _ in range(5):
        tick(mc)
    st = load_state(mc)
    chk = st["cutloss_anchor_check"]
    assert chk["closed"] == "holdings_changed" and chk["status"] == "unexplained"
    assert chk["attempts"] == 2 and chk["added"] == 0.0 and chk["frozen"] == {}
    assert chk["residual"] == pytest.approx(TECH_MV, abs=0.01)
    assert st["daily_portfolio_start"] == pytest.approx(b.last_equity)
    assert len(b.lookups) == asked                              # the last look of the session
    closed = [r for r in caplog.records if "baseline check closed" in r.getMessage()]
    assert len(closed) == 1 and closed[0].levelno == logging.ERROR


def test_a_look_across_a_trade_never_adds_a_name_the_broker_says_trades(tmp_path, monkeypatch):
    """After the trade the broker answers: the name trades. Nothing is
    added on the strength of the gap alone; the check is closed, flagged."""
    b = december_broker(move_pct=-0.01)
    mc = _first_look_cannot_ask(tmp_path, monkeypatch, b)
    _outside_trade(mc, b, 0.05)
    b.lookup_fails = False
    b.inactive = set()
    tick(mc)
    st = load_state(mc)
    chk = st["cutloss_anchor_check"]
    assert chk["cleared"] == ["TECH"] and chk["frozen"] == {} and chk["added"] == 0.0
    assert chk["closed"] == "holdings_changed" and chk["status"] == "unexplained"
    assert st["daily_portfolio_start"] == pytest.approx(b.last_equity)
    assert risk_mod.frozen_symbols_today(st, TODAY) == set()


def test_a_look_across_a_trade_keeps_a_stuck_name_it_cannot_fit(tmp_path, monkeypatch):
    """The first look read the account $3,000 ahead of the positions, so
    its gap is $3,000 more than TECH is worth — outside the 25% band.
    After the trade the broker confirms TECH does not trade: nothing is
    added (flagged), but the name is out of the tier book and sell loops."""
    b = december_broker(move_pct=-0.01)
    b.account_skew = 3_000.0
    mc = _first_look_cannot_ask(tmp_path, monkeypatch, b)
    book_at_open = load_state(mc)["daily_book_start"]
    b.account_skew = 0.0
    _outside_trade(mc, b, 0.05)
    b.lookup_fails = False
    tick(mc)
    st = load_state(mc)
    chk = st["cutloss_anchor_check"]
    assert chk["added"] == 0.0 and list(chk["frozen"]) == ["TECH"]
    assert chk["closed"] == "holdings_changed" and chk["status"] == "unexplained"
    assert chk["residual"] == pytest.approx(TECH_MV + 3_000.0, abs=0.01)   # the whole gap
    assert st["daily_portfolio_start"] == pytest.approx(b.last_equity)
    assert risk_mod.frozen_symbols_today(st, TODAY) == {"TECH"}
    assert st["daily_book_start"] == pytest.approx(0.95 * book_at_open - TECH_MV, abs=0.01)


def test_a_partly_verified_look_across_a_trade_is_the_last_one(tmp_path, monkeypatch):
    """Two frozen names. After the trade one is verified and one lookup
    fails: the verified one is in the baseline, the check is closed (the
    next look could only compare today's polluted books) and the rest is
    flagged."""
    b = two_frozen_broker()
    mc = _first_look_cannot_ask(tmp_path, monkeypatch, b)
    _outside_trade(mc, b, 0.05, exclude=("F1", "F2"))
    b.lookup_fails = False
    b.lookup_fail_syms = {"F2"}
    tick(mc)
    asked = len(b.lookups)
    b.lookup_fail_syms = set()
    for _ in range(4):
        tick(mc)
    st = load_state(mc)
    chk = st["cutloss_anchor_check"]
    assert chk["frozen"] == {"F1": 8_000.0} and chk["added"] == 8_000.0
    assert chk["closed"] == "holdings_changed" and chk["status"] == "unexplained"
    assert chk["residual"] == pytest.approx(1_500.0, abs=0.01) and chk["attempts"] == 2
    assert st["daily_portfolio_start"] == pytest.approx(58_000.0)
    assert len(b.lookups) == asked


def test_no_look_across_a_trade_once_the_broker_has_rolled_last_equity(tmp_path, monkeypatch):
    """The first look's gap belongs to the last_equity it was measured
    against. If the broker reports a different one after the trade, that
    gap means nothing: the check is closed as it stands, without a look."""
    b = december_broker(move_pct=-0.01)
    mc = _first_look_cannot_ask(tmp_path, monkeypatch, b)
    first_le = b.last_equity
    _outside_trade(mc, b, 0.05)
    b.lookup_fails = False
    b.last_equity = first_le + 250.0
    asked = len(b.lookups)
    tick(mc)
    st = load_state(mc)
    chk = st["cutloss_anchor_check"]
    assert len(b.lookups) == asked
    assert chk["closed"] == "holdings_changed" and chk["attempts"] == 1 and chk["added"] == 0.0
    assert st["daily_portfolio_start"] == pytest.approx(first_le)


def test_resolve_session_anchor_measures_against_the_gap_it_is_handed(tmp_path):
    """`first_gap` replaces the gap of today's two reads and nothing else:
    the cap, the 25% band and the broker's verdict all still apply."""
    mc = make_mc(tmp_path)
    b = december_broker(move_pct=-0.01)
    acct = {"equity": str(b.equity() - 5_000.0), "last_equity": str(b.last_equity)}   # polluted
    rows = b.positions_payload()
    plain = risk_mod._resolve_session_anchor(mc, acct, rows, {}, logger, lookup=b.lookup)
    assert plain["added"] == 0.0 and plain["status"] == "unexplained"
    out = risk_mod._resolve_session_anchor(mc, acct, rows, {}, logger, lookup=b.lookup,
                                           first_gap=TECH_MV)
    assert out["status"] == "explained" and out["gap"] == pytest.approx(TECH_MV, abs=0.01)
    assert out["anchor"] == pytest.approx(b.last_equity + TECH_MV, abs=0.01)
    short = risk_mod._resolve_session_anchor(mc, acct, rows, {}, logger, lookup=b.lookup,
                                             first_gap=TECH_MV - 1_000.0)
    assert short["added"] == pytest.approx(TECH_MV - 1_000.0 + short["tolerance"], abs=0.01)
    far = risk_mod._resolve_session_anchor(mc, acct, rows, {}, logger, lookup=b.lookup,
                                           first_gap=TECH_MV + 3_000.0)
    assert far["added"] == 0.0 and far["status"] == "unexplained"
    b.inactive = set()
    trades = risk_mod._resolve_session_anchor(mc, acct, rows, {}, logger, lookup=b.lookup,
                                              first_gap=TECH_MV)
    assert trades["added"] == 0.0 and trades["cleared"] == ["TECH"]
    for junk in (None, "x", float("nan"), [1], {}):
        same = risk_mod._resolve_session_anchor(mc, acct, rows, {}, logger, lookup=b.lookup,
                                                first_gap=junk)
        assert same["gap"] == plain["gap"]


# ── round 4: a look across a trade only takes a correction that matters ──

def _small_name_broker(counted: bool) -> Broker:
    """AAA/BBB/CCC plus DEAD: $900 (1.5% of equity), not tradable at the
    broker. `counted`: last_equity INCLUDES it (the two books agree, true
    previous close $58,500) — otherwise the broker leaves it out, as it did
    for TECH (last_equity $57,600, true previous close $58,500)."""
    return Broker(
        positions={
            "AAA": {"qty": 600.0, "price": 100.0, "lastday": 100.0},
            "BBB": {"qty": 400.0, "price": 100.0, "lastday": 100.0},
            "CCC": {"qty": 200.0, "price": 100.0, "lastday": 100.0},
            "DEAD": {"qty": 90.0, "price": 10.0, "lastday": 10.0, "marginable": False},
        },
        cash=-62_400.0,                                   # equity 58,500
        last_equity=58_500.0 if counted else 57_600.0,
        inactive={"DEAD"})


def test_a_look_across_a_trade_does_not_take_a_small_correction(tmp_path, monkeypatch):
    """The reviewer's reproduction (round 4). DEAD is not tradable but the
    broker DOES count it in last_equity: the true baseline is last_equity.
    At 09:30 the account read is $700 ahead of the positions read and the
    asset endpoint is down; the gate pass trades; at 09:36 the broker says
    DEAD does not trade. The $700 measured at 09:30 looked like DEAD's
    $900: the baseline went to $59,400 (+1.5%) and a true -6.8% day fired
    Tier 1. A look across a trade is never confirmed by a second one, so
    it only takes corrections of 2% of last_equity or more."""
    b = _small_name_broker(counted=True)
    b.account_skew = 700.0
    mc = _first_look_cannot_ask(tmp_path, monkeypatch, b)
    assert load_state(mc)["cutloss_anchor_check"]["gap"] == pytest.approx(700.0)
    b.account_skew = 0.0
    _outside_trade(mc, b, 0.05, exclude=("DEAD",))
    b.lookup_fails = False
    tick(mc)
    st = load_state(mc)
    chk = st["cutloss_anchor_check"]
    assert chk["frozen"] == {"DEAD": 900.0} and chk["added"] == 0.0     # stuck: out of the sell loops
    assert chk["closed"] == "holdings_changed" and chk["status"] == "unexplained"
    assert st["daily_portfolio_start"] == pytest.approx(58_500.0)       # the true previous close
    # a true -6.8% day: no tier (it read -8.2% from the raised baseline)
    b.move((0.932 * 58_500.0 - b.equity()) / b.book(exclude={"DEAD"}), exclude={"DEAD"})
    for _ in range(3):
        tick(mc)
    st = load_state(mc)
    assert b.placed == [] and b.attempts == []
    assert not (st.get("cutloss_tier_session") or {}).get("level")


def test_a_small_omitted_name_found_across_a_trade_waits_for_the_next_session(tmp_path,
                                                                             monkeypatch):
    """The other side of that rule: DEAD really is left out of last_equity
    and is found only across a trade. The baseline stays $900 (1.6%) low
    for this session — late, never early, and flagged — and is corrected
    at the next session's first look, when the name is known."""
    b = _small_name_broker(counted=False)
    mc = _first_look_cannot_ask(tmp_path, monkeypatch, b)
    _outside_trade(mc, b, 0.05, exclude=("DEAD",))
    b.lookup_fails = False
    tick(mc)
    st = load_state(mc)
    chk = st["cutloss_anchor_check"]
    assert chk["frozen"] == {"DEAD": 900.0} and chk["added"] == 0.0
    assert chk["closed"] == "holdings_changed" and chk["status"] == "unexplained"
    assert chk["residual"] == pytest.approx(900.0)
    assert st["daily_portfolio_start"] == pytest.approx(57_600.0)
    assert risk_mod.frozen_symbols_today(st, TODAY) == {"DEAD"}
    dashboard = _dash(monkeypatch, tmp_path, mc)
    problems, notes = _ready(dashboard)
    assert problems == [] and any("UNVERIFIED" in n for n in notes)     # 1.6% < the 2% alarm
    # next session: the previous close moves, DEAD is still left out of it
    Clock.current = datetime(2026, 12, 31, 14, 30, 5, tzinfo=timezone.utc)
    for q in b.pos.values():
        q["lastday"] = q["price"]
    b.last_equity = b.equity() - 900.0
    b.lookup_fails = True                    # even with the endpoint down: the name is known
    tick(mc)
    st = load_state(mc)
    chk = st["cutloss_anchor_check"]
    assert chk["status"] == "explained" and chk["added"] == pytest.approx(900.0)
    assert st["daily_portfolio_start"] == pytest.approx(b.equity())


def test_an_ordinary_first_look_still_takes_a_small_correction(tmp_path, monkeypatch):
    """The floor belongs to the look across a trade only: a first look
    that can ask the broker is re-measured like any other and adds DEAD."""
    b = _small_name_broker(counted=False)
    mc = make_mc(tmp_path)
    wire(monkeypatch, b)
    tick(mc)
    st = load_state(mc)
    chk = st["cutloss_anchor_check"]
    assert chk["status"] == "explained" and chk["added"] == pytest.approx(900.0)
    assert st["daily_portfolio_start"] == pytest.approx(58_500.0)


def test_the_floor_of_a_look_across_a_trade_is_four_tolerances(tmp_path):
    mc = make_mc(tmp_path)
    le = 57_600.0                                         # tolerance $288, floor $1,152

    def look(dead_value, first_gap, prior=None, hold_dead=True):
        b = _small_name_broker(counted=False)
        b.pos["DEAD"]["qty"] = dead_value / 10.0 if hold_dead else 0.0
        acct = {"equity": str(b.equity() - 4_000.0), "last_equity": str(le)}   # today's books: useless
        return risk_mod._resolve_session_anchor(mc, acct, b.positions_payload(), prior or {},
                                                logger, lookup=b.lookup, first_gap=first_gap)

    at = look(1_152.0, 1_152.0)
    assert at["status"] == "explained" and at["added"] == pytest.approx(1_152.0)
    assert at["anchor"] == pytest.approx(le + 1_152.0)
    below = look(1_151.0, 1_151.0)
    assert below["added"] == 0.0 and below["status"] == "unexplained"
    assert below["frozen"] == {"DEAD": 1_151.0} and below["anchor"] == pytest.approx(le)
    assert below["residual"] == pytest.approx(1_151.0)
    # a position frozen yesterday that is gone today (booked): the same floor
    gone_small = look(0.0, 900.0, prior={"OLD": 900.0}, hold_dead=False)
    assert gone_small["added"] == 0.0 and gone_small["status"] == "unexplained"
    gone_big = look(0.0, 2_000.0, prior={"OLD": 2_000.0}, hold_dead=False)
    assert gone_big["status"] == "explained_booked" and gone_big["added"] == pytest.approx(2_000.0)
    # ... and without `first_gap` (an ordinary look) there is no floor
    b = _small_name_broker(counted=False)
    b.pos["DEAD"]["qty"] = 0.0
    acct = {"equity": str(b.equity() + 900.0), "last_equity": str(b.equity())}
    plain = risk_mod._resolve_session_anchor(mc, acct, b.positions_payload(), {"OLD": 900.0},
                                             logger, lookup=b.lookup)
    assert plain["status"] == "explained_booked" and plain["added"] == pytest.approx(900.0)


def test_num_reads_an_integer_too_large_for_a_float_as_missing():
    assert risk_mod._num(10 ** 400) is None and risk_mod._num(-(10 ** 400)) is None
    assert risk_mod._clean_anchor_record({"frozen": {"TECH": 10 ** 400}})["frozen"] == {"TECH": 0.0}


# ── a damaged stored record must never cost the slot its stops ──

_GARBAGE = [None, "x", 5, 5.5, float("nan"), [], {}, "TECH", ["TECH"], {"TECH": 1}, True,
            10 ** 400]            # valid JSON, too large for a float (round 4)


@pytest.mark.parametrize("key", ["verified", "cleared", "book_out", "frozen", "attempts",
                                 "holdings", "added", "last_equity", "gap", "closed", "status",
                                 "prior_frozen", "anchor", "residual", "frozen_value", "tolerance",
                                 "booked"])
def test_a_damaged_record_of_today_never_aborts_the_tick(tmp_path, monkeypatch, key):
    """The scanner writes this record itself; a field of another type means
    a damaged state file. It used to raise inside the tick (book_out,
    attempts, prior_frozen), every tick: no stop at all for the slot."""
    for i, junk in enumerate(_GARBAGE):
        sub = tmp_path / f"{key}_{i}"
        sub.mkdir()
        mc = make_mc(sub)
        b = december_broker(move_pct=-0.01)
        wire(monkeypatch, b)
        rec = {"date": TODAY, "status": "lookup_failed", "anchor": 58_500.0, "last_equity": 58_500.0,
               "gap": round(TECH_MV, 2), "tolerance": 292.5, "frozen": {}, "frozen_value": 0.0,
               "added": 0.0, "residual": round(TECH_MV, 2), "cleared": [], "attempts": 1,
               "prior_frozen": {}, "verified": [], "holdings": None, "book_out": [], "closed": None}
        rec[key] = junk
        _seed(mc, cutloss_anchor_check=rec, daily_portfolio_start_date=TODAY,
              daily_portfolio_start=58_500.0, daily_book_start_date=TODAY,
              daily_book_start=127_574.09)
        for _ in range(3):
            tick(mc)                                   # must not raise
        st = load_state(mc)
        assert st["cutloss_last_tick_ts"]
        # Values that are well-formed and MEAN something are honoured:
        # "TECH was confirmed tradable today", "five looks are used up".
        meant = ((key == "cleared" and junk == ["TECH"])
                 or (key == "attempts" and junk in (5, 5.5, 10 ** 400)))
        if not meant and key in ("verified", "cleared", "book_out", "frozen", "attempts",
                                 "holdings", "prior_frozen", "booked", "residual",
                                 "frozen_value", "tolerance", "anchor"):
            # none of these decides whether the look is retried: it is, and it corrects
            assert st["daily_portfolio_start"] == pytest.approx(TRUE_PREV_CLOSE, abs=0.01), (key, junk)
            if not (key == "book_out" and junk == ["TECH"]):      # "already out of the day book"
                assert st["daily_book_start"] == pytest.approx(127_574.09 - TECH_MV, abs=0.01), (key, junk)


@pytest.mark.parametrize("key", ["frozen", "prior_frozen", "status", "verified", "cleared",
                                 "book_out", "attempts"])
def test_a_damaged_record_of_yesterday_never_aborts_the_first_tick(tmp_path, monkeypatch, key):
    for i, junk in enumerate(_GARBAGE):
        sub = tmp_path / f"{key}_{i}"
        sub.mkdir()
        mc = make_mc(sub)
        b = december_broker(move_pct=-0.01)
        wire(monkeypatch, b)
        rec = {"date": "2026-12-29", "status": "explained", "anchor": 67_274.09,
               "last_equity": 58_500.0, "gap": round(TECH_MV, 2), "tolerance": 292.5,
               "frozen": {"TECH": round(TECH_MV, 2)}, "frozen_value": round(TECH_MV, 2),
               "added": round(TECH_MV, 2), "residual": 0.0, "cleared": [], "attempts": 1,
               "prior_frozen": {}}
        rec[key] = junk
        _seed(mc, cutloss_anchor_check=rec)
        tick(mc)                                       # must not raise
        st = load_state(mc)
        assert st["cutloss_anchor_check"]["status"] == "explained", (key, junk)
        assert st["daily_portfolio_start"] == pytest.approx(TRUE_PREV_CLOSE, abs=0.01), (key, junk)


def test_clean_anchor_record_keeps_names_and_drops_wrong_types():
    clean = risk_mod._clean_anchor_record
    for junk in (None, "garbage", 5, ["a"], float("nan")):
        out = clean(junk)
        assert out["frozen"] == {} and out["prior_frozen"] == {} and out["cleared"] == []
        assert out["verified"] == [] and out["book_out"] is None and out["attempts"] == 1
        assert out["holdings"] is None and out.get("date") is None
    rec = {"date": TODAY, "status": "lookup_failed", "frozen": {"TECH": "8,774"}, "attempts": "3",
           "prior_frozen": {"OLD": float("nan"), "DEAD": 900}, "cleared": ["A", 5, None],
           "verified": ("TECH",), "book_out": ["TECH", 7], "holdings": "abc", "gap": 12.5}
    out = clean(rec)
    assert out["frozen"] == {"TECH": 0.0}                 # the name is kept, the value is not
    assert out["prior_frozen"] == {"OLD": 0.0, "DEAD": 900.0}
    assert out["cleared"] == ["A"] and out["verified"] == ["TECH"] and out["book_out"] == ["TECH"]
    assert out["attempts"] == 3 and out["holdings"] == "abc" and out["gap"] == 12.5
    assert rec["frozen"] == {"TECH": "8,774"}             # the stored record is not touched
    assert clean({"attempts": -4})["attempts"] == 1 and clean({"attempts": [3]})["attempts"] == 1
    assert clean({"book_out": 5})["book_out"] is None and clean({"book_out": []})["book_out"] == []


def test_a_name_known_from_yesterday_survives_an_unreadable_value(tmp_path, monkeypatch):
    """Yesterday's record names TECH but its value is unreadable, and the
    asset endpoint is down this morning. The NAME is what matters: it is
    still taken as stuck, and the baseline is corrected."""
    mc = make_mc(tmp_path)
    _seed(mc, cutloss_anchor_check={"date": "2026-12-29", "status": "explained",
                                    "frozen": {"TECH": "n/a"}})
    b = december_broker(move_pct=-0.01)
    b.lookup_fails = True
    wire(monkeypatch, b)
    tick(mc)
    st = load_state(mc)
    assert st["daily_portfolio_start"] == pytest.approx(TRUE_PREV_CLOSE, abs=0.01)
    assert risk_mod.frozen_symbols_today(st, TODAY) == {"TECH"}

