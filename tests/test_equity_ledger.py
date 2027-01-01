"""Tests for the corrected performance series (core/equity_ledger.py).

Alpaca's DAILY equity history leaves out a position whose asset went
inactive, while the live equity counts it. TECH has been missing from
every daily close since 2026-12-03, so every return, drawdown and protocol
criterion read 13-21% too low and two kill bars (XK1, PK1) read as
breached that were not.

Each close is measured against the broker's own closing intraday mark
(15-minute history, 16:00 New York): what the daily close leaves out is
the difference.

1. REAL DATA. The three accounts' daily and intraday histories as
   captured on 2026-12-30: the measurement finds the same eighteen closes
   and the same amounts as the reviewed file; the scored figures move from
   the breached to the true values.
2. THE RULES (pure): what one close leaves out — only positions known
   not to trade are ever put back, at their own value; when a stored
   measurement stands, gains a name, or is taken again; how the reviewed
   file overrides.
3. WHAT WENT WRONG IN REVIEW, as scenarios: the first evening of a freeze,
   a merger booked during the day or overnight, two frozen names, a bot
   that was down, a broker that restates a close by cents, a bad intraday
   mark, cash that leaves the account after 16:00.
4. WIRING: one intraday read per set of unmeasured sessions, the ledger
   file, the cross-check against the stop-loss scanner, never raising.
5. DASHBOARD: every performance view reads the corrected closes, carries
   the broker's raw figures alongside, and says what it could not measure.

Run:  /opt/anaconda3/bin/python3 -m pytest tests/test_equity_ledger.py -v
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import sys
import tempfile
import time
import types
from datetime import datetime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

os.environ.setdefault("DATA_DIR", os.environ.get("DATA_DIR") or tempfile.mkdtemp(prefix="combo_test_data_"))
_REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_REPO))

import pytest

import core.equity_ledger as el
from core.equity_ledger import (INTRADAY_PATH, apply_corrections, clean_tol,
                                closing_marks, correct_profit_loss,
                                correct_series, decide, describe,
                                load_file_entries, load_ledger, measure,
                                problems, save_ledger, scanner_view,
                                session_date, summarize, validate_file)
from core.protocol import load_protocol_for, score_protocol
from core.tracking import compute_tracking, trim_equity_padding

logger = logging.getLogger("test_equity_ledger")
ET = ZoneInfo("America/New_York")
FIXTURE = json.loads((_REPO / "tests" / "fixtures" / "equity_history_20261230.json").read_text())
SLOTS = ("combo_v2", "combo_v2_exp", "combo_v2_process")
REF = {"geo_monthly_return": 0.0368, "mean_monthly_return": 0.048, "sharpe": 1.06}
TECH = 8774.09


def ts(day: str, hour: int = 20, minute: int = 0) -> int:
    """Epoch seconds of `day` at hour:minute New York time. Alpaca stamps
    a daily close at 20:00 (17:00 on a half day) and its closing intraday
    mark at 16:00 (13:00)."""
    y, m, d = (int(x) for x in day.split("-"))
    return int(datetime(y, m, d, hour, minute, tzinfo=ET).timestamp())


def real(slot: str):
    s = FIXTURE["slots"][slot]
    ts_ms, raw = trim_equity_padding(s["timestamps"], s["equity"])
    return s, ts_ms, raw


def seen(day: str, names: dict, last_equity=None, consistent=False, verdict=True, held=None,
         added=None) -> dict:
    """The stop-loss scanner's record of the morning of `day`, as
    `scanner_view` hands it over: the positions it holds as not tradable,
    and — when `last_equity` says which close its check was about — its
    finding for that close (those positions left out of it; or, with
    `consistent`, nothing). `held` is the part of `names` still held that
    morning, when it is not all of them (the rest was booked overnight);
    `added` what its check added to the close, when that is not the value
    of all of them."""
    rec = {"date": day, "names": dict(names), "last_equity": last_equity,
           "consistent": consistent, "verdict": verdict,
           "added": (added if added is not None else
                     0.0 if (consistent or not verdict) else round(sum(names.values()), 2))}
    if held is not None:
        rec["held"] = dict(held)
    return rec


def real_ledger(slot: str, names=None):
    """The slot's real histories measured, with the scanner's record of
    the morning of 2026-12-30 (it names TECH for the 12-29 close)."""
    s, ts_ms, raw = real(slot)
    hint = {"TECH": s["tech_usd"]} if names is None else names
    led, changed = measure(ts_ms, raw, s["intraday"]["timestamp"],
                           s["intraday"]["equity"], {}, None,
                           seen("2026-12-30", hint, raw[-1]))
    assert changed
    return s, ts_ms, raw, led


@pytest.fixture(autouse=True)
def clean_module_state(tmp_path, monkeypatch):
    """Every test gets its own ledger directory and a fresh retry memory."""
    monkeypatch.setattr(el, "LEDGER_DIR", tmp_path / "equity_ledger")
    el._attempts.clear()
    el._memory.clear()
    yield
    el._attempts.clear()
    el._memory.clear()


# ═══════════════════ 1. the real accounts ═══════════════════════════════

@pytest.mark.parametrize("slot", SLOTS)
def test_reviewed_file_covers_exactly_the_eighteen_closes(slot):
    s, ts_ms, raw = real(slot)
    entries, err = load_file_entries(slot)
    assert err is None and len(entries) == 18
    by_day = {session_date(t): e for t, e in zip(ts_ms, raw)}
    days = [e["close"] for e in entries]
    assert days == sorted(days) and days[0] == "2026-12-03" and days[-1] == "2026-12-29"
    for e in entries:
        assert e["raw_equity"] == by_day[e["close"]]      # the number the history shows
        assert e["usd"] == s["tech_usd"] and e["symbols"] == {"TECH": s["tech_usd"]}
    assert days == [d for d in sorted(by_day) if "2026-12-03" <= d <= "2026-12-29"]


def test_reviewed_file_is_pinned_valid_and_in_the_image():
    manifest = json.loads((_REPO / "spec_manifest.json").read_text())
    sha = hashlib.sha256((_REPO / "equity_corrections.json").read_bytes()).hexdigest()
    assert manifest["files"]["equity_corrections.json"] == sha
    assert validate_file(known_slots=set(manifest["slots"])) == []
    assert "COPY equity_corrections.json ./" in [
        line.strip() for line in (_REPO / "Dockerfile").read_text().splitlines()]       # a live line, not a comment
    # the series the closing marks are read from: 15-minute marks of the regular session, as far
    # back as the broker serves them (the fixture's intraday histories were read with exactly this)
    assert INTRADAY_PATH == "v2/account/portfolio/history?period=30D&timeframe=15Min&extended_hours=false"
    assert el.MEASURE_WINDOW_DAYS == 28 and el.MATCH_TOL_USD == 0.02


@pytest.mark.parametrize("slot", SLOTS)
def test_closing_marks_measure_what_the_reviewed_file_states(slot):
    """The broker's own closing mark, session by session, against its own
    daily close: nothing on the two sessions before TECH froze, TECH's
    value on each of the eighteen after — the reviewed file, re-derived
    from data the file's author never used."""
    s, ts_ms, raw, led = real_ledger(slot)
    assert sorted(led)[0] == "2026-12-01" and sorted(led)[-1] == "2026-12-29" and len(led) == 20
    for day, e in led.items():
        diff = e["mark"] - e["daily"]
        if day < "2026-12-03":
            assert e["kind"] == "clean" and e["usd"] == 0.0 and abs(diff) < 33
        else:
            assert e["kind"] == "omitted" and e["symbols"] == {"TECH": s["tech_usd"]}
            assert e["usd"] == s["tech_usd"]              # the position's value, not the difference
            assert abs(diff - s["tech_usd"]) < 44         # mark and close: a few dollars apart
    # the half day (2026-12-24) is measured at its 13:00 mark
    marks = closing_marks(s["intraday"]["timestamp"], s["intraday"]["equity"])
    assert ("2026-12-24", "13:00") in marks and ("2026-12-24", "16:00") not in marks
    assert led["2026-12-24"]["mark"] == marks[("2026-12-24", "13:00")]
    # measurement and reviewed file agree close by close
    entries, _ = load_file_entries(slot)
    a, ia = apply_corrections(ts_ms, raw, entries, {})
    b, ib = apply_corrections(ts_ms, raw, [], led)
    c, ic = apply_corrections(ts_ms, raw, entries, led)
    assert a == b == c and ia["applied"] == ib["applied"] == ic["applied"] == 18
    assert ia["by_source"] == {"file": 18, "measured": 0}
    assert ib["by_source"] == {"file": 0, "measured": 18}
    assert ic["by_source"] == {"file": 18, "measured": 0}      # where the file speaks, it is used
    for info in (ia, ib, ic):
        assert not problems(info) and info["symbols"] == ["TECH"]
        assert info["first_session"] == "2026-12-03" and info["last_session"] == "2026-12-29"


@pytest.mark.parametrize("slot", SLOTS)
def test_a_difference_nobody_can_name_is_reported_never_added(slot):
    """No reviewed file, no scanner: the eighteen closes read 11-21% below
    their closing marks. Nothing known accounts for it, so nothing is
    added — and every one of them is reported with its size."""
    s, ts_ms, raw, led = real_ledger(slot, names={})
    assert sorted({e["kind"] for e in led.values()}) == ["clean", "unexplained"]
    eq, info = apply_corrections(ts_ms, raw, [], led)
    assert eq == raw and info["applied"] == 0
    assert len(info["unexplained"]) == 18 and all(u["material"] for u in info["unexplained"])
    assert all(abs(u["delta"] - s["tech_usd"]) < 44 for u in info["unexplained"])
    msg = problems(info)
    assert len(msg) == 1 and "18 close(s) read well below the broker's own closing mark" in msg[0]
    assert "NOT added" in msg[0] and "2026-12-03 (+" in msg[0]
    # the scanner names TECH for the 12-29 close: the name reaches every close of the spell
    named, changed = measure(ts_ms, raw, None, None, led, None,
                             seen("2026-12-30", {"TECH": s["tech_usd"]}, raw[-1]))
    assert changed and named == real_ledger(slot)[3]
    assert not problems(apply_corrections(ts_ms, raw, [], named)[1])


# Scored from the last close BEFORE each test's start date (window_points,
# 2027-01-01). The primary and the process slot started on a Monday and used
# to be scored from that day's own close: -23.48 / -12.12 and -20.72 / +0.59.
SCORED = {   # slot: (raw max DD, corrected max DD, raw cum, corrected cum)
    "combo_v2": (-43.24, -33.81, -23.38, -12.00),
    "combo_v2_exp": (-43.76, -33.59, -27.79, -15.88),
    "combo_v2_process": (-49.86, -35.93, -25.51, -5.49),
}


@pytest.mark.parametrize("slot", SLOTS)
def test_scored_figures_before_and_after(slot):
    s, ts_ms, raw, led = real_ledger(slot)
    eq, _info = apply_corrections(ts_ms, raw, [], led)
    a = compute_tracking(list(zip(ts_ms, raw)), REF, s["forward_test_start"])
    b = compute_tracking(list(zip(ts_ms, eq)), REF, s["forward_test_start"])
    dd_raw, dd_cor, cum_raw, cum_cor = SCORED[slot]
    assert a["max_drawdown_pct"] == pytest.approx(dd_raw, abs=0.01)
    assert b["max_drawdown_pct"] == pytest.approx(dd_cor, abs=0.01)
    assert a["cum_return_pct"] == pytest.approx(cum_raw, abs=0.01)
    assert b["cum_return_pct"] == pytest.approx(cum_cor, abs=0.01)
    assert a["n_days"] == b["n_days"] and a["equity_start"] == b["equity_start"]
    # expected series built here without the code under test
    want = [round(v + (s["tech_usd"] if "2026-12-03" <= session_date(t) else 0.0), 2)
            for t, v in zip(ts_ms, raw)]
    assert eq == want


@pytest.mark.parametrize("slot,kill_id,raw_status", [
    ("combo_v2", "K1", "PASS"),              # -43.2% vs the -45% bar: not breached either way
    ("combo_v2_exp", "XK1", "KILL"),         # -43.8% vs -40%: breached only on the raw series
    ("combo_v2_process", "PK1", "KILL"),     # -49.9% vs -45%: breached only on the raw series
])
def test_kill_bars_read_breached_only_on_the_brokers_raw_series(slot, kill_id, raw_status):
    s, ts_ms, raw, led = real_ledger(slot)
    eq, _info = apply_corrections(ts_ms, raw, [], led)
    proto = load_protocol_for(slot)
    state = {"forward_test_start": s["forward_test_start"],
             "protocol_sha256": proto["_sha256"]}

    def status(series):
        tr = compute_tracking(list(zip(ts_ms, series)), REF, s["forward_test_start"])
        score = score_protocol(tr, None, [], state, proto)
        row = next(c for c in score["criteria"] if c["id"] == kill_id)
        return row["status"], score["overall"], score["binding"]

    assert status(raw)[0] == raw_status
    st, overall, binding = status(eq)
    assert st == "PASS" and overall != "KILL" and binding == "intact"


# ═══════════════════ 2. the rules ═══════════════════════════════════════

def test_session_date_reads_seconds_milliseconds_half_days_and_summer():
    assert session_date(ts("2026-12-29")) == "2026-12-29"
    assert session_date(ts("2026-12-29") * 1000) == "2026-12-29"
    assert session_date(ts("2026-12-24", 17)) == "2026-12-24"       # half day
    assert session_date(ts("2026-07-20")) == "2026-07-20"           # EDT: 00:00 UTC next day
    # the UTC date of the same stamp is the NEXT day — why the session is read in New York time
    assert datetime.fromtimestamp(ts("2026-12-29"), timezone.utc).strftime("%Y-%m-%d") == "2026-12-30"
    for bad in (None, "x", float("nan"), -5, 0, [], {}, True):
        assert session_date(bad) is None


def test_clean_band_is_a_hundred_dollars_or_a_quarter_percent():
    assert clean_tol(20_000.0) == 100.0 and clean_tol(40_000.0) == 100.0
    assert clean_tol(60_000.0) == 150.0 and clean_tol(90_000.0) == 225.0
    for delta, kind in ((0.0, "clean"), (150.0, "clean"), (-150.0, "clean"),
                        (150.01, "unexplained"), (-150.01, "unexplained")):
        assert decide(60_000.0, 60_000.0 + delta)["kind"] == kind, delta


def test_decide_puts_back_known_positions_at_their_own_value():
    known = {"TECH": 8774.09}
    d = decide(59_056.12, 67_837.34, known)                  # the real 12-29 pair: 8,781.22 apart
    assert d == {"kind": "omitted", "usd": 8774.09, "symbols": {"TECH": 8774.09}, "delta": 8781.22}
    # a position named for the close NEXT to this one: the difference must BE the position, within
    # the few dollars two readings of one close differ by ($150 here) — TECH, at its own value
    for off in (-150.0, -43.0, 0.0, 43.0, 150.0):
        d = decide(60_000.0, 60_000.0 + 8774.09 + off, known)
        assert (d["kind"], d["usd"]) == ("omitted", 8774.09), off
    # further off, either way, it does not account for it — nothing is put back (another position
    # of about that size, a bad mark, cash that left after 16:00, a spell that ended)
    for off in (-8_000.0, -1_000.0, -438.0, -150.5, 150.5, 300.0, 438.0, 2_026.73, 20_000.0):
        d = decide(60_000.0, 60_000.0 + 8774.09 + off, known)
        assert (d["kind"], d["usd"], d["symbols"]) == ("unexplained", 0.0, {}), off


def test_decide_gives_a_position_held_that_morning_five_percent():
    """Held as not tradable by the stop-loss scanner on the morning of the
    session: the difference is the position give or take 5% of it — a
    month-end interest charge or a late dividend sits inside."""
    held = {"TECH": 8774.09}
    for off in (-438.0, -150.0, 0.0, 150.0, 300.0, 438.0):
        d = decide(60_000.0, 60_000.0 + 8774.09 + off, None, None, held)
        assert (d["kind"], d["usd"], d["symbols"]) == ("omitted", 8774.09, held), off
    # the mark shows clearly LESS than the position: it is not what is missing — nothing is put back
    for off in (-8_000.0, -1_000.0, -439.5):
        d = decide(60_000.0, 60_000.0 + 8774.09 + off, None, None, held)
        assert (d["kind"], d["usd"], d["symbols"]) == ("unexplained", 0.0, {}), off
    # the mark shows MORE (a second position froze that day, a bad mark, cash that left after
    # 16:00): the held position stands, at its own value — the rest is for the caller to report
    for off in (439.5, 500.0, 2_026.73, 6_000.0, 20_000.0):
        d = decide(60_000.0, 60_000.0 + 8774.09 + off, None, None, held)
        assert (d["kind"], d["usd"], d["symbols"], d["delta"]) == ("omitted", 8774.09, held, 8774.09 + off), off
    # the wider band belongs to the held position alone: a name from the close next door
    # does not ride on it
    d = decide(60_000.0, 60_000.0 + 8774.09 + 600.0 + 300.0, {"NEXT": 600.0}, None, held)
    assert d["symbols"] == held and d["usd"] == 8774.09      # 9,374 would fit TECH's band, not NEXT's
    d = decide(60_000.0, 60_000.0 + 8774.09 + 600.0 + 100.0, {"NEXT": 600.0}, None, held)
    assert d["symbols"] == {"TECH": 8774.09, "NEXT": 600.0}  # both, when it IS both
    d = decide(60_000.0, 60_000.0 + 8774.09 + 300.0, {"NEXT": 600.0}, None, held)
    assert d["symbols"] == held                              # TECH alone is the nearer fit
    # the same name next door at another value: the one held this morning is the one put back
    d = decide(60_000.0, 60_000.0 + 8774.09, {"TECH": 9_000.0}, None, held)
    assert d["usd"] == 8774.09 and d["symbols"] == held
    # of two sets inside the band, the one closest to the difference
    two = {"TECH": 8774.09, "TINY": 300.0}
    assert decide(60_000.0, 60_000.0 + 8774.09 + 250.0, None, None, two)["symbols"] == two
    assert decide(60_000.0, 60_000.0 + 8774.09 + 100.0, None, None, two)["symbols"] == held
    # held with it: a $900 position the broker DOES count. The mark shows TECH and $300 more
    # (an interest charge): TECH alone — nearer than the pair, and inside its own 5%
    d = decide(60_000.0, 60_000.0 + 8774.09 + 300.0, None, None, {"TECH": 8774.09, "FOO": 900.0})
    assert (d["usd"], d["symbols"]) == (8774.09, held)
    # a position found for this close and one held that morning share the wide band
    d = decide(60_000.0, 60_000.0 + 13_774.09 + 400.0, None, {"OTHR": 5_000.0}, held)
    assert d["symbols"] == {"TECH": 8774.09, "OTHR": 5_000.0} and d["usd"] == 13_774.09


def test_decide_keeps_what_the_stop_loss_check_found_for_this_close():
    """The scanner's check compares the close with the positions; it does
    not look at the mark. What it found left out of THIS close stands when
    the mark shows at least that much — and only that much is put back."""
    found = {"TECH": 8774.09}
    for off in (-438.0, 0.0, 500.0, 2_026.73, 20_000.0):
        d = decide(60_000.0, 60_000.0 + 8774.09 + off, None, found)
        assert (d["kind"], d["usd"], d["symbols"]) == ("omitted", 8774.09, found), off
    # a mark that shows clearly LESS than the position contradicts the finding: nothing is put back
    for off in (-439.5, -2_026.73):
        d = decide(60_000.0, 60_000.0 + 8774.09 + off, {"TECH": 8774.09}, found)
        assert (d["kind"], d["usd"]) == ("unexplained", 0.0), off
    # found for this close, plus a second position held that morning: both, when the difference is both
    d = decide(60_000.0, 60_000.0 + 13_774.09, {"OTHR": 5_000.0}, found)
    assert d["symbols"] == {"TECH": 8774.09, "OTHR": 5_000.0} and d["usd"] == 13_774.09
    # the finding is all or nothing: two positions found, the mark shows room for one — an exact
    # fit for one of them is taken; otherwise neither
    two = {"TECH": 8774.09, "OTHR": 5_000.0}
    assert decide(60_000.0, 68_774.09, None, two)["symbols"] == {"TECH": 8774.09}
    assert decide(60_000.0, 67_000.0, None, two)["kind"] == "unexplained"


def test_decide_does_not_trade_a_found_position_for_a_neighbour_that_fits_better():
    """Found for this close: MRG1 ($6,385.81). The mark shows $7,965.94 —
    which happens to be about what MRG2 was worth, a position left out of
    the close before and paid out during this session (plus cash that left
    after 16:00). The finding stands; the neighbour is not put in its
    place."""
    found, next_door = {"MRG1": 6_385.81}, {"MRG2": 7_851.45}
    d = decide(69_000.0, 69_000.0 + 7_965.94, next_door, found)
    assert (d["kind"], d["usd"], d["symbols"]) == ("omitted", 6_385.81, found)
    assert decide(69_000.0, 69_000.0 + 7_965.94, next_door)["symbols"] == next_door     # without the finding
    # both, when the difference is both
    d = decide(69_000.0, 69_000.0 + 14_237.26, next_door, found)
    assert d["symbols"] == {"MRG1": 6_385.81, "MRG2": 7_851.45}
    # only when the mark contradicts the finding as a whole is a set without it considered
    d = decide(69_000.0, 69_000.0 + 5_000.0, {"OTHR": 5_000.0}, found)
    assert d["symbols"] == {"OTHR": 5_000.0}
    assert decide(69_000.0, 69_000.0 + 5_600.0, {"OTHR": 5_000.0}, found)["kind"] == "unexplained"


def test_the_checks_own_finding_is_not_taken_whole_when_the_mark_shows_part_of_it():
    """Review finding (round 2): the scanner's check, with its account read
    $700 ahead of its positions read, "explained" the gap with TECH and a
    $900 position the broker does count. The mark shows TECH alone: TECH
    alone is put back (the pair would fit inside 5% of its value)."""
    pair = {"TECH": 19_291.59, "FOO": 900.0}
    d = decide(71_785.64, 71_785.64 + 19_284.20, None, pair, None, keep=False)
    assert (d["usd"], d["symbols"]) == (19_291.59, {"TECH": 19_291.59})
    # both when the mark shows both; neither when it shows neither
    assert decide(71_785.64, 71_785.64 + 20_180.0, None, pair, None, keep=False)["symbols"] == pair
    assert decide(71_785.64, 71_785.64 + 9_000.0, None, pair, None, keep=False)["kind"] == "unexplained"
    # (an earlier reading's own names are kept as a set: that is what `keep` is for)
    assert decide(71_785.64, 71_785.64 + 19_284.20, None, pair)["symbols"] == pair
    # through the measurement: found {TECH, FOO}, put back TECH, and nothing to report
    t, e = series([91_000.0, 71_785.64], D[:2])
    it, ie = intraday({(D[0], "16:00"): 91_000.0, (D[1], "16:00"): 71_785.64 + 19_284.20})
    led, _ = measure(t, e, it, ie, {}, None, seen(D[2], pair, 71_785.64))
    assert led[D[1]]["symbols"] == {"TECH": 19_291.59} and led[D[1]]["checked"] == pair
    out, info = apply_corrections(t, e, [], led)
    assert out == [91_000.0, round(71_785.64 + 19_291.59, 2)] and not problems(info)


def test_decide_adds_nothing_without_a_known_position():
    # 13% of the close, 3%, 2%, 0.9%: whatever its size, a difference nobody can name is not added
    for delta in (8_774.09, 2_000.0, 1_400.0, 540.0):
        d = decide(60_000.0, 60_000.0 + delta)
        assert (d["kind"], d["usd"], d["symbols"], d["delta"]) == ("unexplained", 0.0, {}, delta)
    # a daily close ABOVE its closing mark is never "put back"
    d = decide(60_000.0, 51_000.0, {"TECH": 8774.09}, {"TECH": 8774.09}, {"TECH": 8774.09})
    assert (d["kind"], d["usd"]) == ("unexplained", 0.0)
    for junk in (None, "x", 7, [], {"TECH": "x", 5: 1.0, "": 3.0, "NEG": -1, "T": True}):
        assert decide(70_000.0, 78_774.09, junk, junk, junk)["kind"] == "unexplained"


def test_decide_picks_the_known_positions_closest_to_the_difference():
    known = {"TECH": 8774.09, "OTHR": 5000.0, "TINY": 300.0}
    pick = lambda delta: decide(70_000.0, 70_000.0 + delta, known)
    assert pick(8774.09)["symbols"] == {"TECH": 8774.09}
    assert pick(5000.0)["symbols"] == {"OTHR": 5000.0}
    assert pick(13_774.09)["symbols"] == {"TECH": 8774.09, "OTHR": 5000.0}
    assert pick(14_074.09)["symbols"] == known and pick(14_074.09)["usd"] == 14_074.09
    assert pick(300.0)["symbols"] == {"TINY": 300.0}          # small, but known: put back
    assert pick(9_000.0)["symbols"] == {"TECH": 8774.09, "TINY": 300.0}      # 9,074 is nearer than 8,774
    # no combination IS the difference: nothing is put back
    assert pick(11_000.0)["kind"] == "unexplained" and pick(4_000.0)["kind"] == "unexplained"


def bare(ledger: dict) -> dict:
    """The readings without what the stop-loss scanner said about them:
    its check's finding (`checked`, kept with the one close its check was
    about) and what it held as not tradable that morning (`held`)."""
    return {d: {k: v for k, v in e.items() if k not in ("checked", "held")} for d, e in ledger.items()}


def series(values, days, hours=None):
    hours = hours or [20] * len(days)
    return [ts(d, hh) for d, hh in zip(days, hours)], list(values)


def intraday(marks: dict):
    """{(day, "HH:MM"): equity} → an intraday payload's two arrays."""
    rows = sorted((ts(day, int(hm[:2]), int(hm[3:])), v) for (day, hm), v in marks.items())
    return [t for t, _ in rows], [v for _, v in rows]


D = ["2026-12-28", "2026-12-29", "2026-12-30", "2026-12-31"]
MRGR = {"MRGR": 10_000.0}


def test_measure_uses_only_a_sessions_closing_mark():
    t, e = series([100_000.0, 90_000.0, 91_000.0], D[:3])
    it, ie = intraday({(D[0], "16:00"): 100_010.0, (D[0], "15:45"): 55_555.0,
                       (D[1], "16:00"): 100_000.0, (D[1], "09:30"): 44_444.0,
                       (D[2], "15:45"): 101_000.0})                 # 12-30: no 16:00 mark (yet)
    led, changed = measure(t, e, it, ie, {}, None, seen(D[2], MRGR, 90_000.0))
    assert changed and sorted(led) == D[:2]
    assert led[D[0]] == {"daily": 100_000.0, "mark": 100_010.0, "kind": "clean", "usd": 0.0, "symbols": {}}
    assert led[D[1]] == {"daily": 90_000.0, "mark": 100_000.0, "kind": "omitted", "usd": 10_000.0,
                         "symbols": MRGR, "checked": MRGR}      # the check of the next morning was about it
    # a half day's close is its 13:00 mark; a 16:00 mark that day is not one
    t2, e2 = series([90_000.0], ["2026-12-24"], [17])
    scan = seen("2026-12-24", MRGR)
    it2, ie2 = intraday({("2026-12-24", "13:00"): 100_000.0})
    assert measure(t2, e2, it2, ie2, {}, None, scan)[0]["2026-12-24"]["usd"] == 10_000.0
    it3, ie3 = intraday({("2026-12-24", "16:00"): 100_000.0})
    assert measure(t2, e2, it3, ie3, {}, None, scan)[0] == {}
    # ... and a full day is never measured at 13:00
    assert measure(*series([90_000.0], [D[1]]), *intraday({(D[1], "13:00"): 100_000.0}),
                   {}, None, seen(D[1], MRGR))[0] == {}
    # nothing to read: nothing measured, nothing changed
    assert measure(t, e, None, None, {}) == ({}, False)
    assert measure(t, e, [], [], {}) == ({}, False)


def test_who_may_name_a_close():
    """The positions that may account for a close are the ones named for
    the session next to it and the ones the scanner's check found when it
    was about this close — never a name from another time."""
    days = ["2026-12-23", "2026-12-24", "2026-12-28", "2026-12-29", "2026-12-30"]
    t, e = series([90_000.0] * 5, days, [20, 17, 20, 20, 20])
    it, ie = intraday({(d, "13:00" if d == "2026-12-24" else "16:00"): 100_000.0 for d in days})
    full = {"daily": 90_000.0, "mark": 100_000.0, "kind": "omitted", "usd": 10_000.0, "symbols": MRGR}
    # nobody names anything: five differences, nothing added
    led, _ = measure(t, e, it, ie, {}, None, None)
    assert {x["kind"] for x in led.values()} == {"unexplained"}
    # the scanner's check of the morning of 12-29 found MRGR missing from the 12-28 close: it names
    # 12-28 (the close it was about) and 12-29 (held that day), and the closes next to a named
    # close take the name in turn — the whole spell, in both directions
    led2, changed = measure(t, e, None, None, led, None, seen("2026-12-29", MRGR, 90_000.0))
    assert changed and all(x == full for x in bare(led2).values())
    assert [d for d, x in led2.items() if "checked" in x] == ["2026-12-28"]     # the one it was about
    # ... the same from the position it held that morning alone (no finding about a close)
    assert bare(measure(t, e, None, None, led, None, seen("2026-12-29", MRGR))[0]) == bare(led2)
    # a name carried from the reviewed file's close next door
    f = [{"close": "2026-12-23", "raw_equity": 90_000.0, "usd": 10_000.0, "symbols": MRGR}]
    led3, _ = measure(t, e, None, None, led, f, None)
    assert all(x == full for x in led3.values()) and led3 == bare(led2)
    # a scanner record from another time, or about a close this history does not show, names nothing
    assert measure(t, e, None, None, led, None, seen("2026-11-02", MRGR)) == (led, False)
    assert measure(t, e, None, None, led, None, seen("2027-02-01", MRGR)) == (led, False)
    assert measure(t, e, None, None, led, None, seen("2026-12-31", MRGR, 12_345.0)) == (led, False)
    assert measure(t, e, None, None, led, None, seen("2026-12-31", MRGR, 90_001.0)) == (led, False)      # a dollar off
    assert measure(t, e, None, None, led, None, seen("2026-12-31", MRGR, 90_000.05)) == (led, False)     # five cents off
    assert measure(t, e, None, None, led, None, seen("2026-12-31", MRGR, 90_000.01))[1]                   # a cent: this close
    assert measure(t, e, None, None, led, None, seen("2026-12-31", MRGR, 90_000.0, verdict=False)) == (led, False)
    # its record also lists stuck positions the broker still counts: the finding is the set its
    # `added` stands for — MRGR alone
    led5, _ = measure(t, e, None, None, led, None,
                      seen("2026-12-29", {"MRGR": 10_000.0, "STUK": 3_000.0}, 90_000.0, added=10_000.0))
    assert led5["2026-12-28"]["symbols"] == MRGR and led5["2026-12-28"]["checked"] == MRGR
    assert not problems(apply_corrections(t, e, [], led5)[1])
    # ... and when its check found the close before complete, the positions it holds as not
    # tradable are counted by the broker: none of them is expected to be missing tonight (cash
    # that leaves after 16:00 is not "that position")
    t9, e9 = series([90_000.0, 89_000.0], D[:2])
    led9, _ = measure(t9, e9, *intraday({(D[0], "16:00"): 90_000.0, (D[1], "16:00"): 90_000.0}), {}, None,
                      seen(D[1], {"STUK": 900.0}, 90_000.0, consistent=True))
    assert led9[D[1]]["kind"] == "unexplained" and "held" not in led9[D[1]]
    # an `added` that is no set of its names (capped at what the books showed), or a check that
    # is not settled yet, is not a finding about that close
    # (held={}: booked overnight, so not a candidate for the day's own close either)
    for rec in (seen("2026-12-24", MRGR, 90_000.0, added=8_000.0, held={}),
                seen("2026-12-24", MRGR, 90_000.0, verdict=False, added=10_000.0, held={})):
        assert measure(t, e, None, None, led, None, rec) == (led, False)
    # ... and a name stops where the difference stops: it does not jump a clean close
    e_gap = [90_000.0, 90_000.0, 100_000.0, 90_000.0, 90_000.0]
    led4, _ = measure(t, e_gap, it, ie, {}, None, seen("2026-12-24", MRGR))
    assert [led4[d]["kind"] for d in days] == ["omitted", "omitted", "clean", "unexplained", "unexplained"]


def test_a_stored_reading_keeps_what_it_names_and_can_gain_a_name():
    t, e = series([100_000.0, 90_000.0], D[:2])
    it, ie = intraday({(D[0], "16:00"): 100_000.0, (D[1], "16:00"): 100_000.0})
    led, _ = measure(t, e, it, ie, {}, None, None)
    assert led[D[1]]["kind"] == "unexplained" and led[D[1]]["usd"] == 0.0
    # same numbers again: nothing changes, with or without the intraday read
    assert measure(t, e, it, ie, led, None, None) == (led, False)
    assert measure(t, e, None, None, led, None, None) == (led, False)
    # the next morning the scanner names the position for that close
    named, changed = measure(t, e, None, None, led, None, seen(D[2], {"MRGR": 10_020.0}, 90_000.0))
    assert changed and named[D[1]] == {"daily": 90_000.0, "mark": 100_000.0, "kind": "omitted",
                                       "usd": 10_020.0, "symbols": {"MRGR": 10_020.0},
                                       "checked": {"MRGR": 10_020.0}}
    # later there is no record, or one that names nothing: the reading stays
    assert measure(t, e, None, None, named, None, None) == (named, False)
    assert measure(t, e, it, ie, named, None, seen(D[2], {}, 90_000.0)) == (named, False)
    # ... nor does a later, different value for the same position change what that close left out
    assert measure(t, e, None, None, named, None, seen(D[2], {"MRGR": 9_600.0}, 90_000.0)) == (named, False)
    # a later look of the same check names a position the closing mark has no room for: what
    # is put back stays as it is, and the position is said — for good — not added
    more, changed = measure(t, e, it, ie, named, None, seen(D[2], {"BIGR": 30_000.0}, 90_000.0))
    assert changed and bare(more) == bare(named)
    assert more[D[1]]["checked"] == {"MRGR": 10_020.0, "BIGR": 30_000.0}
    assert measure(t, e, None, None, more, None, None) == (more, False)
    out, info = apply_corrections(t, e, [], more)
    assert out == [100_000.0, 100_020.0]
    assert info["scanner_found"] == [{"close": D[1], "delta": 30_000.0, "material": True}]
    msg = problems(info)
    assert len(msg) == 1 and "stop-loss check found a position left out" in msg[0] and "(+30,000)" in msg[0]
    # a second position found for the same close is added to the first, not put in its place
    t2, e2 = series([100_000.0, 85_000.0], D[:2])
    led2, _ = measure(t2, e2, it, ie, {}, None, seen(D[2], {"MRGR": 10_000.0}, 85_000.0))
    assert led2[D[1]]["symbols"] == {"MRGR": 10_000.0}        # found for this close; $5,000 more unaccounted
    both, changed = measure(t2, e2, None, None, led2, None, seen(D[2], {"OTHR": 5_000.0}, 85_000.0))
    assert changed and both[D[1]]["symbols"] == {"MRGR": 10_000.0, "OTHR": 5_000.0}
    assert both[D[1]]["usd"] == 15_000.0


def test_a_restated_close_is_decided_again_from_its_stored_mark():
    t, e = series([100_000.0, 90_000.0], D[:2])
    it, ie = intraday({(D[0], "16:00"): 100_000.0, (D[1], "16:00"): 100_000.0})
    led, _ = measure(t, e, it, ie, {}, None, seen(D[2], MRGR, 90_000.0))
    assert led[D[1]]["kind"] == "omitted"
    # by five cents (a late adjustment): still left out, still the position's value
    again, changed = measure(t, [100_000.0, 90_000.05], None, None, led, None, None)
    assert changed and again[D[1]] == dict(led[D[1]], daily=90_000.05)
    # by the whole position (the broker put it back): nothing is left out any more
    again, changed = measure(t, [100_000.0, 100_000.0], None, None, led, None, None)
    assert changed and again[D[1]]["kind"] == "clean" and again[D[1]]["usd"] == 0.0
    # the reader does the same on the fly when the ledger has not caught up yet
    out, info = apply_corrections(t, [100_000.0, 90_000.05], [], led)
    assert out == [100_000.0, 100_000.05] and not problems(info)
    out, info = apply_corrections(t, [100_000.0, 100_000.0], [], led)
    assert out == [100_000.0, 100_000.0] and info["applied"] == 0 and not problems(info)


def test_damaged_ledger_entries_are_dropped_not_trusted():
    t, e = series([100_000.0], D[:1])
    bad = {D[0]: {"daily": 100_000.0, "mark": "x", "kind": "omitted", "usd": 5.0},
           "junk": {"daily": 1.0, "mark": 1.0, "kind": "clean", "usd": 0.0},
           "2026-12-01": {"daily": 1.0, "mark": 1.0, "kind": "omitted", "usd": -3.0},
           "2026-12-02": "garbage", "2026-12-03": {"daily": 1.0, "mark": 1.0, "kind": "unnamed", "usd": 0.0}}
    led, changed = measure(t, e, None, None, bad)
    assert led == {} and changed
    out, info = apply_corrections(t, e, [], bad)
    assert out == e and info["applied"] == 0


def test_reviewed_file_overrides_a_measurement_up_down_and_away():
    t, e = series([100_000.0, 90_000.0], D[:2])
    led = {D[0]: {"daily": 100_000.0, "mark": 100_000.0, "kind": "clean", "usd": 0.0, "symbols": {}},
           D[1]: {"daily": 90_000.0, "mark": 93_000.0, "kind": "omitted", "usd": 3_000.0,
                  "symbols": {"SMAL": 3_000.0}}}
    f = lambda usd, raw=90_000.0: [{"close": D[1], "raw_equity": raw, "usd": usd, "symbols": {"TECH": usd} if usd else {}}]
    assert apply_corrections(t, e, [], led)[0] == [100_000.0, 93_000.0]
    out, info = apply_corrections(t, e, f(8774.09), led)             # raise
    assert out == [100_000.0, 98_774.09] and info["by_source"] == {"file": 1, "measured": 0}
    assert apply_corrections(t, e, f(1.0), led)[0] == [100_000.0, 90_001.0]      # lower
    out, info = apply_corrections(t, e, f(0.0), led)                 # withdraw
    assert out == e and info["applied"] == 0
    # ... which is used — and, like any reviewed amount, said to differ from what the close's own
    # mark shows (review finding, round 2: a mistaken "usd": 0 took 13% off a close without a word)
    assert problems(info) == ["1 reviewed correction(s) differ from what the broker's own closing mark shows "
                              "for that close (the reviewed amount is used): 2026-12-29 (reviewed 0, mark 3,000)"]
    # ... unless the entry states that difference itself: the reviewer saw it
    out, info = apply_corrections(t, e, [dict(f(0.0)[0], mark_shows=3_000.0)], led)
    assert out == e and not problems(info)
    # a withdrawal needs no number to hold on to: it says "nothing", whatever the close reads
    for row in ({"close": D[1], "usd": 0, "mark_shows": 3_000.0},
                {"close": D[1], "usd": 0.0, "raw_equity": 1.23, "mark_shows": 3_000.0}):
        out, info = apply_corrections(t, e, [row], led)
        assert out == e and info["invalid_file_entries"] == 0 and not problems(info)
    # of two reviewed entries for one close, the smaller
    out, _ = apply_corrections(t, e, f(8774.09) + f(500.0), led)
    assert out == [100_000.0, 90_500.0]
    # a reviewed "nothing" that states what the mark showed settles a difference nobody could explain
    odd = {D[1]: {"daily": 90_000.0, "mark": 95_000.0, "kind": "unexplained", "usd": 0.0, "symbols": {}}}
    assert problems(apply_corrections(t, e, [], odd)[1])
    assert not problems(apply_corrections(t, e, [dict(f(0.0)[0], mark_shows=5_000.0)], odd)[1])
    assert len(problems(apply_corrections(t, e, f(0.0), odd)[1])) == 1


def test_reviewed_entry_for_a_close_the_broker_changed():
    t = [ts(D[0]), ts(D[1])]
    f = [{"close": D[1], "raw_equity": 90_000.0, "usd": 10_000.0, "symbols": MRGR}]
    # no measurement to consult: a small change keeps it, the position put back drops it
    out, info = apply_corrections(t, [100_000.0, 90_000.05], f, {})
    assert out == [100_000.0, 100_000.05] and not problems(info)
    out, info = apply_corrections(t, [100_000.0, 94_999.99], f, {})
    assert out == [100_000.0, 104_999.99]
    out, info = apply_corrections(t, [100_000.0, 95_000.0], f, {})
    assert out == [100_000.0, 95_000.0] and info["restated"][0]["close"] == D[1]
    assert any("reviewed correction(s) not applied" in p for p in problems(info))
    # a stored closing mark settles it exactly: the close moved up by $3,000 — $7,000 of the
    # position's $10,000 is no longer missing from it, so the position is not put back on top
    led = {D[1]: {"daily": 90_000.0, "mark": 100_000.0, "kind": "omitted", "usd": 10_000.0, "symbols": MRGR}}
    out, info = apply_corrections(t, [100_000.0, 93_000.0], f, led)
    assert out == [100_000.0, 93_000.0] and info["superseded"] == [{"close": D[1], "file": 10_000.0, "now": 0.0}]
    assert info["unexplained"] == [{"close": D[1], "delta": 7_000.0, "material": True}]
    # ... moved by cents (inside the clean band it is the same close): the review stands
    out, info = apply_corrections(t, [100_000.0, 90_000.05], f, led)
    assert out == [100_000.0, 100_000.05] and info["by_source"] == {"file": 1, "measured": 0}
    assert not problems(info) and not info["superseded"]
    # ... moved DOWN by $3,000: the reviewed position is still missing from it — put back at its
    # value, and the rest of what the mark shows is said, not added (the names are the review's:
    # the stored reading itself named nothing)
    bare_mark = {D[1]: {"daily": 90_000.0, "mark": 100_000.0, "kind": "unexplained", "usd": 0.0, "symbols": {}}}
    for ledger in (led, bare_mark):
        out, info = apply_corrections(t, [100_000.0, 87_000.0], f, ledger)
        assert out == [100_000.0, 97_000.0] and info["by_source"] == {"file": 0, "measured": 1}
        assert info["unexplained"] == [{"close": D[1], "delta": 3_000.0, "material": True}]


def test_unusable_reviewed_entries_are_counted_and_said():
    t, e = series([100_000.0, 90_000.0], D[:2])
    bad = [{"close": D[1], "raw_equity": "90,000.00", "usd": 8774.09},         # thousands separator
           {"close": "2026-12-2", "raw_equity": 90_000.0, "usd": 8774.09},      # date typo
           {"close": D[1], "raw_equity": 90_000.0, "usd": -8774.09},            # sign typo
           {"close": D[1], "raw_equity": 90_000.0, "usd": 8774.09, "symbols": {"TECH": 1.0}},   # names do not add up
           "junk", None, 5]
    out, info = apply_corrections(t, e, bad, {})
    assert out == e and info["invalid_file_entries"] == 7
    assert any("7 entr(ies) of equity_corrections.json cannot be used" in p for p in problems(info))


def test_closes_nobody_measured_are_reported_from_the_first_verdict_on():
    days = ["2026-11-27", "2026-11-30", "2026-12-01", "2026-12-02", "2026-12-03"]
    t, e = series([100_000.0, 100_500.0, 101_000.0, 90_000.0, 90_500.0], days)
    led = {days[2]: {"daily": 101_000.0, "mark": 101_005.0, "kind": "clean", "usd": 0.0, "symbols": {}}}
    out, info = apply_corrections(t, e, [], led)
    assert out == e
    assert info["unmeasured"] == [days[3], days[4]]            # before the first verdict: not owed
    msg = problems(info)
    assert len(msg) == 1 and "2 close(s) could not be measured and may read low" in msg[0]
    assert days[3] in msg[0] and days[0] not in msg[0]
    # a history nothing is known about at all says nothing
    assert problems(apply_corrections(t, e, [], {})[1]) == []


def weekdays(first: str, n: int) -> list:
    from datetime import date, timedelta
    d, out = date.fromisoformat(first), []
    while len(out) < n:
        if d.weekday() < 5:
            out.append(d.isoformat())
        d += timedelta(days=1)
    return out


def test_differences_nothing_accounts_for_are_reported_and_not_corrected():
    t, e = series([100_000.0, 100_000.0, 100_000.0, 100_000.0], D)
    it, ie = intraday({(D[0], "16:00"): 100_000.0, (D[1], "16:00"): 100_900.0,    # +0.9% of the close
                       (D[2], "16:00"): 98_000.0,                                 # the close ABOVE its mark
                       (D[3], "16:00"): 100_300.0})                               # +0.3%
    led, _ = measure(t, e, it, ie, {})
    assert [led[d]["kind"] for d in D] == ["clean", "unexplained", "unexplained", "unexplained"]
    out, info = apply_corrections(t, e, [], led)
    assert out == e and info["applied"] == 0
    assert info["unexplained"] == [{"close": D[1], "delta": 900.0, "material": True},
                                   {"close": D[2], "delta": -2000.0, "material": False},
                                   {"close": D[3], "delta": 300.0, "material": False}]
    msg = problems(info)
    assert len(msg) == 2
    assert "1 close(s) read well below the broker's own closing mark" in msg[0] and f"{D[1]} (+900)" in msg[0]
    assert "2 recent close(s) differ" in msg[1] and f"{D[2]} (-2,000)" in msg[1] and f"{D[3]} (+300)" in msg[1]
    # a small or negative one is news for ten sessions; one of half a percent of the close or more
    # — a position may have frozen — is reported until a name, the scanner or a review settles it
    days = weekdays("2026-11-02", 14)
    t, e = series([100_000.0] * 14, days)
    marks = {(d, "16:00"): 100_000.0 for d in days}
    marks[(days[0], "16:00")] = 100_300.0
    marks[(days[1], "16:00")] = 100_500.0
    marks[(days[2], "16:00")] = 97_000.0
    marks[(days[3], "16:00")] = 100_260.0                     # the 11th close from the end: no longer news
    marks[(days[4], "16:00")] = 100_270.0                     # the 10th: still listed
    led, _ = measure(t, e, *intraday(marks), {})
    out, info = apply_corrections(t, e, [], led)
    assert out == e and info["unexplained"] == [{"close": days[1], "delta": 500.0, "material": True},
                                               {"close": days[4], "delta": 270.0, "material": False}]
    marks.pop((days[4], "16:00"))
    marks[(days[4], "16:00")] = 100_000.0
    led, _ = measure(t, e, *intraday(marks), {})
    out, info = apply_corrections(t, e, [], led)
    assert out == e and info["unexplained"] == [{"close": days[1], "delta": 500.0, "material": True}]
    msg = problems(info)
    assert len(msg) == 1 and "NOT added" in msg[0] and f"{days[1]} (+500)" in msg[0]


def test_padding_units_and_ragged_inputs():
    t = [ts("2026-12-24", 17) * 1000, ts(D[0]) * 1000, ts(D[1]) * 1000, ts(D[2]) * 1000]
    e = [None, 0, 90_000.0, 91_000.0]
    f = [{"close": D[1], "raw_equity": 90_000.0, "usd": 10.0, "symbols": {"TECH": 10.0}},
         {"close": "2026-12-24", "raw_equity": 88.0, "usd": 10.0}]            # a padded point: nothing to add to
    out, info = apply_corrections(t, e, f, {})
    assert out == [None, 0, 90_010.0, 91_000.0] and info["usd"] == [0.0, 0.0, 10.0, 0.0]
    assert info["unmeasured"] == [D[2]] and info["known"] == [False, False, True, False]
    assert apply_corrections([], [], f, {})[0] == [] and apply_corrections(None, None)[0] == []
    out, info = apply_corrections(t[:2], [1.0, 2.0, 3.0], [], {})
    assert out == [1.0, 2.0, 3.0] and info["usd"] == [0.0, 0.0, 0.0]


_GARBAGE = [None, 0, -1, 1.5, "x", "", [], {}, [1], {"a": 1}, float("nan"), float("inf"), 10 ** 400, True]


@pytest.mark.parametrize("junk", _GARBAGE)
def test_damaged_inputs_never_raise_and_never_correct(junk):
    t, e = series([100_000.0, 90_000.0, 91_000.0], D[:3])
    it, ie = intraday({(D[1], "16:00"): 100_000.0})
    for call in (lambda: apply_corrections(junk, junk, junk, junk),
                 lambda: apply_corrections(t, e, junk, junk),
                 lambda: apply_corrections(t, e, [junk], {D[1]: junk}),
                 lambda: apply_corrections(t, e, [{"close": junk, "raw_equity": junk, "usd": junk, "symbols": junk}],
                                           {D[1]: {"daily": junk, "mark": junk, "kind": junk, "usd": junk, "symbols": junk}}),
                 lambda: measure(junk, junk, junk, junk, junk, junk, junk),
                 lambda: measure(t, e, junk, junk, {D[1]: junk}, junk, junk),
                 lambda: measure(t, e, it, ie, {}, [junk], {"date": junk, "names": junk, "last_equity": junk,
                                                             "consistent": junk}),
                 lambda: measure(t, e, it, ie, {}, None, {"date": D[2], "names": junk, "last_equity": junk,
                                                          "consistent": junk}),
                 lambda: measure(t, e, it, ie, {}, None, {"date": D[1], "names": junk, "held": junk,
                                                          "last_equity": junk, "verdict": junk, "added": junk}),
                 lambda: measure(t, [junk, junk, junk], it, [junk], {}, junk, junk)):
        try:
            res = call()
        except Exception as exc:                                     # pragma: no cover
            pytest.fail(f"raised: {exc!r}")
        if isinstance(res[1], dict) and "usd" in res[1]:
            assert not any(res[1]["usd"]), res[1]["usd"]             # nothing added to any close
        else:
            # no stored amount either ({"a": 1} is a well-formed name worth one dollar)
            assert {x["usd"] for x in res[0].values()} <= ({0.0, 1.0} if junk == {"a": 1} else {0.0})
    assert closing_marks(junk, junk) == {} and scanner_view(junk) is None
    assert scanner_view({"cutloss_anchor_check": junk}) is None
    pl, plp, base = correct_profit_loss(junk, junk, junk, junk, junk, junk)
    assert pl == (junk if isinstance(junk, list) else []) and base is junk
    assert describe(junk) is None and problems(junk) == []
    assert summarize(junk) == (junk if isinstance(junk, dict) else None)


def test_scanner_view_reads_the_record_the_stop_loss_check_stores():
    rec = {"date": "2026-12-30", "status": "explained", "last_equity": 59056.12, "added": 8774.09,
           "frozen": {"TECH": 8774.09, "BAD": "x"}, "booked": {"GONE": 5000.0}}
    assert scanner_view({"cutloss_anchor_check": rec}) == {
        "date": "2026-12-30", "names": {"TECH": 8774.09, "GONE": 5000.0}, "held": {"TECH": 8774.09},
        "last_equity": 59056.12, "added": 8774.09, "consistent": False, "verdict": True}
    v = scanner_view({"cutloss_anchor_check": dict(rec, status="consistent", added=0.0, frozen={}, booked=None)})
    assert v["consistent"] is True and v["verdict"] is True and v["names"] == {} and v["held"] == {}
    v = scanner_view({"cutloss_anchor_check": dict(rec, status="unexplained", added=0.0)})
    assert v["consistent"] is False and v["verdict"] is False
    # a record that says "consistent" but added something is not one
    assert scanner_view({"cutloss_anchor_check": dict(rec, status="consistent")})["consistent"] is False
    for bad in ({}, {"cutloss_anchor_check": {"status": "explained"}}, {"cutloss_anchor_check": dict(rec, date="30/12")}):
        assert scanner_view(bad) is None


# ═══════════════════ 3. what went wrong in review ═══════════════════════

def scenario(days, true_close, left_out, half=()):
    """The broker's two series for an account whose TRUE closing value is
    `true_close` and whose daily close leaves `left_out` dollars out.
    The intraday series carries a few marks per session; the last one is
    the closing mark and counts everything."""
    d_ts = [ts(day, 17 if day in half else 20) for day in days]
    d_eq = [round(v - o, 2) for v, o in zip(true_close, left_out)]
    marks = {}
    for day, v in zip(days, true_close):
        marks[(day, "09:30")] = round(v * 0.99, 2)
        marks[(day, "12:00")] = round(v * 1.01, 2)
        marks[(day, "13:00" if day in half else "16:00")] = round(v + 7.5, 2)   # a few dollars off
    i_ts, i_eq = intraday(marks)
    return d_ts, d_eq, i_ts, i_eq


WEEK = ["2026-12-28", "2026-12-29", "2026-12-30", "2026-12-31", "2027-01-04", "2027-01-05"]
TRUE = [70_000.0, 70_700.0, 68_900.0, 69_400.0, 69_900.0, 70_100.0]
M9 = {"MRGR": 9_000.0}


def morning(k, d_eq, found, prior, booked=()):
    """The scanner's record of the morning of WEEK[k]: its check was about
    the close before. `found[k-1]` is what it verified as left out of that
    close — {} when the books agreed, None when it reached no verdict.
    `booked` names were paid out before this open: found for that close,
    no longer held."""
    before = found[k - 1] if k > 0 else prior
    if before is None:
        return seen(WEEK[k], {}, d_eq[k - 1] if k > 0 else None, verdict=False)
    return seen(WEEK[k], before, d_eq[k - 1] if k > 0 else None, consistent=not before,
                held={n: v for n, v in before.items() if n not in booked})


def run(left_out, found, prior=None, upto=None, booked=None):
    """The bot evening by evening: on each evening the history ends at
    that day's close and the scanner's record is that morning's. Returns
    the corrected closes, info and ledger of the last evening. `booked`:
    {k: names paid out overnight before the open of WEEK[k]}."""
    led: dict = {}
    out = info = None
    for k in range(upto or len(WEEK)):
        d_ts, d_eq, i_ts, i_eq = scenario(WEEK[:k + 1], TRUE[:k + 1], left_out[:k + 1])
        led, _ = measure(d_ts, d_eq, i_ts, i_eq, led, None,
                         morning(k, d_eq, found, prior or {}, (booked or {}).get(k, ())))
        out, info = apply_corrections(d_ts, d_eq, [], led)
    return out, info, led


def test_first_evening_of_a_freeze_is_said_and_corrected_once_the_position_is_known():
    """MRGR goes inactive during 12-30. That evening its close reads $9,000
    below its closing mark and nobody can say why: it is shown as the
    broker has it, with the difference reported. The next morning the
    scanner's check names the position, and the close is right from then."""
    left = [0, 0, 9_000.0, 9_000.0, 9_000.0, 9_000.0]
    found = [{}, {}, M9, M9, M9, M9]
    out, info, led = run(left, found, upto=3)                # the evening of 12-30
    assert out[-1] == TRUE[2] - 9_000.0 and info["applied"] == 0
    msg = problems(info)
    assert len(msg) == 1 and "a position may have frozen; NOT added: 2026-12-30 (+9,008)" in msg[0]
    # 12-31, 09:31: the history still ends at 12-30; the scanner's first tick has named MRGR
    d_ts, d_eq, _i, _e = scenario(WEEK[:3], TRUE[:3], left[:3])
    led, changed = measure(d_ts, d_eq, None, None, led, None, seen("2026-12-31", M9, d_eq[-1]))
    out, info = apply_corrections(d_ts, d_eq, [], led)
    assert changed and out == TRUE[:3] and not problems(info)
    # ... and every evening after
    out, info, led = run(left, found)
    assert out == TRUE and info["symbols"] == ["MRGR"] and not problems(info)
    assert info["first_session"] == "2026-12-30" and info["last_session"] == "2027-01-05"


@pytest.mark.parametrize("label,left,found,booked,said_on", [
    ("booked overnight after the 12-31 close", [9_000.0] * 4 + [0, 0], [M9, M9, M9, M9, {}, {}], {4: {"MRGR"}}, None),
    ("booked during the 12-31 session", [9_000.0] * 3 + [0, 0, 0], [M9, M9, M9, {}, {}, {}], None, 4),
])
def test_a_merger_paid_out_is_right_on_the_close_it_lands_in(label, left, found, booked, said_on):
    for upto in range(1, len(WEEK) + 1):                     # every evening along the way
        out, info, led = run(left, found, prior=M9, upto=upto, booked=booked)
        assert out == TRUE[:upto], (label, upto)
        assert info["usd"] == left[:upto], (label, upto)
        if upto == said_on:
            # held as frozen that morning and not missing from the close: paid out that day — or a
            # mark that missed it. Which, the stop-loss check says the next morning; until then, said
            msg = problems(info)
            assert len(msg) == 1 and "held as not tradable that morning is not missing" in msg[0]
            assert "2026-12-31 (+9,000)" in msg[0], label
        else:
            assert not problems(info), (label, upto)


def test_a_position_frozen_for_one_close_only_reads_low_and_stays_reported():
    """Inactive during 12-30, paid before the 12-31 open: the scanner never
    sees it frozen (its check that morning finds cash it cannot explain).
    The 12-30 close is never raised on a guess — it is reported, with its
    size, until a reviewed entry settles it."""
    left = [0, 0, 9_000.0, 0, 0, 0]
    found = [{}, {}, None, {}, {}, {}]                       # 12-31 morning: no verdict
    out, info, led = run(left, found)
    assert out == [v - o for v, o in zip(TRUE, left)] and info["applied"] == 0
    msg = problems(info)
    assert len(msg) == 1 and "NOT added: 2026-12-30 (+9,008)" in msg[0]
    d_ts, d_eq, _i, _e = scenario(WEEK, TRUE, left)
    reviewed = [{"close": "2026-12-30", "raw_equity": d_eq[2], "usd": 9_000.0, "symbols": M9}]
    out, info = apply_corrections(d_ts, d_eq, reviewed, led)
    assert out == TRUE and not problems(info) and info["by_source"] == {"file": 1, "measured": 0}


BOTH = {"TECH": 8774.09, "OTHR": 5_000.0}
ONLY_TECH, ONLY_OTHR = {"TECH": 8774.09}, {"OTHR": 5_000.0}


@pytest.mark.parametrize("label,left,found,booked,said_on", [
    ("the second name paid overnight", [13_774.09] * 3 + [8774.09] * 3, [BOTH] * 3 + [ONLY_TECH] * 3, {3: {"OTHR"}}, None),
    ("the larger name paid overnight instead", [13_774.09] * 2 + [5_000.0] * 4, [BOTH] * 2 + [ONLY_OTHR] * 4,
     {2: {"TECH"}}, None),
    ("the second name paid during a session", [13_774.09] * 2 + [8774.09] * 4, [BOTH] * 2 + [ONLY_TECH] * 4, None, 3),
])
def test_two_frozen_names_one_paid_out(label, left, found, booked, said_on):
    """Review finding (round 1): the latest close used to carry BOTH names
    after one of them was paid (+$5,000 to +$8,000 too high)."""
    for upto in range(1, len(WEEK) + 1):                     # every evening along the way
        out, info, led = run(left, found, prior=BOTH, upto=upto, booked=booked)
        assert out == pytest.approx(TRUE[:upto], abs=0.005), (label, upto)
        assert info["usd"] == pytest.approx(left[:upto], abs=0.005), (label, upto)
        if upto == said_on:                                  # the evening of the payout: said until the next check
            msg = problems(info)
            assert len(msg) == 1 and "held as not tradable that morning is not missing" in msg[0]
            assert "2026-12-30 (+5,000)" in msg[0], label
        else:
            assert not problems(info), (label, upto)
    assert info["symbols"] == ["OTHR", "TECH"]


def test_a_bot_that_was_down_measures_the_missed_closes_when_it_is_back():
    """No read at all on the evenings of 12-30, 12-31 and 01-04 (bot down).
    One read on 01-05 measures every close the intraday history still
    holds; nothing stays low, nothing is guessed."""
    left = [9_000.0] * 6
    d_ts, d_eq, i_ts, i_eq = scenario(WEEK[:2], TRUE[:2], left[:2])
    led, _ = measure(d_ts, d_eq, i_ts, i_eq, {}, None, seen(WEEK[1], M9, d_eq[0]))
    d_ts, d_eq, i_ts, i_eq = scenario(WEEK, TRUE, left)
    before, info = apply_corrections(d_ts, d_eq, [], led)
    assert info["unmeasured"] == WEEK[2:] and before[2:] == d_eq[2:]        # said, and shown as the broker has them
    led, changed = measure(d_ts, d_eq, i_ts, i_eq, led, None, None)         # no scanner record needed:
    out, info = apply_corrections(d_ts, d_eq, [], led)                      # the name is carried from close to close
    assert changed and out == TRUE and not problems(info)


def test_a_close_restated_by_cents_keeps_its_correction():
    """Review finding (round 1): one close restated by +$0.05 dropped a 13%
    correction and the kill bar read KILL again."""
    s, ts_ms, raw, led = real_ledger("combo_v2_exp")
    entries, _ = load_file_entries("combo_v2_exp")
    days = [session_date(t) for t in ts_ms]
    low = days.index("2026-12-15")                           # the December low
    restated = list(raw)
    restated[low] = round(restated[low] + 0.05, 2)
    proto = load_protocol_for("combo_v2_exp")
    state = {"forward_test_start": s["forward_test_start"], "protocol_sha256": proto["_sha256"]}
    for label, file_entries, ledger in (("measured", [], led), ("file+measured", entries, led),
                                        ("file only", entries, {})):
        eq, info = apply_corrections(ts_ms, restated, file_entries, ledger)
        assert eq[low] == pytest.approx(restated[low] + s["tech_usd"], abs=0.005), label
        tr = compute_tracking(list(zip(ts_ms, eq)), REF, s["forward_test_start"])
        row = next(c for c in score_protocol(tr, None, [], state, proto)["criteria"] if c["id"] == "XK1")
        assert row["status"] == "PASS" and info["applied"] == 18 and not problems(info), label
    # every one of the eighteen restated by five cents: the same
    all_restated = [round(v + 0.05, 2) if "2026-12-03" <= d else v for d, v in zip(days, raw)]
    eq, info = apply_corrections(ts_ms, all_restated, entries, led)
    assert info["applied"] == 18 and not problems(info)
    # the position put back into one close by the broker: that close is right as it is
    put_back = list(raw)
    put_back[low] = round(put_back[low] + s["tech_usd"], 2)
    eq, info = apply_corrections(ts_ms, put_back, entries, led)
    assert eq[low] == put_back[low] and info["applied"] == 17 and not problems(info)


def test_a_bad_mark_or_cash_leaving_after_the_close_cannot_raise_a_close():
    """Review finding (round 2): a glitched 16:00 mark (+3% of the account),
    or cash debited between 16:00 and the daily snapshot, used to be put
    back "as measured" and showed the close too high."""
    s, ts_ms, raw, led = real_ledger("combo_v2")
    day, true_close = "2026-12-30", 67_557.67                # the real 16:00 mark of 12-30
    tech = {"TECH": TECH}

    def evening(daily, mark):
        """The evening of 12-30 (TECH held that morning), then 09:31 the next
        day (the stop-loss check has compared that close with the positions)."""
        t, e = ts_ms + [ts(day) * 1000], raw + [daily]
        l2, _ = measure(t, e, [ts(day, 16)], [mark], led, None, seen(day, tech, raw[-1]))
        first, info1 = apply_corrections(t, e, [], l2)
        l3, _ = measure(t, e, None, None, l2, None, seen("2026-12-31", tech, daily))
        then, info2 = apply_corrections(t, e, [], l3)
        return (first[-1], info1), (then[-1], info2), (t, e, l3)

    (shown, info), (later, info2), _ = evening(true_close - TECH, true_close)           # control
    assert shown == later == pytest.approx(true_close, abs=0.005) and not problems(info) + problems(info2)
    # one glitched mark, 3% of the account too high: TECH (held that morning) is put back — and
    # not a dollar more; the $2,027 nothing accounts for is said, that evening and after the
    # stop-loss check of that close the next morning
    (shown, info), (later, info2), (t, e, l3) = evening(true_close - TECH, true_close + 2_026.73)
    assert shown == later == pytest.approx(true_close, abs=0.005)
    for i_ in (info, info2):
        assert i_["unexplained"] == [{"close": day, "delta": 2026.73, "material": True}]
        assert problems(i_) == ["1 close(s) read well below the broker's own closing mark and nothing known "
                                "accounts for it — a position may have frozen; NOT added: 2026-12-30 (+2,027)"]
    # ... and a reviewed entry for that close closes the matter — when it says what the mark
    # showed. One that does not is used too, but may be a typo: it is reported as differing
    f = {"close": day, "raw_equity": e[-1], "usd": TECH, "symbols": tech}
    out, info = apply_corrections(t, e, [dict(f, mark_shows=10_800.82)], l3)
    assert out[-1] == pytest.approx(true_close, abs=0.005) and not problems(info)
    out, info = apply_corrections(t, e, [f], l3)
    assert out[-1] == pytest.approx(true_close, abs=0.005)
    assert problems(info) == ["1 reviewed correction(s) differ from what the broker's own closing mark shows "
                              "for that close (the reviewed amount is used): 2026-12-30 (reviewed 8,774, mark 10,801)"]
    out, info = apply_corrections(t, e, [dict(f, mark_shows=8_774.09)], l3)      # states another difference
    assert len(problems(info)) == 1
    # cash debited after 16:00 while TECH is frozen: never more than the daily close plus TECH
    for debit in (300.0, 500.0, 1_500.0, 9_000.0):
        (shown, info), (later, info2), _ = evening(true_close - TECH - debit, true_close)
        assert shown == later == pytest.approx(true_close - debit, abs=0.005), debit
    # a glitched mark too LOW: the difference is short of TECH, which contradicts even the
    # scanner's finding — nothing is put back, and it is said, until a review
    (shown, info), (later, info2), (t, e, l3) = evening(true_close - TECH, true_close - 2_026.73)
    assert shown == later == pytest.approx(true_close - TECH, abs=0.005)
    assert any("NOT added: 2026-12-30 (+6,747)" in p for p in problems(info))
    assert l3[day]["kind"] == "unexplained" and "by" not in l3[day] and l3[day]["checked"] == tech
    msg = problems(info2)                                    # once the check has found TECH: one line, its amount
    assert len(msg) == 1 and "stop-loss check found a position left out" in msg[0] and "2026-12-30 (+8,774)" in msg[0]
    # ... and it stays said after the scanner's record has moved on to the next close
    l4, _ = measure(t, e, None, None, l3, None, seen("2027-01-04", tech, 12_345.0))
    assert problems(apply_corrections(t, e, [], l4)[1]) == msg

    # no frozen position at all: nothing is ever added, whatever the mark says
    t0, e0 = series([67_000.0, 67_100.0], D[:2])
    base, _ = measure(t0, e0, *intraday({(D[0], "16:00"): 67_000.0, (D[1], "16:00"): 67_100.0}), {})
    for debit, wording in ((200.0, "recent close(s) differ"), (500.0, "NOT added"), (2_000.0, "NOT added")):
        t3, e3 = t0 + [ts(D[2])], e0 + [true_close - debit]
        l3, _ = measure(t3, e3, [ts(D[2], 16)], [true_close], base, None,
                        seen(D[2], {}, e0[-1], consistent=True))
        out, info = apply_corrections(t3, e3, [], l3)
        assert out == e3 and any(wording in p for p in problems(info)), debit
        # the next morning the stop-loss check compares that very close with the positions and
        # finds nothing missing. Nothing is added — and the difference stays said: a check that
        # is wrong about "nothing missing" must not be able to hide a frozen position
        l4, changed = measure(t3, e3, None, None, l3, None, seen(D[3], {}, e3[-1], consistent=True))
        out, info = apply_corrections(t3, e3, [], l4)
        assert changed and out == e3 and l4[D[2]] == dict(l3[D[2]], checked={})
        assert any(wording in p for p in problems(info)), debit
        # a check about another number, or one that does not say which number it was about,
        # settles nothing
        assert measure(t3, e3, None, None, l3, None, seen(D[3], {}, 12_345.0, consistent=True)) == (l3, False)
        assert measure(t3, e3, None, None, l3, None, seen(D[3], {}, None, consistent=True)) == (l3, False)
    # the same for a close that reads ABOVE its mark (a mark glitched low on an ordinary day)
    t3, e3 = t0 + [ts(D[2])], e0 + [true_close]
    l3, _ = measure(t3, e3, [ts(D[2], 16)], [true_close - 2_000.0], base)
    assert any("recent close(s) differ" in p for p in problems(apply_corrections(t3, e3, [], l3)[1]))
    l4, _ = measure(t3, e3, None, None, l3, None, seen(D[3], {}, true_close, consistent=True))
    assert l4[D[2]]["kind"] == "unexplained" and l4[D[2]]["checked"] == {}
    assert any("recent close(s) differ" in p for p in problems(apply_corrections(t3, e3, [], l4)[1]))


def test_a_new_position_the_day_the_old_one_is_paid_is_not_mistaken_for_it():
    """MRGR ($9,000) is paid overnight after 12-29; during 12-30 a cash
    debit, a glitched mark or another position opens a difference of
    another size. The name carried from 12-29 does not account for it."""
    left = [9_000.0, 9_000.0, 4_000.0, 4_000.0, 4_000.0, 4_000.0]          # a $4,000 position froze on 12-30
    found = [M9, M9, {"NEWP": 4_000.0}, {"NEWP": 4_000.0}, {"NEWP": 4_000.0}, {"NEWP": 4_000.0}]
    out, info, led = run(left, found, prior=M9, upto=3)                    # the evening of 12-30
    assert out == [TRUE[0], TRUE[1], TRUE[2] - 4_000.0]                    # shown as the broker has it
    assert any("NOT added: 2026-12-30 (+4,008)" in p for p in problems(info))
    out, info, led = run(left, found, prior=M9)                            # named the next morning
    assert out == TRUE and info["symbols"] == ["MRGR", "NEWP"] and not problems(info)


def test_a_position_paid_overnight_is_not_mistaken_for_a_new_one_of_its_size():
    """MRGR ($9,000) is paid overnight after 12-29; during 12-30 another
    position worth $8,700 goes inactive. The scanner's record that morning
    still lists MRGR — as booked, not held — and MRGR was left out of the
    close before. Neither makes it the position missing from the 12-30
    close: $300 apart is not "the same amount"."""
    left = [9_000.0, 9_000.0, 8_700.0]
    d_ts, d_eq, i_ts, i_eq = scenario(WEEK[:2], TRUE[:2], left[:2])
    led, _ = measure(d_ts, d_eq, i_ts, i_eq, {}, None, seen(WEEK[1], M9, d_eq[0]))
    d_ts, d_eq, i_ts, i_eq = scenario(WEEK[:3], TRUE[:3], left)
    booked = seen(WEEK[2], M9, d_eq[1], held={})             # found for 12-29; no longer held on 12-30
    led3, _ = measure(d_ts, d_eq, i_ts, i_eq, led, None, booked)
    out, info = apply_corrections(d_ts, d_eq, [], led3)
    assert out == [TRUE[0], TRUE[1], TRUE[2] - 8_700.0] and led3[WEEK[2]]["kind"] == "unexplained"
    assert any("NOT added: 2026-12-30 (+8,708)" in p for p in problems(info))
    # had the scanner still HELD it that morning, $300 would be inside its 5%
    still = seen(WEEK[2], M9, d_eq[1], held=M9)
    assert measure(d_ts, d_eq, i_ts, i_eq, led, None, still)[0][WEEK[2]]["symbols"] == M9
    # the next morning the check names the new position for the 12-30 close: right from then on
    led4, _ = measure(d_ts, d_eq, None, None, led3, None, seen(WEEK[3], {"NEWP": 8_700.0}, d_eq[2]))
    out, info = apply_corrections(d_ts, d_eq, [], led4)
    assert out == TRUE[:3] and not problems(info)


def test_the_stop_loss_check_of_a_close_has_the_last_word():
    """MRGR ($9,000), held as frozen on the morning of 12-30, is paid out
    during the session — and that evening $9,100 leaves the account after
    16:00. The difference looks like MRGR, and for one evening MRGR is put
    back. The next morning the scanner compares that very close with the
    positions: the name taken from the morning's holdings gives way to
    what it finds."""
    left = [9_000.0, 9_000.0, 0.0]
    d_ts, d_eq, i_ts, i_eq = scenario(WEEK[:2], TRUE[:2], left[:2])
    led, _ = measure(d_ts, d_eq, i_ts, i_eq, {}, None, seen(WEEK[1], M9, d_eq[0]))
    d_ts, d_eq, i_ts, i_eq = scenario(WEEK[:3], TRUE[:3], left)
    d_eq[2] = round(d_eq[2] - 9_100.0, 2)                    # the true 12-30 close: $9,100 lower
    evening, _ = measure(d_ts, d_eq, i_ts, i_eq, led, None, seen(WEEK[2], M9, d_eq[1]))
    out, _info = apply_corrections(d_ts, d_eq, [], evening)
    assert evening[WEEK[2]]["symbols"] == M9 and out[2] == d_eq[2] + 9_000.0     # one evening too high
    # the check finds the close complete: nothing is put back — and the difference the mark
    # still shows stays said (it does not age out: 15% of the close)
    after, changed = measure(d_ts, d_eq, None, None, evening, None,
                             seen(WEEK[3], {}, d_eq[2], consistent=True))
    out, info = apply_corrections(d_ts, d_eq, [], after)
    assert changed and out == [TRUE[0], TRUE[1], d_eq[2]]
    assert after[WEEK[2]]["kind"] == "unexplained" and "by" not in after[WEEK[2]]
    assert after[WEEK[2]]["checked"] == {} and after[WEEK[2]]["symbols"] == {}
    msg = problems(info)
    assert len(msg) == 1 and "NOT added: 2026-12-30 (+9,108)" in msg[0]
    # ... and it stays that way once the scanner's record has moved on, with or without a new read
    assert measure(d_ts, d_eq, i_ts, i_eq, after, None, seen(WEEK[4], M9, 12_345.0)) == (after, False)
    assert measure(d_ts, d_eq, None, None, after, None, None) == (after, False)
    cents = d_eq[:2] + [round(d_eq[2] + 0.05, 2)]            # ... also when the broker moves the close by cents
    moved, changed = measure(d_ts, cents, None, None, after, None, None)
    assert changed and moved[WEEK[2]] == dict(after[WEEK[2]], daily=cents[2])
    assert apply_corrections(d_ts, cents, [], moved)[0] == [TRUE[0], TRUE[1], cents[2]]
    # the check finds ANOTHER position missing from that close (it froze that day): that one
    other = {"NEWP": 9_100.0}
    after, _ = measure(d_ts, d_eq, None, None, evening, None, seen(WEEK[3], other, d_eq[2]))
    out, info = apply_corrections(d_ts, d_eq, [], after)
    assert after[WEEK[2]]["symbols"] == other and out == TRUE[:3] and not problems(info)
    # a check that reached no verdict, or was about another number, changes nothing
    for rec in (seen(WEEK[3], {}, d_eq[2], verdict=False), seen(WEEK[3], {}, 12_345.0, consistent=True)):
        assert measure(d_ts, d_eq, None, None, evening, None, rec) == (evening, False)


def test_a_position_the_closing_mark_does_not_show_is_said_for_good_not_added(monkeypatch):
    """Should the broker's intraday series ever stop counting a frozen
    position too, closing mark and daily close agree and the measurement
    reads "nothing left out" — while the stop-loss check still finds the
    position missing from each close. One source is not believed against
    the other: nothing is added, and every such close stays listed until a
    review settles it."""
    tech = {"TECH": TECH}
    days = WEEK[:4]
    d_ts = [ts(d) for d in days]
    d_eq = [61_000.0, 61_700.0, 59_900.0, 60_400.0]          # every close leaves TECH out ...
    i_ts, i_eq = intraday({(d, "16:00"): v + 5.0 for d, v in zip(days, d_eq)})      # ... and so does every mark
    led: dict = {}
    for k in range(1, 4):                                    # the evenings of 12-29, 12-30, 12-31
        led, _ = measure(d_ts[:k + 1], d_eq[:k + 1], i_ts, i_eq, led, None, seen(days[k], tech, d_eq[k - 1]))
    assert all(e["kind"] == "clean" and e["usd"] == 0.0 for e in led.values())
    out, info = apply_corrections(d_ts, d_eq, [], led)
    assert out == d_eq and info["applied"] == 0
    assert info["scanner_found"] == [{"close": d, "delta": TECH, "material": True} for d in days[:3]]
    # the latest close has not been checked yet: TECH, held that morning, is not missing from it
    assert info["held_not_shown"] == [{"close": days[3], "delta": TECH, "material": True}]
    msg = problems(info)
    assert len(msg) == 2 and "3 close(s) where the stop-loss check found a position left out" in msg[0]
    assert "NOT added: 2026-12-28 (+8,774), 2026-12-29 (+8,774), 2026-12-30 (+8,774)" in msg[0]
    assert "held as not tradable that morning is not missing from the closing mark" in msg[1]
    assert "2026-12-31 (+8,774)" in msg[1]
    # ... also read against closes the broker has since moved by cents (the ledger not caught up yet)
    cents = [round(v + 0.05, 2) for v in d_eq]
    out, info = apply_corrections(d_ts, cents, [], led)
    assert out == cents and [u["close"] for u in info["scanner_found"]] == days[:3]
    # a small one (under half a percent of the close) is news for ten sessions, like any small difference
    many = weekdays("2026-11-02", 14)
    t14, e14 = series([100_000.0] * 14, many)
    led14, _ = measure(t14, e14, *intraday({(d, "16:00"): 100_000.0 for d in many}), {}, None,
                       seen(many[1], {"SMAL": 300.0}, 100_000.0))
    assert led14[many[0]]["checked"] == {"SMAL": 300.0} and led14[many[0]]["kind"] == "clean"
    assert apply_corrections(t14, e14, [], led14)[1]["scanner_found"] == []
    assert apply_corrections(t14[:5], e14[:5], [], led14)[1]["scanner_found"] == [
        {"close": many[0], "delta": 300.0, "material": False}]
    # a reviewed entry puts a close right — and the file is not believed blindly either: that it
    # differs from the close's own mark is said for as long as it does
    f = [{"close": d, "raw_equity": v, "usd": TECH, "symbols": tech} for d, v in zip(days[:3], d_eq)]
    out, info = apply_corrections(d_ts, d_eq, f, led)
    assert out == [round(v + TECH, 2) for v in d_eq[:3]] + [d_eq[3]]
    assert info["scanner_found"] == [] and [u["close"] for u in info["file_differs"]] == days[:3]
    msg = problems(info)
    assert len(msg) == 2 and "3 reviewed correction(s) differ from what the broker's own closing mark shows" in msg[0]
    assert "2026-12-28 (reviewed 8,774, mark 5)" in msg[0] and "2026-12-31 (+8,774)" in msg[1]
    # through the wiring: said once, not a second time by the morning's cross-check
    monkeypatch.setattr(el, "load_file_entries", lambda name, path=None: ([], None))
    s, ts_ms, raw, mc = slot_inputs()
    flat = {"timestamp": [ts(session_date(t), 13 if session_date(t) == "2026-12-24" else 16) for t in ts_ms[-5:]],
            "equity": [v + 5.0 for v in raw[-5:]]}
    eq, info = correct_series(mc, ts_ms, raw, state=scanner_state(s), fetch_intraday=Reads(flat))
    assert eq == raw and info["scanner_found"] == [{"close": "2026-12-29", "delta": 8774.09, "material": True}]
    assert "scanner_disagrees" not in info and len(problems(info)) == 1


def test_a_name_from_the_close_next_door_must_be_the_difference():
    """Frozen for one close only (12-30: $9,400, paid before the next
    open), and on 12-31 a different position worth $9,000 goes inactive.
    The 12-30 close is not "explained" by its neighbour's name: it stays
    as the broker has it, reported."""
    left = [0, 0, 9_400.0, 9_000.0, 9_000.0, 9_000.0]
    found = [{}, {}, None, M9, M9, M9]                       # 12-31 morning: cash it cannot explain
    out, info, led = run(left, found)
    assert led[WEEK[2]]["kind"] == "unexplained" and led[WEEK[3]]["symbols"] == M9
    assert out == [v - (o if k == 2 else 0) for k, (v, o) in enumerate(zip(TRUE, left))]
    msg = problems(info)
    assert len(msg) == 1 and "NOT added: 2026-12-30 (+9,408)" in msg[0]
    # the same position continuing (same value) IS carried back
    left2 = [0, 0, 9_000.0, 9_000.0, 9_000.0, 9_000.0]
    out, info, led = run(left2, found)
    assert out == TRUE and not problems(info)


def test_a_verdict_survives_a_restatement_inside_the_clean_band():
    """What a close was found to leave out does not depend on the cents the
    broker moves it by afterwards — whichever way it was found."""
    t, e = series([100_000.0, 85_000.0], D[:2])
    it, ie = intraday({(D[0], "16:00"): 100_000.0, (D[1], "16:00"): 100_000.0})
    # found by the stop-loss check for this close; the mark shows $5,000 more than the position
    led, _ = measure(t, e, it, ie, {}, None, seen(D[2], MRGR, 85_000.0))
    assert led[D[1]]["symbols"] == MRGR
    for cents in (0.05, -0.03, 100.0, -100.0):
        e2 = [100_000.0, round(85_000.0 + cents, 2)]
        again, changed = measure(t, e2, None, None, led, None, None)
        assert changed and again[D[1]] == dict(led[D[1]], daily=e2[1]), cents
        for ledger in (led, again):                          # the reader agrees before and after
            out, info = apply_corrections(t, e2, [], ledger)
            assert out == [100_000.0, round(e2[1] + 10_000.0, 2)], cents
            assert info["unexplained"] == [{"close": D[1], "delta": round(5_000.0 - cents, 2), "material": True}]
    # found complete by the scanner (cash left after 16:00): that, too, stays with the close
    led, _ = measure(t, e, it, ie, {}, None, seen(D[2], {}, 85_000.0, consistent=True))
    assert led[D[1]]["kind"] == "unexplained" and led[D[1]]["checked"] == {}
    again, changed = measure(t, [100_000.0, 85_000.05], None, None, led, None, None)
    assert changed and again[D[1]] == dict(led[D[1]], daily=85_000.05)
    for ledger in (led, again):
        out, info = apply_corrections(t, [100_000.0, 85_000.05], [], ledger)
        assert out == [100_000.0, 85_000.05]
        assert info["unexplained"] == [{"close": D[1], "delta": 14_999.95, "material": True}]
    # a position taken from the morning's holdings at the edge of its 5%: a restatement inside the
    # clean band does not push it out (decided afresh, $530 short of $10,000 would not fit)
    t3, e3 = series([100_000.0, 90_430.0], D[:2])
    led3, _ = measure(t3, e3, it, ie, {}, None, seen(D[1], MRGR))
    assert led3[D[1]]["symbols"] == MRGR and "checked" not in led3[D[1]]
    again, changed = measure(t3, [100_000.0, 90_530.0], None, None, led3, None, None)
    assert changed and again[D[1]] == dict(led3[D[1]], daily=90_530.0)
    assert measure(t3, [100_000.0, 90_530.0], it, ie, {}, None, seen(D[1], MRGR))[0][D[1]]["kind"] == "unexplained"
    # moved by more than the band, the close is decided again: down — the position still stands,
    # the rest is said; up by the position — the broker put it back, nothing is added
    led, _ = measure(t, e, it, ie, {}, None, seen(D[2], MRGR, 85_000.0))
    down, _ = measure(t, [100_000.0, 84_000.0], None, None, led, None, None)
    assert down[D[1]]["symbols"] == MRGR and down[D[1]]["daily"] == 84_000.0
    assert "checked" in led[D[1]] and "checked" not in down[D[1]]       # the check was about the other number
    up, _ = measure(t, [100_000.0, 95_000.0], None, None, led, None, None)
    assert up[D[1]]["kind"] == "unexplained" and up[D[1]]["usd"] == 0.0     # $5,000 left, no longer the position
    # ... and the reader decides the same before the ledger has caught up
    assert apply_corrections(t, [100_000.0, 84_000.0], [], led)[0] == [100_000.0, 94_000.0]
    assert apply_corrections(t, [100_000.0, 95_000.0], [], led)[0] == [100_000.0, 95_000.0]


def test_a_second_position_freezing_does_not_cost_the_first_its_correction():
    """Review finding (round 2): MRGR is frozen all week; during 12-30 a
    second position ($6,000) goes inactive. That evening the difference is
    $15,000 — more than MRGR by far — and nothing at all used to be put
    back until the next morning's check (a kill bar read as breached over
    a weekend). MRGR, held as frozen that morning, stays put back; the
    $6,000 nobody can name yet is said. The next morning both are named."""
    both = {"MRGR": 9_000.0, "NEWP": 6_000.0}
    left = [9_000.0, 9_000.0, 15_000.0, 15_000.0, 15_000.0, 15_000.0]
    found = [M9, M9, both, both, both, both]
    out, info, led = run(left, found, prior=M9, upto=3)      # the evening of 12-30
    assert out == [TRUE[0], TRUE[1], TRUE[2] - 6_000.0] and led[WEEK[2]]["symbols"] == M9
    msg = problems(info)
    assert len(msg) == 1 and "NOT added: 2026-12-30 (+6,008)" in msg[0]
    out, info, led = run(left, found, prior=M9)
    assert out == TRUE and not problems(info) and info["symbols"] == ["MRGR", "NEWP"]


def test_a_closing_mark_is_read_once():
    """Review finding (round 2): a later read of the intraday history that
    shows other marks for sessions already measured — here a series that
    has stopped counting the frozen position, for every past session too —
    used to rewrite every stored measurement (XK1 read KILL again, one
    line for one close). A session's mark is read once."""
    s, ts_ms, raw, led = real_ledger("combo_v2_exp")
    tech = {"TECH": s["tech_usd"]}
    flat_ts = [ts(session_date(x), 13 if session_date(x) == "2026-12-24" else 16) for x in ts_ms[-20:]]
    flat_eq = [v + 3.0 for v in raw[-20:]]
    first = lambda L: {d: {k: v for k, v in x.items() if k != "remark"} for d, x in L.items()}
    for rec in (seen("2026-12-30", tech, raw[-1]), None):
        later, changed = measure(ts_ms, raw, flat_ts, flat_eq, led, None, rec)
        assert changed and first(later) == led               # every reading as it was taken ...
        # ... with the later number next to it where it is another number (not on the two clean days)
        assert sorted(d for d, x in later.items() if "remark" in x) == sorted(d for d in led if d >= "2026-12-03")
        assert later["2026-12-29"]["remark"] == round(raw[-1] + 3.0, 2)
        out, info = apply_corrections(ts_ms, raw, [], later)
        assert out == apply_corrections(ts_ms, raw, [], led)[0] and info["applied"] == 18
        assert len(info["mark_changed"]) == 18
        msg = problems(info)
        assert len(msg) == 1 and "18 close(s) whose closing mark reads differently now" in msg[0]
        assert "(the first reading is used): 2026-12-03 (then 86,292, now 74,377)" in msg[0]
        assert measure(ts_ms, raw, flat_ts, flat_eq, later, None, rec) == (later, False)
        assert measure(ts_ms, raw, None, None, later, None, rec) == (later, False)       # also without a read
    # the series reads as before again: nothing left to say
    back, changed = measure(ts_ms, raw, s["intraday"]["timestamp"], s["intraday"]["equity"], later, None, None)
    assert changed and back == led and not problems(apply_corrections(ts_ms, raw, [], back)[1])
    # a session not measured yet takes the mark of the read that first shows it
    t2, e2 = ts_ms + [ts("2026-12-30") * 1000], raw + [71_881.21]
    new, changed = measure(t2, e2, s["intraday"]["timestamp"] + [ts("2026-12-30", 16)],
                           s["intraday"]["equity"] + [83_796.20], led, None, None)
    assert changed and {d: v for d, v in new.items() if d != "2026-12-30"} == led
    assert new["2026-12-30"] == {"daily": 71_881.21, "mark": 83_796.20, "kind": "omitted",
                                 "usd": 11_914.99, "symbols": tech}


def test_a_first_read_that_missed_the_position_does_not_stay_for_good():
    """Review finding (confirmation pass): with marks read once, one bad
    intraday response on the evening of a close — its 16:00 mark without
    the frozen position — left that close 14% low for good, and without a
    word on its first evening (a kill bar read as breached over a
    weekend). The evening says that a position held that morning is not
    missing from the close; the stop-loss check says it IS missing; and
    once a later read of the mark agrees with the check, that read is the
    one used."""
    s, ts_ms, raw, led = real_ledger("combo_v2_exp")
    tech = {"TECH": s["tech_usd"]}
    day, daily, good = "2026-12-30", 71_881.21, 83_796.20
    t2, e2 = ts_ms + [ts(day) * 1000], raw + [daily]
    # the evening: the intraday response shows that session's mark WITHOUT the position
    l1, _ = measure(t2, e2, [ts(day, 16)], [daily + 5.0], led, None, seen(day, tech, raw[-1]))
    out, info = apply_corrections(t2, e2, [], l1)
    assert l1[day]["kind"] == "clean" and l1[day]["held"] == tech and out[-1] == daily
    assert problems(info) == ["1 close(s) where a position held as not tradable that morning is not missing "
                              "from the closing mark — paid out that day, or the mark missed it; NOT added "
                              "until the next stop-loss check settles it: 2026-12-30 (+11,915)"]
    # the next morning's check finds TECH missing from that close: said for good, still not added
    l2, _ = measure(t2, e2, None, None, l1, None, seen("2026-12-31", tech, daily))
    out, info = apply_corrections(t2, e2, [], l2)
    assert out[-1] == daily and "held" not in l2[day] and l2[day]["checked"] == tech
    assert len(problems(info)) == 1 and "stop-loss check found a position left out" in problems(info)[0]
    # the next read of the intraday history shows the mark WITH the position: it agrees with the
    # check, the first read does not — the close is put right
    l3, changed = measure(t2, e2, [ts(day, 16)], [good], l2, None, None)
    out, info = apply_corrections(t2, e2, [], l3)
    assert changed and out[-1] == pytest.approx(daily + s["tech_usd"], abs=0.005) and not problems(info)
    assert l3[day] == {"daily": daily, "mark": good, "kind": "omitted", "usd": s["tech_usd"], "symbols": tech,
                       "checked": tech, "mark_first": daily + 5.0}
    assert measure(t2, e2, [ts(day, 16)], [good], l3, None, None) == (l3, False)
    # the other order — the later read first, the check after — ends in the same place
    l2b, _ = measure(t2, e2, [ts(day, 16)], [good], l1, None, None)
    out, info = apply_corrections(t2, e2, [], l2b)
    assert l2b[day]["remark"] == good and out[-1] == daily and len(problems(info)) == 2      # held, and the mark changed
    assert measure(t2, e2, None, None, l2b, None, seen("2026-12-31", tech, daily))[0] == l3
    # the mirror case is NOT followed: a first read that showed the position, a check that found it
    # missing, and a later read without it (a series that drops it from its past)
    k1, _ = measure(t2, e2, [ts(day, 16)], [good], led, None, seen(day, tech, raw[-1]))
    k2, _ = measure(t2, e2, None, None, k1, None, seen("2026-12-31", tech, daily))
    k3, _ = measure(t2, e2, [ts(day, 16)], [daily + 5.0], k2, None, None)
    out, info = apply_corrections(t2, e2, [], k3)
    assert out[-1] == pytest.approx(daily + s["tech_usd"], abs=0.005) and k3[day]["mark"] == good
    assert problems(info) == ["1 close(s) whose closing mark reads differently now than when it was measured "
                              "(the first reading is used): 2026-12-30 (then 83,796, now 71,886)"]
    # a first read 3% too HIGH, a check that found the close complete... or TECH: the later read wins too
    h1, _ = measure(t2, e2, [ts(day, 16)], [good + 2_457.0], led, None, seen(day, tech, raw[-1]))
    h2, _ = measure(t2, e2, None, None, h1, None, seen("2026-12-31", tech, daily))
    assert any("NOT added: 2026-12-30 (+2,457)" in p_ for p_ in problems(apply_corrections(t2, e2, [], h2)[1]))
    h3, _ = measure(t2, e2, [ts(day, 16)], [good], h2, None, None)
    out, info = apply_corrections(t2, e2, [], h3)
    assert out[-1] == pytest.approx(daily + s["tech_usd"], abs=0.005) and not problems(info)


def test_a_position_named_later_explains_an_earlier_close_only_next_door():
    """Review finding (confirmation pass): cash leaves after the 12-31
    close ($1,556); the next two sessions have no closing mark; then a
    position worth $1,700 goes inactive. Looking past the two silent
    sessions made the 12-31 close "that position": +$1,700, and its line
    disappeared."""
    days = weekdays("2026-12-28", 8)
    t, e = series([90_000.0] * 3 + [88_444.0] + [90_000.0] * 2 + [88_300.0] * 2, days)
    marks = {(d, "16:00"): 90_000.0 for d in days}
    marks.pop((days[4], "16:00"))
    marks.pop((days[5], "16:00"))
    late = {"LATE": 1_700.0}
    led, _ = measure(t, e, *intraday(marks), {}, None, seen(days[7], late, 88_300.0))
    assert led[days[6]]["symbols"] == late and led[days[7]]["symbols"] == late       # found / held
    assert led[days[3]]["kind"] == "unexplained" and led[days[3]]["usd"] == 0.0
    out, info = apply_corrections(t, e, [], led)
    assert out[3] == 88_444.0 and any(f"NOT added: {days[3]} (+1,556)" in p_ for p_ in problems(info))
    # next door it IS taken (the first evening of a freeze, named by the next close)
    t2, e2 = series([90_000.0, 88_300.0, 88_300.0], days[:3])
    led, _ = measure(t2, e2, *intraday({(d, "16:00"): 90_000.0 for d in days[:3]}), {}, None,
                     seen(days[2], late))
    assert led[days[1]]["symbols"] == late and led[days[2]]["symbols"] == late


def test_a_damaged_finding_is_no_finding():
    """Review finding (round 2): a `checked` value that cannot be read
    ({"TECH": null}) was taken for "the check found the close complete"
    and the correction was dropped without a word."""
    t, e = series([100_000.0, 90_000.0], D[:2])
    for junk in ({"MRGR": None}, {"MRGR": "x"}, {"MRGR": -5}, {"": 3.0},
                 {"MRGR": 10_000.0, "X": None}, "garbage", 5, [1]):
        led = {D[1]: {"daily": 90_000.0, "mark": 100_000.0, "kind": "omitted", "usd": 10_000.0,
                      "symbols": MRGR, "checked": junk}}
        out, info = apply_corrections(t, e, [], led)
        assert out == [100_000.0, 100_000.0] and not problems(info), junk
        again, _ = measure(t, e, None, None, led, None, None)
        assert again[D[1]]["usd"] == 10_000.0 and again[D[1]]["symbols"] == MRGR, junk


def test_a_name_reaches_across_closes_nobody_measured_or_could_explain():
    """Review finding (round 2): after an outage the first sessions back
    are beyond the intraday history's reach; they cut every later close
    off from the name (all read low until the next stop-loss check). One
    close nobody could explain did the same when there was no scanner
    record."""
    days = weekdays("2026-12-01", 8)
    t, e = series([90_000.0] * 8, days)
    f = [{"close": days[0], "raw_equity": 90_000.0, "usd": 10_000.0, "symbols": MRGR}]
    it, ie = intraday({(d, "16:00"): 100_000.0 for d in days[4:]})          # days[1..3]: no closing mark
    led, _ = measure(t, e, it, ie, {}, f, None)
    assert sorted(led) == days[4:] and all(x["symbols"] == MRGR for x in led.values())
    out, info = apply_corrections(t, e, f, led)
    assert out == [100_000.0] + [90_000.0] * 3 + [100_000.0] * 4 and info["unmeasured"] == days[1:4]
    # one close with a mark 3% high in between, no scanner record: that close is not explained —
    # the ones after it still are
    marks = {(d, "16:00"): 100_000.0 for d in days[1:]}
    marks[(days[3], "16:00")] = 103_000.0
    led, _ = measure(t, e, *intraday(marks), {}, f, None)
    assert [led[d]["kind"] for d in days[1:]] == ["omitted", "omitted", "unexplained"] + ["omitted"] * 4
    # ... but a close with nothing left out ends the spell: the name does not reach past it
    e2 = e[:3] + [100_000.0] + e[4:]
    marks[(days[3], "16:00")] = 100_000.0
    led, _ = measure(t, e2, *intraday(marks), {}, f, None)
    assert [led[d]["kind"] for d in days[1:]] == ["omitted", "omitted", "clean"] + ["unexplained"] * 4
    # ... and so does a close the stop-loss check found complete, whatever its mark shows
    led, _ = measure(t, e, *intraday({(d, "16:00"): 100_000.0 for d in days[1:]}), {}, f,
                     seen(days[4], {}, 90_000.0, consistent=True))
    assert led[days[3]]["checked"] == {} and led[days[3]]["kind"] == "unexplained"
    assert [led[d]["kind"] for d in days[1:]] == ["omitted", "omitted"] + ["unexplained"] * 5


def test_more_put_back_than_the_mark_shows_is_said_and_does_not_age_out():
    """Review finding (round 2): a position held that morning is put back
    in full when the mark shows up to 5% less than its value. The close may
    then read high by the shortfall; that was listed for ten sessions only,
    with wording that said the opposite."""
    days = weekdays("2026-11-02", 14)
    t, e = series([90_000.0] * 14, days)
    marks = {(d, "16:00"): 100_000.0 for d in days}
    marks[(days[0], "16:00")] = 99_540.0                     # $460 short of MRGR's $10,000: 0.5% of the close
    marks[(days[1], "16:00")] = 99_700.0                     # $300 short: small
    led: dict = {}
    for k, d in enumerate(days):                             # each evening, MRGR held that morning
        led, _ = measure(t[:k + 1], e[:k + 1], *intraday(marks), led, None, seen(d, MRGR))
    out, info = apply_corrections(t, e, [], led)
    assert out == [100_000.0] * 14 and not info["unexplained"]
    assert info["exceeds_mark"] == [{"close": days[0], "delta": 460.0, "material": True}]
    msg = problems(info)
    assert len(msg) == 1 and "more was put back than the broker's own closing mark shows" in msg[0]
    assert f"may read high by: {days[0]} (+460)" in msg[0]
    out, info = apply_corrections(t[:5], e[:5], [], led)     # while it is recent, the small one is listed too
    assert info["exceeds_mark"] == [{"close": days[0], "delta": 460.0, "material": True},
                                    {"close": days[1], "delta": 300.0, "material": False}]


def test_reviewed_entries_that_correct_nothing_are_said(tmp_path):
    t, e = series([100_000.0, 90_000.0, 90_000.0], [D[0], D[1], D[3]])       # no close on D[2] (a holiday)
    f = [{"close": D[1], "raw_equity": 90_000.0, "usd": 10_000.0, "symbols": MRGR},
         {"close": D[2], "raw_equity": 90_000.0, "usd": 10_000.0, "symbols": MRGR},          # dated on the holiday
         {"close": "2027-03-01", "raw_equity": 90_000.0, "usd": 10_000.0, "symbols": MRGR}]  # after the history: not yet
    out, info = apply_corrections(t, e, f, {})
    assert out == [100_000.0, 100_000.0, 90_000.0] and info["file_unused"] == [D[2]]
    assert any("1 reviewed entr(ies) are dated on a day the history has no close for" in p and D[2] in p
               for p in problems(info))
    # the file check: a key written twice (JSON keeps only the last), a weekend date
    p = tmp_path / "equity_corrections.json"
    good = {"close": "2026-12-29", "raw_equity": 59056.12, "usd": 8774.09, "symbols": {"TECH": 8774.09}}
    p.write_text('{"entries": {"combo_v2": [%s], "combo_v2": [%s]}}'
                 % (json.dumps(good), json.dumps(dict(good, close="2026-12-26"))))
    msgs = validate_file(p, known_slots={"combo_v2"})
    assert len(msgs) == 2 and "key 'combo_v2' is written twice" in msgs[0]
    assert "dated 2026-12-26, which is not a trading day" in msgs[1]
    # what the reviewer says the mark showed must be a number
    p.write_text(json.dumps({"entries": {"combo_v2": [dict(good, mark_shows=8_781.22),
                                                      dict(good, close="2026-12-28", mark_shows="8,781")]}}))
    msgs = validate_file(p, known_slots={"combo_v2"})
    assert msgs == ["equity_corrections.json: 'combo_v2' entry 1: mark_shows is not a number"]


def test_the_note_says_included_once_the_position_is_paid():
    info = {"applied": 18, "usd_latest": 8774.09, "usd_max": 8774.09, "symbols": ["TECH"],
            "first_session": "2026-12-03", "last_session": "2026-12-29"}
    assert describe(info) == ("Account value includes $8,774 that the broker's daily history leaves out "
                              "(TECH; sessions 2026-12-03 to 2026-12-29).")
    assert describe(dict(info, usd_latest=0.0)) == (
        "Account value included $8,774 that the broker's daily history left out "
        "(TECH; sessions 2026-12-03 to 2026-12-29).")


# ═══════════════════ 4. wiring ══════════════════════════════════════════

class Reads:
    """A broker that serves one intraday payload and counts how often."""

    def __init__(self, payload):
        self.payload, self.n = payload, 0

    def __call__(self):
        self.n += 1
        if isinstance(self.payload, Exception):
            raise self.payload
        return self.payload


def slot_inputs(slot="combo_v2"):
    s, ts_ms, raw = real(slot)
    return s, ts_ms, raw, types.SimpleNamespace(name=slot)


def scanner_state(s, **kw):
    rec = {"date": "2026-12-30", "status": "explained", "last_equity": s["equity"][-1],
           "added": s["tech_usd"], "frozen": {"TECH": s["tech_usd"]}}
    rec.update(kw)
    return {"cutloss_anchor_check": rec}


def test_one_intraday_read_measures_stores_and_is_not_repeated(monkeypatch):
    monkeypatch.setattr(el, "load_file_entries", lambda name, path=None: ([], None))   # measurement alone
    s, ts_ms, raw, mc = slot_inputs()
    reads = Reads(s["intraday"])
    eq, info = correct_series(mc, ts_ms, raw, state=scanner_state(s), fetch_intraday=reads)
    assert reads.n == 1 and info["applied"] == 18 and info["by_source"] == {"file": 0, "measured": 18}
    assert eq[-1] == pytest.approx(59056.12 + 8774.09, abs=0.005) and not problems(info)
    stored = load_ledger("combo_v2")
    assert len(stored) == 20 and stored["2026-12-29"]["symbols"] == {"TECH": 8774.09}
    assert json.loads(el.ledger_path("combo_v2").read_text())["version"] == 1
    # everything measured: no further read, same answer — also in a new process (fresh retry memory)
    for _ in range(3):
        el._attempts.clear()
        eq2, info2 = correct_series(mc, ts_ms, raw, state=scanner_state(s), fetch_intraday=reads)
        assert eq2 == eq and reads.n == 1
    # even with no way to read the intraday history at all
    eq3, _ = correct_series(mc, ts_ms, raw, state={}, fetch_intraday=None)
    assert eq3 == eq


def test_a_new_close_is_measured_at_once_and_a_failed_read_is_not_hammered(monkeypatch):
    monkeypatch.setattr(el, "load_file_entries", lambda name, path=None: ([], None))
    s, ts_ms, raw, mc = slot_inputs()
    clock = [1000.0]
    monkeypatch.setattr(el.time, "monotonic", lambda: clock[0])
    correct_series(mc, ts_ms, raw, state=scanner_state(s), fetch_intraday=Reads(s["intraday"]))
    # the evening of 12-30: the day's close arrives; the broker's intraday read fails
    ts2 = ts_ms + [ts("2026-12-30") * 1000]
    raw2 = raw + [58_783.58]
    down = Reads(RuntimeError("504 gateway timeout"))
    eq, info = correct_series(mc, ts2, raw2, state=scanner_state(s), fetch_intraday=down)
    assert down.n == 1 and eq[-1] == 58_783.58 and info["unmeasured"] == ["2026-12-30"]
    msg = problems(info)
    assert len(msg) == 1 and "2026-12-30" in msg[0] and "504 gateway timeout" in msg[0]
    for _ in range(5):                                       # the dashboard polls every 30 s
        clock[0] += 30.0
        correct_series(mc, ts2, raw2, state=scanner_state(s), fetch_intraday=down)
    assert down.n == 1
    clock[0] += el.MEASURE_RETRY_S                           # a quarter of an hour later: once more
    marks = dict(s["intraday"])
    marks = {"timestamp": marks["timestamp"] + [ts("2026-12-30", 16)],
             "equity": marks["equity"] + [67_557.67]}        # the real 16:00 mark of 12-30
    up = Reads(marks)
    eq, info = correct_series(mc, ts2, raw2, state=scanner_state(s), fetch_intraday=up)
    assert up.n == 1 and eq[-1] == pytest.approx(58_783.58 + 8774.09, abs=0.005)
    assert info["usd_latest"] == 8774.09 and not problems(info)
    # the next close is a NEW set of unmeasured sessions: asked for at once
    ts3, raw3 = ts2 + [ts("2026-12-31") * 1000], raw2 + [59_000.0]
    marks3 = {"timestamp": marks["timestamp"] + [ts("2026-12-31", 16)], "equity": marks["equity"] + [67_780.0]}
    again = Reads(marks3)
    eq, info = correct_series(mc, ts3, raw3, state=scanner_state(s), fetch_intraday=again)
    assert again.n == 1 and eq[-1] == pytest.approx(59_000.0 + 8774.09, abs=0.005)


def test_the_reviewed_files_names_carry_into_the_closes_the_bot_measures():
    """The reviewed file ends at 12-29. The 12-30 close is the bot's own
    measurement: it is TECH because the close before it is TECH in the
    file — with no scanner record at all."""
    s, ts_ms, raw, mc = slot_inputs()
    ts2, raw2 = ts_ms + [ts("2026-12-30") * 1000], raw + [58_783.58]
    marks = {"timestamp": s["intraday"]["timestamp"] + [ts("2026-12-30", 16)],
             "equity": s["intraday"]["equity"] + [67_557.67]}
    eq, info = correct_series(mc, ts2, raw2, state={}, fetch_intraday=Reads(marks))
    assert eq[-1] == pytest.approx(58_783.58 + 8774.09, abs=0.005) and not problems(info)
    assert info["by_source"] == {"file": 18, "measured": 1} and info["symbols"] == ["TECH"]
    assert load_ledger("combo_v2")["2026-12-30"] == {"daily": 58783.58, "mark": 67557.67, "kind": "omitted",
                                                     "usd": 8774.09, "symbols": {"TECH": 8774.09}}


def test_a_session_missed_in_the_middle_is_asked_for_too(monkeypatch):
    """The ledger holds the latest close but lost one a week back (a read
    that failed, a file restored from an older copy): that session alone
    triggers the intraday read."""
    monkeypatch.setattr(el, "load_file_entries", lambda name, path=None: ([], None))
    s, ts_ms, raw, mc = slot_inputs()
    correct_series(mc, ts_ms, raw, state=scanner_state(s), fetch_intraday=Reads(s["intraday"]))
    led = load_ledger("combo_v2")
    del led["2026-12-08"]                                    # three weeks before the latest close
    assert save_ledger("combo_v2", led)
    el._attempts.clear()
    eq, info = correct_series(mc, ts_ms, raw, state=scanner_state(s), fetch_intraday=None)
    assert info["unmeasured"] == ["2026-12-08"] and info["applied"] == 17      # said, while it cannot be read
    reads = Reads(s["intraday"])
    eq, info = correct_series(mc, ts_ms, raw, state=scanner_state(s), fetch_intraday=reads)
    assert reads.n == 1 and info["applied"] == 18 and not problems(info)
    assert load_ledger("combo_v2")["2026-12-08"]["usd"] == 8774.09
    # a session further back than the read window is not asked for again and again
    led = load_ledger("combo_v2")
    del led["2026-12-01"]
    save_ledger("combo_v2", led)
    el._attempts.clear()
    monkeypatch.setattr(el, "MEASURE_WINDOW_DAYS", 27)       # 12-01 is 28 days before 12-29
    old = Reads(s["intraday"])
    correct_series(mc, ts_ms, raw, state=scanner_state(s), fetch_intraday=old)
    assert old.n == 0
    monkeypatch.setattr(el, "MEASURE_WINDOW_DAYS", 28)
    correct_series(mc, ts_ms, raw, state=scanner_state(s), fetch_intraday=old)
    assert old.n == 1 and "2026-12-01" in load_ledger("combo_v2")


def test_scanner_names_the_position_and_its_own_check_is_compared(monkeypatch):
    monkeypatch.setattr(el, "load_file_entries", lambda name, path=None: ([], None))
    s, ts_ms, raw, mc = slot_inputs()
    # no scanner record, nothing reviewed: eighteen differences nobody can name — said, not added
    eq, info = correct_series(mc, ts_ms, raw, state={}, fetch_intraday=Reads(s["intraday"]))
    assert eq == raw and info["applied"] == 0 and len(info["unexplained"]) == 18
    assert any("18 close(s) read well below" in p for p in problems(info))
    # the scanner's record names TECH for the 12-29 close: the stored readings take the name
    eq, info = correct_series(mc, ts_ms, raw, state=scanner_state(s), fetch_intraday=None)
    assert info["applied"] == 18 and info["symbols"] == ["TECH"] and eq[-1] == pytest.approx(67830.21, abs=0.005)
    assert "scanner_disagrees" not in info and not problems(info)
    assert load_ledger("combo_v2")["2026-12-03"]["symbols"] == {"TECH": 8774.09}
    # a record whose last_equity is another close's (stale) is not about the 12-29 close: no name from it
    save_ledger("combo_v2", {})
    el._attempts.clear()
    eq, info = correct_series(mc, ts_ms, raw, state=scanner_state(s, last_equity=s["equity"][-2]),
                              fetch_intraday=Reads(s["intraday"]))
    assert info["applied"] == 0 and len(info["unexplained"]) == 18
    eq, info = correct_series(mc, ts_ms, raw, state=scanner_state(s), fetch_intraday=None)
    assert info["applied"] == 18
    # the stop-loss check and the closing mark disagree about the same close: said
    eq, info = correct_series(mc, ts_ms, raw, state=scanner_state(s, added=7266.59), fetch_intraday=None)
    assert info["scanner_disagrees"] == {"close": "2026-12-29", "series": 8774.09, "scanner": 7266.59}
    assert any("stop-loss check added $7,267" in p and "$8,774" in p for p in problems(info))
    eq, info = correct_series(mc, ts_ms, raw, state=scanner_state(s, status="consistent", added=0.0),
                              fetch_intraday=None)
    assert info["scanner_disagrees"]["scanner"] == 0.0
    # a check that reached no verdict, or one about a close this history does not show, says nothing
    for state in (scanner_state(s, status="unexplained", added=0.0), scanner_state(s, last_equity=12345.67),
                  {"cutloss_anchor_check": "garbage"}, {"cutloss_anchor_check": {"status": "explained"}}):
        assert "scanner_disagrees" not in correct_series(mc, ts_ms, raw, state=state, fetch_intraday=None)[1]


def test_a_ledger_that_cannot_be_read_is_not_overwritten_with_less(monkeypatch):
    """Review finding (round 2): one failed read of a healthy ledger file
    (too many open files, an I/O error) was taken for "no ledger"; the
    file was then rewritten with what the intraday history still reaches —
    20 sessions became 11."""
    monkeypatch.setattr(el, "load_file_entries", lambda name, path=None: ([], None))
    s, ts_ms, raw, mc = slot_inputs()
    correct_series(mc, ts_ms, raw, state=scanner_state(s), fetch_intraday=Reads(s["intraday"]))
    before = el.ledger_path("combo_v2").read_text()
    assert len(load_ledger("combo_v2")) == 20
    cut = ts("2026-12-14", 9)                                # the intraday history now reaches 11 sessions back
    short = {"timestamp": [x for x in s["intraday"]["timestamp"] if x >= cut],
             "equity": [v for x, v in zip(s["intraday"]["timestamp"], s["intraday"]["equity"]) if x >= cut]}
    real_read = el._read_ledger
    monkeypatch.setattr(el, "_read_ledger", lambda name: ({}, "OSError: [Errno 24] Too many open files"))
    el._attempts.clear()
    eq, info = correct_series(mc, ts_ms, raw, state=scanner_state(s), fetch_intraday=Reads(short))
    assert el.ledger_path("combo_v2").read_text() == before  # not touched
    assert info["applied"] == 11 and "Too many open files" in info["ledger_error"]
    assert any("stored measurements could not be read" in p for p in problems(info))
    monkeypatch.setattr(el, "_read_ledger", real_read)       # readable again: nothing was lost
    eq, info = correct_series(mc, ts_ms, raw, state=scanner_state(s), fetch_intraday=None)
    assert info["applied"] == 18 and not problems(info) and len(load_ledger("combo_v2")) == 20
    assert el.ledger_path("combo_v2").read_text() == before
    # a file that is there but is not a ledger (truncated by a crash) is written anew
    el.ledger_path("combo_v2").write_text('{"version": 1, "closes": {"2026-12-0')
    el._attempts.clear()
    eq, info = correct_series(mc, ts_ms, raw, state=scanner_state(s), fetch_intraday=Reads(s["intraday"]))
    assert info["applied"] == 18 and "ledger_error" not in info and len(load_ledger("combo_v2")) == 20


def test_readings_that_could_not_be_stored_are_kept_in_memory(monkeypatch, tmp_path):
    """Review finding (round 2): with a ledger directory that cannot be
    written the series was corrected on the call that read the intraday
    history and raw for the next quarter of an hour, over and over."""
    monkeypatch.setattr(el, "load_file_entries", lambda name, path=None: ([], None))
    blocker = tmp_path / "blocked"
    blocker.write_text("a file where the directory should be")
    monkeypatch.setattr(el, "LEDGER_DIR", blocker)
    s, ts_ms, raw, mc = slot_inputs()
    reads = Reads(s["intraday"])
    for _ in range(4):
        eq, info = correct_series(mc, ts_ms, raw, state=scanner_state(s), fetch_intraday=reads)
        assert info["applied"] == 18 and eq[-1] == pytest.approx(67830.21, abs=0.005)
        assert len(problems(info)) == 1 and "stored measurements could not be read" in problems(info)[0]
    assert reads.n == 1 and load_ledger("combo_v2") == {}
    # a probe that must not write neither uses nor fills that memory
    el._memory.clear()
    eq, info = correct_series(mc, ts_ms, raw, state=scanner_state(s), fetch_intraday=None, persist=False)
    assert info["applied"] == 0 and el._memory == {}
    el._attempts.clear()
    eq, info = correct_series(mc, ts_ms, raw, state=scanner_state(s), fetch_intraday=Reads(s["intraday"]),
                              persist=False)
    assert info["applied"] == 18 and el._memory == {}


def test_what_could_not_be_stored_is_not_undone_by_the_older_file(monkeypatch):
    """Review finding (confirmation pass): with a ledger that can be read
    but no longer written, the stale file won over what the process had
    in memory: the stop-loss check's finding for a close was lost as soon
    as the scanner's record moved on."""
    monkeypatch.setattr(el, "load_file_entries", lambda name, path=None: ([], None))
    s, ts_ms, raw, mc = slot_inputs()
    correct_series(mc, ts_ms, raw, state=scanner_state(s), fetch_intraday=Reads(s["intraday"]))
    # the evening of 12-30, no scanner record at hand, a mark $2,000 too high: not explained — stored
    ts2, raw2 = ts_ms + [ts("2026-12-30") * 1000], raw + [58_783.58]
    marks = {"timestamp": s["intraday"]["timestamp"] + [ts("2026-12-30", 16)],
             "equity": s["intraday"]["equity"] + [69_557.67]}
    eq, info = correct_series(mc, ts2, raw2, state={}, fetch_intraday=Reads(marks))
    assert eq[-1] == 58_783.58 and load_ledger("combo_v2")["2026-12-30"]["kind"] == "unexplained"
    # from here on the volume cannot be written. The next morning's check finds TECH missing from
    # that close: put right — in memory
    monkeypatch.setattr(el, "save_ledger", lambda name, closes: False)
    morning_after = scanner_state(s, date="2026-12-31", last_equity=58_783.58)
    eq, info = correct_series(mc, ts2, raw2, state=morning_after, fetch_intraday=None)
    assert eq[-1] == pytest.approx(58_783.58 + 8774.09, abs=0.005)
    assert load_ledger("combo_v2")["2026-12-30"]["kind"] == "unexplained"       # the file is behind
    # ... and it stays right when the scanner's record has moved on
    for state in ({}, scanner_state(s, date="2027-01-04", last_equity=12_345.0)):
        eq, info = correct_series(mc, ts2, raw2, state=state, fetch_intraday=None)
        assert eq[-1] == pytest.approx(58_783.58 + 8774.09, abs=0.005), state
    # writable again: the file catches up and the memory is let go
    monkeypatch.undo()
    monkeypatch.setattr(el, "load_file_entries", lambda name, path=None: ([], None))
    eq, info = correct_series(mc, ts2, raw2, state={}, fetch_intraday=None)
    assert eq[-1] == pytest.approx(58_783.58 + 8774.09, abs=0.005) and el._memory == {}
    assert load_ledger("combo_v2")["2026-12-30"]["checked"] == {"TECH": 8774.09}


def test_a_session_the_broker_has_no_mark_for_is_not_asked_for_every_quarter_hour(monkeypatch):
    monkeypatch.setattr(el, "load_file_entries", lambda name, path=None: ([], None))
    s, ts_ms, raw, mc = slot_inputs()
    clock = [1000.0]
    monkeypatch.setattr(el.time, "monotonic", lambda: clock[0])
    drop = ts("2026-12-22", 16)                              # the broker never serves this closing mark
    holed = {"timestamp": [x for x in s["intraday"]["timestamp"] if x != drop],
             "equity": [v for x, v in zip(s["intraday"]["timestamp"], s["intraday"]["equity"]) if x != drop]}
    reads = Reads(holed)
    call = lambda: correct_series(mc, ts_ms, raw, state=scanner_state(s), fetch_intraday=reads)
    eq, info = call()
    assert reads.n == 1 and info["unmeasured"] == ["2026-12-22"]
    call()
    assert reads.n == 2                                      # the set of open sessions changed: once more
    for _ in range(3):                                       # the read worked; that mark is simply not there
        clock[0] += el.MEASURE_RETRY_S
        call()
    assert reads.n == 2
    clock[0] += el.MEASURE_RETRY_S                           # an hour after the last read: once more
    call()
    assert reads.n == 3 and el.MEASURE_UNSERVED_RETRY_S == 4 * el.MEASURE_RETRY_S


def test_correct_series_never_raises(monkeypatch, tmp_path):
    s, ts_ms, raw, mc = slot_inputs()

    def broken(name, path=None):
        raise RuntimeError("disk")

    monkeypatch.setattr(el, "load_file_entries", broken)
    out, info = correct_series(mc, ts_ms, raw, state={}, fetch_intraday=Reads(s["intraday"]))
    assert out == raw and info["applied"] == 0 and "disk" in info["error"] and not any(info["usd"])
    assert any("broker's series as is" in p for p in problems(info))
    monkeypatch.undo()
    monkeypatch.setattr(el, "LEDGER_DIR", tmp_path / "equity_ledger")
    # a slot object without a state file path, state not given
    out, info = correct_series(types.SimpleNamespace(name="nope"), ts_ms, raw)
    assert out == raw and "error" in info
    # state that is not a dict; a broker answering nonsense
    for state, fetch in (("garbage", Reads(s["intraday"])), ({}, Reads("nonsense")), ({}, Reads(None)),
                         ({}, Reads({"timestamp": "x", "equity": 5}))):
        el._attempts.clear()
        out, info = correct_series(mc, ts_ms, raw, state=state, fetch_intraday=fetch)
        assert len(out) == len(raw) and "error" not in info
    # the ledger cannot be written: the answer is still right, just not kept
    blocker = tmp_path / "blocked"
    blocker.write_text("a file where the directory should be")
    monkeypatch.setattr(el, "LEDGER_DIR", blocker)
    monkeypatch.setattr(el, "load_file_entries", lambda name, path=None: ([], None))
    el._attempts.clear()
    out, info = correct_series(mc, ts_ms, raw, state=scanner_state(s), fetch_intraday=Reads(s["intraday"]))
    assert info["applied"] == 18 and load_ledger("combo_v2") == {}
    assert save_ledger("combo_v2", {}) is False


def test_missing_or_broken_file_falls_back_to_the_measurements(tmp_path, monkeypatch):
    entries, err = load_file_entries("combo_v2", tmp_path / "nope.json")
    assert entries == [] and "unreadable" in err
    bad = tmp_path / "equity_corrections.json"
    bad.write_text("{not json")
    assert load_file_entries("combo_v2", bad)[1].startswith("equity_corrections.json unreadable")
    bad.write_text(json.dumps({"entries": {"combo_v2": [{"close": "2026-12-29"}, "junk"], "x": "y"}}))
    os.utime(bad, (1, 1))                                   # a new mtime: the old parse must not be served
    entries, err = load_file_entries("combo_v2", bad)
    assert err is None and entries == [{"close": "2026-12-29"}, "junk"]
    assert load_file_entries("combo_v2_exp", bad) == ([], None) and load_file_entries(None, bad) == ([], None)
    # the error reaches the info block and the warnings; the measurements still apply
    s, ts_ms, raw, mc = slot_inputs()
    monkeypatch.setattr(el, "FILE_PATH", tmp_path / "gone.json")
    out, info = correct_series(mc, ts_ms, raw, state=scanner_state(s), fetch_intraday=Reads(s["intraday"]))
    assert info["applied"] == 18 and "unreadable" in info["file_error"]
    assert any("reviewed corrections not applied" in p for p in problems(info))


def test_validate_file_catches_what_would_silently_drop_a_correction(tmp_path):
    p = tmp_path / "equity_corrections.json"
    good = {"close": "2026-12-29", "raw_equity": 59056.12, "usd": 8774.09, "symbols": {"TECH": 8774.09}}
    p.write_text(json.dumps({"entries": {"combo_v2": [good, dict(good, close="2026-12-30", usd=0, symbols={})]}}))
    assert validate_file(p, known_slots={"combo_v2"}) == []
    p.write_text(json.dumps({"entries": {
        "combo_v3": [good],                                             # a slot nobody runs
        "combo_v2": [good, good,                                        # the same close twice
                     dict(good, close="2026-12-3"), dict(good, close="2026-12-28", usd="8,774.09"),
                     dict(good, close="2026-12-24", raw_equity=0)],
        "combo_v2_exp": "not a list"}}))
    msgs = validate_file(p, known_slots={"combo_v2", "combo_v2_exp"})
    assert len(msgs) == 6
    assert any("'combo_v3' is not a slot" in m for m in msgs)
    assert any("two entries for 2026-12-29" in m for m in msgs)
    assert sum("cannot be used" in m for m in msgs) == 3 and any("not a list" in m for m in msgs)
    p.write_text("[]")
    assert validate_file(p)[0].startswith("equity_corrections.json unreadable")


def test_invariant_sweep_checks_the_pin_and_the_entries(tmp_path, monkeypatch):
    import core.invariants as inv
    good = tmp_path / "equity_corrections.json"
    good.write_text(json.dumps({"version": 1, "entries": {}}) + "\n")
    sha = hashlib.sha256(good.read_bytes()).hexdigest()
    man = tmp_path / "spec_manifest.json"
    man.write_text(json.dumps({"files": {"equity_corrections.json": sha}}))
    monkeypatch.setattr(inv, "MANIFEST_PATH", man)
    monkeypatch.setattr(inv, "STATUS_PATH", tmp_path / "status.json")
    hits = lambda: [f for f in inv.run_invariant_checks()["failures"] if "equity_corrections" in f]
    assert hits() == []
    good.write_text(json.dumps({"version": 1, "entries": {"combo_v2": [{"close": "x"}]}}) + "\n")
    msgs = hits()                                             # edited: the pin AND the entry
    assert any("!= manifest" in m for m in msgs) and any("cannot be used" in m for m in msgs)
    good.unlink()                                             # not in the image
    assert any("missing" in m for m in hits())
    man.write_text(json.dumps({"files": ["equity_corrections.json"]}))      # a damaged manifest
    res = inv.run_invariant_checks()
    assert any("'files' is not an object" in f for f in res["failures"])


# ═══════════════════ profit / loss arrays ═══════════════════════════════

def window_usd(name: str):
    """The amounts for the primary's real window, taken from its full
    corrected series — as the dashboard does."""
    s, ts_ms, raw, led = real_ledger("combo_v2")
    _eq, info = apply_corrections(ts_ms, raw, [], led)
    by = {session_date(t): u for t, u in zip(ts_ms, info["usd"])}
    days = [session_date(t) for t in ts_ms]
    w = FIXTURE["windows"][name]
    usd = [by[session_date(t)] for t in w["timestamps"]]
    prev = by[days[days.index(session_date(w["timestamps"][0])) - 1]]
    return w, usd, prev


def test_window_inside_the_spell_keeps_dollars_and_fixes_the_percentages():
    """The primary's real 1-week window (three closes, all inside the
    spell): a constant level shift leaves each day's dollar P&L alone;
    the percentages and the base are measured on the true account value."""
    w, usd, prev = window_usd("1W")
    assert usd == [TECH] * 3 and prev == TECH
    pl, plp, base = correct_profit_loss(w["equity"], usd, w["profit_loss"],
                                        w["profit_loss_pct"], prev, w["base_value"])
    assert pl == w["profit_loss"]
    assert base == pytest.approx(w["base_value"] + TECH, abs=0.005)
    for i, (p, x) in enumerate(zip(pl, plp)):
        before = (w["equity"][i - 1] if i else w["base_value"]) + TECH
        assert x == pytest.approx(p / before, abs=5e-5)
    assert w["profit_loss_pct"][-1] == 0.0095 and plp[-1] == 0.0083


def test_window_across_the_start_of_the_spell_fixes_the_one_false_day():
    """The primary's real 1-month window: on 2026-12-03 the broker's
    series lost $6,705.54 in a day; the account gained $2,068.55."""
    w, usd, prev = window_usd("1M")
    assert prev == 0.0
    pl, plp, base = correct_profit_loss(w["equity"], usd, w["profit_loss"],
                                        w["profit_loss_pct"], prev, w["base_value"])
    days = [session_date(t) for t in w["timestamps"]]
    k = days.index("2026-12-03")
    assert w["profit_loss"][k] == pytest.approx(-6705.54, abs=0.01)
    assert pl[k] == pytest.approx(2068.55, abs=0.01)
    assert plp[k] == pytest.approx(2068.55 / w["equity"][k - 1], abs=5e-5)
    assert [p for i, p in enumerate(pl) if i != k] == [p for i, p in enumerate(w["profit_loss"]) if i != k]
    assert plp[:k] == w["profit_loss_pct"][:k] and base == w["base_value"]
    eq = [round(v + u, 2) for v, u in zip(w["equity"], usd)]
    for i in range(1, len(eq)):
        assert pl[i] == pytest.approx(eq[i] - eq[i - 1], abs=0.011)


def test_window_starting_right_after_the_spell():
    """First point: the close the cash arrived in. Its P&L is measured
    against the corrected close before the window."""
    pl, plp, base = correct_profit_loss([67_800.0, 68_000.0], [0.0, 0.0], [8800.0, 200.0],
                                        [0.1492, 0.0029], 8774.09, 59_000.0)
    assert pl == [25.91, 200.0] and base == 67_774.09
    assert plp == [round(25.91 / 67_774.09, 4), 0.0029]
    # nothing before, nothing inside: returned as it came
    assert correct_profit_loss([1.0, 2.0], [0.0, 0.0], [0.5, 1.0], [0.1, 1.0], 0.0, 0.5) == ([0.5, 1.0], [0.1, 1.0], 0.5)


# ═══════════════════ 5. the dashboard ═══════════════════════════════════

@pytest.fixture(scope="module")
def dash():
    import dashboard
    return dashboard


@pytest.fixture
def client(dash):
    dash.app.config["TESTING"] = True
    with dash.app.test_client() as c:
        yield c


class FakeAlpaca:
    """The three real accounts, as the dashboard would read them."""

    def __init__(self):
        self.calls: list[str] = []
        self.windows: dict = {}
        self.daily: dict = {n: (list(FIXTURE["slots"][n]["timestamps"]), list(FIXTURE["slots"][n]["equity"]))
                            for n in SLOTS}
        self.intraday: dict = {n: dict(FIXTURE["slots"][n]["intraday"]) for n in SLOTS}
        self.intraday_down = False
        self.down = False

    def __call__(self, method, path, mc, logger=None, **kw):
        self.calls.append(f"{mc.name} {path}")
        if self.down:
            raise RuntimeError("broker unreachable")
        if path == INTRADAY_PATH:
            if self.intraday_down:
                raise RuntimeError("intraday history unavailable")
            return self.intraday[mc.name]
        if "portfolio/history" in path:
            period = path.split("period=")[1].split("&")[0]
            if period in self.windows:
                w = self.windows[period]
                return {"timestamp": w["timestamps"], "equity": w["equity"],
                        "profit_loss": w["profit_loss"], "profit_loss_pct": w["profit_loss_pct"],
                        "base_value": w["base_value"]}
            t, e = self.daily[mc.name]
            return {"timestamp": t, "equity": e, "profit_loss": [], "profit_loss_pct": [],
                    "base_value": 100000.0}
        raise AssertionError(f"unexpected call {path}")

    def n(self, what: str) -> int:
        return sum(1 for c in self.calls if what in c)


@pytest.fixture
def wired(dash, monkeypatch):
    """The dashboard against the three real histories. Slot state: the
    forward-test start, the protocol binding and today's scanner record."""
    fake = FakeAlpaca()
    mcs = {n: types.SimpleNamespace(name=n, target_leverage=2.0) for n in SLOTS}
    states = {n: dict(scanner_state(FIXTURE["slots"][n]),
                      forward_test_start=FIXTURE["slots"][n]["forward_test_start"],
                      protocol_sha256=load_protocol_for(n)["_sha256"], history=[])
              for n in SLOTS}
    monkeypatch.setattr(dash, "_get_model_config", lambda name: mcs.get(name))
    monkeypatch.setattr(dash.pipeline, "get_active_models", lambda: list(mcs.values()))
    monkeypatch.setattr(dash.pipeline, "alpaca_request", fake)
    monkeypatch.setattr(dash, "_load_model_state", lambda name: states.get(name, {}))
    monkeypatch.setattr(dash, "_alpaca_bars_with_fallback", lambda *a, **kw: (None, None))
    import core.tracking as tracking_mod
    monkeypatch.setattr(tracking_mod, "get_backtest_reference", lambda mc: dict(REF))
    saved = dict(dash._series_info)
    dash._series_info.clear()
    dash._series_refresh_started.clear()
    dash._series_refetched.clear()
    with dash._cache_lock:
        dash._api_cache.clear()
    yield types.SimpleNamespace(fake=fake, mcs=mcs, states=states)
    dash._series_info.clear()
    dash._series_info.update(saved)
    dash._series_refresh_started.clear()
    with dash._cache_lock:
        dash._api_cache.clear()


@pytest.fixture
def no_file(monkeypatch):
    """Nothing reviewed: the dashboard has only what it measures."""
    monkeypatch.setattr(el, "load_file_entries", lambda name, path=None: ([], None))


def test_shared_history_fetch_measures_once_and_returns_the_corrected_closes(dash, wired, no_file):
    lg = logging.getLogger("t")
    ts_ms, eq = dash._fetch_equity_history(wired.mcs["combo_v2"], lg)
    s = FIXTURE["slots"]["combo_v2"]
    assert eq[-1] == pytest.approx(59056.12 + 8774.09, abs=0.005) and len(eq) == len(ts_ms) == 177
    assert eq[-19] == s["equity"][-19]                       # 2026-12-02: the last clean close
    both = dash._fetch_equity_series(wired.mcs["combo_v2"], lg)
    assert both["equity"] == eq and both["equity_raw"][-1] == 59056.12
    assert both["correction"]["applied"] == 18 and both["correction"]["by_source"]["measured"] == 18
    info, _at = dash._series_info["combo_v2"]
    assert info["applied"] == 18 and info["usd_latest"] == 8774.09
    assert wired.fake.n(INTRADAY_PATH) == 1                  # two fetches, one measurement
    assert len(load_ledger("combo_v2")) == 20


def test_tracking_payload_scores_the_corrected_series_and_carries_the_raw(dash, wired, no_file):
    tr = dash._tracking_payload("combo_v2_process")
    assert tr["status"] == "ok"
    assert tr["max_drawdown_pct"] == pytest.approx(-35.93, abs=0.01)
    assert tr["cum_return_pct"] == pytest.approx(-5.49, abs=0.01)   # from the 07-24 close
    assert tr["equity_start"] == 96367.71 and tr["as_of"] == "2026-12-29"
    assert tr["equity_last"] == pytest.approx(91077.23, abs=0.005)
    assert tr["raw_series"]["max_drawdown_pct"] == pytest.approx(-49.86, abs=0.01)
    assert tr["raw_series"]["equity_last"] == 71785.64
    assert "TECH" in tr["series_note"] and "$19,292" in tr["series_note"]
    assert tr["series_correction"]["applied"] == 18 and "usd" not in tr["series_correction"]
    assert "series_problems" not in tr


def test_tracking_route_fetches_spy_from_before_the_start_date(dash, wired, no_file, monkeypatch):
    """The scorer measures from the last close BEFORE the start date, so the
    SPY bars must reach back before it too — or SPY's window would begin a
    day after the account's (2027-01-01)."""
    asked = {}

    class Resp:
        status_code = 200

        def json(self):
            return {"bars": [{"t": "2026-07-23T04:00:00Z", "c": 498.0},
                             {"t": "2026-07-24T04:00:00Z", "c": 500.0},
                             {"t": "2026-07-27T04:00:00Z", "c": 490.0},
                             {"t": "2026-12-29T05:00:00Z", "c": 510.0}]}

    def bars(mc, path, params, logger=None):
        asked.update(params, path=path)
        return Resp(), "sip"

    monkeypatch.setattr(dash, "_alpaca_bars_with_fallback", bars)
    tr = dash._tracking_payload("combo_v2_process")           # started Mon 2026-07-27
    assert asked["start"] == "2026-07-17" and asked["path"] == "v2/stocks/SPY/bars"
    assert tr["spy"]["cum_return_pct"] == pytest.approx(2.0, abs=1e-4)      # from Friday's 500
    assert tr["spy"]["live_minus_2x_spy_pp"] == pytest.approx(tr["cum_return_pct"] - 4.0, abs=1e-3)


def test_a_slot_with_nothing_to_correct_gets_the_payload_it_always_got(dash, wired, no_file, client):
    """Review finding: `series_correction` was attached to every payload."""
    for n in SLOTS:                                          # no frozen position anywhere
        t, e = wired.fake.daily[n]
        wired.fake.daily[n] = (t[:-18], e[:-18])             # history ends 2026-12-02
        marks = wired.fake.intraday[n]
        keep = [i for i, x in enumerate(marks["timestamp"]) if session_date(x) <= "2026-12-02"]
        wired.fake.intraday[n] = {"timestamp": [marks["timestamp"][i] for i in keep],
                                  "equity": [marks["equity"][i] for i in keep]}
    extra = {"series_note", "series_problems", "series_correction", "raw_series"}
    tr = dash._tracking_payload("combo_v2")
    assert tr["status"] == "ok" and not (extra & set(tr))
    assert load_ledger("combo_v2")["2026-12-02"]["kind"] == "clean"      # measured — and clean
    p = client.get("/api/protocol/combo_v2").get_json()
    assert not (extra & set(p))
    data = client.get("/api/compare").get_json()
    assert not any((extra | {"raw_max_drawdown_pct"}) & set(s) for s in data["slots"])
    wired.fake.windows["1M"] = dict(FIXTURE["windows"]["1M"],
                                    **{k: FIXTURE["windows"]["1M"][k][:2] for k in
                                       ("timestamps", "equity", "profit_loss", "profit_loss_pct")})
    for route in ("/api/v1/equity/combo_v2?period=1M", "/api/history/combo_v2?period=1M"):
        d = client.get(route).get_json()
        assert set(d) - {"model", "period"} == {"timestamps", "equity", "profit_loss", "profit_loss_pct", "base_value"}
        assert d["equity"] == FIXTURE["windows"]["1M"]["equity"][:2]


def test_protocol_scoreboards_read_the_true_account_value(dash, wired, client):
    for slot, kill_id, raw_dd in (("combo_v2", "K1", -43.24), ("combo_v2_exp", "XK1", -43.76),
                                  ("combo_v2_process", "PK1", -49.86)):
        r = client.get(f"/api/protocol/{slot}")
        assert r.status_code == 200
        p = r.get_json()
        row = next(c for c in p["criteria"] if c["id"] == kill_id)
        assert row["status"] == "PASS" and row["value"] == pytest.approx(SCORED[slot][1], abs=0.01)
        assert p["overall"] != "KILL" and p["binding"] == "intact"
        assert p["raw_series"]["max_drawdown_pct"] == pytest.approx(raw_dd, abs=0.01)
        assert "leaves out" in p["series_note"] and "series_problems" not in p
    # the candidate's relative legs are computed on two corrected series
    p = client.get("/api/protocol/combo_v2_exp").get_json()
    rel = next(c for c in p["criteria"] if c["id"] == "X12-REL-DD")
    assert rel["value"] == pytest.approx(-33.59 - (-33.81), abs=0.02)


def test_a_kill_caused_by_an_unmeasured_close_says_so_on_the_scoreboard(dash, wired, no_file, client):
    """Review finding: a dropped correction put KILL on the panel with no
    hint. Here the intraday history cannot be read at all: the closes are
    the broker's, XK1 reads KILL — and the payload says why it may be
    wrong."""
    wired.fake.intraday_down = True
    # one stored measurement from before the outage, so the bot knows closes are owed
    save_ledger("combo_v2_exp", {"2026-12-02": {"daily": 84931.21, "mark": 84932.88, "kind": "clean",
                                                 "usd": 0.0, "symbols": {}}})
    p = client.get("/api/protocol/combo_v2_exp").get_json()
    row = next(c for c in p["criteria"] if c["id"] == "XK1")
    assert row["status"] == "KILL" and p["overall"] == "KILL"
    assert len(p["series_problems"]) == 3
    assert "18 close(s) could not be measured and may read low" in p["series_problems"][0]
    assert "intraday history unavailable" in p["series_problems"][0]
    # the relative legs are scored against the primary: what is wrong with ITS series is said here too
    assert p["series_problems"][2].startswith("baseline combo_v2: the stop-loss check found $8,774 left out")
    assert not [x for x in client.get("/api/protocol/combo_v2").get_json()["series_problems"] if "baseline" in x]
    # ... and what IS known about the latest of them, from the stop-loss check of this morning
    assert p["series_problems"][1] == ("the stop-loss check found $11,915 left out of the close of "
                                       "2026-12-29, which has no closing-mark measurement")
    assert "series_note" not in p                            # nothing was put back
    by = {s["model"]: s for s in client.get("/api/compare").get_json()["slots"]}
    assert by["combo_v2_exp"]["series_problems"] == p["series_problems"][:2]      # its own (the baseline has its row)
    sx = FIXTURE["slots"]["combo_v2_exp"]                    # the candidate's own last 21 closes as a window
    wt, we = sx["timestamps"][-21:], sx["equity"][-21:]
    prev = [sx["equity"][-22]] + we[:-1]
    wired.fake.windows["1M"] = {"timestamps": wt, "equity": we, "base_value": prev[0],
                                "profit_loss": [round(a - b, 2) for a, b in zip(we, prev)],
                                "profit_loss_pct": [round((a - b) / b, 4) for a, b in zip(we, prev)]}
    card = client.get("/api/v1/equity/combo_v2_exp?period=1M").get_json()
    assert card["series_problems"] == p["series_problems"][:2] and "equity_raw" not in card
    assert card["equity"] == we


def test_compare_shows_corrected_figures_and_the_uncorrected_drawdowns(dash, wired, client):
    data = client.get("/api/compare").get_json()
    by = {s["model"]: s for s in data["slots"]}
    for slot in SLOTS:
        assert by[slot]["max_drawdown_pct"] == pytest.approx(SCORED[slot][1], abs=0.01)
        assert by[slot]["raw_max_drawdown_pct"] == pytest.approx(SCORED[slot][0], abs=0.01)
        assert by[slot]["protocol_overall"] != "KILL" and by[slot]["series_note"]
        assert "series_problems" not in by[slot]


@pytest.mark.parametrize("route", ["/api/v1/equity/combo_v2?period=1M", "/api/history/combo_v2?period=1M"])
@pytest.mark.parametrize("source", ["file", "measured"])
def test_history_routes_serve_corrected_arrays_with_the_raw_alongside(dash, wired, client, route, source, monkeypatch):
    if source == "measured":                                 # the path every close from 12-30 on takes
        monkeypatch.setattr(el, "load_file_entries", lambda name, path=None: ([], None))
    else:
        wired.fake.intraday_down = True                      # the file alone
    wired.fake.windows["1M"] = FIXTURE["windows"]["1M"]
    r = client.get(route)
    assert r.status_code == 200
    d = r.get_json()
    w = FIXTURE["windows"]["1M"]
    assert d["timestamps"] == w["timestamps"] and d["equity_raw"] == w["equity"]
    days = [session_date(t) for t in w["timestamps"]]
    expected = [round(v + (8774.09 if day >= "2026-12-03" else 0.0), 2)
                for day, v in zip(days, w["equity"])]        # built here, without the code under test
    assert d["equity"] == expected
    k = days.index("2026-12-03")
    assert d["profit_loss"][k] == pytest.approx(2068.55, abs=0.01)
    assert d["series_correction"]["applied"] == 18 and "TECH" in d["series_note"]
    assert d["series_correction"]["by_source"][source] == 18

    def worst(vals):
        peak, dd = vals[0], 0.0
        for v in vals:
            peak = max(peak, v)
            dd = min(dd, v / peak - 1.0)
        return dd

    assert worst(d["equity"]) == pytest.approx(-0.1211, abs=0.0005)          # the true 30-day drawdown
    assert worst(w["equity"]) == pytest.approx(-0.2243, abs=0.0005)          # what the card showed
    # the window shows each close exactly as the scoreboards' full series does
    full = dash._fetch_equity_series(wired.mcs["combo_v2"], logging.getLogger("t"))
    by = {session_date(t): v for t, v in zip(full["ts_ms"], full["equity"])}
    assert d["equity"] == [by[day] for day in days]


def test_history_route_week_window_inside_the_spell(dash, wired, client):
    wired.fake.windows["1W"] = FIXTURE["windows"]["1W"]
    d = client.get("/api/v1/equity/combo_v2?period=1W").get_json()
    w = FIXTURE["windows"]["1W"]
    assert d["equity"] == [round(v + 8774.09, 2) for v in w["equity"]]
    assert d["profit_loss"] == w["profit_loss"] and d["profit_loss_pct"][-1] == 0.0083
    assert d["base_value"] == pytest.approx(w["base_value"] + 8774.09, abs=0.005)


def test_history_route_corrects_only_a_close_that_reads_as_in_the_full_series(dash, wired, client):
    """The window and the full history are two reads of the broker. A
    close that reads a few dollars differently in the window (restated
    between them) is the same close; one that reads as another number is
    not touched — the amount was decided for another number — and that is
    said (review finding, round 2: three cents used to drop the amount
    without a word)."""
    w = {k: list(v) if isinstance(v, list) else v for k, v in FIXTURE["windows"]["1W"].items()}
    w["equity"][1] = round(w["equity"][1] + 5.0, 2)          # 12-28 differs by $5 in the window
    wired.fake.windows["1W"] = w
    d = client.get("/api/v1/equity/combo_v2?period=1W").get_json()
    assert d["equity"] == [round(v + 8774.09, 2) for v in w["equity"]] and "series_problems" not in d
    assert d["equity_raw"] == w["equity"]
    w = {k: list(v) if isinstance(v, list) else v for k, v in FIXTURE["windows"]["1W"].items()}
    w["equity"][1] = round(w["equity"][1] + 2_000.0, 2)      # ... by $2,000: another number
    wired.fake.windows["3M"] = w
    d = client.get("/api/v1/equity/combo_v2?period=3M").get_json()
    assert d["equity"] == [round(w["equity"][0] + 8774.09, 2), w["equity"][1],
                           round(w["equity"][2] + 8774.09, 2)]
    assert d["series_problems"] == ["1 close(s) of this window are not in the account's full history as the "
                                    "broker reports it and are shown uncorrected: 2026-12-28"]


def test_a_year_windows_padding_is_not_reported_as_missing_from_the_history(dash, wired, client):
    """A 1A window is padded with a synthetic $100,000 for the days before
    the account existed. Those are not closes the full history fails to
    confirm."""
    w = {k: list(v) if isinstance(v, list) else v for k, v in FIXTURE["windows"]["1W"].items()}
    for day in ("2026-01-06", "2026-01-05"):
        w["timestamps"].insert(0, ts(day))
        w["equity"].insert(0, 100_000.0)
        w["profit_loss"].insert(0, 0.0)
        w["profit_loss_pct"].insert(0, 0.0)
    wired.fake.windows["1A"] = w
    d = client.get("/api/v1/equity/combo_v2?period=1A").get_json()
    assert d["equity"][:2] == [100_000.0, 100_000.0] and "series_problems" not in d
    assert d["equity"][2:] == [round(v + 8774.09, 2) for v in FIXTURE["windows"]["1W"]["equity"]]


def test_a_window_says_so_when_the_full_history_cannot_be_read(dash, wired, client, monkeypatch):
    """Review finding (round 2): when the full-history read failed the slot
    card showed the broker's raw window (30-day return -11.6% instead of
    +1.5%) with no hint."""
    wired.fake.windows["1M"] = FIXTURE["windows"]["1M"]

    def broken(mc, logger):
        raise RuntimeError("504 gateway timeout")

    monkeypatch.setattr(dash, "_fetch_equity_series", broken)
    d = client.get("/api/v1/equity/combo_v2?period=1M").get_json()
    assert d["equity"] == FIXTURE["windows"]["1M"]["equity"] and "equity_raw" not in d
    assert d["series_problems"] == ["the account's full history could not be read just now — these figures "
                                    "are the broker's own, without what its daily closes leave out"]
    # a slot whose last read found nothing to correct and nothing wrong: its raw window IS right
    dash._series_info["combo_v2_exp"] = ({"applied": 0}, time.time())
    wired.fake.windows["1W"] = FIXTURE["windows"]["1W"]
    d = client.get("/api/v1/equity/combo_v2_exp?period=1W").get_json()
    assert "series_problems" not in d and d["equity"] == FIXTURE["windows"]["1W"]["equity"]


def test_the_minute_a_new_close_appears_the_window_is_not_served_without_it(dash, wired, client):
    """Review finding (round 2): the full series is cached for a minute. A
    window read in that minute held a close the cached series did not: it
    was shown raw (7-day return -12.7%, true +0.4%)."""
    wired.fake.windows["1W"] = FIXTURE["windows"]["1W"]
    client.get("/api/v1/equity/combo_v2?period=1W")          # the full series is now cached, ending 12-29
    t, e = wired.fake.daily["combo_v2"]
    wired.fake.daily["combo_v2"] = (t + [ts("2026-12-30")], e + [58_783.58])
    marks = wired.fake.intraday["combo_v2"]
    wired.fake.intraday["combo_v2"] = {"timestamp": marks["timestamp"] + [ts("2026-12-30", 16)],
                                       "equity": marks["equity"] + [67_557.67]}
    w = {k: list(v) if isinstance(v, list) else v for k, v in FIXTURE["windows"]["1M"].items()}
    w["timestamps"].append(ts("2026-12-30"))
    w["equity"].append(58_783.58)
    w["profit_loss"].append(round(58_783.58 - 59_056.12, 2))
    w["profit_loss_pct"].append(round((58_783.58 - 59_056.12) / 59_056.12, 4))
    wired.fake.windows["1M"] = w
    d = client.get("/api/v1/equity/combo_v2?period=1M").get_json()
    assert d["equity"][-1] == pytest.approx(58_783.58 + 8774.09, abs=0.005) and "series_problems" not in d
    assert d["profit_loss"][-1] == pytest.approx(58_783.58 - 59_056.12, abs=0.005)
    assert d["profit_loss_pct"][-1] == pytest.approx(-0.0040, abs=0.00005)
    # a window point the full history does not get (it stays ahead of it) costs ONE extra read a
    # minute, not one per request — and is said
    w2 = {k: list(v) if isinstance(v, list) else v for k, v in w.items()}
    w2["timestamps"].append(ts("2026-12-31"))
    w2["equity"].append(59_000.0)
    w2["profit_loss"].append(216.42)
    w2["profit_loss_pct"].append(0.0037)
    wired.fake.windows["3M"] = w2
    dash._series_refetched.clear()
    before = wired.fake.n("period=all")
    for _ in range(3):
        d = client.get("/api/v1/equity/combo_v2?period=3M").get_json()
        assert d["equity"][-1] == 59_000.0
        assert d["series_problems"] == ["1 close(s) of this window are not in the account's full history as the "
                                        "broker reports it and are shown uncorrected: 2026-12-31"]
    assert wired.fake.n("period=all") == before + 1


def test_performance_payload_carries_the_note_and_the_warnings(dash, wired, no_file):
    """Review finding (round 2): the performance panel used the series
    without saying anything about it."""
    with dash._perf_cache_lock:
        dash._perf_cache.clear()
    r = dash._compute_performance("combo_v2")
    assert "TECH" in r["series_note"] and "series_problems" not in r and r["series_correction"]["applied"] == 18
    with dash._perf_cache_lock:
        dash._perf_cache.clear()
    wired.fake.intraday_down = True                          # the latest closes cannot be measured
    save_ledger("combo_v2_exp", {"2026-12-02": {"daily": 84931.21, "mark": 84932.88, "kind": "clean",
                                                 "usd": 0.0, "symbols": {}}})
    r = dash._compute_performance("combo_v2_exp")
    assert "series_note" not in r and "18 close(s) could not be measured" in r["series_problems"][0]


def test_main_run_starts_the_daily_measurement_and_the_auction_stage_does_not(dash, monkeypatch):
    """The intraday history reaches 30 days back: every close must be
    measured within that time whether or not anyone opens the dashboard.
    The daily 09:35 run starts the read."""
    import copy
    started = []
    monkeypatch.setattr(dash, "_refresh_series_info_async", lambda force=False: started.append(1))
    monkeypatch.setattr(dash.pipeline, "run_pipeline", lambda **kw: None)
    with dash.status_lock:
        before = copy.deepcopy(dash.bot_status)
        dash.bot_status["state"] = "idle"
    try:
        dash.run_trading_pipeline(force=True)
        assert started == [1] and dash.bot_status["last_run_status"] == "success"
        dash.run_trading_pipeline(force=True, stage="auction")
        assert started == [1]
    finally:
        with dash.status_lock:
            dash.bot_status.clear()
            dash.bot_status.update(before)


def test_history_route_serves_the_brokers_arrays_when_the_correction_breaks(dash, wired, client, monkeypatch):
    def broken(*a, **kw):
        raise RuntimeError("boom")
    monkeypatch.setattr(el, "apply_corrections", broken)
    wired.fake.windows["1M"] = FIXTURE["windows"]["1M"]
    r = client.get("/api/v1/equity/combo_v2?period=1M")
    d = r.get_json()
    assert r.status_code == 200 and d["equity"] == FIXTURE["windows"]["1M"]["equity"]
    assert "equity_raw" not in d and any("boom" in p for p in d["series_problems"])
    tr = dash._tracking_payload("combo_v2")
    assert tr["status"] == "ok" and tr["max_drawdown_pct"] == pytest.approx(-43.24, abs=0.01)
    assert "boom" in tr["series_correction"]["error"] and any("boom" in p for p in tr["series_problems"])


def test_the_evening_close_is_measured_when_it_arrives(dash, wired, no_file):
    """After the close: the day's point appears in the daily history. Its
    16:00 mark has been there since the close — one read, no waiting for
    the next open, no use of the live account value."""
    lg = logging.getLogger("t")
    mc = wired.mcs["combo_v2"]
    dash._fetch_equity_series(mc, lg)
    assert wired.fake.n(INTRADAY_PATH) == 1
    t, e = wired.fake.daily["combo_v2"]
    wired.fake.daily["combo_v2"] = (t + [ts("2026-12-30")], e + [58_783.58])
    marks = wired.fake.intraday["combo_v2"]
    wired.fake.intraday["combo_v2"] = {"timestamp": marks["timestamp"] + [ts("2026-12-30", 16)],
                                       "equity": marks["equity"] + [67_557.67]}
    series_ = dash._fetch_equity_series(mc, lg)
    assert series_["equity"][-1] == pytest.approx(58_783.58 + 8774.09, abs=0.005)
    assert series_["correction"]["latest_session"] == "2026-12-30"
    assert wired.fake.n(INTRADAY_PATH) == 2 and not problems(series_["correction"])
    assert not [c for c in wired.fake.calls if "v2/account" in c and "portfolio" not in c]
    dash._fetch_equity_series(mc, lg)
    assert wired.fake.n(INTRADAY_PATH) == 2                  # measured: not asked again


def test_ready_reports_series_problems_without_crowding_other_warnings(dash, wired, no_file, client, monkeypatch):
    """Review findings: three lines per slot pushed the invariant warnings
    past the 8-line cap; and nothing was said until someone opened a
    performance view."""
    import core.invariants as inv
    monkeypatch.setattr(inv, "load_last_status", lambda: {
        "pass": True, "failures": [], "checker_errors": [],
        "warnings": [f"invariant warning {i}" for i in range(8)]})
    wired.fake.intraday_down = True
    for n in SLOTS:
        save_ledger(n, {"2026-12-01": {"daily": FIXTURE["slots"][n]["equity"][-20], "mark": 1.0,
                                       "kind": "clean", "usd": 0.0, "symbols": {}}})
    assert not [w for w in client.get("/ready").get_json()["warnings"] if "performance series" in w]
    # the broker is unreachable: one read per slot is tried, and not again on every /ready call
    wired.fake.down = True
    for _ in range(4):
        dash._refresh_series_info_async(force=True)
    for _ in range(100):
        if len(wired.fake.calls) >= 3:
            break
        time.sleep(0.02)
    time.sleep(0.05)
    assert len(wired.fake.calls) == 3 and dash._series_info == {}
    wired.fake.down = False
    wired.fake.calls.clear()
    dash._series_refresh_started.clear()                     # ... ten minutes later
    # /ready starts the read itself when it has nothing (forced here: tests run with TESTING on)
    dash._refresh_series_info_async(force=True)
    for _ in range(200):
        if len(dash._series_info) == 3:
            break
        time.sleep(0.02)
    w = client.get("/ready").get_json()["warnings"]
    series = [x for x in w if "performance series" in x]
    assert len(series) == 3 and all("could not be measured and may read low" in x for x in series)
    assert all(" | the stop-loss check found $" in x for x in series)       # one line per slot
    assert [x for x in w if x.startswith("invariant warning")] == [f"invariant warning {i}" for i in range(8)]
    # a second start within ten minutes does nothing; old info is reported with its age, not
    # dropped (review finding, round 2: the first /ready call after a quiet day said nothing)
    calls = len(wired.fake.calls)
    dash._refresh_series_info_async(force=True)
    time.sleep(0.05)
    assert len(wired.fake.calls) == calls
    for n in SLOTS:
        info, _at = dash._series_info[n]
        dash._series_info[n] = (info, time.time() - 4 * dash.SERIES_INFO_MAX_AGE_S - 1)
    old = [x for x in client.get("/ready").get_json()["warnings"] if "performance series" in x]
    assert len(old) == 3 and all("performance series (as read 24 h ago) — " in x for x in old)


def test_pages_carry_the_note_and_warning_hooks(client):
    html = client.get("/v2").get_data(as_text=True)
    assert "seriesNoteLine(p.series_note, p.raw_series, p.series_problems)" in html
    assert "the broker's daily history leaves out" in html and "raw_max_drawdown_pct" in html
    assert "eqSrc.series_problems" in html and "s.series_problems" in html
    old = client.get("/").get_data(as_text=True)
    assert "data.series_note" in old and "data.series_problems" in old


# ═══════════════════ run report ═════════════════════════════════════════

def test_run_report_tracking_uses_the_corrected_series(tmp_path, monkeypatch):
    import core.alpaca as alpaca_mod
    import core.tracking as tracking_mod
    from core.config import ModelConfig
    from core.run_report import RunReport
    fake = FakeAlpaca()
    monkeypatch.setattr(alpaca_mod, "alpaca_request", fake)
    monkeypatch.setattr(tracking_mod, "get_backtest_reference", lambda mc: dict(REF))
    monkeypatch.setattr(el, "load_file_entries", lambda name, path=None: ([], None))
    mc = ModelConfig(name="combo_v2", model_path=Path("/nonexistent/model.pkl"), feature_version="combo",
                     alpaca_key="k", alpaca_secret="s", state_path=tmp_path / "state.json")
    (tmp_path / "state.json").write_text(json.dumps(scanner_state(FIXTURE["slots"]["combo_v2"])))
    snap = tracking_mod.tracking_snapshot(mc, {"forward_test_start": "2026-07-20"}, logger=logger)
    assert snap["max_drawdown_pct"] == pytest.approx(-33.81, abs=0.01)
    assert fake.n(INTRADAY_PATH) == 1 and "leaves out" in snap["series_note"]
    pts = tracking_mod.fetch_forward_equity(mc, logger=logger)
    assert pts[-1][1] == pytest.approx(59056.12 + 8774.09, abs=0.005) and fake.n(INTRADAY_PATH) == 1
    report = RunReport()
    report.set("tracking", snap)
    text = report.format_summary()
    assert "Max drawdown:          -33.81%" in text
    assert "Note:" in text and "the broker's daily history leaves out" in text
    # a slot with nothing to correct prints no note
    t, e = fake.daily["combo_v2"]
    fake.daily["combo_v2"] = (t[:-18], e[:-18])
    el._attempts.clear()
    save_ledger("combo_v2", {})
    plain = tracking_mod.tracking_snapshot(mc, {"forward_test_start": "2026-07-20"}, logger=logger)
    assert "series_note" not in plain and "series_problems" not in plain
    report = RunReport()
    report.set("tracking", plain)
    assert "Note:" not in report.format_summary() and "Series warning:" not in report.format_summary()
    # closes that could not be measured: the report prints its drawdown WITH the warning
    # (review finding, round 2: "Max drawdown: -43.76%" and not a word)
    fake.daily["combo_v2"] = (t, e)
    fake.intraday_down = True
    el._attempts.clear()
    save_ledger("combo_v2", {"2026-12-02": {"daily": e[-19], "mark": e[-19] + 1.0, "kind": "clean",
                                            "usd": 0.0, "symbols": {}}})
    low = tracking_mod.tracking_snapshot(mc, {"forward_test_start": "2026-07-20"}, logger=logger)
    assert low["max_drawdown_pct"] == pytest.approx(-43.24, abs=0.01)
    assert "18 close(s) could not be measured and may read low" in low["series_problems"][0]
    report = RunReport()
    report.set("tracking", low)
    text = report.format_summary()
    assert "Max drawdown:          -43.24%" in text
    assert "Series warning:        18 close(s) could not be measured and may read low" in text
