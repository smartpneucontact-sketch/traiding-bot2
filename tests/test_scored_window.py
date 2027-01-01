"""The forward-test window starts at the last close BEFORE the start date.

Owner decision 2027-01-01 (OPS_LOG). Until then the scorer kept the points
whose UTC date was on or after `forward_test_start`. A broker daily close
is stamped 20:00 New York — already the next day in UTC — so a test that
started Tuesday to Friday was scored from the close before its first day
(right), and a test that started on a Monday was scored from that Monday's
own close (its first trading day missing). The process slot started on
Monday 2026-07-27 and lost 6.04% that day.

Run:  /opt/anaconda3/bin/python -m pytest tests/test_scored_window.py -v
"""
from __future__ import annotations

import os
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

os.environ.setdefault("DATA_DIR", os.environ.get("DATA_DIR") or tempfile.mkdtemp(prefix="combo_test_win_"))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pytest

from core.tracking import compute_tracking, session_iso, window_points

ET = ZoneInfo("America/New_York")
REF = {"geo_monthly_return": 0.034, "mean_monthly_return": 0.042, "sharpe": 1.03}


def close(day: str, hour: int = 20) -> int:
    """Stamp of a broker daily close: 20:00 New York on the session date
    (17:00 on a half day)."""
    y, m, d = map(int, day.split("-"))
    return int(datetime(y, m, d, hour, tzinfo=ET).timestamp() * 1000)


def bar(day: str) -> int:
    """Stamp of a daily price bar: New York midnight of the bar's date."""
    return close(day, hour=0)


def utc_date(ts_ms: int) -> str:
    """How the scorer read a stamp until 2027-01-01."""
    return datetime.fromtimestamp(ts_ms / 1000, tz=timezone.utc).strftime("%Y-%m-%d")


WEEK = ["2026-07-22", "2026-07-23", "2026-07-24",            # Wed Thu Fri
        "2026-07-27", "2026-07-28", "2026-07-29"]            # Mon Tue Wed


def series(values, days=WEEK):
    return [(close(d), v) for d, v in zip(days, values)]


def sessions(points):
    return [session_iso(t) for t, _ in points]


def test_a_close_belongs_to_its_new_york_session():
    assert session_iso(close("2026-07-24")) == "2026-07-24"      # 00:00 UTC next day (summer)
    assert session_iso(close("2026-12-30")) == "2026-12-30"      # 01:00 UTC next day (winter)
    assert session_iso(close("2026-12-24", hour=17)) == "2026-12-24"   # half day
    assert session_iso(bar("2026-07-27")) == "2026-07-27"
    # the old reading: the UTC date of a Friday close is the Saturday
    assert utc_date(close("2026-07-24")) == "2026-07-25"


def test_monday_start_is_measured_from_fridays_close():
    pts = series([100.0, 100.0, 100.0, 94.0, 95.0, 96.0])
    w = window_points(pts, "2026-07-27")
    assert sessions(w) == ["2026-07-24", "2026-07-27", "2026-07-28", "2026-07-29"]
    tr = compute_tracking(pts, REF, "2026-07-27")
    assert tr["status"] == "ok" and tr["n_days"] == 3
    assert tr["equity_start"] == 100.0 and tr["equity_last"] == 96.0
    assert tr["cum_return_pct"] == pytest.approx(-4.0, abs=1e-9)     # not +2.13% from Monday's close
    assert tr["max_drawdown_pct"] == pytest.approx(-6.0, abs=1e-9)   # the first day counts
    assert tr["path"]["dates"] == ["2026-07-24", "2026-07-27", "2026-07-28", "2026-07-29"]
    assert tr["as_of"] == "2026-07-29"                               # the session, not the day after


@pytest.mark.parametrize("start,first", [("2026-07-28", "2026-07-27"),    # Tuesday
                                         ("2026-07-29", "2026-07-28"),    # Wednesday
                                         ("2026-07-23", "2026-07-22"),    # Thursday
                                         ("2026-07-24", "2026-07-23")])   # Friday
def test_other_weekdays_keep_the_window_they_always_had(start, first):
    """Tuesday-to-Friday starts were already measured from the close before
    the start day (its UTC date IS the start date): nothing moves for them."""
    pts = series([100.0, 101.0, 102.0, 103.0, 104.0, 105.0])
    w = window_points(pts, start)
    assert sessions(w)[0] == first
    old = [(t, v) for t, v in pts if utc_date(t) >= start]
    assert w == old


def test_start_after_a_holiday_or_in_winter_time():
    # Thanksgiving week: Wed 11-25, (Thu closed), Fri 11-27 half day, Mon 11-30
    pts = [(close("2026-11-24"), 100.0), (close("2026-11-25"), 101.0),
           (close("2026-11-27", hour=17), 99.0), (close("2026-11-30"), 98.0)]
    assert sessions(window_points(pts, "2026-11-27")) == ["2026-11-25", "2026-11-27", "2026-11-30"]
    assert sessions(window_points(pts, "2026-11-30")) == ["2026-11-27", "2026-11-30"]
    # a start date with no session of its own (the holiday): same baseline
    assert sessions(window_points(pts, "2026-11-26")) == ["2026-11-25", "2026-11-27", "2026-11-30"]


def test_window_without_an_earlier_close_starts_at_the_first_one():
    pts = series([100.0, 101.0, 102.0], days=WEEK[3:])
    assert sessions(window_points(pts, "2026-07-27")) == WEEK[3:]
    assert window_points([], "2026-07-27") == [] and window_points(None, "2026-07-27") == []
    # only closes before the start: one point, nothing to score yet
    early = series([100.0, 101.0], days=WEEK[:2])
    assert sessions(window_points(early, "2026-07-27")) == ["2026-07-23"]
    assert compute_tracking(early, REF, "2026-07-27")["status"] == "insufficient_data"


def test_empty_and_non_positive_points_are_dropped_before_the_baseline_is_chosen():
    pts = [(close("2026-07-23"), 100.0), (close("2026-07-24"), 0.0),
           (close("2026-07-27"), None), (close("2026-07-28"), 97.0)]
    w = window_points(pts, "2026-07-27")
    assert w == [(close("2026-07-23"), 100.0), (close("2026-07-28"), 97.0)]
    # the baseline is the latest earlier close even if the input is unsorted
    mixed = [(close("2026-07-24"), 100.0), (close("2026-07-22"), 90.0), (close("2026-07-27"), 95.0)]
    assert window_points(mixed, "2026-07-27")[0] == (close("2026-07-24"), 100.0)


def test_spy_is_measured_over_the_same_window_as_the_account():
    pts = series([100.0, 100.0, 100.0, 94.0, 95.0, 96.0])
    spy = [(bar(d), v) for d, v in zip(WEEK, [500.0, 500.0, 500.0, 490.0, 495.0, 505.0])]
    tr = compute_tracking(pts, REF, "2026-07-27", spy_points=spy)
    assert tr["spy"]["cum_return_pct"] == pytest.approx(1.0, abs=1e-9)        # from Friday's 500
    assert tr["spy"]["live_minus_2x_spy_pp"] == pytest.approx(-4.0 - 2.0, abs=1e-9)
    # bars that only begin on the start date: SPY starts at that day's close
    late = [p for p in spy if session_iso(p[0]) >= "2026-07-27"]
    tr = compute_tracking(pts, REF, "2026-07-27", spy_points=late)
    assert tr["spy"]["cum_return_pct"] == pytest.approx((505.0 / 490.0 - 1) * 100, abs=1e-4)
