"""The account's closing value, day by day, as it really was.

Every performance figure the bot shows or scores is computed from Alpaca's
DAILY portfolio history: the dashboard's returns and drawdowns, the
live-vs-backtest tracking, the pre-registered protocol criteria (the
K1 / XK1 / PK1 kill bars and the 12-month legs), sleeve attribution and
the run report.

2026-12: that daily series — like account.last_equity — leaves out a
position whose asset went inactive, while the live account equity counts
it. TECH (cash merger effective 2026-12-02, never booked on the paper
venue) is missing from every daily close since 2026-12-03: $8,774 /
$11,915 / $19,292 in the three accounts. The series read 13-21% low and
two kill bars read as breached that were not (OPS_LOG.md, 2026-12-30).

HOW A CLOSE IS MEASURED. Alpaca's intraday portfolio history (15-minute
marks, 30 days back) is the live equity sampled through the session; its
mark at the close (16:00 New York, 13:00 on a half day) counts every
position the account holds. Measured on the three accounts for
2026-12-01..29: on the two sessions before TECH froze the closing mark and
the daily close agree within $32; on each of the 18 closes after, they
differ by TECH's value to within $43. So, for every session,

    left out of the daily close  =  closing mark − daily close

taken from the broker's own two series as soon as the daily close exists.
It does not depend on the closes around it or on where the account trades
hours later, and it sees a position the day it freezes and the day it is
paid out.

WHAT IS PUT BACK. Only positions KNOWN not to trade, and only at their own
value:
  - positions the stop-loss scanner held as not tradable that morning
    (and found missing from the close before), when the difference IS
    their value give or take 5% of it (a late dividend or an interest
    charge sits inside);
  - positions named for a neighbouring session — the nearest earlier one
    that says anything, or the very next one — when the difference IS
    their value within the few dollars two readings of one close differ
    by (so a new position of about the same size is not mistaken for one
    that has just been paid out);
  - positions the stop-loss scanner's check found left out of THIS very
    close, when the difference is at least their value (its check compares
    the close with the positions and does not depend on the mark);
  - whatever the reviewed file states for the close.
The first two are what is known on the evening of the close. A position
held that morning also stands when the mark shows MORE than its value (a
second position froze that day): it is put back, the rest is reported.
The third — the scanner's check of that close the next morning — then has
the last word: only what it found is put back, and if it found the close
complete, nothing is. What it found and the closing mark does not show is
not added either; it is reported.
A difference nothing known accounts for is never added to anything: it is
reported, with its size, until a name or a review settles it — also when
the scanner's check found the close complete. So a bad intraday mark, or
cash that left the account after 16:00, cannot raise a close by more than
a position known not to trade is worth.

The measurement of each close is kept (DATA_DIR/equity_ledger/<slot>.json:
the daily close it was made against, the closing mark, the verdict),
because the intraday history only reaches 30 days back. A session's
closing mark is read ONCE: a later read that shows another number for it
is reported and does not replace it — unless the scanner's own check of
that close agrees with the later number and not with the first (then the
first read was the bad one). If the broker later changes a daily close,
the stored mark decides again.

A reviewed file — equity_corrections.json in the repo root, its sha256
pinned in spec_manifest.json — states the amounts for the closes of
2026-12-03..29 and can state one for any close. Where it speaks, it is
used. An amount that differs from what the close's own mark shows is
used all the same and reported as differing — unless the entry states
that difference itself ("mark_shows": dollars), i.e. the reviewer saw it.

A close that could not be measured is left as the broker reports it and is
REPORTED: it may read low, never high.

Nothing here raises into a caller: on any internal error the broker's
series is returned as it came, with the error in the info block.
"""

from __future__ import annotations

import bisect
import itertools
import json
import os
import threading
import time
from datetime import date, datetime
from pathlib import Path
from typing import Callable, Optional
from zoneinfo import ZoneInfo

_DATA_DIR = Path(os.environ.get("DATA_DIR", "/app/data"))
# One small JSON file per slot. Written only by this module (the
# dashboard process); it is NOT part of the slot state the scanner and the
# pipeline share.
LEDGER_DIR = _DATA_DIR / "equity_ledger"
FILE_PATH = Path(__file__).resolve().parent.parent / "equity_corrections.json"

# The intraday series the closing marks are read from (30 days is the
# most Alpaca serves below the daily timeframe).
INTRADAY_PATH = ("v2/account/portfolio/history"
                 "?period=30D&timeframe=15Min&extended_hours=false")
# Alpaca stamps a daily close at 20:00 New York time, 17:00 on a half
# day; the session's closing mark is the intraday mark at 16:00 / 13:00.
SESSION_TZ = ZoneInfo("America/New_York")
CLOSING_MARK = {20: "16:00", 17: "13:00"}

# The broker reports cents: a close "still shows" a number within this.
MATCH_TOL_USD = 0.02
# Closing mark and daily close of an ordinary session differ by a few
# dollars (max $32 of 63 measured). Within this band the close is clean.
CLEAN_TOL_MIN_USD = 100.0
CLEAN_TOL_FRAC = 0.0025
# Positions held as not tradable on the morning of a session account for
# a difference that is their value give or take this fraction of it (or
# the clean band); positions the stop-loss check found left out of a close
# stand when its closing mark shows at least their value less the same.
# The amount put back is their value — never the difference.
EXPLAIN_REL = 0.05
# A difference left unaccounted for is always reported when it is at
# least this fraction of the close (a position may have frozen); a
# smaller one only while it is among the last RECENT_SESSIONS closes.
MATERIAL_FRAC = 0.005
RECENT_SESSIONS = 10
# Reviewed entries carry no closing mark. If the close they were written
# against has since moved UP by this fraction of the amount (or more), the
# broker has put the position back into it: the entry is not applied.
RESTATED_FRAC = 0.5
# An unmeasured session at most this many days before the latest close
# triggers a read of the intraday history (which reaches 30 days back;
# every session it covers is measured on that read).
MEASURE_WINDOW_DAYS = 28
# Seconds before the same set of unmeasured sessions is asked for again
# after a read that failed — and after one that worked but did not serve
# their closing marks (a session the broker has no mark for).
MEASURE_RETRY_S = 900.0
MEASURE_UNSERVED_RETRY_S = 3600.0
# A stop-loss check and a closing-mark measurement of the same close that
# differ by more than the clean band and this fraction are reported.
DISAGREE_REL = 0.05
MAX_NAMES = 8
KINDS = ("clean", "omitted", "unexplained")


def _num(v) -> Optional[float]:
    """float(v), or None for a missing / unparseable / non-finite value
    (and for a bool: True is not a dollar)."""
    if isinstance(v, bool):
        return None
    try:
        x = float(v)
    except (TypeError, ValueError, OverflowError):
        return None
    if x != x or x in (float("inf"), float("-inf")):
        return None
    return x


def _as_list(x) -> list:
    """A list for a list or tuple; [] for anything else (a damaged payload
    is read as "nothing there", never iterated)."""
    return list(x) if isinstance(x, (list, tuple)) else []


def _is_iso_date(s) -> bool:
    if not isinstance(s, str) or len(s) != 10:
        return False
    try:
        datetime.strptime(s, "%Y-%m-%d")
        return True
    except ValueError:
        return False


def _stamp(ts) -> Optional[datetime]:
    """A broker history timestamp (seconds or milliseconds) in New York
    time, or None when it cannot be read."""
    try:
        if isinstance(ts, bool):
            return None
        t = float(ts)
        if t != t or t <= 0:
            return None
        if t > 1e11:            # milliseconds
            t /= 1000.0
        return datetime.fromtimestamp(t, SESSION_TZ)
    except Exception:
        return None


def session_date(ts) -> Optional[str]:
    """New York date ("YYYY-MM-DD") of a broker history timestamp."""
    d = _stamp(ts)
    return d.strftime("%Y-%m-%d") if d is not None else None


def _clean_symbols(m) -> dict:
    out: dict = {}
    if isinstance(m, dict):
        for sym, val in m.items():
            v = _num(val)
            if isinstance(sym, str) and sym and v is not None and v > 0:
                out[sym] = round(v, 2)
    return out


def clean_tol(close: float) -> float:
    """How far a session's closing mark and its daily close may differ and
    still be the same number."""
    return max(CLEAN_TOL_MIN_USD, CLEAN_TOL_FRAC * abs(float(close)))


# ── Measuring a close ─────────────────────────────────────────────────────

def closing_marks(timestamps, equity) -> dict:
    """{(session, "HH:MM"): equity} for the marks of an intraday history
    that sit on a possible closing time (16:00 or 13:00 New York). PURE."""
    out: dict = {}
    ts, eq = _as_list(timestamps), _as_list(equity)
    wanted = set(CLOSING_MARK.values())
    for i in range(min(len(ts), len(eq))):
        d, v = _stamp(ts[i]), _num(eq[i])
        if d is None or v is None or v <= 0:
            continue
        hhmm = d.strftime("%H:%M")
        if hhmm in wanted:
            out[(d.strftime("%Y-%m-%d"), hhmm)] = v
    return out


def _subsets(names: dict):
    items = sorted(_clean_symbols(names).items(), key=lambda kv: (-kv[1], kv[0]))[:MAX_NAMES]
    for r in range(1, len(items) + 1):
        for combo in itertools.combinations(items, r):
            yield combo, sum(v for _, v in combo)


def decide(raw, mark, candidates=None, confirmed=None, held=None,
           keep: bool = True) -> dict:
    """What one daily close leaves out, from its closing mark. PURE.

    Returns {"kind", "usd", "symbols", "delta"}:
      clean        mark and close agree: nothing left out
      omitted      known non-tradable positions (`symbols`) account for
                   the difference: THEIR VALUE is put back
      unexplained  nothing known accounts for it: nothing is put back
    The three arguments are {symbol: usd}, by how much is known:
    `candidates` — positions left out of a close next to this one. They
    account for the difference when it IS their value, within the clean
    band either way (a position of about the same size that is not one of
    them is not mistaken for one beyond that band).
    `held` — positions held as not tradable on the morning of this
    session: the same, within EXPLAIN_REL of their value (or the clean
    band) either way.
    `confirmed` — positions found left out of THIS close (by the
    stop-loss scanner's check of it, or by an earlier reading of it).
    The set closest to the difference is taken; a set that includes a
    mere candidate must fit within the clean band. With `keep` (an
    earlier reading's own names) only sets that keep everything
    `confirmed` are considered first; without it (the scanner's finding,
    which can list a position the broker does count) any of its sets.
    When no set IS the difference, everything `held` or `confirmed`
    stands if the difference is at least its value (less the same band):
    a difference that is larger — a second position that froze that day,
    a bad mark, cash that left after 16:00 — does not unseat it, and is
    not added.
    `delta` is closing mark − daily close; what is not put back of it
    (`delta − usd`) is for the caller to report.
    """
    raw, mark = float(raw), float(mark)
    delta = round(mark - raw, 2)
    tol = clean_tol(raw)
    if abs(delta) <= tol:
        return {"kind": "clean", "usd": 0.0, "symbols": {}, "delta": delta}
    if delta > 0:
        sure = _clean_symbols(confirmed)
        firm = dict(_clean_symbols(held), **sure)
        known = dict(_clean_symbols(candidates), **firm)

        def closest(must: dict):
            best, best_err = None, None
            for combo, value in _subsets(known):
                names = {sym for sym, _ in combo}
                if not must.keys() <= names:
                    continue
                err = abs(delta - value)
                band = (max(tol, EXPLAIN_REL * value)
                        if names <= firm.keys() else tol)
                if err <= band and (best_err is None or err < best_err):
                    best, best_err = combo, err
            return best

        best = closest(sure if keep else {})
        if best is None and firm:
            value = sum(firm.values())
            if value <= delta + max(tol, EXPLAIN_REL * value):
                # Known not to trade, and the mark has room for all of it:
                # it stands; what the mark shows beyond it is not added.
                best = tuple(sorted(firm.items()))
            elif keep and sure:
                best = closest({})
        if best is not None:
            return {"kind": "omitted", "usd": round(sum(v for _, v in best), 2),
                    "symbols": dict(best), "delta": delta}
    return {"kind": "unexplained", "usd": 0.0, "symbols": {}, "delta": delta}


def _entry(raw: float, mark: float, candidates, confirmed=None, held=None,
           keep: bool = True) -> dict:
    d = decide(raw, mark, candidates, confirmed, held, keep)
    return {"daily": round(float(raw), 2), "mark": round(float(mark), 2),
            "kind": d["kind"], "usd": d["usd"], "symbols": d["symbols"]}


def _checked(e) -> Optional[dict]:
    """What the stop-loss check found left out of this close, as stored
    with its reading: {symbol: usd} ({} = it found the close complete), or
    None when no check of this close has been seen."""
    c = e.get("checked") if isinstance(e, dict) else None
    if not isinstance(c, dict):
        return None
    names = _clean_symbols(c)
    # A damaged value is "no check seen", not "the check found nothing".
    return names if len(names) == len(c) else None


def _misfit(d: dict, found: dict) -> float:
    """How far one decision is from what the stop-loss check found for the
    close: what the check found and is not put back, plus what the mark
    shows and nothing accounts for."""
    rest = abs(d["delta"] - d["usd"]) if d["kind"] != "clean" else 0.0
    return (sum(found.values()) - d["usd"]) + rest


def _usable_entry(e) -> bool:
    return (isinstance(e, dict) and (_num(e.get("daily")) or 0.0) > 0
            and (_num(e.get("mark")) or 0.0) > 0
            and e.get("kind") in KINDS
            and (_num(e.get("usd")) is not None) and _num(e.get("usd")) >= 0)


def _file_entry(e) -> Optional[dict]:
    """A reviewed entry in checked form, or None when it cannot be used."""
    if not isinstance(e, dict):
        return None
    day, usd, raw = e.get("close"), _num(e.get("usd")), _num(e.get("raw_equity"))
    if not _is_iso_date(day) or usd is None or usd < 0:
        return None
    if usd > 0 and (raw is None or raw <= 0):
        return None
    symbols = _clean_symbols(e.get("symbols"))
    if symbols and abs(sum(symbols.values()) - usd) > 1.0:
        return None                         # the names must add up to the amount
    return {"close": day, "usd": round(usd, 2), "raw_equity": raw, "symbols": symbols,
            "mark_shows": _num(e.get("mark_shows"))}


def _reviewed(file_entries) -> tuple[dict, int]:
    """({close: checked entry}, number of unusable entries). Of two
    reviewed amounts for one close, the smaller."""
    out: dict = {}
    bad = 0
    for row in _as_list(file_entries):
        e = _file_entry(row)
        if e is None:
            bad += 1
        elif e["close"] not in out or e["usd"] < out[e["close"]]["usd"]:
            out[e["close"]] = e
    return out, bad


def measure(timestamps, equity, intra_timestamps=None, intra_equity=None,
            ledger=None, file_entries=None, scanner=None) -> tuple[dict, bool]:
    """(ledger, changed): every daily close of the history measured
    against its closing mark. PURE.

    A session is measured when the intraday history holds its closing
    mark — once: the mark is kept, and a later read that shows another
    number for that session does not replace it. It is decided again from
    its stored mark when its daily close no longer is the one in the
    history.

    The positions that may account for a session's difference are the
    ones named for the nearest session before or after it that says
    anything (in the reviewed file or the ledger; sessions nobody measured
    or could explain are looked past, a clean one ends the spell) and the
    ones the stop-loss scanner held as not tradable that morning. `scanner` is its record (see `scanner_view`): {"date":
    the session the check ran on, "names": {symbol: usd}, "last_equity",
    "added", "consistent", "verdict"}. For the close the check was ABOUT
    (the session before its date, showing its `last_equity`) the record
    is a finding, not a guess: an "explained" verdict confirms its names
    as left out of that close; a "consistent" one says nothing was (a
    difference the mark still shows there stays reported — it is not
    added). `held` (when given) is the part of `names`
    still held that morning — only those can be left out of that day's
    own close.

    Once the scanner's check of a close has been seen it is kept with the
    reading (`checked`) and decides it: only what the check found is put
    back; names taken the evening before from the morning's holdings or
    from the close next door give way to it.

    Until then a reading keeps what it names, and can only gain names.
    Both hold while the daily close is the same number (the broker
    restates a close by cents now and then: inside the clean band it is
    the same close); a close that moved further is decided afresh.
    """
    closes = {k: v for k, v in (ledger or {}).items()
              if _is_iso_date(k) and _usable_entry(v)} if isinstance(ledger, dict) else {}
    changed = isinstance(ledger, dict) and len(closes) != len(ledger)
    marks = closing_marks(intra_timestamps, intra_equity)
    rows = []
    ts, eq = _as_list(timestamps), _as_list(equity)
    for i in range(min(len(ts), len(eq))):
        d, raw = _stamp(ts[i]), _num(eq[i])
        if d is not None and raw is not None and raw > 0:
            rows.append((d.strftime("%Y-%m-%d"), raw, d.hour))
    rows.sort()
    order = [s for s, _r, _h in rows]
    reviewed, _bad = _reviewed(file_entries)

    def named_near(i: int, step: int) -> dict:
        """The names of the nearest session on that side that says
        anything: a reviewed entry or a reading that names positions
        (those), or a reading that says none are left out (nothing — the
        spell ends there). Looking BACK, sessions nobody measured and
        differences nobody could explain or check are looked past: a
        position that did not trade before them is still there after
        them. Looking AHEAD only the next session counts: a position
        named later may have frozen later."""
        j = i + step
        while 0 <= j < len(rows):
            f = reviewed.get(rows[j][0])
            if f is not None:
                return f["symbols"]
            e = closes.get(rows[j][0])
            if e is not None:
                names = _clean_symbols(e.get("symbols"))
                if names or e["kind"] == "clean" or _checked(e) is not None:
                    return names
            if step > 0:
                break
            j += step
        return {}

    # The scanner's check ran on its date, against the close before it.
    held_names: dict = {}       # not tradable that morning: candidates for that day's close
    held_on = None
    found: dict = {}            # found left out of the close the check was about
    found_at = None
    settled_clean = None
    if isinstance(scanner, dict) and _is_iso_date(scanner.get("date")):
        k = bisect.bisect_left(order, scanner["date"])
        before = rows[k - 1] if k > 0 else None
        names = _clean_symbols(scanner.get("names"))
        if k < len(order) and order[k] == scanner["date"]:
            # A position booked overnight is in `names` (it was left out
            # of the close before) but is no longer there to be left out
            # of today's.
            held_names = (_clean_symbols(scanner.get("held"))
                          if "held" in scanner else names)
            held_on = scanner["date"]
        # Is the close before its date the one the check was about? By its
        # number: a stale last_equity is about another close.
        le = _num(scanner.get("last_equity"))
        if (before is not None and le is not None
                and abs(before[1] - le) <= MATCH_TOL_USD):
            added = _num(scanner.get("added")) or 0.0
            if scanner.get("consistent") is True:
                settled_clean = before[0]
            elif scanner.get("verdict") is True and added > 0 and names:
                # The names its `added` stands for (its record also lists
                # stuck positions the broker still counts).
                best, best_err = None, None
                for combo, value in _subsets(names):
                    err = abs(added - value)
                    if err <= max(1.0, EXPLAIN_REL * value) and (best_err is None or err < best_err):
                        best, best_err = combo, err
                if best is not None:
                    found, found_at = dict(best), before[0]
        # Of the positions held this morning, the ones that may be missing
        # from today's close are the ones its check found missing from the
        # close before. One the broker counted there (the record lists
        # those too) is expected in today's close as well; when the check
        # found the close before complete, all of them are.
        if settled_clean is not None:
            held_names = {}
        elif found:
            held_names = {n: v for n, v in held_names.items() if n in found}

    for sweep in range(4):
        moved = False
        idxs = range(len(rows)) if sweep % 2 == 0 else range(len(rows) - 1, -1, -1)
        for i in idxs:
            session, raw, hour = rows[i]
            old = closes.get(session)
            want = CLOSING_MARK.get(hour)
            fresh = marks.get((session, want)) if want else None
            tol = clean_tol(raw)
            if old is not None:
                # A session's closing mark is read once. A later read that
                # shows another number for it does not replace it (a
                # series that changes its past is no better evidence than
                # the reading taken on the day); it is kept next to it
                # (`remark`) and reported.
                mark = float(old["mark"])
                later = fresh if fresh is not None else _num(old.get("remark"))
                if later is not None and (later <= 0 or abs(later - mark) <= tol):
                    later = None            # the same reading
                first = _num(old.get("mark_first"))
            else:
                mark, later, first = fresh, None, None
                if mark is None:
                    continue                # no closing mark: not measurable (yet)
            same = old is not None and abs(float(old["daily"]) - raw) <= MATCH_TOL_USD
            # Restated inside the clean band: the same close, a few cents on.
            near = old is not None and abs(float(old["daily"]) - raw) <= tol
            # What the stop-loss check found for this very close: kept
            # with the reading while the close is the same number; a later
            # look of the same check can add names (at the value first
            # seen), never take one away.
            checked = _checked(old) if near else None
            if session == found_at:
                checked = dict(found, **(checked or {}))
            elif session == settled_clean and checked is None:
                checked = {}
            if checked is not None:
                # The check compared this very close with the positions: it
                # has the last word. Only what it found is put back — if
                # the closing mark shows it. (When it found the close
                # complete nothing is; a difference the mark still shows
                # stays a reported difference.)
                if later is not None:
                    # Two readings of this close's mark, and the check's
                    # own finding about the close: the reading that agrees
                    # with the finding is the one to use. (A first read
                    # that missed the position is not kept for good; a
                    # series that later drops it from its past is not
                    # followed.)
                    a = decide(raw, mark, None, checked, None, keep=False)
                    b = decide(raw, later, None, checked, None, keep=False)
                    if _misfit(b, checked) + tol < _misfit(a, checked):
                        first = mark if first is None else first
                        mark, later = later, None
                new = _entry(raw, mark, None, checked, None, keep=False)
                new["checked"] = checked
            else:
                cands = dict(named_near(i, -1), **named_near(i, 1))
                own = _clean_symbols(old.get("symbols")) if old is not None else {}
                new = _entry(raw, mark, cands, own,
                             held_names if session == held_on else None)
                if (near and new["kind"] != "clean"
                        and new["usd"] <= float(old["usd"]) + 0.005):
                    # A reading keeps what it names.
                    new = {k: old[k] for k in ("daily", "mark", "kind", "usd", "symbols")
                           if k in old}
                    if not same:
                        new["daily"] = round(raw, 2)
                # Held as not tradable on the morning of this session: kept
                # with the reading until the scanner's check of this close
                # is seen — a close that does not show such a position
                # (paid out that day, or a mark that missed it) is said.
                kept = (held_names if session == held_on
                        else _clean_symbols(old.get("held")) if near else {})
                if kept:
                    new["held"] = kept
            if first is not None and abs(first - mark) > MATCH_TOL_USD:
                new["mark_first"] = round(first, 2)
            if later is not None:
                new["remark"] = round(later, 2)
            if new != old:
                closes[session] = new
                moved = changed = True
        if not moved:
            break
    return closes, changed


# ── The ledger file ───────────────────────────────────────────────────────

_ledger_locks: dict = {}
_ledger_locks_guard = threading.Lock()
_attempts: dict = {}            # slot -> (unmeasured sessions, monotonic time, error of that read)
_memory: dict = {}              # slot -> the readings as this process last had them


def _lock_for(name: str) -> threading.Lock:
    with _ledger_locks_guard:
        return _ledger_locks.setdefault(str(name), threading.Lock())


def ledger_path(name: str) -> Path:
    safe = "".join(c for c in str(name) if c.isalnum() or c in "_-.") or "slot"
    return LEDGER_DIR / f"{safe}.json"


def _read_ledger(name: str) -> tuple[dict, Optional[str]]:
    """({session: entry}, error). No file yet, or a file that is not a
    ledger (it will be written anew): ({}, None). A file that is there
    but could not be READ (I/O error, too many open files): ({}, text) —
    it may be perfectly good, so it must not be overwritten with less.
    Never raises."""
    try:
        text = ledger_path(name).read_text()
    except FileNotFoundError:
        return {}, None
    except Exception as e:
        return {}, f"{type(e).__name__}: {e}"[:160]
    try:
        doc = json.loads(text)
        closes = doc.get("closes") if isinstance(doc, dict) else None
        return ({k: v for k, v in closes.items()
                 if _is_iso_date(k) and _usable_entry(v)}
                if isinstance(closes, dict) else {}), None
    except Exception:
        return {}, None


def load_ledger(name: str) -> dict:
    """{session: entry} as stored for this slot; {} when there is none or
    it cannot be read. Never raises."""
    return _read_ledger(name)[0]


def save_ledger(name: str, closes: dict) -> bool:
    """Write the slot's ledger atomically. Never raises."""
    try:
        p = ledger_path(name)
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_name(p.name + ".tmp")
        tmp.write_text(json.dumps(
            {"version": 1, "closes": {k: closes[k] for k in sorted(closes)}}, indent=1))
        os.replace(tmp, p)
        return True
    except Exception:
        return False


# ── The reviewed file ─────────────────────────────────────────────────────

_file_cache: dict = {}
_file_cache_lock = threading.Lock()


def load_file_entries(model_name: Optional[str],
                      path: Optional[Path] = None) -> tuple[list, Optional[str]]:
    """(entries for this slot, error). Entries are
    {"close", "raw_equity", "usd", "symbols"} dicts as committed in
    equity_corrections.json; [] for a slot the file does not name. `error`
    is a short text when the file is missing or unreadable (the series is
    then the broker's plus the measurements). Cached per (path, mtime).
    Never raises."""
    p = Path(path) if path is not None else FILE_PATH
    try:
        key = (str(p), p.stat().st_mtime)
    except Exception as e:
        return [], f"{p.name} unreadable: {e}"
    with _file_cache_lock:
        cached = _file_cache.get(key)
    if cached is None:
        try:
            doc = json.loads(p.read_text())
            slots = doc.get("entries") if isinstance(doc, dict) else None
            if not isinstance(slots, dict):
                raise ValueError("no 'entries' object")
            cached = ({str(k): _as_list(v) for k, v in slots.items()}, None)
        except Exception as e:
            cached = ({}, f"{p.name} unreadable: {e}")
        with _file_cache_lock:
            _file_cache[key] = cached
            while len(_file_cache) > 8:
                _file_cache.pop(next(iter(_file_cache)))
    slots, err = cached
    return list(slots.get(str(model_name), [])), err


def validate_file(path: Optional[Path] = None, known_slots=None) -> list[str]:
    """Everything wrong with the reviewed file, as plain lines ([] = fine):
    unreadable, a key written twice (JSON keeps only the last), a slot
    nobody runs, an entry that cannot be used or is dated on a weekend,
    two entries for one close. Used by the invariant sweep and the tests."""
    p = Path(path) if path is not None else FILE_PATH
    twice: list = []

    def pairs(items):
        seen: set = set()
        for k, _v in items:
            if k in seen:
                twice.append(k)
            seen.add(k)
        return dict(items)

    try:
        doc = json.loads(p.read_text(), object_pairs_hook=pairs)
        slots = doc["entries"]
        if not isinstance(slots, dict):
            raise ValueError("'entries' is not an object")
    except Exception as e:
        return [f"{p.name} unreadable: {e}"]
    out: list[str] = [f"{p.name}: key '{k}' is written twice in one object "
                      f"(only the last one is read)" for k in twice]
    for slot, rows in slots.items():
        if known_slots is not None and slot not in known_slots:
            out.append(f"{p.name}: slot '{slot}' is not a slot this bot runs")
        if not isinstance(rows, list):
            out.append(f"{p.name}: entries of '{slot}' are not a list")
            continue
        seen: set = set()
        for n, row in enumerate(rows):
            e = _file_entry(row)
            if e is None:
                out.append(f"{p.name}: '{slot}' entry {n} cannot be used: {str(row)[:120]}")
            elif e["close"] in seen:
                out.append(f"{p.name}: '{slot}' has two entries for {e['close']}")
            else:
                seen.add(e["close"])
                if "mark_shows" in row and e["mark_shows"] is None:
                    out.append(f"{p.name}: '{slot}' entry {n}: mark_shows is not a number")
                if date.fromisoformat(e["close"]).weekday() >= 5:
                    out.append(f"{p.name}: '{slot}' entry {n} is dated "
                               f"{e['close']}, which is not a trading day")
    return out


# ── Applying what is known ────────────────────────────────────────────────

def _empty_info() -> dict:
    return {
        "applied": 0,
        "by_source": {"file": 0, "measured": 0},
        "first_session": None,
        "last_session": None,
        "latest_session": None,
        "usd_latest": 0.0,
        "usd_max": 0.0,
        "symbols": [],
        "unmeasured": [],
        "unexplained": [],
        "exceeds_mark": [],
        "scanner_found": [],
        "held_not_shown": [],
        "mark_changed": [],
        "file_differs": [],
        "file_unused": [],
        "restated": [],
        "superseded": [],
        "invalid_file_entries": 0,
        "measured_sessions": 0,
    }


def apply_corrections(timestamps, equity, file_entries=None,
                      ledger=None) -> tuple[list, dict]:
    """The broker's daily closes with what they leave out put back. PURE.

    Args:
      timestamps / equity: the broker's daily history (seconds or
        milliseconds; None / 0 padding entries are passed through).
      file_entries: reviewed entries for this slot,
        [{"close": "YYYY-MM-DD", "raw_equity": x, "usd": y, "symbols": {}}]
        (usd 0 = "this close leaves nothing out").
      ledger: {session: {"daily", "mark", "kind", "usd", "symbols"}} — the
        stored measurements (see `measure`).

    Returns (corrected equity list, info). `info["usd"]` is the amount
    added per point (0.0 where nothing was) and `info["known"]` whether a
    verdict exists for it, both aligned with the input.
    """
    ts = _as_list(timestamps)
    raw = _as_list(equity)
    n = min(len(ts), len(raw))
    out = list(raw)
    info = _empty_info()
    info["usd"] = [0.0] * len(raw)
    info["known"] = [False] * len(raw)
    if n == 0:
        return out, info
    if not isinstance(ledger, dict):
        ledger = {}

    sessions = [session_date(ts[i]) for i in range(n)]
    vals = [_num(raw[i]) for i in range(n)]
    seq = [i for _, i in sorted((sessions[i], i) for i in range(n)
                                if sessions[i] is not None
                                and vals[i] is not None and vals[i] > 0)]
    if not seq:
        return out, info
    reviewed, info["invalid_file_entries"] = _reviewed(file_entries)

    amount = [0.0] * n
    source: list = [None] * n
    names: list = [dict() for _ in range(n)]
    known: list = [False] * n                   # a verdict exists for this close
    recent = set(seq[-RECENT_SESSIONS:])
    for i in seq:
        s, r = sessions[i], vals[i]
        f = reviewed.get(s)
        e = ledger.get(s) if _usable_entry(ledger.get(s)) else None
        verdict = None                          # (source, usd, symbols)
        left = None                             # what the closing mark shows beyond that
        claim = 0.0                             # what the stop-loss check found for this close
        unsettled = 0.0                         # held as not tradable that morning, no check seen yet
        if f is not None:
            if f["usd"] == 0 or abs(r - f["raw_equity"]) <= clean_tol(r):
                # The close it was written against (or that close restated
                # by cents — inside the clean band it is the same close).
                verdict = ("file", f["usd"], f["symbols"])
                if e is not None:
                    # The review is used — and compared with what the
                    # close's own mark shows (a typo in the file, or a
                    # mistaken "nothing", is 13% of the account), unless
                    # the entry itself states that difference
                    # (`mark_shows`): then the reviewer saw it.
                    shows = float(e["mark"]) - r
                    seen_it = (f["mark_shows"] is not None
                               and abs(shows - f["mark_shows"]) <= clean_tol(r))
                    if not seen_it and abs(shows - f["usd"]) > max(
                            clean_tol(r), EXPLAIN_REL * f["usd"]):
                        info["file_differs"].append(
                            {"close": s, "file": f["usd"], "mark_shows": round(shows, 2)})
            elif e is not None:
                # The close moved after the review: its stored closing mark
                # says what the reviewed positions leave out of it now.
                d = decide(r, e["mark"], None,
                           dict(_clean_symbols(e.get("symbols")), **f["symbols"]))
                verdict = ("measured", d["usd"], d["symbols"])
                left = d["delta"] - d["usd"] if d["kind"] != "clean" else None
                info["superseded"].append({"close": s, "file": f["usd"], "now": d["usd"]})
            elif r - f["raw_equity"] >= RESTATED_FRAC * f["usd"]:
                info["restated"].append({"close": s, "reviewed_against": f["raw_equity"],
                                         "history": r, "usd": f["usd"]})
                known[i] = True
            else:
                verdict = ("file", f["usd"], f["symbols"])
        elif e is not None:
            mark = float(e["mark"])
            if abs(r - float(e["daily"])) <= clean_tol(r):
                # The number it was measured against (or that number
                # restated inside the clean band): the verdict stands.
                verdict = ("measured", float(e["usd"]), _clean_symbols(e.get("symbols")))
                left = (mark - r - float(e["usd"])) if e["kind"] != "clean" else None
                chk = _checked(e)
                if chk is not None:
                    claim = sum(chk.values())
                else:
                    unsettled = sum(_clean_symbols(e.get("held")).values())
                later = _num(e.get("remark"))
                if later is not None and abs(later - mark) > clean_tol(r):
                    info["mark_changed"].append(
                        {"close": s, "read": round(mark, 2), "now": round(later, 2)})
            else:
                # The daily number moved since it was measured: the same
                # positions, checked against the new number.
                d = decide(r, mark, None, _clean_symbols(e.get("symbols")))
                verdict = ("measured", d["usd"], d["symbols"])
                left = d["delta"] - d["usd"] if d["kind"] != "clean" else None
        if verdict is None:
            continue
        known[i] = True
        src, usd, syms = verdict
        if e is not None and src == "measured":
            info["measured_sessions"] += 1
        short = claim - usd
        if short > max(clean_tol(r), EXPLAIN_REL * claim):
            # The stop-loss check found more left out of this close than
            # its closing mark shows: not added, and said for good.
            material = short >= MATERIAL_FRAC * r
            if material or i in recent:
                info["scanner_found"].append({"close": s, "delta": round(short, 2),
                                              "material": material})
        elif left is not None and abs(left) > clean_tol(r):
            if left < 0 and usd > 0:
                # More was put back than the closing mark shows (inside
                # the band the positions are given): the close may read
                # HIGH by this much.
                material = -left >= MATERIAL_FRAC * r
                if material or i in recent:
                    info["exceeds_mark"].append({"close": s, "delta": round(-left, 2),
                                                 "material": material})
            else:
                material = left >= MATERIAL_FRAC * r
                if material or i in recent:
                    info["unexplained"].append({"close": s, "delta": round(left, 2),
                                                "material": material})
        elif unsettled - usd > max(clean_tol(r), EXPLAIN_REL * unsettled):
            # A position held as not tradable that morning is not missing
            # from this close's mark, and the scanner's check of the close
            # has not been seen: paid out that day — or a mark that missed
            # it. Not added; said until the check settles it.
            material = unsettled - usd >= MATERIAL_FRAC * r
            if material or i in recent:
                info["held_not_shown"].append({"close": s, "delta": round(unsettled - usd, 2),
                                               "material": material})
        if usd > 0:
            amount[i] = round(usd, 2)
            source[i] = src
            names[i] = dict(syms)

    # A reviewed entry for a date this history has no close for (a typo, a
    # holiday) corrects nothing.
    have = {sessions[i] for i in seq}
    info["file_unused"] = sorted(d for d in reviewed
                                 if sessions[seq[0]] <= d <= sessions[seq[-1]]
                                 and d not in have)

    # A close with no verdict, after the first one that has any: it may
    # leave a position out and nobody looked.
    first_known = next((p for p, i in enumerate(seq) if known[i]), None)
    if first_known is not None:
        for i in seq[first_known + 1:]:
            if not known[i]:
                info["unmeasured"].append(sessions[i])

    applied = [i for i in seq if amount[i] > 0]
    for i in applied:
        out[i] = round(vals[i] + amount[i], 2)
        info["usd"][i] = amount[i]
        info["by_source"][source[i]] += 1
    info["known"] = known + [False] * (len(raw) - n)
    latest = seq[-1]
    info["latest_session"] = sessions[latest]
    info["usd_latest"] = amount[latest]
    if applied:
        info.update(
            applied=len(applied),
            first_session=sessions[applied[0]],
            last_session=sessions[applied[-1]],
            usd_max=round(max(amount[i] for i in applied), 2),
            symbols=sorted({s for i in applied for s in names[i]}),
        )
    return out, info


def correct_profit_loss(equity_raw, usd, profit_loss, profit_loss_pct,
                        prev_usd=0.0, base_value=None) -> tuple[list, list, object]:
    """Alpaca's `profit_loss` / `profit_loss_pct` arrays and `base_value`
    for the corrected series. PURE.

    For the daily timeframe Alpaca reports profit_loss[i] = equity[i] −
    equity[i−1] and profit_loss_pct[i] = profit_loss[i] / equity[i−1]
    (4 decimals); the first element is measured against the close before
    the window, which is also `base_value` for a period query. `usd` is
    the amount added per point, `prev_usd` the amount added to the close
    before the window. Only what a correction touches is recomputed; the
    rest is returned as it came. Returns (profit_loss, profit_loss_pct,
    base_value).
    """
    eq = _as_list(equity_raw)
    add = _as_list(usd)
    pl = _as_list(profit_loss)
    plp = _as_list(profit_loss_pct)
    base = base_value
    a_before = _num(prev_usd) or 0.0
    n = min(len(eq), len(add))
    for i in range(n):
        cur, a_cur = _num(eq[i]), (_num(add[i]) or 0.0)
        if cur is None or cur <= 0 or i >= len(pl):
            continue
        if i == 0:
            p0 = _num(pl[0])
            if p0 is None:
                continue
            prev, a_prev = cur - p0, a_before
            if prev <= 0:
                continue
            b = _num(base_value)
            if a_prev > 0 and b is not None and abs(b - prev) <= MATCH_TOL_USD:
                base = round(b + a_prev, 2)
        else:
            prev, a_prev = _num(eq[i - 1]), (_num(add[i - 1]) or 0.0)
            if prev is None or prev <= 0:
                continue
        if a_cur == 0.0 and a_prev == 0.0:
            continue
        new_pl = round((cur + a_cur) - (prev + a_prev), 2)
        pl[i] = new_pl
        if i < len(plp):
            plp[i] = round(new_pl / (prev + a_prev), 4)
    return pl, plp, base


# ── Wiring: state, file, ledger, broker ───────────────────────────────────

def _unmeasured_sessions(timestamps, equity, ledger: dict) -> list[str]:
    """Sessions of the last MEASURE_WINDOW_DAYS with no stored measurement."""
    rows = []
    ts, eq = _as_list(timestamps), _as_list(equity)
    for i in range(min(len(ts), len(eq))):
        s, v = session_date(ts[i]), _num(eq[i])
        if s is not None and v is not None and v > 0:
            rows.append(s)
    if not rows:
        return []
    latest = date.fromisoformat(max(rows))
    return sorted(s for s in set(rows)
                  if s not in ledger
                  and (latest - date.fromisoformat(s)).days <= MEASURE_WINDOW_DAYS)


def scanner_view(state) -> Optional[dict]:
    """What the stop-loss scanner's baseline check says, in the form
    `measure` takes: {"date", "names": {symbol: usd}, "held", "last_equity",
    "added", "consistent", "verdict"} — or None when there is no usable
    record. `names` are the positions its record lists (not tradable and
    held, or frozen at the last session and booked since); `held` the ones
    still held. `verdict` is True when the check reached one about the
    close (explained, explained_booked or consistent). Never raises."""
    try:
        chk = (state or {}).get("cutloss_anchor_check") if isinstance(state, dict) else None
        if not isinstance(chk, dict) or not _is_iso_date(chk.get("date")):
            return None
        status = str(chk.get("status"))
        held = _clean_symbols(chk.get("frozen"))
        names = dict(held, **_clean_symbols(chk.get("booked")))
        le, added = _num(chk.get("last_equity")), _num(chk.get("added"))
        ok = le is not None and le > 0 and added is not None and added >= 0
        return {"date": chk["date"], "names": names, "held": held,
                "last_equity": le if ok else None,
                "added": added if ok else None,
                "consistent": ok and status == "consistent" and added == 0,
                "verdict": ok and status in ("explained", "explained_booked", "consistent")}
    except Exception:
        return None


def correct_series(mc, timestamps, equity, *, state: Optional[dict] = None,
                   fetch_intraday: Optional[Callable] = None,
                   logger=None, persist: bool = True) -> tuple[list, dict]:
    """(corrected equity, info) for one slot's FULL daily history.

    Measures any session of the last 28 days that has no stored
    measurement yet (one intraday-history read through `fetch_intraday`,
    a zero-argument callable returning Alpaca's payload; not asked again
    for the same sessions for MEASURE_RETRY_S), stores it, and applies
    the reviewed file and the measurements. `state` is the slot's on-disk
    state (read here when not given) — only read, for the positions the
    scanner found not tradable and as a cross-check.
    Never raises: on any internal error the broker's series comes back
    unchanged with info["error"] set.
    """
    try:
        name = getattr(mc, "name", None)
        if state is None:
            from core.state import load_state
            state = load_state(mc)
        entries, file_error = load_file_entries(name)
        scanner = scanner_view(state)
        measure_error = None
        with _lock_for(name):
            stored, ledger_error = _read_ledger(name)
            # Readings this process took and could not store (or cannot
            # read back right now) are not forgotten.
            ledger = dict(stored, **(_memory.get(name) or {})) if persist else dict(stored)
            intra_ts = intra_eq = None
            todo = _unmeasured_sessions(timestamps, equity, ledger)
            if todo and fetch_intraday is not None:
                sig, now = frozenset(todo), time.monotonic()
                last = _attempts.get(name)
                wait = (MEASURE_RETRY_S if (last is None or last[2])
                        else MEASURE_UNSERVED_RETRY_S)
                if last is None or last[0] != sig or now - last[1] >= wait:
                    try:
                        hist = fetch_intraday()
                        if not isinstance(hist, dict):
                            raise ValueError("no intraday history")
                        intra_ts, intra_eq = hist.get("timestamp"), hist.get("equity")
                    except Exception as e:
                        measure_error = f"{e}"[:160]
                    _attempts[name] = (sig, now, measure_error)
                else:
                    measure_error = last[2]     # why the same sessions are still open
            ledger, _changed = measure(timestamps, equity, intra_ts, intra_eq,
                                       ledger, entries, scanner)
            if persist:
                # A file that could not be read is not overwritten (it may
                # hold more than can be measured again).
                kept = ledger_error is None and (
                    ledger == stored or save_ledger(name, ledger))
                if kept:
                    _memory.pop(name, None)
                else:
                    _memory[name] = ledger
        out, info = apply_corrections(timestamps, equity, entries, ledger)
        if ledger_error:
            info["ledger_error"] = ledger_error
        if measure_error:
            info["measure_error"] = measure_error
        if file_error:
            info["file_error"] = file_error
        # Cross-check: the stop-loss scanner measured the same thing its own
        # way this morning (previous-close equity against the positions).
        if scanner is not None and scanner["verdict"]:
            ts, eq = _as_list(timestamps), _as_list(equity)
            for i in range(min(len(ts), len(eq)) - 1, max(min(len(ts), len(eq)) - 6, -1), -1):
                v = _num(eq[i])
                if v is not None and abs(v - scanner["last_equity"]) <= MATCH_TOL_USD:
                    mine, theirs = info["usd"][i], round(scanner["added"], 2)
                    if not info["known"][i]:
                        # No closing mark to compare with: what the scanner
                        # found is all that is known about this close.
                        if theirs > 0:
                            info["scanner_says"] = {"close": session_date(ts[i]),
                                                    "scanner": theirs}
                    elif any(u.get("close") == session_date(ts[i])
                             for u in info["scanner_found"]):
                        pass                    # said already, for good
                    elif abs(mine - theirs) > max(
                            clean_tol(v), DISAGREE_REL * max(mine, theirs)):
                        info["scanner_disagrees"] = {
                            "close": session_date(ts[i]), "series": mine,
                            "scanner": theirs}
                    break
        return out, info
    except Exception as e:
        info = _empty_info()
        info["usd"] = [0.0] * len(_as_list(equity))
        info["known"] = [False] * len(_as_list(equity))
        info["error"] = repr(e)[:200]
        if logger:
            try:
                logger.warning(f"equity correction failed [{getattr(mc, 'name', '?')}] "
                               f"(broker series used as is): {e}")
            except Exception:
                pass
        return _as_list(equity), info


def summarize(info: Optional[dict]) -> Optional[dict]:
    """The info block without the per-point lists — for API payloads."""
    if not isinstance(info, dict):
        return None
    return {k: v for k, v in info.items() if k not in ("usd", "known")}


def describe(info: Optional[dict]) -> Optional[str]:
    """One plain sentence for a person, or None when nothing was added."""
    try:
        if not isinstance(info, dict) or not info.get("applied"):
            return None
        names = ", ".join(info.get("symbols") or []) or "a non-tradable position"
        span = f"sessions {info.get('first_session')} to {info.get('last_session')}"
        latest = info.get("usd_latest") or 0.0
        if latest:
            return (f"Account value includes ${latest:,.0f} that the broker's daily "
                    f"history leaves out ({names}; {span}).")
        # Nothing is left out of the latest close any more (paid out).
        return (f"Account value included ${info.get('usd_max') or 0.0:,.0f} that the "
                f"broker's daily history left out ({names}; {span}).")
    except Exception:
        return None


def _days_text(days: list) -> str:
    days = sorted({str(d) for d in days})
    return ", ".join(days[:6]) + (" …" if len(days) > 6 else "")


def _amounts_text(items: list) -> str:
    return ", ".join(f"{u.get('close')} ({(u.get('delta') or 0):+,.0f})"
                     for u in items[:6]) + (" …" if len(items) > 6 else "")


def problems(info: Optional[dict]) -> list[str]:
    """Plain warnings: what the corrected series could NOT put right, so a
    figure computed on it may be off. [] when there is nothing to say."""
    out: list[str] = []
    try:
        if not isinstance(info, dict):
            return out
        if info.get("error"):
            out.append(f"equity correction failed ({info['error']}) — "
                       f"performance is shown on the broker's series as is")
        if info.get("file_error"):
            out.append(f"{info['file_error']} — reviewed corrections not applied")
        if info.get("ledger_error"):
            out.append(f"the stored measurements could not be read "
                       f"({info['ledger_error']}) — closes older than 30 days may "
                       f"read as the broker reports them")
        if info.get("invalid_file_entries"):
            out.append(f"{info['invalid_file_entries']} entr(ies) of "
                       f"equity_corrections.json cannot be used and were ignored")
        fu = info.get("file_unused") or []
        if fu:
            out.append(f"{len(fu)} reviewed entr(ies) are dated on a day the history "
                       f"has no close for and correct nothing: {_days_text(fu)}")
        fd = info.get("file_differs") or []
        if fd:
            out.append(
                f"{len(fd)} reviewed correction(s) differ from what the broker's own "
                f"closing mark shows for that close (the reviewed amount is used): "
                + ", ".join(f"{u.get('close')} (reviewed {u.get('file') or 0:,.0f}, "
                            f"mark {u.get('mark_shows') or 0:,.0f})" for u in fd[:6])
                + (" …" if len(fd) > 6 else ""))
        um = info.get("unmeasured") or []
        if um:
            why = (f" (the closing marks could not be read: {info['measure_error']})"
                   if info.get("measure_error") else "")
            out.append(
                f"{len(um)} close(s) could not be measured and may read low if a "
                f"position was frozen: {_days_text(um)}{why}")
        ux = info.get("unexplained") or []
        big = [u for u in ux if u.get("material")]
        small = [u for u in ux if not u.get("material")]
        if big:
            out.append(
                f"{len(big)} close(s) read well below the broker's own closing mark "
                f"and nothing known accounts for it — a position may have frozen; "
                f"NOT added: {_amounts_text(big)}")
        if small:
            out.append(
                f"{len(small)} recent close(s) differ from the broker's own closing "
                f"mark and were left as they are: {_amounts_text(small)}")
        xm = info.get("exceeds_mark") or []
        if xm:
            out.append(
                f"{len(xm)} close(s) where more was put back than the broker's own "
                f"closing mark shows — the close may read high by: {_amounts_text(xm)}")
        sf = info.get("scanner_found") or []
        if sf:
            out.append(
                f"{len(sf)} close(s) where the stop-loss check found a position left "
                f"out that the broker's closing mark does not show — NOT added: "
                f"{_amounts_text(sf)}")
        hn = info.get("held_not_shown") or []
        if hn:
            out.append(
                f"{len(hn)} close(s) where a position held as not tradable that morning "
                f"is not missing from the closing mark — paid out that day, or the mark "
                f"missed it; NOT added until the next stop-loss check settles it: "
                f"{_amounts_text(hn)}")
        mk = info.get("mark_changed") or []
        if mk:
            out.append(
                f"{len(mk)} close(s) whose closing mark reads differently now than when "
                f"it was measured (the first reading is used): "
                + ", ".join(f"{u.get('close')} (then {u.get('read') or 0:,.0f}, "
                            f"now {u.get('now') or 0:,.0f})" for u in mk[:6])
                + (" …" if len(mk) > 6 else ""))
        rs = info.get("restated") or []
        if rs:
            out.append(
                f"{len(rs)} reviewed correction(s) not applied: the broker's history "
                f"now shows those closes about the frozen amount higher — "
                f"{_days_text([r.get('close') for r in rs])}")
        ss = info.get("scanner_says")
        if ss:
            out.append(
                f"the stop-loss check found ${ss['scanner']:,.0f} left out of the "
                f"close of {ss['close']}, which has no closing-mark measurement")
        sd = info.get("scanner_disagrees")
        if sd:
            out.append(
                f"the stop-loss check added ${sd['scanner']:,.0f} for the close of "
                f"{sd['close']}; its closing mark says ${sd['series']:,.0f}")
    except Exception:
        pass
    return out
