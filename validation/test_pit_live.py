"""Tests for exp_pit_live.py (PIT2): the append-only membership extension
and the eligibility twin of the residual sleeve. Synthetic data only — no
network, no panel, no ledger.

    /opt/anaconda3/bin/python -m pytest validation/test_pit_live.py -q
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import exp_pit_live as PL          # noqa: E402
import strategies_v2 as S2         # noqa: E402

IDX = pd.bdate_range("2026-06-01", "2026-12-31")
SCRAPE = pd.Timestamp("2026-07-14")


def frame(members=("AAA", "BBB", "CCC")):
    return pd.DataFrame(True, index=IDX, columns=list(members))


def events(rows):
    return pd.DataFrame([(pd.Timestamp(d), t, a) for d, t, a in rows],
                        columns=["date", "ticker", "action"])


def table(rows):
    return pd.DataFrame(rows, columns=["ticker", "cik"])


def test_events_take_effect_on_their_date_and_only_forward():
    mem, applied, problems = PL.apply_events(
        frame(), events([("2026-09-21", "DDD", "add"), ("2026-09-21", "BBB", "remove")]), {})
    assert problems == [] and len(applied) == 2
    assert not mem["DDD"].loc["2026-09-18"] and mem["DDD"].loc["2026-09-21"]
    assert mem["BBB"].loc["2026-09-18"] and not mem["BBB"].loc["2026-09-21"]
    assert mem["DDD"].loc["2026-12-31"] and not mem["BBB"].loc["2026-12-31"]
    assert mem["AAA"].all() and mem["CCC"].all()                 # others untouched
    assert not mem["DDD"].loc[:"2026-09-18"].any()               # nothing before the date
    # an event dated on a non-trading day starts at the next session
    mem, _, _ = PL.apply_events(frame(), events([("2026-09-19", "BBB", "remove")]), {})
    assert mem["BBB"].loc["2026-09-18"] and not mem["BBB"].loc["2026-09-21"]


def test_removal_of_a_non_member_and_addition_of_a_member_are_not_applied():
    ev = events([("2026-09-21", "ZZZ", "remove"), ("2026-09-21", "AAA", "add")])
    mem, applied, problems = PL.apply_events(frame(), ev, {})
    assert applied == [] and mem.equals(frame())
    assert {p["why"] for p in problems} == {"removal of a non-member", "addition of a member"}
    # a name removed earlier can be added back later
    ev = events([("2026-08-03", "AAA", "remove"), ("2026-11-02", "AAA", "add")])
    mem, applied, problems = PL.apply_events(frame(), ev, {})
    assert problems == [] and len(applied) == 2
    assert not mem["AAA"].loc["2026-09-01"] and mem["AAA"].loc["2026-11-02"]


def test_share_classes_and_symbol_changes_by_cik():
    frozen = table([("GOOGL", 1652044), ("GOOG", 1652044), ("PSTG", 1474432), ("AAA", 1), ("BK", 2)])
    fresh = table([("GOOG", 1652044), ("GOOGL", 1652044), ("P", 1474432), ("AAA", 1), ("BNY", 2),
                   ("NEW", 9)])
    ren, amb = PL.rename_map(frozen, fresh)
    assert ren == {"P": "PSTG", "BNY": "BK"} and amb == []
    # a share class dropped AND a symbol changed under one CIK cannot be paired
    fresh2 = table([("GOOGX", 1652044), ("AAA", 1)])
    ren, amb = PL.rename_map(frozen, fresh2)
    assert ren == {} and amb[0]["cik"] == 1652044
    # dotted symbols are compared in the panel's form
    ren, amb = PL.rename_map(table([("BRK.B", 5)]), table([("BRK-B", 5)]))
    assert ren == {} and amb == []


def test_a_renamed_symbol_keeps_the_panel_symbol_in_events():
    ev = events([("2026-10-01", "P", "remove")])
    mem, applied, problems = PL.apply_events(frame(("AAA", "PSTG")), ev, {"P": "PSTG"})
    assert problems == [] and applied[0]["ticker"] == "PSTG"
    assert not mem["PSTG"].loc["2026-10-01"] and "P" not in mem.columns


def extend(mem, fresh_ev, fresh_cur, frozen_ev=None, frozen_cur=None, band=(2, 5)):
    frozen_ev = events([("2026-06-22", "CCC", "add")]) if frozen_ev is None else frozen_ev
    frozen_cur = table([("AAA", 1), ("BBB", 2), ("CCC", 3)]) if frozen_cur is None else frozen_cur
    return PL.extend_membership(mem, frozen_ev, frozen_cur, fresh_ev, fresh_cur,
                                SCRAPE, count_band=band)


def test_extension_applies_only_events_after_the_frozen_scrape():
    fresh_ev = events([("2026-06-22", "CCC", "add"),            # already in the frozen log
                       ("2026-09-21", "DDD", "add"), ("2026-09-21", "BBB", "remove")])
    fresh_cur = table([("AAA", 1), ("CCC", 3), ("DDD", 4)])
    mem, info = extend(frame(), fresh_ev, fresh_cur)
    assert info["n_new_events"] == 2 and info["errors"] == []
    assert mem.loc[:SCRAPE].reindex(columns=["AAA", "BBB", "CCC"]).equals(frame().loc[:SCRAPE])
    assert set(mem.columns[mem.iloc[-1]]) == {"AAA", "CCC", "DDD"}
    assert info["count_min_after"] == 3 and info["count_max_after"] == 3
    assert info["late_log_rows_not_applied"] == []


def test_extension_stops_when_the_end_state_is_not_the_fresh_table():
    fresh_ev = events([("2026-06-22", "CCC", "add"), ("2026-09-21", "DDD", "add")])
    with pytest.raises(ValueError, match="differs from the fresh table"):
        extend(frame(), fresh_ev, table([("AAA", 1), ("CCC", 3), ("DDD", 4)]))   # BBB unexplained
    with pytest.raises(ValueError, match="could not be applied"):
        extend(frame(), events([("2026-09-21", "ZZZ", "remove")]),
               table([("AAA", 1), ("BBB", 2), ("CCC", 3)]))
    with pytest.raises(ValueError, match="daily count"):
        extend(frame(), events([("2026-09-21", "DDD", "add")]),
               table([("AAA", 1), ("BBB", 2), ("CCC", 3), ("DDD", 4)]), band=(2, 3))
    with pytest.raises(ValueError, match="ambiguous"):
        extend(frame(), events([]), table([("AAA", 1), ("BBB", 2), ("CX", 3), ("CY", 3)]),
               frozen_cur=table([("AAA", 1), ("BBB", 2), ("CCC", 3), ("CZ", 3)]))


def test_extension_resolves_a_symbol_change_and_reports_late_log_rows():
    fresh_ev = events([("2026-06-22", "CCC", "add"),
                       ("2026-05-04", "OLD", "remove"),          # late entry for an earlier date
                       ("2026-10-01", "BNEW", "remove"), ("2026-10-01", "DDD", "add")])
    fresh_cur = table([("AAA", 1), ("CCC", 3), ("DDD", 4)])
    frozen_cur = table([("AAA", 1), ("BBB", 2), ("CCC", 3)])
    # BBB was renamed BNEW before it was removed: the fresh table no longer
    # lists it, so the CIK match cannot see the rename and the removal fails
    with pytest.raises(ValueError, match="could not be applied"):
        extend(frame(), fresh_ev, fresh_cur, frozen_cur=frozen_cur)
    # with the renamed company still in the table the map is found
    fresh_ev2 = events([("2026-06-22", "CCC", "add"), ("2026-05-04", "OLD", "remove"),
                        ("2026-10-01", "DDD", "add")])
    fresh_cur2 = table([("AAA", 1), ("BNEW", 2), ("CCC", 3), ("DDD", 4)])
    mem, info = extend(frame(), fresh_ev2, fresh_cur2, frozen_cur=frozen_cur)
    assert info["renames_by_cik"] == {"BNEW": "BBB"}
    assert set(mem.columns[mem.iloc[-1]]) == {"AAA", "BBB", "CCC", "DDD"}   # panel symbol kept
    assert info["late_log_rows_not_applied"] == [["2026-05-04", "OLD", "remove"]]


def synth(n_days=330, n=24, seed=3):
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2024-01-02", periods=n_days)
    cols = [f"S{i:02d}" for i in range(n)]
    px = pd.DataFrame(100 * np.exp(np.cumsum(rng.normal(0.0004, 0.02, (n_days, n)), axis=0)),
                      index=idx, columns=cols)
    macro = pd.DataFrame({"SPY": 400 * np.exp(np.cumsum(rng.normal(0.0003, 0.01, n_days)))},
                         index=idx)
    return px, macro


def test_residual_twin_equals_the_original_without_a_restriction():
    px, macro = synth()
    want = S2.residual_momentum(px, macro, {}, n_long=5, beta_mode="market", scale_mode="raw")
    got = PL.residual_momentum_eligible(px, macro, {}, None, n_long=5, beta_mode="market")
    assert len(want) >= 2
    pd.testing.assert_frame_equal(got, want, check_exact=True)


def test_residual_twin_picks_only_eligible_names():
    px, macro = synth()
    elig = pd.DataFrame(False, index=px.index, columns=px.columns)
    elig.loc[:, px.columns[:10]] = True
    elig.loc[px.index[300]:, px.columns[0]] = False           # leaves the index late
    got = PL.residual_momentum_eligible(px, macro, {}, elig, n_long=5, beta_mode="market")
    free = PL.residual_momentum_eligible(px, macro, {}, None, n_long=5, beta_mode="market")
    assert list(got.index) == list(free.index)                # same decision dates
    for dt, row in got.iterrows():
        held = set(row[row > 0].index)
        assert len(held) == 5 and held <= set(elig.columns[elig.loc[dt]])
    assert not got.equals(free)
    # fewer eligible names than the book needs: no decision that day
    thin = pd.DataFrame(False, index=px.index, columns=px.columns)
    thin.loc[:, px.columns[:3]] = True
    assert len(PL.residual_momentum_eligible(px, macro, {}, thin, n_long=5,
                                             beta_mode="market").loc[lambda d: d.sum(axis=1) > 0]) == 0


def test_window_stats_measures_from_the_baseline_close():
    idx = pd.bdate_range("2026-01-01", "2026-03-31")
    eq = pd.Series(np.linspace(100.0, 110.0, len(idx)), index=idx)
    st = PL.window_stats(eq, "2026-01-30", "2026-03-31")
    assert st["start"] == "2026-01-30" and st["end"] == "2026-03-31"
    assert st["total_return"] == pytest.approx(110.0 / eq.loc["2026-01-30"] - 1.0)
    assert PL.window_stats(eq, None, "2026-02-27")["start"] == "2026-01-01"
    assert PL.check_gate({"a": 1.0}, {"a": (1.05, 0.1)}, "g") == []
    assert len(PL.check_gate({"a": 1.0}, {"a": (1.2, 0.1)}, "g")) == 1


def test_change_log_is_found_by_its_header_in_either_layout():
    """July layout: six columns on the constituents page. Since 2026-08-11
    the log sits on its own article with a seventh 'Refs' column."""
    def page(extra_col):
        refs_h1 = "<th rowspan='2'>Refs</th>" if extra_col else ""
        refs = "<td>[2]</td>" if extra_col else ""
        return f"""<html><body>
        <table><tr><th>Symbol</th><th>Security</th><th>CIK</th></tr>
        <tr><td>AAA</td><td>Aaa Inc</td><td>11</td></tr>
        <tr><td>BRK.B</td><td>Berkshire</td><td>12</td></tr></table>
        <table>
        <tr><th rowspan='2'>Effective Date</th><th colspan='2'>Added</th>
            <th colspan='2'>Removed</th><th rowspan='2'>Reason</th>{refs_h1}</tr>
        <tr><th>Ticker</th><th>Security</th><th>Ticker</th><th>Security</th></tr>
        <tr><td>December 21, 2026</td><td>LNG</td><td>Cheniere</td><td>ARE</td>
            <td>Alexandria</td><td>Market cap</td>{refs}</tr>
        <tr><td>October 1, 2026</td><td>VYLR</td><td>Vylor</td><td></td><td></td>
            <td>Spin-off</td>{refs}</tr>
        </table>
        <table><tr><th>navbox</th><th>x</th></tr><tr><td>a</td><td>b</td></tr></table>
        </body></html>"""
    for extra in (False, True):
        ev = PL.parse_changes(page(extra))
        assert [(str(d.date()), t, a) for d, t, a in ev.itertuples(index=False)] == [
            ("2026-10-01", "VYLR", "add"), ("2026-12-21", "ARE", "remove"),
            ("2026-12-21", "LNG", "add")]
        cur = PL.parse_constituents(page(extra))
        assert list(cur["ticker"]) == ["AAA", "BRK.B"] and list(cur["cik"]) == [11, 12]
    with pytest.raises(ValueError, match="no change-log table"):
        PL.parse_changes("<html><table><tr><th>a</th></tr><tr><td>1</td></tr></table></html>")
    with pytest.raises(ValueError, match="no constituents table"):
        PL.parse_constituents("<html><table><tr><th>a</th></tr><tr><td>1</td></tr></table></html>")
