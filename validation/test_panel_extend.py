"""Tests for panel_extend.py (append-only extension of the frozen panel).

    /opt/anaconda3/bin/python -m pytest validation/test_panel_extend.py -q

Synthetic data only — no network, and the real frozen panel is not read.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import panel_extend as PE  # noqa: E402

OLD = pd.bdate_range("2026-01-05", "2026-03-27")          # frozen dates
NEW = pd.bdate_range("2026-03-30", "2026-04-30")          # sessions after
SPLICE = OLD[-1]
END = NEW[-1]


def bars(index, start=100.0, step=0.5, vol=1_000_000.0):
    close = start + step * np.arange(len(index), dtype=float)
    return pd.DataFrame({"open": close - 0.2, "high": close + 0.4,
                         "low": close - 0.6, "close": close,
                         "volume": np.full(len(index), vol)}, index=index)


def quoted(start=100.0, step=0.5, vol=1_000_000.0):
    """One continuous 'true' series over frozen + new dates."""
    return bars(OLD.append(NEW), start, step, vol)


def run(frozen, fetched, sessions=NEW, end=END):
    return PE.splice_one(frozen, fetched, splice_date=SPLICE, end=end,
                         sessions=sessions)


def test_dividend_factor_keeps_the_series_continuous():
    true = quoted()
    frozen = true.loc[OLD]
    fetched = true.copy()
    fetched[list(PE.PRICE_FIELDS)] *= 0.98          # a later dividend
    app, info = run(frozen, fetched)
    assert info["status"] == PE.STATUS_EXTENDED
    assert info["f"] == pytest.approx(1 / 0.98, rel=1e-12)
    assert info["g"] == pytest.approx(1.0)
    assert info["n_appended"] == len(NEW) and info["last_date"] == str(END.date())
    pd.testing.assert_frame_equal(app, true.loc[NEW][list(app.columns)],
                                  check_exact=False, rtol=1e-12)
    assert list(app.index) == list(NEW)            # never a frozen date


def test_split_after_the_splice_rescales_price_and_volume():
    true = quoted(start=400.0, step=2.0, vol=500_000.0)
    frozen = true.loc[OLD]
    fetched = true.copy()                           # 4:1 split, then all adjusted
    fetched[list(PE.PRICE_FIELDS)] /= 4.0
    fetched["volume"] *= 4.0
    app, info = run(frozen, fetched)
    assert info["f"] == pytest.approx(4.0) and info["g"] == pytest.approx(0.25)
    dollar_old = (frozen["close"] * frozen["volume"]).iloc[-1]
    dollar_new = (app["close"] * app["volume"]).iloc[0]
    assert dollar_new == pytest.approx(dollar_old, rel=0.02)
    assert app["close"].iloc[0] == pytest.approx(true["close"].loc[NEW[0]])


def test_gate_refuses_an_unstable_ratio():
    true = quoted()
    frozen = true.loc[OLD]
    fetched = true.copy()
    fetched.loc[OLD[-3], "close"] *= 1.01           # one bar revised by 1%
    app, info = run(frozen, fetched)
    assert info["status"] == PE.STATUS_INCONSISTENT and len(app) == 0
    assert info["max_step"] > PE.NOISE and info["n_appended"] == 0
    assert info["last_date"] == str(SPLICE.date())  # ends where it ended
    up = true.copy()                                 # ratio steps UP: no dividend does that
    up.loc[up.index >= OLD[-4], list(PE.PRICE_FIELDS)] *= 0.99
    app, info = run(frozen, up)
    assert info["status"] == PE.STATUS_INCONSISTENT and len(app) == 0


def test_small_noise_passes_the_gate():
    true = quoted()
    frozen = true.loc[OLD]
    fetched = true.copy()
    fetched.loc[OLD[-3], "close"] *= 1.0002
    _, info = run(frozen, fetched)
    assert info["status"] == PE.STATUS_EXTENDED and info["div_step"] is None


def unadjusted_dividend(ex, d):
    """(frozen, fetched) where a dividend `d` went ex on `ex` and only the
    fetch has worked it into its adjusted prices."""
    true = quoted()
    frozen = true.loc[OLD]
    fetched = true.copy()
    fetched.loc[fetched.index < ex, list(PE.PRICE_FIELDS)] *= (1.0 - d)
    return true, frozen, fetched


def test_late_dividend_step_is_chain_linked_at_the_last_bar():
    """Addendum 1: the frozen panel lacks the last week's dividends. The
    factor is the ratio ON the last frozen bar, so the appended bars
    continue the frozen series exactly — a median over the window would
    sit between the two levels."""
    true, frozen, fetched = unadjusted_dividend(OLD[-4], 0.0165)
    app, info = run(frozen, fetched)
    assert info["status"] == PE.STATUS_EXTENDED
    assert info["f"] == pytest.approx(1.0, abs=1e-12)          # post-step level
    assert info["div_step"]["date"] == str(OLD[-4].date())
    assert info["div_step"]["size"] == pytest.approx(-0.0165, abs=1e-9)
    assert app["close"].iloc[0] == pytest.approx(true["close"].loc[NEW[0]], rel=1e-12)
    # the ex-date can be the last frozen bar itself
    true, frozen, fetched = unadjusted_dividend(OLD[-1], 0.008)
    app, info = run(frozen, fetched)
    assert info["status"] == PE.STATUS_EXTENDED and info["f"] == pytest.approx(1.0)
    assert info["div_step"]["date"] == str(OLD[-1].date())
    assert app["close"].iloc[0] == pytest.approx(true["close"].loc[NEW[0]], rel=1e-12)
    # together with a later dividend factor
    true, frozen, fetched = unadjusted_dividend(OLD[-2], 0.01)
    fetched[list(PE.PRICE_FIELDS)] *= 0.97
    app, info = run(frozen, fetched)
    assert info["f"] == pytest.approx(1 / 0.97) and info["status"] == PE.STATUS_EXTENDED
    assert app["close"].iloc[-1] == pytest.approx(true["close"].loc[NEW[-1]], rel=1e-12)


def test_gate_allows_one_dividend_step_only():
    _, frozen, fetched = unadjusted_dividend(OLD[-4], 0.051)   # too big
    app, info = run(frozen, fetched)
    assert info["status"] == PE.STATUS_INCONSISTENT and len(app) == 0
    _, frozen, fetched = unadjusted_dividend(OLD[-4], 0.049)
    assert run(frozen, fetched)[1]["status"] == PE.STATUS_EXTENDED
    _, frozen, fetched = unadjusted_dividend(OLD[-6], 0.01)    # two steps
    fetched.loc[fetched.index < OLD[-2], list(PE.PRICE_FIELDS)] *= 0.99
    app, info = run(frozen, fetched)
    assert info["status"] == PE.STATUS_INCONSISTENT and len(app) == 0
    # a step older than the ten checked bars is outside the gate's view
    _, frozen, fetched = unadjusted_dividend(OLD[-15], 0.02)
    _, info = run(frozen, fetched)
    assert info["status"] == PE.STATUS_EXTENDED and info["div_step"] is None


def test_last_frozen_bar_must_be_in_the_fetch():
    true = quoted()
    frozen = true.loc[OLD]
    fetched = true.drop(index=OLD[-1])
    app, info = run(frozen, fetched)
    assert info["status"] == PE.STATUS_NO_OVERLAP and len(app) == 0
    assert info["n_common"] == 9


def test_no_fetch_and_thin_overlap_are_not_extended():
    true = quoted()
    frozen = true.loc[OLD]
    app, info = run(frozen, None)
    assert info["status"] == PE.STATUS_NOT_FETCHED and len(app) == 0
    app, info = run(frozen, true.iloc[0:0])
    assert info["status"] == PE.STATUS_NOT_FETCHED
    thin = true.loc[true.index >= OLD[-4]]          # only 4 common bars
    app, info = run(frozen, thin)
    assert info["status"] == PE.STATUS_NO_OVERLAP and info["n_common"] == 4
    assert len(app) == 0
    ok = true.loc[true.index >= OLD[-5]]            # exactly the minimum
    _, info = run(frozen, ok)
    assert info["status"] == PE.STATUS_EXTENDED and info["n_common"] == 5


def test_a_series_that_stops_is_kept_to_its_last_bar():
    true = quoted()
    frozen = true.loc[OLD]
    fetched = true.loc[true.index <= NEW[7]]
    app, info = run(frozen, fetched)
    assert info["status"] == PE.STATUS_ENDED
    assert info["n_appended"] == 8 and info["last_date"] == str(NEW[7].date())
    nothing = true.loc[OLD]                          # overlap fine, no new bar
    app, info = run(frozen, nothing)
    assert info["status"] == PE.STATUS_NO_NEW and len(app) == 0


def test_outlier_rule_cuts_before_the_jump_point_in_time():
    true = quoted()
    frozen = true.loc[OLD]
    fetched = true.copy()
    fetched.loc[fetched.index >= NEW[5], list(PE.PRICE_FIELDS)] *= 1.95
    app, info = run(frozen, fetched)
    assert info["cut_at"] == str(NEW[5].date())
    assert list(app.index) == list(NEW[:5]) and info["status"] == PE.STATUS_ENDED
    # the first appended bar is measured against the last frozen close
    jump = true.copy()
    jump.loc[jump.index >= NEW[0], list(PE.PRICE_FIELDS)] *= 0.15
    app, info = run(frozen, jump)
    assert info["cut_at"] == str(NEW[0].date()) and len(app) == 0
    assert info["status"] == PE.STATUS_NO_NEW
    # 79% is inside the rule
    mild = true.copy()
    mild.loc[mild.index >= NEW[5], list(PE.PRICE_FIELDS)] *= 1.70
    _, info = run(frozen, mild)
    assert info["cut_at"] is None and info["status"] == PE.STATUS_EXTENDED


def test_frozen_series_that_ended_early_uses_its_own_last_bars():
    true = quoted()
    frozen = true.loc[OLD].copy()
    frozen.loc[OLD[-3:], :] = np.nan                 # halted before the end
    fetched = true.copy()
    fetched[list(PE.PRICE_FIELDS)] *= 0.5
    app, info = run(frozen, fetched)
    assert info["status"] == PE.STATUS_EXTENDED and info["f"] == pytest.approx(2.0)
    assert app.index[0] == NEW[0]                    # nothing on a frozen date


def test_volume_factor_falls_back_to_one_without_pairs():
    true = quoted()
    frozen = true.loc[OLD].copy()
    frozen["volume"] = 0.0
    app, info = run(frozen, true)
    assert info["g"] == 1.0 and info["status"] == PE.STATUS_EXTENDED


def test_bars_outside_the_session_calendar_are_dropped():
    true = quoted()
    frozen = true.loc[OLD]
    sessions = NEW.delete(3)                         # a market holiday
    app, info = run(frozen, true, sessions=sessions, end=sessions[-1])
    assert NEW[3] not in app.index and info["n_appended"] == len(NEW) - 1
    assert info["status"] == PE.STATUS_EXTENDED


def make_cache(names=("AAA", "BBB", "CCC")):
    panel = {f: pd.DataFrame({n: bars(OLD, 50.0 + 10 * i)[f]
                              for i, n in enumerate(names)})
             for f in PE.FIELDS}
    macro = pd.DataFrame({"SPY": bars(OLD, 500.0)["close"],
                          "VIX": bars(OLD, 20.0, 0.01)["close"]})
    return {"panel": panel, "macro": macro, "sector_map": {"AAA": "Tech"}}


def make_fetch(names=("AAA", "BBB", "CCC")):
    idx = OLD.append(NEW)
    raw = {n: bars(idx, 50.0 + 10 * i) for i, n in enumerate(names)}
    raw_macro = {"SPY": bars(idx, 500.0), "VIX": bars(idx, 20.0, 0.01)}
    return raw, raw_macro


def test_build_extended_keeps_history_bit_identical():
    frozen = make_cache()
    raw, raw_macro = make_fetch()
    raw["BBB"] = raw["BBB"] * 0.9                    # dividend-like factor
    del raw["CCC"]                                   # Yahoo serves nothing
    ext, man = PE.build_extended(frozen, raw, raw_macro, end=str(END.date()))
    PE.check_history_identical(frozen, ext)
    close = ext["panel"]["close"]
    assert len(close) == len(OLD) + len(NEW)
    assert list(close.columns) == ["AAA", "BBB", "CCC"]
    assert close["CCC"].loc[NEW].isna().all()        # ends with the frozen panel
    assert close["AAA"].loc[NEW].notna().all()
    assert man["counts"] == {PE.STATUS_EXTENDED: 2, PE.STATUS_NOT_FETCHED: 1}
    assert man["n_unextended"] == 1 and man["sessions_appended"] == len(NEW)
    assert man["tickers"]["BBB"]["f"] == pytest.approx(1 / 0.9)
    assert PE.gate_problems(man) == []
    # the extended series is continuous across the splice
    step = close["BBB"].diff().loc[NEW[0]]
    assert step == pytest.approx(0.5, rel=1e-9)
    assert ext["macro"]["VIX"].loc[NEW].notna().all()
    assert ext["sector_map"] is frozen["sector_map"] or ext["sector_map"] == frozen["sector_map"]


def test_extension_keeps_the_frozen_index_type():
    """The real frozen panel is indexed in datetime64[ms] (parquet), a fetch
    in [ns]: the extended frame must keep the frozen type, and the identity
    check must pass on it."""
    frozen = make_cache()
    for f in frozen["panel"]:
        frozen["panel"][f].index = frozen["panel"][f].index.astype("datetime64[ms]")
        frozen["panel"][f].index.name = "Date"
    frozen["macro"].index = frozen["macro"].index.astype("datetime64[ms]")
    frozen["macro"].index.name = "Date"
    raw, raw_macro = make_fetch()                    # [ns]
    ext, man = PE.build_extended(frozen, raw, raw_macro, end=str(END.date()))
    close = ext["panel"]["close"]
    assert str(close.index.dtype) == "datetime64[ms]" and close.index.name == "Date"
    assert str(ext["macro"].index.dtype) == "datetime64[ms]"
    PE.check_history_identical(frozen, ext)
    assert close["AAA"].loc[NEW].notna().all() and len(close) == len(OLD) + len(NEW)
    assert man["counts"] == {PE.STATUS_EXTENDED: 3}


def test_integer_volume_columns_become_float_with_equal_values():
    """Frozen volume columns without a gap are stored as integers; the
    extended frame needs floats (an ended series has empty cells). Values
    must be exactly equal and the change is counted, not hidden."""
    frozen = make_cache()
    frozen["panel"]["volume"] = frozen["panel"]["volume"].astype("int64")
    raw, raw_macro = make_fetch()
    del raw["CCC"]
    ext, _ = PE.build_extended(frozen, raw, raw_macro, end=str(END.date()))
    retyped = PE.check_history_identical(frozen, ext)
    assert retyped["volume"] == 3 and retyped["close"] == 0 and retyped["macro"] == 0
    assert ext["panel"]["volume"]["AAA"].dtype == "float64"
    big = make_cache()
    big["panel"]["volume"] = big["panel"]["volume"].astype("int64")
    big["panel"]["volume"].iloc[0, 0] = 2 ** 53 + 1   # not exact as a float
    ext2, _ = PE.build_extended(big, raw, raw_macro, end=str(END.date()))
    with pytest.raises(AssertionError, match="integer too large"):
        PE.check_history_identical(big, ext2)


def test_identity_check_catches_a_changed_cell_or_column_order():
    frozen = make_cache()
    raw, raw_macro = make_fetch()
    ext, _ = PE.build_extended(frozen, raw, raw_macro, end=str(END.date()))
    bad = {**ext, "panel": dict(ext["panel"])}
    bad["panel"]["close"] = ext["panel"]["close"].copy()
    bad["panel"]["close"].iloc[3, 1] += 1e-9
    with pytest.raises(AssertionError):
        PE.check_history_identical(frozen, bad)
    bad["panel"]["close"] = ext["panel"]["close"][["BBB", "AAA", "CCC"]]
    with pytest.raises(AssertionError):
        PE.check_history_identical(frozen, bad)
    bad = {**ext, "macro": ext["macro"].copy()}
    bad["macro"].iloc[0, 0] = np.nan
    with pytest.raises(AssertionError):
        PE.check_history_identical(frozen, bad)


def test_stop_conditions(monkeypatch):
    frozen = make_cache()
    raw, raw_macro = make_fetch()
    del raw["CCC"], raw["BBB"]
    _, man = PE.build_extended(frozen, raw, raw_macro, end=str(END.date()))
    assert man["n_unextended"] == 2 and PE.gate_problems(man) == []
    monkeypatch.setattr(PE, "MAX_UNEXTENDED", 1)
    assert any("rule 10" in p for p in PE.gate_problems(man))
    monkeypatch.setattr(PE, "MAX_UNEXTENDED", 31)
    raw_macro["VIX"] = raw_macro["VIX"].loc[raw_macro["VIX"].index <= NEW[3]]
    _, man = PE.build_extended(frozen, raw, raw_macro, end=str(END.date()))
    assert any("macro VIX" in p for p in PE.gate_problems(man))
    del raw_macro["SPY"]
    with pytest.raises(RuntimeError):
        PE.build_extended(frozen, raw, raw_macro, end=str(END.date()))


def test_raw_fetch_round_trip(tmp_path):
    raw, raw_macro = make_fetch()
    p = tmp_path / "x" / "raw.parquet"
    PE.save_raw(raw, raw_macro, p)
    r2, m2 = PE.load_raw(p)
    assert sorted(r2) == sorted(raw) and sorted(m2) == sorted(raw_macro)
    pd.testing.assert_frame_equal(r2["AAA"], raw["AAA"], check_names=False,
                                  check_freq=False)
    pd.testing.assert_frame_equal(m2["VIX"], raw_macro["VIX"], check_names=False,
                                  check_freq=False)


def test_normalize_handles_both_yfinance_shapes():
    idx = pd.date_range("2026-03-02", periods=3, tz="America/New_York")
    hist = pd.DataFrame({"Open": [1.0, 2, 3], "High": [1.0, 2, 3], "Low": [1.0, 2, 3],
                         "Close": [1.0, 2, 3], "Volume": [10, 20, 30],
                         "Dividends": [0.0, 0, 0], "Stock Splits": [0.0, 0, 0]},
                        index=idx)
    out = PE._normalize(hist)
    assert list(out.columns) == ["open", "high", "low", "close", "volume"]
    assert out.index.tz is None and str(out.index[0].date()) == "2026-03-02"
    assert PE._normalize(hist.iloc[0:0]) is None
    allnan = hist.astype(float)
    allnan.loc[:, :] = np.nan
    assert PE._normalize(allnan) is None


# ═══════════════════════════════════════════════════════════════════════════
# Harness wiring: panel choice (exp_lib) and the selection's record (wf_select)
# ═══════════════════════════════════════════════════════════════════════════

import json      # noqa: E402
import pickle    # noqa: E402

import exp_lib   # noqa: E402
import wf_select as WS  # noqa: E402


@pytest.fixture
def clean_exp_lib(monkeypatch):
    """exp_lib with an empty memo and no panel override; restored after."""
    saved = dict(exp_lib._CACHE)
    exp_lib._CACHE.clear()
    monkeypatch.delenv(exp_lib.PANEL_ENV, raising=False)
    yield exp_lib
    exp_lib._CACHE.clear()
    exp_lib._CACHE.update(saved)


def write_panel(path, cache):
    with open(path, "wb") as f:
        pickle.dump(cache, f)
    return path


def test_default_panel_is_the_frozen_file(clean_exp_lib):
    assert exp_lib.panel_path() == exp_lib.ROOT / "data_cache.pkl"
    assert exp_lib.panel_tag() is None


def test_panel_override_and_its_own_weight_folder(clean_exp_lib, monkeypatch, tmp_path):
    p = write_panel(tmp_path / "data_cache_2026-04-30.pkl", make_cache())
    monkeypatch.setenv(exp_lib.PANEL_ENV, str(p))
    assert exp_lib.panel_path() == p
    tag = exp_lib.panel_tag()
    assert tag == "panel_" + PE.sha256_file(p)[:12]
    panel, macro, sm = exp_lib.load_cache()
    assert list(panel["close"].columns) == ["AAA", "BBB", "CCC"]
    monkeypatch.setattr(exp_lib, "WEIGHTS_STORE", tmp_path / "ws")
    (tmp_path / "ws").mkdir()
    calls = []

    def builder():
        calls.append(1)
        return pd.DataFrame({"AAA": [1.0]}, index=OLD[:1])

    w1 = exp_lib.cached_weights("catalog_x", builder)
    w2 = exp_lib.cached_weights("catalog_x", builder)
    assert len(calls) == 1 and w1.equals(w2)
    stored = list((tmp_path / "ws").rglob("*.parquet"))
    assert [s.parent.name for s in stored] == [tag]
    # the frozen panel's frames live at the top level and are not touched
    monkeypatch.delenv(exp_lib.PANEL_ENV)
    assert exp_lib.panel_tag() is None
    exp_lib.cached_weights("catalog_x", builder)
    assert len(calls) == 2
    assert (tmp_path / "ws" / f"catalog_x__{exp_lib._CODE_HASH}.parquet").exists()
    # relative names resolve against the repo root
    monkeypatch.setenv(exp_lib.PANEL_ENV, "data_cache_2099-12-31.pkl")
    assert exp_lib.panel_path() == exp_lib.ROOT / "data_cache_2099-12-31.pkl"


def test_load_cache_follows_a_panel_change(clean_exp_lib, monkeypatch, tmp_path):
    a = write_panel(tmp_path / "data_cache_a.pkl", make_cache(("AAA",)))
    b = write_panel(tmp_path / "data_cache_b.pkl", make_cache(("BBB", "CCC")))
    monkeypatch.setenv(exp_lib.PANEL_ENV, str(a))
    assert list(exp_lib.load_cache()[0]["close"].columns) == ["AAA"]
    pu_a = exp_lib.union_prices_cached()
    monkeypatch.setenv(exp_lib.PANEL_ENV, str(b))
    assert list(exp_lib.load_cache()[0]["close"].columns) == ["BBB", "CCC"]
    pu_b = exp_lib.union_prices_cached()
    assert "AAA" in pu_a.columns and "AAA" not in pu_b.columns


def test_data_revision_record_unchanged_for_the_frozen_panel(clean_exp_lib):
    """The record sealed in selection_2026.json must be what the function
    returns today for the frozen panel — nothing about the bootstrap moves."""
    sealed = WS.load_selection(WS.selection_path(2026))["data_revision"]
    assert WS.data_revision_info() == sealed


def test_data_revision_for_an_extended_panel(clean_exp_lib, monkeypatch, tmp_path):
    wf = tmp_path / "wf"
    wf.mkdir()
    monkeypatch.setattr(WS.W, "WF_DIR", wf)
    monkeypatch.setattr(WS, "ROOT", tmp_path)
    frozen = write_panel(tmp_path / "data_cache.pkl", make_cache())
    monkeypatch.setattr(exp_lib, "DEFAULT_PANEL", frozen)
    ext = write_panel(tmp_path / "data_cache_2026-04-30.pkl", make_cache(("AAA", "BBB")))
    monkeypatch.setenv(exp_lib.PANEL_ENV, str(ext))
    man_path = wf / "panel_extension_2026-04-30.manifest.json"
    with pytest.raises(FileNotFoundError):
        WS.data_revision_info()
    man = {"rule": "r.md", "last_session": "2026-04-30",
           "frozen_panel": {"sha256": PE.sha256_file(frozen), "last_date": "2026-03-27"},
           "extended_panel": {"sha256": "0" * 64}}
    man_path.write_text(json.dumps(man))
    with pytest.raises(ValueError, match="is not the panel"):
        WS.data_revision_info()
    man["extended_panel"]["sha256"] = PE.sha256_file(ext)
    man["frozen_panel"]["sha256"] = "1" * 64
    man_path.write_text(json.dumps(man))
    with pytest.raises(ValueError, match="different frozen panel"):
        WS.data_revision_info()
    man["frozen_panel"]["sha256"] = PE.sha256_file(frozen)
    man_path.write_text(json.dumps(man))
    info = WS.data_revision_info()
    assert info["data_cache_pkl"] == {"path": ext.name, "sha256": PE.sha256_file(ext)}
    assert info["extends"] == {"path": "data_cache.pkl",
                               "sha256": PE.sha256_file(frozen),
                               "last_date": "2026-03-27"}
    assert info["extension_manifest"]["sha256"] == PE.sha256_file(man_path)
    assert info["extension_manifest"]["path"] == "wf/panel_extension_2026-04-30.manifest.json"
    assert info["strategies_code_hash"] == exp_lib._CODE_HASH
    bad = write_panel(tmp_path / "other.pkl", make_cache())
    monkeypatch.setenv(exp_lib.PANEL_ENV, str(bad))
    with pytest.raises(ValueError, match="data_cache_<end>"):
        WS.data_revision_info()


def test_selection_refuses_a_panel_that_stops_short(clean_exp_lib, monkeypatch, tmp_path):
    p = write_panel(tmp_path / "data_cache_x.pkl", make_cache())   # ends 2026-03-27
    monkeypatch.setenv(exp_lib.PANEL_ENV, str(p))
    WS.check_panel_reaches("2026-03-29")            # weekend after the last bar
    WS.check_panel_reaches("2026-03-31")            # four days of slack
    with pytest.raises(ValueError, match="before the 2026-04-01 cutoff"):
        WS.check_panel_reaches("2026-04-01")
    # run_selection refuses BEFORE any scoring for a leg that is not ledgered
    monkeypatch.setattr(WS, "gather_scores",
                        lambda *a, **k: pytest.fail("scoring ran"))
    with pytest.raises(ValueError, match="cutoff"):
        WS.run_selection("2026-12-31", out_dir=tmp_path / "sel")
    assert not (tmp_path / "sel").exists()


def test_ledgered_leg_needs_no_panel_check(clean_exp_lib, monkeypatch, tmp_path):
    """The 2026 bootstrap leg is reused from the v1 ledger: nothing is
    scored, so a panel check there would be a false refusal."""
    spec = WS.W2.load_spec_v2()
    assert WS._leg_already_ledgered(2026, spec) is True
    assert WS._leg_already_ledgered(2027, spec) is False
    monkeypatch.setattr(WS, "check_panel_reaches",
                        lambda c: pytest.fail("panel check ran"))
    out = WS.run_selection("2025-12-31", out_dir=tmp_path / "sel")
    sel = WS.load_selection(out)
    assert sel["picks"] == spec["bootstrap"]["picks"]
    assert sel["data_revision"] == WS.load_selection(WS.selection_path(2026))["data_revision"]
