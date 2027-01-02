"""What to expect per month — reporting arithmetic on the PIT2 curves (2027-01-02).

NOT an experiment: no strategy is run, no ledger row is written, nothing here
was pre-registered. It re-reads the equity curves the PIT2 measurement already
produced (results/v7/pit/pit2_equity.parquet, see PIT2_REPORT.md) and answers
four questions the owner asked after that measurement:

  1. What does a month look like (spread of monthly returns, losing stretches)?
  2. How much of each curve is market exposure, and what is left after it
     (monthly regression on the index, SPY with dividends reinvested)?
  3. What did plain index exposure do over a long history — held, with one
     published trend rule, and with leverage? One ETF, so no universe or
     survivorship question. Conventions as in the program: 5 bp per side,
     6%/yr on the borrowed part, idle cash earns nothing.
  4. How often did a stretch as long as the time left to the 12-month verdicts
     reach the protocols' pass marks, or their kill levels?

Trend rule (Faber 2007, fixed before running): at each month-end close stay
invested for the next month if the close is above the average of the last N
month-end closes, else hold cash; decided at the month-end close, executed at
the NEXT session's close. N = 10 is the published rule; 8 and 12 are reported
beside it as a sensitivity check — all three are printed, none is selected.

Run:
    cd "Traiding 11" && WF_PANEL_FILE=data_cache_2026-12-31.pkl \
        /opt/anaconda3/bin/python3 report_expect.py
Writes results/v7/pit/expect_2027-01-02.json. The SPY history for question 3
is fetched once from Yahoo and frozen under data_ext/expect_2027-01-02/
(git-ignored); its sha256 is recorded in the output.
"""
from __future__ import annotations

import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

os.environ.setdefault("WF_PANEL_FILE", "data_cache_2026-12-31.pkl")
import exp_lib  # noqa: E402

ROOT = Path(__file__).resolve().parent
EQUITY = ROOT / "results/v7/pit/pit2_equity.parquet"
OUT = ROOT / "results/v7/pit/expect_2027-01-02.json"
SPY_DIR = ROOT / "data_ext/expect_2027-01-02"
SPY_FILE = SPY_DIR / "spy_adj_close.parquet"

FIN = 0.06 / 252          # financing on the borrowed part, per session
TC = 0.0005               # per side

CURVES = {
    "sp500_primary_2x": "pit2_P_pit_gate_2x",
    "sp500_candx_2x": "pit2_X_pit_gate_freeze_2x",
    "sp500_process_2x": "pit2_R_pit_none_2x",
    "sp500_primary_1x": "pit2_P_pit_gate_1x",
    "sp500_candx_1x": "pit2_X_pit_gate_freeze_1x",
    "sp500_process_1x": "pit2_R_pit_none_1x",
    "wide_primary_2x": "pit2_P_research_gate_2x",
    "wide_candx_2x": "pit2_X_research_gate_freeze_2x",
    "wide_process_2x": "pit2_R_research_none_2x",
    "wide_primary_1x": "pit2_P_research_gate_1x",
    "wide_candx_1x": "pit2_X_research_gate_freeze_1x",
    "wide_process_1x": "pit2_R_research_none_1x",
}

# Live accounts at the official 2026-12-31 close (bot scoreboard, OPS_LOG
# 2027-01-01) and the protocols' marks (protocol*.json, read only).
LIVE = {
    "primary": {"curve": "sp500_primary_2x", "equity": 66364.56, "baseline": 77077.52,
                "below_peak": -0.2866, "pass_geo": 0.018, "kill_dd": -0.45,
                "days_to_verdict": 368, "sessions_left": 136},
    "candx": {"curve": "sp500_candx_2x", "equity": 82471.65, "baseline": 100000.00,
              "below_peak": -0.2965, "pass_geo": None, "kill_dd": -0.40, "abs_dd": -0.35,
              "days_to_verdict": 366, "sessions_left": 137},
    "process": {"curve": "sp500_process_2x", "equity": 89603.31, "baseline": 96367.71,
                "below_peak": -0.2304, "pass_geo": 0.0165, "kill_dd": -0.45,
                "days_to_verdict": 368, "sessions_left": 141},
}


def monthly(eq: pd.Series) -> tuple[pd.Series, pd.Series]:
    eq = eq.dropna()
    m = eq.resample("ME").last()
    ret = m.pct_change()
    ret.iloc[0] = m.iloc[0] / eq.iloc[0] - 1
    return m, ret


def longest_underwater_days(eq: pd.Series) -> int:
    dd = eq / eq.cummax() - 1
    longest, start = 0, None
    for d, under in (dd < 0).items():
        if under and start is None:
            start = d
        if (not under) and start is not None:
            longest = max(longest, (d - start).days)
            start = None
    if start is not None:
        longest = max(longest, (eq.index[-1] - start).days)
    return longest


def month_picture(eq: pd.Series) -> dict:
    eq = eq.dropna()
    m, ret = monthly(eq)
    n = len(ret)
    base = pd.concat([pd.Series([eq.iloc[0]], index=[eq.index[0] - pd.Timedelta(days=1)]), m])
    r12 = (base / base.shift(12) - 1).dropna()
    dd = eq / eq.cummax() - 1
    return {
        "months": n,
        "geo_monthly": (m.iloc[-1] / eq.iloc[0]) ** (1 / n) - 1,
        "mean_monthly": ret.mean(), "median_monthly": ret.median(), "sd_monthly": ret.std(),
        "share_positive": (ret > 0).mean(),
        "p10": ret.quantile(0.10), "p25": ret.quantile(0.25), "p75": ret.quantile(0.75), "p90": ret.quantile(0.90),
        "worst_month": ret.min(), "best_month": ret.max(),
        "share_ge_3pct": (ret >= 0.03).mean(), "share_le_minus5pct": (ret <= -0.05).mean(),
        "share_le_minus10pct": (ret <= -0.10).mean(),
        "share_12m_negative": (r12 < 0).mean(), "worst_12m": r12.min(), "median_12m": r12.median(),
        "max_drawdown": dd.min(), "below_peak_at_end": dd.iloc[-1],
        "peak_date": str(eq.idxmax().date()),
        "longest_below_peak_months": longest_underwater_days(eq) / 30.4375,
    }


def exposure(ret: pd.Series, mkt: pd.Series) -> dict:
    x, y = mkt.values, ret.values
    X = np.column_stack([np.ones_like(x), x])
    coef, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ coef
    s2 = resid @ resid / (len(y) - 2)
    cov = s2 * np.linalg.inv(X.T @ X)
    sd = y.std(ddof=1)
    out = {"months": len(y), "beta": coef[1], "alpha_monthly": coef[0], "alpha_t": coef[0] / np.sqrt(cov[0, 0]),
           "corr": np.corrcoef(x, y)[0, 1], "sd_monthly": sd, "resid_sd_monthly": np.sqrt(s2)}
    # rough compounding estimate at two market means: the measured one and a long-run one
    for tag, mkt_mean in (("at_measured_market", float(mkt.mean())), ("at_long_run_market_0.9pct", 0.009)):
        arith = coef[0] + coef[1] * mkt_mean
        out[f"arith_{tag}"] = arith
        out[f"geo_approx_{tag}"] = arith - sd ** 2 / 2
    return out


def spy_history() -> tuple[pd.Series, dict]:
    if not SPY_FILE.exists():
        import yfinance as yf
        raw = yf.download("SPY", start="1993-01-01", end="2027-01-01", auto_adjust=True, progress=False)
        close = raw["Close"]
        if isinstance(close, pd.DataFrame):
            close = close.iloc[:, 0]
        close = close.dropna()
        close.index = pd.to_datetime(close.index).tz_localize(None)
        SPY_DIR.mkdir(parents=True, exist_ok=True)
        close.rename("SPY").to_frame().to_parquet(SPY_FILE)
        (SPY_DIR / "fetch_info.json").write_text(json.dumps({
            "source": "yfinance SPY auto_adjust=True", "yfinance": yf.__version__,
            "fetched_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "rows": int(len(close)), "first": str(close.index[0].date()), "last": str(close.index[-1].date()),
        }, indent=1))
    close = pd.read_parquet(SPY_FILE)["SPY"]
    info = json.loads((SPY_DIR / "fetch_info.json").read_text())
    info["sha256"] = hashlib.sha256(SPY_FILE.read_bytes()).hexdigest()
    return close, info


def trend_position(close: pd.Series, n: int) -> pd.Series:
    last = close.groupby([close.index.year, close.index.month]).tail(1)
    sma = last.rolling(n).mean()
    sig = (last > sma).astype(float)
    sig[sma.isna()] = np.nan
    return sig.reindex(close.index).ffill().shift(2)   # decided at close M, traded at close M+1


def index_daily(close: pd.Series, lev: float, pos: pd.Series | None = None) -> pd.Series:
    r = close.pct_change().fillna(0.0)
    p = pd.Series(1.0, index=close.index) if pos is None else pos
    turn = p.diff().abs().fillna(0.0)
    return lev * p * r - (lev - 1.0) * p * FIN - TC * lev * turn


def index_row(d: pd.Series, start: str, end: str) -> dict:
    d = d.loc[start:end].dropna()
    eq = (1 + d).cumprod()
    months = (d.index[-1] - d.index[0]).days / 365.25 * 12
    geo = eq.iloc[-1] ** (1 / months) - 1
    dd = eq / eq.cummax() - 1
    yr = eq.resample("YE").last().pct_change().dropna()
    m = eq.resample("ME").last().pct_change().dropna()
    return {"geo_monthly": geo, "per_year": (1 + geo) ** 12 - 1, "sharpe": d.mean() / d.std() * np.sqrt(252),
            "max_drawdown": dd.min(), "worst_year": yr.min(), "worst_month": m.min(), "sd_monthly": m.std(),
            "losing_years": int((yr < 0).sum()), "years": int(len(yr)),
            "longest_below_peak_years": longest_underwater_days(eq) / 365.25}


def pass_marks(e: pd.DataFrame) -> dict:
    out = {}
    for name, a in LIVE.items():
        s = e[CURVES[a["curve"]]].dropna().values
        h = a["sessions_left"]
        ends = np.array([s[i + h] / s[i] - 1 for i in range(len(s) - h)])
        mins = np.array([s[i:i + h + 1].min() / s[i] - 1 for i in range(len(s) - h)])
        kill = (1 + a["kill_dd"]) / (1 + a["below_peak"]) - 1     # further fall from today that reaches the kill level
        back = a["baseline"] / a["equity"] - 1                    # gain from today that returns to the baseline
        row = {"windows": int(len(ends)), "sessions": h, "further_fall_to_kill": kill, "share_kill": float((mins <= kill).mean()),
               "gain_back_to_baseline": back, "share_back_to_baseline_no_kill": float(((ends >= back) & (mins > kill)).mean()),
               "median_end": float(np.median(ends)), "p10_end": float(np.quantile(ends, 0.1)), "p90_end": float(np.quantile(ends, 0.9))}
        if a.get("pass_geo"):
            months = a["days_to_verdict"] / 30.4375
            need = a["baseline"] * (1 + a["pass_geo"]) ** months / a["equity"] - 1
            row.update({"pass_geo_monthly": a["pass_geo"], "gain_needed_for_pass_mark": need,
                        "share_pass_mark_no_kill": float(((ends >= need) & (mins > kill)).mean())})
        if a.get("abs_dd"):
            fall = (1 + a["abs_dd"]) / (1 + a["below_peak"]) - 1
            row.update({"further_fall_to_abs_backstop": fall, "share_abs_backstop_breached": float((mins <= fall).mean())})
        out[name] = row
    return out


def clean(o):
    if isinstance(o, dict):
        return {k: clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    if isinstance(o, (np.floating, float)):
        return None if not np.isfinite(o) else round(float(o), 6)
    if isinstance(o, np.integer):
        return int(o)
    return o


def main() -> None:
    e = pd.read_parquet(EQUITY)
    _, macro, _ = exp_lib.load_cache()
    spy = macro["SPY"].dropna().loc[e.index[0]:e.index[-1]]
    r = spy.pct_change().fillna(0.0)
    idx1 = 100000.0 * (1 + r).cumprod()
    idx2 = 100000.0 * (1 + 2 * r - FIN).cumprod()
    idx2.iloc[0] = 100000.0
    curves = {k: e[c] for k, c in CURVES.items()}
    curves["index_1x"], curves["index_2x"] = idx1, idx2

    picture = {k: month_picture(v) for k, v in curves.items()}
    _, mkt = monthly(idx1)
    expo = {k: exposure(monthly(v)[1], mkt) for k, v in curves.items() if k != "index_1x"}
    sub = {}
    for k in ("sp500_primary_2x", "sp500_process_2x", "wide_primary_2x", "wide_process_2x"):
        ret = monthly(curves[k])[1]
        sub[k] = {f"{a}..{b}": {kk: vv for kk, vv in exposure(ret.loc[a:b], mkt.loc[a:b]).items()
                                if kk in ("months", "beta", "alpha_monthly", "alpha_t")}
                  for a, b in (("2016-04", "2021-08"), ("2021-09", "2026-12"), ("2023-01", "2026-12"))}

    close, spy_info = spy_history()
    windows = [("1994-01-03", "2026-12-31"), ("2000-01-03", "2012-12-31"), ("2016-04-01", "2026-12-31")]
    pos = {n: trend_position(close, n) for n in (10, 8, 12)}
    index_tbl = {}
    for start, end in windows:
        rows = {f"hold_{lev:g}x": index_row(index_daily(close, lev), start, end) for lev in (1.0, 1.5, 2.0)}
        for n in (10, 8, 12):
            for lev in (1.0, 1.5, 2.0):
                rows[f"trend{n}m_{lev:g}x"] = index_row(index_daily(close, lev, pos[n]), start, end)
        index_tbl[f"{start}..{end}"] = rows
    trend_info = {f"{n}m": {"share_invested": float(pos[n].loc["1994-01-03":"2026-12-31"].mean()),
                            "switches": int(pos[n].loc["1994-01-03":"2026-12-31"].diff().abs().sum())} for n in pos}

    out = clean({
        "generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "note": "Reporting arithmetic on the PIT2 curves; no strategy run, no ledger row, not pre-registered. "
                "The index section is a single-ETF calculation on one Yahoo fetch.",
        "inputs": {"equity": str(EQUITY.relative_to(ROOT)), "panel": exp_lib.panel_path().name,
                   "code_hash": exp_lib._CODE_HASH, "spy_fetch": spy_info},
        "month_picture": picture, "market_exposure": expo, "market_exposure_subperiods": sub,
        "index_long_history": index_tbl, "trend_rule": trend_info, "pass_marks": pass_marks(e),
    })
    OUT.write_text(json.dumps(out, indent=1))

    pd.set_option("display.width", 250)
    pct = lambda d, keys: {k: round(d[k] * 100, 2) for k in keys}   # noqa: E731
    print("month picture, %")
    print(pd.DataFrame({k: pct(v, ["geo_monthly", "sd_monthly", "share_positive", "p10", "p90", "worst_month", "best_month",
                                   "share_le_minus10pct", "share_12m_negative", "max_drawdown", "below_peak_at_end"])
                        for k, v in out["month_picture"].items()}).T.to_string())
    print("\nmarket exposure")
    print(pd.DataFrame(out["market_exposure"]).T[["beta", "alpha_monthly", "alpha_t", "sd_monthly",
          "geo_approx_at_measured_market", "geo_approx_at_long_run_market_0.9pct"]].round(4).to_string())
    for w, rows in out["index_long_history"].items():
        print(f"\nindex {w}")
        print(pd.DataFrame(rows).T[["geo_monthly", "per_year", "sharpe", "max_drawdown", "worst_year", "losing_years"]].round(4).to_string())
    print("\npass marks")
    print(json.dumps(out["pass_marks"], indent=1))
    print("\nwrote", OUT.relative_to(ROOT))


if __name__ == "__main__":
    main()
