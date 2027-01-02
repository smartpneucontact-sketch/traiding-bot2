"""PIT2 — the three live constructions on point-in-time S&P 500 membership,
to 2026-12-31. The measurement is fixed in results/v7/pit/PIT2_PREREG.md
(read it first); this file only carries it out.

    WF_PANEL_FILE=data_cache_2026-12-31.pkl \\
        /opt/anaconda3/bin/python exp_pit_live.py

Outputs
    results/v7/trials/pit2.csv          ledger, one row per run (tracked)
    results/v7/pit/pit2_results.csv     statistics per run and window (tracked)
    results/v7/pit/pit2_info.json       membership extension, checks, diagnostics
    results/v7/pit/pit2_equity.parquet  equity of every run (git-ignored)
    data_pit/raw/sp500_page_<date>.html the one fresh fetch (tracked, like the first)

Nothing here edits strategy code, the frozen panel or the frozen scrape.
Tests: validation/test_pit_live.py.
"""
from __future__ import annotations

import hashlib
import io
import json
import sys
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "validation"))

import data_pit                                                   # noqa: E402
import exp_lib                                                    # noqa: E402
import strategies as S                                            # noqa: E402
import strategies_v2 as S2                                        # noqa: E402
from engine_v2 import apply_gate                                  # noqa: E402
from exp_lib import TRIALS_DIR, cached_weights, load_cache, run_trial  # noqa: E402
from exp_pit_survivorship import _baseline_offuniverse_stats, _blend3  # noqa: E402
from metrics import summary as eq_summary                         # noqa: E402

FAMILY = "pit2"
LEDGER = TRIALS_DIR / f"{FAMILY}.csv"
OUT = ROOT / "results" / "v7" / "pit"
RESULTS_CSV = OUT / "pit2_results.csv"
INFO_JSON = OUT / "pit2_info.json"
EQUITY_PARQUET = OUT / "pit2_equity.parquet"

PANEL_END = pd.Timestamp("2026-12-31")
FROZEN_END = pd.Timestamp("2026-03-27")
# The two fresh fetches (PIT2_PREREG.md and its addendum 1): the constituents
# page, and the article its change log was moved to on 2026-08-11.
FRESH_PAGE = data_pit.RAW_DIR / "sp500_page_20270101.html"
FRESH_LOG_PAGE = data_pit.RAW_DIR / "sp500_changes_page_20270101.html"
CHANGES_URL = "https://en.wikipedia.org/wiki/Historical_components_of_the_S%26P_500"

TC_BPS, MARGIN_BPS, LEV_CAP = 5.0, 600.0, 2.0
LEVERAGES = (1.0, 2.0)
GATE_LOOKBACK, GATE_FULL, GATE_CASH = 60, 0.12, 0.30
FREEZE = dict(peak_lookback=21, freeze_dd_pct=0.12, unfreeze_within_pct=0.08,
              min_freeze_days=14)
NOTE = ("PIT2 measurement under pre-declared settings "
        "(results/v7/pit/PIT2_PREREG.md); not a search")

# Published rows the pipeline must reproduce on the frozen window (2x).
GATE_BASELINE = {"geo_monthly": (0.0368, 0.002), "sharpe": (1.06, 0.03),
                 "max_drawdown": (-0.603, 0.01)}
GATE_PIT = {"geo_monthly": (0.010843, 0.0005), "max_drawdown": (-0.5647, 0.005)}

# Live accounts, corrected series, close before the first trading day to the
# official 2026-12-31 close (bot OPS_LOG 2027-01-01).
LIVE = {"P": ("2026-07-17", -0.138989), "X": ("2026-07-20", -0.175284),
        "R": ("2026-07-24", -0.070194)}

WINDOWS = {
    "to_2026-03-27": (None, "2026-03-27"),
    "to_2026-12-31": (None, "2026-12-31"),
    "2019_on": ("2018-12-31", "2026-12-31"),
    "2023_on": ("2022-12-30", "2026-12-31"),
    "2024_on": ("2023-12-29", "2026-12-31"),
    "2026": ("2025-12-31", "2026-12-31"),
}


# ═══════════════════════════════════════════════════════════════════════════
# Membership to the panel's end — append only (pure functions)
# ═══════════════════════════════════════════════════════════════════════════

def _flat(col) -> str:
    """Header text of a (possibly two-level) column, lower case."""
    parts = col if isinstance(col, tuple) else (col,)
    return " ".join(str(p) for p in parts).lower()


def parse_constituents(html: str) -> pd.DataFrame:
    """Current constituents (ticker, security_name, cik) — the table with a
    'Symbol' and a 'CIK' column, wherever it sits on the page."""
    for t in pd.read_html(io.StringIO(html)):
        if "Symbol" in t.columns and "CIK" in t.columns:
            return pd.DataFrame({
                "ticker": t["Symbol"].astype(str).str.strip(),
                "security_name": t["Security"],
                "cik": t["CIK"],
            })
    raise ValueError("Wikipedia layout changed: no constituents table")


def parse_changes(html: str) -> pd.DataFrame:
    """Change-log events (date, ticker, action). The table is identified by
    its header — an effective date plus added/removed ticker columns — not
    by position or width: it moved to its own article on 2026-08-11 and
    gained a 'Refs' column (PIT2_PREREG.md, addendum 1)."""
    for t in pd.read_html(io.StringIO(html)):
        heads = [_flat(c) for c in t.columns]
        date = [k for k, h in enumerate(heads) if "effective" in h or h.startswith("date")]
        add = [k for k, h in enumerate(heads) if "added" in h and "ticker" in h]
        rem = [k for k, h in enumerate(heads) if "removed" in h and "ticker" in h]
        if len(date) == 1 and len(add) == 1 and len(rem) == 1:
            dates = pd.to_datetime(t.iloc[:, date[0]], format="%B %d, %Y")
            rows = []
            for d, a, r in zip(dates, t.iloc[:, add[0]], t.iloc[:, rem[0]]):
                if pd.notna(a):
                    rows.append((d, str(a).strip(), "add"))
                if pd.notna(r):
                    rows.append((d, str(r).strip(), "remove"))
            return pd.DataFrame(rows, columns=["date", "ticker", "action"]) \
                .sort_values(["date", "ticker"]).reset_index(drop=True)
    raise ValueError("Wikipedia layout changed: no change-log table")


def rename_map(frozen_current: pd.DataFrame,
               fresh_current: pd.DataFrame) -> tuple[dict, list]:
    """{fresh symbol: frozen symbol} for companies whose symbol changed
    between the two scrapes, matched by CIK. Share classes share a CIK, so
    the comparison is between the SETS of symbols per CIK: equal sets are no
    rename, a one-for-one difference is a rename, anything else is returned
    as ambiguous."""
    def by_cik(cur):
        out: dict = {}
        for t, c in zip(cur["ticker"], cur["cik"]):
            try:
                cik = int(c)
            except (TypeError, ValueError):
                continue                      # no CIK: cannot be matched
            out.setdefault(cik, set()).add(data_pit.normalize_ticker(t))
        return out
    a, b = by_cik(frozen_current), by_cik(fresh_current)
    ren, ambiguous = {}, []
    for cik in sorted(set(a) & set(b)):
        gone, new = a[cik] - b[cik], b[cik] - a[cik]
        if not gone and not new:
            continue
        if len(gone) == 1 and len(new) == 1:
            ren[next(iter(new))] = next(iter(gone))
        else:
            ambiguous.append({"cik": cik, "frozen": sorted(a[cik]),
                              "fresh": sorted(b[cik])})
    return ren, ambiguous


def apply_events(mem: pd.DataFrame, events: pd.DataFrame,
                 ren: dict) -> tuple[pd.DataFrame, list, list]:
    """Apply add/remove events forward in time to a bool membership frame.
    An event takes effect ON its date (the convention of data_pit). Returns
    (new frame, applied rows, problems). A removal of a non-member or an
    addition of a member is a problem and is NOT applied."""
    mem = mem.copy()
    applied, problems = [], []
    for _, ev in events.sort_values(["date", "action", "ticker"]).iterrows():
        d = pd.Timestamp(ev["date"])
        t = data_pit.normalize_ticker(ev["ticker"])
        t = ren.get(t, t)
        before = mem.index[mem.index < d]
        was = bool(mem[t].loc[before[-1]]) if (t in mem.columns and len(before)) else False
        row = {"date": str(d.date()), "ticker": t, "action": ev["action"]}
        if ev["action"] == "add":
            if was:
                problems.append({**row, "why": "addition of a member"})
                continue
            if t not in mem.columns:
                mem[t] = False
            mem.loc[mem.index >= d, t] = True
        else:
            if not was:
                problems.append({**row, "why": "removal of a non-member"})
                continue
            mem.loc[mem.index >= d, t] = False
        applied.append(row)
    return mem, applied, problems


def extend_membership(mem_frozen: pd.DataFrame, frozen_events: pd.DataFrame,
                      frozen_current: pd.DataFrame, fresh_events: pd.DataFrame,
                      fresh_current: pd.DataFrame, scrape_date: pd.Timestamp,
                      count_band: tuple[int, int] = data_pit.COUNT_BAND,
                      ) -> tuple[pd.DataFrame, dict]:
    """Frozen membership + the fresh log's events dated after the frozen
    scrape. Raises ValueError on any failed check (PIT2_PREREG.md)."""
    fresh_events = fresh_events.assign(date=pd.to_datetime(fresh_events["date"]))
    frozen_events = frozen_events.assign(date=pd.to_datetime(frozen_events["date"]))
    ren, ambiguous = rename_map(frozen_current, fresh_current)
    end = mem_frozen.index[-1]
    new = fresh_events[(fresh_events["date"] > scrape_date)
                       & (fresh_events["date"] <= end)]
    mem, applied, problems = apply_events(mem_frozen, new, ren)

    key = lambda df: set(zip(df["date"].dt.strftime("%Y-%m-%d"),          # noqa: E731
                             df["ticker"].map(data_pit.normalize_ticker),
                             df["action"]))
    old_part = fresh_events[fresh_events["date"] <= scrape_date]
    late = sorted(key(old_part) - key(frozen_events))
    dropped = sorted(key(frozen_events) - key(old_part))

    final = set(mem.columns[mem.iloc[-1].to_numpy(dtype=bool)])
    fresh_set = {ren.get(t, t) for t in
                 (data_pit.normalize_ticker(x) for x in fresh_current["ticker"])}
    counts = mem.sum(axis=1)
    after = counts[counts.index > scrape_date]
    info = {
        "scrape_date": str(scrape_date.date()),
        "renames_by_cik": ren,
        "ambiguous_cik": ambiguous,
        "n_new_events": int(len(new)),
        "applied": applied,
        "problems": problems,
        "only_in_frame_at_end": sorted(final - fresh_set),
        "only_in_fresh_table": sorted(fresh_set - final),
        "count_min_after": int(after.min()) if len(after) else None,
        "count_max_after": int(after.max()) if len(after) else None,
        "late_log_rows_not_applied": [list(x) for x in late],
        "frozen_rows_missing_in_fresh": [list(x) for x in dropped],
    }
    errors = []
    if ambiguous:
        errors.append(f"ambiguous symbol change for {len(ambiguous)} CIK(s)")
    if problems:
        errors.append(f"{len(problems)} event(s) could not be applied")
    if info["only_in_frame_at_end"] or info["only_in_fresh_table"]:
        errors.append("member set at the end differs from the fresh table")
    if len(after) and not (count_band[0] <= after.min() and after.max() <= count_band[1]):
        errors.append(f"daily count left {count_band}")
    info["errors"] = errors
    if errors:
        raise ValueError("membership extension stopped: " + "; ".join(errors)
                         + " | " + json.dumps({k: info[k] for k in (
                             "ambiguous_cik", "problems", "only_in_frame_at_end",
                             "only_in_fresh_table", "count_min_after",
                             "count_max_after")})[:1500])
    return mem, info


def _fetch(url: str) -> str:
    import urllib.request
    req = urllib.request.Request(url, headers={"User-Agent": data_pit.USER_AGENT})
    with urllib.request.urlopen(req, timeout=60) as resp:
        return resp.read().decode("utf-8")


def fresh_pages() -> tuple[str, str]:
    """(constituents page, change-log article) — each fetched once and kept
    as raw HTML; an existing file is read back, never fetched again."""
    out = []
    for path, url, why in (
            (FRESH_PAGE, data_pit.WIKI_URL, "PIT2 — constituents table"),
            (FRESH_LOG_PAGE, CHANGES_URL, "PIT2 — change log after 2026-07-14")):
        if not path.exists():
            path.write_text(_fetch(url))
            data_pit._write_meta(path, {
                "scraped_at": pd.Timestamp.now(tz="UTC").isoformat(),
                "source": url, "purpose": why})
        out.append(path.read_text())
    return out[0], out[1]


# ═══════════════════════════════════════════════════════════════════════════
# Sleeves
# ═══════════════════════════════════════════════════════════════════════════

def residual_momentum_eligible(px, macro, sector_map, eligible=None, *,
                               n_long=30, beta_mode="market_sector",
                               scale_mode="raw", lookback_long=252,
                               lookback_skip=21, rebal_freq=21) -> pd.DataFrame:
    """strategies_v2.residual_momentum with a selection-time eligibility
    filter. The loop is that function's, line for line; the one addition is
    the `_restrict_to_eligible` call before the top-n cut (the place the
    other sleeves apply it). With eligible=None the result is identical."""
    dates = px.index
    elig_asof = S._eligibility_asof(eligible, px.index) if eligible is not None else None
    w_list = []
    for i in range(len(dates)):
        if i % rebal_freq != 0 or i < lookback_long + lookback_skip:
            continue
        scores = S2._residual_momentum_scores(
            px.iloc[: i + 1], macro.iloc[: i + 1], sector_map,
            beta_mode=beta_mode, scale_mode=scale_mode,
            lookback_long=lookback_long, lookback_skip=lookback_skip,
        )
        if elig_asof is not None:
            scores = S._restrict_to_eligible(scores, elig_asof, dates[i])
        if len(scores) < n_long:
            continue
        top = scores.nlargest(n_long).index
        wrow = pd.Series(0.0, index=px.columns)
        wrow.loc[top] = 1.0 / n_long
        w_list.append(wrow.rename(dates[i]))
    if not w_list:
        return pd.DataFrame(index=dates, columns=px.columns).fillna(0.0)
    return pd.concat(w_list, axis=1).T


def membership_tag(mem: pd.DataFrame) -> str:
    return hashlib.sha256(
        pd.util.hash_pandas_object(mem, index=True).values.tobytes()
    ).hexdigest()[:10]


def build_sleeves(px, macro, sector_map, mem: pd.DataFrame | None) -> dict:
    """The five sleeves the three bundles use, on the research universe
    (mem None — the catalog cache keys of the pool, same builders) or with
    PIT eligibility (own keys, tagged by the membership frame)."""
    if mem is None:
        return {
            "xs30": cached_weights("catalog_xs_momentum_top30",
                                   lambda: S.xs_momentum(px, macro, n_long=30)),
            "xs50": cached_weights("catalog_xs_momentum_12_1",
                                   lambda: S.xs_momentum(px, macro, n_long=50)),
            "dual": cached_weights("catalog_dual_momentum_vol",
                                   lambda: S.dual_momentum_voltarget(px, macro, n_long=30)),
            "adapt": cached_weights("catalog_adaptive_voltarget_momentum",
                                    lambda: S.adaptive_voltarget_momentum(px, macro, n_long=30)),
            "resid": cached_weights(
                "sleeve_residual_mom_market_sector_raw_n30",
                lambda: S2.residual_momentum(px, macro, sector_map, n_long=30,
                                             beta_mode="market_sector",
                                             scale_mode="raw")),
        }
    tag = membership_tag(mem)
    return {
        "xs30": cached_weights(f"pit2__{tag}__xs_momentum_n30",
                               lambda: S.xs_momentum(px, macro, n_long=30, eligible=mem)),
        "xs50": cached_weights(f"pit2__{tag}__xs_momentum_n50",
                               lambda: S.xs_momentum(px, macro, n_long=50, eligible=mem)),
        "dual": cached_weights(f"pit2__{tag}__dual_momentum_voltarget_n30",
                               lambda: S.dual_momentum_voltarget(px, macro, n_long=30,
                                                                 eligible=mem)),
        "adapt": cached_weights(f"pit2__{tag}__adaptive_voltarget_n30",
                                lambda: S.adaptive_voltarget_momentum(px, macro, n_long=30,
                                                                      eligible=mem)),
        "resid": cached_weights(f"pit2__{tag}__residual_mom_market_sector_raw_n30",
                                lambda: residual_momentum_eligible(px, macro, sector_map, mem)),
    }


BLENDS = {"P": ("xs30", "dual", "adapt"),
          "X": ("resid", "dual", "adapt"),
          "R": ("dual", "xs30", "xs50")}
OVERLAYS = {"P": ("none", "gate"), "X": ("none", "gate_freeze"), "R": ("none",)}


def blend(sleeves: dict, key: str) -> pd.DataFrame:
    a, b, c = (sleeves[k] for k in BLENDS[key])
    return _blend3(a, b, c)


# ═══════════════════════════════════════════════════════════════════════════
# Overlays (daily multipliers on the pre-leverage book)
# ═══════════════════════════════════════════════════════════════════════════

def gated_book(base: pd.DataFrame, px: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """(daily un-gated book, gate multiplier) — validation/book_gate.py's
    own functions and its daily expansion."""
    from book_gate import book_drawdown_series, linear_ramp_gate   # validation/
    base_daily = base.reindex(px.index).ffill().fillna(0.0)
    dd = book_drawdown_series(base_daily, px, lookback=GATE_LOOKBACK)
    return base_daily, linear_ramp_gate(-dd, GATE_FULL, GATE_CASH)


def freeze_multiplier(macro: pd.DataFrame, index: pd.Index) -> pd.Series:
    fz = S.freeze_signal_spy_drawdown(macro, **FREEZE)
    return (1.0 - fz.astype(float)).reindex(index).ffill().fillna(1.0)


def overlay_stats(mult: pd.Series) -> dict:
    ann = 252.0 / len(mult)
    return {"engaged_days_per_year": float((mult < 0.999).sum() * ann),
            "full_cash_days_per_year": float((mult <= 1e-9).sum() * ann),
            "avg_multiplier": float(mult.mean()),
            "min_multiplier": float(mult.min())}


# ═══════════════════════════════════════════════════════════════════════════
# Runs and statistics
# ═══════════════════════════════════════════════════════════════════════════

def window_stats(eq: pd.Series, start: str | None, end: str) -> dict:
    s = eq.loc[:end] if start is None else eq.loc[start:end]
    s = s / s.iloc[0] * 100_000.0
    out = eq_summary(s, name="w")
    return {k: float(out[k]) for k in ("geo_monthly", "mean_monthly", "sharpe",
                                       "max_drawdown", "calmar", "ann_vol",
                                       "worst_month")} | {
        "total_return": float(s.iloc[-1] / s.iloc[0] - 1.0),
        "start": str(s.index[0].date()), "end": str(s.index[-1].date()),
        "n_days": int(len(s))}


def check_gate(stats: dict, gate: dict, what: str) -> list[str]:
    bad = []
    for k, (want, tol) in gate.items():
        if abs(stats[k] - want) > tol:
            bad.append(f"{what}: {k} {stats[k]:.5f} vs {want:.5f} ± {tol}")
    return bad


def main() -> int:
    t0 = time.time()
    if exp_lib.panel_tag() is None:
        print("run with WF_PANEL_FILE=data_cache_2026-12-31.pkl", file=sys.stderr)
        return 2
    panel, macro, sector_map = load_cache()
    px = panel["close"]
    if px.index[-1] != PANEL_END:
        print(f"panel ends {px.index[-1].date()}, expected {PANEL_END.date()}",
              file=sys.stderr)
        return 2
    info: dict = {"panel": {"file": exp_lib.panel_path().name,
                            "tag": exp_lib.panel_tag(),
                            "code_hash": exp_lib._CODE_HASH}}

    # ── membership ───────────────────────────────────────────────────────
    frozen_events, frozen_current = data_pit.fetch_sp500_events()   # no network
    scrape_date = pd.Timestamp(pd.Timestamp(
        frozen_events["scraped_at"].iloc[0]).date())
    mem_frozen = data_pit.membership_frame(px.index)                # guards inside
    # The frame PIT_REPORT.md used (frozen panel's index): must be the same
    # membership on every date both cover.
    old = data_pit.membership_frame(px.index[px.index <= FROZEN_END])
    if not mem_frozen.loc[:FROZEN_END].reindex(columns=old.columns).equals(old):
        raise ValueError("membership differs from the frame PIT_REPORT.md used")
    page, log_page = fresh_pages()
    fresh_current = parse_constituents(page)
    fresh_events = parse_changes(log_page)
    mem, ext = extend_membership(mem_frozen, frozen_events, frozen_current,
                                 fresh_events, fresh_current, scrape_date)
    same_before = bool(mem.loc[:scrape_date].reindex(columns=mem_frozen.columns)
                       .equals(mem_frozen.loc[:scrape_date]))
    if not same_before:
        raise ValueError("membership before the frozen scrape date changed")
    ext["identical_to_frozen_before_scrape"] = same_before
    ext["fresh_pages"] = {
        what: {"path": str(path.relative_to(ROOT)),
               "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
        for what, path in (("constituents", FRESH_PAGE), ("change_log", FRESH_LOG_PAGE))}
    ext["n_log_rows"] = int(len(fresh_events))
    ext["last_log_event"] = str(fresh_events["date"].max().date())
    ext["membership_tag"] = membership_tag(mem)
    info["membership"] = ext
    print(f"membership: {len(ext['applied'])} events applied after "
          f"{scrape_date.date()}, renames {ext['renames_by_cik']}, count "
          f"{ext['count_min_after']}..{ext['count_max_after']}")

    # ── sleeves, blends ──────────────────────────────────────────────────
    print("building sleeves (research universe) …")
    sl_res = build_sleeves(px, macro, sector_map, None)
    twin = residual_momentum_eligible(px.iloc[:900], macro.iloc[:900], sector_map, None)
    ref = S2.residual_momentum(px.iloc[:900], macro.iloc[:900], sector_map, n_long=30,
                               beta_mode="market_sector", scale_mode="raw")
    info["residual_twin_equals_original"] = bool(twin.equals(ref))
    if not info["residual_twin_equals_original"]:
        raise ValueError("residual twin differs from strategies_v2.residual_momentum")
    print("building sleeves (PIT) — slow on first run …")
    sl_pit = build_sleeves(px, macro, sector_map, mem)
    bases = {(k, u): blend(s, k) for k in BLENDS
             for u, s in (("research", sl_res), ("pit", sl_pit))}
    info["off_index_share_of_research_book"] = {
        k: _baseline_offuniverse_stats(bases[(k, "research")], mem, px) for k in BLENDS}
    fz = freeze_multiplier(macro, px.index)
    info["freeze"] = overlay_stats(fz)
    try:   # how much of the true index the panel cannot see, by year
        miss = data_pit.missing_name_report(px, mem)
        miss["year"] = pd.to_datetime(miss["date"]).dt.year
        info["missing_member_rate_by_year"] = {
            int(y): round(float(v), 4)
            for y, v in miss.groupby("year")["missing_rate"].mean().items()}
        miss.drop(columns=["year"]).to_csv(OUT / "pit2_missing_names.csv", index=False)
    except Exception as e:                                   # diagnostic only
        info["missing_member_rate_by_year"] = {"error": repr(e)[:200]}

    # ── runs ─────────────────────────────────────────────────────────────
    done = set(pd.read_csv(LEDGER)["name"]) if LEDGER.exists() else set()
    eqs = (pd.read_parquet(EQUITY_PARQUET) if EQUITY_PARQUET.exists()
           else pd.DataFrame(index=px.index))
    info["overlays"] = {}
    meta: dict[str, tuple] = {}
    for (k, u), base in bases.items():
        for ov in OVERLAYS[k]:
            if ov == "none":
                frame, daily = base, False
            else:
                base_daily, g = gated_book(base, px)
                mult = g * fz if ov == "gate_freeze" else g
                frame, daily = apply_gate(base_daily, mult), True
                info["overlays"][f"{k}_{u}_{ov}"] = overlay_stats(mult)
            for lev in LEVERAGES:
                name = f"pit2_{k}_{u}_{ov}_{lev:g}x"
                meta[name] = (k, u, ov, lev)
                if name in eqs.columns and name in done:
                    continue
                t1 = time.time()
                res = run_trial(
                    frame * lev, name=name, family=FAMILY, log=name not in done,
                    params={"construction": k, "sleeves": "+".join(BLENDS[k]),
                            "universe": u, "overlay": ov, "lev": lev,
                            "membership_tag": ext["membership_tag"],
                            "source": "exp_pit_live"},
                    window="full", exec_model="next_open", tc_bps=TC_BPS,
                    leverage_cap=LEV_CAP, margin_bps_annual=MARGIN_BPS,
                    weights_are_daily=daily, final=True, notes=NOTE)
                eqs[name] = res["equity"].reindex(eqs.index)
                eqs.to_parquet(EQUITY_PARQUET)
                done.add(name)
                print(f"[done] {name:34s} {time.time() - t1:5.1f}s")

    # ── statistics ───────────────────────────────────────────────────────
    rows = []
    for name, (k, u, ov, lev) in meta.items():
        eq = eqs[name].dropna()
        tags = {"name": name, "construction": k, "universe": u, "overlay": ov,
                "leverage": lev}
        wins = dict(WINDOWS)
        wins["live"] = (LIVE[k][0], "2026-12-31")
        for w, (a, b) in wins.items():
            rows.append({**tags, "window": w, **window_stats(eq, a, b)})
        for y in range(2017, 2027):
            prev = str(eq.loc[:f"{y - 1}-12-31"].index[-1].date())
            rows.append({**tags, "window": f"year_{y}",
                         **window_stats(eq, prev, f"{y}-12-31")})
    results = pd.DataFrame(rows)
    results.to_csv(RESULTS_CSV, index=False)

    def pick(name, window):
        r = results[(results["name"] == name) & (results["window"] == window)]
        return r.iloc[0].to_dict()

    failed = (check_gate(pick("pit2_P_research_none_2x", "to_2026-03-27"),
                         GATE_BASELINE, "gate 1 (published baseline)")
              + check_gate(pick("pit2_P_pit_none_2x", "to_2026-03-27"),
                           GATE_PIT, "gate 2 (PIT_REPORT row)"))
    info["fidelity_gates"] = {"failed": failed}
    info["live"] = {k: {"from": v[0], "account": v[1]} for k, v in LIVE.items()}
    INFO_JSON.write_text(json.dumps(info, indent=1, default=str) + "\n")
    print(f"wrote {RESULTS_CSV.relative_to(ROOT)} and {INFO_JSON.relative_to(ROOT)} "
          f"({time.time() - t0:.0f}s)")
    if failed:
        for f in failed:
            print("FIDELITY GATE FAILED:", f, file=sys.stderr)
        return 3
    return 0


if __name__ == "__main__":
    sys.exit(main())
