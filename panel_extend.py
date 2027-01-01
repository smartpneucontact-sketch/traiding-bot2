"""Append-only extension of the frozen research panel to a selection cutoff.

The rule this file implements was fixed before any bar was fetched:
results/v7/wf/PANEL_EXTENSION_2026-12-31_PREREG.md (read it first). In one
line: the frozen panel (data_cache.pkl) stays bit-identical, and bars after
its last date are appended per ticker from a fresh Yahoo fetch, chain-
linked to the frozen series at its last bar (rules 4' and 5' of the
rule's addendum 1).

    /opt/anaconda3/bin/python panel_extend.py            # fetch + build + checks
    /opt/anaconda3/bin/python panel_extend.py --no-fetch # rebuild from the kept raw fetch

Outputs
    data_ext/<end>/raw_fetch.parquet          the fetch as received (git-ignored)
    data_cache_<end>.pkl                      extended panel (git-ignored)
    results/v7/wf/panel_extension_<end>.manifest.json   per-ticker record (tracked)

The frozen file is never opened for writing. Nothing here looks at a
strategy or a score. Tests: validation/test_panel_extend.py.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
FROZEN_PANEL = ROOT / "data_cache.pkl"
FROZEN_SHA256 = "53d148f19121fcbfd44c82ed52b7bbb2df9569f8de89554196a592e5e828e5c0"

END = "2026-12-31"            # selection cutoff the panel must reach
FETCH_START = "2026-02-02"    # overlap with the frozen panel for the splice
N_SPLICE = 10                 # last frozen bars checked by the gate
MIN_COMMON = 5                # of them that must exist in the fetch
NOISE = 0.0005                # a ratio change within this is noise
MAX_DIV_STEP = 0.05           # one downward step up to this is a dividend
MIN_VOL_PAIRS = 3             # volume pairs needed for a volume factor
MAX_ABS_RET = 0.80            # loader's outlier threshold (point in time)
MAX_UNEXTENDED = 31           # 3% of 1,040: stop condition (rule 10)
FIELDS = ("close", "open", "high", "low", "volume")
PRICE_FIELDS = ("open", "high", "low", "close")
MACRO_YF = {"VIX": "^VIX", "SP500": "^GSPC"}   # every other macro name is its own symbol

STATUS_EXTENDED = "extended"            # reaches the last session
STATUS_ENDED = "ended_early"            # bars appended, stop before the last session
STATUS_NO_NEW = "no_new_bars"           # splice fine, nothing after the frozen end
STATUS_NOT_FETCHED = "not_fetched"      # Yahoo returned nothing
STATUS_NO_OVERLAP = "no_overlap"        # fewer than MIN_COMMON common bars
STATUS_INCONSISTENT = "splice_inconsistent"
UNEXTENDED = (STATUS_NOT_FETCHED, STATUS_NO_OVERLAP, STATUS_INCONSISTENT)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ═══════════════════════════════════════════════════════════════════════════
# Splice (pure — no I/O)
# ═══════════════════════════════════════════════════════════════════════════

def splice_one(
    frozen: pd.DataFrame,
    fetched: pd.DataFrame | None,
    *,
    splice_date: pd.Timestamp,
    end: pd.Timestamp,
    sessions: pd.DatetimeIndex,
) -> tuple[pd.DataFrame, dict]:
    """Bars to append for one series, on the frozen basis, plus its record.

    `frozen` holds the series' frozen columns (at least "close"; "volume"
    and the other price fields when present), `fetched` the fresh bars with
    the same column names. The returned frame is indexed by the appended
    dates only (a subset of `sessions`), never by a frozen date.
    """
    cols = [c for c in FIELDS if c in frozen.columns]
    empty = pd.DataFrame(columns=cols, dtype="float64")
    info: dict = {"status": None, "f": None, "g": None, "n_common": 0,
                  "max_step": None, "div_step": None, "n_appended": 0,
                  "last_date": None, "cut_at": None}
    old_close = frozen["close"].dropna()
    if len(old_close):
        info["last_date"] = str(old_close.index[-1].date())
    if fetched is None or len(fetched) == 0 or "close" not in fetched.columns:
        info["status"] = STATUS_NOT_FETCHED
        return empty, info
    new_close = fetched["close"].dropna()
    tail = old_close.index[-N_SPLICE:]
    common = [d for d in tail if d in new_close.index
              and old_close[d] > 0 and new_close[d] > 0]
    info["n_common"] = len(common)
    # Rule 4' (addendum 1): the factor is taken ON the last frozen bar, so
    # that bar itself must be in the fetch.
    if len(common) < MIN_COMMON or common[-1] != old_close.index[-1]:
        info["status"] = STATUS_NO_OVERLAP
        return empty, info
    ratios = (old_close[common] / new_close[common]).astype(float)
    f = float(ratios.iloc[-1])
    # Rule 5': bar-to-bar changes of the ratio are noise, except ONE drop
    # of at most MAX_DIV_STEP — a cash dividend that went ex in the frozen
    # panel's last days and was not yet in its adjusted prices.
    chg = ratios.pct_change().dropna()
    drops = chg[chg < -NOISE]
    rises = chg[chg > NOISE]
    info["f"] = f
    info["max_step"] = float(chg.abs().max()) if len(chg) else 0.0
    if len(drops):
        info["div_step"] = {"date": str(drops.index[0].date()),
                            "size": float(drops.iloc[0])}
    consistent = (np.isfinite(f) and f > 0 and len(rises) == 0
                  and len(drops) <= 1
                  and (len(drops) == 0 or float(drops.iloc[0]) >= -MAX_DIV_STEP))
    if not consistent:
        info["status"] = STATUS_INCONSISTENT
        return empty, info
    g = 1.0
    if "volume" in frozen.columns and "volume" in fetched.columns:
        ov, nv = frozen["volume"].reindex(common), fetched["volume"].reindex(common)
        ok = (ov > 0) & (nv > 0)
        if int(ok.sum()) >= MIN_VOL_PAIRS:
            g = float((ov[ok] / nv[ok]).median())
    info["g"] = g

    app = fetched.loc[(fetched.index > splice_date) & (fetched.index <= end)]
    app = app.loc[app.index.isin(sessions)]
    app = app.loc[app["close"].notna()]
    out = pd.DataFrame(index=app.index, columns=cols, dtype="float64")
    for c in cols:
        if c not in app.columns:
            continue
        out[c] = app[c].astype(float) * (g if c == "volume" else f)
    # Outlier rule, point in time: cut before the first appended bar that
    # moves more than MAX_ABS_RET from the previous close (the first one is
    # measured against the last frozen close).
    if len(out):
        prev = pd.concat([old_close.iloc[-1:], out["close"]]).shift(1).iloc[1:]
        ret = out["close"] / prev.values - 1.0
        bad = ret.abs() > MAX_ABS_RET
        if bool(bad.any()):
            first = bad.idxmax()
            info["cut_at"] = str(first.date())
            out = out.loc[out.index < first]
    info["n_appended"] = int(len(out))
    if len(out):
        info["last_date"] = str(out.index[-1].date())
        info["status"] = (STATUS_EXTENDED if out.index[-1] == sessions[-1]
                          else STATUS_ENDED)
    else:
        info["status"] = STATUS_NO_NEW
    return out, info


def extend_frame(frozen: pd.DataFrame, appended: dict[str, pd.Series],
                 sessions: pd.DatetimeIndex) -> pd.DataFrame:
    """Frozen frame + one appended block (NaN where a series has no bar).
    Columns, their order and every frozen value are kept exactly."""
    # Same index type as the frozen frame (its dates are datetime64[ms]; a
    # fetch arrives as [ns]) — otherwise the concat would quietly re-type
    # the whole index, frozen dates included.
    idx = pd.DatetimeIndex(sessions).astype(frozen.index.dtype)
    block = pd.DataFrame(np.nan, index=idx, columns=frozen.columns,
                         dtype="float64")
    for name, s in appended.items():
        if name in block.columns and len(s):
            pos = idx.get_indexer(pd.DatetimeIndex(s.index).astype(idx.dtype))
            if (pos < 0).any():
                raise ValueError(f"{name}: appended bar outside the sessions")
            block.iloc[pos, block.columns.get_loc(name)] = s.values
    block.index.name = frozen.index.name
    out = pd.concat([frozen, block])
    if out.index.dtype != frozen.index.dtype:
        raise ValueError(f"index type changed: {frozen.index.dtype} -> {out.index.dtype}")
    if out.index.has_duplicates or not out.index.is_monotonic_increasing:
        raise ValueError("extended index is not strictly increasing")
    return out


# ═══════════════════════════════════════════════════════════════════════════
# Fetch
# ═══════════════════════════════════════════════════════════════════════════

def _normalize(df: pd.DataFrame | None) -> pd.DataFrame | None:
    if df is None or len(df) == 0:
        return None
    df = df.copy()
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = [c[-1] if str(c[-1]).lower() in FIELDS else c[0]
                      for c in df.columns]
    df = df.rename(columns={c: str(c).lower() for c in df.columns})
    keep = [c for c in ("open", "high", "low", "close", "volume") if c in df.columns]
    if "close" not in keep:
        return None
    df = df[keep].dropna(how="all")
    if len(df) == 0:
        return None
    idx = pd.to_datetime(df.index)
    if getattr(idx, "tz", None) is not None:
        idx = idx.tz_localize(None)
    df.index = idx.normalize()
    df = df[~df.index.duplicated(keep="last")].sort_index()
    return df.astype("float64")


def fetch_bars(symbols: list[str], start: str, end_exclusive: str,
               batch: int = 50, passes: int = 3, pause: float = 1.0,
               log=print, errors: dict | None = None) -> dict[str, pd.DataFrame]:
    """symbol -> normalized daily bars (auto-adjusted); a symbol Yahoo
    serves nothing for is simply absent. `errors` (optional) collects the
    last exception text per symbol from the single retries, so a network
    failure can be told from "no data"."""
    import yfinance as yf

    out: dict[str, pd.DataFrame] = {}
    n_batches = (len(symbols) + batch - 1) // batch
    for b in range(n_batches):
        chunk = symbols[b * batch:(b + 1) * batch]
        try:
            data = yf.download(chunk, start=start, end=end_exclusive,
                               interval="1d", group_by="ticker",
                               auto_adjust=True, threads=True, progress=False)
        except Exception as e:  # network / rate limit: leave to the retries
            log(f"  batch {b + 1}/{n_batches} failed: {e!r}")
            data = None
        got = 0
        if data is not None and len(data):
            for sym in chunk:
                try:
                    sub = (data[sym] if isinstance(data.columns, pd.MultiIndex)
                           else data)
                except KeyError:
                    continue
                norm = _normalize(sub)
                if norm is not None:
                    out[sym] = norm
                    got += 1
        log(f"  batch {b + 1}/{n_batches}: {got}/{len(chunk)}")
        time.sleep(pause)
    for p in range(passes):
        missing = [s for s in symbols if s not in out]
        if not missing:
            break
        log(f"  retry pass {p + 1}: {len(missing)} symbols singly")
        for sym in missing:
            try:
                df = yf.Ticker(sym).history(start=start, end=end_exclusive,
                                            interval="1d", auto_adjust=True)
            except Exception as e:
                df = None
                if errors is not None:
                    errors[sym] = repr(e)[:160]
            norm = _normalize(df)
            if norm is not None:
                out[sym] = norm
            time.sleep(0.3)
    return out


def save_raw(raw: dict[str, pd.DataFrame], raw_macro: dict[str, pd.DataFrame],
             path: Path) -> None:
    """One long parquet: kind ("ticker" | "macro"), symbol (panel ticker or
    macro NAME), date, the five fields."""
    rows = []
    for kind, d in (("ticker", raw), ("macro", raw_macro)):
        for sym in sorted(d):
            df = d[sym].copy()
            df.insert(0, "kind", kind)
            df.insert(1, "symbol", sym)
            df.insert(2, "date", df.index)
            rows.append(df.reset_index(drop=True))
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.concat(rows, ignore_index=True).to_parquet(path)


def load_raw(path: Path) -> tuple[dict[str, pd.DataFrame], dict[str, pd.DataFrame]]:
    long = pd.read_parquet(path)
    out: dict[str, dict[str, pd.DataFrame]] = {"ticker": {}, "macro": {}}
    for (kind, sym), df in long.groupby(["kind", "symbol"], sort=False):
        out[kind][sym] = (df.drop(columns=["kind", "symbol"])
                          .set_index("date").sort_index())
    return out["ticker"], out["macro"]


# ═══════════════════════════════════════════════════════════════════════════
# Build
# ═══════════════════════════════════════════════════════════════════════════

def build_extended(frozen: dict, raw: dict[str, pd.DataFrame],
                   raw_macro: dict[str, pd.DataFrame], *,
                   end: str = END) -> tuple[dict, dict]:
    """(extended cache dict, manifest dict) from the frozen cache, a fetch
    keyed by panel ticker and one keyed by macro name. No I/O."""
    panel, macro, sector_map = frozen["panel"], frozen["macro"], frozen["sector_map"]
    close = panel["close"]
    splice_date = close.index[-1]
    end_ts = pd.Timestamp(end)
    spy = raw_macro.get("SPY")
    if spy is None:
        raise RuntimeError("SPY was not fetched — no session calendar")
    sessions = spy.index[(spy.index > splice_date) & (spy.index <= end_ts)]
    if len(sessions) == 0:
        raise RuntimeError("no session after the frozen panel in the SPY fetch")

    per_field: dict[str, dict[str, pd.Series]] = {f: {} for f in panel}
    records: dict[str, dict] = {}
    for sym in close.columns:
        fr = pd.DataFrame({f: panel[f][sym] for f in panel})
        app, info = splice_one(fr, raw.get(sym), splice_date=splice_date,
                               end=end_ts, sessions=sessions)
        records[sym] = info
        for f in panel:
            if f in app.columns:
                per_field[f][sym] = app[f]
    ext_panel = {f: extend_frame(panel[f], per_field[f], sessions) for f in panel}

    macro_app: dict[str, pd.Series] = {}
    macro_records: dict[str, dict] = {}
    for name in macro.columns:
        fr = pd.DataFrame({"close": macro[name]})
        fetched = raw_macro.get(name)
        app, info = splice_one(
            fr, None if fetched is None else fetched[["close"]],
            splice_date=splice_date, end=end_ts, sessions=sessions)
        macro_records[name] = info
        macro_app[name] = app["close"] if "close" in app.columns else pd.Series(dtype=float)
    ext_macro = extend_frame(macro, macro_app, sessions)

    counts: dict[str, int] = {}
    for info in records.values():
        counts[info["status"]] = counts.get(info["status"], 0) + 1
    fs = np.array([r["f"] for r in records.values() if r["f"]])
    gs = np.array([r["g"] for r in records.values() if r["g"]])
    manifest = {
        "kind": "panel_extension",
        "rule": "results/v7/wf/PANEL_EXTENSION_2026-12-31_PREREG.md",
        "frozen_panel": {"path": FROZEN_PANEL.name, "sha256": FROZEN_SHA256,
                         "last_date": str(splice_date.date()),
                         "n_tickers": int(close.shape[1]),
                         "n_macro": int(macro.shape[1])},
        "end": end,
        "sessions_appended": int(len(sessions)),
        "first_session": str(sessions[0].date()),
        "last_session": str(sessions[-1].date()),
        "params": {"fetch_start": FETCH_START, "n_splice": N_SPLICE,
                   "min_common": MIN_COMMON, "noise": NOISE,
                   "max_div_step": MAX_DIV_STEP,
                   "min_vol_pairs": MIN_VOL_PAIRS, "max_abs_ret": MAX_ABS_RET,
                   "max_unextended": MAX_UNEXTENDED},
        "counts": counts,
        "n_unextended": int(sum(counts.get(s, 0) for s in UNEXTENDED)),
        "n_outlier_cut": int(sum(1 for r in records.values() if r["cut_at"])),
        "n_dividend_steps": int(sum(
            1 for r in list(records.values()) + list(macro_records.values())
            if r["div_step"] and r["status"] != STATUS_INCONSISTENT)),
        "f_quantiles": ({q: float(np.quantile(fs, q)) for q in (0, .01, .5, .99, 1)}
                        if len(fs) else {}),
        "g_not_one": int((np.abs(gs - 1.0) > 0.02).sum()) if len(gs) else 0,
        "tickers": records,
        "macro": macro_records,
    }
    ext = {"panel": ext_panel, "macro": ext_macro, "sector_map": sector_map}
    return ext, manifest


def _same_values(got: pd.DataFrame, want: pd.DataFrame, what: str) -> int:
    """Exact equality of every cell (empty cells in the same places), same
    dates, same index type, same columns in the same order. Returns how
    many columns changed STORAGE type from integer to float: a column that
    must hold an empty cell later cannot stay integer, and every integer in
    the frozen panel is below 2**53, so the values are exactly equal."""
    if got.index.dtype != want.index.dtype or not got.index.equals(want.index):
        raise AssertionError(f"{what}: dates or index type changed")
    if list(got.columns) != list(want.columns):
        raise AssertionError(f"{what}: columns or their order changed")
    ints = [c for c in want.columns if want[c].dtype.kind in "iu"]
    if ints and float(want[ints].abs().to_numpy().max()) >= 2.0 ** 53:
        raise AssertionError(f"{what}: integer too large for an exact float")
    a = got.to_numpy(dtype="float64")
    b = want.to_numpy(dtype="float64")
    same = (a == b) | (np.isnan(a) & np.isnan(b))
    if not bool(same.all()):
        r, c = np.argwhere(~same)[0]
        raise AssertionError(
            f"{what}: {int((~same).sum())} cells differ, first at "
            f"{want.index[r].date()} / {want.columns[c]}: "
            f"{b[r, c]!r} -> {a[r, c]!r}")
    return sum(1 for c in ints if got[c].dtype.kind == "f")


def check_history_identical(frozen: dict, ext: dict) -> dict:
    """Rule 1: every frozen cell unchanged in the extended panel. Returns,
    per frame, the number of integer columns now stored as float."""
    n = len(frozen["panel"]["close"])
    retyped = {}
    for f, fr in frozen["panel"].items():
        retyped[f] = _same_values(ext["panel"][f].iloc[:n], fr, f)
    retyped["macro"] = _same_values(ext["macro"].iloc[:n], frozen["macro"], "macro")
    if ext["sector_map"] != frozen["sector_map"]:
        raise AssertionError("sector map changed")
    return retyped


def gate_problems(manifest: dict) -> list[str]:
    """Stop conditions of the rule (9 and 10). Empty = may proceed."""
    out = []
    if manifest["n_unextended"] > MAX_UNEXTENDED:
        out.append(f"{manifest['n_unextended']} tickers unextended "
                   f"(> {MAX_UNEXTENDED}) — rule 10: stop and examine")
    for name, r in manifest["macro"].items():
        if r["status"] != STATUS_EXTENDED:
            out.append(f"macro {name}: {r['status']} — rule 9: stop")
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--no-fetch", action="store_true",
                    help="rebuild from the kept raw fetch (no network)")
    ap.add_argument("--end", default=END)
    args = ap.parse_args(argv)
    end = args.end
    raw_path = ROOT / "data_ext" / end / "raw_fetch.parquet"
    out_path = ROOT / f"data_cache_{end}.pkl"
    man_path = ROOT / "results" / "v7" / "wf" / f"panel_extension_{end}.manifest.json"
    if out_path.exists():
        print(f"{out_path.name} already exists — an extension is built once; "
              f"refusing to overwrite.", file=sys.stderr)
        return 2

    got = sha256_file(FROZEN_PANEL)
    if got != FROZEN_SHA256:
        print(f"frozen panel sha {got} != {FROZEN_SHA256}", file=sys.stderr)
        return 2
    with open(FROZEN_PANEL, "rb") as f:
        frozen = pickle.load(f)
    tickers = list(frozen["panel"]["close"].columns)
    macro_names = list(frozen["macro"].columns)

    fetch_info: dict = {}
    if args.no_fetch:
        raw, raw_macro = load_raw(raw_path)
    else:
        if raw_path.exists():
            print(f"{raw_path} already exists — the fetch is made once; use "
                  f"--no-fetch to rebuild from it.", file=sys.stderr)
            return 2
        import yfinance
        t0 = pd.Timestamp.now()
        end_excl = str((pd.Timestamp(end) + pd.Timedelta(days=1)).date())
        errors: dict = {}
        print(f"fetching {len(tickers)} tickers …")
        raw = fetch_bars(tickers, FETCH_START, end_excl, errors=errors)
        print(f"fetching {len(macro_names)} macro series …")
        yf_syms = [MACRO_YF.get(n, n) for n in macro_names]
        mraw = fetch_bars(yf_syms, FETCH_START, end_excl, batch=len(yf_syms),
                          errors=errors)
        raw_macro = {n: mraw[MACRO_YF.get(n, n)] for n in macro_names
                     if MACRO_YF.get(n, n) in mraw}
        save_raw(raw, raw_macro, raw_path)
        fetch_info = {"source": "yfinance", "yfinance_version": yfinance.__version__,
                      "auto_adjust": True, "started": t0.isoformat(timespec="seconds"),
                      "finished": pd.Timestamp.now().isoformat(timespec="seconds"),
                      "window": [FETCH_START, end],
                      "retry_errors": errors}
        (raw_path.parent / "fetch_info.json").write_text(
            json.dumps(fetch_info, indent=2) + "\n")
    if not fetch_info and (raw_path.parent / "fetch_info.json").exists():
        fetch_info = json.loads((raw_path.parent / "fetch_info.json").read_text())

    ext, manifest = build_extended(frozen, raw, raw_macro, end=end)
    retyped = check_history_identical(frozen, ext)
    manifest["history_identical"] = True
    manifest["integer_columns_stored_as_float"] = retyped
    manifest["fetch"] = fetch_info
    manifest["raw_fetch"] = {"path": str(raw_path.relative_to(ROOT)),
                             "sha256": sha256_file(raw_path),
                             "n_tickers": len(raw), "n_macro": len(raw_macro)}
    manifest["versions"] = {"pandas": pd.__version__, "numpy": np.__version__}

    problems = gate_problems(manifest)
    print(json.dumps({k: manifest[k] for k in (
        "sessions_appended", "first_session", "last_session", "counts",
        "n_unextended", "n_outlier_cut", "n_dividend_steps", "f_quantiles",
        "g_not_one", "integer_columns_stored_as_float")}, indent=1))
    if problems:
        for p in problems:
            print("STOP:", p, file=sys.stderr)
        man_path.with_suffix(".stopped.json").write_text(
            json.dumps(manifest, indent=1) + "\n")
        return 3

    with open(out_path, "wb") as f:
        pickle.dump(ext, f)
    manifest["extended_panel"] = {"path": out_path.name,
                                  "sha256": sha256_file(out_path),
                                  "shape_close": list(ext["panel"]["close"].shape)}
    man_path.write_text(json.dumps(manifest, indent=1) + "\n")
    print(f"wrote {out_path.name} (sha {manifest['extended_panel']['sha256'][:16]}…) "
          f"and {man_path.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
