"""AUCTION1 decision metrics — rebuilds every table in ../AUCTION1_REPORT.md.

Inputs (same folder, pulled read-only from the live system on 2026-12-29):
  journal_rows.json    journal rows of the three slots on the measurement
                       dates and on the control slots' rebalance dates
  broker_orders.json   Alpaca paper order records (process slot: the three
                       auction days; control slots: 2026-10-28)
  official_opens.json  unadjusted official daily bars (Yahoo), TECH from
                       Alpaca IEX bars (delisted 2026-12-02)

Sign convention (same as the bot's journal): cost in bp per side,
+ = execution cost, i.e. buys above / sells below the reference open.
Run:  python3 metrics.py > metrics_output.txt
"""
import collections
import json
import os
import statistics

HERE = os.path.dirname(os.path.abspath(__file__))
ROWS = json.load(open(os.path.join(HERE, "journal_rows.json")))["rows"]
ORDERS = json.load(open(os.path.join(HERE, "broker_orders.json")))["orders"]
_O = json.load(open(os.path.join(HERE, "official_opens.json")))
BARS = _O["symbols"]
IEX_TECH = _O["meta"]["tech_iex_open"]
AUCTION_DAYS = ("2026-10-28", "2026-11-27", "2026-12-28")
flags = collections.Counter()


def official_bar(sym, date):
    return ((BARS.get(sym) or {}).get("bars") or {}).get(date)


def official_open(sym, date, hint=None):
    """Unadjusted official open. Yahoo bars are split-adjusted, so a row
    priced before a later split is corrected with the row's own price
    level as the hint (SNDK 8-for-1, effective 2026-11-20)."""
    rec = official_bar(sym, date)
    if rec is None:
        if sym == "TECH" and date in IEX_TECH:
            flags["TECH open from Alpaca IEX bar"] += 1
            return IEX_TECH[date]
        flags["no official open"] += 1
        return None
    o = rec["open"]
    if hint and o > 0:
        ratio = hint / o
        if ratio > 1.5 or ratio < 0.67:
            k = round(ratio) if ratio > 1 else 1.0 / round(1.0 / ratio)
            if k and abs(ratio / k - 1) < 0.12:
                flags[f"split-corrected {sym} x{k:g}"] += 1
                return o * k
            flags[f"open/price mismatch {sym} {date}"] += 1
            return None
    return o


def cost_bp(side, fill, ref):
    if not fill or not ref:
        return None
    return (1.0 if side == "buy" else -1.0) * (fill / ref - 1.0) * 1e4


def agg(items):
    out = {}
    for label in ("buy", "sell", "all"):
        xs = [x for x in items if label == "all" or x[0] == label]

        def vw(i):
            ys = [(x[1], x[i]) for x in xs if x[i] is not None]
            w = sum(a for a, _ in ys)
            return sum(a * b for a, b in ys) / w if w else None

        out[label] = {"n": len(xs), "notional": sum(x[1] for x in xs),
                      "journal": vw(2), "official": vw(3)}
    return out


def fmt(x):
    return "n/a" if x is None else f"{x:+.1f}"


def day_rows(slot, date, styles):
    return [r for r in ROWS[slot] if r["timestamp"][:10] == date and r.get("exec_style") in styles]


def rows_to_items(rows):
    items = []
    for r in rows:
        fp, sh = r.get("fill_price"), r.get("shares")
        if not fp or not sh or float(sh) <= 0:
            continue
        date = r["timestamp"][:10]
        items.append((r["side"], float(sh) * float(fp),
                      cost_bp(r["side"], float(fp), r.get("reference_open")),
                      cost_bp(r["side"], float(fp), official_open(r["symbol"], date, hint=float(fp)))))
    return items


def orders_to_items(orders, date, tif):
    items = []
    for o in orders:
        fq = float(o.get("filled_qty") or 0)
        fp = float(o.get("filled_avg_price") or 0)
        if fq <= 0 or fp <= 0 or (o["time_in_force"] == "opg") != (tif == "opg"):
            continue
        items.append((o["side"], fq * fp, None, cost_bp(o["side"], fp, official_open(o["symbol"], date, hint=fp))))
    return items


def table(title, legs):
    print(title)
    print(f"  {'leg':<34}{'side':<6}{'fills':>6}{'notional $':>12}{'journal bp':>12}{'official bp':>13}")
    res = {}
    for leg, items in legs.items():
        a = agg(items)
        res[leg] = a
        for side in ("buy", "sell", "all"):
            x = a[side]
            print(f"  {leg:<34}{side:<6}{x['n']:>6}{x['notional']:>12,.0f}{fmt(x['journal']):>12}{fmt(x['official']):>13}")
    print()
    return res


print("AUCTION1 metrics — cost in bp/side, notional-weighted, + = cost")
print("'journal' = the row's own reference open; 'official' = official daily open\n")
RES = {}
print("=" * 86)
print("METRIC 1 and 3 — vs-open cost from journal rows")
for date in AUCTION_DAYS:
    legs = collections.OrderedDict()
    legs["process auction rows"] = rows_to_items(day_rows("combo_v2_process", date, ("auction_loo",)))
    legs["process completion rows"] = rows_to_items(day_rows("combo_v2_process", date, ("auction_completion",)))
    legs["process combined"] = legs["process auction rows"] + legs["process completion rows"]
    if date == "2026-10-28":
        legs["control primary"] = rows_to_items(day_rows("combo_v2", date, ("marketable_limit",)))
        legs["control X"] = rows_to_items(day_rows("combo_v2_exp", date, ("marketable_limit",)))
        legs["controls combined"] = legs["control primary"] + legs["control X"]
    RES[date] = table(date, legs)

print("=" * 86)
print("Descriptive only — control slots' own rebalances (NOT same-day controls)")
drift = []
for slot, date in (("combo_v2", "2026-11-09"), ("combo_v2_exp", "2026-11-10"),
                   ("combo_v2", "2026-12-08"), ("combo_v2_exp", "2026-12-09")):
    r = table(f"{date} {slot}", {"marketable-limit rows": rows_to_items(day_rows(slot, date, ("marketable_limit",)))})
    drift.append(r["marketable-limit rows"]["all"])
drift += [RES["2026-10-28"]["control primary"]["all"], RES["2026-10-28"]["control X"]["all"]]
drift += [RES[d]["process completion rows"]["all"] for d in AUCTION_DAYS]
vals = [d["official"] for d in drift]
w = sum(d["notional"] for d in drift)
print("Open-to-fill drift of marketable-limit execution, 9 slot-days, official basis:")
print(f"  notional-weighted mean {sum(d['notional'] * d['official'] for d in drift) / w:+.1f} bp/side; "
      f"simple mean {statistics.mean(vals):+.1f}, sd {statistics.stdev(vals):.1f}, "
      f"min {min(vals):+.1f}, max {max(vals):+.1f}\n")

print("=" * 86)
print("CROSS-CHECK — the same costs from broker order records (every filled order)")
for date in AUCTION_DAYS:
    po = ORDERS["combo_v2_process"][date]
    legs = collections.OrderedDict()
    legs["process auction (opg) orders"] = orders_to_items(po, date, "opg")
    legs["process completion orders"] = orders_to_items(po, date, "day")
    legs["process combined"] = legs["process auction (opg) orders"] + legs["process completion orders"]
    if date == "2026-10-28":
        legs["control primary orders"] = orders_to_items(ORDERS["combo_v2"][date], date, "day")
        legs["control X orders"] = orders_to_items(ORDERS["combo_v2_exp"][date], date, "day")
        legs["controls combined"] = legs["control primary orders"] + legs["control X orders"]
    RES[date + "|broker"] = table(date, legs)

print("=" * 86)
print("METRIC 2 — auction fill rate, anchor-priced (shares x previous official close)")
for date in AUCTION_DAYS:
    rows = day_rows("combo_v2_process", date, ("auction_loo",))
    for label, side in (("buys  (limit-on-open)", "buy"), ("sells (market-on-open)", "sell"), ("all", None)):
        xs = [r for r in rows if side is None or r["side"] == side]
        sub = sum(float(r.get("qty_submitted") or 0) * float(r.get("prev_close") or 0) for r in xs)
        fil = sum(float(r.get("shares") or 0) * float(r.get("prev_close") or 0) for r in xs)
        full = sum(1 for r in xs if r.get("order_status") == "filled")
        part = sum(1 for r in xs if r.get("order_status") != "filled" and float(r.get("shares") or 0) > 0)
        print(f"  {date}  {label:<24} orders {len(xs):>3}  submitted ${sub:>9,.0f}  filled ${fil:>8,.0f}  "
              f"fill rate {fil / sub * 100 if sub else 0:6.2f}%   full {full:>2}  partial {part:>2}  none {len(xs) - full - part:>2}")
    a = sum(x[1] for x in rows_to_items(rows))
    c = sum(x[1] for x in rows_to_items(day_rows("combo_v2_process", date, ("auction_completion",))))
    po = ORDERS["combo_v2_process"][date]
    ba = sum(x[1] for x in orders_to_items(po, date, "opg"))
    bc = sum(x[1] for x in orders_to_items(po, date, "day"))
    print(f"  {date}  share of executed rebalance notional done in the auction: "
          f"journal rows {a / (a + c) * 100:.2f}% (${a:,.0f} of ${a + c:,.0f}); "
          f"broker records {ba / (ba + bc) * 100:.2f}% (${ba:,.0f} of ${ba + bc:,.0f})")
    st = collections.Counter(o["status"] for o in po if o["time_in_force"] == "opg")
    sub_t = sorted(o["submitted_at"] for o in po if o["time_in_force"] == "opg")
    exp_t = sorted(o["expired_at"] for o in po if o["time_in_force"] == "opg" and o.get("expired_at"))
    print(f"  {date}  broker status of opg orders {dict(st)}; accepted {sub_t[0][11:19]}-{sub_t[-1][11:19]} UTC; "
          f"expired {exp_t[0][11:19]}-{exp_t[-1][11:19]} UTC\n")

print("=" * 86)
print("Every auction (opg) order that received a fill, against the official bar")
n = at_open = outside = 0
for date in AUCTION_DAYS:
    for o in ORDERS["combo_v2_process"][date]:
        if o["time_in_force"] != "opg" or float(o.get("filled_qty") or 0) <= 0:
            continue
        fp = float(o["filled_avg_price"])
        bar = official_bar(o["symbol"], date) or {}
        oo = bar.get("open")
        d = (fp / oo - 1) * 1e4 if oo else float("nan")
        out_rng = bool(bar) and (fp > bar["high"] + 0.005 or fp < bar["low"] - 0.005)
        n += 1
        at_open += abs(d) < 0.5
        outside += out_rng
        print(f"  {date} {o['symbol']:<5} {o['side']:<4} {o['type']:<6} qty {int(float(o['qty'])):>3} "
              f"filled {int(float(o['filled_qty'])):>3} @ {fp:>8.2f}  official open {oo:>8.2f} ({d:+7.1f} bp)  "
              f"day range {bar.get('low', float('nan')):.2f}-{bar.get('high', float('nan')):.2f}"
              f"{'  OUTSIDE RANGE' if out_rng else ''}")
print(f"  {n} orders with a fill; {at_open} at the official open; {outside} outside the official day range\n")

print("=" * 86)
print("Completion leg: planned vs journal-confirmed vs broker-filled notional")
for date in AUCTION_DAYS:
    comp = day_rows("combo_v2_process", date, ("auction_completion",))
    planned = sum(float(r.get("notional_usd") or 0) for r in comp)
    jf = sum(float(r["shares"]) * float(r["fill_price"]) for r in comp if r.get("shares") and r.get("fill_price"))
    bf = sum(float(o.get("filled_qty") or 0) * float(o.get("filled_avg_price") or 0)
             for o in ORDERS["combo_v2_process"][date] if o["time_in_force"] != "opg")
    st = collections.Counter(r.get("order_status") for r in comp)
    print(f"  {date}  rows {len(comp)}  planned ${planned:,.0f}  journal-confirmed ${jf:,.0f} ({jf / planned * 100:.1f}%)  "
          f"broker-filled ${bf:,.0f} ({bf / planned * 100:.1f}%)  journal statuses {dict(st)}")
print()
print("data flags:", dict(flags))
