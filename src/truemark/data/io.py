"""CSV import/export so the engine runs on *any* out-of-sample data set.

Formats (header row required):
  bonds.csv   isin,issuer,sector,rating,coupon_pct,maturity,issue_date,frequency,daycount,issue_size_cr[,call_date,call_price]
  trades.csv  trade_id,date,isin,clean_price,size_cr
  curve.csv   date,beta0,beta1,beta2,tau        (Nelson-Siegel params, decimals)
          or  date,tenor,yield                  (long form; NS is fitted per date)
  ratings.csv date,issuer,rating[,agency]       (first rating per issuer = initial)
Dates are ISO (YYYY-MM-DD). The curve file defines the valuation calendar.
"""
from __future__ import annotations

import csv
import io
import os
from collections import defaultdict
from datetime import date

from ..bondmath import Bond, NelsonSiegel
from .schema import MarketData, RatingAction, Trade


def _rows(text: str) -> list:
    return [{k.strip().lower(): (v.strip() if isinstance(v, str) else v) for k, v in r.items() if k}
            for r in csv.DictReader(io.StringIO(text.strip()))]


def market_from_csv_text(bonds: str, trades: str, curve: str, ratings: str, name: str = "uploaded") -> MarketData:
    # curve / calendar
    crow = _rows(curve)
    if not crow:
        raise ValueError("curve.csv is empty")
    if "beta0" in crow[0]:
        cmap = {date.fromisoformat(r["date"]): NelsonSiegel(float(r["beta0"]), float(r["beta1"]),
                                                            float(r["beta2"]), float(r.get("tau") or 2.0))
                for r in crow}
    else:
        pts = defaultdict(list)
        for r in crow:
            pts[date.fromisoformat(r["date"])].append((float(r["tenor"]), float(r["yield"])))
        cmap = {d: NelsonSiegel.fit([p[0] for p in v], [p[1] for p in v]) for d, v in pts.items()}
    dates = sorted(cmap)
    curves = [cmap[d] for d in dates]
    pos = {d: i for i, d in enumerate(dates)}

    blist = []
    for r in _rows(bonds):
        calls = ()
        if r.get("call_date"):
            calls = ((date.fromisoformat(r["call_date"]), float(r.get("call_price") or 100.0)),)
        blist.append(Bond(
            isin=r["isin"], issuer=r["issuer"], coupon=float(r["coupon_pct"]) / 100.0,
            maturity=date.fromisoformat(r["maturity"]), issue_date=date.fromisoformat(r["issue_date"]),
            frequency=int(r.get("frequency") or 1), daycount=r.get("daycount") or "ACT/365F",
            sector=r.get("sector") or "Unknown", rating=r.get("rating") or "NR",
            issue_size_cr=float(r.get("issue_size_cr") or 100.0), call_schedule=calls))

    import bisect
    tlist = []
    for k, r in enumerate(_rows(trades)):
        d = date.fromisoformat(r["date"])
        i = bisect.bisect_right(dates, d) - 1
        if i < 0:
            continue
        tlist.append(Trade(int(r.get("trade_id") or k), i, r["isin"], float(r["clean_price"]), float(r.get("ytm") or 0.0),
                           float(r.get("size_cr") or 1.0)))
    tlist.sort(key=lambda t: (t.day, t.trade_id))

    rlist = []
    seen = set()
    for r in sorted(_rows(ratings), key=lambda r: r["date"]):
        d = date.fromisoformat(r["date"])
        i = max(0, bisect.bisect_right(dates, d) - 1)
        first = r["issuer"] not in seen
        seen.add(r["issuer"])
        rlist.append(RatingAction(0 if first else max(i, 1), r["issuer"], r["rating"], r.get("agency") or "AGENCY"))
    # issuers without explicit rating: use bond rating column as initial
    for b in blist:
        if b.issuer not in seen and b.rating != "NR":
            rlist.append(RatingAction(0, b.issuer, b.rating))
            seen.add(b.issuer)
    rlist.sort(key=lambda r: (r.day, r.issuer))
    return MarketData(dates=dates, bonds=blist, curves=curves, trades=tlist, ratings=rlist, name=name)


def load_market_dir(path: str) -> MarketData:
    def rd(n):
        with open(os.path.join(path, n), encoding="utf-8") as f:
            return f.read()
    ratings = rd("ratings.csv") if os.path.exists(os.path.join(path, "ratings.csv")) else "date,issuer,rating\n"
    return market_from_csv_text(rd("bonds.csv"), rd("trades.csv"), rd("curve.csv"), ratings,
                                name=os.path.basename(os.path.normpath(path)))


def export_market_dir(m: MarketData, path: str) -> None:
    os.makedirs(path, exist_ok=True)
    with open(os.path.join(path, "bonds.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["isin", "issuer", "sector", "rating", "coupon_pct", "maturity", "issue_date", "frequency",
                    "daycount", "issue_size_cr", "call_date", "call_price"])
        for b in m.bonds:
            cd, cp = (b.call_schedule[0][0].isoformat(), b.call_schedule[0][1]) if b.call_schedule else ("", "")
            w.writerow([b.isin, b.issuer, b.sector, b.rating, round(b.coupon * 100, 6), b.maturity.isoformat(),
                        b.issue_date.isoformat(), b.frequency, b.daycount, b.issue_size_cr, cd, cp])
    with open(os.path.join(path, "trades.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["trade_id", "date", "isin", "clean_price", "ytm", "size_cr"])
        for t in m.trades:
            w.writerow([t.trade_id, m.dates[t.day].isoformat(), t.isin, t.clean_price, t.ytm, t.size_cr])
    with open(os.path.join(path, "curve.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["date", "beta0", "beta1", "beta2", "tau"])
        for d, c in zip(m.dates, m.curves):
            w.writerow([d.isoformat(), c.beta0, c.beta1, c.beta2, c.tau])
    with open(os.path.join(path, "ratings.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["date", "issuer", "rating", "agency"])
        for r in m.ratings:
            w.writerow([m.dates[r.day].isoformat(), r.issuer, r.rating, r.agency])
