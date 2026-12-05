"""FastAPI application: JSON API + static single-page dashboard."""
from __future__ import annotations

import csv
import io
import math
import os
from datetime import date
from typing import Optional

import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, JSONResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from ..ai.assistant import ask
from ..ai.memo import build_memo
from ..ai.news import extract_credit_event
from ..ai.termsheet import parse_term_sheet
from ..data.io import market_from_csv_text
from ..service import TrueMarkService

WEB = os.path.join(os.path.dirname(os.path.dirname(__file__)), "web")


def clean(o):
    """Make numpy / NaN / date values JSON-safe."""
    if isinstance(o, dict):
        return {str(k): clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    if isinstance(o, (np.floating, float)):
        f = float(o)
        return f if math.isfinite(f) else None
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, np.ndarray):
        return clean(o.tolist())
    if isinstance(o, date):
        return o.isoformat()
    return o


class QuoteIn(BaseModel):
    isin: str
    date: Optional[str] = None
    price: Optional[float] = Field(None, gt=0, lt=1000)
    ytm_pct: Optional[float] = Field(None, gt=-50, lt=500)
    size_cr: float = Field(1.0, gt=0, le=10000)
    side: str = "buy"


class Mark(BaseModel):
    label: str = "mark"
    price: float = Field(..., gt=0, lt=1000)


class DisputeIn(BaseModel):
    isin: str
    date: Optional[str] = None
    marks: list[Mark]


class ExitIn(BaseModel):
    isin: str
    date: Optional[str] = None
    size_cr: float = Field(1.0, gt=0, le=10000)
    risk_aversion: float = Field(0.5, ge=0, le=10)


class StressIn(BaseModel):
    isin: str
    date: Optional[str] = None
    rate_shift_bp: float = Field(0, ge=-1000, le=1000)
    sector_shock_pct: float = Field(0, ge=-90, le=1000)
    issuer_notches: int = Field(0, ge=-10, le=13)
    market_shock_pct: float = Field(0, ge=-90, le=1000)


class Holding(BaseModel):
    isin: str
    face_cr: float = Field(..., gt=0)
    reported_price: Optional[float] = Field(None, gt=0)


class PortfolioIn(BaseModel):
    holdings: Optional[list[Holding]] = None
    date: Optional[str] = None
    redemption_frac: float = Field(0.2, ge=0, le=1)


class TextIn(BaseModel):
    text: str = Field(..., min_length=3, max_length=20000)
    date: Optional[str] = None
    issuer: Optional[str] = None


class AskIn(BaseModel):
    question: str = Field(..., min_length=2, max_length=2000)
    date: Optional[str] = None


class MemoIn(BaseModel):
    isin: str
    date: Optional[str] = None


class RegenIn(BaseModel):
    seed: int = Field(7, ge=0, le=10 ** 9)
    n_issuers: int = Field(48, ge=5, le=200)
    n_days: int = Field(500, ge=120, le=1000)
    outlier_rate: float = Field(0.02, ge=0, le=0.3)
    liquidity_scale: float = Field(1.0, gt=0, le=20)
    stress_event: bool = True
    n_distressed: int = Field(3, ge=0, le=20)


class UploadIn(BaseModel):
    bonds_csv: str
    trades_csv: str
    curve_csv: str
    ratings_csv: str = "date,issuer,rating\n"


def create_app(service: TrueMarkService | None = None) -> FastAPI:
    app = FastAPI(title="TrueMark", version="1.0.0",
                  description="Honest marks for bonds that don't trade - illiquid bond valuation with calibrated uncertainty.")
    state = {"svc": service}

    def svc() -> TrueMarkService:
        if state["svc"] is None:
            state["svc"] = TrueMarkService()
        return state["svc"]

    def J(o):
        return JSONResponse(clean(o))

    def need_isin(isin: str) -> str:
        s = svc()
        r = s.resolve_isin(isin)
        if r is None:
            raise HTTPException(404, f"unknown bond {isin!r}")
        return r

    def active(isin, day):
        s = svc()
        if s.market.bonds[s.res.bond_index[isin]].maturity <= s.market.dates[day]:
            raise HTTPException(400, "bond has matured on this date")

    @app.get("/", include_in_schema=False)
    def index():
        return FileResponse(os.path.join(WEB, "index.html"))

    @app.get("/api/health")
    def health():
        return {"status": "ok"}

    @app.get("/api/summary")
    def summary():
        return J(svc().summary())

    @app.get("/api/kpis")
    def kpis(date: Optional[str] = None):
        s = svc()
        return J(s.kpis(s.day_of(date)))

    @app.get("/api/universe")
    def universe(date: Optional[str] = None):
        s = svc()
        return J(s.universe(s.day_of(date)))

    @app.get("/api/bond/{isin}")
    def bond(isin: str, date: Optional[str] = None):
        s = svc()
        isin = need_isin(isin)
        day = s.day_of(date)
        active(isin, day)
        return J(s.bond_detail(isin, day))

    @app.get("/api/bond/{isin}/history")
    def bond_history(isin: str):
        return J(svc().history(need_isin(isin)))

    @app.get("/api/shadow")
    def shadow(date: Optional[str] = None):
        s = svc()
        return J(s.shadow(s.day_of(date)))

    @app.get("/api/shadow/{issuer}")
    def shadow_series(issuer: str):
        s = svc()
        if issuer not in s.res.issuer_index:
            raise HTTPException(404, "unknown issuer")
        return J(s.shadow_series(issuer))

    @app.post("/api/quote")
    def quote(q: QuoteIn):
        s = svc()
        isin = need_isin(q.isin)
        day = s.day_of(q.date)
        active(isin, day)
        if q.price is None and q.ytm_pct is None:
            raise HTTPException(422, "price or ytm_pct required")
        try:
            return J(s.quote(isin=isin, day=day, price=q.price, ytm=None if q.ytm_pct is None else q.ytm_pct / 100,
                             size_cr=q.size_cr, side=q.side))
        except ValueError as e:
            raise HTTPException(422, str(e))

    @app.post("/api/dispute")
    def dispute(q: DisputeIn):
        s = svc()
        isin = need_isin(q.isin)
        day = s.day_of(q.date)
        active(isin, day)
        try:
            return J(s.dispute(isin=isin, day=day, marks=[m.model_dump() for m in q.marks]))
        except ValueError as e:
            raise HTTPException(422, str(e))

    @app.post("/api/exit")
    def exit_(q: ExitIn):
        s = svc()
        isin = need_isin(q.isin)
        day = s.day_of(q.date)
        active(isin, day)
        return J(s.exit_plan(isin=isin, day=day, size_cr=q.size_cr, risk_aversion=q.risk_aversion))

    @app.post("/api/stress")
    def stress(q: StressIn):
        s = svc()
        isin = need_isin(q.isin)
        day = s.day_of(q.date)
        active(isin, day)
        return J(s.stress(isin=isin, day=day, rate_shift_bp=q.rate_shift_bp, sector_shock_pct=q.sector_shock_pct,
                          issuer_notches=q.issuer_notches, market_shock_pct=q.market_shock_pct))

    @app.post("/api/portfolio")
    def portfolio(q: PortfolioIn):
        s = svc()
        h = [x.model_dump() for x in q.holdings] if q.holdings else s.default_portfolio()
        for x in h:
            x["isin"] = need_isin(x["isin"])
        out = s.portfolio(h, s.day_of(q.date), q.redemption_frac)
        out["holdings"] = h
        return J(out)

    @app.post("/api/laundering")
    def laundering(q: PortfolioIn):
        s = svc()
        h = [x.model_dump() for x in q.holdings] if q.holdings else s.default_portfolio()
        for x in h:
            x["isin"] = need_isin(x["isin"])
        return J(s.laundering(h))

    @app.get("/api/benchmark")
    def benchmark():
        s = svc()
        if s.benchmark is None:
            from ..evaluation.benchmark import run_benchmark
            s.benchmark = run_benchmark(s.res)
        return J(s.benchmark)

    @app.get("/api/calibration/trace")
    def calib_trace():
        s = svc()
        r = s.res
        return J({"dates": [d.isoformat() for d in s.market.dates], "levels": r.levels,
                  "alpha_t": r.alpha_t.T.tolist(), "q_lo": r.q_lo.T.tolist(), "q_hi": r.q_hi.T.tolist(),
                  "fit_end": r.fit_end,
                  "breaks": [{"date": s.market.dates[d].isoformat(), "issuer": i, "dir": k} for d, i, k in r.breaks]})

    @app.post("/api/termsheet")
    def termsheet(q: TextIn):
        s = svc()
        day = s.day_of(q.date)
        p = parse_term_sheet(q.text, s.market.dates[day], s.llm)
        out = {k: v for k, v in p.items() if k != "bond"}
        if p["valid"]:
            b = p["bond"]
            if b.maturity <= s.market.dates[day]:
                out["warnings"].append("bond already matured on valuation date")
            else:
                from ..ai.news import match_issuer
                issuer = match_issuer(b.issuer, s.market.issuers)
                out["pricing"] = s.new_bond(day, b, issuer=issuer, sector=b.sector if b.sector != "Unknown" else None,
                                            rating=b.rating if b.rating != "NR" else None)
        return J(out)

    @app.post("/api/news")
    def news(q: TextIn):
        s = svc()
        day = s.day_of(q.date)
        ev = extract_credit_event(q.text, s.market.issuers, s.llm)
        issuer = q.issuer if q.issuer in s.res.issuer_index else ev.get("issuer")
        out = {"event": ev}
        if issuer and ev["direction"] != 0 and ev["severity"] > 0:
            out["what_if"] = s.news(day=day, issuer=issuer, direction=ev["direction"], severity=ev["severity"],
                                    confidence=ev["confidence"])
        elif not issuer:
            out["note"] = "Could not match the text to a known issuer - pick one explicitly."
        else:
            out["note"] = "No credit-relevant event detected; marks unchanged."
        return J(out)

    @app.post("/api/ask")
    def ask_(q: AskIn):
        s = svc()
        return J(ask(s, q.question, s.day_of(q.date)))

    @app.post("/api/memo")
    def memo(q: MemoIn):
        s = svc()
        isin = need_isin(q.isin)
        day = s.day_of(q.date)
        active(isin, day)
        return J(build_memo(s.bond_detail(isin, day), s.llm))

    @app.get("/api/llm")
    def llm_status():
        return J(svc().llm.status())

    @app.post("/api/regenerate")
    def regenerate(q: RegenIn):
        return J(svc().regenerate(**q.model_dump()))

    @app.post("/api/upload")
    def upload(q: UploadIn):
        try:
            m = market_from_csv_text(q.bonds_csv, q.trades_csv, q.curve_csv, q.ratings_csv)
        except Exception as e:
            raise HTTPException(422, f"invalid data: {e}")
        s = svc()
        s.load(m)
        return J(s.summary())

    @app.get("/api/export/marks.csv", response_class=PlainTextResponse)
    def export_marks(date: Optional[str] = None):
        s = svc()
        day = s.day_of(date)
        buf = io.StringIO()
        w = csv.writer(buf)
        w.writerow(["date", "isin", "issuer", "clean_price", "ytm_pct", "spread_bps", "lo90", "hi90", "grade",
                    "days_since_trade", "agency_rating", "implied_rating"])
        for r in s.universe(day):
            w.writerow([s.market.dates[day].isoformat(), r["isin"], r["issuer"], f"{r['clean_price']:.4f}",
                        f"{r['ytm'] * 100:.4f}", f"{r['spread_bps']:.2f}", f"{r['lo90']:.4f}", f"{r['hi90']:.4f}",
                        r["grade"], "" if r["days_since_trade"] is None else r["days_since_trade"],
                        r["agency_rating"], r["implied_rating"]])
        return PlainTextResponse(buf.getvalue(), media_type="text/csv",
                                 headers={"Content-Disposition": f"attachment; filename=truemark_marks_{s.market.dates[day]}.csv"})

    @app.middleware("http")
    async def no_stale_assets(request, call_next):
        resp = await call_next(request)
        if request.url.path.startswith("/static") or request.url.path == "/":
            resp.headers["Cache-Control"] = "no-cache"
        return resp

    app.mount("/static", StaticFiles(directory=WEB), name="static")
    return app
