"""Data validation, CSV parity, AI fallbacks / grounding, and API contract tests."""
from datetime import date

import numpy as np
import pytest
from fastapi.testclient import TestClient

from truemark.ai.assistant import rule_route
from truemark.ai.grounding import verify_numbers
from truemark.ai.llm import LLMClient, parse_json_loose
from truemark.ai.news import extract_credit_event, rule_extract
from truemark.ai.termsheet import parse_term_sheet, rule_parse
from truemark.api.server import create_app
from truemark.bondmath import Bond, NelsonSiegel
from truemark.data.io import export_market_dir, load_market_dir
from truemark.data.schema import MarketData, Trade, rating_notch
from truemark.data.simulator import SimConfig, simulate_market
from truemark.model.engine import MarkEngine
from truemark.service import TrueMarkService

TS = """Issuer: Kaveri Developers Limited
Credit Rating: CRISIL A+ (Stable)
Issue Size: Rs. 250 crore
Coupon Rate: 9.85% per annum, payable annually
Day Count Convention: Actual/365
Deemed Date of Allotment: 15-Mar-2025
Redemption Date: 15-Mar-2029
Call Option: Issuer call option on 15-Mar-2028 at par"""


# ----------------------------------------------------------------- data layer
def test_schema_rejects_bad_data(small_market):
    m = small_market
    with pytest.raises(ValueError):
        MarketData(m.dates, m.bonds + [m.bonds[0]], m.curves, m.trades, m.ratings)   # duplicate ISIN
    with pytest.raises(ValueError):
        MarketData(m.dates, m.bonds, m.curves, [Trade(0, 0, "NOPE", 100, 0.1, 1)], m.ratings)
    with pytest.raises(ValueError):
        MarketData(m.dates, m.bonds, m.curves, [Trade(0, 0, m.bonds[0].isin, 100, 0.1, -1)], m.ratings)
    with pytest.raises(ValueError):
        MarketData(m.dates, m.bonds, m.curves[:-1], m.trades, m.ratings)


def test_rating_parsing():
    assert rating_notch("CRISIL AA+") == 1
    assert rating_notch("ICRA A-(CE)") == 6
    with pytest.raises(ValueError):
        rating_notch("Z")


def test_csv_round_trip_gives_identical_marks(tmp_path):
    m = simulate_market(SimConfig(seed=5, n_issuers=8, n_days=150))
    export_market_dir(m, tmp_path)
    m2 = load_market_dir(str(tmp_path))
    assert len(m2.trades) == len(m.trades) and len(m2.bonds) == len(m.bonds)
    r1 = MarkEngine().run(m)
    r2 = MarkEngine().run(m2)
    np.testing.assert_allclose(r1.mu, r2.mu, atol=1e-6, equal_nan=True)


# ----------------------------------------------------------------- AI layer (offline paths)
def test_offline_llm_client_is_unavailable():
    c = LLMClient(provider="offline")
    assert not c.available and c.status()["provider"].startswith("offline")


def test_parse_json_loose_handles_fences():
    assert parse_json_loose('```json\n{"a": 1}\n```') == {"a": 1}
    with pytest.raises(ValueError):
        parse_json_loose("no json here")


def test_term_sheet_rule_parser():
    f = rule_parse(TS)
    assert f["coupon_pct"] == 9.85 and f["maturity"] == date(2029, 3, 15)
    assert f["issue_date"] == date(2025, 3, 15) and f["frequency"] == 1
    assert f["daycount"] == "ACT/365F" and f["rating"] == "A+" and f["rating_agency"] == "CRISIL"
    assert f["issue_size_cr"] == 250 and f["call_dates"] == [date(2028, 3, 15)]
    out = parse_term_sheet(TS, date(2025, 6, 1), LLMClient(provider="offline"))
    assert out["valid"] and isinstance(out["bond"], Bond) and out["method"] == "rules"


def test_term_sheet_invalid_is_reported_not_raised():
    out = parse_term_sheet("Issuer: X\nCoupon: 9%", date(2025, 1, 1), None)
    assert not out["valid"] and any("maturity" in w for w in out["warnings"])


def test_grounding_verifier_catches_invented_numbers():
    facts = {"clean_price": 101.2345, "ytm": 0.08765, "spread_bps": 143.2}
    ok = verify_numbers("Fair value 101.23, YTM 8.77%, spread 143 bps.", facts)
    assert ok["grounded"], ok
    bad = verify_numbers("Fair value 101.23 but I expect 97.50 next week.", facts)
    assert not bad["grounded"] and "97.50" in bad["unsupported"]


def test_news_lexicon_and_confidence():
    iss = ["Kaveri Developers", "Narmada Fincorp"]
    d = rule_extract("Narmada Fincorp missed an interest payment, the company said in an exchange filing.", iss)
    assert d["issuer"] == "Narmada Fincorp" and d["direction"] == 1 and d["severity"] == 3 and d["confidence"] >= 0.9
    r = rule_extract("Kaveri Developers may reportedly face refinancing pressure, sources said.", iss)
    assert r["confidence"] < 0.5
    u = extract_credit_event("Kaveri Developers Ltd gets equity infusion from strategic investor", iss, None)
    assert u["direction"] == -1 and u["issuer"] == "Kaveri Developers"


# ----------------------------------------------------------------- service + API
@pytest.fixture(scope="module")
def client(small_market):
    svc = TrueMarkService(small_market, llm=LLMClient(provider="offline"))
    return TestClient(create_app(svc)), svc


def test_api_core_endpoints(client):
    c, svc = client
    assert c.get("/api/health").json() == {"status": "ok"}
    s = c.get("/api/summary").json()
    assert s["n_bonds"] == len(svc.market.bonds)
    u = c.get("/api/universe").json()
    assert u and all(r["lo90"] <= r["clean_price"] <= r["hi90"] for r in u)
    isin = u[0]["isin"]
    d = c.get(f"/api/bond/{isin}").json()
    assert d["attribution"]["isin"] == isin and d["cashflows"]
    h = c.get(f"/api/bond/{isin}/history").json()
    assert len(h["dates"]) == len(h["median"]) == len(h["lo90"])
    assert c.get("/api/benchmark").json()["next_trade"]
    assert c.get("/api/shadow").json()
    assert c.get("/api/export/marks.csv").text.startswith("date,isin")
    assert c.get("/").status_code == 200


def test_api_tools_and_validation(client):
    c, svc = client
    isin = c.get("/api/universe").json()[0]["isin"]
    assert c.post("/api/quote", json={"isin": isin, "price": 100.0}).status_code == 200
    assert c.post("/api/quote", json={"isin": isin}).status_code == 422          # no price/yield
    assert c.post("/api/quote", json={"isin": isin, "price": -1}).status_code == 422
    assert c.post("/api/quote", json={"isin": "UNKNOWN", "price": 99}).status_code == 404
    assert c.post("/api/exit", json={"isin": isin, "size_cr": 1}).json()["plan"]
    assert c.post("/api/stress", json={"isin": isin, "rate_shift_bp": 50}).json()["pnl_pts"] < 0
    assert c.post("/api/stress", json={"isin": isin, "rate_shift_bp": 5000}).status_code == 422
    assert c.post("/api/dispute", json={"isin": isin, "marks": [{"label": "a", "price": 99}]}).status_code == 200
    p = c.post("/api/portfolio", json={}).json()
    assert p["fair_value_cr"] > 0 and "wealth_transfer_cr" in p
    assert c.post("/api/laundering", json={}).json()["fair"]
    ts = c.post("/api/termsheet", json={"text": TS}).json()
    assert ts["valid"] and ts["pricing"]["clean_price"] > 0
    iss = svc.market.issuers[0]
    n = c.post("/api/news", json={"text": f"{iss} defaulted on its NCD coupon, it said in an exchange filing."}).json()
    assert n["event"]["severity"] == 3 and n["what_if"]["affected"][0]["change_pts"] < 0
    m = c.post("/api/memo", json={"isin": isin}).json()
    assert m["method"] == "template" and m["grounding"]["grounded"]


@pytest.mark.parametrize("q,tool", [
    ("How accurate is the model?", "calibration"),
    ("Which issuers look riskier than their rating?", "watchlist"),
    ("why did {iss} move", "explain"),
    ("If I sell 25 lakh of {iss} now what do I get?", "exit"),
    ("Is 98.5 a fair price to buy {iss}?", "quote"),
    ("What if rates rise 150 bps for {iss}?", "stress"),
    ("What is {iss} worth?", "valuation"),
])
def test_assistant_routing_offline(client, q, tool):
    c, svc = client
    iss = svc.market.issuers[1]
    assert rule_route(q.format(iss=iss), svc)["tool"] == tool
    r = c.post("/api/ask", json={"question": q.format(iss=iss)}).json()
    assert r["tool"] == tool and r["answer"] and r["answer_method"] == "template"
