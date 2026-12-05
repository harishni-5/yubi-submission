"""'Ask TrueMark' - a tool-calling assistant over the valuation engine.

Two stages, each with an offline fallback:
  1. ROUTE   question -> {"tool", "args"}   (LLM JSON, else regex/fuzzy intent rules)
  2. ANSWER  tool output -> prose          (LLM + grounding verifier, else template)
The assistant cannot compute numbers itself; it can only call engine tools.
"""
from __future__ import annotations

import re

from .grounding import verify_numbers
from .llm import LLMUnavailable
from .news import match_issuer

TOOLS = {
    "valuation": "fair value, band, grade for a bond. args: {bond}",
    "explain": "why the mark moved (evidence attribution). args: {bond}",
    "quote": "is a quoted price/yield fair. args: {bond, price OR ytm_pct, side (buy or sell), size_cr}",
    "exit": "what would I get if I sell now / should I wait. args: {bond, size_cr}",
    "stress": "scenario P&L. args: {bond, rate_shift_bp, issuer_notches, sector_shock_pct}",
    "watchlist": "issuers whose market-implied rating is worse than the agency rating. args: {}",
    "calibration": "how accurate / calibrated is the model. args: {}",
    "dispute": "compare two or more marks for the same bond. args: {bond, marks:[{label, price}]}",
}

ROUTER = ("You route questions about an Indian corporate-bond valuation engine to ONE tool.\n"
          "Tools:\n" + "\n".join(f"- {k}: {v}" for k, v in TOOLS.items()) +
          "\n'bond' may be an ISIN or issuer name. Return ONLY JSON {\"tool\": str, \"args\": object}.")

ANSWER = ("You explain bond valuation results to a retail investor or analyst in <=120 words. "
          "Use ONLY numbers present in the DATA, rounded as in the DRAFT (prices 2 dp, yields as % 2 dp, "
          "bps and rupees as whole numbers). Mention uncertainty. No investment advice.")


def _round_floats(obj, nd: int = 4):
    """Trim float noise before showing DATA to the LLM (grounding tolerates rounding)."""
    if isinstance(obj, float):
        return round(obj, nd)
    if isinstance(obj, dict):
        return {k: _round_floats(v, nd) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_round_floats(v, nd) for v in obj]
    return obj


def _num(pattern, q):
    m = re.search(pattern, q, re.I)
    return float(m.group(1)) if m else None


def rule_route(q: str, svc) -> dict:
    low = q.lower()
    isin = None
    m = re.search(r"\bINE[A-Z0-9]{9}\b", q, re.I)
    if m:
        isin = svc.resolve_isin(m.group().upper())
    if isin is None:
        iss = match_issuer(q, svc.market.issuers)
        if iss:
            isin = svc.resolve_isin(iss)
    args = {"bond": isin}
    if re.search(r"calibrat|accura|backtest|coverage|how good|trust (?:the|your) model", low):
        return {"tool": "calibration", "args": {}}
    if re.search(r"watch|early warning|shadow|downgrade risk|which issuers|red flag|risky issuers", low) and not isin:
        return {"tool": "watchlist", "args": {}}
    if re.search(r"\bvs\.?\b|versus|dispute|two funds|marks? (?:of|at)", low) and isin:
        prices = [float(x) for x in re.findall(r"\b(\d{2,3}(?:\.\d+)?)\b", q) if 40 <= float(x) <= 160]
        if len(prices) >= 2:
            return {"tool": "dispute", "args": {"bond": isin, "marks": [
                {"label": f"Mark {i + 1}", "price": p} for i, p in enumerate(prices)]}}
    if re.search(r"why|explain|moved|driv|what changed", low):
        return {"tool": "explain", "args": args}
    if re.search(r"sell|exit|liquidat|get out|redeem early", low):
        size = _num(r"(\d+(?:\.\d+)?)\s*(?:cr|crore)", q) or (_num(r"(\d+(?:\.\d+)?)\s*(?:lakh|l)\b", q) or 0) / 100 or 0.1
        return {"tool": "exit", "args": {"bond": isin, "size_cr": size}}
    if re.search(r"stress|shock|what if|rates? (?:rise|go up|fall)|downgraded by", low):
        bp = _num(r"([+-]?\d+)\s*(?:bp|bps|basis)", q) or (100.0 if "rate" in low else 0.0)
        notches = _num(r"(\d+)\s*notch", q) or (1 if "downgrad" in low else 0)
        return {"tool": "stress", "args": {"bond": isin, "rate_shift_bp": bp, "issuer_notches": int(notches)}}
    ytm = _num(r"(\d{1,2}(?:\.\d+)?)\s*%", q)
    price = None
    for mm in re.finditer(r"(?<![\w.])(\d{2,3}(?:\.\d+)?)(?!\s*(?:%|bp|bps|basis|lakh|l\b|cr|crore|notch|day))", q, re.I):
        if 40 <= float(mm.group(1)) <= 160:
            price = float(mm.group(1))
            break
    if (price or ytm) and re.search(r"quote|offer|fair|buy|sell|deal|good price|overpa|platform", low):
        side = "sell" if re.search(r"\bsell", low) else "buy"
        a = {"bond": isin, "side": side, "size_cr": 0.1}
        if price and 40 <= price <= 160:
            a["price"] = price
        elif ytm:
            a["ytm_pct"] = ytm
        return {"tool": "quote", "args": a}
    if isin:
        return {"tool": "valuation", "args": args}
    if re.search(r"risk|watch|downgrade", low):
        return {"tool": "watchlist", "args": {}}
    return {"tool": "help", "args": {}}


def run_tool(svc, tool: str, args: dict, day: int) -> dict:
    isin = svc.resolve_isin(args.get("bond")) if args.get("bond") else None
    need_bond = tool in ("valuation", "explain", "quote", "exit", "stress", "dispute")
    if need_bond and isin is None:
        return {"error": "I couldn't identify the bond - mention an ISIN or issuer name."}
    if tool == "valuation":
        v = svc.res.valuation(isin, day)
        return {k: v[k] for k in ("isin", "issuer", "date", "clean_price", "ytm", "spread_bps", "bands", "grade",
                                  "days_since_trade", "agency_rating", "width_90_pts", "abstain")}
    if tool == "explain":
        return svc.bond_detail(isin, day)["attribution"]
    if tool == "quote":
        kw = {"isin": isin, "day": day, "side": args.get("side", "buy"), "size_cr": float(args.get("size_cr") or 0.1)}
        if args.get("price"):
            kw["price"] = float(args["price"])
        elif args.get("ytm_pct"):
            kw["ytm"] = float(args["ytm_pct"]) / 100
        else:
            return {"error": "Tell me the quoted price or yield."}
        return svc.quote(**kw)
    if tool == "exit":
        return svc.exit_plan(isin=isin, day=day, size_cr=float(args.get("size_cr") or 0.1))
    if tool == "stress":
        return svc.stress(isin=isin, day=day, rate_shift_bp=float(args.get("rate_shift_bp") or 0),
                          issuer_notches=int(args.get("issuer_notches") or 0),
                          sector_shock_pct=float(args.get("sector_shock_pct") or 0))
    if tool == "watchlist":
        allr = svc.shadow(day)
        rows = [r for r in allr if r["status"] == "WATCH-DOWN"][:8]
        return {"date": svc.market.dates[day].isoformat(), "watch_down": rows, "closest": allr[:3]}
    if tool == "calibration":
        b = svc.benchmark or {}
        return {"next_trade": b.get("next_trade"), "calibration": b.get("calibration"),
                "early_warning": {k: v for k, v in (b.get("early_warning") or {}).items() if k != "distressed"}}
    if tool == "dispute":
        return svc.dispute(isin=isin, day=day, marks=args.get("marks") or [])
    return {"help": list(TOOLS)}


def template_answer(tool: str, d: dict) -> str:
    if "error" in d:
        return d["error"]
    if tool == "valuation":
        b = d["bands"]["90"]
        st = "never traded" if d["days_since_trade"] is None else f"last traded {d['days_since_trade']} business days ago"
        return (f"{d['issuer']} ({d['isin']}) - fair value {d['clean_price']:.2f} (YTM {d['ytm']*100:.2f}%, "
                f"spread {d['spread_bps']:.0f} bps). 90% band {b['price_lo']:.2f}-{b['price_hi']:.2f}, "
                f"grade {d['grade']}. The bond {st}." + (" Uncertainty is too high for a reliable point mark."
                                                          if d.get("abstain") else ""))
    if tool == "explain":
        c = d["contributions_bps"]
        top = d["top_evidence"][0] if d["top_evidence"] else None
        s = (f"From {d['from']} to {d['to']} the spread moved {d['total_bps']:+.1f} bps "
             f"({d['start_spread_bps']:.0f} -> {d['end_spread_bps']:.0f}). Own prints {c['own_bond']:+.1f}, issuer's "
             f"other bonds {c['same_issuer']:+.1f}, sector peers {c['sector_peers']:+.1f}, market {c['market']:+.1f}, "
             f"other {d['other_bps']:+.1f} bps.")
        if top:
            s += f" Biggest single driver: {top['issuer']} print on {top['date']} ({top['impact_bps']:+.1f} bps)."
        return s
    if tool == "quote":
        s = (f"Quote {d['quote_clean']:.2f} (YTM {d['quote_ytm']*100:.2f}%) vs fair {d['fair_clean']:.2f} "
             f"(YTM {d['fair_ytm']*100:.2f}%). Verdict: {d['verdict']}. Cost vs fair: Rs {d['cost_per_lakh_rs']:.0f} per "
             f"Rs 1 lakh face ({d['yield_giveup_bps']:.0f} bps of yield).")
        if d.get("yield_trap_note"):
            s += " " + d["yield_trap_note"]
        return s
    if tool == "exit":
        now = d["plan"][0]
        return (f"Selling Rs {d['size_cr']} cr now: expected {now['expected_clean']:.2f} vs fair {d['fair_clean']:.2f} "
                f"(haircut {now['haircut_pts']:.2f} pts). Expected {d['liquidity']['expected_days_to_next_print']:.0f} "
                f"business days to a natural buyer. At moderate risk aversion the best plan is to wait "
                f"{d['recommended_wait_days']} days.")
    if tool == "stress":
        return (f"Scenario on {d['issuer']}: price {d['base_clean']:.2f} -> {d['stressed_clean']:.2f} "
                f"({d['pnl_pts']:+.2f} pts), spread {d['base_spread_bps']:.0f} -> {d['stressed_spread_bps']:.0f} bps; "
                f"stressed 90% band {d['stressed_band90'][0]:.2f}-{d['stressed_band90'][1]:.2f}.")
    if tool == "watchlist":
        if not d["watch_down"]:
            near = "; ".join(f"{r['issuer']} ({r['agency_rating']} vs market {r['implied_rating']}, "
                             f"gap {r['gap_notches']:+.1f} notches)" for r in d.get("closest", []))
            return ("No issuer is currently priced >=2 notches below its agency rating with 80% confidence. "
                    f"Largest gaps right now: {near}.")
        parts = [f"{r['issuer']} (agency {r['agency_rating']}, market-implied {r['implied_rating']}, "
                 f"P={r['prob_downgrade_gap']:.0%})" for r in d["watch_down"][:5]]
        return "Market is pricing these issuers well below their agency ratings: " + "; ".join(parts) + "."
    if tool == "calibration":
        nt = (d.get("next_trade") or {}).get("TrueMark (robust Kalman + ACI)", {})
        lt = (d.get("next_trade") or {}).get("Last-trade carry (stale mark)", {})
        ew = d.get("early_warning") or {}
        return (f"Out-of-sample, TrueMark's next-trade error is {nt.get('mae_bps', 0):.1f} bps vs "
                f"{lt.get('mae_bps', 0):.1f} bps for stale last-trade marks; its 90% intervals covered "
                f"{nt.get('coverage_90', 0):.1%} of prints. Shadow ratings flagged distressed issuers a median "
                f"{ew.get('median_lead_business_days') or 0:.0f} business days before agency downgrades.")
    if tool == "dispute":
        return d["verdict"] + f" Fair {d['fair_clean']:.2f}, 90% band {d['band90'][0]:.2f}-{d['band90'][1]:.2f}."
    return ("Ask me things like: 'What is Kaveri Developers worth?', 'Why did INE... move?', "
            "'Is 98.5 a fair price to buy Narmada Fincorp?', 'If I sell 10 lakh of X now what do I get?', "
            "'Which issuers look riskier than their rating?', 'How accurate is the model?'")


def ask(svc, question: str, day: int) -> dict:
    llm = svc.llm
    route, route_method = None, "rules"
    if llm.available:
        try:
            r = llm.chat_json(ROUTER, question)
            if r.get("tool") in TOOLS:
                route, route_method = {"tool": r["tool"], "args": r.get("args") or {}}, f"llm:{llm.provider}"
        except (LLMUnavailable, ValueError):
            pass
    rules = rule_route(question, svc)
    if route is None:
        route = rules
    else:
        # drop malformed keys (e.g. a schema copied literally) and back-fill anything the
        # LLM missed from the deterministic parser when both agree on the tool
        args = {k: v for k, v in route["args"].items() if "|" not in str(k) and v not in (None, "")}
        for k, v in rules["args"].items():
            if k not in args and (k == "bond" or rules["tool"] == route["tool"]):
                args[k] = v
        route["args"] = args
    data = run_tool(svc, route["tool"], route["args"], day)
    answer = template_answer(route["tool"], data)
    method, grounding = "template", None
    if llm.available and "error" not in data and route["tool"] != "help":
        try:
            text = llm.chat(ANSWER, f"QUESTION: {question}\nDATA: {_round_floats(data)}\nDRAFT: {answer}", temperature=0.2)
            grounding = verify_numbers(text, [data, answer])
            if grounding["grounded"]:
                answer, method = text, f"llm:{llm.provider}"
        except LLMUnavailable:
            pass
    return {"question": question, "tool": route["tool"], "args": route["args"], "route_method": route_method,
            "answer": answer, "answer_method": method, "grounding": grounding, "data": data}
