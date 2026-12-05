"""Valuation-committee memo generator (auditor-ready, grounded)."""
from __future__ import annotations

from .grounding import verify_numbers
from .llm import LLMUnavailable

SYSTEM = """You are a fixed-income valuation analyst writing for a fund valuation committee and auditors.
Rewrite the DRAFT memo below into clear, professional prose (max 220 words, markdown, keep the headings).
Rules: use ONLY numbers that appear in the FACTS or DRAFT; never invent numbers, dates, ratings or names;
keep every caveat about uncertainty; no investment advice."""


def _pct(x):
    return f"{x * 100:.2f}%"


def template_memo(v: dict) -> str:
    b90 = v["bands"]["90"]
    b99 = v["bands"].get("99", b90)
    att = v.get("attribution", {})
    con = att.get("contributions_bps", {})
    sh = v.get("shadow", {})
    liq = v.get("liquidity", {})
    stale = v.get("days_since_trade")
    stale_txt = "has never printed" if stale is None else f"last printed {stale} business days ago"
    lines = [
        f"### Valuation memo - {v['issuer']} ({v['isin']}) as of {v['date']}",
        "",
        f"**Fair value (median): {v['clean_price']:.4f}** clean per 100 face, YTM {_pct(v['ytm'])}, "
        f"z-spread {v['spread_bps']:.1f} bps. Confidence grade **{v['grade']}**.",
        "",
        f"**Uncertainty.** 90% fair-value band {b90['price_lo']:.4f} - {b90['price_hi']:.4f} "
        f"(width {v['width_90_pts']:.3f} pts); 99% band {b99['price_lo']:.4f} - {b99['price_hi']:.4f}. "
        "Bands are conformally calibrated on out-of-sample prints; the bond " + stale_txt + ".",
        "",
        f"**Evidence.** Over the last {att.get('window_days', 60)} business days the mark moved "
        f"{att.get('total_bps', 0):+.1f} bps: own prints {con.get('own_bond', 0):+.1f}, issuer's other bonds "
        f"{con.get('same_issuer', 0):+.1f}, sector peers {con.get('sector_peers', 0):+.1f}, market "
        f"{con.get('market', 0):+.1f}, other (rating actions, roll-down) {att.get('other_bps', 0):+.1f}.",
        "",
        f"**Credit view.** Agency rating {sh.get('agency_rating', 'NR')}; market-implied {sh.get('implied_rating', 'NR')} "
        f"(gap {sh.get('gap_notches', 0):+.1f} notches, status {sh.get('status', 'n/a')}).",
        "",
        f"**Liquidity.** Expected {liq.get('expected_days_to_next_print', 0):.0f} business days to the next print "
        f"({liq.get('prints_lookback', 0)} prints in the look-back window).",
    ]
    if v.get("abstain"):
        lines += ["", "**Committee flag:** posterior uncertainty exceeds the abstention threshold - "
                      "a point mark should not be relied on without dealer polls."]
    return "\n".join(lines)


PRESENTATION = {"interval_levels_pct": [50, 80, 90, 95, 99]}


def build_memo(v: dict, llm=None) -> dict:
    draft = template_memo(v)
    v = dict(v, _presentation=PRESENTATION)
    if llm is None or not llm.available:
        return {"memo": draft, "method": "template", "grounding": verify_numbers(draft, v)}
    facts = {k: v[k] for k in ("clean_price", "ytm", "spread_bps", "width_90_pts", "bands", "days_since_trade",
                               "grade") if k in v}
    facts["attribution"] = v.get("attribution", {}).get("contributions_bps")
    try:
        text = llm.chat(SYSTEM, f"FACTS: {facts}\n\nDRAFT:\n{draft}", temperature=0.2)
    except LLMUnavailable as e:
        return {"memo": draft, "method": "template", "note": f"LLM unavailable: {e}",
                "grounding": verify_numbers(draft, v)}
    check = verify_numbers(text, [v, draft])  # draft is itself grounded in v
    if not check["grounded"]:
        return {"memo": draft, "method": "template",
                "note": f"LLM draft rejected by grounding verifier (unsupported numbers: {check['unsupported'][:5]})",
                "grounding": check}
    return {"memo": text, "method": f"llm:{llm.provider}", "grounding": check}
