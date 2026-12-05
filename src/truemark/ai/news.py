"""Credit-event extraction from news / rating rationales / exchange filings.

Output feeds ``analytics.scenarios.news_what_if`` as a *noisy measurement*:
severity sets the size of the implied spread move, confidence sets the
measurement noise, so rumours barely move marks while a filed default does.
"""
from __future__ import annotations

import difflib
import re

from .llm import LLMClient, LLMUnavailable

PROMPT = """You are a credit analyst. Read the text and return ONLY JSON:
{"issuer": string|null, "direction": 1 (credit worse) | -1 (credit better) | 0,
 "severity": 0|1|2|3  (1=minor e.g. weak results, 2=material e.g. downgrade/watch negative/liquidity stress,
                      3=severe e.g. payment default/insolvency/fraud),
 "confidence": number 0..1 (official filing/rating action ~0.9, mainstream report ~0.7, rumour ~0.3),
 "event_type": short string, "rationale": one sentence}"""

_NEG = [
    (3, r"default(?:ed|s)?\b|missed (?:an? |its |the )?(?:coupon|interest|principal|payment|redemption)|failed to (?:pay|service|repay)|non-payment|insolvency|nclt|bankrupt|fraud|forensic audit|moratorium|wilful"),
    (2, r"downgrad|rating watch with negative|credit watch negative|negative outlook|liquidity (?:crunch|stress|crisis)|auditor resign|delay(?:ed)? (?:in )?(?:payment|servicing)|covenant breach|sebi (?:order|probe)|asset quality (?:deteriorat|stress)"),
    (1, r"losses?|weak results|profit (?:fall|decline|drop)|slowdown|headwind|stress|pressure|concern|probe|penalty|refinancing risk"),
]
_POS = [
    (2, r"upgrad|positive outlook|capital infusion|equity infusion|stake (?:sale|acquired) by|strategic investor|prepaid|repaid in full"),
    (1, r"profit (?:rise|growth|jump)|strong results|raised .* funds|improv"),
]
_LOW_CONF = r"reportedly|sources said|rumou?r|speculat|unconfirmed|may |could |likely"
_HIGH_CONF = r"announced|said in a (?:filing|statement)|exchange filing|press release|rating rationale|has downgraded|has upgraded|disclosed"


def rule_extract(text: str, issuers: list) -> dict:
    low = text.lower()
    sev_neg = max([s for s, p in _NEG if re.search(p, low)] or [0])
    sev_pos = max([s for s, p in _POS if re.search(p, low)] or [0])
    if sev_neg >= sev_pos and sev_neg > 0:
        direction, severity = 1, sev_neg
    elif sev_pos > 0:
        direction, severity = -1, sev_pos
    else:
        direction, severity = 0, 0
    conf = 0.65
    if re.search(_HIGH_CONF, low):
        conf = 0.9
    if re.search(_LOW_CONF, low):
        conf = 0.35
    return {"issuer": match_issuer(text, issuers), "direction": direction, "severity": severity,
            "confidence": conf, "event_type": "keyword-detected", "rationale": "rule-based lexicon"}


_LEGAL = re.compile(r"\b(limited|ltd\.?|private|pvt\.?|plc|inc\.?|corporation|corp\.?|company|co\.)", re.I)


def match_issuer(text: str, issuers: list) -> str | None:
    if not text:
        return None
    low = " ".join(_LEGAL.sub(" ", text.lower()).split())
    for iss in sorted(issuers, key=len, reverse=True):
        if iss.lower() in low:
            return iss
    # first-word match (e.g. "Kaveri" -> "Kaveri Developers")
    best, best_score = None, 0.0
    words = set(re.findall(r"[a-z]{4,}", low))
    for iss in issuers:
        head = iss.split()[0].lower()
        if head in words:
            score = 0.8 + 0.2 * difflib.SequenceMatcher(None, iss.lower(), low[:200]).ratio()
            if score > best_score:
                best, best_score = iss, score
    return best


def extract_credit_event(text: str, issuers: list, llm: LLMClient | None = None) -> dict:
    rules = rule_extract(text, issuers)
    if llm is not None and llm.available:
        try:
            out = llm.chat_json(PROMPT, text[:6000])
            out["direction"] = int(max(-1, min(1, int(out.get("direction", 0)))))
            out["severity"] = int(max(0, min(3, int(out.get("severity", 0)))))
            out["confidence"] = float(max(0.05, min(1.0, float(out.get("confidence", 0.5)))))
            iss = out.get("issuer")
            out["issuer"] = match_issuer(iss, issuers) if iss else rules["issuer"]
            out["issuer"] = out["issuer"] or rules["issuer"]
            out["method"] = f"llm:{llm.provider}"
            out["rule_cross_check"] = {k: rules[k] for k in ("direction", "severity", "confidence")}
            return out
        except (LLMUnavailable, ValueError, TypeError) as e:
            rules["warning"] = f"LLM unavailable ({e}); used lexicon"
    rules["method"] = "rules"
    return rules
