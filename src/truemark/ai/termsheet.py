"""Term-sheet / information-memorandum parser.

LLM path: extract a strict JSON schema. Rule path: regex + keyword grammar.
Either way the result is *validated by constructing a Bond* (day-count
normalisation, frequency whitelist, maturity > issue) - an LLM cannot inject
an invalid instrument into the pricer.
"""
from __future__ import annotations

import re
from datetime import date, datetime

from ..bondmath import Bond, normalize_daycount
from .llm import LLMClient, LLMUnavailable

SCHEMA_PROMPT = """You extract bond terms from Indian debt term sheets.
Return ONLY a JSON object with keys:
 issuer (string), isin (string or null), coupon_pct (number, annual %, 0 for zero-coupon),
 maturity (YYYY-MM-DD), issue_date (YYYY-MM-DD or null), frequency (one of 0,1,2,4,12),
 daycount (one of "ACT/365F","ACT/360","30/360","30E/360","ACT/ACT"),
 rating (e.g. "AA+" without agency, or null), rating_agency (string or null),
 sector (string or null), issue_size_cr (number or null),
 call_dates (list of YYYY-MM-DD), put_dates (list of YYYY-MM-DD), secured (true/false/null).
Do not guess values that are not in the text; use null."""

_MONTHS = {m: i for i, m in enumerate(
    ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"], 1)}

_SECTOR_WORDS = {
    "NBFC": ["nbfc", "non-banking", "finance company", "fincorp", "capital ltd", "microfinance", "lending"],
    "Housing Finance": ["housing finance", "home loan", "hfc"],
    "Infrastructure": ["infra", "road", "highway", "port", "toll", "infrastructure"],
    "Power": ["power", "energy", "renewable", "solar", "wind", "transmission"],
    "Real Estate": ["real estate", "realty", "developer", "housing project", "estates"],
    "Manufacturing": ["steel", "cement", "auto", "manufactur", "chemical", "polymer", "textile"],
    "Telecom": ["telecom", "network", "tower", "broadband"],
}


def _parse_date(s: str):
    s = s.strip().rstrip(".,")
    for fmt in ("%Y-%m-%d", "%d-%m-%Y", "%d/%m/%Y", "%d.%m.%Y", "%d-%b-%Y", "%d %b %Y", "%d %B %Y",
                "%B %d, %Y", "%b %d, %Y", "%d-%b-%y", "%d %b, %Y", "%d %B, %Y"):
        try:
            return datetime.strptime(s, fmt).date()
        except ValueError:
            continue
    return None


_DATE_RE = re.compile(
    r"(\d{4}-\d{2}-\d{2}|\d{1,2}[-/.]\d{1,2}[-/.]\d{4}|\d{1,2}(?:st|nd|rd|th)?[- ](?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*,?[- ]\d{2,4}"
    r"|(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]* \d{1,2}, \d{4})", re.I)


def _find_date_after(text: str, keys) -> date | None:
    low = text.lower()
    for k in keys:
        i = low.find(k)
        if i >= 0:
            m = _DATE_RE.search(text[i:i + 160])
            if m:
                d = _parse_date(re.sub(r"(\d)(st|nd|rd|th)", r"\1", m.group()))
                if d:
                    return d
    return None


def rule_parse(text: str) -> dict:
    low = text.lower()
    out = {"issuer": None, "isin": None, "coupon_pct": None, "maturity": None, "issue_date": None,
           "frequency": None, "daycount": None, "rating": None, "rating_agency": None, "sector": None,
           "issue_size_cr": None, "call_dates": [], "put_dates": [], "secured": None}
    m = re.search(r"\bIN[EF0-9][A-Z0-9]{9}\b", text)
    if m:
        out["isin"] = m.group()
    m = re.search(r"(?:issuer|name of (?:the )?issuer|company)\s*[:\-]\s*([^\n;|]+)", text, re.I)
    if m:
        out["issuer"] = re.sub(r"\s+", " ", m.group(1)).strip().rstrip(".")
    m = re.search(r"coupon(?: rate)?[^0-9\n]{0,40}?(\d{1,2}(?:\.\d{1,4})?)\s*%", text, re.I)
    if not m:
        m = re.search(r"(\d{1,2}(?:\.\d{1,4})?)\s*%\s*(?:p\.?a\.?|per annum)", text, re.I)
    if m:
        out["coupon_pct"] = float(m.group(1))
    if re.search(r"zero[- ]coupon|deep discount|cumulative", low):
        out["coupon_pct"] = out["coupon_pct"] if "cumulative" in low and out["coupon_pct"] else 0.0
        out["frequency"] = 0
    out["maturity"] = _find_date_after(text, ["maturity date", "redemption date", "final redemption", "maturity", "redeem"])
    out["issue_date"] = _find_date_after(text, ["deemed date of allotment", "date of allotment", "allotment date", "issue date", "issue opening"])
    if out["frequency"] is None:
        if re.search(r"semi[- ]?annual|half[- ]yearly|twice a year", low):
            out["frequency"] = 2
        elif re.search(r"quarterly", low):
            out["frequency"] = 4
        elif re.search(r"monthly", low):
            out["frequency"] = 12
        elif re.search(r"annual|yearly|per annum", low):
            out["frequency"] = 1
    if re.search(r"act(?:ual)?\s*/\s*act(?:ual)?", low):
        out["daycount"] = "ACT/ACT"
    elif re.search(r"act(?:ual)?\s*/\s*360", low):
        out["daycount"] = "ACT/360"
    elif re.search(r"30e\s*/\s*360", low):
        out["daycount"] = "30E/360"
    elif re.search(r"30\s*/\s*360", low):
        out["daycount"] = "30/360"
    elif re.search(r"act(?:ual)?\s*/\s*365", low):
        out["daycount"] = "ACT/365F"
    m = re.search(r"\b(CRISIL|ICRA|CARE|IND|India Ratings|Brickwork|BWR|Acuite|Infomerics)\b[^A-Za-z]{0,6}"
                  r"(AAA|AA\+|AA-|AA|A\+|A-|A|BBB\+|BBB-|BBB|BB\+|BB|B|C|D)(?![A-Za-z])", text)
    if m:
        out["rating_agency"], out["rating"] = m.group(1), m.group(2)
    m = re.search(r"(?:issue size|base issue|size of (?:the )?issue)[^0-9\n]{0,40}?([\d,]+(?:\.\d+)?)\s*(crore|cr|lakh)",
                  text, re.I)
    if m:
        v = float(m.group(1).replace(",", ""))
        out["issue_size_cr"] = v / 100 if m.group(2).lower() == "lakh" else v
    for kind, key in (("call_dates", "call"), ("put_dates", "put")):
        for mm in re.finditer(rf"{key} (?:option|date)[^\n]{{0,120}}", text, re.I):
            dm = _DATE_RE.search(mm.group())
            if dm:
                d = _parse_date(re.sub(r"(\d)(st|nd|rd|th)", r"\1", dm.group()))
                if d:
                    out[kind].append(d)
    if "unsecured" in low:
        out["secured"] = False
    elif "secured" in low:
        out["secured"] = True
    scan = (out["issuer"] or "").lower() + " " + low
    for sec, words in _SECTOR_WORDS.items():
        if any(w in (out["issuer"] or "").lower() for w in words):
            out["sector"] = sec
            break
    if out["sector"] is None:
        for sec, words in _SECTOR_WORDS.items():
            if any(w in scan for w in words):
                out["sector"] = sec
                break
    return out


def to_bond(fields: dict, today: date) -> Bond:
    def d(v):
        if v is None or isinstance(v, date):
            return v
        return _parse_date(str(v))
    mat = d(fields.get("maturity"))
    if mat is None:
        raise ValueError("maturity date not found")
    issue = d(fields.get("issue_date")) or min(today, mat)
    if issue >= mat:
        issue = today if today < mat else mat.replace(year=mat.year - 1)
    cpn = fields.get("coupon_pct")
    if cpn is None:
        raise ValueError("coupon not found")
    freq = fields.get("frequency")
    freq = 1 if freq is None else int(freq)
    if float(cpn) == 0:
        freq = 0
    dc = normalize_daycount(fields.get("daycount") or "ACT/365F")
    calls = tuple((d(x), 100.0) for x in fields.get("call_dates") or [] if d(x))
    puts = tuple((d(x), 100.0) for x in fields.get("put_dates") or [] if d(x))
    return Bond(isin=fields.get("isin") or "NEWISSUE0001", issuer=fields.get("issuer") or "New Issuer",
                coupon=float(cpn) / 100.0, maturity=mat, issue_date=issue, frequency=freq, daycount=dc,
                sector=fields.get("sector") or "Unknown", rating=fields.get("rating") or "NR",
                issue_size_cr=float(fields.get("issue_size_cr") or 100.0),
                call_schedule=calls, put_schedule=puts)


def parse_term_sheet(text: str, today: date, llm: LLMClient | None = None) -> dict:
    fields, method, warnings = None, "rules", []
    if llm is not None and llm.available:
        try:
            fields = llm.chat_json(SCHEMA_PROMPT, text[:12000])
            method = f"llm:{llm.provider}"
        except (LLMUnavailable, ValueError) as e:
            warnings.append(f"LLM extraction failed ({e}); used rule-based parser")
    rules = rule_parse(text)
    if fields is None:
        fields = rules
    else:
        # cross-check LLM against deterministic extraction; flag disagreements
        for k in ("coupon_pct", "maturity", "frequency", "rating"):
            a, b = fields.get(k), rules.get(k)
            if a is not None and b is not None and str(a) != str(b):
                warnings.append(f"LLM and rule parser disagree on {k}: {a} vs {b}")
        # any field the LLM left empty (e.g. sector, day count) is back-filled from rules
        for k, b in rules.items():
            if fields.get(k) is None and b is not None:
                fields[k] = b
    try:
        bond = to_bond(fields, today)
        ok = True
    except Exception as e:
        bond, ok = None, False
        warnings.append(f"validation failed: {e}")
    clean = {k: (v.isoformat() if isinstance(v, date) else v) for k, v in fields.items()}
    clean["call_dates"] = [x.isoformat() if isinstance(x, date) else x for x in (fields.get("call_dates") or [])]
    clean["put_dates"] = [x.isoformat() if isinstance(x, date) else x for x in (fields.get("put_dates") or [])]
    return {"fields": clean, "method": method, "valid": ok, "warnings": warnings, "bond": bond}
