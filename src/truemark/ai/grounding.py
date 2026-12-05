"""Numeric grounding verifier - a hallucination firewall for financial text.

Every number an LLM writes must be traceable to a number the engine produced
(allowing for the usual presentational transforms: x100 for percentages,
x10000 for bps, rounding to the printed precision). Unsupported numbers =>
the LLM text is rejected and the deterministic template is shown instead.
"""
from __future__ import annotations

import math
import re

_NUM = re.compile(r"(?<![A-Za-z0-9])[-+]?(?:\d{1,3}(?:,\d{2,3})+|\d+)(?:\.\d+)?")


def _flatten(obj, out):
    if isinstance(obj, bool) or obj is None:
        return
    if isinstance(obj, (int, float)):
        if math.isfinite(obj):
            out.append(float(obj))
    elif isinstance(obj, dict):
        for v in obj.values():
            _flatten(v, out)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            _flatten(v, out)
    elif isinstance(obj, str):
        for m in _NUM.finditer(obj):
            try:
                out.append(float(m.group().replace(",", "")))
            except ValueError:
                pass


def extract_numbers(text: str) -> list:
    nums = []
    for m in _NUM.finditer(text):
        s = m.group()
        # skip ISIN-like / identifier fragments
        start = m.start()
        if start > 0 and text[start - 1] in "-/" and len(s) <= 2:
            continue
        try:
            nums.append((s, float(s.replace(",", ""))))
        except ValueError:
            pass
    return nums


# Unit conventions a writer may legitimately state without the engine producing
# them: price per 100 face, Rs 1 lakh (1,00,000) and Rs 1 crore (1,00,00,000).
UNIT_CONSTANTS = (100.0, 1e5, 1e7)


def verify_numbers(text: str, facts) -> dict:
    vals = []
    _flatten(facts, vals)
    cands = set(UNIT_CONSTANTS)
    for v in vals:
        for t in (v, v * 100, v * 1e4, v / 100, abs(v), abs(v) * 100, abs(v) * 1e4, v * 1000, abs(v) * 1000):
            cands.add(t)
    cands = list(cands)
    unsupported = []
    for raw, x in extract_numbers(text):
        dec = len(raw.split(".")[1]) if "." in raw else 0
        if dec == 0 and abs(x) <= 12:
            continue                       # small counts / ordinals
        if dec == 0 and 1990 <= x <= 2100:
            continue                       # years
        tol = 0.5 * 10 ** (-dec) + 1e-9
        tol = max(tol, abs(x) * 0.002)     # 0.2% relative slack for rounding chains
        if not any(abs(abs(x) - abs(c)) <= tol for c in cands):
            unsupported.append(raw)
    return {"grounded": not unsupported, "unsupported": unsupported,
            "n_numbers": len(extract_numbers(text))}
