"""Read pay that an ad states in its TEXT, for when the provider's structured pay fields are empty.

Deliberately conservative: only explicit ranges with a currency marker ("$163,500 - $190,500", "$50-$60 per hour",
"INR 12-18 LPA"), only in the market's own currency, and only when the period is stated or the amounts are clearly annual.
Anything ambiguous returns None, because a missing number is better than a wrong one."""
from __future__ import annotations

import re

NUM = r"(\d{1,3}(?:,\d{3})+|\d+(?:\.\d+)?)\s*([kK])?"
SEP = r"\s*(?:-|–|—|to)\s*"
USD_RANGE = re.compile(rf"\$\s*{NUM}{SEP}\$?\s*{NUM}", re.I)
INR_RANGE = re.compile(rf"(?:₹|rs\.?|inr)\s*{NUM}{SEP}(?:₹|rs\.?|inr)?\s*{NUM}\s*(lpa|lakhs?|l\b|lacs?)?", re.I)
LPA_RANGE = re.compile(rf"{NUM}{SEP}{NUM}\s*(lpa|lakhs?\s*(?:per\s*annum|p\.?a\.?)|lacs?\s*(?:per\s*annum|p\.?a\.?))", re.I)
PERIODS = (("hour", re.compile(r"\b(per\s*hour|an\s*hour|/\s*h(ou)?r|hourly)\b", re.I)),
           ("month", re.compile(r"\b(per\s*month|a\s*month|/\s*mo(nth)?|monthly)\b", re.I)),
           ("year", re.compile(r"\b(per\s*year|a\s*year|per\s*annum|annual(ly)?|/\s*y(ea)?r|p\.?a\.?|salary)\b", re.I)))
FACTOR = {"year": 1, "month": 12, "hour": 2080}


def _value(digits: str, k: str | None) -> float:
    v = float(digits.replace(",", ""))
    return v * 1000 if k else v


def _period_near(text: str, end: int) -> str | None:
    window = text[end:end + 40]
    for name, rx in PERIODS:
        if rx.search(window):
            return name
    return None


def pay_from_text(text: str, currency: str | None) -> tuple[float, float] | None:
    """Return (low, high) as ANNUAL amounts in `currency`, or None when the text has no clear pay range."""
    if not text or currency not in ("USD", "INR"):
        return None
    if currency == "USD":
        m = USD_RANGE.search(text)
        if not m:
            return None
        low, high = _value(m.group(1), m.group(2)), _value(m.group(3), m.group(4))
        period = _period_near(text, m.end())
        if period is None:
            period = "year" if min(low, high) >= 20000 else None          # a bare "$50-60" could be hourly: skip it
        if period is None:
            return None
    else:
        m = LPA_RANGE.search(text) or INR_RANGE.search(text)
        if not m:
            return None
        if m.re is LPA_RANGE or (m.lastindex and m.lastindex >= 5 and m.group(5)):
            low, high = float(m.group(1).replace(",", "")) * 100000, float(m.group(3).replace(",", "")) * 100000
            period = "year"
        else:
            low, high = _value(m.group(1), m.group(2)), _value(m.group(3), m.group(4))
            period = _period_near(text, m.end()) or ("year" if min(low, high) >= 100000 else None)
            if period is None:
                return None
    if low > high:
        low, high = high, low
    if high > 3 * low:                                  # "$50 to $500" is a typo or two different things, not a pay band
        return None
    return low * FACTOR[period], high * FACTOR[period]
