"""Assign human-readable categories to parsed bank transactions.

Rules, in order:

1. A custom rule for the exact merchant name wins over everything else.
2. Every credit is ``Income & Refunds``. Debits never use income keywords: a debit
   labelled "refund" or "interest" is still an expense unless a user overrides it.
3. Merchant keywords are matched as whole words or phrases, longest phrase first.
4. An unmatched debit is ``Transfers & P2P`` only when the extractor saw a UPI
   payment with a VPA whose local part is a dotted personal-looking name that
   agrees with the merchant, and the merchant has no business-like word. Missing
   VPAs, numeric handles, other rails and autopay debits stay ``Other``.
5. Anything else is ``Other``.

The P2P test is deliberately narrow. A narration cannot distinguish a person
from a sole proprietor, so an unmatched shop with a personal-looking VPA may be
miscategorised; ``custom_rules`` is the way to correct that. Merchant keywords
are only a hint about spending, never about income.

All processing is local; no transaction data leaves the machine.
"""

import re
from typing import Any

import pandas as pd

from upi_pulse.upi_extractor import UpiDetails, extract_upi_details

__all__ = ["CATEGORIES", "categorize_dataframe", "categorize_transaction"]

FOOD_DINING = "Food & Dining"
COMMUTE_TRAVEL = "Commute & Travel"
BILLS_UTILITIES = "Bills & Utilities"
ENTERTAINMENT_SUBSCRIPTIONS = "Entertainment & Subscriptions"
SHOPPING_RETAIL = "Shopping & Retail"
TRANSFERS_P2P = "Transfers & P2P"
INCOME_REFUNDS = "Income & Refunds"
OTHER = "Other"

CATEGORIES = frozenset(
    {
        FOOD_DINING,
        COMMUTE_TRAVEL,
        BILLS_UTILITIES,
        ENTERTAINMENT_SUBSCRIPTIONS,
        SHOPPING_RETAIL,
        TRANSFERS_P2P,
        INCOME_REFUNDS,
        OTHER,
    }
)
CATEGORY_BY_KEY = {category.casefold(): category for category in CATEGORIES}

# "Reliance Jio" is explicit so the longest phrase beats the "Reliance" shop keyword.
KEYWORDS: dict[str, tuple[str, ...]] = {
    FOOD_DINING: (
        "Zomato",
        "Swiggy",
        "Zepto",
        "Blinkit",
        "Instamart",
        "Cafe",
        "Chai",
        "Restaurant",
        "Dominos",
        "McDonalds",
    ),
    COMMUTE_TRAVEL: (
        "Uber",
        "Ola",
        "Rapido",
        "IRCTC",
        "Metro",
        "MMMOPL",
        "HPCL",
        "IOCL",
        "BPCL",
        "Shell",
        "RedBus",
        "IndiGo",
    ),
    BILLS_UTILITIES: (
        "Reliance Jio",
        "Adani Electricity",
        "ACT Fibernet",
        "Tata Power",
        "Airtel",
        "BESCOM",
        "MSEDCL",
        "BSNL",
        "Jio",
        "Vi",
        "Gas",
    ),
    ENTERTAINMENT_SUBSCRIPTIONS: (
        "Prime Video",
        "BookMyShow",
        "Spotify",
        "Netflix",
        "YouTube",
        "Hotstar",
        "Steam",
        "Apple",
    ),
    SHOPPING_RETAIL: (
        "Amazon Pay",
        "Flipkart",
        "Decathlon",
        "Myntra",
        "Reliance",
        "Zudio",
        "Nykaa",
        "Amazon",
        "Ajio",
        "DMart",
    ),
}

# Words that make a payee look like a business rather than a person.
BUSINESS_WORDS = frozenset(
    {
        "AGENCY",
        "COMPANY",
        "ENTERPRISE",
        "ENTERPRISES",
        "FIRM",
        "GROUP",
        "LTD",
        "LLP",
        "MART",
        "PAY",
        "PVT",
        "RETAIL",
        "SERVICE",
        "SERVICES",
        "SHOP",
        "SOLUTIONS",
        "STORE",
        "TECH",
        "TRADERS",
    }
)


def _keyword_pattern(keyword: str) -> re.Pattern[str]:
    words = [re.escape(word) for word in keyword.split()]
    return re.compile(r"\b" + r"\s+".join(words) + r"\b", re.IGNORECASE)


_KEYWORD_RULES = tuple(
    sorted(
        ((keyword, category) for category, keywords in KEYWORDS.items() for keyword in keywords),
        key=lambda rule: (-len(rule[0]), rule[0].casefold()),
    )
)
KEYWORD_RULES: tuple[tuple[re.Pattern[str], str], ...] = tuple(
    (_keyword_pattern(keyword), category) for keyword, category in _KEYWORD_RULES
)


def categorize_transaction(
    narration: str | None,
    withdrawal: float = 0.0,
    deposit: float = 0.0,
    custom_rules: dict[str, str] | None = None,
) -> str:
    """Return the category for one transaction.

    Args:
        narration: Raw narration text; blanks are treated as unknown payees.
        withdrawal: Debit amount. Zero/NaN means "not a debit".
        deposit: Credit amount. A positive value always means ``Income & Refunds``.
        custom_rules: Exact merchant name to category overrides.

    Raises:
        ValueError: A custom rule names a category this module does not know.
    """
    rules = _normalise_rules(custom_rules)
    details = extract_upi_details(narration)
    text = "" if narration is None or pd.isna(narration) else str(narration)
    return _categorise(details, text, withdrawal, deposit, rules)


def categorize_dataframe(
    frame: pd.DataFrame, custom_rules: dict[str, str] | None = None
) -> pd.DataFrame:
    """Return a copy of ``frame`` with extractor fields and a ``category`` column.

    Missing narration/amount columns are treated as blank/zero so an empty or
    minimal frame is still handled. The input frame is never modified.

    Raises:
        ValueError: A custom rule names a category this module does not know.
    """
    rules = _normalise_rules(custom_rules)
    narrations = frame["narration"].tolist() if "narration" in frame else [None] * len(frame)
    withdrawals = frame["withdrawal"].tolist() if "withdrawal" in frame else [0.0] * len(frame)
    deposits = frame["deposit"].tolist() if "deposit" in frame else [0.0] * len(frame)

    details = [extract_upi_details(text) for text in narrations]
    result = frame.copy()
    result["payment_mode"] = [record["payment_mode"] for record in details]
    result["merchant"] = [record["merchant"] for record in details]
    result["upi_vpa"] = [record["upi_vpa"] for record in details]
    result["is_autopay_tag"] = [record["is_autopay_tag"] for record in details]
    result["category"] = [
        _categorise(record, text, withdrawal, deposit, rules)
        for record, text, withdrawal, deposit in zip(
            details, narrations, withdrawals, deposits, strict=True
        )
    ]
    return result


def _normalise_rules(custom_rules: dict[str, str] | None) -> dict[str, str]:
    if not custom_rules:
        return {}
    rules: dict[str, str] = {}
    for merchant, category in custom_rules.items():
        key = " ".join(str(merchant).split()).casefold()
        if not key:
            raise ValueError(f"Custom rule needs a merchant name, got {merchant!r}.")
        try:
            canonical = CATEGORY_BY_KEY[str(category).strip().casefold()]
        except KeyError:
            allowed = ", ".join(sorted(CATEGORIES))
            raise ValueError(
                f"Unknown category {category!r} for merchant {merchant!r}. "
                f"Expected one of: {allowed}."
            ) from None
        rules[key] = canonical
    return rules


def _is_positive(amount: Any) -> bool:
    try:
        return float(amount) > 0
    except (TypeError, ValueError):
        return False


def _match_keyword(text: str) -> str | None:
    for pattern, category in KEYWORD_RULES:
        if pattern.search(text):
            return category
    return None


def _looks_like_person(details: UpiDetails) -> bool:
    if details["payment_mode"] != "UPI" or details["is_autopay_tag"]:
        return False
    vpa = details["upi_vpa"]
    if not vpa:
        return False
    local_part = vpa.split("@", 1)[0]
    parts = [part for part in re.split(r"[.+_]", local_part) if part]
    if len(parts) < 2 or not all(part.isalpha() for part in parts):
        return False
    merchant_words = re.findall(r"[A-Za-z]+", details["merchant"])
    if not merchant_words or any(word.upper() in BUSINESS_WORDS for word in merchant_words):
        return False
    names = {part.casefold() for part in parts}
    return all(word.casefold() in names for word in merchant_words)


def _categorise(
    details: UpiDetails,
    narration: str,
    withdrawal: Any,
    deposit: Any,
    rules: dict[str, str],
) -> str:
    if override := rules.get(details["merchant"].strip().casefold()):
        return override
    if _is_positive(deposit):
        return INCOME_REFUNDS

    haystack = " ".join(part for part in (details["merchant"], narration) if part)
    if category := _match_keyword(haystack):
        return category
    # With no amounts supplied, a UPI payee is still treated as a debit.
    is_debit = _is_positive(withdrawal) or not _is_positive(deposit)
    if is_debit and _looks_like_person(details):
        return TRANSFERS_P2P
    return OTHER
