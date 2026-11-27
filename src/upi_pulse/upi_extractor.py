"""Extract payment metadata from free-form bank narration strings.

Bank narrations are messy: the same UPI debit may be written with slashes, hyphens
or pipes, and often mixes a reference number, a merchant, a bank code, a VPA and a
short description into one line. This module turns that line into four small,
deterministic fields that the categoriser and subscription detector can consume.

Everything is local string processing; no narration is sent anywhere.
"""

import re
from typing import TypedDict

__all__ = ["UpiDetails", "extract_upi_details"]


class UpiDetails(TypedDict):
    """Fields derived from a single narration."""

    payment_mode: str
    merchant: str
    upi_vpa: str | None
    is_autopay_tag: bool


AUTOPAY_RE = re.compile(r"\b(?:AUTO[\s-]*PAY|SI[\s-]*DEBIT|NACH|MANDATE|ECS)\b", re.IGNORECASE)
# Hyphens separate narration fields, so neither side of a VPA may contain one.
VPA_RE = re.compile(r"(?<![\w@])[\w.+]+@[A-Za-z][A-Za-z0-9]*(?:\.[A-Za-z0-9]+)*")
SEPARATOR_RE = re.compile(r"[/|~]|\s*-\s*")
LEGAL_SUFFIX_RE = re.compile(r"\s+(?:PVT\s+)?LTD\.?$", re.IGNORECASE)
MASKED_RE = re.compile(r"[Xx*#]")
BLANK_VALUES = frozenset({"", "nan", "none", "nat", "<na>"})

# Order matters: a UPI AutoPay debit is still a UPI payment, with the recurring
# nature recorded separately in ``is_autopay_tag``.
MODE_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("UPI", re.compile(r"\bUPI\b", re.IGNORECASE)),
    ("NEFT/IMPS", re.compile(r"\b(?:NEFT|IMPS|RTGS)\b", re.IGNORECASE)),
    ("Card", re.compile(r"\b(?:CARD|POS|ECOM)\b", re.IGNORECASE)),
    ("Auto-Debit/SI", AUTOPAY_RE),
)

# Tokens that describe the rails, the mandate or a cash withdrawal, not the payee.
MODE_WORDS = frozenset(
    {
        "UPI",
        "DR",
        "CR",
        "DEBIT",
        "CREDIT",
        "NEFT",
        "IMPS",
        "RTGS",
        "CARD",
        "POS",
        "ECOM",
        "SI",
        "AUTO",
        "AUTOPAY",
        "NACH",
        "MANDATE",
        "ECS",
        "ATM",
        "CASH",
        "WDL",
        "WITHDRAW",
        "WITHDRAWAL",
        "NA",
        "NIL",
        "NONE",
    }
)

# Descriptions of the transaction rather than names of a payee.
GENERIC_WORDS = frozenset(
    {
        "PAYMENT",
        "PAY",
        "TXN",
        "TRANSACTION",
        "PURCHASE",
        "ORDER",
        "RECEIPT",
        "INFO",
        "REMARKS",
        "DESCRIPTION",
        "REF",
        "REFERENCE",
    }
)

# Banks, PSPs and wallet handles that sit between the merchant and the description.
PROVIDER_WORDS = frozenset(
    {
        "ICICI",
        "HDFC",
        "AXIS",
        "AXISBANK",
        "SBI",
        "KOTAK",
        "PAYTM",
        "YES",
        "YESBANK",
        "INDUSIND",
        "BARODA",
        "PNB",
        "BOI",
        "CANARA",
        "UNION",
        "IDFC",
        "FEDERAL",
        "APL",
        "YBL",
        "OKAXIS",
        "OKICICI",
        "OKSBI",
        "OKHDFCBANK",
        "BANK",
    }
)

# A trailing city is a location, not part of the merchant name.
CITY_WORDS = frozenset(
    {
        "AHMEDABAD",
        "BANGALORE",
        "BENGALURU",
        "BHOPAL",
        "CHANDIGARH",
        "CHENNAI",
        "DELHI",
        "GURGAON",
        "GURUGRAM",
        "HYDERABAD",
        "INDORE",
        "JAIPUR",
        "KANPUR",
        "KOCHI",
        "KOLKATA",
        "LUCKNOW",
        "MUMBAI",
        "NAGPUR",
        "NEW DELHI",
        "NOIDA",
        "PATNA",
        "PUNE",
        "SURAT",
        "VADODARA",
        "VISAKHAPATNAM",
    }
)
# Longest names first, so "NEW DELHI" is stripped as one city rather than just "DELHI".
CITY_ENTRIES = tuple(sorted(CITY_WORDS, key=lambda city: len(city.split()), reverse=True))

# Whole-name aliases for the three brands that banks commonly append a country or
# descriptor word to. Keys are casefolded; no generic suffix stripping is performed.
MERCHANT_ALIASES = {
    "netflix com": "Netflix",
    "spotify india": "Spotify",
    "uber india": "Uber",
}


def extract_upi_details(narration: str | None) -> UpiDetails:
    """Return payment mode, merchant, VPA and autopay flag for one narration.

    Missing, blank or pandas-null narrations yield a safe "Other"/"Unknown" record.

    Args:
        narration: Raw narration text from a parsed statement row.

    Returns:
        A :class:`UpiDetails` dictionary with keys ``payment_mode``, ``merchant``,
        ``upi_vpa`` and ``is_autopay_tag``.
    """
    text = _as_text(narration)
    return UpiDetails(
        payment_mode=_detect_payment_mode(text),
        merchant=_extract_merchant(text),
        upi_vpa=_extract_vpa(text),
        is_autopay_tag=bool(AUTOPAY_RE.search(text)),
    )


def _as_text(narration: str | None) -> str:
    if narration is None:
        return ""
    text = str(narration).strip()
    if text.lower() in BLANK_VALUES:
        return ""
    return " ".join(text.split())  # PDF cells can contain stray line breaks


def _detect_payment_mode(text: str) -> str:
    for mode, pattern in MODE_PATTERNS:
        if pattern.search(text):
            return mode
    return "Other"


def _extract_vpa(text: str) -> str | None:
    match = VPA_RE.search(text)
    return match.group(0).lower().rstrip(".-") if match else None


def _extract_merchant(text: str) -> str:
    if _is_atm_withdrawal(text):
        return "ATM Withdrawal"

    tokens = _split_tokens(text)

    # A real merchant normally appears before the bank code; descriptions such as
    # "Lunch Order" come afterwards, so the first clean token wins.
    for token in tokens:
        if not _is_noise(token):
            if cleaned := _clean_merchant(token):
                return cleaned

    # If every token was generic (e.g. "Payment"), the VPA local part is the best
    # available payee name.
    if vpa := _extract_vpa(text):
        local_name = re.sub(r"[.+]", " ", vpa.split("@", 1)[0])
        if not _is_noise(local_name):
            if cleaned := _clean_merchant(local_name):
                return cleaned

    # Some narrations only contain provider names (e.g. a Paytm wallet debit).
    for token in tokens:
        if not _is_hard_noise(token) and not _is_generic(token) and not _is_city(token):
            if cleaned := _clean_merchant(token):
                return cleaned

    return "Unknown"


def _split_tokens(text: str) -> list[str]:
    """Keep multi-word merchant names whole, but break up card/reference prefixes."""
    tokens: list[str] = []
    for part in SEPARATOR_RE.split(text):
        part = part.strip()
        if not part:
            continue
        words = part.split()
        needs_split = len(words) > 1 and (
            words[0].upper() in MODE_WORDS
            or any(
                MASKED_RE.search(word) and any(char.isdigit() for char in word) for word in words
            )
            or any(not any(char.isalpha() for char in word) for word in words)
        )
        if not needs_split:
            tokens.append(part)
            continue
        # Card/POS narrations put the rail and masked card number before the payee.
        # Keep the rest of the part together so multi-word names survive intact.
        if _is_prefix_word(words[0]):
            if merchant_words := _merchant_words_after_prefix(words):
                tokens.append(" ".join(merchant_words))
                continue
        tokens.extend(words)
    return tokens


def _is_prefix_word(word: str) -> bool:
    return (
        word.upper() in MODE_WORDS
        or not any(char.isalpha() for char in word)
        or bool(MASKED_RE.search(word) and any(char.isdigit() for char in word))
    )


def _merchant_words_after_prefix(words: list[str]) -> list[str]:
    kept: list[str] = []
    started = False
    for word in words:
        if not any(char.isalpha() for char in word) or (
            MASKED_RE.search(word) and any(char.isdigit() for char in word)
        ):
            continue
        if not started and (word.upper() in MODE_WORDS or _is_generic(word)):
            continue
        started = True
        kept.append(word)
    return kept


def _is_atm_withdrawal(text: str) -> bool:
    words = set(re.findall(r"[A-Z]+", text.upper()))
    return bool(words & {"ATM", "CASH"}) and bool(words & {"WDL", "WITHDRAW", "WITHDRAWAL"})


def _is_noise(token: str) -> bool:
    return _is_hard_noise(token) or _is_provider(token) or _is_generic(token) or _is_city(token)


def _is_hard_noise(token: str) -> bool:
    upper = token.upper()
    if "@" in token or not any(char.isalpha() for char in token) or upper in MODE_WORDS:
        return True
    compact = re.sub(r"\s+", "", token)
    # Masked card numbers contain a mix of digits and masking characters.
    return bool(MASKED_RE.search(compact) and any(char.isdigit() for char in compact))


def _is_generic(token: str) -> bool:
    return token.upper().rstrip(".") in GENERIC_WORDS


def _is_provider(token: str) -> bool:
    compact = re.sub(r"[\s-]", "", token).upper()
    return compact in PROVIDER_WORDS or (
        compact.endswith("BANK") and compact.removesuffix("BANK") in PROVIDER_WORDS
    )


def _is_city(token: str) -> bool:
    return token.upper().rstrip(".") in CITY_WORDS


def _strip_trailing_city(name: str) -> str:
    words = name.split()
    for city in CITY_ENTRIES:
        city_words = city.split()
        if len(words) <= len(city_words):
            continue
        tail = tuple(word.upper().rstrip(".,") for word in words[-len(city_words) :])
        if tail == tuple(city_words):
            return " ".join(words[: -len(city_words)])
    return name


def _tidy(token: str) -> str:
    cleaned = " ".join(token.split())
    cleaned = _strip_trailing_city(cleaned)
    cleaned = re.sub(r"^[^\w]+|[^\w]+$", "", cleaned)
    return LEGAL_SUFFIX_RE.sub("", cleaned).strip().title()


def _clean_merchant(token: str) -> str:
    """Tidy a candidate name, then apply an explicit whole-name alias."""
    cleaned = _tidy(token)
    return MERCHANT_ALIASES.get(cleaned.casefold(), cleaned) if cleaned else ""
