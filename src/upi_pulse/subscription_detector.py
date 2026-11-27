"""Find recurring debits in a parsed bank statement.

The categoriser first enriches a copy of the statement with merchant names,
categories and AutoPay tags. Only positive withdrawals are considered. Merchants
are grouped case-insensitively, and a gap is the number of days between two
consecutive *unique* debit dates.

A payment is reported when its median gap is monthly (25-35 days) or annual
(355-375 days) and either its category is a bill or a subscription, or at least
two of its debits carry an AutoPay-type tag. Outside the bill/subscription
categories, a tag-qualified merchant is summarised from its tagged debits only,
so an unrelated one-off payment cannot distort the average or the dates.

Nothing is uploaded: all work is local DataFrame processing.
"""

import calendar
from statistics import median
from typing import Any

import pandas as pd

from upi_pulse.categorizer import (
    BILLS_UTILITIES,
    ENTERTAINMENT_SUBSCRIPTIONS,
    categorize_dataframe,
)

__all__ = ["OUTPUT_COLUMNS", "detect_subscriptions"]

OUTPUT_COLUMNS = (
    "merchant",
    "category",
    "avg_amount",
    "frequency",
    "last_paid",
    "next_expected_date",
    "annualized_cost",
)

RECURRING_CATEGORIES = frozenset({BILLS_UTILITIES, ENTERTAINMENT_SUBSCRIPTIONS})
# Rails, placeholders and cash withdrawals are not payees.
GENERIC_MERCHANTS = frozenset(
    {"atm withdrawal", "cash withdrawal", "unknown", "payment", "refund", "cashback"}
)
MONTHLY_GAP_RANGE = (25, 35)
ANNUAL_GAP_RANGE = (355, 375)
MONTHS_PER_YEAR = 12


def detect_subscriptions(
    frame: pd.DataFrame, custom_rules: dict[str, str] | None = None
) -> pd.DataFrame:
    """Return recurring debits with their cadence and projected annual cost.

    Args:
        frame: A statement from :func:`upi_pulse.parsers.parse_statement`.
        custom_rules: Merchant to category overrides passed to the categoriser.

    Returns:
        A new DataFrame with exactly :data:`OUTPUT_COLUMNS`. The input is unchanged.

    Raises:
        ValueError: A custom rule names an unknown category.
    """
    enriched = categorize_dataframe(frame, custom_rules)
    groups = _group_debits(_debit_rows(enriched))

    records = []
    for key in sorted(groups, key=str.casefold):
        if summary := _summarise(groups[key]):
            records.append(summary)
    return _to_frame(records)


def _debit_rows(frame: pd.DataFrame) -> list[dict[str, Any]]:
    """Turn enriched statement rows into clean debit records."""
    if frame.empty:
        return []

    dates = (
        pd.to_datetime(frame["date"], errors="coerce")
        if "date" in frame
        else pd.Series(pd.NaT, index=frame.index, dtype="datetime64[ns]")
    )
    amounts = (
        pd.to_numeric(frame["withdrawal"], errors="coerce")
        if "withdrawal" in frame
        else pd.Series(0.0, index=frame.index, dtype=float)
    )
    merchants = frame["merchant"] if "merchant" in frame else pd.Series("", index=frame.index)
    categories = frame["category"] if "category" in frame else pd.Series("", index=frame.index)
    tags = (
        frame["is_autopay_tag"]
        if "is_autopay_tag" in frame
        else pd.Series(False, index=frame.index)
    )

    rows: list[dict[str, Any]] = []
    for date, amount, merchant, category, tagged in zip(
        dates, amounts, merchants, categories, tags, strict=True
    ):
        value = _as_float(amount)
        if pd.isna(date) or value <= 0:
            continue
        name = "" if pd.isna(merchant) else " ".join(str(merchant).split())
        if not name or name.casefold() in GENERIC_MERCHANTS:
            continue
        rows.append(
            {
                "date": pd.Timestamp(date).normalize(),
                "merchant": name,
                "category": "" if pd.isna(category) else str(category),
                "amount": value,
                "tagged": not pd.isna(tagged) and bool(tagged),
            }
        )
    return rows


def _as_float(value: Any) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return 0.0


def _group_debits(rows: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    groups: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        groups.setdefault(row["merchant"].casefold(), []).append(row)
    return groups


def _summarise(rows: list[dict[str, Any]]) -> dict[str, Any] | None:
    """Build one output record, or ``None`` when the merchant is not recurring."""
    category = rows[0]["category"]
    tagged_rows = [row for row in rows if row["tagged"]]
    tagged_dates = {row["date"] for row in tagged_rows}

    if category in RECURRING_CATEGORIES:
        source = rows
    elif len(tagged_dates) >= 2:
        source = tagged_rows
    else:
        return None

    dates = sorted({row["date"] for row in source})
    if len(dates) < 2:
        return None
    if (frequency := _frequency(dates)) is None:
        return None

    avg_amount = round(sum(row["amount"] for row in source) / len(source), 2)
    advance_months = 1 if frequency == "Monthly" else MONTHS_PER_YEAR
    annual_multiplier = MONTHS_PER_YEAR if frequency == "Monthly" else 1
    last_paid = dates[-1]
    return {
        "merchant": rows[0]["merchant"],
        "category": category,
        "avg_amount": avg_amount,
        "frequency": frequency,
        "last_paid": last_paid,
        "next_expected_date": _add_months(last_paid, advance_months),
        "annualized_cost": round(avg_amount * annual_multiplier, 2),
    }


def _frequency(dates: list[pd.Timestamp]) -> str | None:
    gaps = [(later - earlier).days for earlier, later in zip(dates[:-1], dates[1:], strict=True)]
    gap = median(gaps)
    if MONTHLY_GAP_RANGE[0] <= gap <= MONTHLY_GAP_RANGE[1]:
        return "Monthly"
    if ANNUAL_GAP_RANGE[0] <= gap <= ANNUAL_GAP_RANGE[1]:
        return "Annual"
    return None


def _add_months(day: pd.Timestamp, months: int) -> pd.Timestamp:
    """Advance calendar months, clamping to the last valid day of the target month."""
    index = day.month - 1 + months
    year = day.year + index // MONTHS_PER_YEAR
    month = index % MONTHS_PER_YEAR + 1
    last_day = calendar.monthrange(year, month)[1]
    return pd.Timestamp(year=year, month=month, day=min(day.day, last_day))


def _to_frame(records: list[dict[str, Any]]) -> pd.DataFrame:
    result = pd.DataFrame(records, columns=OUTPUT_COLUMNS)
    result["avg_amount"] = result["avg_amount"].astype(float)
    result["annualized_cost"] = result["annualized_cost"].astype(float)
    result["last_paid"] = pd.to_datetime(result["last_paid"]).astype("datetime64[ns]")
    result["next_expected_date"] = pd.to_datetime(result["next_expected_date"]).astype(
        "datetime64[ns]"
    )
    return result
