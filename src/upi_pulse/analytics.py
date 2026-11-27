"""Dashboard-ready aggregates from parsed transactions.

KPI calculation deliberately takes the transactions to summarise and the
subscription table as two separate inputs. The app can therefore filter the
ledger while still using subscriptions detected from the full statement history.

All helpers return new objects, never mutate their inputs, and run locally.
"""

from decimal import ROUND_HALF_UP, Decimal, InvalidOperation, localcontext

import pandas as pd

from upi_pulse.categorizer import categorize_dataframe
from upi_pulse.subscription_detector import GENERIC_MERCHANTS, detect_subscriptions

__all__ = [
    "CATEGORY_COLUMNS",
    "KPIS",
    "TREND_COLUMNS",
    "build_analytics",
    "calculate_kpis",
    "category_spend_totals",
    "format_inr",
    "monthly_income_vs_expense",
]

KPIS = (
    "total_spent",
    "total_income",
    "net_savings",
    "savings_rate_pct",
    "monthly_subscription_burn",
    "top_merchant",
)
CATEGORY_COLUMNS = ("category", "total_spent")
TREND_COLUMNS = ("month", "income", "expense")
PAISA = Decimal("0.01")
MONTHS_PER_YEAR = 12


def format_inr(value: int | float | Decimal | str | None) -> str:
    """Format a finite number as Indian-rupee text with two decimals.

    Ties are rounded half up, so ``1.005`` becomes ``₹1.01``. A negative value
    whose rounded magnitude is zero is printed as ``₹0.00``, never ``-₹0.00``.

    Raises:
        ValueError: The value is missing, non-numeric, NaN or infinite.
    """
    try:
        number = Decimal(str(value))
    except (InvalidOperation, TypeError, ValueError):
        raise ValueError(f"format_inr requires a finite numeric value, got {value!r}") from None
    if not number.is_finite():
        raise ValueError(f"format_inr requires a finite numeric value, got {value!r}")

    rounded = _round_half_up(number)
    formatted = f"{abs(rounded):f}"
    integer_part, _, fraction = formatted.partition(".")
    sign = "-₹" if rounded < 0 else "₹"
    return f"{sign}{_group_indian(integer_part)}.{fraction}"


def calculate_kpis(
    transactions: pd.DataFrame,
    subscriptions: pd.DataFrame | None = None,
    custom_rules: dict[str, str] | None = None,
) -> dict[str, float | str | None]:
    """Return headline KPIs for ``transactions`` and a subscription table.

    ``subscriptions`` should come from the full statement history when the
    dashboard shows a filtered ledger. If omitted, it is detected from
    ``transactions`` for convenience.
    """
    withdrawals = _amounts(transactions, "withdrawal")
    deposits = _amounts(transactions, "deposit")
    total_spent = _rounded_total(withdrawals)
    total_income = _rounded_total(deposits)
    net_savings = round(total_income - total_spent, 2)
    savings_rate = round(net_savings / total_income * 100, 2) if total_income > 0 else 0.0

    if subscriptions is None:
        subscriptions = detect_subscriptions(transactions, custom_rules)

    return {
        "total_spent": total_spent,
        "total_income": total_income,
        "net_savings": net_savings,
        "savings_rate_pct": savings_rate,
        "monthly_subscription_burn": _subscription_burn(subscriptions),
        "top_merchant": _top_merchant(transactions, custom_rules),
    }


def category_spend_totals(
    transactions: pd.DataFrame, custom_rules: dict[str, str] | None = None
) -> pd.DataFrame:
    """Return withdrawals per category, sorted by spend descending."""
    enriched = categorize_dataframe(transactions, custom_rules)
    if enriched.empty:
        return _empty_category_frame()

    work = pd.DataFrame(
        {
            "category": enriched["category"].fillna("").astype(str),
            "amount": _amounts(enriched, "withdrawal"),
        }
    )
    work = work[work["amount"] > 0]
    if work.empty:
        return _empty_category_frame()

    totals = work.groupby("category", as_index=False, sort=True)["amount"].sum()
    totals = totals.rename(columns={"amount": "total_spent"})
    totals["total_spent"] = totals["total_spent"].round(2)
    totals = totals.sort_values(
        ["total_spent", "category"], ascending=[False, True], kind="stable"
    ).reset_index(drop=True)
    return totals.astype({"category": "object", "total_spent": "float64"})


def monthly_income_vs_expense(transactions: pd.DataFrame) -> pd.DataFrame:
    """Return one chronological row per month with income and expense totals."""
    if "date" not in transactions or transactions.empty:
        return _empty_trend_frame()

    dates = pd.to_datetime(transactions["date"], errors="coerce", format="mixed").astype(
        "datetime64[ns]"
    )
    work = pd.DataFrame(
        {
            "period": dates.dt.to_period("M"),
            "income": _amounts(transactions, "deposit"),
            "expense": _amounts(transactions, "withdrawal"),
        }
    )
    work = work.dropna(subset=["period"])
    if work.empty:
        return _empty_trend_frame()

    grouped = work.groupby("period", as_index=False, sort=True)[["income", "expense"]].sum()
    grouped["month"] = grouped["period"].dt.to_timestamp()
    grouped = grouped[list(TREND_COLUMNS)].reset_index(drop=True)
    grouped["income"] = grouped["income"].round(2)
    grouped["expense"] = grouped["expense"].round(2)
    return grouped.astype({"month": "datetime64[ns]", "income": "float64", "expense": "float64"})


def build_analytics(
    frame: pd.DataFrame,
    custom_rules: dict[str, str] | None = None,
    transactions: pd.DataFrame | None = None,
) -> dict[str, object]:
    """Build every dashboard table from a full statement and optional filtered rows."""
    subscriptions = detect_subscriptions(frame, custom_rules)
    visible = frame if transactions is None else transactions
    return {
        "kpis": calculate_kpis(visible, subscriptions, custom_rules),
        "category_spend": category_spend_totals(visible, custom_rules),
        "monthly_trends": monthly_income_vs_expense(visible),
        "subscriptions": subscriptions,
    }


def _round_half_up(number: Decimal) -> Decimal:
    with localcontext() as context:
        precision = max(28, len(number.as_tuple().digits) + 2, number.adjusted() + 3)
        context.prec = precision
        return number.quantize(PAISA, rounding=ROUND_HALF_UP)


def _group_indian(digits: str) -> str:
    if len(digits) <= 3:
        return digits
    groups: list[str] = []
    head, tail = digits[:-3], digits[-3:]
    while len(head) > 2:
        groups.append(head[-2:])
        head = head[:-2]
    if head:
        groups.append(head)
    groups.reverse()
    return ",".join([*groups, tail])


def _amounts(frame: pd.DataFrame, column: str) -> pd.Series:
    if column not in frame:
        return pd.Series(0.0, index=frame.index, dtype="float64")
    values = pd.to_numeric(frame[column], errors="coerce")
    return values.fillna(0.0).clip(lower=0.0).astype("float64")


def _rounded_total(values: pd.Series) -> float:
    return round(float(values.sum()), 2)


def _subscription_burn(subscriptions: pd.DataFrame) -> float:
    if subscriptions.empty:
        return 0.0
    amounts = _amounts(subscriptions, "avg_amount")
    if "frequency" in subscriptions:
        frequencies = subscriptions["frequency"].fillna("").astype(str).str.strip().str.lower()
    else:
        frequencies = pd.Series("", index=subscriptions.index)
    monthly = amounts[frequencies == "monthly"].sum()
    annual = amounts[frequencies == "annual"].sum() / MONTHS_PER_YEAR
    return round(float(monthly + annual), 2)


def _top_merchant(frame: pd.DataFrame, custom_rules: dict[str, str] | None) -> str | None:
    enriched = categorize_dataframe(frame, custom_rules)
    work = pd.DataFrame(
        {"merchant": enriched["merchant"], "amount": _amounts(enriched, "withdrawal")}
    )
    work = work[work["amount"] > 0]
    if work.empty:
        return None

    names = work["merchant"].fillna("").astype(str).str.strip()
    work = work.assign(merchant=names)
    work = work[~work["merchant"].str.lower().isin(GENERIC_MERCHANTS)]
    if work.empty:
        return None

    totals = work.groupby("merchant", sort=True)["amount"].sum()
    return str(totals.sort_values(ascending=False, kind="stable").index[0])


def _empty_category_frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "category": pd.Series(dtype="object"),
            "total_spent": pd.Series(dtype="float64"),
        }
    )


def _empty_trend_frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "month": pd.Series(dtype="datetime64[ns]"),
            "income": pd.Series(dtype="float64"),
            "expense": pd.Series(dtype="float64"),
        }
    )
