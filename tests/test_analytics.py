from decimal import Decimal

import pandas as pd
import pytest

from upi_pulse.analytics import (
    CATEGORY_COLUMNS,
    KPIS,
    TREND_COLUMNS,
    build_analytics,
    calculate_kpis,
    category_spend_totals,
    format_inr,
    monthly_income_vs_expense,
)
from upi_pulse.categorizer import (
    BILLS_UTILITIES,
    COMMUTE_TRAVEL,
    ENTERTAINMENT_SUBSCRIPTIONS,
    FOOD_DINING,
    SHOPPING_RETAIL,
    TRANSFERS_P2P,
)
from upi_pulse.parsers import CANONICAL_COLUMNS, load_sample_statement
from upi_pulse.subscription_detector import OUTPUT_COLUMNS, detect_subscriptions


def make_frame(
    rows: list[tuple[object, str, float, float]],
) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "date": pd.Timestamp(date),
                "narration": narration,
                "withdrawal": float(withdrawal),
                "deposit": float(deposit),
                "balance": 0.0,
            }
            for date, narration, withdrawal, deposit in rows
        ],
        columns=CANONICAL_COLUMNS,
    )


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (0, "₹0.00"),
        (999, "₹999.00"),
        (1000, "₹1,000.00"),
        (99999.99, "₹99,999.99"),
        (100000, "₹1,00,000.00"),
        (10000000, "₹1,00,00,000.00"),
        (125000.5, "₹1,25,000.50"),
        (Decimal("1.005"), "₹1.01"),
        ("2.675", "₹2.68"),
        ("999999.995", "₹10,00,000.00"),
        (-1250, "-₹1,250.00"),
        (-0.004, "₹0.00"),
        ("-0.005", "-₹0.01"),
    ],
)
def test_format_inr(value, expected):
    assert format_inr(value) == expected


@pytest.mark.parametrize(
    "value",
    [
        float("nan"),
        float("inf"),
        float("-inf"),
        Decimal("NaN"),
        Decimal("Infinity"),
        None,
        "abc",
    ],
)
def test_format_inr_rejects_non_finite_values(value):
    with pytest.raises(ValueError, match="finite numeric"):
        format_inr(value)


def test_sample_kpis_are_exact():
    frame = load_sample_statement()
    subscriptions = detect_subscriptions(frame)

    kpis = calculate_kpis(frame, subscriptions)

    assert list(kpis) == list(KPIS)
    assert kpis["total_spent"] == 14245.46
    assert kpis["total_income"] == 195000.0
    assert kpis["net_savings"] == 180754.54
    assert kpis["savings_rate_pct"] == pytest.approx(92.69)
    assert kpis["monthly_subscription_burn"] == 1592.82
    assert kpis["top_merchant"] == "Amazon Pay"


def test_calculate_kpis_can_detect_subscriptions_when_table_is_omitted():
    frame = load_sample_statement()

    assert calculate_kpis(frame)["monthly_subscription_burn"] == 1592.82


def test_kpis_use_filtered_transactions_with_full_history_subscriptions():
    frame = load_sample_statement()
    september = frame[pd.to_datetime(frame["date"]).dt.to_period("M") == pd.Period("2026-09")]
    subscriptions = detect_subscriptions(frame)

    kpis = calculate_kpis(september, subscriptions)

    assert kpis["total_spent"] == 5355.82
    assert kpis["total_income"] == 65000.0
    assert kpis["monthly_subscription_burn"] == 1592.82


@pytest.mark.parametrize("frame", [pd.DataFrame(), pd.DataFrame(columns=CANONICAL_COLUMNS)])
def test_empty_kpis_are_stable(frame):
    kpis = calculate_kpis(frame, pd.DataFrame(columns=OUTPUT_COLUMNS))

    assert list(kpis) == list(KPIS)
    assert kpis["total_spent"] == 0.0
    assert kpis["total_income"] == 0.0
    assert kpis["net_savings"] == 0.0
    assert kpis["savings_rate_pct"] == 0.0
    assert kpis["monthly_subscription_burn"] == 0.0
    assert kpis["top_merchant"] is None


def test_subscriptions_with_unknown_frequency_are_ignored():
    frame = make_frame([("2026-01-01", "Jio Fiber", 100.0, 0.0)])
    subscriptions = pd.DataFrame(
        {
            "merchant": ["One", "Two", "Three"],
            "category": ["Bills & Utilities"] * 3,
            "avg_amount": [100.0, 500.0, 400.0],
            "frequency": ["Monthly", "Annual", "Weekly"],
            "last_paid": [pd.Timestamp("2026-01-01")] * 3,
            "next_expected_date": [pd.Timestamp("2026-02-01")] * 3,
            "annualized_cost": [1200.0, 500.0, 400.0],
        }
    )

    assert calculate_kpis(frame, subscriptions)["monthly_subscription_burn"] == round(
        100 + 500 / 12, 2
    )


def test_top_merchant_ignores_non_merchants_and_negative_withdrawals():
    frame = make_frame(
        [
            ("2026-01-01", "ATM WDL 000123 ANDHERI", 500.0, 0.0),
            ("2026-01-02", "Zomato", -100.0, 0.0),
        ]
    )

    kpis = calculate_kpis(frame)

    assert kpis["total_spent"] == 500.0
    assert kpis["top_merchant"] is None


def test_calculate_kpis_rejects_invalid_custom_rules():
    frame = load_sample_statement()

    with pytest.raises(ValueError, match="Unknown category"):
        calculate_kpis(frame, detect_subscriptions(frame), custom_rules={"Netflix": "Groceries"})


def test_sample_category_spend_totals():
    result = category_spend_totals(load_sample_statement())

    assert list(result.columns) == list(CATEGORY_COLUMNS)
    assert result["category"].tolist() == [
        SHOPPING_RETAIL,
        FOOD_DINING,
        BILLS_UTILITIES,
        ENTERTAINMENT_SUBSCRIPTIONS,
        TRANSFERS_P2P,
        COMMUTE_TRAVEL,
    ]
    assert result["total_spent"].tolist() == [4347.0, 2606.0, 2474.46, 2304.0, 1850.0, 664.0]
    assert result["total_spent"].is_monotonic_decreasing


def test_category_spend_totals_respect_custom_rules():
    frame = load_sample_statement()

    result = category_spend_totals(frame, custom_rules={"Amazon Pay": BILLS_UTILITIES})

    totals = dict(zip(result["category"], result["total_spent"], strict=True))
    assert totals[BILLS_UTILITIES] == 6821.46
    assert SHOPPING_RETAIL not in totals


def test_sample_monthly_trends():
    result = monthly_income_vs_expense(load_sample_statement())

    assert list(result.columns) == list(TREND_COLUMNS)
    assert result["month"].tolist() == [
        pd.Timestamp("2026-08-01"),
        pd.Timestamp("2026-09-01"),
        pd.Timestamp("2026-10-01"),
    ]
    assert result["income"].tolist() == [65000.0, 65000.0, 65000.0]
    assert result["expense"].tolist() == [4583.82, 5355.82, 4305.82]


def test_monthly_trends_sort_chronologically_and_skip_bad_dates():
    frame = make_frame(
        [
            ("2026-10-05", "Zomato", 10.0, 0.0),
            ("2026-08-01", "NEFT/CR/SALARY/ACME", 0.0, 100.0),
        ]
    )
    frame["date"] = frame["date"].astype(object)
    frame.loc[0, "date"] = "not a date"

    result = monthly_income_vs_expense(frame)

    assert result["month"].tolist() == [pd.Timestamp("2026-08-01")]
    assert result["income"].tolist() == [100.0]
    assert result["expense"].tolist() == [0.0]


@pytest.mark.parametrize("frame", [pd.DataFrame(), pd.DataFrame(columns=CANONICAL_COLUMNS)])
def test_empty_aggregate_frames_are_stable(frame):
    categories = category_spend_totals(frame)
    trends = monthly_income_vs_expense(frame)

    assert categories.empty
    assert list(categories.columns) == list(CATEGORY_COLUMNS)
    assert str(categories["category"].dtype) == "object"
    assert str(categories["total_spent"].dtype) == "float64"

    assert trends.empty
    assert list(trends.columns) == list(TREND_COLUMNS)
    assert str(trends["month"].dtype) == "datetime64[ns]"
    assert str(trends["income"].dtype) == "float64"
    assert str(trends["expense"].dtype) == "float64"


def test_build_analytics_uses_full_history_subscriptions_for_filtered_view():
    frame = load_sample_statement()
    september = frame[pd.to_datetime(frame["date"]).dt.to_period("M") == pd.Period("2026-09")]

    result = build_analytics(frame, transactions=september)

    assert set(result) == {"kpis", "category_spend", "monthly_trends", "subscriptions"}
    assert result["kpis"]["total_spent"] == 5355.82
    assert result["kpis"]["monthly_subscription_burn"] == 1592.82
    assert result["subscriptions"]["merchant"].tolist() == ["Jio Fiber", "Netflix", "Spotify"]
    assert result["category_spend"]["total_spent"].sum() == 5355.82


def test_analytics_functions_do_not_modify_inputs():
    frame = load_sample_statement()
    subscriptions = detect_subscriptions(frame)
    before_frame = frame.copy(deep=True)
    before_subscriptions = subscriptions.copy(deep=True)

    calculate_kpis(frame, subscriptions)
    category_spend_totals(frame)
    monthly_income_vs_expense(frame)
    build_analytics(frame, transactions=frame)

    pd.testing.assert_frame_equal(frame, before_frame)
    pd.testing.assert_frame_equal(subscriptions, before_subscriptions)
