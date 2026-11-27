import pandas as pd
import pytest

from upi_pulse.categorizer import BILLS_UTILITIES, ENTERTAINMENT_SUBSCRIPTIONS, FOOD_DINING
from upi_pulse.parsers import CANONICAL_COLUMNS, load_sample_statement
from upi_pulse.subscription_detector import OUTPUT_COLUMNS, detect_subscriptions

JIO = "UPI/DR/1/JIO FIBER/ICICI/jiofiber@icici/Broadband Bill"
NETFLIX = "UPI/DR/1/NETFLIX COM/AXIS/netflix@okaxis/SI-Debit"
FITNESS = "UPI/DR/1/FITNESS PLUS/HDFC/fitness@okaxis/AutoPay"
FITNESS_PLAIN = "UPI/DR/1/FITNESS PLUS/HDFC/fitness@okaxis"
GYM = "UPI/DR/1/GYM MEM/HDFC/gymmem@ybl"
ATM = "ATM WDL 000123 ANDHERI"


def make_frame(rows: list[tuple[object, str, float]]) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "date": pd.Timestamp(date),
                "narration": narration,
                "withdrawal": float(amount),
                "deposit": 0.0,
                "balance": 0.0,
            }
            for date, narration, amount in rows
        ],
        columns=CANONICAL_COLUMNS,
    )


def test_sample_statement_subscriptions_are_exact():
    result = detect_subscriptions(load_sample_statement())

    assert list(result.columns) == list(OUTPUT_COLUMNS)
    assert sorted(result["merchant"]) == ["Jio Fiber", "Netflix Com", "Spotify India"]
    by_name = result.set_index("merchant")
    assert by_name.loc["Netflix Com"].to_dict() == {
        "category": ENTERTAINMENT_SUBSCRIPTIONS,
        "avg_amount": 649.0,
        "frequency": "Monthly",
        "last_paid": pd.Timestamp("2026-10-03"),
        "next_expected_date": pd.Timestamp("2026-11-03"),
        "annualized_cost": 7788.0,
    }
    assert by_name.loc["Spotify India"].to_dict() == {
        "category": ENTERTAINMENT_SUBSCRIPTIONS,
        "avg_amount": 119.0,
        "frequency": "Monthly",
        "last_paid": pd.Timestamp("2026-10-05"),
        "next_expected_date": pd.Timestamp("2026-11-05"),
        "annualized_cost": 1428.0,
    }
    assert by_name.loc["Jio Fiber"].to_dict() == {
        "category": BILLS_UTILITIES,
        "avg_amount": 824.82,
        "frequency": "Monthly",
        "last_paid": pd.Timestamp("2026-10-07"),
        "next_expected_date": pd.Timestamp("2026-11-07"),
        "annualized_cost": 9897.84,
    }


def test_everyday_categories_from_sample_are_not_reported():
    result = detect_subscriptions(load_sample_statement())

    assert not {"Zomato", "Swiggy", "Uber India", "Amazon Pay", "Rahul Sharma"} & set(
        result["merchant"]
    )


def test_deposits_are_ignored():
    frame = make_frame(
        [
            ("2026-01-01", "NEFT/CR/SALARY/ACME", 0.0),
            ("2026-02-01", "NEFT/CR/SALARY/ACME", 0.0),
        ]
    )
    frame["deposit"] = [65000.0, 65000.0]

    assert detect_subscriptions(frame).empty


@pytest.mark.parametrize(
    "dates",
    [("2026-01-01",), ("2026-01-01", "2026-01-01")],
)
def test_needs_debits_on_two_different_dates(dates):
    frame = make_frame([(date, JIO, 100.0) for date in dates])

    assert detect_subscriptions(frame).empty


@pytest.mark.parametrize("days", [7, 20, 24, 36, 40, 100, 400])
def test_unusual_gaps_are_not_reported(days):
    start = pd.Timestamp("2026-01-01")
    frame = make_frame([(start, JIO, 100.0), (start + pd.Timedelta(days=days), JIO, 100.0)])

    assert detect_subscriptions(frame).empty


@pytest.mark.parametrize(("days", "expected"), [(25, True), (35, True), (24, False), (36, False)])
def test_monthly_gap_boundaries_are_inclusive(days, expected):
    start = pd.Timestamp("2026-01-01")
    frame = make_frame([(start, JIO, 100.0), (start + pd.Timedelta(days=days), JIO, 100.0)])

    assert (not detect_subscriptions(frame).empty) is expected


@pytest.mark.parametrize(
    ("days", "expected"), [(355, True), (375, True), (354, False), (376, False)]
)
def test_annual_gap_boundaries_are_inclusive(days, expected):
    start = pd.Timestamp("2026-01-01")
    frame = make_frame([(start, NETFLIX, 100.0), (start + pd.Timedelta(days=days), NETFLIX, 100.0)])

    assert (not detect_subscriptions(frame).empty) is expected


def test_annual_frequency_and_leap_day_next_date():
    frame = make_frame([("2023-02-28", NETFLIX, 649.0), ("2024-02-29", NETFLIX, 649.0)])

    row = detect_subscriptions(frame).iloc[0]
    assert row["frequency"] == "Annual"
    assert row["last_paid"] == pd.Timestamp("2024-02-29")
    assert row["next_expected_date"] == pd.Timestamp("2025-02-28")
    assert row["annualized_cost"] == 649.0


def test_month_end_next_date_clamps_to_february():
    frame = make_frame([("2023-12-31", JIO, 100.0), ("2024-01-31", JIO, 100.0)])

    row = detect_subscriptions(frame).iloc[0]
    assert row["frequency"] == "Monthly"
    assert row["last_paid"] == pd.Timestamp("2024-01-31")
    assert row["next_expected_date"] == pd.Timestamp("2024-02-29")


def test_tagged_merchant_outside_bill_categories_uses_tagged_debits_only():
    frame = make_frame(
        [
            ("2026-01-01", FITNESS, 1000.0),
            ("2026-01-15", FITNESS_PLAIN, 500.0),
            ("2026-01-31", FITNESS, 1000.0),
        ]
    )

    row = detect_subscriptions(frame).iloc[0]
    assert row["merchant"] == "Fitness Plus"
    assert row["category"] == "Other"
    assert row["frequency"] == "Monthly"
    assert row["avg_amount"] == 1000.0
    assert row["last_paid"] == pd.Timestamp("2026-01-31")
    assert row["next_expected_date"] == pd.Timestamp("2026-02-28")
    assert row["annualized_cost"] == 12000.0


def test_tagged_recurring_payment_qualifies_in_any_category():
    frame = make_frame(
        [
            ("2026-03-01", "UPI/DR/1/ZOMATO/HDFC/zomato@okicici/AutoPay", 300.0),
            ("2026-03-31", "UPI/DR/1/ZOMATO/HDFC/zomato@okicici/AutoPay", 300.0),
        ]
    )

    row = detect_subscriptions(frame).iloc[0]
    assert row["category"] == FOOD_DINING
    assert row["frequency"] == "Monthly"
    assert row["avg_amount"] == 300.0


def test_custom_rule_changes_eligibility():
    frame = make_frame([("2026-01-01", GYM, 500.0), ("2026-02-01", GYM, 500.0)])

    assert detect_subscriptions(frame).empty
    result = detect_subscriptions(frame, custom_rules={"gym mem": BILLS_UTILITIES})
    assert len(result) == 1
    assert result.loc[0, "category"] == BILLS_UTILITIES
    assert result.loc[0, "avg_amount"] == 500.0


def test_bill_category_uses_all_debits_not_only_tagged_ones():
    frame = make_frame(
        [
            ("2026-01-01", JIO, 100.0),
            ("2026-02-01", JIO, 100.0),
            ("2026-03-01", JIO, 400.0),
        ]
    )

    row = detect_subscriptions(frame).iloc[0]
    assert row["avg_amount"] == 200.0
    assert row["annualized_cost"] == 2400.0


def test_merchant_grouping_is_case_insensitive():
    frame = make_frame([("2026-01-01", "NETFLIX COM", 100.0), ("2026-02-01", "netflix com", 200.0)])

    result = detect_subscriptions(frame)
    assert len(result) == 1
    assert result.loc[0, "merchant"] == "Netflix Com"
    assert result.loc[0, "avg_amount"] == 150.0


@pytest.mark.parametrize("narration", [ATM, "UPI/DR/1/Payment/HDFC"])
def test_generic_non_merchants_are_excluded(narration):
    frame = make_frame([("2026-01-01", narration, 100.0), ("2026-02-01", narration, 100.0)])

    assert detect_subscriptions(frame).empty


def test_result_columns_and_dtypes():
    result = detect_subscriptions(load_sample_statement())

    assert list(result.columns) == list(OUTPUT_COLUMNS)
    assert all(
        pd.api.types.is_string_dtype(result[name]) for name in ("merchant", "category", "frequency")
    )
    assert str(result["avg_amount"].dtype) == "float64"
    assert str(result["annualized_cost"].dtype) == "float64"
    assert str(result["last_paid"].dtype) == "datetime64[ns]"
    assert str(result["next_expected_date"].dtype) == "datetime64[ns]"


@pytest.mark.parametrize("frame", [pd.DataFrame(), pd.DataFrame(columns=CANONICAL_COLUMNS)])
def test_empty_frame_has_correct_columns_and_dtypes(frame):
    result = detect_subscriptions(frame)

    assert result.empty
    assert list(result.columns) == list(OUTPUT_COLUMNS)
    assert str(result["avg_amount"].dtype) == "float64"
    assert str(result["annualized_cost"].dtype) == "float64"
    assert str(result["last_paid"].dtype) == "datetime64[ns]"
    assert str(result["next_expected_date"].dtype) == "datetime64[ns]"


def test_input_frame_is_not_modified():
    frame = load_sample_statement()
    before = frame.copy(deep=True)

    detect_subscriptions(frame)

    pd.testing.assert_frame_equal(frame, before)


def test_invalid_custom_rule_is_rejected():
    with pytest.raises(ValueError, match="Unknown category"):
        detect_subscriptions(load_sample_statement(), custom_rules={"Netflix Com": "Nope"})
