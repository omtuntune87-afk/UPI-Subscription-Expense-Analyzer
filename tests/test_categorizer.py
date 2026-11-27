import pandas as pd
import pytest

from upi_pulse.categorizer import CATEGORIES, categorize_dataframe, categorize_transaction
from upi_pulse.parsers import CANONICAL_COLUMNS, load_sample_statement

FOOD = "Food & Dining"
COMMUTE = "Commute & Travel"
BILLS = "Bills & Utilities"
ENTERTAINMENT = "Entertainment & Subscriptions"
SHOPPING = "Shopping & Retail"
P2P = "Transfers & P2P"
INCOME = "Income & Refunds"
OTHER = "Other"

EXTRACTOR_COLUMNS = ["payment_mode", "merchant", "upi_vpa", "is_autopay_tag"]
NEW_COLUMNS = [*EXTRACTOR_COLUMNS, "category"]

RAHUL = "UPI/DR/424563354536/RAHUL SHARMA/SBI/rahul.sharma@oksbi/Dinner Split"

# One expected category per row of data/sample_statement.csv, in file order.
SAMPLE_CATEGORIES = (
    INCOME,
    ENTERTAINMENT,
    ENTERTAINMENT,
    BILLS,
    FOOD,
    FOOD,
    COMMUTE,
    SHOPPING,
    P2P,
    INCOME,
    ENTERTAINMENT,
    ENTERTAINMENT,
    BILLS,
    FOOD,
    FOOD,
    COMMUTE,
    SHOPPING,
    P2P,
    INCOME,
    ENTERTAINMENT,
    ENTERTAINMENT,
    BILLS,
    FOOD,
    FOOD,
    COMMUTE,
    SHOPPING,
    P2P,
)


@pytest.fixture(scope="module")
def categorized_sample() -> pd.DataFrame:
    return categorize_dataframe(load_sample_statement())


def test_all_categories_are_declared():
    assert CATEGORIES == frozenset(
        {FOOD, COMMUTE, BILLS, ENTERTAINMENT, SHOPPING, P2P, INCOME, OTHER}
    )


@pytest.mark.parametrize(
    ("narration", "expected"),
    [
        ("Zomato", FOOD),
        ("Swiggy", FOOD),
        ("Zepto", FOOD),
        ("Blinkit", FOOD),
        ("Instamart", FOOD),
        ("Cafe Coffee Day", FOOD),
        ("Chai Point", FOOD),
        ("Restaurant One", FOOD),
        ("Dominos", FOOD),
        ("McDonalds", FOOD),
        ("Uber India", COMMUTE),
        ("Ola Cabs", COMMUTE),
        ("Rapido", COMMUTE),
        ("IRCTC", COMMUTE),
        ("Metro Card", COMMUTE),
        ("MMMOPL", COMMUTE),
        ("HPCL", COMMUTE),
        ("IOCL", COMMUTE),
        ("BPCL", COMMUTE),
        ("Shell", COMMUTE),
        ("RedBus", COMMUTE),
        ("IndiGo", COMMUTE),
        ("Jio Fiber", BILLS),
        ("Airtel", BILLS),
        ("Vi", BILLS),
        ("BSNL", BILLS),
        ("BESCOM", BILLS),
        ("MSEDCL", BILLS),
        ("Tata Power", BILLS),
        ("Adani Electricity", BILLS),
        ("ACT Fibernet", BILLS),
        ("Gas", BILLS),
        ("Spotify", ENTERTAINMENT),
        ("Netflix", ENTERTAINMENT),
        ("YouTube", ENTERTAINMENT),
        ("Prime Video", ENTERTAINMENT),
        ("Hotstar", ENTERTAINMENT),
        ("BookMyShow", ENTERTAINMENT),
        ("Steam", ENTERTAINMENT),
        ("Apple", ENTERTAINMENT),
        ("Amazon", SHOPPING),
        ("Flipkart", SHOPPING),
        ("Myntra", SHOPPING),
        ("Ajio", SHOPPING),
        ("DMart", SHOPPING),
        ("Reliance", SHOPPING),
        ("Zudio", SHOPPING),
        ("Nykaa", SHOPPING),
        ("Decathlon", SHOPPING),
    ],
)
def test_keyword_categories(narration, expected):
    assert categorize_transaction(narration, withdrawal=100.0) == expected


@pytest.mark.parametrize(
    "narration",
    [
        "Vivo Store",  # "Vi" inside "Vivo"
        "Olave Traders",  # "Ola" inside "Olave"
        "Gasoline Depot",  # "Gas" inside "Gasoline"
        "Shellac Paints",  # "Shell" inside "Shellac"
    ],
)
def test_short_keywords_need_word_boundaries(narration):
    assert categorize_transaction(narration, withdrawal=100.0) == OTHER


@pytest.mark.parametrize(
    ("narration", "expected"),
    [
        ("Reliance Jio", BILLS),
        ("Prime Video", ENTERTAINMENT),
        ("Amazon Pay", SHOPPING),
    ],
)
def test_longest_phrase_wins(narration, expected):
    assert categorize_transaction(narration, withdrawal=100.0) == expected


def test_unmatched_upi_to_person_is_p2p():
    assert categorize_transaction(RAHUL, withdrawal=650.0) == P2P


def test_p2p_does_not_need_amounts_to_be_supplied():
    assert categorize_transaction(RAHUL) == P2P


@pytest.mark.parametrize(
    "narration",
    [
        "UPI/DR/1/MEERA IYER/SBI/meera.iyer@ybl/Dinner Split",
        "UPI/DR/2/RAHUL/SBI/rahul.sharma@oksbi",
    ],
)
def test_other_personal_upi_transfers(narration):
    assert categorize_transaction(narration, withdrawal=100.0) == P2P


@pytest.mark.parametrize(
    "narration",
    [
        "UPI/DR/1/SPECS STORE/HDFC/specs.store@ybl",  # business word
        "NEFT/DR/1/RAHUL SHARMA/SBI/rahul.sharma@oksbi",  # wrong rail
        "UPI/DR/1/RAHUL SHARMA/SBI/rahul123@oksbi",  # numeric handle
        "UPI/DR/1/RAHUL SHARMA/SBI/rahul.sharma@oksbi/AutoPay",  # recurring
        "UPI/DR/1/RAHUL/HDFC",  # no VPA
    ],
)
def test_p2p_heuristic_is_conservative(narration):
    assert categorize_transaction(narration, withdrawal=100.0) == OTHER


@pytest.mark.parametrize(
    "narration",
    ["ATM WDL 000123 ANDHERI", "SHREE TRADERS", "", None],
)
def test_unmatched_payments_are_other(narration):
    assert categorize_transaction(narration, withdrawal=100.0) == OTHER


def test_every_deposit_is_income():
    assert (
        categorize_transaction("NEFT/CR/SALARY/ACME TECH INDIA PVT LTD", deposit=65000.0) == INCOME
    )
    assert categorize_transaction("UPI/CR/1/ZOMATO/HDFC/zomato@okicici", deposit=100.0) == INCOME
    assert categorize_transaction("REFUND", deposit=50.0) == INCOME


@pytest.mark.parametrize(
    "narration",
    [
        "UPI/DR/1/REFUND CASHBACK/HDFC/Cashback",
        "NEFT/DR/1/INTEREST/ACME",
        "UPI/DR/1/INTEREST CREDIT/HDFC",
    ],
)
def test_debits_with_income_words_are_not_income(narration):
    assert categorize_transaction(narration, withdrawal=100.0) == OTHER


def test_custom_rule_overrides_keyword():
    assert (
        categorize_transaction(
            "UPI/DR/1/ZOMATO/HDFC",
            withdrawal=100.0,
            custom_rules={"zOmAtO": BILLS},
        )
        == BILLS
    )


def test_custom_rule_needs_exact_merchant():
    assert (
        categorize_transaction(
            "UPI/DR/1/ZOMATO COM/HDFC",
            withdrawal=100.0,
            custom_rules={"Zomato": BILLS},
        )
        == FOOD
    )


def test_custom_rule_overrides_deposit():
    assert (
        categorize_transaction(
            "NEFT/CR/SALARY/ACME",
            deposit=65000.0,
            custom_rules={"Salary": SHOPPING},
        )
        == SHOPPING
    )


def test_custom_rule_can_make_a_debit_income():
    assert (
        categorize_transaction(
            RAHUL,
            withdrawal=100.0,
            custom_rules={"Rahul Sharma": INCOME},
        )
        == INCOME
    )


def test_custom_rule_rejects_unknown_category():
    with pytest.raises(ValueError, match="Unknown category 'Groceries'"):
        categorize_transaction("Zomato", withdrawal=100.0, custom_rules={"Zomato": "Groceries"})


def test_dataframe_adds_extractor_fields_and_category(categorized_sample):
    frame = load_sample_statement()
    assert len(categorized_sample) == len(frame) == 27
    assert list(categorized_sample.columns) == [*CANONICAL_COLUMNS, *NEW_COLUMNS]
    assert categorized_sample.loc[1, "merchant"] == "Netflix Com"
    assert bool(categorized_sample.loc[1, "is_autopay_tag"]) is True
    assert categorized_sample.loc[1, "payment_mode"] == "UPI"


@pytest.mark.parametrize(("index", "expected"), list(enumerate(SAMPLE_CATEGORIES)))
def test_sample_statement_row_categories(categorized_sample, index, expected):
    assert categorized_sample.loc[index, "category"] == expected


def test_dataframe_does_not_modify_input():
    frame = load_sample_statement()
    before = frame.copy(deep=True)

    result = categorize_dataframe(frame)

    pd.testing.assert_frame_equal(frame, before)
    assert "category" not in frame.columns
    assert "category" in result.columns


def test_dataframe_applies_custom_rules():
    result = categorize_dataframe(load_sample_statement(), custom_rules={"Zomato": BILLS})

    assert result.loc[4, "category"] == BILLS
    assert result.loc[5, "category"] == FOOD


def test_empty_dataframe_gets_all_new_columns():
    result = categorize_dataframe(pd.DataFrame())

    assert result.empty
    assert list(result.columns) == NEW_COLUMNS


def test_empty_canonical_dataframe_keeps_original_columns():
    frame = pd.DataFrame(columns=CANONICAL_COLUMNS)

    result = categorize_dataframe(frame)

    assert result.empty
    assert list(result.columns) == [*CANONICAL_COLUMNS, *NEW_COLUMNS]


def test_dataframe_rejects_unknown_category_even_when_empty():
    with pytest.raises(ValueError, match="Unknown category"):
        categorize_dataframe(pd.DataFrame(), custom_rules={"Zomato": "Groceries"})
