import pandas as pd
import pytest

from upi_pulse.parsers import load_sample_statement
from upi_pulse.upi_extractor import UpiDetails, extract_upi_details

ZOMATO = "UPI/DR/424611293844/ZOMATO/ICICI/zomato@okicici/Lunch Order"
NETFLIX = "UPI/DR/424507919317/NETFLIX COM/AXIS/netflix@okaxis/SI-Debit"


def test_extracts_all_fields_from_slash_separated_upi():
    assert extract_upi_details(ZOMATO) == {
        "payment_mode": "UPI",
        "merchant": "Zomato",
        "upi_vpa": "zomato@okicici",
        "is_autopay_tag": False,
    }


def test_result_has_exactly_the_documented_keys():
    assert set(extract_upi_details(ZOMATO)) == set(UpiDetails.__annotations__)


@pytest.mark.parametrize(
    ("narration", "expected"),
    [
        (ZOMATO, "UPI"),
        ("UPI-SWIGGY-12345-PAYTM", "UPI"),
        ("upi/dr/123/zomato/icici", "UPI"),
        ("NEFT/CR/SALARY/ACME TECH INDIA PVT LTD", "NEFT/IMPS"),
        ("IMPS/DR/1234/RAHUL/ICICI", "NEFT/IMPS"),
        ("RTGS/CR/INTEREST/SBI", "NEFT/IMPS"),
        ("POS/DR/STARBUCKS/HDFC", "Card"),
        ("DEBIT CARD 1234 SWIGGY", "Card"),
        ("ECOM/98765/AMAZON", "Card"),
        ("NACH/DR/123/NETFLIX", "Auto-Debit/SI"),
        ("MANDATE/DEBIT/456/JIO", "Auto-Debit/SI"),
        ("ECS/DR/789/TATA POWER", "Auto-Debit/SI"),
        ("SI-Debit/654/SPOTIFY", "Auto-Debit/SI"),
        ("REFUND/CASHBACK", "Other"),
        ("", "Other"),
        (None, "Other"),
    ],
)
def test_payment_mode(narration, expected):
    assert extract_upi_details(narration)["payment_mode"] == expected


def test_upi_autopay_keeps_upi_mode_but_sets_flag():
    details = extract_upi_details(NETFLIX)

    assert details["payment_mode"] == "UPI"
    assert details["is_autopay_tag"] is True


@pytest.mark.parametrize(
    "narration",
    [
        "AutoPay",
        "UPI/DR/123/SPOTIFY/HDFC/spotify@okaxis/AutoPay",
        "SI-Debit",
        "si debit",
        "NACH/DR/123/NETFLIX",
        "MANDATE/456/JIO",
        "ECS/DR/789/TATA POWER",
        "auto pay",
    ],
)
def test_autopay_tags_are_detected(narration):
    assert extract_upi_details(narration)["is_autopay_tag"] is True


@pytest.mark.parametrize(
    "narration",
    [
        ZOMATO,
        "NEFT/CR/SALARY/ACME TECH INDIA PVT LTD",
        "UPI/DR/123/RAHUL/SBI/rahul@oksbi/SI",
        "REFUND/CASHBACK",
        "",
    ],
)
def test_non_autopay_narrations_are_not_flagged(narration):
    assert extract_upi_details(narration)["is_autopay_tag"] is False


@pytest.mark.parametrize(
    ("narration", "expected"),
    [
        (ZOMATO, "zomato@okicici"),
        (NETFLIX, "netflix@okaxis"),
        ("UPI/DR/1/SPOTIFY/HDFC/spotify@okaxis/AutoPay", "spotify@okaxis"),
        ("UPI/DR/2/AMAZON PAY/ICICI/amazon@apl/Shopping", "amazon@apl"),
        ("UPI/DR/3/PAYTM/ybl/paytm@ybl/Top Up", "paytm@ybl"),
        ("UPI/DR/4/RAHUL/SBI/rahul.sharma@oksbi/Dinner Split", "rahul.sharma@oksbi"),
        ("user@okaxis.", "user@okaxis"),
        ("ZOMATO@OKICICI", "zomato@okicici"),
        ("UPI-SWIGGY-12345-PAYTM", None),
        ("NEFT/CR/SALARY/ACME TECH", None),
        ("", None),
        (None, None),
    ],
)
def test_upi_vpa(narration, expected):
    assert extract_upi_details(narration)["upi_vpa"] == expected


@pytest.mark.parametrize(
    ("narration", "expected"),
    [
        (ZOMATO, "Zomato"),
        ("UPI-SWIGGY-12345-PAYTM", "Swiggy"),
        (NETFLIX, "Netflix"),
        ("UPI/DR/424515838634/SPOTIFY INDIA/HDFC/spotify@okaxis/AutoPay", "Spotify"),
        ("UPI/DR/424523757951/JIO FIBER/ICICI/jiofiber@icici/Broadband Bill", "Jio Fiber"),
        ("UPI/DR/424618789755/AMAZON PAY/ICICI/amazon@apl/Shopping", "Amazon Pay"),
        ("UPI/DR/424563354536/RAHUL SHARMA/SBI/rahul.sharma@oksbi/Dinner Split", "Rahul Sharma"),
        ("NEFT/CR/SALARY/ACME TECH INDIA PVT LTD", "Salary"),
        ("REFUND/CASHBACK", "Refund"),
        ("Coffee", "Coffee"),
        ("UPI|DR|123|ZOMATO|ICICI", "Zomato"),
        ("UPI~SWIGGY~12345~PAYTM", "Swiggy"),
        ("UPI/DR/123/PAYTM/HDFC/paytm@hdfcbank", "Paytm"),
        ("SI-Debit/654/SPOTIFY", "Spotify"),
        ("", "Unknown"),
        (None, "Unknown"),
        ("nan", "Unknown"),
    ],
)
def test_merchant(narration, expected):
    assert extract_upi_details(narration)["merchant"] == expected


@pytest.mark.parametrize(
    ("narration", "expected"),
    [
        ("UPI/DR/1/NETFLIX COM/HDFC", "Netflix"),
        ("upi/dr/1/spotify india/hdfc", "Spotify"),
        ("UPI/DR/1/Uber India/HDFC/Trip", "Uber"),
        ("UPI/DR/1/Payment/netflix.com@okaxis", "Netflix"),
    ],
)
def test_merchant_aliases_are_applied_to_the_whole_cleaned_name(narration, expected):
    assert extract_upi_details(narration)["merchant"] == expected


@pytest.mark.parametrize("narration", ["Netflix Com Store", "Spotify India Store", "Air India"])
def test_merchant_aliases_do_not_strip_generic_words(narration):
    assert extract_upi_details(narration)["merchant"] == narration


@pytest.mark.parametrize("narration", [ZOMATO, "UPI-SWIGGY-12345-PAYTM"])
def test_merchant_excludes_reference_numbers_and_bank_codes(narration):
    merchant = extract_upi_details(narration)["merchant"]

    assert not any(char.isdigit() for char in merchant)
    assert merchant.upper() not in {"UPI", "ICICI", "HDFC", "PAYTM", "DR", "CR"}


def test_sample_statement_rows_are_all_enriched():
    frame = load_sample_statement()
    details = pd.DataFrame([extract_upi_details(text) for text in frame["narration"]])

    assert len(details) == len(frame)
    assert "Unknown" not in set(details["merchant"])
    assert set(details["payment_mode"]) <= {"UPI", "NEFT/IMPS", "Card", "Auto-Debit/SI", "Other"}
    assert details.loc[1, "merchant"] == "Netflix"
    assert bool(details.loc[1, "is_autopay_tag"]) is True
    assert details.loc[0, "payment_mode"] == "NEFT/IMPS"


class TestReportedExtractorBugs:
    def test_vpa_stops_at_neighbouring_hyphen_fields(self):
        details = extract_upi_details(
            "UPI-ZOMATO LTD-zomato@hdfcbank-HDFC0000001-424512345678-Payment"
        )

        assert details["upi_vpa"] == "zomato@hdfcbank"
        assert details["merchant"] == "Zomato"

    def test_vpa_stops_at_neighbouring_hyphen_fields_variant(self):
        details = extract_upi_details("UPI-UBER EATS-uber@okuber-UBERBANK-8877665544-Transaction")

        assert details["upi_vpa"] == "uber@okuber"
        assert details["merchant"] == "Uber Eats"

    def test_generic_payment_token_falls_back_to_vpa_name(self):
        details = extract_upi_details("UPI/424512345678/Payment/swiggy@ybl/Yes Bank")

        assert details["upi_vpa"] == "swiggy@ybl"
        assert details["merchant"] == "Swiggy"

    def test_generic_transaction_token_falls_back_to_vpa_name(self):
        details = extract_upi_details("UPI/DR/998877/Transaction/meera.iyer@ybl/Receipt")

        assert details["upi_vpa"] == "meera.iyer@ybl"
        assert details["merchant"] == "Meera Iyer"

    def test_pos_narration_ignores_card_number_and_city(self):
        details = extract_upi_details("POS 416021XXXXXX1234 DMART MUMBAI")

        assert details["payment_mode"] == "Card"
        assert details["merchant"] == "Dmart"

    def test_pos_narration_keeps_multi_word_merchant_before_city(self):
        details = extract_upi_details("POS 524367XXXXXX9876 RELIANCE DIGITAL PUNE")

        assert details["payment_mode"] == "Card"
        assert details["merchant"] == "Reliance Digital"

    def test_pos_narration_keeps_other_multi_word_merchant_before_city(self):
        details = extract_upi_details("POS 998877XXXXXX1122 STARBUCKS COFFEE BENGALURU")

        assert details["payment_mode"] == "Card"
        assert details["merchant"] == "Starbucks Coffee"

    def test_ecom_narration_ignores_card_number_and_city(self):
        details = extract_upi_details("ECOM 422222XXXXXX2222 NYKAA CHENNAI")

        assert details["payment_mode"] == "Card"
        assert details["merchant"] == "Nykaa"

    def test_atm_withdrawal_is_other_with_fixed_merchant(self):
        details = extract_upi_details("ATM WDL 000123 ANDHERI")

        assert details["payment_mode"] == "Other"
        assert details["merchant"] == "ATM Withdrawal"

    def test_cash_withdrawal_variant_is_other_with_fixed_merchant(self):
        details = extract_upi_details("CASH WITHDRAWAL 000987 KOLKATA ATM")

        assert details["payment_mode"] == "Other"
        assert details["merchant"] == "ATM Withdrawal"

    @pytest.mark.parametrize(
        ("narration", "expected"),
        [
            ("UPI/DR/1/ZOMATO LTD/HDFC", "Zomato"),
            ("UPI/DR/2/ACME TECH INDIA PVT LTD/HDFC", "Acme Tech India"),
        ],
    )
    def test_legal_suffixes_are_removed_only_at_the_end(self, narration, expected):
        assert extract_upi_details(narration)["merchant"] == expected

    def test_leading_legal_word_is_not_a_suffix(self):
        assert extract_upi_details("UPI/DR/3/LTD ZOMATO/HDFC")["merchant"] == "Ltd Zomato"

    @pytest.mark.parametrize(
        "narration",
        ["UPI/DR/4/RELIANCE SPECS MART/HDFC", "SPECS STORE", "MANDATEX TRADERS", "AUTOPAYMENT"],
    )
    def test_autopay_words_inside_other_words_are_ignored(self, narration):
        assert extract_upi_details(narration)["is_autopay_tag"] is False

    def test_salary_merchant_is_still_preserved(self):
        merchant = extract_upi_details("NEFT/CR/SALARY/ACME TECH INDIA PVT LTD")["merchant"]

        assert merchant == "Salary"
