import io
from datetime import datetime

import pandas as pd
import pytest
from pdfminer.pdfdocument import PDFPasswordIncorrect

from upi_pulse import parsers
from upi_pulse.parsers import (
    CANONICAL_COLUMNS,
    PDFPasswordError,
    StatementParseError,
    load_sample_statement,
    parse_statement,
)

BASIC_CSV = """Txn Date,Narration,Withdrawal Amt,Deposit Amt,Closing Balance
01/09/2026,NEFT/CR/SALARY/ACME TECH INDIA PVT LTD,,"85,000.00","1,10,000.00"
05/09/2026,UPI/DR/424510982311/SPOTIFY INDIA/HDFC/spotify@okaxis/AutoPay,119.00,,"1,09,881.00"
"""


def named_buffer(content: bytes, name: str) -> io.BytesIO:
    buffer = io.BytesIO(content)
    buffer.name = name
    return buffer


def parse_csv(text: str) -> pd.DataFrame:
    return parse_statement(named_buffer(text.encode(), "statement.csv"))


class FakePage:
    def __init__(self, tables):
        self.tables = tables

    def extract_tables(self):
        return self.tables


class FakePDF:
    def __init__(self, pages):
        self.pages = pages

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


def test_csv_has_canonical_schema_and_values():
    frame = parse_csv(BASIC_CSV)

    assert list(frame.columns) == CANONICAL_COLUMNS
    assert str(frame["date"].dtype) == "datetime64[ns]"
    assert all(frame[col].dtype == float for col in ["withdrawal", "deposit", "balance"])
    assert frame.loc[0, "deposit"] == 85000.0
    assert frame.loc[0, "withdrawal"] == 0.0
    assert frame.loc[1, "balance"] == 109881.0


def test_dates_are_read_day_first():
    assert parse_csv(BASIC_CSV).loc[1, "date"] == pd.Timestamp("2026-09-05")


@pytest.mark.parametrize(
    "header",
    [
        "Date,Narration,Withdrawal Amt.,Deposit Amt.,Closing Balance",  # HDFC
        "Txn Date,Description,Debit,Credit,Balance",  # SBI
        "Transaction Date,Transaction Remarks,Withdrawal Amount (INR ),"
        "Deposit Amount (INR ),Balance (INR )",  # ICICI
        "Tran Date,PARTICULARS,DR,CR,BAL",  # Axis
        "Transaction Date,Description,Debit,Credit,Balance",  # Kotak
    ],
)
def test_bank_header_variants(header):
    frame = parse_csv(f"{header}\n05-09-2026,UPI-SWIGGY,250.00,,1000.00\n")

    assert frame.iloc[0].tolist() == [pd.Timestamp("2026-09-05"), "UPI-SWIGGY", 250.0, 0.0, 1000.0]


def test_transaction_date_is_preferred_over_value_date():
    frame = parse_csv(
        "Value Date,Transaction Date,Description,Debit,Credit,Balance\n"
        "06/09/2026,05/09/2026,UPI-SWIGGY,250,,1000\n"
    )

    assert frame.loc[0, "date"] == pd.Timestamp("2026-09-05")


def test_single_amount_column_with_direction():
    frame = parse_csv(
        "Date,Description,Amount,Dr / Cr,Balance\n"
        "05/09/2026,UPI-SWIGGY,250.00,DR,750.00\n"
        "06/09/2026,REFUND,100.00,CR,850.00\n"
    )

    assert frame["withdrawal"].tolist() == [250.0, 0.0]
    assert frame["deposit"].tolist() == [0.0, 100.0]


def test_unknown_direction_is_rejected():
    with pytest.raises(StatementParseError, match="Dr/Cr"):
        parse_csv("Date,Description,Amount,Dr/Cr\n05/09/2026,X,250,??\n")


def test_preamble_and_footer_rows_are_dropped():
    frame = parse_csv(
        "Account Statement\nName,Test User\n\n"
        + BASIC_CSV
        + ",Closing summary,,,\n********,,,,\nTotal,,119.00,85000.00,\n"
    )

    assert len(frame) == 2


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("1,250.00", 1250.0),
        ("₹ 1,25,000.50", 125000.5),
        ("Rs. 450", 450.0),
        ("900.00 Dr", -900.0),
        ("900.00 Cr.", 900.0),
        ("", 0.0),
        ("-", 0.0),
        (None, 0.0),
        (float("nan"), 0.0),
    ],
)
def test_parse_amount(raw, expected):
    assert parsers._parse_amount(raw) == expected


def test_corrupt_amount_raises_instead_of_becoming_zero():
    with pytest.raises(StatementParseError, match="Unrecognised amount"):
        parse_csv("Date,Narration,Debit,Credit\n05/09/2026,X,12O.00,\n")


def test_path_input(tmp_path):
    path = tmp_path / "statement.CSV"
    path.write_text(BASIC_CSV, encoding="utf-8")

    assert len(parse_statement(path)) == 2


def test_file_object_can_be_parsed_twice():
    buffer = named_buffer(BASIC_CSV.encode(), "statement.csv")

    pd.testing.assert_frame_equal(parse_statement(buffer), parse_statement(buffer))


def test_xlsx_with_native_dates_and_preamble():
    rows = [
        ["Account Statement", None, None, None, None],
        ["Txn Date", "Narration", "Withdrawal Amt", "Deposit Amt", "Closing Balance"],
        [datetime(2026, 9, 5), "UPI-SWIGGY", 250.0, None, 750.0],
        ["06/09/2026", "REFUND", None, "1,100.00", "1,850.00"],
    ]
    buffer = io.BytesIO()
    pd.DataFrame(rows).to_excel(buffer, header=False, index=False, engine="openpyxl")

    frame = parse_statement(named_buffer(buffer.getvalue(), "statement.xlsx"))

    assert frame["date"].tolist() == [pd.Timestamp("2026-09-05"), pd.Timestamp("2026-09-06")]
    assert frame["deposit"].tolist() == [0.0, 1100.0]


def test_pdf_multiple_pages_and_wrapped_cells(monkeypatch):
    header = ["Txn\nDate", "Narration", "Withdrawal\nAmt", "Deposit\nAmt", "Closing\nBalance"]
    first = ["05/09/2026", "UPI/DR/1/ZOMATO/ICICI/zomato@\nokicici/Lunch\nOrder", "250", "", "750"]
    second = ["06/09/2026", "REFUND", "", "100", "850"]
    pages = [FakePage([[header, first]]), FakePage([[header, second]])]
    seen = {}

    def fake_open(stream, password):
        seen["password"] = password
        return FakePDF(pages)

    monkeypatch.setattr(parsers.pdfplumber, "open", fake_open)

    frame = parse_statement(named_buffer(b"%PDF", "statement.pdf"), pdf_password="secret")

    assert seen["password"] == "secret"
    assert len(frame) == 2
    assert frame.loc[0, "narration"] == "UPI/DR/1/ZOMATO/ICICI/zomato@okicici/Lunch Order"


@pytest.mark.parametrize(
    ("password", "message"), [(None, "needs a password"), ("wrong", "Incorrect")]
)
def test_pdf_password_errors(monkeypatch, password, message):
    def fake_open(stream, password):
        raise RuntimeError(PDFPasswordIncorrect())

    monkeypatch.setattr(parsers.pdfplumber, "open", fake_open)

    with pytest.raises(PDFPasswordError, match=message):
        parse_statement(named_buffer(b"%PDF", "statement.pdf"), pdf_password=password)


def test_pdf_without_tables(monkeypatch):
    monkeypatch.setattr(parsers.pdfplumber, "open", lambda *a, **k: FakePDF([FakePage([])]))

    with pytest.raises(StatementParseError, match="No tables"):
        parse_statement(named_buffer(b"%PDF", "statement.pdf"))


@pytest.mark.parametrize("name", ["statement.pdf", "statement.xlsx"])
def test_corrupt_binary_file(name):
    with pytest.raises(StatementParseError, match="Could not read"):
        parse_statement(named_buffer(b"not a real file", name))


@pytest.mark.parametrize(
    ("content", "name", "message"),
    [
        (b"x", "statement.txt", "Unsupported file type"),
        (b"a,b,c\n1,2,3\n", "statement.csv", "Could not find"),
        (b"Date,Narration,Debit,Credit\n", "statement.csv", "No transactions"),
    ],
)
def test_invalid_inputs(content, name, message):
    with pytest.raises(StatementParseError, match=message):
        parse_statement(named_buffer(content, name))


def test_file_object_without_name():
    with pytest.raises(StatementParseError, match="no name"):
        parse_statement(io.BytesIO(b""))


def test_load_sample_statement():
    frame = load_sample_statement()

    assert list(frame.columns) == CANONICAL_COLUMNS
    assert not frame.empty
