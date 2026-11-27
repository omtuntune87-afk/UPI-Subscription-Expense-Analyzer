"""Ingest Indian bank statements (CSV, XLSX, PDF) into one canonical DataFrame.

Every format is first reduced to a plain grid of rows. The grid then goes through
a single pipeline: find the header row, map bank-specific column names, and clean
dates and amounts. Everything runs locally; no data leaves the machine.
"""

import csv
import io
import re
from collections.abc import Sequence
from datetime import date, datetime
from pathlib import Path
from typing import IO, Any

import pandas as pd
import pdfplumber
from pdfminer.pdfdocument import PDFPasswordIncorrect

CANONICAL_COLUMNS: list[str] = ["date", "narration", "withdrawal", "deposit", "balance"]
SAMPLE_STATEMENT_PATH = Path(__file__).resolve().parents[2] / "data" / "sample_statement.csv"

# Normalised header names, in priority order (e.g. transaction date beats value date).
# Covers common HDFC, SBI, ICICI, Axis and Kotak layouts.
HEADER_ALIASES: dict[str, tuple[str, ...]] = {
    "date": ("txndate", "transactiondate", "trandate", "date", "valuedate", "valuedt"),
    "narration": (
        "narration",
        "transactionremarks",
        "description",
        "particulars",
        "transactiondetails",
        "remarks",
    ),
    "withdrawal": (
        "withdrawalamt",
        "withdrawalamount",
        "withdrawal",
        "withdrawals",
        "debit",
        "debitamount",
        "dr",
    ),
    "deposit": (
        "depositamt",
        "depositamount",
        "deposit",
        "deposits",
        "credit",
        "creditamount",
        "cr",
    ),
    "balance": ("closingbalance", "balance", "bal", "runningbalance"),
    # Used only by layouts with one amount column plus a Dr/Cr indicator.
    "amount": ("amount", "transactionamount"),
    "direction": ("drcr", "crdr", "type"),
}

# Indian statements are day-first. Explicit formats avoid silent day/month swaps.
DATE_FORMATS: tuple[str, ...] = (
    "%d/%m/%Y",
    "%d/%m/%y",
    "%d-%m-%Y",
    "%d-%m-%y",
    "%d.%m.%Y",
    "%d-%b-%Y",
    "%d-%b-%y",
    "%d %b %Y",
    "%d %b %y",
    "%d/%b/%Y",
    "%Y-%m-%d",
    "%Y-%m-%d %H:%M:%S",
)

Source = str | Path | IO[bytes] | IO[str]
Grid = list[list[Any]]


class StatementParseError(ValueError):
    """Raised when a statement cannot be read or understood."""


class PDFPasswordError(StatementParseError):
    """Raised when a PDF password is missing or incorrect."""


def parse_statement(source: Source, pdf_password: str | None = None) -> pd.DataFrame:
    """Parse a bank statement into the columns listed in ``CANONICAL_COLUMNS``.

    Args:
        source: A file path, or a file-like object with a ``name`` attribute
            (such as a Streamlit upload).
        pdf_password: Password for a protected PDF. Ignored for other formats.

    Raises:
        PDFPasswordError: The PDF password is missing or wrong.
        StatementParseError: The file type or layout is not supported.
    """
    suffix = _get_suffix(source)
    if suffix not in {".csv", ".xlsx", ".pdf"}:
        raise StatementParseError(
            f"Unsupported file type '{suffix}'. Upload a .csv, .xlsx or .pdf statement."
        )

    data = _read_bytes(source)
    if suffix == ".csv":
        grid = _read_csv_grid(data)
    elif suffix == ".xlsx":
        grid = _read_xlsx_grid(data)
    else:
        grid = _read_pdf_grid(data, pdf_password)

    return _grid_to_frame(grid)


def load_sample_statement() -> pd.DataFrame:
    """Load the anonymised sample statement shipped with the repository."""
    return parse_statement(SAMPLE_STATEMENT_PATH)


def _get_suffix(source: Source) -> str:
    name = source if isinstance(source, str | Path) else getattr(source, "name", None)
    if not isinstance(name, str | Path):
        raise StatementParseError("Cannot detect the file type: the file object has no name.")
    return Path(name).suffix.lower()


def _read_bytes(source: Source) -> bytes:
    if isinstance(source, str | Path):
        return Path(source).read_bytes()
    if source.seekable():
        source.seek(0)  # Streamlit reruns can leave the cursor at the end.
    content = source.read()
    return content.encode("utf-8") if isinstance(content, str) else content


def _read_csv_grid(data: bytes) -> Grid:
    try:
        text = data.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = data.decode("cp1252", errors="replace")
    # csv.reader tolerates the uneven preamble rows that banks put above the table.
    try:
        return [list(row) for row in csv.reader(io.StringIO(text, newline=""))]
    except csv.Error as exc:
        raise StatementParseError(f"Could not read the CSV file: {exc}") from exc


def _read_xlsx_grid(data: bytes) -> Grid:
    try:
        raw = pd.read_excel(io.BytesIO(data), header=None, dtype=object, engine="openpyxl")
    except Exception as exc:  # openpyxl raises many unrelated exception types
        raise StatementParseError(f"Could not read the Excel file: {exc}") from exc
    return raw.values.tolist()


def _read_pdf_grid(data: bytes, password: str | None) -> Grid:
    try:
        with pdfplumber.open(io.BytesIO(data), password=password or "") as pdf:
            grid = [row for page in pdf.pages for table in page.extract_tables() for row in table]
    except Exception as exc:
        if _is_password_error(exc):
            message = "Incorrect PDF password." if password else "This PDF needs a password."
            raise PDFPasswordError(message) from exc
        raise StatementParseError(f"Could not read the PDF file: {exc}") from exc

    if not grid:
        raise StatementParseError(
            "No tables found in the PDF. Scanned or borderless statements are not supported; "
            "download the CSV or Excel version from your bank instead."
        )
    return grid


def _is_password_error(exc: BaseException) -> bool:
    # pdfplumber wraps pdfminer errors, passing the original as the first argument.
    causes = (exc, *exc.args, exc.__cause__, exc.__context__)
    return any(isinstance(cause, PDFPasswordIncorrect) for cause in causes)


def _normalise_header(value: Any) -> str:
    text = _cell_to_text(value).lower()
    text = re.sub(r"\(.*?\)|\binr\b|\brs\b\.?", "", text)
    return re.sub(r"[^a-z]", "", text)


def _match_columns(row: Sequence[Any]) -> dict[str, int]:
    """Map canonical field names to column positions for a candidate header row."""
    positions: dict[str, int] = {}
    for index, cell in enumerate(row):
        positions.setdefault(_normalise_header(cell), index)

    matched: dict[str, int] = {}
    for field, aliases in HEADER_ALIASES.items():
        for alias in aliases:
            if alias in positions:
                matched[field] = positions[alias]
                break
    return matched


def _is_header(columns: dict[str, int]) -> bool:
    has_split_amounts = {"withdrawal", "deposit"} <= columns.keys()
    has_single_amount = {"amount", "direction"} <= columns.keys()
    return {"date", "narration"} <= columns.keys() and (has_split_amounts or has_single_amount)


def _find_header(grid: Grid) -> tuple[int, dict[str, int]]:
    for index, row in enumerate(grid):
        columns = _match_columns(row)
        if _is_header(columns):
            return index, columns
    raise StatementParseError(
        "Could not find the transaction table. Expected date, narration and "
        "withdrawal/deposit (or amount with Dr/Cr) columns."
    )


def _cell_to_text(value: Any) -> str:
    if value is None or (pd.api.types.is_scalar(value) and pd.isna(value)):
        return ""
    # PDF cells wrap long text. Keep UPI tokens whole when the break is at a separator.
    text = re.sub(r"(?<=[/@_-])\s*\n\s*|\s*\n\s*(?=[/@_-])", "", str(value))
    return " ".join(text.split())


def _parse_date(value: Any) -> pd.Timestamp:
    if isinstance(value, datetime | date):
        return pd.NaT if pd.isna(value) else pd.Timestamp(value).normalize()
    text = _cell_to_text(value)
    for fmt in DATE_FORMATS:
        try:
            return pd.Timestamp(datetime.strptime(text, fmt)).normalize()
        except ValueError:
            continue
    return pd.NaT


def _parse_amount(value: Any) -> float:
    """Convert values such as '1,25,000.00', '₹ 450' or '900.00 Dr' to float.

    Blank cells become 0.0. A trailing 'Dr' marks the value as negative, which
    matters for overdrawn balances.
    """
    text = _cell_to_text(value).lower()
    text = re.sub(r"₹|\binr\b|\brs\.?|,|\s", "", text)
    text = text.rstrip(".")
    sign = 1.0
    if text.endswith(("dr", "cr")):
        sign = -1.0 if text.endswith("dr") else 1.0
        text = text[:-2]
    if text in {"", "-", "--", "nan"}:
        return 0.0
    try:
        return sign * float(text)
    except ValueError as exc:
        raise StatementParseError(f"Unrecognised amount: '{value}'") from exc


def _grid_to_frame(grid: Grid) -> pd.DataFrame:
    header_index, columns = _find_header(grid)

    def cell(row: Sequence[Any], field: str) -> Any:
        index = columns.get(field)
        return row[index] if index is not None and index < len(row) else None

    records: list[dict[str, Any]] = []
    for row in grid[header_index + 1 :]:
        parsed_date = _parse_date(cell(row, "date"))
        if pd.isna(parsed_date):
            continue  # footers, summaries, separators and repeated page headers

        if {"withdrawal", "deposit"} <= columns.keys():
            withdrawal = abs(_parse_amount(cell(row, "withdrawal")))
            deposit = abs(_parse_amount(cell(row, "deposit")))
        else:
            amount = abs(_parse_amount(cell(row, "amount")))
            direction = _normalise_header(cell(row, "direction"))
            if direction not in {"dr", "debit", "cr", "credit"}:
                raise StatementParseError(f"Unrecognised Dr/Cr value: '{cell(row, 'direction')}'")
            is_debit = direction in {"dr", "debit"}
            withdrawal, deposit = (amount, 0.0) if is_debit else (0.0, amount)

        records.append(
            {
                "date": parsed_date,
                "narration": _cell_to_text(cell(row, "narration")),
                "withdrawal": withdrawal,
                "deposit": deposit,
                "balance": _parse_amount(cell(row, "balance")),
            }
        )

    if not records:
        raise StatementParseError("No transactions with valid dates were found.")

    frame = pd.DataFrame(records, columns=CANONICAL_COLUMNS)
    frame["date"] = frame["date"].astype("datetime64[ns]")
    return frame.astype({"withdrawal": float, "deposit": float, "balance": float})
