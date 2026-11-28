# UPI Pulse

A local-first expense and subscription analyzer for Indian bank statements.
Load a statement to see where your money goes and which charges keep coming back.

## Features

- Reads CSV, XLSX and PDF statements, including password-protected PDFs
- Extracts merchant names, UPI IDs, payment modes and AutoPay-type tags
- Sorts transactions into categories, with your own merchant overrides
- Detects monthly and annual recurring payments and projects their yearly cost
- Shows total spending, income, net savings and monthly subscription cost
- Charts spending by category and income against expenses by month
- Provides a searchable ledger with CSV download
- Formats rupees with Indian digit grouping, such as ₹1,50,416.18

## Privacy

Statements are processed on the machine running the app. When you run it locally,
your statement stays on your computer. The app does not send statement data to an
external API or AI model, and Streamlit usage statistics are turned off. Installing
dependencies requires an internet connection. If you host the app on a server,
uploaded files are processed on that server.

The CSV export neutralizes text that a spreadsheet could treat as a formula.
Downloaded files still contain your financial data, so store them carefully.

## Getting started

You need Python 3.12 or newer and [uv](https://docs.astral.sh/uv/).

~~~bash
git clone https://github.com/omtuntune87-afk/UPI-Subscription-Expense-Analyzer.git
cd UPI-Subscription-Expense-Analyzer
uv sync --extra dev
uv run streamlit run src/upi_pulse/app.py
~~~

Run the last command from the project folder so the app settings are applied.
Then click **Load Sample Statement** to explore made-up data, or upload your own
file (up to 25 MB). Press Control + C in the terminal to stop the app.

## How subscriptions are detected

A merchant needs payments on at least two different dates, with a typical (median)
gap of 25 to 35 days (monthly) or 355 to 375 days (annual). It must also be either:

- in **Bills & Utilities** or **Entertainment & Subscriptions**, or
- tagged as AutoPay, SI-Debit, NACH, MANDATE or ECS on at least two dates.

Results are estimates. **Date passed** means only that the expected date is in the
past, not that a payment was missed.

## Limitations

- Bank layouts have not been tested on real bank exports.
- Scanned PDFs are not supported, and PDFs without detectable tables may fail.
- Merchant names and categories come from rules and can be wrong. Check them
  against your statement and use overrides to correct categories.
- Personal transfers are identified cautiously. Many, such as payments to
  phone-number UPI IDs, appear as **Other**.
- Untagged subscriptions outside the two categories above are not detected.
- An annual charge that appears only once cannot be detected.
- Overrides last only for the current session and reset when you change statements.
- This is not financial advice.

**Never commit a real bank statement to Git.**

## Development

~~~bash
uv run pytest
uv run ruff check .
uv run ruff format --check .
~~~

Tested during development on macOS with Python 3.14.

## Project structure

| Path | Purpose |
| --- | --- |
| `src/upi_pulse/parsers.py` | Statement ingestion |
| `src/upi_pulse/upi_extractor.py` | Narration parsing |
| `src/upi_pulse/categorizer.py` | Expense categories |
| `src/upi_pulse/subscription_detector.py` | Recurring payments |
| `src/upi_pulse/analytics.py` | Totals, trends and rupee formatting |
| `src/upi_pulse/app.py` | Streamlit dashboard |
| `data/sample_statement.csv` | Made-up sample data |
| `tests/` | Automated tests |

**Built with** Python, Streamlit, pandas, pdfplumber, openpyxl and Plotly.
