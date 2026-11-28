"""Local-first Streamlit dashboard for UPI Pulse."""

import html
import math
from datetime import date
from typing import Any

import pandas as pd
import plotly.express as px
import streamlit as st
from pandas.io.formats.style import Styler
from plotly.graph_objects import Figure

from upi_pulse.analytics import (
    calculate_kpis,
    category_spend_totals,
    format_inr,
    monthly_income_vs_expense,
)
from upi_pulse.categorizer import (
    BILLS_UTILITIES,
    CATEGORIES,
    COMMUTE_TRAVEL,
    ENTERTAINMENT_SUBSCRIPTIONS,
    FOOD_DINING,
    INCOME_REFUNDS,
    OTHER,
    SHOPPING_RETAIL,
    TRANSFERS_P2P,
    categorize_dataframe,
)
from upi_pulse.parsers import StatementParseError, load_sample_statement, parse_statement
from upi_pulse.subscription_detector import detect_subscriptions

APP_TITLE = "UPI Pulse"
TAGLINE = "See where your money goes, spot recurring charges, and keep every rupee local."
PRIVACY_NOTE = (
    "Your statement is processed by the machine running this app. When you run it locally, "
    "it stays on your computer."
)
FONT_STACK = '-apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif'
DATE_FORMAT = "DD/MM/YYYY"
DATE_DISPLAY_FORMAT = "DD MMM YYYY"
CATEGORY_PLACEHOLDER = "All categories"

PRIMARY = "#0F766E"
INK = "#0F172A"
MUTED = "#64748B"
INCOME_COLOR = "#0F766E"
EXPENSE_COLOR = "#F97316"

CATEGORY_COLORS = {
    FOOD_DINING: "#F59E0B",
    COMMUTE_TRAVEL: "#2563EB",
    BILLS_UTILITIES: PRIMARY,
    ENTERTAINMENT_SUBSCRIPTIONS: "#7C3AED",
    SHOPPING_RETAIL: "#DB2777",
    TRANSFERS_P2P: "#64748B",
    INCOME_REFUNDS: "#16A34A",
    OTHER: "#94A3B8",
}

KPI_LABELS = (
    "Total Spent",
    "Total Income",
    "Net Savings",
    "Monthly Subscription Burn",
)
SUBSCRIPTION_COLUMNS = (
    "Merchant",
    "Average amount",
    "Frequency",
    "Next expected date",
    "Annual cost",
    "Status",
    "Category",
    "Last paid",
)
LEDGER_COLUMNS = (
    "Date",
    "Merchant",
    "Withdrawal",
    "Deposit",
    "Balance",
    "Category",
    "Payment mode",
    "UPI ID",
    "Narration",
)

SUBSCRIPTION_MONEY_COLUMNS = ("Average amount", "Annual cost")
LEDGER_MONEY_COLUMNS = ("Withdrawal", "Deposit", "Balance")

SUBSCRIPTION_DTYPES = {
    "Merchant": "str",
    "Average amount": "float64",
    "Frequency": "str",
    "Next expected date": "datetime64[ns]",
    "Annual cost": "float64",
    "Status": "str",
    "Category": "str",
    "Last paid": "datetime64[ns]",
}
LEDGER_DTYPES = {
    "Date": "datetime64[ns]",
    "Merchant": "str",
    "Withdrawal": "float64",
    "Deposit": "float64",
    "Balance": "float64",
    "Category": "str",
    "Payment mode": "str",
    "UPI ID": "str",
    "Narration": "str",
}

OVERRIDES_KEY = "merchant_overrides"
UPLOAD_TOKEN_KEY = "upload_token"
SOURCE_KEY = "data_source"
CATEGORY_KEY = "category_filter"
DATE_KEY = "date_filter"
SEARCH_KEY = "ledger_search"
RESET_KEYS = (
    OVERRIDES_KEY,
    CATEGORY_KEY,
    DATE_KEY,
    SEARCH_KEY,
    "override_merchant",
    "override_category",
)
FORMULA_PREFIXES = ("=", "+", "-", "@")
CATEGORY_FILTER_HELP = (
    "Empty selection means All categories. Filters only the category donut and the ledger. "
    "Income, savings, monthly trends and subscriptions stay unfiltered, so the KPIs "
    "are not distorted."
)
FULL_HISTORY_NOTE = (
    "Estimates detected from the full statement history. Date, category and search "
    "filters never change these subscriptions or the monthly burn KPI."
)
LEDGER_HELP = (
    "The date range and category filters apply here. An empty category selection means "
    "all categories. Search is ledger-only. The CSV contains exactly the rows shown below."
)


def main() -> None:
    """Render the dashboard."""
    st.set_page_config(
        page_title="UPI Pulse",
        page_icon="\U0001f4c8",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    loaded = _load_statement()
    if loaded is None:
        _render_welcome()
        return
    raw, source_label = loaded
    if raw.empty:
        st.error("This statement has no transactions to analyse.")
        return

    st.session_state.setdefault(OVERRIDES_KEY, {})
    categorized_full = categorize_dataframe(raw, dict(st.session_state[OVERRIDES_KEY]))

    start, end = _date_range(raw)
    selected_categories = st.sidebar.multiselect(
        "Categories",
        key=CATEGORY_KEY,
        options=sorted(CATEGORIES),
        default=[],
        placeholder=CATEGORY_PLACEHOLDER,
        help=CATEGORY_FILTER_HELP,
        select_all=False,
        wrap=False,
    )
    overrides = _render_overrides(_merchant_options(categorized_full))

    # Re-categorise after the override widgets so this run uses any just-applied rule.
    categorized_full = categorize_dataframe(raw, overrides)
    date_frame = filter_by_date(categorized_full, start, end)
    category_frame = filter_by_categories(date_frame, selected_categories)
    subscriptions = detect_subscriptions(raw, overrides)

    _render_header(source_label)
    _render_kpis(date_frame, subscriptions, overrides)
    _render_charts(date_frame, category_frame, overrides)
    _render_subscriptions(subscriptions)
    _render_ledger(category_frame)


def _render_welcome() -> None:
    st.title(APP_TITLE)
    st.caption(TAGLINE)
    st.info("Upload a CSV, XLSX or PDF statement, or click Load Sample Statement to try it.")
    st.caption(PRIVACY_NOTE)


def _set_source(source: str | None) -> None:
    """Switch data source and clear state that belongs to the previous statement."""
    st.session_state[SOURCE_KEY] = source
    for key in RESET_KEYS:
        st.session_state.pop(key, None)


def _load_statement() -> tuple[pd.DataFrame, str] | None:
    st.sidebar.header("1. Statement")
    uploaded = st.sidebar.file_uploader(
        "Upload a bank statement",
        type=["csv", "xlsx", "pdf"],
        help="CSV, Excel or text-based PDF. Your file stays on this machine.",
    )
    password = st.sidebar.text_input(
        "PDF password",
        type="password",
        help="Only needed for a password-protected PDF.",
    )

    token = None if uploaded is None else uploaded.file_id
    if token != st.session_state.get(UPLOAD_TOKEN_KEY):
        st.session_state[UPLOAD_TOKEN_KEY] = token
        if uploaded is not None:
            _set_source("upload")
        elif st.session_state.get(SOURCE_KEY) == "upload":
            _set_source(None)
    if st.sidebar.button("Load Sample Statement", width="stretch"):
        if st.session_state.get(SOURCE_KEY) != "sample":
            _set_source("sample")
        st.rerun()

    if st.session_state.get(SOURCE_KEY) == "upload" and uploaded is not None:
        try:
            return parse_statement(uploaded, password or None), uploaded.name
        except StatementParseError as exc:
            st.sidebar.error(str(exc))
            st.stop()
    if st.session_state.get(SOURCE_KEY) == "sample":
        return load_sample_statement(), "Sample statement"
    return None


def _date_range(frame: pd.DataFrame) -> tuple[pd.Timestamp, pd.Timestamp]:
    st.sidebar.header("2. Filters")
    if "date" in frame:
        dates = pd.to_datetime(frame["date"], errors="coerce", format="mixed").dropna()
    else:
        dates = pd.Series(dtype="datetime64[ns]")

    if dates.empty:
        first = last = date.today()
    else:
        first, last = dates.min().date(), dates.max().date()

    chosen = st.sidebar.date_input(
        "Date range",
        key=DATE_KEY,
        value=(first, last),
        min_value=first,
        max_value=last,
        format=DATE_FORMAT,
    )
    if isinstance(chosen, tuple | list):
        start = chosen[0] if chosen else first
        end = chosen[1] if len(chosen) > 1 else start
    else:
        start = end = chosen
    start = start or first
    end = end or start
    return pd.Timestamp(start), pd.Timestamp(end)


def _merchant_options(frame: pd.DataFrame) -> list[str]:
    if "merchant" not in frame:
        return []
    names = (str(value).strip() for value in frame["merchant"].dropna())
    return sorted({name for name in names if name and name.casefold() != "unknown"})


def _render_overrides(merchant_options: list[str]) -> dict[str, str]:
    st.sidebar.subheader("3. Override a merchant")
    overrides = dict(st.session_state[OVERRIDES_KEY])
    options = sorted(CATEGORIES)

    if merchant_options:
        merchant = st.sidebar.selectbox("Merchant", merchant_options, key="override_merchant")
        category = st.sidebar.selectbox("Category", options, key="override_category")
        if st.sidebar.button("Apply override", width="stretch"):
            overrides[merchant] = category
            st.session_state[OVERRIDES_KEY] = overrides
            st.rerun()
    else:
        st.sidebar.caption("No merchants available for overrides.")

    if overrides:
        st.sidebar.caption(f"{len(overrides)} active")
        for merchant, category in sorted(overrides.items(), key=lambda item: item[0].casefold()):
            st.sidebar.markdown(f"- `{merchant}` → **{category}**")
        if st.sidebar.button("Reset all overrides", width="stretch"):
            st.session_state[OVERRIDES_KEY] = {}
            st.rerun()
    else:
        st.sidebar.caption("No overrides active.")
    return overrides


def _render_header(source_label: str) -> None:
    st.html(
        f'<h1 style="font-family:{FONT_STACK};font-size:2rem;line-height:1.1;margin:0 0 4px;'
        f'padding:0;letter-spacing:-0.02em;color:{INK};">{html.escape(APP_TITLE)}</h1>'
    )
    st.caption(TAGLINE)
    st.html(source_pill_html(source_label))
    st.caption(PRIVACY_NOTE)


def _render_kpis(
    transactions: pd.DataFrame,
    subscriptions: pd.DataFrame,
    custom_rules: dict[str, str],
) -> None:
    kpis = calculate_kpis(transactions, subscriptions, custom_rules)
    values = (
        display_money(kpis["total_spent"]),
        display_money(kpis["total_income"]),
        display_money(kpis["net_savings"]),
        display_money(kpis["monthly_subscription_burn"]),
    )
    helpers = (
        "All withdrawals in the selected date range.",
        "All deposits in the selected date range.",
        f"Savings rate: {float(kpis['savings_rate_pct']):.2f}%.",
        FULL_HISTORY_NOTE,
    )
    negative = float(kpis["net_savings"]) < 0

    for row_start in (0, 2):
        columns = st.columns(2, gap="medium")
        for column, index in zip(columns, range(row_start, row_start + 2), strict=True):
            with column:
                with st.container(border=True):
                    st.html(
                        kpi_card_content_html(
                            KPI_LABELS[index],
                            values[index],
                            helpers[index],
                            negative=negative and index == 2,
                        )
                    )


def _render_charts(
    transactions: pd.DataFrame,
    category_frame: pd.DataFrame,
    custom_rules: dict[str, str],
) -> None:
    st.subheader("Spending shape")
    left, right = st.columns([1, 1.2], gap="medium")

    with left:
        st.markdown("**Category spend**")
        totals = category_spend_totals(category_frame, custom_rules)
        figure = make_category_figure(totals)
        if figure is None:
            st.info("No spending matches the selected categories.")
        else:
            st.plotly_chart(
                figure,
                width="stretch",
                theme=None,
                config={"displayModeBar": False},
            )
            st.html(category_legend_html(totals))
        st.caption("Category filters affect this donut and the ledger only.")

    with right:
        st.markdown("**Income vs expense by month**")
        figure = make_trend_figure(monthly_income_vs_expense(transactions))
        if figure is None:
            st.info("No dated transactions in the selected range.")
        else:
            st.plotly_chart(
                figure,
                width="stretch",
                theme=None,
                config={"displayModeBar": False},
            )
            st.caption("Y-axis uses Indian digit grouping. Hover for exact rupee amounts.")


def _render_subscriptions(subscriptions: pd.DataFrame) -> None:
    st.subheader("Recurring charges")
    st.caption(FULL_HISTORY_NOTE)
    with st.container(border=True):
        st.html(banner_html("Estimated recurring costs"))
        st.html(
            kpi_card_content_html(
                "Total projected annual cost",
                format_inr(subscription_total(subscriptions)),
                FULL_HISTORY_NOTE,
            )
        )
        if subscriptions.empty:
            st.info("No recurring payments were detected yet.")
            return
        st.dataframe(
            money_styler(prepare_subscription_view(subscriptions), SUBSCRIPTION_MONEY_COLUMNS),
            hide_index=True,
            width="stretch",
            column_config=subscription_column_config(),
        )


def _render_ledger(ledger: pd.DataFrame) -> None:
    st.subheader("Transaction ledger")
    st.caption(LEDGER_HELP)
    query = st.text_input(
        "Search ledger",
        key=SEARCH_KEY,
        placeholder="Merchant, category, VPA or narration",
        type="search",
    )
    visible = search_ledger(ledger, query)
    st.dataframe(
        money_styler(prepare_ledger_display(visible), LEDGER_MONEY_COLUMNS),
        hide_index=True,
        width="stretch",
        column_config=ledger_column_config(),
    )
    st.download_button(
        "Download Categorized CSV",
        data=csv_bytes(visible),
        file_name="upi_pulse_categorized.csv",
        mime="text/csv",
        disabled=visible.empty,
        width="stretch",
    )


def _escape(value: Any) -> str:
    return html.escape(str(value))


def display_money(value: Any) -> str:
    """Return a formatted rupee amount without assuming the value is finite."""
    try:
        number = float(value)
    except (TypeError, ValueError):
        return "—"
    return format_inr(number) if math.isfinite(number) else "—"


def money_styler(frame: pd.DataFrame, columns: tuple[str, ...]) -> Styler:
    """Format money columns with Indian grouping while keeping numeric values."""
    formats = {column: display_money for column in columns if column in frame}
    return frame.style.format(formats)


def kpi_card_content_html(label: str, value: str, helper: str, *, negative: bool = False) -> str:
    """Return KPI content that wraps; placement is handled by native Streamlit layouts."""
    label_color = "#B91C1C" if negative else MUTED
    value_color = "#B91C1C" if negative else INK
    warning = (
        '<div style="font-size:0.72rem;line-height:1.25;color:#B91C1C;margin-top:3px;">'
        "Spending exceeded income.</div>"
        if negative
        else ""
    )
    return (
        f'<div style="font-family:{FONT_STACK};margin:0;min-width:0;">'
        f'<div title="{_escape(helper)}" style="font-size:0.78rem;line-height:1.25;'
        f"font-weight:700;color:{label_color};white-space:normal;overflow-wrap:anywhere;"
        f'margin-bottom:3px;">{_escape(label)}</div>'
        f'<div style="font-size:clamp(1rem,2vw,1.45rem);line-height:1.15;font-weight:750;'
        f"color:{value_color};white-space:normal;overflow-wrap:anywhere;word-break:break-word;"
        f'font-variant-numeric:tabular-nums;letter-spacing:-0.01em;">{_escape(value)}</div>'
        f"{warning}</div>"
    )


def source_pill_html(source_label: str) -> str:
    """Return the current-data source badge."""
    return (
        f'<div style="display:inline-block;font-family:{FONT_STACK};padding:4px 10px;'
        f"border-radius:999px;background:#CCFBF1;color:#115E59;font-size:0.78rem;"
        f'font-weight:700;letter-spacing:0.02em;">Viewing: {_escape(source_label)}</div>'
    )


def banner_html(text: str) -> str:
    """Return a small inline banner without stylesheet selectors."""
    return (
        f'<div style="font-family:{FONT_STACK};margin:0 0 8px;padding:8px 12px;'
        f"border-left:4px solid {PRIMARY};border-radius:8px;background:#F0FDFA;"
        f'color:#134E4A;font-size:0.86rem;font-weight:700;">{_escape(text)}</div>'
    )


def category_legend_html(totals: pd.DataFrame) -> str:
    """Return a wrapping legend with category names and rupee amounts."""
    items = []
    for _, row in totals.iterrows():
        category = str(row["category"])
        color = CATEGORY_COLORS.get(category, MUTED)
        items.append(
            f'<span style="display:inline-flex;align-items:center;gap:5px;margin:2px 12px 2px 0;'
            f'white-space:nowrap;">'
            f'<span style="width:9px;height:9px;border-radius:50%;background:{color};"></span>'
            f'{_escape(category)} <span style="color:{MUTED};">'
            f"{_escape(display_money(row['total_spent']))}</span></span>"
        )
    return (
        f'<div style="font-family:{FONT_STACK};display:flex;flex-wrap:wrap;'
        f'font-size:0.78rem;line-height:1.4;color:{INK};margin:2px 0 0;">'
        f"{''.join(items)}</div>"
    )


def filter_by_date(
    frame: pd.DataFrame, start: pd.Timestamp | date, end: pd.Timestamp | date
) -> pd.DataFrame:
    """Return rows in the inclusive date range, sorted by the widget order."""
    if frame.empty or "date" not in frame:
        return frame.iloc[0:0].copy()
    dates = pd.to_datetime(frame["date"], errors="coerce", format="mixed")
    first, last = pd.Timestamp(start).normalize(), pd.Timestamp(end).normalize()
    if first > last:
        first, last = last, first
    return frame.loc[dates.between(first, last, inclusive="both")].copy()


def filter_by_categories(frame: pd.DataFrame, categories: Any) -> pd.DataFrame:
    """Return selected categories; an empty selection means all categories."""
    selected = set(categories or [])
    if frame.empty or "category" not in frame or not selected:
        return frame.copy()
    return frame.loc[frame["category"].isin(selected)].copy()


def search_ledger(frame: pd.DataFrame, query: str | None) -> pd.DataFrame:
    """Case-insensitively search every cell of the ledger."""
    if frame.empty:
        return frame.copy()
    needle = (query or "").strip().casefold()
    if not needle:
        return frame.copy()
    haystack = frame.apply(lambda row: " ".join(map(str, row.tolist())), axis=1).str.casefold()
    return frame.loc[haystack.str.contains(needle, regex=False)].copy()


def subscription_total(subscriptions: pd.DataFrame) -> float:
    """Return the projected annual cost of all detected subscriptions."""
    if subscriptions.empty or "annualized_cost" not in subscriptions:
        return 0.0
    amounts = pd.to_numeric(subscriptions["annualized_cost"], errors="coerce").fillna(0.0)
    return round(float(amounts.sum()), 2)


def _empty_typed_frame(dtypes: dict[str, str]) -> pd.DataFrame:
    return pd.DataFrame({name: pd.Series(dtype=dtype) for name, dtype in dtypes.items()})


def prepare_subscription_view(
    subscriptions: pd.DataFrame, today: pd.Timestamp | date | None = None
) -> pd.DataFrame:
    """Return display data with numeric amounts and real dates for numeric sorting."""
    if subscriptions.empty:
        return _empty_typed_frame(SUBSCRIPTION_DTYPES)
    current = pd.Timestamp(today).normalize() if today is not None else pd.Timestamp.today()
    due = pd.to_datetime(subscriptions["next_expected_date"], errors="coerce", format="mixed")
    statuses = ["Date passed" if pd.notna(day) and day < current else "Upcoming" for day in due]
    view = pd.DataFrame(
        {
            "Merchant": subscriptions["merchant"].astype(str),
            "Average amount": pd.to_numeric(subscriptions["avg_amount"], errors="coerce"),
            "Frequency": subscriptions["frequency"].astype(str),
            "Next expected date": due,
            "Annual cost": pd.to_numeric(subscriptions["annualized_cost"], errors="coerce"),
            "Status": statuses,
            "Category": subscriptions["category"].astype(str),
            "Last paid": pd.to_datetime(
                subscriptions["last_paid"], errors="coerce", format="mixed"
            ),
        }
    )
    return view[list(SUBSCRIPTION_COLUMNS)]


def prepare_ledger_display(ledger: pd.DataFrame) -> pd.DataFrame:
    """Return a display copy with numeric amounts and real dates."""
    if ledger.empty:
        return _empty_typed_frame(LEDGER_DTYPES)

    vpas = ledger["upi_vpa"] if "upi_vpa" in ledger else pd.Series("", index=ledger.index)
    modes = (
        ledger["payment_mode"] if "payment_mode" in ledger else pd.Series("", index=ledger.index)
    )
    view = pd.DataFrame(
        {
            "Date": pd.to_datetime(ledger["date"], errors="coerce", format="mixed"),
            "Merchant": ledger["merchant"].astype(str),
            "Withdrawal": pd.to_numeric(ledger["withdrawal"], errors="coerce"),
            "Deposit": pd.to_numeric(ledger["deposit"], errors="coerce"),
            "Balance": pd.to_numeric(ledger["balance"], errors="coerce"),
            "Category": ledger["category"].astype(str),
            "Payment mode": modes.astype(str),
            "UPI ID": vpas.fillna("").astype(str),
            "Narration": ledger["narration"].astype(str),
        }
    )
    return view[list(LEDGER_COLUMNS)]


def subscription_column_config() -> dict[str, Any]:
    """Put essential subscription columns first at compact widths."""
    return {
        "Merchant": st.column_config.TextColumn(width=130, pinned=True),
        "Average amount": st.column_config.NumberColumn(width=110),
        "Frequency": st.column_config.TextColumn(width=90),
        "Next expected date": st.column_config.DateColumn(width=125, format=DATE_DISPLAY_FORMAT),
        "Annual cost": st.column_config.NumberColumn(width=110),
        "Status": st.column_config.TextColumn(width=90),
        "Category": st.column_config.TextColumn(width=150),
        "Last paid": st.column_config.DateColumn(width=120, format=DATE_DISPLAY_FORMAT),
    }


def ledger_column_config() -> dict[str, Any]:
    """Keep the five essential ledger columns visible at laptop widths."""
    return {
        "Date": st.column_config.DateColumn(width=105, format=DATE_DISPLAY_FORMAT),
        "Merchant": st.column_config.TextColumn(width=130, pinned=True),
        "Withdrawal": st.column_config.NumberColumn(width=115),
        "Deposit": st.column_config.NumberColumn(width=115),
        "Balance": st.column_config.NumberColumn(width=115),
        "Category": st.column_config.TextColumn(width=150),
        "Payment mode": st.column_config.TextColumn(width=100),
        "UPI ID": st.column_config.TextColumn(width=150),
        "Narration": st.column_config.TextColumn(width=None),
    }


def csv_bytes(ledger: pd.DataFrame) -> bytes:
    """Encode the filtered ledger as UTF-8 CSV that is safer to open in spreadsheets."""
    safe = ledger.copy()
    for column in safe.columns:
        if not pd.api.types.is_numeric_dtype(safe[column]):
            safe[column] = safe[column].map(neutralize_formula)
    return safe.to_csv(index=False).encode("utf-8-sig")


def neutralize_formula(value: Any) -> Any:
    """Prefix text that a spreadsheet could run as a formula with an apostrophe."""
    if not isinstance(value, str):
        return value
    if value.startswith(("\t", "\r")) or value.lstrip().startswith(FORMULA_PREFIXES):
        return f"'{value}"
    return value


def make_category_figure(totals: pd.DataFrame) -> Figure | None:
    """Build the fixed-palette donut; the HTML legend carries category names."""
    if totals.empty:
        return None
    figure = px.pie(
        totals,
        names="category",
        values="total_spent",
        color="category",
        color_discrete_map=CATEGORY_COLORS,
        category_orders={"category": list(totals["category"])},
        hole=0.62,
    )
    figure.update_traces(
        textinfo="none",
        hovertext=[display_money(value) for value in totals["total_spent"]],
        hovertemplate=(
            "<b>%{label}</b><br>Amount: %{hovertext}<br>Share: %{percent}<extra></extra>"
        ),
    )
    figure.update_layout(
        font={"family": FONT_STACK, "size": 12, "color": INK},
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        showlegend=False,
        margin={"l": 0, "r": 0, "t": 0, "b": 0},
        height=320,
    )
    return figure


def rupee_tick_label(value: float) -> str:
    """Return an Indian-grouped rupee tick without decimals."""
    return format_inr(value).split(".", 1)[0]


def rupee_ticks(max_value: float) -> tuple[list[float], list[str]]:
    """Return readable zero-based rupee tick values and Indian-grouped labels."""
    top = max(0.0, float(max_value))
    if not math.isfinite(top) or top == 0:
        return [0.0], [rupee_tick_label(0.0)]
    rough = top / 4
    exponent = math.floor(math.log10(rough)) if rough > 0 else 0
    base = 10.0**exponent
    fraction = rough / base
    factor = 1 if fraction <= 1 else 2 if fraction <= 2 else 5 if fraction <= 5 else 10
    step = round(base * factor, 10)
    upper = round(math.ceil(top / step) * step, 10)
    ticks = [round(index * step, 10) for index in range(int(round(upper / step)) + 1)]
    return ticks, [rupee_tick_label(tick) for tick in ticks]


def make_trend_figure(trends: pd.DataFrame) -> Figure | None:
    """Build grouped bars with categorical months, exact hovers and rupee ticks."""
    if trends.empty:
        return None

    ordered = trends.sort_values("month")
    months = ordered["month"].dt.strftime("%b %Y").tolist()
    chart = pd.DataFrame(
        {
            "Month": months,
            "Income": pd.to_numeric(ordered["income"], errors="coerce"),
            "Expense": pd.to_numeric(ordered["expense"], errors="coerce"),
        }
    )
    figure = px.bar(
        chart,
        x="Month",
        y=["Income", "Expense"],
        barmode="group",
        color_discrete_map={"Income": INCOME_COLOR, "Expense": EXPENSE_COLOR},
        category_orders={"Month": months},
        labels={"Month": "Month", "value": "Amount", "variable": "Flow"},
    )

    amounts = pd.concat([chart["Income"], chart["Expense"]], ignore_index=True).fillna(0.0)
    max_amount = float(amounts.clip(lower=0.0).max()) if not amounts.empty else 0.0
    ticks, labels = rupee_ticks(max_amount)
    top = max(ticks[-1], 1.0)

    for trace in figure.data:
        trace.customdata = [display_money(value) for value in trace.y]
        trace.hovertemplate = "<b>%{fullData.name}</b><br>%{x}<br>%{customdata}<extra></extra>"

    figure.update_layout(
        font={"family": FONT_STACK, "size": 12, "color": INK},
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        margin={"l": 70, "r": 20, "t": 35, "b": 55},
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "x": 0, "title": None},
        bargap=0.24,
        height=360,
    )
    figure.update_xaxes(
        type="category",
        categoryorder="array",
        categoryarray=months,
        tickangle=0,
        automargin=True,
        showgrid=False,
    )
    figure.update_yaxes(
        range=[0, top],
        tickvals=ticks,
        ticktext=labels,
        automargin=True,
        title=None,
        gridcolor="#E2E8F0",
    )
    return figure


if __name__ == "__main__":
    main()
