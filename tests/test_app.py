import html
import io
import tomllib
from datetime import date
from pathlib import Path

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from upi_pulse import app
from upi_pulse.analytics import category_spend_totals, monthly_income_vs_expense
from upi_pulse.categorizer import CATEGORIES, FOOD_DINING
from upi_pulse.parsers import load_sample_statement
from upi_pulse.subscription_detector import detect_subscriptions

pytestmark = pytest.mark.filterwarnings("ignore:.*missing ScriptRunContext.*")

ROOT = Path(__file__).resolve().parents[1]
APP_PATH = Path(app.__file__).resolve()
CONFIG_PATH = ROOT / ".streamlit" / "config.toml"


def open_app() -> AppTest:
    return AppTest.from_file(str(APP_PATH)).run(timeout=60)


def run_app() -> AppTest:
    at = open_app()
    sidebar_button(at, "Load Sample Statement").click().run(timeout=60)
    return at


def sidebar_button(at: AppTest, label: str):
    return next(button for button in at.sidebar.button if button.label == label)


def html_text(at: AppTest) -> str:
    return "\n".join(item.value for item in at.html)


def test_app_lives_inside_the_package():
    assert APP_PATH == ROOT / "src" / "upi_pulse" / "app.py"
    assert not (ROOT / "app.py").exists()


def test_streamlit_config_matches_request():
    config = tomllib.loads(CONFIG_PATH.read_text(encoding="utf-8"))

    assert config["theme"] == {
        "base": "light",
        "primaryColor": "#0F766E",
        "backgroundColor": "#F8FAFC",
        "secondaryBackgroundColor": "#FFFFFF",
        "textColor": "#0F172A",
        "font": "sans serif",
    }
    assert config["server"] == {"maxUploadSize": 25, "address": "localhost"}
    assert config["browser"] == {"gatherUsageStats": False}
    assert config["client"] == {"toolbarMode": "viewer"}
    assert "hideDeployButton" not in CONFIG_PATH.read_text(encoding="utf-8")


def test_no_generated_css_selectors_remote_assets_or_deprecated_apis():
    source = APP_PATH.read_text(encoding="utf-8")

    assert "data-testid" not in source
    assert ".stMetric" not in source
    assert "PAGE_CSS" not in source
    assert "grid-template-columns" not in source
    assert "@import" not in source
    assert "http://" not in source
    assert "https://" not in source
    assert "use_container_width" not in source
    assert "unsafe_allow_html" not in source
    assert set(app.CATEGORY_COLORS) == set(CATEGORIES)


def test_welcome_screen_shows_before_any_data_is_loaded():
    at = open_app()

    assert not at.exception
    assert [title.value for title in at.title] == [app.APP_TITLE]
    assert "Load Sample Statement" in at.info[0].value
    assert not at.dataframe


def test_loading_a_new_source_starts_without_old_overrides():
    at = open_app()
    at.session_state[app.OVERRIDES_KEY] = {"Netflix": "Other"}
    sidebar_button(at, "Load Sample Statement").click().run(timeout=60)

    assert not at.exception
    assert at.session_state[app.OVERRIDES_KEY] == {}


@pytest.mark.parametrize("value", ["=1+1", "+1", "-1", "@SUM(A1)", "  =1+1", "\tx", "\rx"])
def test_csv_export_neutralizes_formulas_but_keeps_numbers(value):
    frame = pd.DataFrame({"narration": [value], "balance": [-250.5]})

    data = app.csv_bytes(frame)
    result = pd.read_csv(io.BytesIO(data), encoding="utf-8-sig")

    assert data.startswith(b"\xef\xbb\xbf")
    assert app.neutralize_formula(value) == f"'{value}"
    assert result.loc[0, "narration"].startswith("'")
    assert result.loc[0, "balance"] == -250.5
    assert frame.loc[0, "narration"] == value


def test_loaded_sample_renders_dashboard():
    at = run_app()
    rendered = html_text(at)

    assert not at.exception
    assert f">{app.APP_TITLE}</h1>" in rendered
    assert app.TAGLINE in [caption.value for caption in at.caption]
    assert app.PRIVACY_NOTE in [caption.value for caption in at.caption]
    assert "Viewing: Sample statement" in rendered
    assert at.sidebar.date_input[0].format == app.DATE_FORMAT
    for value in ("₹14,245.46", "₹1,95,000.00", "₹1,80,754.54", "₹1,592.82"):
        assert value in rendered
    assert "₹19,113.84" in rendered
    assert "…" not in rendered
    assert "ellipsis" not in rendered
    assert not at.metric


def test_kpi_cards_use_native_columns_and_wrap_full_amounts():
    source = APP_PATH.read_text(encoding="utf-8")
    rendered = app.kpi_card_content_html(
        "Monthly Subscription Burn",
        "₹9,99,99,999.99",
        "helper",
        negative=True,
    )

    assert 'columns = st.columns(2, gap="medium")' in source
    assert "with st.container(border=True):" in source
    assert "for row_start in (0, 2):" in source
    assert "₹9,99,99,999.99" in rendered
    assert "Spending exceeded income." in rendered
    assert "white-space:normal" in rendered
    assert "overflow-wrap:anywhere" in rendered
    assert "word-break:break-word" in rendered
    assert "text-overflow" not in rendered
    assert "ellipsis" not in rendered
    assert "white-space:nowrap" not in rendered


def test_category_control_is_compact_and_explains_filter_scope():
    at = run_app()
    widget = at.sidebar.multiselect[0]

    assert widget.label == "Categories"
    assert widget.value == []
    assert widget.placeholder == app.CATEGORY_PLACEHOLDER
    assert "category donut and the ledger" in widget.help
    assert "Income, savings" in widget.help
    assert "not distorted" in widget.help
    assert len(at.dataframe[1].value) == 27


def test_date_range_filters_transactions_but_not_subscriptions():
    at = run_app()
    at.sidebar.date_input[0].set_value((date(2026, 9, 1), date(2026, 9, 30))).run()

    assert not at.exception
    ledger = at.dataframe[1].value
    assert len(ledger) == 9
    assert all(day.strftime("%b %Y") == "Sep 2026" for day in ledger["Date"])
    rendered = html_text(at)
    assert "₹5,355.82" in rendered
    assert "₹65,000.00" in rendered
    assert "₹1,592.82" in rendered
    assert len(at.dataframe[0].value) == 3


def test_category_filter_changes_ledger_but_not_kpis():
    at = run_app()
    at.sidebar.multiselect[0].set_value([FOOD_DINING]).run()

    assert not at.exception
    ledger = at.dataframe[1].value
    assert len(ledger) == 6
    assert set(ledger["Category"]) == {FOOD_DINING}
    rendered = html_text(at)
    assert "₹1,95,000.00" in rendered
    assert "₹1,80,754.54" in rendered
    assert len(at.dataframe[0].value) == 3


def test_search_is_ledger_only():
    at = run_app()
    search = next(item for item in at.text_input if item.label == "Search ledger")
    search.set_value("netflix").run()

    assert not at.exception
    ledger = at.dataframe[1].value
    assert len(ledger) == 3
    assert set(ledger["Merchant"]) == {"Netflix"}
    assert "₹14,245.46" in html_text(at)
    assert len(at.dataframe[0].value) == 3


def test_override_applies_everywhere_and_can_be_reset():
    at = run_app()
    at.sidebar.selectbox[0].set_value("Netflix").run()
    at.sidebar.selectbox[1].set_value("Shopping & Retail").run()
    sidebar_button(at, "Apply override").click().run()

    assert not at.exception
    ledger = at.dataframe[1].value
    subscriptions = at.dataframe[0].value
    assert set(ledger.loc[ledger["Merchant"] == "Netflix", "Category"]) == {"Shopping & Retail"}
    assert set(subscriptions.loc[subscriptions["Merchant"] == "Netflix", "Category"]) == {
        "Shopping & Retail"
    }

    sidebar_button(at, "Reset all overrides").click().run()
    assert not at.exception
    ledger = at.dataframe[1].value
    assert set(ledger.loc[ledger["Merchant"] == "Netflix", "Category"]) == {
        "Entertainment & Subscriptions"
    }


@pytest.mark.parametrize(
    ("start", "end", "expected"),
    [
        ("2026-09-01", "2026-09-30", 9),
        ("2026-01-01", "2026-12-31", 27),
        ("2026-10-22", "2026-10-01", 9),
    ],
)
def test_filter_by_date_is_inclusive_and_handles_reversed_bounds(start, end, expected):
    frame = load_sample_statement()
    before = frame.copy(deep=True)

    result = app.filter_by_date(frame, pd.Timestamp(start), pd.Timestamp(end))

    assert len(result) == expected
    pd.testing.assert_frame_equal(frame, before)


def test_filter_by_categories_empty_means_all_and_does_not_modify_input():
    frame = app.categorize_dataframe(load_sample_statement())
    before = frame.copy(deep=True)

    everything = app.filter_by_categories(frame, [])
    categories = app.filter_by_categories(frame, [FOOD_DINING])
    searched = app.search_ledger(frame, "netflix")

    pd.testing.assert_frame_equal(everything, frame)
    assert len(categories) == 6
    assert set(categories["category"]) == {FOOD_DINING}
    assert len(searched) == 3
    assert set(searched["merchant"]) == {"Netflix"}
    pd.testing.assert_frame_equal(frame, before)


def test_subscription_view_keeps_numbers_and_dates_sortable():
    subscriptions = detect_subscriptions(load_sample_statement())

    past = app.prepare_subscription_view(subscriptions, today=pd.Timestamp("2026-11-28"))
    future = app.prepare_subscription_view(subscriptions, today=pd.Timestamp("2026-01-01"))

    assert list(past.columns) == list(app.SUBSCRIPTION_COLUMNS)
    assert set(past["Status"]) == {"Date passed"}
    assert set(future["Status"]) == {"Upcoming"}
    assert pd.api.types.is_numeric_dtype(past["Annual cost"])
    assert pd.api.types.is_datetime64_any_dtype(past["Next expected date"])
    assert past.loc[past["Merchant"] == "Netflix", "Annual cost"].iloc[0] == pytest.approx(7788.0)


def test_table_columns_are_ordered_and_compact():
    subscriptions = app.subscription_column_config()
    ledger = app.ledger_column_config()

    assert app.SUBSCRIPTION_COLUMNS[:6] == (
        "Merchant",
        "Average amount",
        "Frequency",
        "Next expected date",
        "Annual cost",
        "Status",
    )
    assert list(subscriptions)[:6] == list(app.SUBSCRIPTION_COLUMNS[:6])
    assert subscriptions["Annual cost"]["type_config"]["type"] == "number"
    assert subscriptions["Annual cost"]["type_config"]["format"] is None
    assert subscriptions["Next expected date"]["type_config"]["format"] == (app.DATE_DISPLAY_FORMAT)
    assert list(subscriptions).index("Last paid") >= 6

    assert app.LEDGER_COLUMNS[:5] == (
        "Date",
        "Merchant",
        "Withdrawal",
        "Deposit",
        "Balance",
    )
    assert list(ledger)[:5] == list(app.LEDGER_COLUMNS[:5])
    assert ledger["Date"]["width"] <= 110
    assert ledger["Merchant"]["width"] <= 130
    assert ledger["Withdrawal"]["width"] <= 120
    assert ledger["Narration"]["width"] is None
    assert ledger["UPI ID"]["type_config"]["type"] == "text"


def test_table_money_uses_indian_grouping_without_changing_numeric_values():
    ledger = pd.DataFrame(
        {
            "Withdrawal": [150416.18],
            "Deposit": [0.0],
            "Balance": [150416.18],
        }
    )
    subscriptions = pd.DataFrame({"Annual cost": [150416.18]})

    ledger_html = app.money_styler(ledger, app.LEDGER_MONEY_COLUMNS).to_html()
    subscription_html = app.money_styler(subscriptions, app.SUBSCRIPTION_MONEY_COLUMNS).to_html()

    assert "₹1,50,416.18" in ledger_html
    assert "₹1,50,416.18" in subscription_html
    assert "150,416.18" not in ledger_html
    assert "150,416.18" not in subscription_html
    assert str(ledger["Withdrawal"].dtype) == "float64"
    assert ledger.sort_values("Withdrawal").iloc[0, 0] == 150416.18


def test_empty_views_keep_their_columns_and_dtypes():
    empty = pd.DataFrame()

    subscriptions = app.prepare_subscription_view(empty)
    ledger = app.prepare_ledger_display(empty)

    assert list(subscriptions.columns) == list(app.SUBSCRIPTION_COLUMNS)
    assert list(ledger.columns) == list(app.LEDGER_COLUMNS)
    assert str(subscriptions["Annual cost"].dtype) == "float64"
    assert str(ledger["Deposit"].dtype) == "float64"
    assert pd.api.types.is_datetime64_any_dtype(ledger["Date"])


def test_ledger_display_formats_amounts_numerically_without_mutating():
    frame = app.categorize_dataframe(load_sample_statement())
    before = frame.copy(deep=True)

    display = app.prepare_ledger_display(frame)

    assert len(display) == len(frame)
    assert display.loc[0, "Withdrawal"] == 0.0
    assert display.loc[0, "Deposit"] == 65000.0
    assert display.loc[0, "Date"] == pd.Timestamp("2026-08-01")
    assert list(display.columns) == list(app.LEDGER_COLUMNS)
    pd.testing.assert_frame_equal(frame, before)


def test_csv_bytes_contains_only_the_filtered_ledger_with_numeric_values():
    frame = app.categorize_dataframe(load_sample_statement())
    visible = app.search_ledger(frame, "Netflix")

    text = app.csv_bytes(visible).decode("utf-8")

    assert "category" in text.splitlines()[0]
    assert "649.0" in text
    assert "₹" not in text
    assert text.count("Netflix") == 3
    assert "Zomato" not in text


def test_category_figure_has_no_slice_labels_and_a_wrapping_html_legend():
    totals = category_spend_totals(load_sample_statement())

    figure = app.make_category_figure(totals)
    legend = app.category_legend_html(totals)

    assert figure is not None
    assert figure.data[0].hole == 0.62
    assert figure.data[0].textinfo == "none"
    assert figure.layout.showlegend is False
    assert "Amount: %{hovertext}" in figure.data[0].hovertemplate
    assert list(figure.data[0].hovertext) == [
        app.format_inr(float(value)) for value in totals["total_spent"]
    ]
    assert "Share: %{percent}" in figure.data[0].hovertemplate
    assert list(figure.data[0].marker.colors) == [
        app.CATEGORY_COLORS[category] for category in totals["category"]
    ]
    assert figure.layout.font.family == app.FONT_STACK
    assert "flex-wrap:wrap" in legend
    for category in totals["category"]:
        assert html.escape(str(category)) in legend
    assert app.format_inr(float(totals["total_spent"].iloc[0])) in legend
    assert app.make_category_figure(totals.iloc[0:0]) is None


def test_rupee_ticks_use_indian_grouping():
    ticks, labels = app.rupee_ticks(99_999_999.99)

    assert ticks[0] == 0.0
    assert "₹0" in labels
    assert any("₹10,00,00,000" in label for label in labels)
    assert app.rupee_tick_label(125000.5) == "₹1,25,000"
    assert app.rupee_ticks(0.0) == ([0.0], ["₹0"])


def test_trend_figure_uses_exact_categorical_months_and_values():
    trends = monthly_income_vs_expense(load_sample_statement())

    figure = app.make_trend_figure(trends)

    assert figure is not None
    assert list(figure.data[0].x) == ["Aug 2026", "Sep 2026", "Oct 2026"]
    assert [float(value) for value in figure.data[0].y] == [65000.0, 65000.0, 65000.0]
    assert [float(value) for value in figure.data[1].y] == [4583.82, 5355.82, 4305.82]
    assert [trace.name for trace in figure.data] == ["Income", "Expense"]
    assert figure.layout.xaxis.type == "category"
    assert list(figure.layout.xaxis.categoryarray) == [
        "Aug 2026",
        "Sep 2026",
        "Oct 2026",
    ]
    assert not figure.layout.xaxis.tickformat
    assert "%{x}" in figure.data[0].hovertemplate
    assert "%{x|" not in figure.data[0].hovertemplate
    assert figure.data[0].marker.color == app.INCOME_COLOR
    assert figure.data[1].marker.color == app.EXPENSE_COLOR
    assert figure.layout.barmode == "group"
    assert figure.layout.yaxis.range[0] == 0
    assert list(figure.data[0].customdata) == [app.format_inr(value) for value in figure.data[0].y]
    assert "%{customdata}" in figure.data[0].hovertemplate
    assert figure.layout.font.family == app.FONT_STACK
    assert app.make_trend_figure(trends.iloc[0:0]) is None


def test_trend_figure_orders_months_chronologically_across_years():
    trends = pd.DataFrame(
        {
            "month": pd.to_datetime(["2026-01-01", "2025-12-01", "2026-02-01"]),
            "income": [2.0, 1.0, 3.0],
            "expense": [20.0, 10.0, 30.0],
        }
    )

    figure = app.make_trend_figure(trends)

    assert figure is not None
    assert list(figure.data[0].x) == ["Dec 2025", "Jan 2026", "Feb 2026"]
    assert [float(value) for value in figure.data[0].y] == [1.0, 2.0, 3.0]
    assert list(figure.layout.xaxis.categoryarray) == [
        "Dec 2025",
        "Jan 2026",
        "Feb 2026",
    ]
