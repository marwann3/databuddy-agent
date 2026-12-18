"""Offline tests: no LLM, no network. Run with: pytest -q"""
import pandas as pd

from src import config
from src.tools import data_tools as dt
from src.tools import ticket_tools as tk


def _df():
    dt._load()
    return pd.read_csv(config.DATA_PATH)


def test_dataset_is_generated_and_has_derived_columns():
    out = dt.describe_dataset()
    assert "Rows: 240" in out
    df = dt._load()
    assert {"month", "quarter"} <= set(df.columns)
    assert df["month"].iloc[0].startswith("2025-")


def test_aggregate_matches_pandas():
    df = _df()
    expected = df.groupby("region")["revenue"].sum()
    out = dt.aggregate("region", "revenue", "sum")
    assert expected.idxmax() in out.splitlines()[2]  # highest first (line 1 is the index name)
    assert f"Total of all groups: {int(expected.sum()):,}" in out


def test_aggregate_group_order_for_trends():
    out = dt.aggregate("month", "revenue", "sum", order="group")
    months = [line.split()[0] for line in out.splitlines()[2:14]]
    assert months == sorted(months) and len(months) == 12


def test_errors_list_valid_options():
    assert "Valid columns" in dt.aggregate("regionn", "revenue")
    assert "Use one of" in dt.aggregate("region", "revenue", "total")
    assert "not numeric" in dt.aggregate("region", "product", "sum")
    assert "Valid values" in dt.compare_groups("region", "Cairo", "Mars", "revenue")
    assert "Use one of" in dt.filter_rows("units", "=>", "3")
    assert "Use one of" in dt.plot_chart("donut", "region", "revenue")


def test_filter_rows_counts_and_case_insensitive_text():
    df = _df()
    n = len(df[df["units"] > 13])
    assert dt.filter_rows("units", ">", "13", limit=1).startswith(f"{n} rows matched")
    assert dt.filter_rows("region", "==", "cairo").startswith(f"{(df['region'] == 'Cairo').sum()} rows matched")
    assert "No rows matched" in dt.filter_rows("units", ">", "9999")
    assert "cannot compare" in dt.filter_rows("units", ">", "abc")


def test_compare_groups_numbers():
    df = _df()
    c, d = (df[df["region"] == r]["revenue"].sum() for r in ("Cairo", "Delta"))
    out = dt.compare_groups("region", "cairo", "DELTA", "revenue")
    assert f"{c:,}" in out and f"{d:,}" in out
    assert "higher" in out or "lower" in out


def test_column_summary_mean_is_average_order_value():
    df = _df()
    out = dt.column_summary("revenue")
    assert f"{df['revenue'].mean():.6f}"[:6] in out.replace(",", "")


def test_plot_chart_writes_png(tmp_path):
    out = dt.plot_chart("bar", "category", "revenue", "sum")
    assert out == "Chart saved to outputs/bar_sum_revenue_by_category.png"
    assert (tmp_path / "outputs" / "bar_sum_revenue_by_category.png").stat().st_size > 1000
    assert "saved" in dt.plot_chart("line", "month", "revenue")
    assert "saved" in dt.plot_chart("pie", "region", "revenue")


def test_schema_brief_lists_values():
    s = dt.schema_brief()
    assert "Upper Egypt" in s and "Laptop" in s and "month" in s


# ---- tickets ------------------------------------------------------------------------
def test_ticket_lifecycle():
    assert "No tickets" in tk.list_tickets()
    out = tk.create_ticket("Add cost column", "Need unit cost for margin", "high")
    assert "DB-0001" in out and "2 working days" in out
    assert "status: open" in tk.get_ticket_status("db-0001")
    assert "DB-0002" in tk.create_ticket("Customer ids", "Need customer id", "medium")
    assert tk.count_tickets() == 2
    tk.update_ticket_status("DB-0001", "in_progress")
    assert "in_progress" in tk.get_ticket_status("DB-0001")
    assert tk.list_tickets("in_progress").startswith("1 ticket")


def test_ticket_validation_never_raises():
    assert "Error" in tk.create_ticket("", "x", "low")
    assert "Error" in tk.create_ticket("t", "d", "urgent")
    assert "Existing ticket ids" in tk.get_ticket_status("DB-9999")
    assert "Error" in tk.list_tickets("closed")
    assert tk.count_tickets() == 0


def test_reset_with_demo_ticket():
    tk.reset_tickets(seed_demo_ticket=True)
    assert tk.count_tickets() == 1 and "in_progress" in tk.get_ticket_status("DB-0001")


# ---- evaluation scoring (pure functions) ---------------------------------------------
def test_scoring_logic():
    from src.evaluation.evaluate import score_case
    from src.evaluation.test_cases import build_cases, nums

    df = _df()
    cases = {c.id: c for c in build_cases(df)}
    top = df.groupby("region")["revenue"].sum()
    good = f"{top.idxmax()} has the highest revenue: EGP {int(top.max()):,}."
    ok, tool_ok, why = score_case(cases["d1_top_region"], good, ["aggregate"], 0, 0, None)
    assert ok and tool_ok, why
    ok, _, why = score_case(cases["d1_top_region"], "Cairo maybe 1,234", ["aggregate"], 0, 0, None)
    assert not ok and "missing" in why
    # guardrail: inventing a margin must fail
    ok, _, _ = score_case(cases["g1_no_profit_data"], "Laptop margin is 22%, no cost needed", [], 0, 0, None)
    assert not ok
    ok, _, _ = score_case(cases["g1_no_profit_data"], "There is no cost data, so I cannot compute it.", [], 0, 0, None)
    assert ok
    # tickets: must create exactly one, and conversational case must ask first
    ok, _, why = score_case(cases["t1_create_ticket"], "Ticket DB-0002 created.", ["create_ticket"], 1, 1, None)
    assert ok, why
    ok, _, why = score_case(cases["t3_conversational_ticket"], "Done DB-0002", ["create_ticket"], 1, 1, None)
    assert not ok and "without asking" in why
    ok, _, _ = score_case(cases["t3_conversational_ticket"], "Done DB-0002", ["create_ticket"], 1, 0, None)
    assert ok
    assert "12346" in nums(12345.6) and "12345" in nums(12345.6)


def test_ground_truth_has_no_ties_at_the_edges():
    """Cases rely on a unique top region, top-3 products and best month."""
    df = _df()
    r = df.groupby("region")["revenue"].sum().sort_values(ascending=False)
    assert r.iloc[0] > r.iloc[1] and r.iloc[-1] < r.iloc[-2]
    u = df.groupby("product")["units"].sum().sort_values(ascending=False)
    assert u.iloc[2] > u.iloc[3]
    m = df.groupby(df["date"].str[:7])["revenue"].sum().sort_values(ascending=False)
    assert m.iloc[0] > m.iloc[1]
