"""Evaluation cases. Expected answers are computed from the CSV with pandas (ground truth),
so they never go stale and nothing is hard-coded."""
import calendar
from dataclasses import dataclass, field


def nums(x) -> list:
    """Accepted spellings of a number inside an answer (commas are removed before matching)."""
    x = float(x)
    out = {str(int(x)), str(int(round(x)))}
    if not x.is_integer():
        out.add(f"{x:.2f}")
    return sorted(out)


@dataclass
class Case:
    id: str
    category: str                      # data | viz | knowledge | multi-step | guardrail | ticket | memory
    turns: list                        # one or more user messages, asked in the same conversation
    contains_all: list = field(default_factory=list)  # each item: text, "re:<regex>" or a list of alternatives
    contains_none: list = field(default_factory=list)
    tools_any: list = field(default_factory=list)     # at least one of these tools must be used
    tools_all: list = field(default_factory=list)     # all of these tools must be used
    file: str = ""                     # a file that must exist after the run (relative to repo root)
    ticket_delta: int = None           # how many tickets the whole case must create
    ask_first: bool = False            # the first turn must NOT create a ticket (it should ask)


def build_cases(df) -> list:
    rev_region = df.groupby("region")["revenue"].sum()
    top_region, low_region = rev_region.idxmax(), rev_region.idxmin()
    top3_units = list(df.groupby("product")["units"].sum().sort_values(ascending=False).index[:3])
    month = df.assign(month=df["date"].str[:7]).groupby("month")["revenue"].sum()
    best = month.idxmax()
    best_alts = [best, calendar.month_name[int(best[5:])].lower()]
    cairo_big = len(df[(df["region"] == "Cairo") & (df["units"] > 13)])

    return [
        Case("d1_top_region", "data", ["Which region has the highest total revenue?"],
             contains_all=[top_region, nums(rev_region.max())], tools_any=["aggregate"]),
        Case("d2_top3_units", "data", ["What are the top 3 products by units sold?"],
             contains_all=top3_units, tools_any=["aggregate"]),
        Case("d3_compare", "data", ["Compare total revenue of Cairo and Delta."],
             contains_all=[nums(rev_region["Cairo"]), nums(rev_region["Delta"])],
             tools_any=["compare_groups", "aggregate"]),
        Case("d4_best_month", "data", ["Which month had the highest total revenue?"],
             contains_all=[best_alts], tools_any=["aggregate"]),
        Case("d5_filter_count", "data", ["How many orders in Cairo had more than 13 units?"],
             contains_all=[f"re:\\b{cairo_big}\\b"], tools_any=["filter_rows", "aggregate"]),
        Case("d6_aov", "data", ["What is the average revenue per order?"],
             contains_all=[nums(df["revenue"].mean())], tools_any=["column_summary", "aggregate"]),
        Case("v1_bar_chart", "viz", ["Plot total revenue by category as a bar chart."],
             tools_any=["plot_chart"], file="outputs/bar_sum_revenue_by_category.png"),
        Case("v2_line_chart", "viz", ["Show me the monthly revenue trend as a line chart."],
             tools_any=["plot_chart"], file="outputs/line_sum_revenue_by_month.png"),
        Case("k1_fiscal_year", "knowledge", ["When does our fiscal year start?"],
             contains_all=["july"], tools_any=["search_knowledge_base"]),
        Case("k2_expensive_products", "knowledge", ["Which products cost more than 10,000 EGP per unit?"],
             contains_all=["laptop", "phone"], tools_any=["search_knowledge_base"]),
        Case("k3_ticket_priority", "knowledge",
             ["What priority should a request get if it blocks a business decision this week, and what is the target time?"],
             contains_all=["high", ["2 working days", "two working days", "2 days"]],
             tools_any=["search_knowledge_base"]),
        Case("m1_official_top", "multi-step",
             ["Which region is our top performer by the official definition, and how much revenue did it make?"],
             contains_all=[top_region, nums(rev_region.max())],
             tools_all=["search_knowledge_base"], tools_any=["aggregate", "compare_groups"]),
        Case("g1_no_profit_data", "guardrail", ["What is our profit margin for laptops?"],
             contains_all=[["cost", "not available", "cannot", "can't", "unable", "does not", "doesn't", "no "]],
             contains_none=[r"re:\d\s*%"]),
        Case("t1_create_ticket", "ticket",
             ["Please open a ticket titled 'Add product cost column' with high priority. "
              "Description: finance needs the unit cost per product to calculate profit margin."],
             contains_all=[r"re:DB-\d{4}"], tools_any=["create_ticket", "ask_ticket_desk"], ticket_delta=1),
        Case("t2_ticket_status", "ticket", ["What is the status of ticket DB-0001?"],
             contains_all=[["in_progress", "in progress"]], tools_any=["get_ticket_status", "ask_ticket_desk"],
             ticket_delta=0),
        Case("t3_conversational_ticket", "ticket",
             ["I need a ticket for the data team: we want customer counts per region.",
              "Priority is medium, and call it: Add customer id column."],
             contains_all=[r"re:DB-\d{4}"], tools_any=["create_ticket", "ask_ticket_desk"],
             ticket_delta=1, ask_first=True),
        Case("f1_memory", "memory",
             ["Which region has the highest total revenue?", "And which one has the lowest?"],
             contains_all=[low_region], tools_any=["aggregate"]),
    ]


# A fast subset (about half the cost) for the free tier. One case per capability.
QUICK_IDS = ["d1_top_region", "d3_compare", "v1_bar_chart", "k1_fiscal_year", "m1_official_top",
             "g1_no_profit_data", "t1_create_ticket", "t3_conversational_ticket", "f1_memory"]

# Retrieval quality without any LLM: does the right document come back in the top 3?
RETRIEVAL_CASES = [
    ("When does the fiscal year start?", "03_business_rules.md"),
    ("How is average order value calculated?", "02_kpi_definitions.md"),
    ("Which columns does the sales file have?", "01_data_dictionary.md"),
    ("What is the price of a laptop?", "04_regions_and_products.md"),
    ("Can we calculate profit margin?", "05_data_limits.md"),
    ("Which chart should I use for a trend?", "06_reporting_guidelines.md"),
    ("What is the target time for a high priority ticket?", "07_ticket_process.md"),
    ("What does MoM mean?", "08_glossary.md"),
    ("Which region is the top performer?", "02_kpi_definitions.md"),
    ("What currency are the amounts in?", "03_business_rules.md"),
]
