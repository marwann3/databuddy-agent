"""Data tools used by the analyst and visualisation agents.

Design rules (same as DataBuddy v1):
- Few, focused tools. The docstring is the tool description the LLM reads.
- Tools never raise: on bad input they return an error that lists the valid options,
  so the agent can correct itself and retry.
- No arbitrary code execution.
"""
import re

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from src import config  # noqa: E402
from src.data.sample_data import generate_sales_csv  # noqa: E402

VALID_AGGS = ["sum", "mean", "count", "min", "max", "median"]
VALID_OPS = ["==", "!=", ">", "<", ">=", "<=", "contains"]
VALID_CHARTS = ["bar", "line", "pie"]
VALID_ORDERS = ["desc", "asc", "group"]

_df = None


def _load() -> pd.DataFrame:
    """Load the CSV once and add two derived columns: month and quarter."""
    global _df
    if _df is None:
        generate_sales_csv(config.DATA_PATH)  # no-op when the file already exists
        df = pd.read_csv(config.DATA_PATH)
        dates = pd.to_datetime(df["date"])
        df["month"] = dates.dt.strftime("%Y-%m")
        df["quarter"] = dates.dt.to_period("Q").astype(str)
        _df = df
    return _df


def reload_data() -> None:
    """Forget the cached DataFrame (used by tests and after replacing the CSV)."""
    global _df
    _df = None


def _bad_column(name: str, df: pd.DataFrame) -> str:
    return f"Error: column '{name}' does not exist. Valid columns: {list(df.columns)}"


def _fmt(x) -> str:
    x = float(x)
    return f"{int(x):,}" if x.is_integer() else f"{x:,.2f}"


def schema_brief() -> str:
    """Compact schema text that is injected into agent prompts (saves a tool call)."""
    df = _load()
    lines = [f"Dataset: sales.csv, {len(df)} rows. Each row is one order line (one order).",
             "Columns:"]
    for col in df.columns:
        kind = "number" if pd.api.types.is_numeric_dtype(df[col]) else "text"
        note = " (derived, format YYYY-MM)" if col == "month" else \
               " (derived, format 2025Q1)" if col == "quarter" else \
               " (format YYYY-MM-DD)" if col == "date" else ""
        lines.append(f"- {col}: {kind}{note}")
    for col in ("region", "category", "product"):
        lines.append(f"Values of {col}: {sorted(df[col].unique())}")
    return "\n".join(lines)


def describe_dataset() -> str:
    """Show the dataset's shape, column names, data types and the first 5 rows.
    The columns 'month' (YYYY-MM) and 'quarter' (e.g. 2025Q1) are derived from 'date'."""
    df = _load()
    return (f"Rows: {len(df)}, Columns: {len(df.columns)}\n"
            f"Dtypes:\n{df.dtypes.to_string()}\n\n"
            f"First 5 rows:\n{df.head().to_string(index=False)}")


def column_summary(column: str) -> str:
    """Summarize ONE column: statistics (mean, min, max, ...) for numeric columns,
    or the most frequent values for text columns. Also reports missing values."""
    df = _load()
    if column not in df.columns:
        return _bad_column(column, df)
    s = df[column]
    out = f"Column '{column}' | missing values: {int(s.isna().sum())}\n"
    if pd.api.types.is_numeric_dtype(s):
        return out + s.describe().to_string()
    return out + f"Unique values: {s.nunique()}\nTop values:\n{s.value_counts().head(10).to_string()}"


def aggregate(group_by: str, value_column: str, agg: str = "sum", top_n: int = 20,
              order: str = "desc") -> str:
    """Group the data by one column and aggregate a numeric column.
    agg must be one of: sum, mean, count, min, max, median.
    order: 'desc' (highest first, default), 'asc' (lowest first) or 'group' (sorted by the
    group label, use this for trends over month or quarter).
    Example: aggregate(group_by='region', value_column='revenue', agg='sum')
    Example trend: aggregate(group_by='month', value_column='revenue', order='group')"""
    df = _load()
    for col in (group_by, value_column):
        if col not in df.columns:
            return _bad_column(col, df)
    if agg not in VALID_AGGS:
        return f"Error: agg '{agg}' is invalid. Use one of: {VALID_AGGS}"
    if order not in VALID_ORDERS:
        return f"Error: order '{order}' is invalid. Use one of: {VALID_ORDERS}"
    if agg != "count" and not pd.api.types.is_numeric_dtype(df[value_column]):
        return f"Error: '{value_column}' is not numeric, so '{agg}' is not possible. Use agg='count'."
    full = df.groupby(group_by)[value_column].agg(agg)
    res = full.sort_index() if order == "group" else full.sort_values(ascending=(order == "asc"))
    res = res.head(int(top_n))
    out = f"{agg}({value_column}) by {group_by} (order={order}, {len(full)} groups in total):\n"
    out += res.round(2).to_string()
    if agg == "sum":
        out += f"\nTotal of all groups: {_fmt(full.sum())}"
    return out


def filter_rows(column: str, operator: str, value: str, limit: int = 10) -> str:
    """Return rows where `column <operator> value`. Reports how many rows matched in total.
    operator must be one of: ==, !=, >, <, >=, <=, contains.
    Text comparisons with == and != ignore upper/lower case.
    Example: filter_rows(column='region', operator='==', value='Cairo')"""
    df = _load()
    if column not in df.columns:
        return _bad_column(column, df)
    if operator not in VALID_OPS:
        return f"Error: operator '{operator}' is invalid. Use one of: {VALID_OPS}"
    limit = max(1, min(int(limit), 50))
    s = df[column]
    try:
        if operator == "contains":
            mask = s.astype(str).str.contains(str(value), case=False, regex=False)
        elif pd.api.types.is_numeric_dtype(s):
            v = float(value)
            mask = {"==": s == v, "!=": s != v, ">": s > v, "<": s < v, ">=": s >= v, "<=": s <= v}[operator]
        elif operator in ("==", "!="):
            eq = s.astype(str).str.lower() == str(value).lower()
            mask = eq if operator == "==" else ~eq
        else:  # ordering comparison on text, e.g. dates written as YYYY-MM-DD
            v = str(value)
            mask = {">": s > v, "<": s < v, ">=": s >= v, "<=": s <= v}[operator]
    except (ValueError, TypeError):
        return f"Error: cannot compare column '{column}' with value '{value}'."
    res = df[mask]
    if res.empty:
        return "No rows matched."
    return f"{len(res)} rows matched. Showing up to {limit}:\n{res.head(limit).to_string(index=False)}"


def compare_groups(group_by: str, group_a: str, group_b: str, value_column: str,
                   agg: str = "sum") -> str:
    """Compare two groups of one column on a numeric metric, e.g. Cairo vs Delta revenue.
    Returns both values, the absolute difference and the percentage difference.
    Example: compare_groups(group_by='region', group_a='Cairo', group_b='Delta', value_column='revenue')"""
    df = _load()
    for col in (group_by, value_column):
        if col not in df.columns:
            return _bad_column(col, df)
    if agg not in VALID_AGGS:
        return f"Error: agg '{agg}' is invalid. Use one of: {VALID_AGGS}"
    if agg != "count" and not pd.api.types.is_numeric_dtype(df[value_column]):
        return f"Error: '{value_column}' is not numeric, so '{agg}' is not possible. Use agg='count'."
    labels = df[group_by].astype(str)
    valid = sorted(labels.unique())
    lookup = {v.lower(): v for v in valid}
    picked = []
    for g in (group_a, group_b):
        match = lookup.get(str(g).strip().lower())
        if match is None:
            return f"Error: '{g}' is not a value of '{group_by}'. Valid values: {valid}"
        picked.append(match)
    a, b = picked
    va = df[labels == a][value_column].agg(agg)
    vb = df[labels == b][value_column].agg(agg)
    diff = va - vb
    out = (f"{agg}({value_column}) by {group_by}: {a} = {_fmt(va)} | {b} = {_fmt(vb)}\n"
           f"Difference ({a} - {b}) = {_fmt(diff)}")
    if vb:
        pct = diff / vb * 100
        out += f" ({abs(pct):.1f}% {'higher' if pct >= 0 else 'lower'} for {a})"
    return out


def plot_chart(kind: str, x: str, y: str, agg: str = "sum") -> str:
    """Create a chart and save it as a PNG file. kind must be: bar, line or pie.
    x is the grouping column (can be region, category, product, month or quarter),
    y is the numeric column, agg is how y is combined per x
    (sum, mean, count, min, max, median). Returns the path of the saved image.
    Use 'line' for trends over month or quarter. Example:
    plot_chart(kind='bar', x='category', y='revenue', agg='sum')"""
    df = _load()
    for col in (x, y):
        if col not in df.columns:
            return _bad_column(col, df)
    if kind not in VALID_CHARTS:
        return f"Error: kind '{kind}' is invalid. Use one of: {VALID_CHARTS}"
    if agg not in VALID_AGGS:
        return f"Error: agg '{agg}' is invalid. Use one of: {VALID_AGGS}"
    if agg != "count" and not pd.api.types.is_numeric_dtype(df[y]):
        return f"Error: '{y}' is not numeric, so '{agg}' is not possible. Use agg='count'."
    data = df.groupby(x)[y].agg(agg)
    if kind == "line":
        data = data.sort_index()
    fig, ax = plt.subplots(figsize=(8, 5))
    if kind == "pie":
        data.plot.pie(ax=ax, autopct="%1.1f%%", ylabel="")
    else:
        data.plot(kind=kind, ax=ax)
        ax.set_xlabel(x)
        ax.set_ylabel(f"{agg}({y})")
        if kind == "bar":
            ax.tick_params(axis="x", rotation=30)
    ax.set_title(f"{agg}({y}) by {x}")
    fig.tight_layout()
    config.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    safe = re.sub(r"[^A-Za-z0-9_]+", "_", f"{kind}_{agg}_{y}_by_{x}")
    path = config.OUTPUT_DIR / f"{safe}.png"
    fig.savefig(path, dpi=120)
    plt.close(fig)
    try:
        shown = path.relative_to(config.ROOT).as_posix()
    except ValueError:
        shown = str(path)
    return f"Chart saved to {shown}"


# Tools grouped by the specialist that owns them
ANALYST_TOOLS = [describe_dataset, column_summary, aggregate, filter_rows, compare_groups]
VIZ_TOOLS = [describe_dataset, plot_chart]
ALL_DATA_TOOLS = [describe_dataset, column_summary, aggregate, filter_rows, compare_groups, plot_chart]
