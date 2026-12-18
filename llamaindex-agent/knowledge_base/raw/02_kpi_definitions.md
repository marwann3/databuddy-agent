# KPI definitions

## Revenue
Revenue is units multiplied by unit_price in EGP, before tax. The revenue column already contains this value, so total revenue is the sum of the revenue column. Returns are not subtracted because the file has no return data.

## Units sold
Units sold is the sum of the units column.

## Number of orders
The number of orders is the number of rows, because each row is one order line.

## Average order value (AOV)
AOV is total revenue divided by the number of orders. In the tools this is the mean of the revenue column.

## Top performing region
The top performing region is the region with the highest total revenue. It is not decided by units sold and not by number of orders. If two regions are very close, report both values.

## Top selling product
The top selling product by default means the product with the most units sold. If the user asks for the best product by revenue, rank by total revenue instead. Always state which of the two was used.

## Growth
Month over month (MoM) growth is (this month revenue minus last month revenue) divided by last month revenue, shown as a percentage. Year over year (YoY) cannot be calculated because the file holds only one year.
