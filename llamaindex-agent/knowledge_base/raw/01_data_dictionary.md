# Data dictionary: sales.csv

The file sales.csv holds 240 sales records for calendar year 2025 (1 January to 31 December 2025).
Each row is one order line: one product sold in one region on one day.

## Columns
- date: the day of the sale, written as YYYY-MM-DD (text).
- region: the sales region. Allowed values: Cairo, Alexandria, Delta, Upper Egypt.
- category: the product category. Allowed values: Electronics, Furniture, Office.
- product: the product name. Allowed values: Laptop, Phone, Headphones (Electronics); Desk, Chair, Shelf (Furniture); Notebook, Printer, Pens (Office).
- units: number of units sold in the order line, a whole number between 1 and 14.
- unit_price: the selling price of one unit in Egyptian pounds (EGP). It always equals the list price of the product.
- revenue: units multiplied by unit_price, in EGP, before tax.

## Derived columns
The analysis tools add two helper columns computed from date:
- month: the calendar month written as YYYY-MM, for example 2025-03.
- quarter: the calendar quarter, for example 2025Q1 (January to March).

## What the file does not contain
There is no cost, profit, discount, customer, salesperson, or return information. See the data limits document.
