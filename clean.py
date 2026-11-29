import pandas as pd

df = pd.read_csv("data/messy_sales.csv")

print(df.info())
print(df.isnull().sum())

# --- Exercise 1: Data Quality Observations ---
# 1. Unit Price is dtype str, not float, because every value has a "$" symbol
#    in it (e.g. "$38.99"). Pandas can't treat text with a "$" as a number
#    until that symbol is stripped out and the column is converted.
# 2. Customer ID is missing 362 out of 4800 rows (about 7.5% missing), the
#    most of any column.
# 3. Region is missing 111 out of 4800 rows (about 2.3% missing).
# 4. Quantity Sold is missing 94 out of 4800 rows (about 2.0% missing), even
#    though it's already a proper float64 dtype.

#Exercise 2
df.columns = df.columns.str.lower().str.replace(" ", "_")

print(df.columns.tolist())

# Exercise 3
print("Shape before:", df.shape)

# Essential identifiers: a row without an order_id or order_date can't be
# tied to a real transaction, so it's unusable and gets dropped rather than
# patched with a guess.
df = df.dropna(subset=["order_id", "order_date"])

# Quantity Sold is numeric with only a small amount missing (94 of 4800, ~2%),
# so filling with the column mean keeps the row usable without distorting the
# overall average much.
df["quantity_sold"] = df["quantity_sold"].fillna(df["quantity_sold"].mean())

print("Shape after:", df.shape)
print(df.isnull().sum())

#Exercise 4
# order_date: convert to datetime, invalid/alternate formats become NaT
df["order_date"] = pd.to_datetime(df["order_date"], errors="coerce")
print("NaT dates:", df["order_date"].isna().sum())

# unit_price: strip "$" and "," before converting to float
df["unit_price"] = df["unit_price"].str.replace("$", "", regex=False)
df["unit_price"] = df["unit_price"].str.replace(",", "", regex=False)
df["unit_price"] = df["unit_price"].astype(float)

# quantity_sold: convert to a whole number
df["quantity_sold"] = df["quantity_sold"].astype(int)

# revenue: the column Lab 15 needs
df["revenue"] = (df["unit_price"] * df["quantity_sold"]).round(2)

print(df.dtypes)

#Exercise 5
print("Duplicate rows:", df.duplicated().sum())

df = df.drop_duplicates()

print("Shape after removing duplicates:", df.shape)

#Exercise 6
print(df.describe())

# --- Observations from describe() ---
# 1. quantity_sold has a max of 9999, which is way outside the normal range
#    seen in the 25th/50th/75th percentiles. A single order of nearly 10,000
#    units isn't realistic for this kind of data, it's almost certainly a
#    placeholder value someone typed instead of a real quantity.
# 2. revenue has a negative minimum. A negative revenue isn't a typo, it
#    represents a return or refund, money going back out to a customer,
#    which is a real and valid transaction, just a negative one.

# Drop the placeholder rows: a quantity_sold of 9999 is not a real order,
# so these rows would distort any total or average if left in.
df = df[df["quantity_sold"] != 9999]

# Negative revenues are kept on purpose, they represent real returns, not
# errors, so removing them would make the data less accurate, not more.

print("Shape after removing placeholder rows:", df.shape)

#Exercise 7
df.to_csv("data/clean_sales.csv", index=False)

reloaded = pd.read_csv("data/clean_sales.csv")
print(reloaded.info())

reloaded_with_dates = pd.read_csv("data/clean_sales.csv", parse_dates=["order_date"])
print(reloaded_with_dates.info())

# Self-Assessment
# 1. The fill decision was the hardest one for me. Dropping rows with no
#    order_id or order_date made sense since there's nothing to go on there.
#    But filling quantity_sold with the average just assumes the missing
#    values are random, which might not be true. On real data I'd want to
#    know why those values were missing before just filling them in.
#
# 2. Looking back at my comments, most of them say why I made a choice, not
#    just what I did. Like saying negative revenue is a real return, not a
#    mistake. The duplicate removal comment could use more detail though,
#    I should've explained that duplicates would double count the same sale.
#
# 3. I didn't expect quantity_sold to have a max of 9999. That's obviously
#    not a real order, just a placeholder number someone typed in. I figured
#    the numeric columns would only need type fixes and missing values
#    handled, not a fake number sitting in there too.