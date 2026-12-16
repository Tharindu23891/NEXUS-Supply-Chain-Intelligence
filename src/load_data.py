
import pandas as pd
from pathlib import Path
from sqlalchemy import text

from database import engine

# ----------------------------------
# 1. Locate the cleaned CSV
# ----------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]

CSV_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "supply_chain_cleaned.csv"
)

print("Loading dataset...")
df = pd.read_csv(CSV_PATH)

print("Original shape:", df.shape)

# ----------------------------------
# 2. Remove redundant column
# ----------------------------------

# Benefit per order is identical to
# Order Profit Per Order.

df = df.drop(columns=["Benefit per order"])

# ----------------------------------
# 3. Rename columns for PostgreSQL
# ----------------------------------

column_mapping = {
    "Order Id": "order_id",
    "Order Item Id": "order_item_id",
    "order date (DateOrders)": "order_date",
    "Product Name": "product_name",
    "Category Name": "category_name",
    "Department Name": "department_name",
    "Sales": "sales",
    "Order Item Total": "order_item_total",
    "Order Item Quantity": "order_item_quantity",
    "Order Item Product Price": "order_item_product_price",
    "Order Item Discount": "order_item_discount",
    "Order Profit Per Order": "order_profit_per_order",
    "Order Item Profit Ratio": "order_item_profit_ratio",
    "Shipping Mode": "shipping_mode",
    "Days for shipping (real)": "days_for_shipping_real",
    "Days for shipment (scheduled)": "days_for_shipment_scheduled",
    "Delivery Status": "delivery_status",
    "Late_delivery_risk": "late_delivery_risk",
    "Market": "market",
    "Order Region": "order_region",
    "Order Country": "order_country",
    "Customer Segment": "customer_segment"
}

df = df.rename(columns=column_mapping)

# ----------------------------------
# 4. Convert order date
# ----------------------------------

df["order_date"] = pd.to_datetime(
    df["order_date"],
    errors="coerce"
)

if df["order_date"].isna().any():
    raise ValueError("Invalid or missing order dates found.")

# ----------------------------------
# 5. Validate table columns
# ----------------------------------

expected_columns = [
    "order_id",
    "order_item_id",
    "order_date",
    "product_name",
    "category_name",
    "department_name",
    "sales",
    "order_item_total",
    "order_item_quantity",
    "order_item_product_price",
    "order_item_discount",
    "order_profit_per_order",
    "order_item_profit_ratio",
    "shipping_mode",
    "days_for_shipping_real",
    "days_for_shipment_scheduled",
    "delivery_status",
    "late_delivery_risk",
    "market",
    "order_region",
    "order_country",
    "customer_segment"
]

if list(df.columns) != expected_columns:
    raise ValueError("Dataset columns do not match the database table.")

# ----------------------------------
# 6. Check existing database records
# ----------------------------------

with engine.connect() as connection:

    existing_count = connection.execute(
        text("SELECT COUNT(*) FROM supply_chain_orders")
    ).scalar_one()

if existing_count > 0:
    raise RuntimeError(
        f"The table already contains {existing_count} records. "
        "Loading stopped to prevent duplicate records."
    )

# ----------------------------------
# 7. Load data into PostgreSQL
# ----------------------------------

print("Uploading records to PostgreSQL...")

df.to_sql(
    name="supply_chain_orders",
    con=engine,
    if_exists="append",
    index=False,
    chunksize=5000
)

print("Data loading completed successfully!")
print("Records loaded:", len(df))
