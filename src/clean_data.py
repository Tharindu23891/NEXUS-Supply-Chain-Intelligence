
import pandas as pd
from pathlib import Path


# ============================================================
# NEXUS - SUPPLY CHAIN DATA CLEANING PIPELINE
# ============================================================

# 1. DEFINE PROJECT PATHS

PROJECT_ROOT = Path(__file__).resolve().parent.parent

RAW_FILE = PROJECT_ROOT / "data" / "raw" / "DataCoSupplyChainDataset.csv"

PROCESSED_FILE = (
    PROJECT_ROOT / "data" / "processed" / "supply_chain_cleaned.csv"
)


# 2. LOAD RAW DATASET

print("=" * 60)
print("NEXUS - DATA CLEANING PIPELINE")
print("=" * 60)

print("\nLoading raw dataset...")

df = pd.read_csv(
    RAW_FILE,
    encoding="latin1"
)

print("Original dataset shape:", df.shape)


# 3. SELECT RELEVANT COLUMNS

selected_columns = [
    "Order Id",
    "Order Item Id",
    "order date (DateOrders)",
    "Product Name",
    "Category Name",
    "Department Name",
    "Sales",
    "Order Item Total",
    "Order Item Quantity",
    "Order Item Product Price",
    "Order Item Discount",
    "Benefit per order",
    "Order Profit Per Order",
    "Order Item Profit Ratio",
    "Shipping Mode",
    "Days for shipping (real)",
    "Days for shipment (scheduled)",
    "Delivery Status",
    "Late_delivery_risk",
    "Market",
    "Order Region",
    "Order Country",
    "Customer Segment"
]

df_clean = df[selected_columns].copy()

print("Selected dataset shape:", df_clean.shape)


# 4. CHECK MISSING VALUES

print("\nChecking missing values...")

print("\nMissing values before cleaning:")

print(
    df_clean.isnull().sum()[
        df_clean.isnull().sum() > 0
    ]
)


# 5. HANDLE MISSING VALUES

# Remove records missing essential fields

essential_columns = [
    "Order Id",
    "Order Item Id",
    "Sales",
    "Order Item Quantity",
    "Order Item Profit Ratio",
    "Order Profit Per Order",
    "order date (DateOrders)"
]

df_clean = df_clean.dropna(
    subset=essential_columns
).copy()


# 6. CONVERT DATA TYPES

print("\nConverting data types...")

# Convert order date

df_clean["order date (DateOrders)"] = pd.to_datetime(
    df_clean["order date (DateOrders)"],
    errors="coerce"
)

# Convert numerical columns

numeric_columns = [
    "Sales",
    "Order Item Total",
    "Order Item Quantity",
    "Order Item Product Price",
    "Order Item Discount",
    "Benefit per order",
    "Order Profit Per Order",
    "Order Item Profit Ratio",
    "Days for shipping (real)",
    "Days for shipment (scheduled)",
    "Late_delivery_risk"
]

for column in numeric_columns:
    df_clean[column] = pd.to_numeric(
        df_clean[column],
        errors="coerce"
    )

# Remove rows where essential conversions failed

df_clean = df_clean.dropna(
    subset=[
        "order date (DateOrders)",
        "Sales",
        "Order Item Quantity",
        "Order Item Profit Ratio",
        "Order Profit Per Order"
    ]
).copy()


# 7. REMOVE DUPLICATE ORDER ITEMS

duplicates_before = df_clean["Order Item Id"].duplicated().sum()

df_clean = df_clean.drop_duplicates(
    subset=["Order Item Id"]
).copy()

duplicates_removed = (
    duplicates_before
)

print("Duplicate records removed:", duplicates_removed)


# 8. VALIDATE CLEANED DATASET

print("\n" + "=" * 60)
print("DATA VALIDATION")
print("=" * 60)

print("Final rows:", len(df_clean))
print("Final columns:", len(df_clean.columns))

print(
    "Duplicate Order Item IDs:",
    df_clean["Order Item Id"].duplicated().sum()
)

print(
    "Missing values:",
    df_clean.isnull().sum().sum()
)

print(
    "Invalid risk values:",
    (~df_clean["Late_delivery_risk"].isin([0, 1])).sum()
)

print(
    "Negative sales records:",
    (df_clean["Sales"] < 0).sum()
)

print(
    "Missing order dates:",
    df_clean["order date (DateOrders)"].isnull().sum()
)


# 9. SAVE CLEANED DATASET

PROCESSED_FILE.parent.mkdir(
    parents=True,
    exist_ok=True
)

df_clean.to_csv(
    PROCESSED_FILE,
    index=False
)

print("\n" + "=" * 60)
print("DATA CLEANING COMPLETED")
print("=" * 60)

print("Final dataset shape:", df_clean.shape)

print("Cleaned dataset saved to:")
print(PROCESSED_FILE)
