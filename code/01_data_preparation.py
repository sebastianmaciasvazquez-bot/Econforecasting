
# =============================================================================
# ECON 5371 - USD/MXN Exchange Rate Forecasting
# Script: 01_data_preparation.py
#
# Purpose:
# Clean and prepare historical monthly exchange rate data
# for econometric forecasting and business risk analysis.
#
# Input:
# data/raw/Rate_exchange.csv
#
# Output:
# data/clean/exchange_rate_clean.csv
# =============================================================================

# %%
import pandas as pd
from pathlib import Path




ROOT = Path(__file__).resolve().parents[1]

raw_path = ROOT / "data" / "raw" / "Rate_exchange.csv"
clean_path = ROOT / "data" / "clean" / "exchange_rate_clean.csv"



df = pd.read_csv(raw_path, parse_dates=["observation_date"])

print("Original dataset:")
print(df.head())



df = df.rename(columns={
    "observation_date": "date",
    "EXMXUS": "exchange_rate"
})

df = df.set_index("date")
df = df.sort_index()



if df.index.duplicated().any():
    raise ValueError("Duplicate dates detected.")

if not df.index.is_month_start.all():
    raise ValueError("Unexpected observation dates.")

df["exchange_rate"] = pd.to_numeric(
    df["exchange_rate"], errors="raise"
)


df = df.asfreq("MS")

print("\nMissing observations:")
print(df.isna().sum())

if df["exchange_rate"].isna().any():
    raise ValueError("Missing exchange rate observations.")

if (df["exchange_rate"] <= 0).any():
    raise ValueError("Invalid exchange rate values.")


print("\nSample characteristics:")
print("Observations:", len(df))
print("Start date:", df.index.min())
print("End date:", df.index.max())

print("\nDescriptive statistics:")
print(df.describe())



clean_path.parent.mkdir(parents=True, exist_ok=True)

df.to_csv(clean_path)

print("\nData preparation completed successfully.")
print("Clean dataset saved to:", clean_path)
