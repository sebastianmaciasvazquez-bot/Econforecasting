


# Clean, transform and merge economic fundamentals
 

from pathlib import Path
import pandas as pd
import csv




ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
CLEAN = ROOT / "data" / "clean"

CLEAN.mkdir(parents=True, exist_ok=True)


# Data cleaning functions


def load_fred(filename, series_id, variable_name):
    """Import a FRED series and standardize its columns."""

    df = pd.read_csv(RAW / filename)

    df = df.rename(columns={
        "observation_date": "date",
        series_id: variable_name
    })

    df["date"] = (
        pd.to_datetime(df["date"])
        .dt.to_period("M")
        .dt.to_timestamp()
    )

    df[variable_name] = pd.to_numeric(
        df[variable_name], errors="coerce"
    )

    return df[["date", variable_name]]


def load_mexican_cpi():
    """Extract the general CPI series SP1 from Banxico."""

    with open(
        RAW / "Mexican_CPI.csv",
        encoding="latin1",
        newline=""
    ) as file:
        rows = list(csv.reader(file))

    
    header = next(
        i for i, row in enumerate(rows)
        if row and row[0] == "Fecha" and "SP1" in row
    )

    df = pd.read_csv(
        RAW / "Mexican_CPI.csv",
        encoding="latin1",
        skiprows=header,
        usecols=["Fecha", "SP1"]
    )

    df = df.rename(columns={
        "Fecha": "date",
        "SP1": "cpi_mexico"
    })

    
    df["date"] = (
        pd.to_datetime(df["date"], format="%d/%m/%Y")
        .dt.to_period("M")
        .dt.to_timestamp()
    )

    df["cpi_mexico"] = pd.to_numeric(
        df["cpi_mexico"], errors="coerce"
    )

    return df



# Import the datasets


exchange = load_fred(
    "Rate_exchange.csv",
    "EXMXUS",
    "exchange_rate"
)

cpi_mexico = load_mexican_cpi()

cpi_us = load_fred(
    "US_CPI.csv",
    "CPIAUCNS",
    "cpi_us"
)

interest_mexico = load_fred(
    "Mexican_interest_Rate.csv",
    "IRSTCI01MXM156N",
    "interest_mexico"
)

interest_us = load_fred(
    "US_interest_rates.csv",
    "IRSTCI01USM156N",
    "interest_us"
)


# Merge


df = cpi_mexico.merge(
    cpi_us,
    on="date",
    how="outer",
    validate="one_to_one"
)

df = df.merge(
    interest_mexico,
    on="date",
    how="outer",
    validate="one_to_one"
)

df = df.merge(
    interest_us,
    on="date",
    how="outer",
    validate="one_to_one"
)

df = df.sort_values("date").set_index("date")



df = df.asfreq("MS")


# Annual inflation rates


df["inflation_mexico"] = (
    df["cpi_mexico"].pct_change(
        periods=12, fill_method=None
    ) * 100
)

df["inflation_us"] = (
    df["cpi_us"].pct_change(
        periods=12, fill_method=None
    ) * 100
)

# Economic differentials


df["inflation_diff"] = (
    df["inflation_mexico"] - df["inflation_us"]
)

df["interest_diff"] = (
    df["interest_mexico"] - df["interest_us"]
)

# lagged variables


df["inflation_diff_lag2"] = (
    df["inflation_diff"].shift(2)
)

df["interest_diff_lag2"] = (
    df["interest_diff"].shift(2)
)

df = df.reset_index()




df = exchange.merge(
    df,
    on="date",
    how="left",
    validate="one_to_one"
)


df = df.loc[
    (df["date"] >= "2005-01-01") &
    (df["date"] <= "2024-12-01")
].copy()

df = df.sort_values("date").reset_index(drop=True)


#  Final dataset


print("\nDATASET SUMMARY")
print("-" * 50)

print("Observations:", len(df))
print("Columns:", len(df.columns))
print("Start date:", df["date"].min())
print("End date:", df["date"].max())
print("Duplicate dates:", df["date"].duplicated().sum())

print("\nMissing values:")
print(df.isna().sum())

print("\nFirst five observations:")
print(df.head().to_string(index=False))

print("\nDescriptive statistics:")
print(df.describe().round(4).to_string())



expected_dates = pd.date_range(
    "2005-01-01",
    "2024-12-01",
    freq="MS"
)

assert df["date"].tolist() == expected_dates.tolist(), (
    "Unexpected dates or missing months."
)

assert not df.isna().any().any(), (
    "Missing values detected."
)


# Export 

output_file = CLEAN / "arimax_data.csv"

df.to_csv(output_file, index=False)

print("\nData preparation completed successfully.")
print("File saved to:", output_file)
