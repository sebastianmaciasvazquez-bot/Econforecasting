



import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from statsmodels.tsa.stattools import adfuller, kpss
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf


ROOT = Path(__file__).resolve().parents[1]

figures = ROOT / "output" / "figures"
tables = ROOT / "output" / "tables"

figures.mkdir(parents=True, exist_ok=True)
tables.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(
    ROOT / "data" / "clean" / "exchange_rate_clean.csv",
    parse_dates=["date"]
)

df = df.set_index("date").asfreq("MS")


train = df.loc[:"2021-12-01", "exchange_rate"]
test = df.loc["2022-01-01":, "exchange_rate"]

print("Training observations:", len(train))
print("Testing observations:", len(test))


#  Descriptive statistics


statistics = df["exchange_rate"].describe()

print("\nDescriptive statistics:")
print(statistics)

statistics.to_csv(tables / "descriptive_statistics.csv")


fig, ax = plt.subplots(figsize=(10, 4))

ax.plot(df.index, df["exchange_rate"],
        linewidth=1.6, label="Exchange rate")

ax.axvline(test.index[0], color="gray",
           linestyle="--", label="Testing period begins")

ax.set_title("Historical USD/MXN Exchange Rate")
ax.set_ylabel("Mexican Pesos per US Dollar")
ax.set_xlabel("Year")
ax.legend()

fig.tight_layout()
fig.savefig(figures / "exchange_rate_levels.png", dpi=300)
plt.close(fig)


# Unit root tests on the level series

adf_level = adfuller(train, autolag="AIC")
kpss_level = kpss(train, regression="c", nlags="auto")

print("\nStationarity tests - Levels")

print(f"ADF statistic: {adf_level[0]:.4f}")
print(f"ADF p-value: {adf_level[1]:.4f}")

print(f"KPSS statistic: {kpss_level[0]:.4f}")
print(f"KPSS p-value: {kpss_level[1]:.4f}")


# First differencing and stationarity tests

train_diff = train.diff().dropna()

adf_diff = adfuller(train_diff, autolag="AIC")
kpss_diff = kpss(train_diff, regression="c", nlags="auto")

print("\nStationarity tests - First differences")

print(f"ADF statistic: {adf_diff[0]:.4f}")
print(f"ADF p-value: {adf_diff[1]:.4f}")

print(f"KPSS statistic: {kpss_diff[0]:.4f}")
print(f"KPSS p-value: {kpss_diff[1]:.4f}")


results = pd.DataFrame({
    "Series": ["Levels", "Levels",
               "First differences", "First differences"],
    "Test": ["ADF", "KPSS", "ADF", "KPSS"],
    "Statistic": [adf_level[0], kpss_level[0],
                  adf_diff[0], kpss_diff[0]],
    "P_value": [adf_level[1], kpss_level[1],
                adf_diff[1], kpss_diff[1]]
})

results.to_csv(tables / "stationarity_tests.csv",
               index=False)



fig, ax = plt.subplots(figsize=(10, 4))

ax.plot(train_diff.index, train_diff, linewidth=1.2)

ax.axhline(0, color="gray", linestyle="--")

ax.set_title("Monthly Changes in the USD/MXN Exchange Rate")
ax.set_ylabel("Change in MXN per USD")
ax.set_xlabel("Year")

fig.tight_layout()
fig.savefig(figures / "exchange_rate_differences.png", dpi=300)
plt.close(fig)


#  ACF and PACF analysis


fig, axes = plt.subplots(1, 2, figsize=(12, 4))

plot_acf(train_diff, lags=24, ax=axes[0])
plot_pacf(train_diff, lags=24, ax=axes[1], method="ywm")

for ax in axes:
    for lag in [12, 24]:
        ax.axvline(lag, color="gray",
                   linestyle=":", linewidth=1)

fig.tight_layout()
fig.savefig(figures / "acf_pacf.png", dpi=300)
plt.close(fig)

print("\nExploratory analysis completed successfully.")
print("Figures saved to:", figures)
print("Tables saved to:", tables)
