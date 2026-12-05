

# Exploratory analysis of inflation and interest rate differentials before ARIMAX estimation.



from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from statsmodels.tsa.stattools import adfuller, kpss
from statsmodels.stats.outliers_influence import (
    variance_inflation_factor
)
from statsmodels.tools.tools import add_constant



ROOT = Path(__file__).resolve().parents[1]

DATA = ROOT / "data" / "clean"
FIGURES = ROOT / "output" / "figures"
TABLES = ROOT / "output" / "tables"

FIGURES.mkdir(parents=True, exist_ok=True)
TABLES.mkdir(parents=True, exist_ok=True)


df = pd.read_csv(
    DATA / "arimax_data.csv",
    parse_dates=["date"]
)

df = df.sort_values("date").set_index("date")


df["exchange_rate_change"] = (
    df["exchange_rate"].diff()
)


train = df.loc["2005-01-01":"2021-12-01"].copy()
test = df.loc["2022-01-01":"2024-12-01"].copy()

print("\nSAMPLE INFORMATION")
print("-" * 50)
print("Training observations:", len(train))
print("Testing observations:", len(test))

# Descriptive statistics

variables = [
    "exchange_rate",
    "exchange_rate_change",
    "inflation_mexico",
    "inflation_us",
    "interest_mexico",
    "interest_us",
    "inflation_diff",
    "interest_diff",
    "inflation_diff_lag2",
    "interest_diff_lag2"
]

statistics = train[variables].describe()

print("\nDESCRIPTIVE STATISTICS")
print(statistics.round(4).to_string())

statistics.to_csv(
    TABLES / "fundamentals_statistics.csv"
)


#  Economic fundamentals plot


fig, axes = plt.subplots(
    2, 2, figsize=(14, 9), sharex=True
)

axes[0, 0].plot(
    train.index, train["inflation_mexico"],
    label="Mexico", color="green"
)

axes[0, 0].plot(
    train.index, train["inflation_us"],
    label="United States", color="royalblue"
)

axes[0, 0].set_title("Annual Inflation Rates")
axes[0, 0].set_ylabel("Percent")
axes[0, 0].legend()

axes[0, 1].plot(
    train.index, train["interest_mexico"],
    label="Mexico", color="green"
)

axes[0, 1].plot(
    train.index, train["interest_us"],
    label="United States", color="royalblue"
)

axes[0, 1].set_title("Interbank Interest Rates")
axes[0, 1].set_ylabel("Percent")
axes[0, 1].legend()

axes[1, 0].plot(
    train.index, train["inflation_diff"],
    color="darkorange"
)

axes[1, 0].set_title("Inflation Differential")
axes[1, 0].set_ylabel("Percentage points")
axes[1, 0].axhline(0, color="black", linestyle="--")

axes[1, 1].plot(
    train.index, train["interest_diff"],
    color="purple"
)

axes[1, 1].set_title("Interest Rate Differential")
axes[1, 1].set_ylabel("Percentage points")
axes[1, 1].axhline(0, color="black", linestyle="--")

for ax in axes.flat:
    ax.grid(alpha=0.25)

fig.suptitle(
    "Economic Fundamentals: Mexico and United States",
    fontsize=16
)

plt.tight_layout()

plt.savefig(
    FIGURES / "economic_fundamentals.png",
    dpi=300, bbox_inches="tight"
)

plt.close()

# Stationarity tests

def stationarity_tests(series, name):
    """Return ADF and KPSS stationarity test results."""

    series = series.dropna()

    adf_result = adfuller(
        series, regression="c", autolag="AIC"
    )

    kpss_result = kpss(
        series, regression="c", nlags="auto"
    )

    return {
        "variable": name,
        "ADF_statistic": adf_result[0],
        "ADF_pvalue": adf_result[1],
        "KPSS_statistic": kpss_result[0],
        "KPSS_pvalue": kpss_result[1]
    }


results = []

test_variables = [
    "inflation_diff_lag2",
    "interest_diff_lag2"
]

for variable in test_variables:

    
    results.append(
        stationarity_tests(
            train[variable], variable
        )
    )

    
    results.append(
        stationarity_tests(
            train[variable].diff(),
            "D_" + variable
        )
    )

stationarity = pd.DataFrame(results)

print("\nSTATIONARITY TESTS")
print(stationarity.round(4).to_string(index=False))

stationarity.to_csv(
    TABLES / "fundamentals_stationarity.csv",
    index=False
)

# Correlation analysis

correlation_variables = [
    "exchange_rate_change",
    "inflation_diff_lag2",
    "interest_diff_lag2"
]

analysis_data = train[
    correlation_variables
].dropna()

correlation = analysis_data.corr()

print("\nCORRELATION MATRIX")
print(correlation.round(4).to_string())

correlation.to_csv(
    TABLES / "fundamentals_correlation.csv"
)

# heatmap.

labels = [
    "Exchange Rate Change",
    "Inflation Differential",
    "Interest Differential"
]

fig, ax = plt.subplots(figsize=(8, 6))

heatmap = ax.imshow(
    correlation,
    cmap="coolwarm",
    vmin=-1,
    vmax=1
)

ax.set_xticks(range(3))
ax.set_yticks(range(3))

ax.set_xticklabels(
    labels, rotation=25, ha="right"
)

ax.set_yticklabels(labels)

for i in range(3):
    for j in range(3):

        value = correlation.iloc[i, j]

        ax.text(
            j, i, f"{value:.3f}",
            ha="center", va="center",
            color="white" if abs(value) > 0.6
            else "black"
        )

fig.colorbar(heatmap)

ax.set_title("Correlation Matrix: Training Sample")

plt.tight_layout()

plt.savefig(
    FIGURES / "fundamentals_correlation.png",
    dpi=300, bbox_inches="tight"
)

plt.close()


# Scatterplots


fig, axes = plt.subplots(
    1, 2, figsize=(13, 5)
)

for ax, variable, label, color in zip(
    axes,
    test_variables,
    [
        "Lagged Inflation Differential",
        "Lagged Interest Differential"
    ],
    ["darkorange", "purple"]
):

    x = analysis_data[variable]
    y = analysis_data["exchange_rate_change"]

    ax.scatter(
        x, y, alpha=0.55, color=color
    )

    

    slope, intercept = np.polyfit(x, y, 1)

    x_line = np.linspace(x.min(), x.max(), 100)

    ax.plot(
        x_line,
        slope * x_line + intercept,
        color="black",
        linestyle="--"
    )

    ax.set_xlabel(label + " (pp)")
    ax.set_ylabel("Monthly Exchange Rate Change")
    ax.set_title(label)
    ax.grid(alpha=0.25)

plt.tight_layout()

plt.savefig(
    FIGURES / "fundamentals_scatterplots.png",
    dpi=300, bbox_inches="tight"
)

plt.close()


# Multicollinearity analysis


X = analysis_data[test_variables]


X = add_constant(X)

vif = pd.DataFrame({
    "variable": X.columns,
    "VIF": [
        variance_inflation_factor(X.values, i)
        for i in range(X.shape[1])
    ]
})

vif = vif.loc[vif["variable"] != "const"]

print("\nVARIANCE INFLATION FACTORS")
print(vif.round(4).to_string(index=False))

vif.to_csv(
    TABLES / "fundamentals_vif.csv",
    index=False
)


print("\nExploratory analysis completed successfully.")
print("Figures saved to:", FIGURES)
print("Tables saved to:", TABLES)
