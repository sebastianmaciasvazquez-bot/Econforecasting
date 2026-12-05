
# =============================================================================
# ECON 5371 - USD/MXN Exchange Rate Forecasting
# Random_walk.py
#
# Purpose:
# Estimate a Random Walk benchmark 
# its out-of-sample forecasting performance.



import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path


# Load the cleaned dataset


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


# Divide the dataset

train = df.loc[:"2021-12-01", "exchange_rate"]
test = df.loc["2022-01-01":, "exchange_rate"]

print("Training observations:", len(train))
print("Testing observations:", len(test))


# Generate Random Walk forecasts

forecasts = pd.DataFrame(index=test.index)

forecasts["Actual"] = test

forecasts["Forecast"] = (
    df["exchange_rate"].shift(1).loc[test.index]
)

forecasts["Error"] = (
    forecasts["Actual"] - forecasts["Forecast"]
)


# Construct 95% prediction intervals

sigma = np.sqrt(np.mean(train.diff().dropna() ** 2))

forecasts["Lower_95"] = (
    forecasts["Forecast"] - 1.96 * sigma
)

forecasts["Upper_95"] = (
    forecasts["Forecast"] + 1.96 * sigma
)


# Evaluate forecasting performance

mae = np.mean(np.abs(forecasts["Error"]))

rmse = np.sqrt(np.mean(forecasts["Error"] ** 2))

mape = np.mean(
    np.abs(forecasts["Error"] / forecasts["Actual"])
) * 100

coverage = np.mean(
    (forecasts["Actual"] >= forecasts["Lower_95"]) &
    (forecasts["Actual"] <= forecasts["Upper_95"])
) * 100

metrics = pd.DataFrame({
    "Model": ["Random Walk"],
    "Horizon": [1],
    "MAE": [mae],
    "RMSE": [rmse],
    "MAPE": [mape],
    "Coverage_95": [coverage]
})

print("\nRandom Walk Forecasting Results:")
print(metrics.to_string(index=False))

print("\nEstimated shock standard deviation:")
print(round(sigma, 4))

print("\nFirst five forecasts:")
print(forecasts.head())


# Plot actual and forecasted exchange rates

fig, ax = plt.subplots(figsize=(11, 5))

ax.plot(
    forecasts.index,
    forecasts["Actual"],
    color="black",
    linewidth=1.8,
    label="Actual exchange rate"
)

ax.plot(
    forecasts.index,
    forecasts["Forecast"],
    color="royalblue",
    linestyle="--",
    linewidth=1.5,
    label="Random Walk forecast"
)

ax.fill_between(
    forecasts.index,
    forecasts["Lower_95"],
    forecasts["Upper_95"],
    color="royalblue",
    alpha=0.15,
    label="95% prediction interval"
)

ax.set_title("Random Walk: Out-of-Sample Forecasts")
ax.set_ylabel("Mexican Pesos per US Dollar")
ax.set_xlabel("Year")
ax.legend()

fig.tight_layout()

fig.savefig(
    figures / "random_walk_forecasts.png",
    dpi=300
)

plt.close(fig)

# Export results


forecasts.to_csv(
    tables / "random_walk_forecasts.csv"
)

metrics.to_csv(
    tables / "random_walk_metrics.csv",
    index=False
)

print("\nRandom Walk analysis completed successfully.")
