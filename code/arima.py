

# arima.py
#
# Purpose:
# Identify, estimate, and evaluate an ARIMA forecasting model
# for the monthly USD/MXN exchange rate.


import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from pathlib import Path
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.stats.diagnostic import acorr_ljungbox
from statsmodels.graphics.tsaplots import plot_acf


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


# ARIMA model identification and selection

orders = [
    (0, 1, 0),
    (1, 1, 0),
    (2, 1, 0),
    (0, 1, 1),
    (0, 1, 2),
    (1, 1, 1),
    (1, 1, 2),
    (2, 1, 1),
    (2, 1, 2)
]

results = []
fitted_models = {}

for order in orders:

    try:

        model = ARIMA(
            train,
            order=order,
            trend="n"
        )

        fitted = model.fit()

        # Exclude models that fail
        if not fitted.mle_retvals.get("converged", True):
            print(f"ARIMA{order} did not converge.")
            continue

        results.append({
            "Model": f"ARIMA{order}",
            "p": order[0],
            "d": order[1],
            "q": order[2],
            "AIC": fitted.aic,
            "BIC": fitted.bic
        })

        fitted_models[order] = fitted

    except Exception as error:

        print(f"ARIMA{order} failed: {error}")

if not results:
    raise RuntimeError("No ARIMA model converged.")

selection = pd.DataFrame(results)

selection = selection.sort_values("AIC")

print("\nARIMA Model Selection:")
print(selection.to_string(index=False))

selection.to_csv(
    tables / "arima_model_selection.csv",
    index=False
)


#  Select and report the preferred model

best_row = selection.iloc[0]

best_order = (
    int(best_row["p"]),
    int(best_row["d"]),
    int(best_row["q"])
)

best_model = fitted_models[best_order]

print("\nSelected ARIMA model:", best_order)

print(best_model.summary())

confidence = best_model.conf_int()

coefficients = pd.DataFrame({
    "Coefficient": best_model.params,
    "Standard_Error": best_model.bse,
    "P_value": best_model.pvalues,
    "Lower_95": confidence.iloc[:, 0],
    "Upper_95": confidence.iloc[:, 1]
})

coefficients.to_csv(
    tables / "arima_coefficients.csv"
)

# Residual diagnostics

burn = max(1, best_model.loglikelihood_burn)

residuals = best_model.resid.iloc[burn:].dropna()

ljung_box = acorr_ljungbox(
    residuals,
    lags=[12, 24],
    model_df=best_order[0] + best_order[2],
    return_df=True
)

print("\nLjung-Box Residual Test:")
print(ljung_box)

ljung_box.to_csv(
    tables / "arima_residual_tests.csv"
)

# Plots

fig, axes = plt.subplots(2, 1, figsize=(10, 7))

axes[0].plot(residuals.index, residuals)

axes[0].axhline(
    0,
    color="gray",
    linestyle="--"
)

axes[0].set_title("ARIMA Model Residuals")
axes[0].set_ylabel("Residual")

plot_acf(
    residuals,
    lags=24,
    ax=axes[1]
)

axes[1].set_title("Autocorrelation of ARIMA Residuals")

fig.tight_layout()

fig.savefig(
    figures / "arima_residuals.png",
    dpi=300
)

plt.close(fig)

# One-month-ahead forecasts

current_model = best_model

forecast_results = []

for date, actual in test.items():

    prediction = current_model.get_forecast(steps=1)

    forecast = prediction.predicted_mean.iloc[0]

    interval = prediction.conf_int(alpha=0.05)

    lower = interval.iloc[0, 0]
    upper = interval.iloc[0, 1]

    forecast_results.append({
        "date": date,
        "Actual": actual,
        "Forecast": forecast,
        "Lower_95": lower,
        "Upper_95": upper
    })



    new_observation = test.loc[[date]]

    current_model = current_model.append(
        new_observation,
        refit=False
    )

forecasts = pd.DataFrame(forecast_results)

forecasts = forecasts.set_index("date")

forecasts["Error"] = (
    forecasts["Actual"] - forecasts["Forecast"]
)


# Forecasting performance

mae = np.mean(
    np.abs(forecasts["Error"])
)

rmse = np.sqrt(
    np.mean(forecasts["Error"] ** 2)
)

mape = np.mean(
    np.abs(forecasts["Error"] / forecasts["Actual"])
) * 100

coverage = np.mean(
    (forecasts["Actual"] >= forecasts["Lower_95"]) &
    (forecasts["Actual"] <= forecasts["Upper_95"])
) * 100

metrics = pd.DataFrame({
    "Model": [f"ARIMA{best_order}"],
    "Horizon": [1],
    "MAE": [mae],
    "RMSE": [rmse],
    "MAPE": [mape],
    "Coverage_95": [coverage]
})

print("\nARIMA Forecasting Results:")
print(metrics.to_string(index=False))


#  Exchange rates ploted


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
    label=f"ARIMA{best_order} forecast"
)

ax.fill_between(
    forecasts.index,
    forecasts["Lower_95"],
    forecasts["Upper_95"],
    color="royalblue",
    alpha=0.15,
    label="95% prediction interval"
)

ax.set_title("ARIMA: Out-of-Sample Forecasts")
ax.set_ylabel("Mexican Pesos per US Dollar")
ax.set_xlabel("Year")
ax.legend()

fig.tight_layout()

fig.savefig(
    figures / "arima_forecasts.png",
    dpi=300
)

plt.close(fig)


# Results

forecasts.to_csv(
    tables / "arima_forecasts.csv"
)

metrics.to_csv(
    tables / "arima_metrics.csv",
    index=False
)

print("\nARIMA analysis completed successfully.")
