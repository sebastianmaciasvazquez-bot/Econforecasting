
# ARIMAX

from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from statsmodels.tsa.arima.model import ARIMA
from statsmodels.stats.diagnostic import acorr_ljungbox
from statsmodels.stats.outliers_influence import (
    variance_inflation_factor
)
from statsmodels.tools.tools import add_constant
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error
)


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

df = (
    df.sort_values("date")
    .set_index("date")
    .asfreq("MS")
)


df["exchange_rate_change"] = (
    df["exchange_rate"].diff()
)


df["D_inflation_diff_lag2"] = (
    df["inflation_diff_lag2"].diff()
)


exog_variables = [
    "D_inflation_diff_lag2",
    "interest_diff_lag2"
]



train = df.loc[
    "2005-01-01":"2021-12-01"
].copy()

test = df.loc[
    "2022-01-01":"2024-12-01"
].copy()

train = train.dropna(
    subset=["exchange_rate_change"] + exog_variables
)

assert len(train) == 203
assert len(test) == 36

assert not test[
    ["exchange_rate_change"] + exog_variables
].isna().any().any()

y_train = train["exchange_rate_change"]
X_train = train[exog_variables]

print("\nSAMPLE INFORMATION")
print("-" * 50)
print("Effective training observations:", len(train))
print("Testing observations:", len(test))


#  multicollinearity check



X_vif = add_constant(X_train)

vif = pd.DataFrame({
    "variable": X_vif.columns,
    "VIF": [
        variance_inflation_factor(X_vif.values, i)
        for i in range(X_vif.shape[1])
    ]
})

vif = vif.loc[vif["variable"] != "const"]

print("\nVARIANCE INFLATION FACTORS")
print(vif.round(4).to_string(index=False))

vif.to_csv(
    TABLES / "arimax_vif.csv",
    index=False
)


# ARIMAX model

model = ARIMA(
    y_train,
    exog=X_train,
    order=(2, 0, 0),
    trend="n"
)

results = model.fit()

print("\nARIMAX ESTIMATION RESULTS")
print("-" * 50)
print(results.summary())

if not results.mle_retvals.get("converged", False):
    raise RuntimeError(
        "Model estimation did not converge."
    )

with open(
    TABLES / "arimax_model_summary.txt",
    "w",
    encoding="utf-8"
) as file:
    file.write(results.summary().as_text())



confidence_intervals = results.conf_int()

coefficients = pd.DataFrame({
    "variable": results.params.index,
    "coefficient": results.params.values,
    "standard_error": results.bse.values,
    "z_statistic": results.tvalues.values,
    "p_value": results.pvalues.values,
    "lower_95": confidence_intervals.iloc[:, 0].values,
    "upper_95": confidence_intervals.iloc[:, 1].values
})

print("\nESTIMATED COEFFICIENTS")
print(coefficients.round(4).to_string(index=False))

coefficients.to_csv(
    TABLES / "arimax_coefficients.csv",
    index=False
)

print("\nMODEL INFORMATION")
print("AIC:", round(results.aic, 4))
print("BIC:", round(results.bic, 4))


#  Residual diagnostic test


residuals = results.resid.dropna()

ljung_box = acorr_ljungbox(
    residuals,
    lags=[12, 24],
    model_df=2,
    return_df=True
)

ljung_box.index.name = "lag"

print("\nLJUNG-BOX RESIDUAL TEST")
print(ljung_box.round(4).to_string())

ljung_box.to_csv(
    TABLES / "arimax_residual_tests.csv"
)

# plot.

fig = results.plot_diagnostics(
    figsize=(12, 8)
)

fig.suptitle(
    "ARIMAX Residual Diagnostics",
    fontsize=16
)

fig.tight_layout(rect=[0, 0, 1, 0.95])

fig.savefig(
    FIGURES / "arimax_residuals.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)


# Rolling one-month-ahead forecasts

current_model = results

previous_actual = df.loc[
    "2021-12-01", "exchange_rate"
]

forecast_records = []

for date in test.index:



    X_next = test.loc[
        [date], exog_variables
    ]

    prediction = current_model.get_forecast(
        steps=1,
        exog=X_next
    )

    predicted_change = (
        prediction.predicted_mean.iloc[0]
    )

    interval = prediction.conf_int(alpha=0.05)

    

    predicted_level = (
        previous_actual + predicted_change
    )

    lower_bound = (
        previous_actual + interval.iloc[0, 0]
    )

    upper_bound = (
        previous_actual + interval.iloc[0, 1]
    )

    actual_level = test.loc[
        date, "exchange_rate"
    ]

    forecast_records.append({
        "date": date,
        "actual": actual_level,
        "forecast": predicted_level,
        "lower_95": lower_bound,
        "upper_95": upper_bound,
        "error": actual_level - predicted_level
    })

    

    actual_change = test.loc[
        [date], "exchange_rate_change"
    ]

    current_model = current_model.append(
        actual_change,
        exog=X_next,
        refit=False
    )

    previous_actual = actual_level

forecasts = pd.DataFrame(forecast_records)

forecasts.to_csv(
    TABLES / "arimax_forecasts.csv",
    index=False
)


# Forecast accuracy


actual = forecasts["actual"]
predicted = forecasts["forecast"]

mae = mean_absolute_error(
    actual, predicted
)

rmse = np.sqrt(
    mean_squared_error(actual, predicted)
)

mape = np.mean(
    np.abs((actual - predicted) / actual)
) * 100

inside_interval = (
    (actual >= forecasts["lower_95"]) &
    (actual <= forecasts["upper_95"])
)

coverage = inside_interval.mean() * 100

average_interval_width = (
    forecasts["upper_95"] -
    forecasts["lower_95"]
).mean()

metrics = pd.DataFrame([{
    "model": "ARIMAX",
    "MAE": mae,
    "RMSE": rmse,
    "MAPE": mape,
    "Coverage_95": coverage,
    "Average_interval_width": average_interval_width,
    "Observations": len(forecasts)
}])

print("\nARIMAX FORECAST PERFORMANCE")
print("-" * 50)
print(metrics.round(4).to_string(index=False))

metrics.to_csv(
    TABLES / "arimax_metrics.csv",
    index=False
)


# Plot out-of-sample forecasts


fig, ax = plt.subplots(figsize=(13, 6))

ax.plot(
    forecasts["date"],
    forecasts["actual"],
    color="black",
    linewidth=2,
    label="Actual exchange rate"
)

ax.plot(
    forecasts["date"],
    forecasts["forecast"],
    color="darkorange",
    linewidth=2,
    linestyle="--",
    label="ARIMAX forecast"
)

ax.fill_between(
    forecasts["date"],
    forecasts["lower_95"],
    forecasts["upper_95"],
    color="orange",
    alpha=0.20,
    label="95% prediction interval"
)

ax.set_title(
    "ARIMAX: One-Month-Ahead USD/MXN Forecasts",
    fontsize=15
)

ax.set_xlabel("Date")
ax.set_ylabel("Mexican pesos per U.S. dollar")

ax.legend()
ax.grid(alpha=0.25)

plt.tight_layout()

plt.savefig(
    FIGURES / "arimax_forecasts.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()


print("\nARIMAX estimation completed successfully.")
print("Tables saved to:", TABLES)
print("Figures saved to:", FIGURES)
