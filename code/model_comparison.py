


from pathlib import Path
from itertools import combinations

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from scipy.stats import t
from statsmodels.stats.multitest import multipletests



ROOT = Path(__file__).resolve().parents[1]

TABLES = ROOT / "output" / "tables"
FIGURES = ROOT / "output" / "figures"

TABLES.mkdir(parents=True, exist_ok=True)
FIGURES.mkdir(parents=True, exist_ok=True)



def load_forecasts(filename, model_name):
    """Load and standardize a model's forecast results."""

    df = pd.read_csv(
        TABLES / filename,
    )
    df.columns = df.columns.str.strip().str.lower()

    df["date"] = pd.to_datetime(df["date"])
    
    df = df.sort_values("date")

    required = [
        "date", "actual", "forecast",
        "lower_95", "upper_95"
    ]

    if not set(required).issubset(df.columns):
        raise ValueError(
            f"Unexpected columns in {filename}: "
            f"{df.columns.tolist()}"
        )

    df = df[required].copy()

    assert not df.isna().any().any()
    assert not df["date"].duplicated().any()

    df["model"] = model_name

    df["error"] = (
        df["actual"] - df["forecast"]
    )

    df["absolute_error"] = df["error"].abs()

    df["squared_error"] = df["error"] ** 2

    df["absolute_percentage_error"] = (
        df["absolute_error"] /
        df["actual"].abs()
    ) * 100

    df["inside_interval"] = (
        (df["actual"] >= df["lower_95"]) &
        (df["actual"] <= df["upper_95"])
    )

    df["interval_width"] = (
        df["upper_95"] - df["lower_95"]
    )

    return df


random_walk = load_forecasts(
    "random_walk_forecasts.csv",
    "Random Walk"
)

arima = load_forecasts(
    "arima_forecasts.csv",
    "ARIMA"
)

arimax = load_forecasts(
    "arimax_forecasts.csv",
    "ARIMAX"
)

models = {
    "Random Walk": random_walk,
    "ARIMA": arima,
    "ARIMAX": arimax
}

colors = {
    "Random Walk": "seagreen",
    "ARIMA": "royalblue",
    "ARIMAX": "darkorange"
}


expected_dates = pd.date_range(
    "2022-01-01",
    "2024-12-01",
    freq="MS"
)

for name, df in models.items():

    assert len(df) == 36

    assert df["date"].tolist() == (
        expected_dates.tolist()
    )

    assert np.allclose(
        df["actual"],
        random_walk["actual"]
    )

    assert (
        df["lower_95"] <= df["upper_95"]
    ).all()

combined = pd.concat(
    models.values(),
    ignore_index=True
)

combined.to_csv(
    TABLES / "combined_forecasts.csv",
    index=False
)



records = []

for name, df in models.items():

    records.append({
        "Model": name,
        "MAE": df["absolute_error"].mean(),
        "RMSE": np.sqrt(
            df["squared_error"].mean()
        ),
        "MAPE": df[
            "absolute_percentage_error"
        ].mean(),
        "Mean_Error": df["error"].mean(),
        "Coverage_95": (
            df["inside_interval"].mean() * 100
        ),
        "Average_Interval_Width": (
            df["interval_width"].mean()
        ),
        "Observations": len(df)
    })

comparison = pd.DataFrame(records)


rw_mae = comparison.loc[
    comparison["Model"] == "Random Walk",
    "MAE"
].iloc[0]

rw_rmse = comparison.loc[
    comparison["Model"] == "Random Walk",
    "RMSE"
].iloc[0]

comparison["MAE_Improvement_Pct"] = (
    1 - comparison["MAE"] / rw_mae
) * 100

comparison["RMSE_Improvement_Pct"] = (
    1 - comparison["RMSE"] / rw_rmse
) * 100

comparison = comparison.sort_values("RMSE")

print("\nFINAL MODEL COMPARISON")
print("-" * 70)
print(comparison.round(4).to_string(index=False))

comparison.to_csv(
    TABLES / "model_comparison.csv",
    index=False
)


# Diebold-Mariano forecast test

def dm_test(errors_1, errors_2, loss="squared"):
    """
    Compare one-step-ahead forecast accuracy using
    the Diebold-Mariano test with the HLN correction.

    A negative statistic favors the first model.
    A positive statistic favors the second model.
    """

    e1 = np.asarray(errors_1, dtype=float)
    e2 = np.asarray(errors_2, dtype=float)

    if len(e1) != len(e2):
        raise ValueError("Forecast samples must match.")

    if loss == "squared":
        d = e1 ** 2 - e2 ** 2

    elif loss == "absolute":
        d = np.abs(e1) - np.abs(e2)

    else:
        raise ValueError("Unsupported loss function.")

    n = len(d)
    h = 1

    mean_d = np.mean(d)

    

    variance = np.mean((d - mean_d) ** 2)

    if variance <= 0:
        return np.nan, np.nan

    dm_stat = mean_d / np.sqrt(variance / n)

    

    correction = np.sqrt(
        (n + 1 - 2 * h + h * (h - 1) / n) / n
    )

    dm_adjusted = dm_stat * correction

    p_value = 2 * t.sf(
        abs(dm_adjusted),
        df=n - 1
    )

    return dm_adjusted, p_value


dm_records = []

for name1, name2 in combinations(models.keys(), 2):

    errors1 = models[name1]["error"]
    errors2 = models[name2]["error"]

    for loss in ["squared", "absolute"]:

        statistic, p_value = dm_test(
            errors1,
            errors2,
            loss=loss
        )

        dm_records.append({
            "Model_1": name1,
            "Model_2": name2,
            "Loss_Function": loss,
            "DM_Statistic": statistic,
            "P_Value": p_value
        })

dm_results = pd.DataFrame(dm_records)



dm_results["Adjusted_P_Value"] = np.nan

for loss in ["squared", "absolute"]:

    mask = (
        (dm_results["Loss_Function"] == loss) &
        dm_results["P_Value"].notna()
    )

    if mask.any():

        dm_results.loc[
            mask, "Adjusted_P_Value"
        ] = multipletests(
            dm_results.loc[mask, "P_Value"],
            method="holm"
        )[1]

print("\nDIEBOLD-MARIANO TESTS")
print("-" * 70)
print(dm_results.round(4).to_string(index=False))

dm_results.to_csv(
    TABLES / "diebold_mariano_tests.csv",
    index=False
)

# plot

fig, ax = plt.subplots(figsize=(14, 7))

ax.plot(
    random_walk["date"],
    random_walk["actual"],
    color="black",
    linewidth=2.5,
    label="Actual exchange rate"
)

for name, df in models.items():

    ax.plot(
        df["date"],
        df["forecast"],
        color=colors[name],
        linestyle="--",
        linewidth=1.8,
        label=name
    )

ax.set_title(
    "USD/MXN Forecast Comparison: 2022-2024",
    fontsize=16
)

ax.set_xlabel("Date")
ax.set_ylabel("Mexican pesos per U.S. dollar")

ax.legend()
ax.grid(alpha=0.25)

plt.tight_layout()

plt.savefig(
    FIGURES / "model_forecast_comparison.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()


# Accuracy metrics


fig, axes = plt.subplots(
    1, 3, figsize=(15, 5)
)

for ax, metric in zip(
    axes, ["MAE", "RMSE", "MAPE"]
):

    bars = ax.bar(
        comparison["Model"],
        comparison[metric],
        color=[
            colors[name]
            for name in comparison["Model"]
        ]
    )

    ax.bar_label(
        bars,
        fmt="%.4f",
        padding=4
    )

    ax.set_title(metric)

    ax.set_ylim(
        0, comparison[metric].max() * 1.20
    )

    ax.set_ylabel(
        "Percent" if metric == "MAPE"
        else "MXN per USD"
    )

    ax.tick_params(axis="x", rotation=15)
    ax.grid(axis="y", alpha=0.25)

fig.suptitle(
    "Out-of-Sample Forecast Accuracy",
    fontsize=16
)

plt.tight_layout()

plt.savefig(
    FIGURES / "forecast_accuracy_comparison.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()


# Cumulative forecast errors


fig, ax = plt.subplots(figsize=(13, 6))

for name, df in models.items():

    cumulative_error = (
        df["squared_error"].cumsum()
    )

    ax.plot(
        df["date"],
        cumulative_error,
        label=name,
        color=colors[name],
        linewidth=2
    )

ax.set_title(
    "Cumulative Squared Forecast Errors",
    fontsize=16
)

ax.set_xlabel("Date")
ax.set_ylabel("Cumulative squared error")

ax.legend()
ax.grid(alpha=0.25)

plt.tight_layout()

plt.savefig(
    FIGURES / "cumulative_forecast_errors.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()


fig, axes = plt.subplots(
    1, 2, figsize=(12, 5)
)

bar_colors = [
    colors[name]
    for name in comparison["Model"]
]

bars = axes[0].bar(
    comparison["Model"],
    comparison["Coverage_95"],
    color=bar_colors
)

axes[0].bar_label(bars, fmt="%.2f%%")

axes[0].axhline(
    95,
    color="black",
    linestyle="--",
    label="Nominal coverage"
)

axes[0].set_ylim(0, 105)
axes[0].set_title("95% Prediction Interval Coverage")
axes[0].set_ylabel("Percent")
axes[0].legend()

bars = axes[1].bar(
    comparison["Model"],
    comparison["Average_Interval_Width"],
    color=bar_colors
)

axes[1].bar_label(
    bars, fmt="%.3f", padding=4
)

axes[1].set_title("Average Prediction Interval Width")
axes[1].set_ylabel("MXN per USD")

axes[1].set_ylim(
    0,
    comparison["Average_Interval_Width"].max()
    * 1.20
)

for ax in axes:
    ax.grid(axis="y", alpha=0.25)

plt.tight_layout()

plt.savefig(
    FIGURES / "prediction_interval_comparison.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()


# Business risk analysis


payment_amounts = [
    10000,
    50000,
    100000,
    500000,
    1000000
]

business_records = []

for amount in payment_amounts:

    for name, df in models.items():

        budgeting_error = (
            df["error"] * amount
        )

        business_records.append({
            "Model": name,
            "Payment_USD": amount,
            "Average_Absolute_Error_MXN": (
                budgeting_error.abs().mean()
            ),
            "Maximum_Absolute_Error_MXN": (
                budgeting_error.abs().max()
            ),
            "Average_Budget_Shortfall_MXN": (
                budgeting_error.clip(lower=0).mean()
            ),
            "Average_Interval_Width_MXN": (
                df["interval_width"].mean() * amount
            )
        })

business_risk = pd.DataFrame(business_records)

print("\nBUSINESS RISK: $100,000 USD PAYMENT")
print("-" * 70)

print(
    business_risk.loc[
        business_risk["Payment_USD"] == 100000
    ].round(2).to_string(index=False)
)

business_risk.to_csv(
    TABLES / "business_risk_comparison.csv",
    index=False
)



print("\nModel comparison completed successfully.")
print("Tables saved to:", TABLES)
print("Figures saved to:", FIGURES)
