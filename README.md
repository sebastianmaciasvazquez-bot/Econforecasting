
# USD/MXN Exchange Rate Forecasting

### Economic Fundamentals and Forecasting Performance

**Author:** Sebastian Macias  
**Course:** ECON 5371 – Economic Forecasting  
**Institution:** The University of Texas at El Paso (UTEP)

---

## 1. Project Description

This project evaluates whether incorporating economic fundamentals improves USD/MXN exchange rate forecasts compared with models that rely exclusively on historical exchange rate observations.

The analysis compares three forecasting models:

- Random Walk
- ARIMA
- ARIMAX

The Random Walk serves as the benchmark, while the ARIMA model captures historical exchange rate dynamics. The ARIMAX model incorporates inflation and interest rate differentials.

### Research Question

Does incorporating inflation and interest rate differentials between Mexico and the United States improve USD/MXN exchange rate forecasts compared with models based exclusively on historical exchange rate observations?



## 2. Interactive Dashboard

The dashboard presents the historical data, stationarity tests, model estimation results, residual diagnostics, and forecasting performance.

[Access the Interactive Dashboard](https://sebastianmaciasvazquez-bot.github.io/Econforecasting/)

---

## 3. Data Sources

The analysis uses monthly observations from January 2005 through December 2024, resulting in a total of 240 observations.

The original datasets are stored in the `data/raw/` directory. 

| Variable | Source | Series |
|---|---|---|
| USD/MXN Exchange Rate | FRED | EXMXUS |
| Mexican Consumer Price Index | Banco de México | SP1 |
| U.S. Consumer Price Index | FRED | CPIAUCNS |
| Mexican Short-Term Interest Rate | FRED / OECD | IRSTCI01MXM156N |
| U.S. Short-Term Interest Rate | FRED / OECD | IRSTCI01USM156N |

### Data Access

- [USD/MXN Exchange Rate – FRED](https://fred.stlouisfed.org/series/EXMXUS)

- [Mexican Consumer Price Index – Banco de México](https://www.banxico.org.mx/SieInternet/)

- [U.S. Consumer Price Index – FRED](https://fred.stlouisfed.org/series/CPIAUCNS)

- [Mexican Short-Term Interest Rate – FRED](https://fred.stlouisfed.org/series/IRSTCI01MXM156N)

- [U.S. Short-Term Interest Rate – FRED](https://fred.stlouisfed.org/series/IRSTCI01USM156N)


## 4. Main Results

| Model | MAE | RMSE | MAPE | 95% Coverage |
|---|---:|---:|---:|---:|
| Random Walk | 0.3303 | 0.4504 | 1.7692% | 94.44% |
| ARIMA | 0.3792 | 0.5041 | 2.0279% | 94.44% |
| ARIMAX | 0.4076 | 0.5167 | 2.1815% | 94.44% |

The Random Walk achieved the lowest forecasting errors during the out-of-sample testing period.

The inclusion of inflation and interest rate differentials did not improve one-month-ahead point forecasting accuracy relative to the benchmark.

These findings suggest that more complex forecasting models do not necessarily provide more accurate short-term exchange rate predictions.

---

## 5. Software Requirements

The project was developed using Python and Positron. The interactive dashboard was created using Quarto and published through GitHub Pages.

### Software

- Python 3.11.18
- Positron
- Quarto
- Git
- GitHub Pages

### Libraries used

The main Python libraries used in this project include:

- pandas
- numpy
- matplotlib
- statsmodels
- scipy
- scikit-learn
- pmdarima
- tabulate
- IPython
- Jupyter
- ipykernel

The exact installed Python package are in the `requirements.txt` file located at the root of the repository.
---

## 6. Replication Instructions


### Clone the Repository

```bash
git clone https://github.com/sebastianmaciasvazquez-bot/Econforecasting.git
cd Econforecasting
```

### Create a Python Environment

Using Anaconda:

```bash
conda create -n econ5371 python=3.11.18
conda activate econ5371
```

### Install the Required Libraries

```bash
python -m pip install -r requirements.txt
```

### Prepare the Exchange Rate Data

```bash
python code/01_data_preparation.py
```
Output:

- `data/clean/exchange_rate_clean.csv`

### Conduct the Initial Time Series Analysis

```bash
python code/analisys.py
```

### Estimate the Random Walk Benchmark

```bash
python code/random_walk.py
```

Main outputs:

- `output/tables/random_walk_forecasts.csv`
- `output/tables/random_walk_metrics.csv`
- `output/figures/random_walk_forecasts.png`

### Estimate the ARIMA Model

```bash
python code/arima.py
```

Main outputs:

- `output/tables/arima_model_selection.csv`
- `output/tables/arima_coefficients.csv`
- `output/tables/arima_residual_tests.csv`
- `output/tables/arima_forecasts.csv`
- `output/tables/arima_metrics.csv`
- `output/figures/arima_forecasts.png`
- `output/figures/arima_residuals.png`


### Step 10: Estimate the ARIMAX Model

```bash
python code/arimax.py
```

Main outputs:

- `output/tables/arimax_coefficients.csv`
- `output/tables/arimax_residual_tests.csv`
- `output/tables/arimax_forecasts.csv`
- `output/tables/arimax_metrics.csv`
- `output/tables/arimax_vif.csv`
- `output/tables/arimax_model_summary.txt`
- `output/figures/arimax_forecasts.png`
- `output/figures/arimax_residuals.png`

### Step 11: Compare Forecasting Models

```bash
python code/model_comparison.py
```

Main outputs:

- `output/tables/model_comparison.csv`
- `output/tables/combined_forecasts.csv`
- `output/tables/diebold_mariano_tests.csv`
- `output/tables/business_risk_comparison.csv`
- `output/figures/model_forecast_comparison.png`
- `output/figures/forecast_accuracy_comparison.png`
- `output/figures/cumulative_forecast_errors.png`
- `output/figures/prediction_interval_comparison.png`

### Step 12: Render the Interactive Dashboard

```bash
quarto render dashboard/dashboard.qmd
```

To preview the dashboard locally:

```bash
quarto preview dashboard/dashboard.qmd
```

---


### 7 Folder Descriptions

| Folder or File | Description |
|---|---|
| `data/raw/` | Original, unmodified datasets obtained from official sources. |
| `data/clean/` | Cleaned and transformed datasets used in the analysis. |
| `code/` | Python scripts for data preparation, statistical analysis, model estimation, and forecast evaluation. |
| `output/figures/` | Graphs generated throughout the research process. |
| `output/tables/` | Statistical results, model coefficients, forecasts, and performance metrics. |
| `paper/` | Final research paper in PDF format. |
| `dashboard/` | Quarto dashboard source files, theme, and rendered dashboard. |
| `docs/` | Published dashboard files used by GitHub Pages. |
| `requirements.txt` | Python libraries and their installed versions. |
| `README.md` | Project description and replication instructions. |

---

## 8. Conclusion and Future Research

The findings indicate that incorporating inflation and interest rate differentials does not necessarily improve short-term USD/MXN exchange rate forecasts.

The Random Walk remains a competitive forecasting benchmark, outperforming both the ARIMA and ARIMAX models during the selected testing period.

Future research:

- Additional macroeconomic fundamentals.
- GARCH volatility forecasting models.
- Monte Carlo simulations.
- Longer forecasting horizons.
- Value at Risk and Expected Shortfall.
- Exchange rate hedging strategies.
- Alternative forecasting and machine learning models.





