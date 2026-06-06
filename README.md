# Forecasting U.S. Electricity Consumption (1920–1970)

A reproducible Box–Jenkins ARIMA study of annual U.S. electricity
consumption, implemented in **both R and Python** with cross-language
result agreement. The project covers the full workflow from stationarity
testing through model selection, diagnostics, out-of-sample validation,
and a three-year forecast with uncertainty intervals.

**Author:** LIU RUIJIE

---

## Problem

Given 51 annual observations of U.S. electricity consumption (1920–1970,
in millions of kWh), identify an appropriate ARIMA model and produce a
three-year-ahead forecast with prediction intervals. The series spans
infrastructure expansion, the Great Depression, the WWII industrial boom,
and post-war electrification — a strong, mostly monotone growth trend with
variance that increases over time.

## Approach

1. **Transform & difference** — log transform to stabilise variance, then
   difference to remove trend.
2. **Test stationarity** — ADF *and* KPSS (paired confirmatory testing).
3. **Identify order** — ACF/PACF of the differenced log series.
4. **Fit a candidate pool** — 13 ARIMA(p,d,q) specifications.
5. **Select** — compare on AIC / AICc / BIC, favouring parsimony.
6. **Diagnose** — residual ACF, Q–Q, Ljung–Box white-noise test.
7. **Validate** — single train/test split *and* rolling-origin CV.
8. **Forecast** — three years ahead with 80% / 95% intervals.

## Headline results

| Step | Result |
|---|---|
| Differencing | **d = 1** (ADF rejects unit root after one difference; KPSS agrees) |
| Best model (AICc) | **ARIMA(0,1,0) + drift** — AIC −144.06, AICc −143.55, BIC −140.24 |
| Residuals | White noise (Ljung–Box p = 0.10 > 0.05) |
| Rolling-origin CV | Best model MAPE **1.96%** (lowest in the pool) |
| Drift vs. economy | Implied growth **6.95%/yr = historical CAGR exactly** |
| 1971–1973 forecast | 1,755,777 → 1,877,745 → 2,008,187 (millions kWh) |

The chosen model is a **random walk with drift** on the log scale: simple,
interpretable, and it both wins on information criteria and produces the
lowest out-of-sample error. Its drift term recovers the historical
compound annual growth rate almost to the basis point — a satisfying link
between the statistical fit and the underlying economic reality.

### Final forecast
![Final forecast](figures/04_final_forecast.png)

### Model comparison & out-of-sample accuracy
![Model comparison](figures/05_model_comparison.png)
![CV comparison](figures/06_cv_comparison.png)

### Residual diagnostics
![Residual diagnostics](figures/03_residual_diagnostics.png)

### Exploratory series & ACF/PACF
![Exploratory](figures/01_exploratory.png)
![ACF / PACF](figures/02_acf_pacf.png)

---

## Design choices worth highlighting

- **Cross-language reproduction.** The full pipeline runs in both R
  (`forecast`/`tseries`) and Python (`statsmodels`); the two agree on
  test statistics, model ranking, and forecasts. Independent
  re-implementation in two ecosystems is itself a check on correctness.
- **ADF + KPSS confirmatory testing.** ADF at d=1 sits close to the 5%
  boundary, so it is paired with KPSS (whose null is the opposite —
  stationarity). Both tests agree on **d = 1**.
- **Rolling-origin cross-validation.** Rather than relying on one
  train/test split, the model is re-fit at every origin and scored on
  one-step-ahead error — a more honest accuracy estimate on a short
  series.
- **Economic interpretation.** The drift coefficient is compared against
  the realised CAGR, connecting the model parameter to a real-world
  quantity.

## Repository layout

```
data/        electricity.csv          clean tidy data (year, consumption)
python/      electricity_arima.py     full pipeline (statsmodels)
notebook/    electricity_arima.ipynb  interactive Jupyter version (inline plots)
R/           electricity_arima.R      full pipeline (forecast/tseries)
figures/     *.png                    generated plots
results/     *.csv, *.txt             generated tables & test outputs
```

## Reproduce

**Python** (3.9+):
```bash
pip install -r requirements.txt
python python/electricity_arima.py
```

**Jupyter notebook** (interactive, plots shown inline):
```bash
pip install -r requirements.txt
jupyter notebook notebook/electricity_arima.ipynb
```

**R** (4.0+):
```bash
Rscript R/electricity_arima.R
```
Or open `R/electricity_arima.R` in RStudio and click **Source**.

All three write figures and result files to disk; the R and Python scripts
save next to themselves, and the figures committed here were produced by
this code.

## Data

Annual U.S. electricity consumption, 1920–1970, in millions of kWh
(51 observations), provided as material in a graduate time series analysis
course. Its magnitude and trend are consistent with historical U.S.
electricity statistics such as the NBER Macrohistory Database and the
U.S. Energy Information Administration (EIA). The CSV is in `data/`; the R,
Python, and notebook versions also embed the series directly so they run
without any external file.

## Limitations

- Only 51 annual points — fine for a univariate ARIMA exercise, but too
  short for elaborate models; this is exactly why parsimony wins here.
- The data ends in 1970, so the forecast is illustrative rather than
  operational.
- A univariate model ignores drivers (population, GDP, prices) that a
  production forecast would incorporate.

## License

MIT — see [`LICENSE`](LICENSE).
