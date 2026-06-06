"""
Time Series Analysis and Forecast of U.S. Electricity Consumption (1920-1970)
=============================================================================
Box-Jenkins ARIMA workflow in Python (self-contained, data embedded).

HOW TO RUN:
    pip install numpy pandas matplotlib statsmodels scipy
    python electricity_arima_py.py

All PNG figures and result files are saved into the SAME FOLDER as this
script, so they are easy to find. The console prints the folder path.

Author: LIU RUIJIE
"""

import os
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")          # save figures to file, no popup window needed
import matplotlib.pyplot as plt
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.stattools import adfuller, kpss, acf, pacf
from statsmodels.stats.diagnostic import acorr_ljungbox
from scipy import stats

warnings.filterwarnings("ignore")

# Save everything next to this script
OUT = os.path.dirname(os.path.abspath(__file__))
print(f"\n>>> Figures and results will be saved to:\n    {OUT}\n")

plt.rcParams.update({"figure.dpi": 110, "font.size": 11, "axes.grid": True,
                     "grid.alpha": 0.3, "figure.autolayout": True})

# --- 1. Data (embedded) ------------------------------------------------------
electricity = np.array([57125, 53656, 61816, 72113, 76651, 85513, 95164, 102404,
    109150, 117914, 115783, 110467, 100353, 103682, 111508, 120124, 137366,
    147941, 143375, 162921, 181706, 210389, 235477, 270215, 283718, 275028,
    276044, 313926, 343410, 351831, 396346, 442046, 472071, 522419, 553727,
    633078, 689352, 719957, 728070, 798858, 848723, 883749, 947018, 1011515,
    1085696, 1157442, 1250536, 1317001, 1435398, 1553829, 1641731], dtype=float)
years = np.arange(1920, 1971)
ly = np.log(electricity)
dly = np.diff(ly)
n = len(ly)


def aicc(res):
    k = res.df_model + 1
    return res.aic + (2 * k * (k + 1)) / (n - k - 1)


# --- 2. Stationarity (ADF + KPSS) --------------------------------------------
lines = ["Stationarity diagnostics", "=" * 50, "",
         "ADF (H0: unit root / non-stationary)"]
for name, s, reg in [("level", electricity, "ct"), ("log", ly, "ct"),
                     ("dlog", dly, "ct")]:
    stat, p = adfuller(s, maxlag=3, autolag=None, regression=reg)[:2]
    lines.append(f"  {name:6s}: stat={stat:8.4f}  p={p:.4f}")
lines += ["", "KPSS (H0: stationary)"]
for name, s in [("log", ly), ("dlog", dly)]:
    stat, p = kpss(s, regression="c", nlags="auto")[:2]
    lines.append(f"  {name:6s}: stat={stat:8.4f}  p={p:.4f}")
with open(os.path.join(OUT, "stationarity_py.txt"), "w") as f:
    f.write("\n".join(lines) + "\n")

# Exploratory plot
fig, ax = plt.subplots(2, 2, figsize=(12, 8))
ax[0, 0].plot(years, electricity, color="#1f4e79"); ax[0, 0].set_title("Original series")
ax[0, 0].set_ylabel("Millions kWh")
ax[0, 1].plot(years, ly, color="#1f4e79"); ax[0, 1].set_title("Log series")
ax[1, 0].plot(years[1:], dly, color="#1f4e79"); ax[1, 0].axhline(0, ls="--", color="grey")
ax[1, 0].set_title("First difference of log")
a = acf(dly, nlags=15); conf = 1.96 / np.sqrt(len(dly))
ax[1, 1].stem(range(len(a)), a); ax[1, 1].axhline(conf, ls="--", color="red")
ax[1, 1].axhline(-conf, ls="--", color="red"); ax[1, 1].set_title("ACF of diff(log)")
fig.savefig(os.path.join(OUT, "py_01_exploratory.png")); plt.close(fig)

fig, ax = plt.subplots(1, 2, figsize=(12, 4))
p_ = pacf(dly, nlags=15)
ax[0].stem(range(len(a)), a); ax[0].axhline(conf, ls="--", color="red")
ax[0].axhline(-conf, ls="--", color="red"); ax[0].set_title("ACF diff(log)")
ax[1].stem(range(len(p_)), p_); ax[1].axhline(conf, ls="--", color="red")
ax[1].axhline(-conf, ls="--", color="red"); ax[1].set_title("PACF diff(log)")
fig.savefig(os.path.join(OUT, "py_02_acf_pacf.png")); plt.close(fig)

# --- 3. Candidate pool + comparison ------------------------------------------
specs = [("ARIMA(0,1,0)", (0,1,0), "n"), ("ARIMA(0,1,0)+drift", (0,1,0), "t"),
         ("ARIMA(0,1,1)", (0,1,1), "n"), ("ARIMA(0,1,2)", (0,1,2), "n"),
         ("ARIMA(1,1,0)", (1,1,0), "n"), ("ARIMA(1,1,1)", (1,1,1), "n"),
         ("ARIMA(1,1,2)", (1,1,2), "n"), ("ARIMA(2,1,0)", (2,1,0), "n"),
         ("ARIMA(2,1,1)", (2,1,1), "n"), ("ARIMA(2,1,2)", (2,1,2), "n"),
         ("ARIMA(0,2,1)", (0,2,1), "n"), ("ARIMA(0,2,2)", (0,2,2), "n"),
         ("ARIMA(1,2,1)", (1,2,1), "n")]
rows, fits = [], {}
for name, order, trend in specs:
    r = ARIMA(ly, order=order, trend=trend).fit()
    fits[name] = r
    rows.append({"Model": name, "AIC": r.aic, "AICc": aicc(r), "BIC": r.bic})
comp = pd.DataFrame(rows).sort_values("AICc").reset_index(drop=True)
comp.to_csv(os.path.join(OUT, "model_comparison_py.csv"), index=False)

d = comp.sort_values("AICc", ascending=False)
colors = ["#c0392b" if m == "ARIMA(0,1,0)+drift" else "#1f4e79" for m in d["Model"]]
fig, ax = plt.subplots(figsize=(10, 6))
ax.barh(d["Model"], d["AICc"], color=colors)
ax.set_xlabel("AICc (lower is better)")
ax.set_title("Model comparison by AICc (selected model in red)")
fig.savefig(os.path.join(OUT, "py_05_model_comparison.png")); plt.close(fig)

# --- 4. Final model diagnostics ----------------------------------------------
best = fits["ARIMA(0,1,0)+drift"]
resid = best.resid[1:]
lb = acorr_ljungbox(resid, lags=[10], return_df=True)
with open(os.path.join(OUT, "ljung_box_py.txt"), "w") as f:
    f.write(lb.to_string() + "\n")
    v = "white noise -> adequate" if lb["lb_pvalue"].iloc[0] > 0.05 else "structure remains"
    f.write(f"\np={lb['lb_pvalue'].iloc[0]:.4f} -> {v}\n")

fig, ax = plt.subplots(2, 2, figsize=(12, 8))
ax[0, 0].plot(resid, color="#1f4e79"); ax[0, 0].axhline(0, ls="--", color="grey")
ax[0, 0].set_title("Residuals")
ar = acf(resid, nlags=15); cr = 1.96 / np.sqrt(len(resid))
ax[0, 1].stem(range(len(ar)), ar); ax[0, 1].axhline(cr, ls="--", color="red")
ax[0, 1].axhline(-cr, ls="--", color="red"); ax[0, 1].set_title("Residual ACF")
ax[1, 0].hist(resid, bins=12, color="#1f4e79", alpha=0.8); ax[1, 0].set_title("Histogram")
stats.probplot(resid, plot=ax[1, 1]); ax[1, 1].set_title("Q-Q plot")
fig.savefig(os.path.join(OUT, "py_03_residual_diagnostics.png")); plt.close(fig)

# --- 5. Final 3-year forecast (original scale, colour) -----------------------
fc = best.get_forecast(3)
mean_lv = np.exp(fc.predicted_mean)
ci = np.exp(fc.conf_int(alpha=0.05))
yr_fc = [1971, 1972, 1973]
out = pd.DataFrame({"Year": yr_fc, "Forecast": mean_lv,
                    "Lo95": ci[:, 0], "Hi95": ci[:, 1]})
out.to_csv(os.path.join(OUT, "forecast_py.csv"), index=False)

fig, ax = plt.subplots(figsize=(11, 6))
ax.plot(years, electricity, color="#1f4e79", lw=2, label="Historical")
ax.plot(yr_fc, mean_lv, "o-", color="#c0392b", lw=2, label="Forecast")
ax.fill_between(yr_fc, ci[:, 0], ci[:, 1], color="#c0392b", alpha=0.2, label="95% interval")
ax.axvline(1970, ls="--", color="grey")
ax.set_title("U.S. Electricity Consumption: ARIMA(0,1,0)+drift, 3-year forecast")
ax.set_xlabel("Year"); ax.set_ylabel("Millions kWh"); ax.legend()
fig.savefig(os.path.join(OUT, "py_04_final_forecast.png")); plt.close(fig)

# --- 6. Economic sanity check ------------------------------------------------
cagr = (electricity[-1] / electricity[0]) ** (1 / (n - 1)) - 1
drift = np.exp(best.params[0]) - 1
with open(os.path.join(OUT, "economic_check_py.txt"), "w") as f:
    f.write(f"Historical CAGR 1920-1970 : {cagr*100:.2f}% / yr\n")
    f.write(f"Model drift (implied growth): {drift*100:.2f}% / yr\n")

# --- 7. Console summary ------------------------------------------------------
print("=" * 56)
print("DONE. Files saved to:", OUT)
print("=" * 56)
print("\nTop 5 models by AICc:")
print(comp.head().to_string(index=False))
print(f"\nLjung-Box p-value: {lb['lb_pvalue'].iloc[0]:.4f} (>0.05 = white noise)")
print(f"Historical CAGR: {cagr*100:.2f}%  |  Model drift: {drift*100:.2f}%")
print("\n3-year forecast (millions kWh):")
print(out.to_string(index=False))
