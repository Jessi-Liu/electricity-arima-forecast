# =============================================================================
# Time Series Analysis and Forecast of U.S. Electricity Consumption (1920-1970)
# Box-Jenkins ARIMA workflow in R (self-contained, data embedded).
#
# HOW TO RUN IN RSTUDIO:
#   Just click "Source" (top-right of the editor).
#   All PNG figures and result files are saved into the SAME FOLDER as this
#   script, so they are easy to find. The Console prints the exact folder
#   path at the start and lists every file created at the end.
#
# First run will auto-install 'forecast' and 'tseries' if missing.
#
# Author: LIU RUIJIE
# =============================================================================

suppressPackageStartupMessages({
  if (!require(forecast)) install.packages("forecast")
  if (!require(tseries))  install.packages("tseries")
  library(forecast)
  library(tseries)
})

# --- Locate this script's folder (robust for RStudio "Source") ---------------
get_script_dir <- function() {
  # 1) Works when run via Rscript
  args <- commandArgs(trailingOnly = FALSE)
  f <- sub("^--file=", "", args[grep("^--file=", args)])
  if (length(f)) return(dirname(normalizePath(f)))
  # 2) Works when clicking "Source" in RStudio
  if (!is.null(sys.frames()[[1]]$ofile))
    return(dirname(normalizePath(sys.frames()[[1]]$ofile)))
  # 3) RStudio API fallback
  if (requireNamespace("rstudioapi", quietly = TRUE) &&
      rstudioapi::isAvailable()) {
    p <- rstudioapi::getSourceEditorContext()$path
    if (nzchar(p)) return(dirname(normalizePath(p)))
  }
  # 4) Last resort: current working directory
  getwd()
}

out_dir <- get_script_dir()
cat("\n>>> Figures and results will be saved to:\n    ", out_dir, "\n\n")

# --- 1. Data (embedded: U.S. electricity consumption, millions of kWh) -------
electricity <- c(57125, 53656, 61816, 72113, 76651, 85513, 95164, 102404,
                 109150, 117914, 115783, 110467, 100353, 103682, 111508, 120124,
                 137366, 147941, 143375, 162921, 181706, 210389, 235477, 270215,
                 283718, 275028, 276044, 313926, 343410, 351831, 396346, 442046,
                 472071, 522419, 553727, 633078, 689352, 719957, 728070, 798858,
                 848723, 883749, 947018, 1011515, 1085696, 1157442, 1250536,
                 1317001, 1435398, 1553829, 1641731)
elec      <- ts(electricity, start = 1920, frequency = 1)
log_elec  <- log(elec)
dlog_elec <- diff(log_elec)

# --- 2. Stationarity testing (ADF + KPSS confirmatory pairing) ---------------
# Note: "p-value greater/smaller than printed" warnings are NORMAL here;
# they just mean the true p-value is outside the test's lookup table.
sink(file.path(out_dir, "stationarity_R.txt"))
cat("ADF - level\n");  print(adf.test(elec))
cat("\nADF - log\n");  print(adf.test(log_elec))
cat("\nADF - dlog\n"); print(adf.test(dlog_elec))
cat("\nKPSS - log\n");  print(kpss.test(log_elec))
cat("\nKPSS - dlog\n"); print(kpss.test(dlog_elec))
sink()

png(file.path(out_dir, "R_01_exploratory.png"), 1200, 800)
par(mfrow = c(2, 2))
plot(elec, main = "Original series", ylab = "Millions kWh")
plot(log_elec, main = "Log series")
plot(dlog_elec, main = "First difference of log"); abline(h = 0, lty = 2)
Acf(dlog_elec, main = "ACF of diff(log)")
dev.off()

png(file.path(out_dir, "R_02_acf_pacf.png"), 1200, 450)
par(mfrow = c(1, 2))
Acf(dlog_elec, main = "ACF diff(log)")
Pacf(dlog_elec, main = "PACF diff(log)")
dev.off()

# --- 3. Candidate model pool + comparison ------------------------------------
AICc_calc <- function(fit) {
  k <- length(coef(fit)); n <- length(residuals(fit))
  AIC(fit) + (2 * k * (k + 1)) / (n - k - 1)
}

pool <- list(
  "ARIMA(0,1,0)"       = Arima(log_elec, order = c(0,1,0)),
  "ARIMA(0,1,0)+drift" = Arima(log_elec, order = c(0,1,0), include.drift = TRUE),
  "ARIMA(0,1,1)"       = Arima(log_elec, order = c(0,1,1)),
  "ARIMA(0,1,2)"       = Arima(log_elec, order = c(0,1,2)),
  "ARIMA(1,1,0)"       = Arima(log_elec, order = c(1,1,0)),
  "ARIMA(1,1,1)"       = Arima(log_elec, order = c(1,1,1)),
  "ARIMA(1,1,2)"       = Arima(log_elec, order = c(1,1,2)),
  "ARIMA(2,1,0)"       = Arima(log_elec, order = c(2,1,0)),
  "ARIMA(2,1,1)"       = Arima(log_elec, order = c(2,1,1)),
  "ARIMA(2,1,2)"       = Arima(log_elec, order = c(2,1,2)),
  "ARIMA(0,2,1)"       = Arima(log_elec, order = c(0,2,1)),
  "ARIMA(0,2,2)"       = Arima(log_elec, order = c(0,2,2)),
  "ARIMA(1,2,1)"       = Arima(log_elec, order = c(1,2,1))
)

comp <- data.frame(Model = names(pool),
                   AIC  = sapply(pool, AIC),
                   AICc = sapply(pool, AICc_calc),
                   BIC  = sapply(pool, BIC),
                   row.names = NULL)
comp <- comp[order(comp$AICc), ]
write.csv(comp, file.path(out_dir, "model_comparison_R.csv"), row.names = FALSE)

png(file.path(out_dir, "R_05_model_comparison.png"), 1000, 600)
ord  <- comp[order(comp$AICc, decreasing = TRUE), ]
cols <- ifelse(ord$Model == "ARIMA(0,1,0)+drift", "firebrick", "steelblue4")
par(mar = c(5, 10, 4, 2))
barplot(ord$AICc, names.arg = ord$Model, horiz = TRUE, las = 1,
        col = cols, xlab = "AICc (lower is better)",
        main = "Model comparison by AICc (selected model in red)")
dev.off()

# --- 4. Final model: ARIMA(0,1,0)+drift, diagnostics -------------------------
best <- pool[["ARIMA(0,1,0)+drift"]]

png(file.path(out_dir, "R_03_residual_diagnostics.png"), 1200, 800)
checkresiduals(best)
dev.off()

lb <- Box.test(residuals(best), lag = 10, type = "Ljung-Box")
sink(file.path(out_dir, "ljung_box_R.txt"))
print(lb)
cat(if (lb$p.value > 0.05) "\nResiduals are white noise -> model adequate.\n"
    else "\nResiduals show structure -> revisit model.\n")
sink()

# --- 5. Out-of-sample validation (train 1920-1967, test 1968-1970) -----------
train  <- window(log_elec, end = 1967)
test   <- window(log_elec, start = 1968)
fit_tr <- Arima(train, order = c(0,1,0), include.drift = TRUE)
fc_val <- forecast(fit_tr, h = 3)
sink(file.path(out_dir, "validation_R.txt"))
print(accuracy(fc_val, test))
sink()

png(file.path(out_dir, "R_07_validation.png"), 1100, 600)
plot(fc_val, main = "Out-of-sample validation: ARIMA(0,1,0)+drift",
     xlab = "Year", ylab = "log(Millions kWh)")
lines(test, col = "black", lwd = 2)
legend("topleft", legend = c("Actual (test)", "Forecast"),
       col = c("black", "blue"), lty = 1, lwd = 2)
dev.off()

# --- 6. Final 3-year forecast (log-scale plot, R default) --------------------
fc  <- forecast(best, h = 3, level = c(80, 95))
out <- data.frame(Year = 1971:1973,
                  Forecast = exp(as.numeric(fc$mean)),
                  Lo95 = exp(fc$lower[, "95%"]),
                  Hi95 = exp(fc$upper[, "95%"]))
write.csv(out, file.path(out_dir, "forecast_R.csv"), row.names = FALSE)

png(file.path(out_dir, "R_04_final_forecast_log.png"), 1100, 600)
plot(fc, main = "ARIMA(0,1,0)+drift, 3-year forecast (log scale)",
     xlab = "Year", ylab = "log(Millions kWh)")
dev.off()

# --- 6b. Final forecast on the ORIGINAL scale (colour, README-ready) ---------
yr_hist <- as.numeric(time(elec))      # 1920..1970
y_hist  <- as.numeric(elec)
yr_fc   <- 1971:1973
mean_lv <- out$Forecast
lo95_lv <- out$Lo95
hi95_lv <- out$Hi95

png(file.path(out_dir, "R_06_final_forecast_level.png"), 1100, 650)
par(mar = c(5, 6, 4, 2))
plot(yr_hist, y_hist, type = "l", lwd = 2, col = "#1f4e79",
     xlim = c(1920, 1973), ylim = c(0, max(hi95_lv) * 1.05),
     xlab = "Year", ylab = "Electricity (millions of kWh)",
     main = "U.S. Electricity Consumption: ARIMA(0,1,0)+drift, 3-year forecast")
# 95% interval as a shaded band
polygon(c(yr_fc, rev(yr_fc)), c(lo95_lv, rev(hi95_lv)),
        col = rgb(192/255, 57/255, 43/255, 0.18), border = NA)
lines(yr_fc, mean_lv, col = "#c0392b", lwd = 2)
points(yr_fc, mean_lv, col = "#c0392b", pch = 19, cex = 1.4)
abline(v = 1970, lty = 2, col = "grey50")
legend("topleft", bty = "n",
       legend = c("Historical", "Forecast", "95% interval"),
       col = c("#1f4e79", "#c0392b", rgb(192/255,57/255,43/255,0.4)),
       lwd = c(2, 2, 8), pch = c(NA, 19, NA))
dev.off()

# --- 7. Economic sanity check: drift vs historical CAGR ----------------------
cagr  <- (electricity[length(electricity)] / electricity[1])^(1/(length(electricity)-1)) - 1
drift <- exp(coef(best)[["drift"]]) - 1
sink(file.path(out_dir, "economic_check_R.txt"))
cat(sprintf("Historical CAGR 1920-1970 : %.2f%% / yr\n", cagr * 100))
cat(sprintf("Model drift (implied growth): %.2f%% / yr\n", drift * 100))
cat("\nThe fitted drift recovers the historical compound growth rate,\n")
cat("confirming the random-walk-with-drift captures the long-run trend.\n")
sink()

# --- 8. Console summary ------------------------------------------------------
cat("\n========================================================\n")
cat("DONE. All files saved to:\n  ", out_dir, "\n")
cat("========================================================\n")
cat("Files created:\n")
print(list.files(out_dir, pattern = "R_.*\\.png|.*_R\\.(txt|csv)"))
cat("\nTop 5 models by AICc:\n"); print(head(comp, 5))
cat(sprintf("\nLjung-Box p-value: %.4f (>0.05 = white noise)\n", lb$p.value))
cat(sprintf("Historical CAGR: %.2f%%  |  Model drift: %.2f%%\n", cagr*100, drift*100))
cat("\n3-year forecast (millions kWh):\n"); print(out)
