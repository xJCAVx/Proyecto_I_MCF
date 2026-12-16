# Market Risk Analysis — VaR & Expected Shortfall

Interactive dashboard that evaluates **risk and return metrics for equities**, computing **Value at Risk (VaR)** and **Expected Shortfall (ES)** by several methods and backtesting their accuracy.

**Live demo:** https://proyecto-mcf.streamlit.app/

![alt text](image.png)

![alt text](image-1.png)

![alt text](image-2.png)

![alt text](image-3.png)

## Features

- **Data & diagnostics** — Pulls daily prices (via `yfinance`) for a set of tech equities (GOOGL, AMZN, META, NFLX, TSLA) since 2010, computes daily returns, and reports the mean daily return, skewness and kurtosis of the return distribution.
- **VaR & ES, four methods** — Parametric Normal, parametric Student-t, Historical, and Monte Carlo, each at the 95%, 97.5% and 99% confidence levels.
- **Rolling-window risk (252 days)** — VaR and ES recomputed on a 252-day moving window (historical and parametric), rolled day by day to track how risk evolves over time.
- **Backtesting** — Counts *violations* (realized loss exceeding the estimate) and compares the observed vs. expected exceedance rate at α = 5% and 1%, to assess how well-calibrated each estimate is.
- Interactive return-vs-VaR/ES plots and summary tables.

## Methodology notes

- Parametric VaR assumes a (zero-mean) Normal or Student-t return distribution; Historical VaR uses the empirical quantile of the return window; Monte Carlo simulates returns from a fitted Normal.
- Expected Shortfall is the average loss beyond the VaR threshold, estimated consistently with each method.

## Run locally

```bash
git clone https://github.com/xJCAVx/Proyecto_I_MCF.git
cd Proyecto_I_MCF
pip install streamlit pandas numpy scipy yfinance matplotlib plotly seaborn
streamlit run Proyecto_Streamlit.py
```
