# Quantitative Risk Dashboard

## 📊 Project Overview

Enterprise-grade risk monitoring system with real-time analytics, VaR calculations, Greeks monitoring, and strategy selection.

## ✅ Features

- **VaR Calculation**: Historical, parametric, Monte Carlo with backtesting
- **Greeks**: Delta, Gamma, Vega, Theta, Rho aggregation
- **Sharpe Ratio**: Statistical significance with bootstrapped CIs
- **Correlation Analysis**: Clustering and breakdown detection
- **Capacity Estimation**: Market impact models
- **Drawdown Analysis**: CDaR, ulcer index, limits
- **Regime Detection**: Volatility, trend, correlation regimes
- **Real-time Dashboard**: Auto-refresh, alerts, role-based views

## 🚀 Quick Start

```bash
# Install dependencies
pip install -r requirements.txt

# Run the dashboard
cd frontend
streamlit run streamlit_app.py
```

## 📸 Screenshots

### Main Dashboard

![Main Dashboard](screenshots/dashboard-main.png)

### Correlation Heatmap

![Correlation Heatmap](screenshots/correlation-heatmap.png)

### Drawdown Analysis

![Drawdown Analysis](screenshots/drawdown-chart.png)
