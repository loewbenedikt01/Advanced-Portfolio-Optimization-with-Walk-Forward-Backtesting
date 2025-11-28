# Portfolio Optimization Engine

A comprehensive portfolio optimization framework built with Streamlit that implements institutional-grade optimization strategies alongside advanced backtesting and risk analysis tools.

## Overview

This tool provides a practical implementation of modern portfolio theory with support for multiple optimization approaches commonly used in professional asset management. Whether you're researching mean-variance optimization, comparing diversification strategies, or running walk-forward backtests, this engine handles the heavy lifting.

## Features

### Optimization Methods
- **Max Sharpe Ratio**: Risk-adjusted return optimization
- **Minimum Volatility**: Conservative allocation focused on reducing portfolio variance
- **Risk Parity**: Allocates capital so each asset contributes equally to portfolio risk
- **Hierarchical Risk Parity (HRP)**: Machine learning clustering approach for more stable allocations
- **Maximum Diversification**: Maximizes the diversification ratio across assets
- **Black-Litterman Model**: Incorporates investor views into market-implied returns

### Advanced Analytics
- **Walk-Forward Backtesting**: Out-of-sample performance evaluation with configurable training windows and rebalancing frequencies
- **Monte Carlo Simulations**: Forward-looking risk assessment with thousands of simulated paths
- **Rolling Performance Analysis**: Track Sharpe ratio, volatility, and drawdowns over time
- **Leverage Analysis**: Model how leverage affects returns and risk to target specific volatility levels

### Practical Constraints
- Position size limits (minimum/maximum weights)
- Turnover constraints to limit trading costs
- Tax-aware optimization with capital gains tracking
- Transaction cost modeling
- Benchmark comparison and tracking error analysis

## Installation

### Requirements
- Python 3.8+
- pip

### Setup

```bash
git clone https://github.com/loewbenedikt01/advanced-portfolio-optimization-with-walk-forward-backtesting.git
cd portfolio-optimization
pip install -r requirements.txt
```

## Usage

Run the Streamlit application:

```bash
streamlit run Portfolio_optimization.py
```

The app will open at `http://localhost:8501`

### Basic Workflow

1. **Configure Your Portfolio**
   - Select stock tickers or upload a CSV file with ticker symbols
   - Set the historical analysis period (default: 3 years of data)
   - Choose your optimization objective (Max Sharpe, Min Volatility, etc.)

2. **View Results**
   - Expected return and volatility metrics
   - Sharpe ratio and other risk-adjusted metrics
   - Interactive allocation charts

3. **Run Advanced Analysis**
   - Enable Monte Carlo simulation to understand outcome distributions
   - Run walk-forward backtest to evaluate out-of-sample performance
   - Analyze rolling performance metrics to assess strategy stability

4. **Export & Iterate**
   - Download optimization results
   - Refine constraints and re-run analysis

## Key Concepts

### Walk-Forward Backtesting
Unlike traditional backtests that use all data to optimize, walk-forward analysis re-optimizes periodically using only past data. Each test period is truly out-of-sample, providing realistic performance estimates. Configurable parameters include:
- **Training window**: How much historical data to use for optimization
- **Rebalance frequency**: Monthly, quarterly, or annual rebalancing
- **Transaction costs**: Realistic bps-based trading costs

### Monte Carlo Analysis
Generates thousands of potential future portfolio paths based on historical return distributions and correlations. Outputs include percentile analysis (5th, 25th, 50th, 75th, 95th) and probability of loss calculations.

### Risk Parity
A growing methodology in institutional portfolio management. Rather than equal dollar allocation, risk parity allocates so each asset contributes equally to portfolio risk. Often requires leverage for bonds and lower-volatility assets to achieve equity-like returns.

### Hierarchical Risk Parity (HRP)
A machine learning approach that uses hierarchical clustering to identify asset relationships and build a dendrogram-based portfolio. Research shows HRP is more stable than mean-variance optimization across different market regimes.

## Code Structure

- `Portfolio_optimization.py` - Main Streamlit application
  - `fetch_stock_data()` - Yahoo Finance data retrieval
  - `optimize_portfolio()` - Core optimization dispatcher
  - `optimize_*()` - Individual optimization method implementations
  - `calculate_portfolio_metrics()` - Return/volatility/Sharpe calculations
  - `run_walk_forward_backtest()` - Out-of-sample testing engine
  - `run_monte_carlo()` - Monte Carlo simulation engine

## Data Sources

Stock price data is fetched from Yahoo Finance via the `yfinance` library. Historical data is available for most publicly traded equities.

## Performance Considerations

- Large portfolios (50+ assets) with walk-forward backtesting may take several minutes
- Monte Carlo with 10k+ simulations scales to ~30 seconds for typical portfolios
- Optimize for speed by reducing historical periods or disabling constraint checking where applicable

## Dependencies

See `requirements.txt` for full dependency list. Key packages:
- **streamlit**: Interactive web framework
- **yfinance**: Stock data retrieval
- **pandas & numpy**: Data manipulation and numerical computing
- **scipy**: Optimization and statistical functions
- **plotly**: Interactive visualization
- **scikit-learn**: Machine learning utilities

## Limitations & Disclaimers

- Historical data may not represent future market behavior
- Volatility and correlation estimates depend on lookback period
- Monte Carlo assumes returns follow historical distributions (black swan events unpredictable)
- Walk-forward analysis cannot account for regime changes or structural breaks
- Leverage modeling uses simplified assumptions (real margin rates vary)
- This tool is for educational and research purposes

## Interview Talking Points

- "Implemented walk-forward backtesting showing realistic out-of-sample performance"
- "Applied hierarchical clustering (dendrogram-based HRP) for more stable allocations"
- "Built risk parity analysis demonstrating institutional approaches to diversification"
- "Modeled leverage impact on risk-adjusted returns, relevant for hedge fund strategies"
- "Integrated Monte Carlo forward-looking simulation with rolling window validation"

## Future Enhancements

- [ ] Multi-factor model integration
- [ ] Regime detection and regime-specific optimization
- [ ] Real-time data updates and live portfolio tracking
- [ ] CSV export of detailed backtest results
- [ ] Support for options and fixed income securities
- [ ] Database integration for faster historical data caching

## License

MIT License - See LICENSE file for details

## Contact & Support

For questions, suggestions, or bug reports, please open an issue on GitHub.

---

**Note**: This tool is provided for educational purposes. Always conduct your own due diligence before making investment decisions. Past performance does not guarantee future results.
