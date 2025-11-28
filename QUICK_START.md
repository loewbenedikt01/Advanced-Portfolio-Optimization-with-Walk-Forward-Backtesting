# Quick Start Guide

Get up and running in 5 minutes.

## Installation

```bash
git clone https://github.com/yourusername/portfolio-optimization.git
cd portfolio-optimization
pip install -r requirements.txt
```

## Run the App

```bash
streamlit run Portfolio_optimization.py
```

Your browser should automatically open to `http://localhost:8501`

## First Analysis: S&P 500 Components

### Step 1: Enter Tickers
In the sidebar, enter a few mega-cap stocks to start:
```
AAPL MSFT GOOGL AMZN NVDA
```

### Step 2: Set Date Range
- Start: 2 years ago
- End: Today

### Step 3: Run Analysis
- Select "Max Sharpe" optimization
- Click "Run Analysis"

### Step 4: Review Results
- Check the allocation pie chart
- Note the Sharpe ratio (higher = better risk-adjusted returns)
- Compare portfolio volatility to individual stocks

## Exploring More

### Monte Carlo Simulation
Enable "Run Monte Carlo Simulation" to see:
- Range of possible outcomes (5th to 95th percentile)
- Probability of different return scenarios
- Worst-case drawdown probabilities

### Walk-Forward Backtest
Enable "Run Walk-Forward Backtest" to:
- Test performance on out-of-sample data
- Account for realistic trading costs
- See how strategy performs across market cycles
- Set training window to 1 year for quicker results

### Different Optimization Methods
Try each method with the same portfolio:
1. **Max Sharpe**: Best risk-adjusted returns
2. **Min Volatility**: Most conservative (lowest risk)
3. **Risk Parity**: Equal risk from each asset
4. **HRP**: Machine learning approach (more stable)

Compare results to understand trade-offs.

## Tips for Best Results

- **Start small**: 5-10 assets are easier to interpret than 50
- **Use longer history**: 2-3 years minimum for reliable correlations
- **Check the charts**: Visualizations often reveal more than numbers
- **Compare methods**: Each optimization has strengths and weaknesses
- **Add constraints**: Set min/max position sizes for realistic portfolios

## Common Use Cases

### Conservative Portfolio
- 60% stocks / 40% bonds
- Use Min Volatility optimization
- Set max position 15%

### Growth Portfolio
- Diversified mega-cap + growth
- Use Max Sharpe optimization
- Run walk-forward backtest

### Factor-Based
- Mix of value, growth, and quality stocks
- Use HRP (handles correlations better)
- Compare Risk Parity allocation

## Troubleshooting

**"Stock not found"**
- Verify ticker is correct (e.g., GOOG not GOOGLE)
- Check it's available on Yahoo Finance

**"Optimization failed"**
- Try reducing the number of assets
- Increase historical period
- Check for stocks with incomplete history

**Slow performance**
- Reduce number of stocks
- Disable Monte Carlo for quicker results
- Reduce simulation count (5000 vs 10000)

## Next Steps

1. Read the full README.md for methodology details
2. Explore the "About" sections in the app for deeper explanations
3. Try the Black-Litterman model with your own market views
4. Experiment with leverage analysis for portfolio scaling

## Questions?

Check the GitHub issues or documentation for more help.

---

Happy optimizing!
