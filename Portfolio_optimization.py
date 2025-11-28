import yfinance as yf
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from scipy.optimize import minimize
from scipy.cluster.hierarchy import linkage
from scipy.spatial.distance import squareform
import streamlit as st


def fetch_stock_data(tickers, start_date, end_date):
    """Fetch historical stock data"""
    data = yf.download(tickers, start=start_date, end=end_date)['Close']
    
    if isinstance(data, pd.Series):
        data = data.to_frame(tickers[0])
        
    returns = data.pct_change().dropna()
    return data, returns

def calculate_portfolio_metrics(weights, returns, risk_free_rate=0.02):
    """Calculate portfolio return, volatility, and Sharpe ratio"""
    weights = np.array(weights)
    portfolio_return = np.sum(returns.mean() * weights) * 252
    portfolio_std = np.sqrt(np.dot(weights.T, np.dot(returns.cov() * 252, weights)))
    
    if portfolio_std == 0:
        sharpe_ratio = np.inf if portfolio_return > risk_free_rate else -np.inf
    else:
        sharpe_ratio = (portfolio_return - risk_free_rate) / portfolio_std

    return {
        'return': portfolio_return,
        'volatility': portfolio_std,
        'sharpe_ratio': sharpe_ratio
    }


def optimize_portfolio(returns, method='Max Sharpe', risk_free_rate=0.02, target_return=None, 
                      views=None, view_confidences=None, constraints_dict=None):
    """Optimize portfolio weights using various methods with optional constraints"""
    n_assets = len(returns.columns)

    def neg_sharpe(weights):
        metrics = calculate_portfolio_metrics(weights, returns, risk_free_rate)
        return -metrics['sharpe_ratio'] 
    
    def portfolio_volatility(weights):
        metrics = calculate_portfolio_metrics(weights, returns, risk_free_rate)
        return metrics['volatility']
    
    def portfolio_return(weights):
        metrics = calculate_portfolio_metrics(weights, returns, risk_free_rate)
        return metrics['return']
    
    # Method-specific optimization
    if method == 'Risk Parity':
        return optimize_risk_parity(returns, constraints_dict)
    elif method == 'Hierarchical Risk Parity':
        return optimize_hrp(returns)
    elif method == 'Maximum Diversification':
        return optimize_max_diversification(returns, constraints_dict)
    elif method == 'Black-Litterman':
        return optimize_black_litterman(returns, risk_free_rate, views, view_confidences, constraints_dict)
    
    # Standard mean-variance optimization with constraints
    constraints = [{'type': 'eq', 'fun': lambda x: np.sum(x) - 1}]
    
    if target_return is not None:
        constraints.append({'type': 'eq', 'fun': lambda x: portfolio_return(x) - target_return})
        objective_func = portfolio_volatility
    elif method == 'Min Volatility':
        objective_func = portfolio_volatility
    else:  # Max Sharpe
        objective_func = neg_sharpe

    # Set up bounds with constraints
    if constraints_dict is not None:
        min_weight = constraints_dict.get('min_position', 0)
        max_weight = constraints_dict.get('max_position', 1)
        bounds = tuple((min_weight, max_weight) for _ in range(n_assets))
    else:
        bounds = tuple((0, 1) for _ in range(n_assets))
    
    initial_guess = n_assets * [1. / n_assets,]

    result = minimize(objective_func, initial_guess,
                      method='SLSQP', bounds=bounds,
                      constraints=constraints, options={'maxiter': 1000})
    
    return result.x if result.success else None


def optimize_risk_parity(returns, constraints_dict=None):
    """Risk Parity: Equal risk contribution from each asset"""
    n_assets = len(returns.columns)
    cov_matrix = returns.cov() * 252
    
    def risk_contribution(weights):
        weights = np.array(weights)
        portfolio_vol = np.sqrt(np.dot(weights.T, np.dot(cov_matrix, weights)))
        if portfolio_vol == 0:
            return np.zeros(n_assets)
        marginal_contrib = np.dot(cov_matrix, weights)
        risk_contrib = weights * marginal_contrib / portfolio_vol
        return risk_contrib
    
    def risk_parity_objective(weights):
        risk_contrib = risk_contribution(weights)
        target_risk = np.mean(risk_contrib)
        return np.sum((risk_contrib - target_risk) ** 2)
    
    constraints = ({'type': 'eq', 'fun': lambda x: np.sum(x) - 1})
    
    if constraints_dict is not None:
        min_weight = constraints_dict.get('min_position', 0.001)
        max_weight = constraints_dict.get('max_position', 1)
        bounds = tuple((min_weight, max_weight) for _ in range(n_assets))
    else:
        bounds = tuple((0.001, 1) for _ in range(n_assets))
    
    initial_guess = n_assets * [1. / n_assets,]
    
    result = minimize(risk_parity_objective, initial_guess,
                      method='SLSQP', bounds=bounds, constraints=constraints, options={'maxiter': 1000})
    
    return result.x if result.success else None


def optimize_max_diversification(returns, constraints_dict=None):
    """Maximum Diversification: Maximize diversification ratio"""
    n_assets = len(returns.columns)
    cov_matrix = returns.cov() * 252
    asset_vols = np.sqrt(np.diag(cov_matrix))
    
    def neg_diversification_ratio(weights):
        portfolio_vol = np.sqrt(np.dot(weights.T, np.dot(cov_matrix, weights)))
        weighted_vol = np.dot(weights, asset_vols)
        return -weighted_vol / portfolio_vol if portfolio_vol > 0 else 0
    
    constraints = ({'type': 'eq', 'fun': lambda x: np.sum(x) - 1})
    
    if constraints_dict is not None:
        min_weight = constraints_dict.get('min_position', 0)
        max_weight = constraints_dict.get('max_position', 1)
        bounds = tuple((min_weight, max_weight) for _ in range(n_assets))
    else:
        bounds = tuple((0, 1) for _ in range(n_assets))
    
    initial_guess = n_assets * [1. / n_assets,]
    
    result = minimize(neg_diversification_ratio, initial_guess,
                      method='SLSQP', bounds=bounds, constraints=constraints, options={'maxiter': 1000})
    
    return result.x if result.success else None


def optimize_black_litterman(returns, risk_free_rate=0.02, views=None, view_confidences=None, 
                            tau=0.05, constraints_dict=None):
    """Black-Litterman Model"""
    n_assets = len(returns.columns)
    market_weights = np.ones(n_assets) / n_assets
    cov_matrix = returns.cov() * 252
    risk_aversion = 2.5
    implied_returns = risk_aversion * np.dot(cov_matrix, market_weights)
    
    if views is None or len(views) == 0:
        expected_returns = implied_returns
    else:
        P = np.array([view['P'] for view in views])
        Q = np.array([view['Q'] for view in views])
        
        if view_confidences is None:
            Omega = np.diag([np.dot(p, np.dot(cov_matrix, p)) for p in P])
        else:
            Omega = np.diag(view_confidences)
        
        tau_cov = tau * cov_matrix
        inv_tau_cov = np.linalg.inv(tau_cov)
        inv_omega = np.linalg.inv(Omega)
        
        middle_term = np.linalg.inv(inv_tau_cov + P.T @ inv_omega @ P)
        expected_returns = middle_term @ (inv_tau_cov @ implied_returns + P.T @ inv_omega @ Q)
    
    def neg_sharpe_bl(weights):
        port_return = np.dot(weights, expected_returns)
        port_vol = np.sqrt(np.dot(weights.T, np.dot(cov_matrix, weights)))
        return -(port_return - risk_free_rate) / port_vol if port_vol > 0 else 0
    
    constraints = ({'type': 'eq', 'fun': lambda x: np.sum(x) - 1})
    
    if constraints_dict is not None:
        min_weight = constraints_dict.get('min_position', 0)
        max_weight = constraints_dict.get('max_position', 1)
        bounds = tuple((min_weight, max_weight) for _ in range(n_assets))
    else:
        bounds = tuple((0, 1) for _ in range(n_assets))
    
    initial_guess = market_weights
    
    result = minimize(neg_sharpe_bl, initial_guess,
                      method='SLSQP', bounds=bounds, constraints=constraints, options={'maxiter': 1000})
    
    return result.x if result.success else None


def optimize_hrp(returns):
    """Hierarchical Risk Parity using clustering"""
    cov_matrix = returns.cov()
    corr_matrix = returns.corr()
    
    dist_matrix = np.sqrt((1 - corr_matrix) / 2)
    linkage_matrix = linkage(squareform(dist_matrix.values), method='single')
    sorted_indices = _get_quasi_diag(linkage_matrix)
    weights = _recursive_bisection(cov_matrix.iloc[sorted_indices, sorted_indices])
    
    final_weights = np.zeros(len(returns.columns))
    for i, idx in enumerate(sorted_indices):
        final_weights[idx] = weights[i]
    
    return final_weights


def _get_quasi_diag(linkage_matrix):
    """Get quasi-diagonal order from linkage matrix"""
    n = linkage_matrix.shape[0] + 1
    sorted_indices = []
    
    def _traverse(node_id):
        if node_id < n:
            sorted_indices.append(node_id)
        else:
            left = int(linkage_matrix[node_id - n, 0])
            right = int(linkage_matrix[node_id - n, 1])
            _traverse(left)
            _traverse(right)
    
    _traverse(2 * n - 2)
    return sorted_indices


def _recursive_bisection(cov_matrix, weights=None):
    """Recursive bisection for HRP"""
    if weights is None:
        weights = np.ones(len(cov_matrix)) / len(cov_matrix)
    
    if len(cov_matrix) == 1:
        return weights
    
    mid = len(cov_matrix) // 2
    left_cov = cov_matrix.iloc[:mid, :mid]
    right_cov = cov_matrix.iloc[mid:, mid:]
    
    left_var = np.dot(weights[:mid], np.dot(left_cov, weights[:mid]))
    right_var = np.dot(weights[mid:], np.dot(right_cov, weights[mid:]))
    
    alpha = 1 - left_var / (left_var + right_var)
    
    weights[:mid] *= alpha
    weights[mid:] *= (1 - alpha)
    
    return weights


def calculate_turnover(old_weights, new_weights):
    """Calculate portfolio turnover (sum of absolute weight changes)"""
    return np.sum(np.abs(np.array(new_weights) - np.array(old_weights)))


def calculate_transaction_costs(turnover, cost_bps=10):
    """Calculate transaction costs based on turnover"""
    return turnover * (cost_bps / 10000)


def walk_forward_backtest(returns, method='Max Sharpe', risk_free_rate=0.02, 
                         training_window=252, rebalance_freq=63, transaction_cost_bps=10,
                         constraints_dict=None, tax_params=None, benchmark_returns=None):
    """
    Perform walk-forward analysis with realistic constraints
    
    Parameters:
    - training_window: Days to use for optimization (252 = 1 year)
    - rebalance_freq: Days between rebalances (63 = quarterly, 21 = monthly)
    - transaction_cost_bps: Transaction cost in basis points
    - constraints_dict: Dict with min_position, max_position, max_turnover
    - tax_params: Dict with short_term_rate, long_term_rate, holding_period
    - benchmark_returns: Series of benchmark returns for tracking error calc
    """
    n_assets = len(returns.columns)
    dates = returns.index
    
    # Storage for results
    portfolio_values = []
    weights_history = []
    rebalance_dates = []
    turnovers = []
    transaction_costs = []
    tax_costs = []
    realized_gains = []
    tracking_errors = []
    
    # Tax tracking
    if tax_params is not None:
        purchase_dates = {}  # Track when each position was acquired
        cost_basis = {}  # Track cost basis for each position
        for ticker in returns.columns:
            purchase_dates[ticker] = None
            cost_basis[ticker] = 0
    
    current_weights = np.ones(n_assets) / n_assets
    portfolio_value = 1.0
    
    start_idx = training_window
    
    for i in range(start_idx, len(returns)):
        current_date = dates[i]
        
        # Rebalance check
        if i == start_idx or (i - start_idx) % rebalance_freq == 0:
            train_returns = returns.iloc[i - training_window:i]
            
            try:
                new_weights = optimize_portfolio(train_returns, method, risk_free_rate, 
                                                constraints_dict=constraints_dict)
                if new_weights is None:
                    new_weights = current_weights
                    
                # Apply turnover constraint if specified
                if constraints_dict is not None and 'max_turnover' in constraints_dict:
                    turnover = calculate_turnover(current_weights, new_weights)
                    if turnover > constraints_dict['max_turnover']:
                        # Scale down weight changes to meet turnover constraint
                        weight_changes = new_weights - current_weights
                        scale_factor = constraints_dict['max_turnover'] / turnover
                        new_weights = current_weights + weight_changes * scale_factor
                        new_weights = new_weights / np.sum(new_weights)  # Renormalize
                        
            except:
                new_weights = current_weights
            
            turnover = calculate_turnover(current_weights, new_weights)
            cost = calculate_transaction_costs(turnover, transaction_cost_bps)
            
            # Calculate tax impact if enabled
            tax_cost = 0
            if tax_params is not None:
                for j, ticker in enumerate(returns.columns):
                    weight_change = new_weights[j] - current_weights[j]
                    
                    if weight_change < 0:  # Selling position
                        sell_amount = abs(weight_change) * portfolio_value
                        
                        if purchase_dates[ticker] is not None:
                            # Calculate holding period
                            days_held = (current_date - purchase_dates[ticker]).days
                            
                            # Calculate gain/loss
                            gain = sell_amount - cost_basis[ticker] * abs(weight_change) / current_weights[j]
                            
                            # Apply appropriate tax rate
                            if days_held < tax_params['holding_period']:
                                tax_on_gain = max(0, gain * tax_params['short_term_rate'])
                            else:
                                tax_on_gain = max(0, gain * tax_params['long_term_rate'])
                            
                            tax_cost += tax_on_gain / portfolio_value
                            
                            # Update cost basis
                            remaining_ratio = (current_weights[j] + weight_change) / current_weights[j]
                            cost_basis[ticker] *= max(0, remaining_ratio)
                    
                    elif weight_change > 0:  # Buying position
                        buy_amount = weight_change * portfolio_value
                        
                        # Update cost basis (weighted average)
                        old_value = current_weights[j] * portfolio_value
                        new_value = new_weights[j] * portfolio_value
                        
                        if new_value > 0:
                            if purchase_dates[ticker] is None:
                                cost_basis[ticker] = portfolio_value
                                purchase_dates[ticker] = current_date
                            else:
                                # Weighted average cost basis
                                cost_basis[ticker] = (cost_basis[ticker] * old_value + portfolio_value * buy_amount) / new_value
            
            turnovers.append(turnover)
            transaction_costs.append(cost)
            tax_costs.append(tax_cost)
            rebalance_dates.append(current_date)
            
            # Apply costs
            portfolio_value *= (1 - cost - tax_cost)
            
            current_weights = new_weights
            weights_history.append({'date': current_date, 'weights': new_weights.copy()})
        
        # Calculate daily return
        daily_return = np.dot(current_weights, returns.iloc[i])
        portfolio_value *= (1 + daily_return)
        portfolio_values.append({'date': current_date, 'value': portfolio_value})
        
        # Calculate tracking error if benchmark provided
        if benchmark_returns is not None and current_date in benchmark_returns.index:
            portfolio_ret = daily_return
            benchmark_ret = benchmark_returns.loc[current_date]
            tracking_errors.append(portfolio_ret - benchmark_ret)
        
        # Update weights based on market movements
        asset_returns = 1 + returns.iloc[i].values
        current_weights = current_weights * asset_returns
        current_weights = current_weights / np.sum(current_weights)
    
    results_df = pd.DataFrame(portfolio_values).set_index('date')
    weights_df = pd.DataFrame(weights_history)
    
    # Calculate tracking error stats if benchmark provided
    te_stats = None
    if len(tracking_errors) > 0:
        te_series = pd.Series(tracking_errors)
        te_stats = {
            'tracking_error': te_series.std() * np.sqrt(252),
            'information_ratio': (te_series.mean() * 252) / (te_series.std() * np.sqrt(252)) if te_series.std() > 0 else 0
        }
    
    return results_df, weights_df, rebalance_dates, turnovers, transaction_costs, tax_costs, te_stats


def calculate_backtest_metrics(portfolio_values, returns_series, risk_free_rate=0.02):
    """Calculate comprehensive backtest metrics"""
    portfolio_returns = portfolio_values.pct_change().dropna()
    
    # Basic metrics
    total_return = (portfolio_values.iloc[-1] / portfolio_values.iloc[0]) - 1
    annual_return = (1 + total_return) ** (252 / len(portfolio_returns)) - 1
    annual_vol = portfolio_returns.std() * np.sqrt(252)
    sharpe = (annual_return - risk_free_rate) / annual_vol if annual_vol > 0 else 0
    
    # Drawdown analysis
    cummax = portfolio_values.cummax()
    drawdown = (portfolio_values - cummax) / cummax
    max_drawdown = drawdown.min()
    
    # Recovery analysis
    drawdown_start = drawdown[drawdown == max_drawdown].index[0]
    underwater = drawdown[drawdown < 0]
    if len(underwater) > 0:
        max_dd_duration = underwater.groupby((underwater == 0).cumsum()).size().max()
    else:
        max_dd_duration = 0
    
    # Downside metrics
    negative_returns = portfolio_returns[portfolio_returns < 0]
    downside_std = negative_returns.std() * np.sqrt(252)
    sortino = (annual_return - risk_free_rate) / downside_std if downside_std > 0 else 0
    
    # Calmar ratio
    calmar = annual_return / abs(max_drawdown) if max_drawdown != 0 else 0
    
    # Win rate
    win_rate = len(portfolio_returns[portfolio_returns > 0]) / len(portfolio_returns)
    
    # Value at Risk (VaR) - 95% and 99% confidence
    var_95 = np.percentile(portfolio_returns, 5)
    var_99 = np.percentile(portfolio_returns, 1)
    
    # Conditional VaR (CVaR/Expected Shortfall)
    cvar_95 = portfolio_returns[portfolio_returns <= var_95].mean()
    cvar_99 = portfolio_returns[portfolio_returns <= var_99].mean()
    
    # Skewness and Kurtosis
    skewness = portfolio_returns.skew()
    kurtosis = portfolio_returns.kurtosis()
    
    return {
        'Total Return': total_return,
        'Annual Return': annual_return,
        'Annual Volatility': annual_vol,
        'Sharpe Ratio': sharpe,
        'Sortino Ratio': sortino,
        'Calmar Ratio': calmar,
        'Max Drawdown': max_drawdown,
        'Max DD Duration (days)': max_dd_duration,
        'Win Rate': win_rate,
        'VaR 95%': var_95,
        'VaR 99%': var_99,
        'CVaR 95%': cvar_95,
        'CVaR 99%': cvar_99,
        'Skewness': skewness,
        'Kurtosis': kurtosis
    }


@st.cache_data
def fetch_fama_french_factors(start_date, end_date):
    """Fetch Fama-French 3-factor data from Ken French's data library"""
    try:
        import pandas_datareader.data as web
        
        # Fetch FF3 factors from Ken French data library
        ff_factors = web.DataReader('F-F_Research_Data_Factors_daily', 'famafrench', start_date, end_date)[0]
        
        # Convert to decimal (data is in percentage)
        ff_factors = ff_factors / 100
        
        # Rename columns for clarity
        ff_factors.columns = ['MKT-RF', 'SMB', 'HML', 'RF']
        
        return ff_factors
    except Exception as e:
        st.warning(f"Could not fetch Fama-French factors: {e}")
        return None


def calculate_factor_exposures(portfolio_returns, ff_factors):
    """Calculate factor exposures using regression"""
    # Align dates
    common_dates = portfolio_returns.index.intersection(ff_factors.index)
    
    if len(common_dates) < 30:  # Need minimum data points
        return None
    
    portfolio_returns_aligned = portfolio_returns.loc[common_dates]
    ff_factors_aligned = ff_factors.loc[common_dates]
    
    # Calculate excess returns
    excess_returns = portfolio_returns_aligned - ff_factors_aligned['RF']
    
    # Prepare factor matrix
    X = ff_factors_aligned[['MKT-RF', 'SMB', 'HML']].values
    y = excess_returns.values
    
    # Add constant for alpha
    X_with_const = np.column_stack([np.ones(len(X)), X])
    
    # OLS regression
    try:
        from numpy.linalg import lstsq
        coeffs, residuals, rank, s = lstsq(X_with_const, y, rcond=None)
        
        alpha = coeffs[0]
        beta_mkt = coeffs[1]
        beta_smb = coeffs[2]
        beta_hml = coeffs[3]
        
        # Calculate R-squared
        y_pred = X_with_const @ coeffs
        ss_res = np.sum((y - y_pred) ** 2)
        ss_tot = np.sum((y - np.mean(y)) ** 2)
        r_squared = 1 - (ss_res / ss_tot) if ss_tot > 0 else 0
        
        # Annualize alpha
        alpha_annual = alpha * 252
        
        return {
            'Alpha': alpha_annual,
            'Beta (Market)': beta_mkt,
            'Beta (Size)': beta_smb,
            'Beta (Value)': beta_hml,
            'R-squared': r_squared,
            'Residual Vol': np.std(y - y_pred) * np.sqrt(252)
        }
    except Exception as e:
        st.warning(f"Factor regression failed: {e}")
        return None


def monte_carlo_simulation(returns, weights, num_simulations=10000, time_horizon=252, 
                          initial_value=1.0, risk_free_rate=0.02):
    """
    Run Monte Carlo simulations for portfolio future performance
    
    Parameters:
    - returns: Historical returns dataframe
    - weights: Portfolio weights
    - num_simulations: Number of paths to simulate
    - time_horizon: Days to simulate (252 = 1 year)
    - initial_value: Starting portfolio value
    """
    # Calculate portfolio statistics
    portfolio_returns = (returns * weights).sum(axis=1)
    mean_return = portfolio_returns.mean()
    std_return = portfolio_returns.std()
    
    # Covariance matrix for multivariate simulation (more accurate)
    cov_matrix = returns.cov()
    mean_returns = returns.mean()
    
    # Storage for simulation results
    simulation_results = np.zeros((time_horizon, num_simulations))
    final_values = np.zeros(num_simulations)
    
    # Run simulations
    for sim in range(num_simulations):
        # Simulate correlated asset returns using Cholesky decomposition
        random_returns = np.random.multivariate_normal(mean_returns, cov_matrix, time_horizon)
        
        # Calculate portfolio path
        portfolio_path = np.zeros(time_horizon)
        value = initial_value
        
        for day in range(time_horizon):
            daily_return = np.dot(weights, random_returns[day])
            value *= (1 + daily_return)
            portfolio_path[day] = value
        
        simulation_results[:, sim] = portfolio_path
        final_values[sim] = value
    
    # Calculate statistics
    percentiles = {
        '5th': np.percentile(final_values, 5),
        '25th': np.percentile(final_values, 25),
        '50th': np.percentile(final_values, 50),
        '75th': np.percentile(final_values, 75),
        '95th': np.percentile(final_values, 95)
    }
    
    # Probability of positive return
    prob_positive = np.sum(final_values > initial_value) / num_simulations
    
    # Expected return
    expected_final = np.mean(final_values)
    expected_return = (expected_final / initial_value) - 1
    
    # Value at Risk
    var_5 = percentiles['5th']
    prob_loss_20 = np.sum(final_values < initial_value * 0.8) / num_simulations
    prob_loss_50 = np.sum(final_values < initial_value * 0.5) / num_simulations
    
    return {
        'simulation_paths': simulation_results,
        'final_values': final_values,
        'percentiles': percentiles,
        'prob_positive': prob_positive,
        'expected_return': expected_return,
        'prob_loss_20': prob_loss_20,
        'prob_loss_50': prob_loss_50,
        'var_5': var_5
    }


def calculate_rolling_metrics(portfolio_values, window=252, risk_free_rate=0.02):
    """
    Calculate rolling performance metrics
    
    Parameters:
    - portfolio_values: Series of portfolio values
    - window: Rolling window size (252 = 1 year)
    """
    returns = portfolio_values.pct_change().dropna()
    
    rolling_return = returns.rolling(window).apply(lambda x: (1 + x).prod() ** (252/len(x)) - 1, raw=False)
    rolling_vol = returns.rolling(window).std() * np.sqrt(252)
    rolling_sharpe = (rolling_return - risk_free_rate) / rolling_vol
    
    # Rolling drawdown
    rolling_max = portfolio_values.rolling(window, min_periods=1).max()
    rolling_dd = (portfolio_values - rolling_max) / rolling_max
    
    # Rolling Sortino
    rolling_sortino = returns.rolling(window).apply(
        lambda x: (x.mean() * 252 - risk_free_rate) / (x[x < 0].std() * np.sqrt(252)) if len(x[x < 0]) > 0 else 0,
        raw=False
    )
    
    # Rolling win rate
    rolling_win_rate = returns.rolling(window).apply(lambda x: (x > 0).sum() / len(x), raw=False)
    
    return pd.DataFrame({
        'rolling_return': rolling_return,
        'rolling_volatility': rolling_vol,
        'rolling_sharpe': rolling_sharpe,
        'rolling_drawdown': rolling_dd,
        'rolling_sortino': rolling_sortino,
        'rolling_win_rate': rolling_win_rate
    })


def apply_leverage_to_portfolio(returns, target_volatility=0.10, risk_free_rate=0.02):
    """
    Apply leverage to target a specific volatility level
    
    Parameters:
    - returns: Portfolio returns
    - target_volatility: Target annual volatility (e.g., 0.10 = 10%)
    - risk_free_rate: Cost of leverage (simplified)
    
    Returns levered returns and leverage ratio
    """
    # Calculate current volatility
    current_vol = returns.std() * np.sqrt(252)
    
    # Calculate required leverage
    leverage_ratio = target_volatility / current_vol if current_vol > 0 else 1
    
    # Apply leverage (simplified - assumes can borrow at risk-free rate)
    levered_returns = returns * leverage_ratio - (leverage_ratio - 1) * (risk_free_rate / 252)
    
    # Calculate levered volatility
    levered_vol = levered_returns.std() * np.sqrt(252)
    
    return levered_returns, leverage_ratio, levered_vol


def calculate_leverage_statistics(returns, target_vol, risk_free_rate):
    """Calculate comprehensive leverage statistics"""
    levered_returns, leverage_ratio, actual_vol = apply_leverage_to_portfolio(
        returns, target_vol, risk_free_rate
    )
    
    # Performance metrics
    levered_annual_return = levered_returns.mean() * 252
    levered_sharpe = (levered_annual_return - risk_free_rate) / actual_vol if actual_vol > 0 else 0
    
    # Drawdown
    levered_cumulative = (1 + levered_returns).cumprod()
    levered_running_max = levered_cumulative.cummax()
    levered_drawdown = (levered_cumulative - levered_running_max) / levered_running_max
    max_levered_dd = levered_drawdown.min()
    
    return {
        'levered_returns': levered_returns,
        'leverage_ratio': leverage_ratio,
        'actual_volatility': actual_vol,
        'annual_return': levered_annual_return,
        'sharpe_ratio': levered_sharpe,
        'max_drawdown': max_levered_dd,
        'cumulative_returns': levered_cumulative
    }


def decompose_portfolio_risk(weights, returns, ff_factors):
    """Decompose portfolio risk into factor and idiosyncratic components"""
    # Calculate portfolio returns
    portfolio_returns = (returns * weights).sum(axis=1)
    
    # Get factor exposures
    exposures = calculate_factor_exposures(portfolio_returns, ff_factors)
    
    if exposures is None:
        return None
    
    # Align dates
    common_dates = portfolio_returns.index.intersection(ff_factors.index)
    portfolio_returns_aligned = portfolio_returns.loc[common_dates]
    ff_factors_aligned = ff_factors.loc[common_dates]
    
    # Calculate factor-driven returns
    excess_returns = portfolio_returns_aligned - ff_factors_aligned['RF']
    factor_returns = (exposures['Beta (Market)'] * ff_factors_aligned['MKT-RF'] + 
                     exposures['Beta (Size)'] * ff_factors_aligned['SMB'] + 
                     exposures['Beta (Value)'] * ff_factors_aligned['HML'])
    
    # Idiosyncratic returns
    idiosyncratic_returns = excess_returns - factor_returns
    
    # Calculate variance decomposition
    total_var = excess_returns.var() * 252
    factor_var = factor_returns.var() * 252
    idio_var = idiosyncratic_returns.var() * 252
    
    return {
        'Total Risk': np.sqrt(total_var),
        'Factor Risk': np.sqrt(factor_var),
        'Idiosyncratic Risk': np.sqrt(idio_var),
        'Factor Risk %': factor_var / total_var if total_var > 0 else 0,
        'Idiosyncratic Risk %': idio_var / total_var if total_var > 0 else 0
    }


def identify_market_regimes(returns, sp500_returns):
    """Identify market regimes based on S&P 500 performance"""
    regimes = []
    
    # Define major market events
    events = [
        ('2008 Financial Crisis', '2008-09-01', '2009-03-01', 'bear'),
        ('2009-2020 Bull Market', '2009-04-01', '2020-02-01', 'bull'),
        ('2020 COVID Crash', '2020-02-01', '2020-04-01', 'bear'),
        ('2020-2021 Recovery', '2020-04-01', '2022-01-01', 'bull'),
        ('2022 Bear Market', '2022-01-01', '2022-10-01', 'bear'),
        ('2023-2024 Recovery', '2022-10-01', '2024-12-31', 'bull'),
    ]
    
    for name, start, end, regime_type in events:
        start_date = pd.to_datetime(start)
        end_date = pd.to_datetime(end)
        
        if start_date >= returns.index.min() and end_date <= returns.index.max():
            period_returns = returns[start_date:end_date]
            if len(period_returns) > 0:
                regimes.append({
                    'name': name,
                    'start': start_date,
                    'end': end_date,
                    'type': regime_type,
                    'returns': period_returns
                })
    
    return regimes


def calculate_regime_performance(portfolio_values, regimes):
    """Calculate performance during different market regimes"""
    regime_stats = []
    
    for regime in regimes:
        period_values = portfolio_values[regime['start']:regime['end']]
        if len(period_values) > 1:
            period_return = (period_values.iloc[-1] / period_values.iloc[0]) - 1
            period_returns = period_values.pct_change().dropna()
            period_vol = period_returns.std() * np.sqrt(252) if len(period_returns) > 0 else 0
            
            regime_stats.append({
                'Regime': regime['name'],
                'Type': regime['type'],
                'Return': period_return,
                'Volatility': period_vol,
                'Days': len(period_values)
            })
    
    return pd.DataFrame(regime_stats)


st.set_page_config(page_title="Advanced Portfolio Optimization", layout="wide")
st.title("Advanced Portfolio Optimization with Walk-Forward Backtesting")

@st.cache_data
def get_stock_list():
    return ['AAPL', 'MSFT', 'GOOGL', 'AMZN', 'TSLA', 'META', 'NVDA', 'JPM', 'V', 'JNJ',
            'WMT', 'PG', 'UNH', 'MA', 'HD', 'BAC', 'XOM', 'PFE', 'KO', 'CSCO',
            'NFLX', 'DIS', 'INTC', 'CMCSA', 'VZ', 'ADBE', 'CRM', 'NKE', 'MRK', 'ABT',
            'TMO', 'CVX', 'LLY', 'ABBV', 'ORCL', 'AVGO', 'ACN', 'COST', 'DHR', 'NEE']

with st.sidebar:
    st.header("Portfolio Configuration")
    tickers = st.multiselect("Select Stocks (min 20 recommended)", 
                             options=get_stock_list(),
                             default=['AAPL', 'MSFT', 'GOOGL', 'AMZN', 'JPM', 'WMT', 'PG', 'UNH', 'MA', 'HD',
                                     'BAC', 'XOM', 'PFE', 'KO', 'CSCO', 'NFLX', 'DIS', 'INTC', 'VZ', 'ADBE'])
    
    # Extended date range for better backtesting
    start_date = st.date_input("Start Date", pd.to_datetime("2007-01-01"))
    end_date = st.date_input("End Date", datetime.today().date())

    risk_free_rate = st.slider("Risk-Free Rate (%)", 0.0, 5.0, 2.0, 0.1) / 100.0

    st.subheader("Optimization Method")
    optimization_method = st.selectbox("Select Method",
                                     ["Max Sharpe", 
                                      "Min Volatility",
                                      "Risk Parity",
                                      "Hierarchical Risk Parity",
                                      "Maximum Diversification"])
    
    st.subheader("Portfolio Constraints")
    use_constraints = st.checkbox("Apply Position Constraints", value=False)
    
    constraints_dict = None
    if use_constraints:
        col1, col2 = st.columns(2)
        with col1:
            min_position = st.slider("Min Position Size (%)", 0, 20, 0, 1) / 100
        with col2:
            max_position = st.slider("Max Position Size (%)", 10, 100, 30, 5) / 100
        
        max_turnover = st.slider("Max Turnover per Rebalance (%)", 10, 200, 100, 10) / 100
        
        constraints_dict = {
            'min_position': min_position,
            'max_position': max_position,
            'max_turnover': max_turnover
        }
        
        st.caption(f"Positions: {min_position:.1%} to {max_position:.0%}, Max turnover: {max_turnover:.0%}")
    
    st.subheader("Tax Settings")
    apply_taxes = st.checkbox("Apply Tax Drag", value=False)
    
    tax_params = None
    if apply_taxes:
        st.caption("Simulate tax impact on returns")
        short_term_rate = st.slider("Short-Term Cap Gains Tax (%)", 0, 50, 35, 1) / 100
        long_term_rate = st.slider("Long-Term Cap Gains Tax (%)", 0, 30, 20, 1) / 100
        holding_period = st.slider("Long-Term Holding Period (days)", 180, 730, 365, 30)
        
        tax_params = {
            'short_term_rate': short_term_rate,
            'long_term_rate': long_term_rate,
            'holding_period': holding_period
        }
        
        st.caption(f"ST: {short_term_rate:.0%}, LT: {long_term_rate:.0%} (after {holding_period} days)")
    
    st.subheader("Benchmark Comparison")
    benchmark_ticker = st.selectbox("Select Benchmark", 
                                    ["None", "^GSPC (S&P 500)", "^DJI (Dow Jones)", "^IXIC (Nasdaq)"],
                                    index=1)
    
    st.subheader("Backtesting Parameters")
    run_backtest = st.checkbox("Run Walk-Forward Backtest", value=True)
    
    if run_backtest:
        training_window = st.select_slider("Training Window", 
                                          options=[126, 252, 504, 756],
                                          value=252,
                                          format_func=lambda x: f"{x//252} year(s)")
        
        rebalance_freq = st.select_slider("Rebalance Frequency",
                                         options=[21, 63, 126, 252],
                                         value=63,
                                         format_func=lambda x: {21: "Monthly", 63: "Quarterly", 
                                                               126: "Semi-Annual", 252: "Annual"}[x])
        
        transaction_cost_bps = st.slider("Transaction Cost (bps)", 0, 50, 10, 5)
    
    st.subheader("Advanced Analytics")
    enable_monte_carlo = st.checkbox("Run Monte Carlo Simulation", value=False)
    enable_rolling_analysis = st.checkbox("Show Rolling Performance", value=False)
    enable_leverage = st.checkbox("Leverage Analysis", value=False)
    
    if enable_monte_carlo:
        mc_simulations = st.slider("Monte Carlo Simulations", 1000, 50000, 10000, 1000)
        mc_horizon = st.select_slider("Simulation Horizon",
                                      options=[63, 126, 252, 504, 756],
                                      value=252,
                                      format_func=lambda x: {63: "3 months", 126: "6 months", 
                                                            252: "1 year", 504: "2 years", 756: "3 years"}[x])
    
    if enable_leverage:
        target_volatility = st.slider("Target Volatility (%)", 5, 30, 12, 1) / 100
    
    compare_methods = st.checkbox("Compare Methods", value=False)
    
    run_button = st.button("Run Analysis", type="primary")

if run_button:
    if not tickers:
        st.warning("Please select at least one stock ticker")
    elif start_date >= end_date:
        st.warning("Start date must be before end date")
    else:
        try:
            with st.spinner("Fetching historical data..."):
                data, returns = fetch_stock_data(tickers, start_date, end_date)
                
                # Fetch benchmark if selected
                benchmark_returns = None
                benchmark_data = None
                if benchmark_ticker != "None":
                    benchmark_symbol = benchmark_ticker.split()[0]
                    benchmark_data, benchmark_returns_df = fetch_stock_data([benchmark_symbol], start_date, end_date)
                    if not benchmark_returns_df.empty:
                        benchmark_returns = benchmark_returns_df.iloc[:, 0]
            
            if returns.empty:
                st.error("Could not fetch valid data for the selected tickers/dates")
            else:
                if run_backtest:
                    st.header("Walk-Forward Backtest Results")
                    
                    with st.spinner(f"Running walk-forward backtest for {optimization_method}..."):
                        portfolio_df, weights_df, rebal_dates, turnovers, trans_costs, tax_costs_list, te_stats = walk_forward_backtest(
                            returns, optimization_method, risk_free_rate, 
                            training_window, rebalance_freq, transaction_cost_bps,
                            constraints_dict, tax_params, benchmark_returns
                        )
                        
                        # Calculate benchmark (equal weight, buy & hold)
                        equal_weights = np.ones(len(tickers)) / len(tickers)
                        benchmark_values = (1 + (returns * equal_weights).sum(axis=1)).cumprod()
                        benchmark_df = benchmark_values.to_frame('value')
                        benchmark_df = benchmark_df[benchmark_df.index >= portfolio_df.index[0]]
                        
                        # Calculate metrics
                        strategy_metrics = calculate_backtest_metrics(
                            portfolio_df['value'], returns, risk_free_rate
                        )
                        benchmark_metrics = calculate_backtest_metrics(
                            benchmark_df['value'], returns, risk_free_rate
                        )
                        
                        # Calculate market benchmark metrics if available
                        market_benchmark_metrics = None
                        if benchmark_returns is not None:
                            benchmark_values_market = (1 + benchmark_returns).cumprod()
                            benchmark_market_df = benchmark_values_market.to_frame('value')
                            benchmark_market_df = benchmark_market_df[benchmark_market_df.index >= portfolio_df.index[0]]
                            market_benchmark_metrics = calculate_backtest_metrics(
                                benchmark_market_df['value'], benchmark_returns[benchmark_market_df.index], risk_free_rate
                            )
                    
                    # Performance summary
                    st.subheader("Performance Summary")
                    
                    if market_benchmark_metrics is not None:
                        col1, col2, col3, col4, col5 = st.columns(5)
                    else:
                        col1, col2, col3, col4 = st.columns(4)
                        col5 = None
                    
                    with col1:
                        st.metric("Total Return", 
                                 f"{strategy_metrics['Total Return']:.2%}",
                                 delta=f"{(strategy_metrics['Total Return'] - benchmark_metrics['Total Return']):.2%}")
                    with col2:
                        st.metric("Annual Return",
                                 f"{strategy_metrics['Annual Return']:.2%}",
                                 delta=f"{(strategy_metrics['Annual Return'] - benchmark_metrics['Annual Return']):.2%}")
                    with col3:
                        st.metric("Sharpe Ratio",
                                 f"{strategy_metrics['Sharpe Ratio']:.2f}",
                                 delta=f"{(strategy_metrics['Sharpe Ratio'] - benchmark_metrics['Sharpe Ratio']):.2f}")
                    with col4:
                        st.metric("Max Drawdown",
                                 f"{strategy_metrics['Max Drawdown']:.2%}",
                                 delta=f"{(strategy_metrics['Max Drawdown'] - benchmark_metrics['Max Drawdown']):.2%}",
                                 delta_color="inverse")
                    
                    if col5 is not None and te_stats is not None:
                        with col5:
                            st.metric("Information Ratio",
                                     f"{te_stats['information_ratio']:.2f}",
                                     help="Alpha / Tracking Error vs market benchmark")
                    
                    # Benchmark comparison section
                    if market_benchmark_metrics is not None and te_stats is not None:
                        st.markdown("#### Benchmark Analysis")
                        
                        col1, col2, col3 = st.columns(3)
                        with col1:
                            vs_benchmark = strategy_metrics['Annual Return'] - market_benchmark_metrics['Annual Return']
                            st.metric(f"Alpha vs {benchmark_ticker.split()[0]}", 
                                     f"{vs_benchmark:.2%}",
                                     help="Excess return over market benchmark")
                        with col2:
                            st.metric("Tracking Error", 
                                     f"{te_stats['tracking_error']:.2%}",
                                     help="Volatility of excess returns vs benchmark")
                        with col3:
                            st.metric("Information Ratio",
                                     f"{te_stats['information_ratio']:.2f}",
                                     help="Risk-adjusted alpha (Alpha / Tracking Error)")
                        
                        st.info(f"""
                        **Benchmark Comparison:** Your strategy is compared against {benchmark_ticker}
                        - **Alpha:** Excess return after accounting for benchmark exposure
                        - **Tracking Error:** How much your returns deviate from benchmark (lower = closer tracking)
                        - **Information Ratio:** Risk-adjusted alpha - measures skill per unit of active risk
                        """)
                    
                    # Detailed metrics comparison
                    st.markdown("#### Detailed Performance Metrics")
                    
                    if market_benchmark_metrics is not None:
                        col1, col2, col3 = st.columns(3)
                    else:
                        col1, col2 = st.columns(2)
                        col3 = None
                    
                    with col1:
                        st.markdown("##### Strategy Metrics")
                        metrics_df = pd.DataFrame({
                            'Metric': ['Annual Return', 'Annual Volatility', 'Sharpe Ratio', 
                                      'Sortino Ratio', 'Calmar Ratio', 'Max Drawdown', 
                                      'Max DD Duration', 'Win Rate'],
                            'Value': [
                                f"{strategy_metrics['Annual Return']:.2%}",
                                f"{strategy_metrics['Annual Volatility']:.2%}",
                                f"{strategy_metrics['Sharpe Ratio']:.2f}",
                                f"{strategy_metrics['Sortino Ratio']:.2f}",
                                f"{strategy_metrics['Calmar Ratio']:.2f}",
                                f"{strategy_metrics['Max Drawdown']:.2%}",
                                f"{int(strategy_metrics['Max DD Duration (days)'])} days",
                                f"{strategy_metrics['Win Rate']:.2%}"
                            ]
                        })
                        st.dataframe(metrics_df, hide_index=True, use_container_width=True)
                    
                    with col2:
                        st.markdown("##### Equal Weight Benchmark")
                        benchmark_df_display = pd.DataFrame({
                            'Metric': ['Annual Return', 'Annual Volatility', 'Sharpe Ratio', 
                                      'Sortino Ratio', 'Calmar Ratio', 'Max Drawdown', 
                                      'Max DD Duration', 'Win Rate'],
                            'Value': [
                                f"{benchmark_metrics['Annual Return']:.2%}",
                                f"{benchmark_metrics['Annual Volatility']:.2%}",
                                f"{benchmark_metrics['Sharpe Ratio']:.2f}",
                                f"{benchmark_metrics['Sortino Ratio']:.2f}",
                                f"{benchmark_metrics['Calmar Ratio']:.2f}",
                                f"{benchmark_metrics['Max Drawdown']:.2%}",
                                f"{int(benchmark_metrics['Max DD Duration (days)'])} days",
                                f"{benchmark_metrics['Win Rate']:.2%}"
                            ]
                        })
                        st.dataframe(benchmark_df_display, hide_index=True, use_container_width=True)
                    
                    if col3 is not None and market_benchmark_metrics is not None:
                        with col3:
                            st.markdown(f"##### {benchmark_ticker.split()[0]} (Market)")
                            market_df_display = pd.DataFrame({
                                'Metric': ['Annual Return', 'Annual Volatility', 'Sharpe Ratio', 
                                          'Sortino Ratio', 'Calmar Ratio', 'Max Drawdown', 
                                          'Max DD Duration', 'Win Rate'],
                                'Value': [
                                    f"{market_benchmark_metrics['Annual Return']:.2%}",
                                    f"{market_benchmark_metrics['Annual Volatility']:.2%}",
                                    f"{market_benchmark_metrics['Sharpe Ratio']:.2f}",
                                    f"{market_benchmark_metrics['Sortino Ratio']:.2f}",
                                    f"{market_benchmark_metrics['Calmar Ratio']:.2f}",
                                    f"{market_benchmark_metrics['Max Drawdown']:.2%}",
                                    f"{int(market_benchmark_metrics['Max DD Duration (days)'])} days",
                                    f"{market_benchmark_metrics['Win Rate']:.2%}"
                                ]
                            })
                            st.dataframe(market_df_display, hide_index=True, use_container_width=True)
                    
                    # Advanced Risk Metrics Section
                    st.subheader("Advanced Risk Metrics")
                    
                    col1, col2, col3, col4 = st.columns(4)
                    with col1:
                        st.metric("VaR 95% (Daily)", f"{strategy_metrics['VaR 95%']:.2%}",
                                 help="Maximum expected loss on 95% of days")
                    with col2:
                        st.metric("CVaR 95% (Daily)", f"{strategy_metrics['CVaR 95%']:.2%}",
                                 help="Average loss when VaR threshold is breached")
                    with col3:
                        st.metric("VaR 99% (Daily)", f"{strategy_metrics['VaR 99%']:.2%}",
                                 help="Maximum expected loss on 99% of days")
                    with col4:
                        st.metric("CVaR 99% (Daily)", f"{strategy_metrics['CVaR 99%']:.2%}",
                                 help="Average loss in worst 1% of days")
                    
                    # Distribution characteristics
                    col1, col2 = st.columns(2)
                    with col1:
                        st.metric("Skewness", f"{strategy_metrics['Skewness']:.3f}",
                                 help="Negative = fat left tail (more extreme losses)")
                    with col2:
                        st.metric("Kurtosis", f"{strategy_metrics['Kurtosis']:.3f}",
                                 help="Higher values = fatter tails (more extreme events)")
                    
                    st.info("""
                    **Risk Metrics Explained:**
                    - **VaR (Value at Risk):** Maximum expected loss at a given confidence level
                    - **CVaR (Conditional VaR):** Expected loss when VaR is breached (tail risk)
                    - **Sortino Ratio:** Like Sharpe, but only penalizes downside volatility
                    - **Calmar Ratio:** Return divided by maximum drawdown
                    - **Skewness:** Measures asymmetry (negative = more extreme losses than gains)
                    - **Kurtosis:** Measures tail risk (high = more frequent extreme events)
                    """)
                    
                    # Transaction costs and tax analysis
                    st.subheader("Cost Analysis")
                    
                    if apply_taxes and len(tax_costs_list) > 0:
                        col1, col2, col3, col4 = st.columns(4)
                    else:
                        col1, col2, col3 = st.columns(3)
                        col4 = None
                        
                    with col1:
                        st.metric("Total Rebalances", len(rebal_dates))
                    with col2:
                        st.metric("Avg Turnover", f"{np.mean(turnovers):.2%}")
                    with col3:
                        total_costs = sum(trans_costs)
                        st.metric("Total Transaction Costs", f"{total_costs:.2%}")
                    
                    if col4 is not None:
                        total_tax_drag = sum(tax_costs_list)
                        with col4:
                            st.metric("Total Tax Drag", f"{total_tax_drag:.2%}",
                                     help="Cumulative impact of capital gains taxes")
                    
                    # Show constraint compliance if enabled
                    if use_constraints:
                        st.markdown("#### Constraint Compliance")
                        
                        if len(weights_df) > 0:
                            weights_matrix = np.array([w for w in weights_df['weights']])
                            
                            # Check position size constraints
                            max_weights = np.max(weights_matrix, axis=0)
                            min_weights = np.min(weights_matrix, axis=0)
                            
                            col1, col2 = st.columns(2)
                            
                            with col1:
                                violations_max = np.sum(max_weights > constraints_dict['max_position'])
                                violations_min = np.sum(min_weights < constraints_dict['min_position'])
                                
                                st.metric("Position Size Violations", 
                                         f"{violations_max + violations_min}",
                                         help=f"Positions outside {constraints_dict['min_position']:.1%}-{constraints_dict['max_position']:.0%} range")
                            
                            with col2:
                                turnover_violations = sum(1 for t in turnovers if t > constraints_dict['max_turnover'])
                                st.metric("Turnover Violations",
                                         f"{turnover_violations}",
                                         help=f"Rebalances exceeding {constraints_dict['max_turnover']:.0%} turnover")
                            
                            # Show weight ranges
                            constraint_df = pd.DataFrame({
                                'Asset': tickers,
                                'Min Weight': [f"{w:.2%}" for w in min_weights],
                                'Max Weight': [f"{w:.2%}" for w in max_weights],
                                'Avg Weight': [f"{w:.2%}" for w in np.mean(weights_matrix, axis=0)]
                            })
                            st.dataframe(constraint_df, hide_index=True, use_container_width=True)
                    
                    # Tabs for detailed analysis
                    tab1, tab2, tab3, tab4, tab5, tab6, tab7 = st.tabs([
                        "Cumulative Returns", 
                        "Drawdown Analysis", 
                        "Weight Evolution",
                        "Regime Performance",
                        "Factor Analysis",
                        "Advanced Analytics",
                        "Method Comparison"
                    ])
                    
                    with tab1:
                        st.subheader("Cumulative Returns: Strategy vs Benchmark")
                        
                        fig = go.Figure()
                        
                        fig.add_trace(go.Scatter(
                            x=portfolio_df.index,
                            y=portfolio_df['value'],
                            mode='lines',
                            name=f'{optimization_method}',
                            line=dict(width=2.5, color='blue')
                        ))
                        
                        fig.add_trace(go.Scatter(
                            x=benchmark_df.index,
                            y=benchmark_df['value'],
                            mode='lines',
                            name='Equal Weight Benchmark',
                            line=dict(width=2, color='gray', dash='dash')
                        ))
                        
                        # Add market benchmark if available
                        if market_benchmark_metrics is not None:
                            fig.add_trace(go.Scatter(
                                x=benchmark_market_df.index,
                                y=benchmark_market_df['value'],
                                mode='lines',
                                name=benchmark_ticker.split()[0],
                                line=dict(width=2, color='orange', dash='dot')
                            ))
                        
                        # Add rebalance markers
                        rebal_values = [portfolio_df.loc[portfolio_df.index >= d, 'value'].iloc[0] 
                                       for d in rebal_dates if d in portfolio_df.index or any(portfolio_df.index >= d)]
                        
                        fig.add_trace(go.Scatter(
                            x=rebal_dates,
                            y=rebal_values[:len(rebal_dates)],
                            mode='markers',
                            name='Rebalance Events',
                            marker=dict(size=6, color='red', symbol='diamond')
                        ))
                        
                        fig.update_layout(
                            title='Portfolio Value Over Time (Out-of-Sample)',
                            xaxis_title='Date',
                            yaxis_title='Portfolio Value',
                            hovermode='x unified',
                            height=500
                        )
                        
                        st.plotly_chart(fig, use_container_width=True)
                        
                        st.info(f"""
                        **Out-of-Sample Performance:** This shows true walk-forward performance where:
                        - Portfolio is optimized on past {training_window} days of data
                        - Optimization is re-run every {rebalance_freq} days
                        - Transaction costs of {transaction_cost_bps} bps are applied at each rebalance
                        {f"- Tax drag from capital gains is included ({tax_params['short_term_rate']:.0%} ST, {tax_params['long_term_rate']:.0%} LT)" if apply_taxes else ""}
                        {f"- Position constraints: {constraints_dict['min_position']:.1%} to {constraints_dict['max_position']:.0%}, max turnover {constraints_dict['max_turnover']:.0%}" if use_constraints else ""}
                        - Red diamonds indicate rebalancing events
                        """)
                    
                    with tab2:
                        st.subheader("Drawdown Analysis")
                        
                        # Calculate drawdowns
                        strategy_cummax = portfolio_df['value'].cummax()
                        strategy_dd = (portfolio_df['value'] - strategy_cummax) / strategy_cummax
                        
                        benchmark_cummax = benchmark_df['value'].cummax()
                        benchmark_dd = (benchmark_df['value'] - benchmark_cummax) / benchmark_cummax
                        
                        fig = make_subplots(
                            rows=2, cols=1,
                            subplot_titles=('Drawdown Comparison', 'Underwater Plot'),
                            vertical_spacing=0.12,
                            row_heights=[0.5, 0.5]
                        )
                        
                        fig.add_trace(go.Scatter(
                            x=strategy_dd.index, y=strategy_dd.values,
                            fill='tozeroy', name=f'{optimization_method}',
                            line=dict(color='blue')
                        ), row=1, col=1)
                        
                        fig.add_trace(go.Scatter(
                            x=benchmark_dd.index, y=benchmark_dd.values,
                            fill='tozeroy', name='Benchmark',
                            line=dict(color='gray', dash='dash')
                        ), row=1, col=1)
                        
                        # Underwater plot (days in drawdown)
                        underwater_strategy = (strategy_dd < 0).astype(int)
                        underwater_benchmark = (benchmark_dd < 0).astype(int)
                        
                        fig.add_trace(go.Scatter(
                            x=underwater_strategy.index, y=underwater_strategy.values,
                            fill='tozeroy', name=f'{optimization_method} Underwater',
                            line=dict(color='lightblue'), showlegend=False
                        ), row=2, col=1)
                        
                        fig.update_yaxes(title_text="Drawdown %", row=1, col=1)
                        fig.update_yaxes(title_text="In Drawdown", row=2, col=1)
                        fig.update_xaxes(title_text="Date", row=2, col=1)
                        
                        fig.update_layout(height=700, hovermode='x unified')
                        st.plotly_chart(fig, use_container_width=True)
                        
                        # Drawdown statistics
                        col1, col2 = st.columns(2)
                        with col1:
                            st.markdown("**Strategy Drawdown Stats**")
                            dd_periods = []
                            current_dd = None
                            for date, dd_val in strategy_dd.items():
                                if dd_val < 0:
                                    if current_dd is None:
                                        current_dd = {'start': date, 'min': dd_val, 'end': date}
                                    else:
                                        current_dd['min'] = min(current_dd['min'], dd_val)
                                        current_dd['end'] = date
                                else:
                                    if current_dd is not None:
                                        dd_periods.append(current_dd)
                                        current_dd = None
                            
                            if len(dd_periods) > 0:
                                top_dds = sorted(dd_periods, key=lambda x: x['min'])[:3]
                                for i, dd in enumerate(top_dds, 1):
                                    duration = (dd['end'] - dd['start']).days
                                    st.write(f"{i}. **{dd['min']:.2%}** ({dd['start'].strftime('%Y-%m-%d')} to {dd['end'].strftime('%Y-%m-%d')}, {duration} days)")
                        
                        with col2:
                            st.markdown("**Benchmark Drawdown Stats**")
                            dd_periods_bench = []
                            current_dd = None
                            for date, dd_val in benchmark_dd.items():
                                if dd_val < 0:
                                    if current_dd is None:
                                        current_dd = {'start': date, 'min': dd_val, 'end': date}
                                    else:
                                        current_dd['min'] = min(current_dd['min'], dd_val)
                                        current_dd['end'] = date
                                else:
                                    if current_dd is not None:
                                        dd_periods_bench.append(current_dd)
                                        current_dd = None
                            
                            if len(dd_periods_bench) > 0:
                                top_dds_bench = sorted(dd_periods_bench, key=lambda x: x['min'])[:3]
                                for i, dd in enumerate(top_dds_bench, 1):
                                    duration = (dd['end'] - dd['start']).days
                                    st.write(f"{i}. **{dd['min']:.2%}** ({dd['start'].strftime('%Y-%m-%d')} to {dd['end'].strftime('%Y-%m-%d')}, {duration} days)")
                    
                    with tab3:
                        st.subheader("Portfolio Weight Evolution Over Time")
                        
                        # Create weights matrix
                        if len(weights_df) > 0:
                            weights_matrix = np.array([w for w in weights_df['weights']])
                            dates_weights = weights_df['date'].values
                            
                            fig = go.Figure()
                            
                            for i, ticker in enumerate(tickers):
                                fig.add_trace(go.Scatter(
                                    x=dates_weights,
                                    y=weights_matrix[:, i],
                                    mode='lines+markers',
                                    name=ticker,
                                    stackgroup='one',
                                    groupnorm='percent'
                                ))
                            
                            fig.update_layout(
                                title='Asset Allocation Over Time (Stacked Area)',
                                xaxis_title='Rebalance Date',
                                yaxis_title='Weight (%)',
                                hovermode='x unified',
                                height=500
                            )
                            
                            st.plotly_chart(fig, use_container_width=True)
                            
                            # Weight stability analysis
                            st.markdown("#### Weight Stability Analysis")
                            weight_changes = np.diff(weights_matrix, axis=0)
                            avg_weight_change = np.mean(np.abs(weight_changes), axis=0)
                            
                            stability_df = pd.DataFrame({
                                'Asset': tickers,
                                'Avg Weight': [f"{w:.2%}" for w in np.mean(weights_matrix, axis=0)],
                                'Avg Change per Rebalance': [f"{c:.2%}" for c in avg_weight_change],
                                'Max Weight': [f"{w:.2%}" for w in np.max(weights_matrix, axis=0)],
                                'Min Weight': [f"{w:.2%}" for w in np.min(weights_matrix, axis=0)]
                            }).sort_values('Asset')
                            
                            st.dataframe(stability_df, hide_index=True, use_container_width=True)
                            
                            st.info("""
                            **Weight Stability:** Lower average changes indicate more stable allocations.
                            High turnover can lead to increased transaction costs and tax implications.
                            """)
                    
                    with tab4:
                        st.subheader("Performance Across Market Regimes")
                        
                        with st.spinner("Analyzing market regimes..."):
                            # Use benchmark returns if available, otherwise use portfolio returns as proxy
                            if benchmark_returns is not None:
                                regime_reference = benchmark_returns
                            else:
                                # If no benchmark, use equal-weight portfolio as proxy
                                regime_reference = (returns * (1/len(tickers))).sum(axis=1)
                            
                            regimes = identify_market_regimes(returns, regime_reference)
                            
                            if len(regimes) > 0:
                                regime_perf = calculate_regime_performance(portfolio_df['value'], regimes)
                                benchmark_regime_perf = calculate_regime_performance(benchmark_df['value'], regimes)
                                
                                # Combine strategy and benchmark
                                regime_perf['Strategy Return'] = regime_perf['Return']
                                regime_perf['Benchmark Return'] = benchmark_regime_perf['Return']
                                regime_perf['Outperformance'] = regime_perf['Strategy Return'] - regime_perf['Benchmark Return']
                                
                                display_df = regime_perf[['Regime', 'Type', 'Strategy Return', 'Benchmark Return', 'Outperformance', 'Volatility', 'Days']].copy()
                                display_df['Strategy Return'] = display_df['Strategy Return'].apply(lambda x: f"{x:.2%}")
                                display_df['Benchmark Return'] = display_df['Benchmark Return'].apply(lambda x: f"{x:.2%}")
                                display_df['Outperformance'] = display_df['Outperformance'].apply(lambda x: f"{x:.2%}")
                                display_df['Volatility'] = display_df['Volatility'].apply(lambda x: f"{x:.2%}")
                                
                                st.dataframe(display_df, hide_index=True, use_container_width=True)
                                
                                # Visualize regime performance
                                fig = go.Figure()
                                
                                regime_names = regime_perf['Regime'].values
                                x_pos = np.arange(len(regime_names))
                                
                                fig.add_trace(go.Bar(
                                    x=regime_names,
                                    y=regime_perf['Strategy Return'].values,
                                    name='Strategy',
                                    marker_color='blue'
                                ))
                                
                                fig.add_trace(go.Bar(
                                    x=regime_names,
                                    y=benchmark_regime_perf['Return'].values,
                                    name='Benchmark',
                                    marker_color='gray'
                                ))
                                
                                fig.update_layout(
                                    title='Returns by Market Regime',
                                    xaxis_title='Market Regime',
                                    yaxis_title='Return',
                                    barmode='group',
                                    height=400,
                                    yaxis_tickformat='.1%'
                                )
                                
                                st.plotly_chart(fig, use_container_width=True)
                                
                                # Regime insights
                                bull_regimes = regime_perf[regime_perf['Type'] == 'bull']
                                bear_regimes = regime_perf[regime_perf['Type'] == 'bear']
                                
                                col1, col2 = st.columns(2)
                                with col1:
                                    if len(bull_regimes) > 0:
                                        avg_bull_return = bull_regimes['Strategy Return'].mean()
                                        st.metric("Avg Bull Market Return", f"{avg_bull_return:.2%}")
                                
                                with col2:
                                    if len(bear_regimes) > 0:
                                        avg_bear_return = bear_regimes['Strategy Return'].mean()
                                        st.metric("Avg Bear Market Return", f"{avg_bear_return:.2%}")
                                
                                st.info("""
                                **Market Regimes:** Performance is analyzed across major market events:
                                - **Bull Markets:** Sustained uptrends with positive investor sentiment
                                - **Bear Markets:** Significant downturns (2008 Crisis, 2020 COVID, 2022 Bear)
                                
                                Strong strategies should minimize losses in bear markets while capturing gains in bull markets.
                                """)
                            else:
                                st.warning("No complete market regimes found in the selected date range. Try extending the backtest period to 2007-present.")
                    
                    with tab5:
                        st.subheader("Fama-French Factor Analysis")
                        
                        with st.spinner("Fetching Fama-French factors..."):
                            ff_factors = fetch_fama_french_factors(start_date, end_date)
                        
                        if ff_factors is not None:
                            # Calculate factor exposures for strategy
                            portfolio_returns_series = portfolio_df['value'].pct_change().dropna()
                            strategy_exposures = calculate_factor_exposures(portfolio_returns_series, ff_factors)
                            
                            # Calculate for benchmark
                            benchmark_returns_series = benchmark_df['value'].pct_change().dropna()
                            benchmark_exposures = calculate_factor_exposures(benchmark_returns_series, ff_factors)
                            
                            if strategy_exposures is not None and benchmark_exposures is not None:
                                # Factor exposure comparison
                                st.markdown("#### Factor Exposures (Betas)")
                                
                                col1, col2 = st.columns(2)
                                
                                with col1:
                                    st.markdown("**Strategy Factor Loadings**")
                                    exposure_df = pd.DataFrame({
                                        'Factor': ['Alpha (Annual)', 'Market (MKT-RF)', 'Size (SMB)', 'Value (HML)', 'R-squared'],
                                        'Exposure': [
                                            f"{strategy_exposures['Alpha']:.2%}",
                                            f"{strategy_exposures['Beta (Market)']:.3f}",
                                            f"{strategy_exposures['Beta (Size)']:.3f}",
                                            f"{strategy_exposures['Beta (Value)']:.3f}",
                                            f"{strategy_exposures['R-squared']:.3f}"
                                        ]
                                    })
                                    st.dataframe(exposure_df, hide_index=True, use_container_width=True)
                                
                                with col2:
                                    st.markdown("**Benchmark Factor Loadings**")
                                    benchmark_exposure_df = pd.DataFrame({
                                        'Factor': ['Alpha (Annual)', 'Market (MKT-RF)', 'Size (SMB)', 'Value (HML)', 'R-squared'],
                                        'Exposure': [
                                            f"{benchmark_exposures['Alpha']:.2%}",
                                            f"{benchmark_exposures['Beta (Market)']:.3f}",
                                            f"{benchmark_exposures['Beta (Size)']:.3f}",
                                            f"{benchmark_exposures['Beta (Value)']:.3f}",
                                            f"{benchmark_exposures['R-squared']:.3f}"
                                        ]
                                    })
                                    st.dataframe(benchmark_exposure_df, hide_index=True, use_container_width=True)
                                
                                # Visual comparison of factor exposures
                                fig = go.Figure()
                                
                                factors = ['Market', 'Size', 'Value']
                                strategy_betas = [
                                    strategy_exposures['Beta (Market)'],
                                    strategy_exposures['Beta (Size)'],
                                    strategy_exposures['Beta (Value)']
                                ]
                                benchmark_betas = [
                                    benchmark_exposures['Beta (Market)'],
                                    benchmark_exposures['Beta (Size)'],
                                    benchmark_exposures['Beta (Value)']
                                ]
                                
                                fig.add_trace(go.Bar(
                                    x=factors,
                                    y=strategy_betas,
                                    name='Strategy',
                                    marker_color='blue'
                                ))
                                
                                fig.add_trace(go.Bar(
                                    x=factors,
                                    y=benchmark_betas,
                                    name='Benchmark',
                                    marker_color='gray'
                                ))
                                
                                fig.update_layout(
                                    title='Factor Exposure Comparison',
                                    xaxis_title='Fama-French Factor',
                                    yaxis_title='Beta (Factor Loading)',
                                    barmode='group',
                                    height=400
                                )
                                
                                st.plotly_chart(fig, use_container_width=True)
                                
                                # Risk decomposition
                                st.markdown("#### Risk Decomposition")
                                
                                # Get last weights for risk decomposition
                                if len(weights_df) > 0:
                                    last_weights = weights_df.iloc[-1]['weights']
                                    risk_decomp = decompose_portfolio_risk(last_weights, returns, ff_factors)
                                    
                                    if risk_decomp is not None:
                                        col1, col2, col3 = st.columns(3)
                                        
                                        with col1:
                                            st.metric("Total Risk", f"{risk_decomp['Total Risk']:.2%}")
                                        with col2:
                                            st.metric("Factor Risk", 
                                                     f"{risk_decomp['Factor Risk']:.2%}",
                                                     delta=f"{risk_decomp['Factor Risk %']:.1%} of total")
                                        with col3:
                                            st.metric("Idiosyncratic Risk", 
                                                     f"{risk_decomp['Idiosyncratic Risk']:.2%}",
                                                     delta=f"{risk_decomp['Idiosyncratic Risk %']:.1%} of total")
                                        
                                        # Pie chart of risk composition
                                        fig = go.Figure(data=[go.Pie(
                                            labels=['Factor Risk', 'Idiosyncratic Risk'],
                                            values=[risk_decomp['Factor Risk %'], risk_decomp['Idiosyncratic Risk %']],
                                            marker_colors=['lightblue', 'lightcoral']
                                        )])
                                        
                                        fig.update_layout(
                                            title='Risk Composition',
                                            height=400
                                        )
                                        
                                        st.plotly_chart(fig, use_container_width=True)
                                
                                # Interpretation guide
                                st.info("""
                                **Factor Analysis Interpretation:**
                                
                                **Alpha:** Risk-adjusted excess return after accounting for factor exposures
                                - Positive alpha suggests skill/strategy adds value beyond factor exposure
                                
                                **Market Beta (MKT-RF):**
                                - ~1.0 = Moves with the market
                                - >1.0 = Amplifies market movements (higher risk)
                                - <1.0 = Dampens market movements (lower risk)
                                
                                **Size Beta (SMB - Small Minus Big):**
                                - Positive = Tilted toward small-cap stocks
                                - Negative = Tilted toward large-cap stocks
                                
                                **Value Beta (HML - High Minus Low):**
                                - Positive = Tilted toward value stocks (high book-to-market)
                                - Negative = Tilted toward growth stocks
                                
                                **R-squared:** How much of returns are explained by the three factors
                                - Higher values mean returns are more driven by systematic factors
                                - Lower values mean more idiosyncratic/stock-specific returns
                                """)
                            else:
                                st.warning("Could not calculate factor exposures. Need sufficient overlapping data.")
                        else:
                            st.error("Could not fetch Fama-French factors. Please check your internet connection.")
                            st.info("""
                            **Factor Analysis requires:**
                            - Internet connection to fetch Fama-French data
                            - pandas-datareader package
                            - Sufficient historical data overlap
                            
                            Install pandas-datareader: `pip install pandas-datareader`
                            """)
                    
                    with tab6:
                        st.subheader("Advanced Analytics")
                        
                        # Monte Carlo Simulation
                        if enable_monte_carlo:
                            st.markdown("### Monte Carlo Simulation")
                            st.caption(f"Simulating {mc_simulations:,} future price paths over {mc_horizon} days")
                            
                            with st.spinner("Running Monte Carlo simulation..."):
                                # Get last weights for simulation
                                if len(weights_df) > 0:
                                    last_weights = weights_df.iloc[-1]['weights']
                                    
                                    mc_results = monte_carlo_simulation(
                                        returns, last_weights, mc_simulations, mc_horizon, 
                                        portfolio_df['value'].iloc[-1], risk_free_rate
                                    )
                                    
                                    # Display key statistics
                                    col1, col2, col3, col4 = st.columns(4)
                                    
                                    with col1:
                                        st.metric("Expected Return", 
                                                 f"{mc_results['expected_return']:.2%}",
                                                 help="Mean return across all simulations")
                                    with col2:
                                        st.metric("Probability of Gain",
                                                 f"{mc_results['prob_positive']:.1%}",
                                                 help="% of simulations ending above starting value")
                                    with col3:
                                        st.metric("5th Percentile Value",
                                                 f"${mc_results['var_5']:.2f}",
                                                 help="Worst case in 95% of scenarios")
                                    with col4:
                                        st.metric("95th Percentile Value",
                                                 f"${mc_results['percentiles']['95th']:.2f}",
                                                 help="Best case in 95% of scenarios")
                                    
                                    # Risk metrics
                                    st.markdown("#### Risk Assessment")
                                    col1, col2, col3 = st.columns(3)
                                    
                                    with col1:
                                        st.metric("Median Final Value",
                                                 f"${mc_results['percentiles']['50th']:.2f}")
                                    with col2:
                                        st.metric("Prob of 20%+ Loss",
                                                 f"{mc_results['prob_loss_20']:.1%}",
                                                 delta_color="inverse")
                                    with col3:
                                        st.metric("Prob of 50%+ Loss",
                                                 f"{mc_results['prob_loss_50']:.1%}",
                                                 delta_color="inverse")
                                    
                                    # Visualization: Fan chart
                                    fig = go.Figure()
                                    
                                    # Plot sample paths (100 random paths for clarity)
                                    sample_indices = np.random.choice(mc_simulations, min(100, mc_simulations), replace=False)
                                    for idx in sample_indices:
                                        fig.add_trace(go.Scatter(
                                            y=mc_results['simulation_paths'][:, idx],
                                            mode='lines',
                                            line=dict(width=0.5, color='lightblue'),
                                            showlegend=False,
                                            hoverinfo='skip'
                                        ))
                                    
                                    # Add percentile bands
                                    percentile_5 = np.percentile(mc_results['simulation_paths'], 5, axis=1)
                                    percentile_25 = np.percentile(mc_results['simulation_paths'], 25, axis=1)
                                    percentile_50 = np.percentile(mc_results['simulation_paths'], 50, axis=1)
                                    percentile_75 = np.percentile(mc_results['simulation_paths'], 75, axis=1)
                                    percentile_95 = np.percentile(mc_results['simulation_paths'], 95, axis=1)
                                    
                                    x_axis = list(range(mc_horizon))
                                    
                                    fig.add_trace(go.Scatter(
                                        x=x_axis, y=percentile_95,
                                        mode='lines',
                                        name='95th Percentile',
                                        line=dict(color='darkgreen', width=2)
                                    ))
                                    
                                    fig.add_trace(go.Scatter(
                                        x=x_axis, y=percentile_75,
                                        mode='lines',
                                        name='75th Percentile',
                                        line=dict(color='green', width=2, dash='dash')
                                    ))
                                    
                                    fig.add_trace(go.Scatter(
                                        x=x_axis, y=percentile_50,
                                        mode='lines',
                                        name='Median',
                                        line=dict(color='blue', width=3)
                                    ))
                                    
                                    fig.add_trace(go.Scatter(
                                        x=x_axis, y=percentile_25,
                                        mode='lines',
                                        name='25th Percentile',
                                        line=dict(color='orange', width=2, dash='dash')
                                    ))
                                    
                                    fig.add_trace(go.Scatter(
                                        x=x_axis, y=percentile_5,
                                        mode='lines',
                                        name='5th Percentile',
                                        line=dict(color='red', width=2)
                                    ))
                                    
                                    fig.update_layout(
                                        title=f'Monte Carlo Simulation Fan Chart ({mc_simulations:,} simulations)',
                                        xaxis_title='Days',
                                        yaxis_title='Portfolio Value ($)',
                                        height=500,
                                        hovermode='x unified'
                                    )
                                    
                                    st.plotly_chart(fig, use_container_width=True)
                                    
                                    # Distribution of final values
                                    fig_hist = go.Figure()
                                    
                                    fig_hist.add_trace(go.Histogram(
                                        x=mc_results['final_values'],
                                        nbinsx=50,
                                        name='Final Values',
                                        marker_color='lightblue'
                                    ))
                                    
                                    # Add vertical lines for percentiles
                                    for pct_name, pct_value in mc_results['percentiles'].items():
                                        fig_hist.add_vline(
                                            x=pct_value,
                                            line_dash="dash",
                                            annotation_text=pct_name,
                                            annotation_position="top"
                                        )
                                    
                                    fig_hist.update_layout(
                                        title='Distribution of Final Portfolio Values',
                                        xaxis_title='Final Value ($)',
                                        yaxis_title='Frequency',
                                        height=400
                                    )
                                    
                                    st.plotly_chart(fig_hist, use_container_width=True)
                                    
                                    st.success(f"""
                                    **Monte Carlo Insights:**
                                    - Based on {mc_simulations:,} simulations over {mc_horizon} days
                                    - {mc_results['prob_positive']:.1%} probability of positive returns
                                    - Expected value: ${mc_results['percentiles']['50th']:.2f} (median)
                                    - 90% confidence interval: ${mc_results['percentiles']['5th']:.2f} to ${mc_results['percentiles']['95th']:.2f}
                                    - Accounts for correlation between assets
                                    """)
                        
                        # Rolling Performance Analysis
                        if enable_rolling_analysis:
                            st.markdown("### Rolling Performance Analysis")
                            st.caption("Shows how metrics evolve over time using rolling windows")
                            
                            with st.spinner("Calculating rolling metrics..."):
                                rolling_metrics = calculate_rolling_metrics(
                                    portfolio_df['value'], window=252, risk_free_rate=risk_free_rate
                                )
                                
                                # Create subplots
                                fig = make_subplots(
                                    rows=3, cols=2,
                                    subplot_titles=('Rolling Sharpe Ratio', 'Rolling Volatility',
                                                   'Rolling Return', 'Rolling Max Drawdown',
                                                   'Rolling Sortino Ratio', 'Rolling Win Rate'),
                                    vertical_spacing=0.12,
                                    horizontal_spacing=0.10
                                )
                                
                                # Rolling Sharpe
                                fig.add_trace(go.Scatter(
                                    x=rolling_metrics.index,
                                    y=rolling_metrics['rolling_sharpe'],
                                    mode='lines',
                                    name='Sharpe Ratio',
                                    line=dict(color='blue')
                                ), row=1, col=1)
                                fig.add_hline(y=0, line_dash="dash", line_color="red", row=1, col=1)
                                
                                # Rolling Volatility
                                fig.add_trace(go.Scatter(
                                    x=rolling_metrics.index,
                                    y=rolling_metrics['rolling_volatility'],
                                    mode='lines',
                                    name='Volatility',
                                    line=dict(color='orange')
                                ), row=1, col=2)
                                
                                # Rolling Return
                                fig.add_trace(go.Scatter(
                                    x=rolling_metrics.index,
                                    y=rolling_metrics['rolling_return'],
                                    mode='lines',
                                    name='Return',
                                    line=dict(color='green')
                                ), row=2, col=1)
                                fig.add_hline(y=0, line_dash="dash", line_color="red", row=2, col=1)
                                
                                # Rolling Drawdown
                                fig.add_trace(go.Scatter(
                                    x=rolling_metrics.index,
                                    y=rolling_metrics['rolling_drawdown'],
                                    mode='lines',
                                    name='Drawdown',
                                    fill='tozeroy',
                                    line=dict(color='red')
                                ), row=2, col=2)
                                
                                # Rolling Sortino
                                fig.add_trace(go.Scatter(
                                    x=rolling_metrics.index,
                                    y=rolling_metrics['rolling_sortino'],
                                    mode='lines',
                                    name='Sortino',
                                    line=dict(color='purple')
                                ), row=3, col=1)
                                fig.add_hline(y=0, line_dash="dash", line_color="red", row=3, col=1)
                                
                                # Rolling Win Rate
                                fig.add_trace(go.Scatter(
                                    x=rolling_metrics.index,
                                    y=rolling_metrics['rolling_win_rate'],
                                    mode='lines',
                                    name='Win Rate',
                                    line=dict(color='teal')
                                ), row=3, col=2)
                                fig.add_hline(y=0.5, line_dash="dash", line_color="gray", row=3, col=2)
                                
                                fig.update_xaxes(title_text="Date", row=3, col=1)
                                fig.update_xaxes(title_text="Date", row=3, col=2)
                                
                                fig.update_layout(
                                    height=900,
                                    showlegend=False,
                                    title_text="Rolling 1-Year Performance Metrics"
                                )
                                
                                st.plotly_chart(fig, use_container_width=True)
                                
                                # Rolling stability analysis
                                st.markdown("#### Stability Metrics")
                                
                                sharpe_positive_pct = (rolling_metrics['rolling_sharpe'] > 0).sum() / len(rolling_metrics['rolling_sharpe']) * 100
                                sharpe_above_1_pct = (rolling_metrics['rolling_sharpe'] > 1).sum() / len(rolling_metrics['rolling_sharpe']) * 100
                                
                                col1, col2, col3, col4 = st.columns(4)
                                
                                with col1:
                                    st.metric("% Periods Sharpe > 0",
                                             f"{sharpe_positive_pct:.1f}%",
                                             help="Consistency of positive risk-adjusted returns")
                                with col2:
                                    st.metric("% Periods Sharpe > 1",
                                             f"{sharpe_above_1_pct:.1f}%",
                                             help="Consistency of strong performance")
                                with col3:
                                    avg_rolling_sharpe = rolling_metrics['rolling_sharpe'].mean()
                                    st.metric("Avg Rolling Sharpe",
                                             f"{avg_rolling_sharpe:.2f}")
                                with col4:
                                    sharpe_std = rolling_metrics['rolling_sharpe'].std()
                                    st.metric("Sharpe Volatility",
                                             f"{sharpe_std:.2f}",
                                             help="Lower = more stable performance")
                                
                                st.info("""
                                **Rolling Analysis Insights:**
                                - Shows how performance metrics evolve over time
                                - Stable strategies have consistent Sharpe ratios across periods
                                - Sharp increases in volatility indicate regime changes
                                - Periods of negative Sharpe show when strategy struggled
                                """)
                        
                        # Leverage Analysis
                        if enable_leverage:
                            st.markdown("### Leverage Analysis (Risk Parity Style)")
                            st.caption(f"Target Volatility: {target_volatility:.1%}")
                            
                            with st.spinner("Calculating leverage statistics..."):
                                # Get portfolio returns
                                portfolio_returns_series = portfolio_df['value'].pct_change().dropna()
                                
                                leverage_stats = calculate_leverage_statistics(
                                    portfolio_returns_series, target_volatility, risk_free_rate
                                )
                                
                                col1, col2, col3, col4 = st.columns(4)
                                
                                with col1:
                                    st.metric("Leverage Ratio",
                                             f"{leverage_stats['leverage_ratio']:.2f}x",
                                             help="Capital multiplier to achieve target vol")
                                with col2:
                                    st.metric("Actual Volatility",
                                             f"{leverage_stats['actual_volatility']:.2%}",
                                             help="Realized volatility with leverage")
                                with col3:
                                    st.metric("Levered Annual Return",
                                             f"{leverage_stats['annual_return']:.2%}",
                                             delta=f"{leverage_stats['annual_return'] - strategy_metrics['Annual Return']:.2%}")
                                with col4:
                                    st.metric("Levered Sharpe Ratio",
                                             f"{leverage_stats['sharpe_ratio']:.2f}",
                                             delta=f"{leverage_stats['sharpe_ratio'] - strategy_metrics['Sharpe Ratio']:.2f}")
                                
                                # Comparison chart
                                fig = go.Figure()
                                
                                fig.add_trace(go.Scatter(
                                    x=portfolio_df.index,
                                    y=portfolio_df['value'],
                                    mode='lines',
                                    name='Unlevered Portfolio',
                                    line=dict(color='blue', width=2)
                                ))
                                
                                fig.add_trace(go.Scatter(
                                    x=leverage_stats['cumulative_returns'].index,
                                    y=leverage_stats['cumulative_returns'].values,
                                    mode='lines',
                                    name=f'Levered Portfolio ({leverage_stats["leverage_ratio"]:.2f}x)',
                                    line=dict(color='red', width=2)
                                ))
                                
                                fig.update_layout(
                                    title=f'Levered vs Unlevered Performance (Target Vol: {target_volatility:.1%})',
                                    xaxis_title='Date',
                                    yaxis_title='Portfolio Value',
                                    height=500,
                                    hovermode='x unified'
                                )
                                
                                st.plotly_chart(fig, use_container_width=True)
                                
                                # Risk comparison
                                st.markdown("#### Risk/Return Comparison")
                                
                                comparison_df = pd.DataFrame({
                                    'Metric': ['Annual Return', 'Annual Volatility', 'Sharpe Ratio', 'Max Drawdown'],
                                    'Unlevered': [
                                        f"{strategy_metrics['Annual Return']:.2%}",
                                        f"{strategy_metrics['Annual Volatility']:.2%}",
                                        f"{strategy_metrics['Sharpe Ratio']:.2f}",
                                        f"{strategy_metrics['Max Drawdown']:.2%}"
                                    ],
                                    'Levered': [
                                        f"{leverage_stats['annual_return']:.2%}",
                                        f"{leverage_stats['actual_volatility']:.2%}",
                                        f"{leverage_stats['sharpe_ratio']:.2f}",
                                        f"{leverage_stats['max_drawdown']:.2%}"
                                    ]
                                })
                                
                                st.dataframe(comparison_df, hide_index=True, use_container_width=True)
                                
                                st.warning(f"""
                                **Leverage Analysis:**
                                - Applies {leverage_stats['leverage_ratio']:.2f}x leverage to target {target_volatility:.1%} volatility
                                - Assumes borrowing at risk-free rate ({risk_free_rate:.1%})
                                - **Real-world costs:** Margin rates are typically 5-8%, not risk-free rate
                                - **Margin calls:** Levered portfolios can face forced liquidation in drawdowns
                                - **Use case:** Risk Parity funds use 2-3x leverage to equalize risk across low-vol assets
                                
                                 **Warning:** Leverage amplifies both gains AND losses. Only for sophisticated investors.
                                """)
                        
                        # If no advanced analytics enabled
                        if not enable_monte_carlo and not enable_rolling_analysis and not enable_leverage:
                            st.info("Enable Monte Carlo Simulation, Rolling Analysis, or Leverage Analysis in the sidebar to see advanced analytics.")
                    
                    with tab7:
                        if compare_methods:
                            st.subheader("Method Comparison: Walk-Forward Performance")
                            
                            with st.spinner("Comparing all optimization methods..."):
                                methods = ["Max Sharpe", "Min Volatility", "Risk Parity", 
                                          "Hierarchical Risk Parity", "Maximum Diversification"]
                                
                                comparison_results = {}
                                
                                for method in methods:
                                    try:
                                        port_df, _, _, _, _, _, _ = walk_forward_backtest(
                                            returns, method, risk_free_rate,
                                            training_window, rebalance_freq, transaction_cost_bps,
                                            constraints_dict, tax_params, benchmark_returns
                                        )
                                        comparison_results[method] = port_df
                                    except Exception as e:
                                        st.warning(f"Could not backtest {method}: {str(e)}")
                                
                                if len(comparison_results) > 0:
                                    # Plot all methods
                                    fig = go.Figure()
                                    
                                    for method_name, port_df in comparison_results.items():
                                        fig.add_trace(go.Scatter(
                                            x=port_df.index,
                                            y=port_df['value'],
                                            mode='lines',
                                            name=method_name,
                                            line=dict(width=2)
                                        ))
                                    
                                    # Add benchmark
                                    fig.add_trace(go.Scatter(
                                        x=benchmark_df.index,
                                        y=benchmark_df['value'],
                                        mode='lines',
                                        name='Equal Weight Benchmark',
                                        line=dict(width=2, color='black', dash='dash')
                                    ))
                                    
                                    fig.update_layout(
                                        title='All Methods: Out-of-Sample Performance',
                                        xaxis_title='Date',
                                        yaxis_title='Portfolio Value',
                                        hovermode='x unified',
                                        height=500
                                    )
                                    
                                    st.plotly_chart(fig, use_container_width=True)
                                    
                                    # Metrics comparison table
                                    st.markdown("#### Performance Metrics Comparison")
                                    
                                    comparison_metrics = []
                                    for method_name, port_df in comparison_results.items():
                                        metrics = calculate_backtest_metrics(port_df['value'], returns, risk_free_rate)
                                        comparison_metrics.append({
                                            'Method': method_name,
                                            'Total Return': f"{metrics['Total Return']:.2%}",
                                            'Annual Return': f"{metrics['Annual Return']:.2%}",
                                            'Volatility': f"{metrics['Annual Volatility']:.2%}",
                                            'Sharpe': f"{metrics['Sharpe Ratio']:.2f}",
                                            'Sortino': f"{metrics['Sortino Ratio']:.2f}",
                                            'Max DD': f"{metrics['Max Drawdown']:.2%}",
                                            'Calmar': f"{metrics['Calmar Ratio']:.2f}"
                                        })
                                    
                                    # Add benchmark
                                    comparison_metrics.append({
                                        'Method': 'Equal Weight (Benchmark)',
                                        'Total Return': f"{benchmark_metrics['Total Return']:.2%}",
                                        'Annual Return': f"{benchmark_metrics['Annual Return']:.2%}",
                                        'Volatility': f"{benchmark_metrics['Annual Volatility']:.2%}",
                                        'Sharpe': f"{benchmark_metrics['Sharpe Ratio']:.2f}",
                                        'Sortino': f"{benchmark_metrics['Sortino Ratio']:.2f}",
                                        'Max DD': f"{benchmark_metrics['Max Drawdown']:.2%}",
                                        'Calmar': f"{benchmark_metrics['Calmar Ratio']:.2f}"
                                    })
                                    
                                    comparison_df = pd.DataFrame(comparison_metrics)
                                    st.dataframe(comparison_df, hide_index=True, use_container_width=True)
                                    
                                    st.success("""
                                    **Key Insights:**
                                    - **Max Sharpe** typically provides highest risk-adjusted returns
                                    - **Risk Parity** offers more balanced risk exposure
                                    - **HRP** tends to be more stable with lower turnover
                                    - **Min Volatility** minimizes drawdowns at cost of returns
                                    - **Max Diversification** balances correlation reduction
                                    """)
                        else:
                            st.info("Enable 'Compare Methods' in the sidebar to see performance comparison across all optimization methods.")
                
                else:
                    # Original static optimization (non-backtest mode)
                    with st.spinner(f"Optimizing portfolio using {optimization_method}..."):
                        optimal_weights = optimize_portfolio(returns, optimization_method, risk_free_rate)

                        if optimal_weights is not None:
                            metrics = calculate_portfolio_metrics(optimal_weights, returns, risk_free_rate)
                            portfolio_return = metrics['return']
                            portfolio_volatility = metrics['volatility']
                            sharpe_ratio = metrics['sharpe_ratio']

                            st.header(f"Optimized Portfolio: {optimization_method}")
                            
                            method_explanations = {
                                "Max Sharpe": "Maximizes risk-adjusted returns (Sharpe ratio)",
                                "Min Volatility": "Minimizes portfolio volatility/risk",
                                "Risk Parity": "Allocates equal risk contribution from each asset",
                                "Hierarchical Risk Parity": "Uses machine learning clustering for allocation",
                                "Maximum Diversification": "Maximizes the diversification ratio"
                            }
                            st.info(f"**Method:** {method_explanations.get(optimization_method, '')}")
                            
                            col1, col2, col3 = st.columns(3)
                            with col1:
                                st.metric("Expected Annual Return", f"{portfolio_return:.2%}")
                            with col2:
                                st.metric("Expected Annual Volatility", f"{portfolio_volatility:.2%}")
                            with col3:
                                st.metric("Sharpe Ratio", f"{sharpe_ratio:.2f}")
                            
                            st.warning("Enable 'Run Walk-Forward Backtest' for out-of-sample performance analysis!")


        except Exception as e:
            st.error(f"An error occurred during analysis: {e}")
            st.exception(e)
else:
    st.info("Configure your portfolio in the sidebar and click 'Run Analysis'.")
    
    with st.expander("About Advanced Analytics"):
        st.markdown("""
        ### Monte Carlo Simulation
        Simulates thousands of possible future outcomes based on historical return distributions.
        
        **What it does:**
        - Generates random price paths using historical volatility and correlations
        - Accounts for correlation between assets (not just individual volatility)
        - Shows probability distribution of outcomes
        
        **Key metrics:**
        - **Percentiles:** 5th = worst case in 95% of scenarios, 95th = best case
        - **Expected return:** Average across all simulations
        - **Probability of loss:** Likelihood of significant drawdowns
        
        **Why it matters:**
        - Forward-looking risk assessment (not just historical)
        - Shows range of possible outcomes, not just point estimates
        - Standard tool for institutional risk management
        - Helps set realistic expectations
        
        **Limitations:**
        - Assumes returns follow historical distribution
        - Cannot predict black swan events
        - Past volatility may not predict future volatility
        
        ---
        
        ### Rolling Performance Analysis
        Shows how key metrics evolve over time using rolling windows.
        
        **What it shows:**
        - **Rolling Sharpe:** Is performance consistently good or just lucky in one period?
        - **Rolling volatility:** When did risk spike? (market crashes, regime changes)
        - **Rolling drawdown:** Pattern of losses over time
        - **Win rate stability:** Consistency of positive return days
        
        **Why it matters:**
        - **Stability assessment:** Good strategies are consistently good, not just lucky once
        - **Regime identification:** See when strategy works/fails
        - **Risk management:** Identify periods of elevated risk
        - **Interview gold:** "Strategy maintained positive Sharpe in 78% of rolling periods"
        
        **What to look for:**
        - Low volatility of rolling Sharpe = stable strategy
        - Periods of negative Sharpe = times strategy struggled
        - Sharp volatility spikes = regime changes
        
        ---
        
        ### Leverage Analysis
        Models how leverage affects returns to target specific volatility (Risk Parity style).
        
        **How it works:**
        - Calculates current portfolio volatility
        - Applies leverage to hit target volatility
        - Assumes borrowing at risk-free rate (simplified)
        
        **Use cases:**
        - **Risk Parity funds:** Use 2-3x leverage to balance risk across low-vol assets
        - **Target volatility:** Maintain consistent 10-12% volatility
        - **Portable alpha:** Lever up low-vol strategies to equity-like returns
        
        **Key concepts:**
        - **Leverage ratio:** 2x means $2 exposure for every $1 capital
        - **Capital efficiency:** Achieve higher returns without changing strategy
        - **Risk amplification:** Drawdowns are also leveraged!
        
        **Real-world considerations:**
        - Margin rates are 5-8%, NOT risk-free rate
        - Margin calls can force liquidation
        - Leverage costs compound during drawdowns
        - Requires sophisticated risk management
        
        **Interview talking point:**
        "I implemented leverage analysis showing that 2x leverage to target 12% volatility 
        would improve Sharpe from 1.1 to 1.3, but increases max drawdown from -18% to -32%. 
        This demonstrates understanding of risk-parity principles used by firms like Bridgewater."
        
        **Critical:** Leverage is a tool for professionals, not retail traders. Shown here for educational purposes.
        """)
    
    with st.expander("About Walk-Forward Backtesting"):
        st.markdown("""
        ### What is Walk-Forward Analysis?
        Walk-forward analysis is the gold standard for evaluating trading strategies. Unlike simple backtesting:
        
        - **Rolling Optimization:** Portfolio is re-optimized periodically using only past data
        - **Out-of-Sample Testing:** Each period tests on data the model hasn't seen
        - **Realistic Constraints:** Includes transaction costs, rebalancing frequency, and market impact
        - **Regime Analysis:** Shows how strategies perform across different market conditions
        
        ### Why It Matters
        - **Prevents Overfitting:** Ensures strategy works on new data, not just historical
        - **Real-World Performance:** Accounts for costs and practical constraints
        - **Robustness Testing:** Validates strategy across bull/bear markets
        - **Employer Credibility:** Shows you understand production trading systems
        
        ### Parameters Explained
        - **Training Window:** Historical data used for optimization (1-3 years typical)
        - **Rebalance Frequency:** How often to re-optimize (monthly to annually)
        - **Transaction Costs:** Bps charged per trade (10-50 bps typical for stocks)
        
        ### Advanced Features
        
        **Position Constraints:**
        - Min/Max position sizes prevent over-concentration
        - Turnover limits reduce trading costs
        - Common in institutional mandates (e.g., no single position >20%)
        
        **Tax-Aware Optimization:**
        - Models capital gains tax impact on returns
        - Short-term vs long-term holding period tracking
        - Shows tax drag effect on after-tax returns
        - Critical for high-net-worth individual accounts
        
        **Benchmark Tracking:**
        - Compare performance vs S&P 500 or other indices
        - Calculate tracking error (volatility of excess returns)
        - Information Ratio shows risk-adjusted alpha vs benchmark
        - Standard metric for professional fund management
        
        ### Market Regimes Analyzed
        - 2008 Financial Crisis
        - 2009-2020 Bull Market
        - 2020 COVID Crash & Recovery
        - 2022 Bear Market
        - 2023-2024 Recovery
        """)
    
    with st.expander("About the Optimization Methods"):
        st.markdown("""
        ### Max Sharpe Ratio
        Maximizes risk-adjusted returns. Best for investors seeking optimal risk/return tradeoff.
        
        ### Min Volatility
        Minimizes portfolio volatility. Best for risk-averse investors.
        
        ### Risk Parity
        Allocates capital so each asset contributes equally to portfolio risk. Popular with institutional investors.
        
        ### Hierarchical Risk Parity (HRP)
        Uses machine learning (hierarchical clustering) to build portfolios. More stable than traditional mean-variance optimization.
        
        ### Maximum Diversification
        Maximizes the diversification ratio (weighted average volatility / portfolio volatility). Seeks maximum decorrelation.
        """)