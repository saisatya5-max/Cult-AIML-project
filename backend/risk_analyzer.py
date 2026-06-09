import numpy as np
import pandas as pd

def calculate_max_drawdown(daily_returns):
    """Calculate the maximum drawdown percentage from daily returns."""
    if len(daily_returns) == 0:
        return 0.0
    # Add 1.0 to get multiplier and calculate cumulative wealth index
    cum_returns = (1.0 + daily_returns).cumprod()
    # Peak value up to each point
    running_max = cum_returns.cummax()
    # Drawdown up to each point
    drawdowns = (cum_returns - running_max) / (running_max + 1e-10)
    # Return minimum drawdown
    return float(drawdowns.min())

def calculate_sortino_ratio(daily_returns, risk_free_rate_daily, annualized_return):
    """Calculate the Sortino Ratio using downside deviation."""
    excess_returns = daily_returns - risk_free_rate_daily
    # Focus only on negative returns (downside deviation)
    negative_returns = excess_returns[excess_returns < 0]
    
    if len(negative_returns) < 2:
        return 0.0
        
    downside_deviation_annual = negative_returns.std() * np.sqrt(252)
    
    # Sortino = Annualized Excess Return / Downside Volatility
    sortino = (annualized_return - (risk_free_rate_daily * 252)) / (downside_deviation_annual + 1e-10)
    return float(sortino)

def calculate_var_95(daily_returns):
    """Calculate daily Value at Risk (VaR) at 95% confidence level using historical method."""
    if len(daily_returns) == 0:
        return 0.0
    # 5th percentile of daily returns
    var_daily = np.percentile(daily_returns, 5)
    return float(var_daily)

def calculate_stock_risk_metrics(daily_returns, market_returns, risk_free_rate=0.06):
    """
    Calculate comprehensive historical risk metrics for a stock.
    
    Parameters:
    - daily_returns: Pandas Series of stock daily returns.
    - market_returns: Pandas Series of market index daily returns.
    - risk_free_rate: Annualized risk-free rate.
    
    Returns:
    - Dict of risk metrics.
    """
    # Clean data (drop NaNs)
    df_temp = pd.DataFrame({"stock": daily_returns, "market": market_returns}).dropna()
    s_ret = df_temp["stock"]
    m_ret = df_temp["market"]
    
    if len(s_ret) < 10:
        return {
            "Annualized_Return": 0.0,
            "Annualized_Volatility": 0.0,
            "Sharpe_Ratio": 0.0,
            "Sortino_Ratio": 0.0,
            "Max_Drawdown": 0.0,
            "Beta": 1.0,
            "VaR_95_Daily": 0.0
        }
        
    rf_daily = risk_free_rate / 252.0
    
    # 1. Annualized Return and Volatility
    mean_daily_ret = s_ret.mean()
    ann_return = mean_daily_ret * 252
    ann_vol = s_ret.std() * np.sqrt(252)
    
    # 2. Sharpe Ratio
    sharpe = (ann_return - risk_free_rate) / (ann_vol + 1e-10)
    
    # 3. Sortino Ratio
    sortino = calculate_sortino_ratio(s_ret, rf_daily, ann_return)
    
    # 4. Maximum Drawdown
    max_dd = calculate_max_drawdown(s_ret)
    
    # 5. Value at Risk (VaR 95%)
    var_95 = calculate_var_95(s_ret)
    
    # 6. Beta (Covariance of stock/market divided by Variance of market)
    covariance = s_ret.cov(m_ret)
    market_variance = m_ret.var()
    beta = covariance / (market_variance + 1e-10)
    
    return {
        "Annualized_Return": float(round(ann_return, 4)),
        "Annualized_Volatility": float(round(ann_vol, 4)),
        "Sharpe_Ratio": float(round(sharpe, 4)),
        "Sortino_Ratio": float(round(sortino, 4)),
        "Max_Drawdown": float(round(max_dd, 4)),
        "Beta": float(round(beta, 4)),
        "VaR_95_Daily": float(round(var_95, 4))
    }

def calculate_portfolio_risk_metrics(weights_dict, returns_df, market_returns, risk_free_rate=0.06):
    """
    Calculate comprehensive historical risk metrics for an optimized portfolio.
    """
    symbols = list(weights_dict.keys())
    weights = np.array([weights_dict[sym] for sym in symbols])
    
    portfolio_daily_returns = np.zeros(len(returns_df))
    for i, sym in enumerate(symbols):
        portfolio_daily_returns += returns_df[sym] * weights[i]
        
    portfolio_daily_returns = pd.Series(portfolio_daily_returns, index=returns_df.index)
    
    return calculate_stock_risk_metrics(portfolio_daily_returns, market_returns, risk_free_rate)

if __name__ == "__main__":
    # Test on dummy data
    np.random.seed(42)
    dummy_stock = pd.Series(np.random.normal(0.0004, 0.012, 1000))
    dummy_market = pd.Series(np.random.normal(0.0003, 0.010, 1000))
    
    metrics = calculate_stock_risk_metrics(dummy_stock, dummy_market)
    print("Risk Assessment Metrics Test:")
    for k, v in metrics.items():
        print(f"  {k}: {v}")
