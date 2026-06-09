import numpy as np
import pandas as pd
from scipy.optimize import minimize

def optimize_portfolio(returns_df, expected_returns, risk_free_rate=0.06):
    """
    Perform Mean-Variance Optimization for different investor profiles.
    
    Parameters:
    - returns_df: DataFrame of historical daily returns for each stock.
    - expected_returns: Series of expected annualized returns for each stock.
    - risk_free_rate: Annualized risk-free interest rate (default 6% for India).
    
    Returns:
    - Dict containing allocations, return, volatility, and Sharpe ratio for each profile.
    - List of coordinates (volatility, return) representing the Efficient Frontier.
    """
    symbols = list(returns_df.columns)
    num_assets = len(symbols)
    
    # Calculate annualized covariance matrix
    cov_matrix = returns_df.cov() * 252
    
    # Define optimization helper functions
    def portfolio_stats(weights):
        weights = np.array(weights)
        p_return = np.sum(expected_returns * weights)
        p_vol = np.sqrt(np.dot(weights.T, np.dot(cov_matrix, weights)))
        p_sharpe = (p_return - risk_free_rate) / (p_vol + 1e-10)
        return p_return, p_vol, p_sharpe

    # Constraints and Bounds
    # 1. Sum of weights = 1
    constraints = ({'type': 'eq', 'fun': lambda w: np.sum(w) - 1.0})
    # 2. No short selling, and cap individual asset weight at 35% for diversification
    bounds = tuple((0.0, 0.35) for _ in range(num_assets))
    
    # Initial guess: equal weighting
    init_weights = [1.0 / num_assets] * num_assets
    
    # ---------------------------
    # 1. Conservative Profile: Minimize Volatility (Min Variance Portfolio)
    # ---------------------------
    min_vol_obj = lambda w: portfolio_stats(w)[1]
    res_cons = minimize(min_vol_obj, init_weights, method='SLSQP', bounds=bounds, constraints=constraints)
    cons_weights = res_cons.x
    cons_ret, cons_vol, cons_sharpe = portfolio_stats(cons_weights)
    
    # ---------------------------
    # 2. Balanced Profile: Maximize Sharpe Ratio
    # ---------------------------
    max_sharpe_obj = lambda w: -portfolio_stats(w)[2]
    res_bal = minimize(max_sharpe_obj, init_weights, method='SLSQP', bounds=bounds, constraints=constraints)
    bal_weights = res_bal.x
    bal_ret, bal_vol, bal_sharpe = portfolio_stats(bal_weights)
    
    # ---------------------------
    # 3. Aggressive Profile: Maximize Utility (High return, low risk aversion)
    # Objective: Minimize -(Expected Return - 1.0 * Volatility^2)
    # ---------------------------
    agg_utility_obj = lambda w: -(portfolio_stats(w)[0] - 0.8 * (portfolio_stats(w)[1] ** 2))
    res_agg = minimize(agg_utility_obj, init_weights, method='SLSQP', bounds=bounds, constraints=constraints)
    agg_weights = res_agg.x
    agg_ret, agg_vol, agg_sharpe = portfolio_stats(agg_weights)
    
    # ---------------------------
    # 4. Generate Efficient Frontier
    # ---------------------------
    # Get range of expected returns
    min_ret = cons_ret
    # Find max return possible under bounds
    max_ret_obj = lambda w: -portfolio_stats(w)[0]
    res_max_ret = minimize(max_ret_obj, init_weights, method='SLSQP', bounds=bounds, constraints=constraints)
    max_ret = portfolio_stats(res_max_ret.x)[0]
    
    target_returns = np.linspace(min_ret, max_ret, 30)
    efficient_frontier = []
    
    for target in target_returns:
        # Minimize volatility subject to target return
        vol_obj = lambda w: portfolio_stats(w)[1]
        target_constraint = ({'type': 'eq', 'fun': lambda w: np.sum(w) - 1.0},
                             {'type': 'eq', 'fun': lambda w: portfolio_stats(w)[0] - target})
        res_frontier = minimize(vol_obj, init_weights, method='SLSQP', bounds=bounds, constraints=target_constraint)
        if res_frontier.success:
            vol = portfolio_stats(res_frontier.x)[1]
            efficient_frontier.append({"volatility": float(round(vol, 4)), "return": float(round(target, 4))})
            
    # Package results
    profiles_data = {
        "Conservative": {
            "weights": {symbols[i]: float(round(cons_weights[i], 4)) for i in range(num_assets)},
            "expected_return": float(round(cons_ret, 4)),
            "volatility": float(round(cons_vol, 4)),
            "sharpe_ratio": float(round(cons_sharpe, 4))
        },
        "Balanced": {
            "weights": {symbols[i]: float(round(bal_weights[i], 4)) for i in range(num_assets)},
            "expected_return": float(round(bal_ret, 4)),
            "volatility": float(round(bal_vol, 4)),
            "sharpe_ratio": float(round(bal_sharpe, 4))
        },
        "Aggressive": {
            "weights": {symbols[i]: float(round(agg_weights[i], 4)) for i in range(num_assets)},
            "expected_return": float(round(agg_ret, 4)),
            "volatility": float(round(agg_vol, 4)),
            "sharpe_ratio": float(round(agg_sharpe, 4))
        }
    }
    
    return profiles_data, efficient_frontier

if __name__ == "__main__":
    # Test optimizer with dummy return data
    assets = ["RELIANCE", "TCS", "INFY", "HDFCBANK", "ITC"]
    np.random.seed(42)
    dummy_returns = pd.DataFrame(np.random.normal(0.0005, 0.015, (1000, 5)), columns=assets)
    expected = pd.Series([0.15, 0.18, 0.16, 0.14, 0.11], index=assets)
    
    try:
        profiles, frontier = optimize_portfolio(dummy_returns, expected)
        print("Portfolio Optimization successful:")
        for name, data in profiles.items():
            print(f"\nProfile: {name}")
            print(f"  Return: {data['expected_return']:.2%}, Volatility: {data['volatility']:.2%}, Sharpe: {data['sharpe_ratio']:.2f}")
            print("  Top assets:", sorted(data["weights"].items(), key=lambda x: x[1], reverse=True)[:3])
        print(f"Frontier calculated: {len(frontier)} points.")
    except Exception as e:
        print("Portfolio Optimization error:", e)
