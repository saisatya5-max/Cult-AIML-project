import os
import sys
import json
import pandas as pd
import numpy as np

# Ensure the script's directory is in the import search path
# (Required for standard Windows embedded Python environments)
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

# Import custom modules
from data_generator import generate_nifty_data
from data_pipeline import get_processed_data
from predictor import train_and_predict
from portfolio_optimizer import optimize_portfolio
from risk_analyzer import calculate_stock_risk_metrics, calculate_portfolio_risk_metrics
from anomaly_detector import detect_anomalies
from explainability import generate_stock_explanation, generate_portfolio_explanation

def run_backend_pipeline():
    # Load configuration from config.json if available
    config_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "config.json")
    if os.path.exists(config_path):
        try:
            with open(config_path, "r") as f:
                config = json.load(f)
            print("Pipeline: Loaded configurations from config.json")
        except Exception as e:
            print(f"Pipeline: Error loading config.json ({e}), using defaults.")
            config = {}
    else:
        config = {}

    dataset_dir = config.get("dataset_dir", "./dataset")
    output_dir = config.get("output_dir", "./frontend/src/data")
    models_dir = config.get("models_dir", "./models")
    forecast_horizon = config.get("forecast_horizon_days", 5)
    split_date = config.get("train_test_split_date", "2018-01-01")
    risk_free_rate = config.get("risk_free_rate", 0.06)

    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(models_dir, exist_ok=True)
    
    # 1. Ensure NIFTY-50 dataset is available (simulated or real)
    generate_nifty_data(dataset_dir)
    
    # 2. Load stock metadata
    metadata_path = os.path.join(dataset_dir, "metadata.csv")
    if not os.path.exists(metadata_path):
        print("Error: metadata.csv not found!")
        return
    
    meta_df = pd.read_csv(metadata_path)
    symbols = list(meta_df["Symbol"])
    stock_names = dict(zip(meta_df["Symbol"], meta_df["Company Name"]))
    stock_sectors = dict(zip(meta_df["Symbol"], meta_df["Sector"]))
    
    print(f"Pipeline: Found {len(symbols)} stocks in metadata.")
    
    # Storage for processed data
    processed_dfs = {}
    stock_details = {}
    all_anomalies = []
    
    # 3. Process individual stocks (technical analysis, ML predictions, risk metrics, anomalies)
    for sym in symbols:
        print(f"Pipeline: Processing {sym}...")
        try:
            # Load and compute technical indicators
            df = get_processed_data(sym, dataset_dir)
            processed_dfs[sym] = df
            
            # Train forecasting models and save model files
            df_pred, ml_metrics, feat_imp = train_and_predict(
                df, 
                forecast_horizon=forecast_horizon, 
                split_date=split_date, 
                symbol=sym, 
                models_dir=models_dir
            )
            processed_dfs[sym] = df_pred  # Update with predictions
            
            # Detect market anomalies
            anoms = detect_anomalies(df_pred)
            all_anomalies.extend(anoms)
            
        except Exception as e:
            print(f"Error processing {sym}: {e}")
            continue

    # 4. Calculate Market Index returns as the benchmark
    # We will align dates across stocks and average their returns
    all_returns = []
    for sym, df in processed_dfs.items():
        all_returns.append(df[["Date", "Daily_Return"]].rename(columns={"Daily_Return": sym}))
        
    # Merge all returns on Date
    merged_returns = all_returns[0]
    for r in all_returns[1:]:
        merged_returns = pd.merge(merged_returns, r, on="Date", how="outer")
        
    merged_returns = merged_returns.sort_values("Date").set_index("Date")
    # Clean returns for portfolio optimizer
    clean_returns = merged_returns.fillna(0.0)
    
    # Market Index is the average return across all stocks
    market_returns = clean_returns.mean(axis=1)
    
    # 5. Calculate stock risk metrics and natural language explanations
    for sym in symbols:
        if sym not in processed_dfs:
            continue
            
        df = processed_dfs[sym]
        latest_row = df.iloc[-1]
        
        # Calculate risk metrics
        # Align returns index with Date column for correct alignment in risk calculations
        stock_returns = pd.Series(df["Daily_Return"].values, index=df["Date"])
        risk_metrics = calculate_stock_risk_metrics(stock_returns, market_returns, risk_free_rate=risk_free_rate)
        
        # Generate prediction explainability text
        explain_text = generate_stock_explanation(sym, latest_row, feat_imp)
        
        # Export historical prices (last 1000 trading days ~ 4 years of data for clean charts)
        df_chart = df.tail(1000)
        historical_prices = []
        for _, row in df_chart.iterrows():
            historical_prices.append({
                "date": row["Date"],
                "open": float(row["Open"]),
                "high": float(row["High"]),
                "low": float(row["Low"]),
                "close": float(row["Close"]),
                "volume": int(row["Volume"]),
                "sma_20": float(row["SMA_20"]) if not pd.isna(row["SMA_20"]) else None,
                "sma_50": float(row["SMA_50"]) if not pd.isna(row["SMA_50"]) else None,
                "bb_upper": float(row["BB_upper"]) if not pd.isna(row["BB_upper"]) else None,
                "bb_lower": float(row["BB_lower"]) if not pd.isna(row["BB_lower"]) else None,
                "rsi": float(row["RSI"]) if not pd.isna(row["RSI"]) else None,
                "macd_hist": float(row["MACD_hist"]) if not pd.isna(row["MACD_hist"]) else None
            })
            
        stock_details[sym] = {
            "symbol": sym,
            "company_name": stock_names[sym],
            "sector": stock_sectors[sym],
            "latest_price": {
                "date": latest_row["Date"],
                "open": float(latest_row["Open"]),
                "high": float(latest_row["High"]),
                "low": float(latest_row["Low"]),
                "close": float(latest_row["Close"]),
                "change": float(latest_row["Daily_Return"]),
                "volume": int(latest_row["Volume"])
            },
            "risk_metrics": risk_metrics,
            "ml_prediction": {
                "expected_return_5d": float(latest_row["Expected_Return_5d"]),
                "predicted_direction_5d": int(latest_row["Predicted_Direction_5d"]),
                "confidence": float(latest_row["Price_Increase_Probability"]),
                "mae": ml_metrics["regression"]["MAE"],
                "rmse": ml_metrics["regression"]["RMSE"],
                "r2_score": ml_metrics["regression"]["R2_Score"],
                "directional_accuracy": ml_metrics["classification"]["Directional_Accuracy"],
                "precision": ml_metrics["classification"]["Precision"],
                "recall": ml_metrics["classification"]["Recall"],
                "f1_score": ml_metrics["classification"]["F1_Score"]
            },
            "explanation": explain_text,
            "historical_prices": historical_prices,
            "top_features": list(feat_imp.items())[:5]
        }
        
    # 6. Optimize investment portfolios
    expected_returns_series = pd.Series(
        [stock_details[sym]["risk_metrics"]["Annualized_Return"] for sym in symbols if sym in stock_details],
        index=[sym for sym in symbols if sym in stock_details]
    )
    
    # We can adjust expected returns to be a mix of historical returns and recent ML forecasts
    # to show machine learning intelligence in the allocation logic.
    adjusted_expected_returns = expected_returns_series.copy()
    for sym in symbols:
        if sym in processed_dfs:
            latest_row = processed_dfs[sym].iloc[-1]
            ml_forecast = latest_row["Expected_Return_5d"] * 50.4  # Annualize the 5-day return (50.4 periods of 5-days in 252 days)
            # Blended return: 70% historical, 30% forward-looking ML forecast
            adjusted_expected_returns[sym] = 0.7 * expected_returns_series[sym] + 0.3 * ml_forecast
            
    profiles_data, efficient_frontier = optimize_portfolio(clean_returns, adjusted_expected_returns, risk_free_rate=risk_free_rate)
    
    # Compute portfolio risk metrics and descriptions
    portfolios_final = {}
    for profile, p_data in profiles_data.items():
        weights = p_data["weights"]
        
        # Calculate risk stats on historical returns
        p_risk = calculate_portfolio_risk_metrics(weights, clean_returns, market_returns, risk_free_rate=risk_free_rate)
        
        # Merge expected return and Sharpe ratio from optimizer
        p_stats = {
            "expected_return": p_data["expected_return"],
            "volatility": p_data["volatility"],
            "sharpe_ratio": p_data["sharpe_ratio"],
            "sortino_ratio": p_risk["Sortino_Ratio"],
            "max_drawdown": p_risk["Max_Drawdown"],
            "beta": p_risk["Beta"],
            "var_95_daily": p_risk["VaR_95_Daily"]
        }
        
        explain_text = generate_portfolio_explanation(profile, p_stats)
        
        portfolios_final[profile] = {
            "profile": profile,
            "weights": weights,
            "metrics": p_stats,
            "explanation": explain_text
        }
        
    # Save portfolios and efficient frontier
    portfolios_output = {
        "portfolios": portfolios_final,
        "efficient_frontier": efficient_frontier
    }
    with open(os.path.join(output_dir, "portfolios.json"), "w") as f:
        json.dump(portfolios_output, f, indent=2)
    print("Pipeline: Saved portfolios.json")
    
    # 7. Generate Market Summary JSON
    # Sector performances (mean return, mean volatility)
    sector_performances = {}
    for sect in set(stock_sectors.values()):
        sect_syms = [s for s, sec in stock_sectors.items() if sec == sect and s in stock_details]
        if sect_syms:
            mean_ret = np.mean([stock_details[s]["risk_metrics"]["Annualized_Return"] for s in sect_syms])
            mean_vol = np.mean([stock_details[s]["risk_metrics"]["Annualized_Volatility"] for s in sect_syms])
            sector_performances[sect] = {
                "sector": sect,
                "annualized_return": float(round(mean_ret, 4)),
                "annualized_volatility": float(round(mean_vol, 4))
            }
            
    # Sort anomalies by date descending
    all_anomalies.sort(key=lambda x: x["date"], reverse=True)
    # Cap at top 100 recent/severe anomalies
    recent_anomalies = all_anomalies[:100]
    
    market_summary = {
        "as_of_date": max([stock_details[s]["latest_price"]["date"] for s in stock_details]),
        "sector_performance": list(sector_performances.values()),
        "anomalies": recent_anomalies,
        "stocks": [
            {
                "symbol": sym,
                "name": stock_names[sym],
                "sector": stock_sectors[sym],
                "price": stock_details[sym]["latest_price"]["close"],
                "change": stock_details[sym]["latest_price"]["change"],
                "volatility": stock_details[sym]["risk_metrics"]["Annualized_Volatility"],
                "sharpe": stock_details[sym]["risk_metrics"]["Sharpe_Ratio"],
                "prediction_direction": stock_details[sym]["ml_prediction"]["predicted_direction_5d"]
            } for sym in symbols if sym in stock_details
        ]
    }
    
    with open(os.path.join(output_dir, "market_summary.json"), "w") as f:
        json.dump(market_summary, f, indent=2)
    print("Pipeline: Saved market_summary.json")
    
    # Save stock details
    with open(os.path.join(output_dir, "stock_details.json"), "w") as f:
        json.dump(stock_details, f, indent=2)
    print("Pipeline: Saved stock_details.json")
    print("Pipeline: Execution completed successfully!")

if __name__ == "__main__":
    run_backend_pipeline()
