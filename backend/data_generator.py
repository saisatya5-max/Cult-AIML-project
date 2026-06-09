import os
import numpy as np
import pandas as pd
from datetime import datetime, timedelta

def generate_nifty_data(target_dir="./dataset"):
    # Stock configuration: Symbol, Name, Sector, Initial Price, Annual Drift, Annual Volatility, Beta
    stocks_config = [
        {"symbol": "RELIANCE", "name": "Reliance Industries Ltd.", "sector": "Energy", "init_price": 50.0, "drift": 0.14, "vol": 0.28, "beta": 1.1},
        {"symbol": "TCS", "name": "Tata Consultancy Services Ltd.", "sector": "Information Technology", "init_price": 120.0, "drift": 0.16, "vol": 0.25, "beta": 0.8},
        {"symbol": "INFY", "name": "Infosys Ltd.", "sector": "Information Technology", "init_price": 80.0, "drift": 0.15, "vol": 0.27, "beta": 0.9},
        {"symbol": "HDFCBANK", "name": "HDFC Bank Ltd.", "sector": "Banking", "init_price": 40.0, "drift": 0.15, "vol": 0.24, "beta": 1.0},
        {"symbol": "ICICIBANK", "name": "ICICI Bank Ltd.", "sector": "Banking", "init_price": 30.0, "drift": 0.13, "vol": 0.30, "beta": 1.2},
        {"symbol": "SBIN", "name": "State Bank of India", "sector": "Banking", "init_price": 25.0, "drift": 0.10, "vol": 0.35, "beta": 1.3},
        {"symbol": "ITC", "name": "ITC Ltd.", "sector": "Consumer Goods", "init_price": 15.0, "drift": 0.11, "vol": 0.22, "beta": 0.6},
        {"symbol": "HINDUNILVR", "name": "Hindustan Unilever Ltd.", "sector": "Consumer Goods", "init_price": 100.0, "drift": 0.13, "vol": 0.20, "beta": 0.5},
        {"symbol": "SUNPHARMA", "name": "Sun Pharmaceutical Industries Ltd.", "sector": "Pharmaceuticals", "init_price": 20.0, "drift": 0.12, "vol": 0.32, "beta": 0.7},
        {"symbol": "LT", "name": "Larsen & Toubro Ltd.", "sector": "Manufacturing", "init_price": 60.0, "drift": 0.12, "vol": 0.29, "beta": 1.15}
    ]
    
    os.makedirs(target_dir, exist_ok=True)
    
    # Check if files already exist
    existing_files = [f for f in os.listdir(target_dir) if f.endswith('.csv') and f != 'metadata.csv']
    if len(existing_files) >= 5:
        print(f"Data Generator: Found {len(existing_files)} CSV files in '{target_dir}'. Skipping simulation.")
        return
        
    print(f"Data Generator: Simulating high-fidelity NIFTY-50 historical data (2000-2021) in '{target_dir}'...")
    
    # Generate business dates from Jan 3, 2000 to April 30, 2021
    start_date = datetime(2000, 1, 3)
    end_date = datetime(2021, 4, 30)
    
    dates = []
    curr = start_date
    while curr <= end_date:
        if curr.weekday() < 5:  # Monday to Friday
            dates.append(curr)
        curr += timedelta(days=1)
        
    num_days = len(dates)
    dt = 1.0 / 252.0  # Daily time step
    
    # Seed for reproducibility
    np.random.seed(42)
    
    # 1. Market factor generation (GBM with macro cycles/crashes)
    market_returns = np.zeros(num_days)
    for t in range(num_days):
        date = dates[t]
        year = date.year
        
        # Base annual drift & vol for the market
        market_drift = 0.08
        market_vol = 0.18
        
        # Superimpose macro crises
        # A. 2008 Financial Crisis (Peak in Jan 2008, trough in Nov 2008)
        if year == 2008:
            if date.month <= 10:
                market_drift = -0.65  # Sharp bear market
                market_vol = 0.45
            else:
                market_drift = -0.10
                market_vol = 0.35
        elif year == 2009:
            # 2009 recovery
            market_drift = 0.40  # Bull recovery
            market_vol = 0.30
            
        # B. 2020 COVID-19 Crash (Feb 15 to Mar 25)
        elif year == 2020:
            if (date.month == 2 and date.day >= 15) or (date.month == 3 and date.day <= 25):
                market_drift = -3.50  # Instantaneous crash
                market_vol = 0.70
            elif date.month >= 4:
                market_drift = 0.60  # V-shaped recovery
                market_vol = 0.35
                
        # Generate market daily return
        market_returns[t] = (market_drift - 0.5 * market_vol**2) * dt + market_vol * np.sqrt(dt) * np.random.normal()
        
    # 2. Generate stock prices based on Sector factors and Market beta
    sector_factors = {
        "Energy": np.random.normal(0, 0.15, num_days) * np.sqrt(dt),
        "Information Technology": np.random.normal(0, 0.18, num_days) * np.sqrt(dt),
        "Banking": np.random.normal(0, 0.22, num_days) * np.sqrt(dt),
        "Consumer Goods": np.random.normal(0, 0.10, num_days) * np.sqrt(dt),
        "Pharmaceuticals": np.random.normal(0, 0.14, num_days) * np.sqrt(dt),
        "Manufacturing": np.random.normal(0, 0.16, num_days) * np.sqrt(dt)
    }
    
    # Add systemic sector shifts (e.g. IT boom in 2000/2020, Pharma boom in 2020)
    for t, date in enumerate(dates):
        year = date.year
        if year == 2000:
            sector_factors["Information Technology"][t] += 0.25 * dt  # Dotcom boom residual
        if year == 2020 and date.month >= 3:
            sector_factors["Pharmaceuticals"][t] += 0.35 * dt  # COVID pharma boom
            sector_factors["Information Technology"][t] += 0.20 * dt  # Remote work boom
            sector_factors["Banking"][t] -= 0.15 * dt  # Banking credit risk
            
    # Generate CSV files
    for config in stocks_config:
        symbol = config["symbol"]
        sector = config["sector"]
        init_price = config["init_price"]
        stock_vol = config["vol"]
        beta = config["beta"]
        
        prices = [init_price]
        volumes = []
        turnovers = []
        
        # Calculate daily prices
        for t in range(1, num_days):
            # Stock return is composed of: Market return * Beta + Sector Factor + Idiosyncratic risk
            market_part = beta * market_returns[t]
            sector_part = sector_factors[sector][t]
            idiosyncratic_part = (stock_vol * 0.7) * np.sqrt(dt) * np.random.normal()
            
            daily_return = market_part + sector_part + idiosyncratic_part
            # Cap extreme daily returns to keep it realistic
            daily_return = np.clip(daily_return, -0.15, 0.15)
            
            new_price = prices[-1] * np.exp(daily_return)
            prices.append(new_price)
            
        # Build Open, High, Low, Close, Volume, Turnover
        df_list = []
        for t in range(num_days):
            date_str = dates[t].strftime('%Y-%m-%d')
            close_val = prices[t]
            
            # Simulated open is close of yesterday with a tiny gap
            if t == 0:
                open_val = close_val * (1.0 + np.random.normal(0, 0.005))
            else:
                open_val = prices[t-1] * (1.0 + np.random.normal(0, 0.003))
                
            # Ensure high is above max(open, close) and low is below min(open, close)
            max_oc = max(open_val, close_val)
            min_oc = min(open_val, close_val)
            
            # High/Low spreads expand during volatile periods (using absolute returns as proxy)
            # Market returns standard deviation is high in 2008 and 2020
            ret_abs = abs(close_val / open_val - 1.0)
            volatility_factor = max(0.005, ret_abs * 0.8 + np.random.uniform(0.002, 0.015))
            
            high_val = max_oc * (1.0 + volatility_factor)
            low_val = min_oc * (1.0 - volatility_factor)
            
            # Volume: base volume * price factor, surges in crash dates
            base_vol = 500000.0
            if symbol in ["RELIANCE", "TCS", "INFY"]:
                base_vol = 1500000.0  # Large cap liquid stocks
                
            # Crash multipliers for volume
            vol_mult = 1.0
            year = dates[t].year
            month = dates[t].month
            day = dates[t].day
            if year == 2008 and month in [9, 10]:
                vol_mult = np.random.uniform(2.5, 5.0)
            elif year == 2020 and month == 3:
                vol_mult = np.random.uniform(3.0, 6.0)
            else:
                # Normal volume variance
                vol_mult = np.random.uniform(0.5, 1.8)
                
            volume = int(base_vol * vol_mult * (1.0 + (100.0 / close_val)**0.2))
            # Turnover in lakhs (1 Lakh = 100,000 INR)
            # Turnover = Volume * Price
            turnover = float(volume * close_val / 100000.0)
            
            df_list.append({
                "Date": date_str,
                "Symbol": symbol,
                "Series": "EQ",
                "Prev Close": round(prices[t-1] if t > 0 else close_val, 2),
                "Open": round(open_val, 2),
                "High": round(high_val, 2),
                "Low": round(low_val, 2),
                "Last": round(close_val * (1.0 + np.random.normal(0, 0.001)), 2),
                "Close": round(close_val, 2),
                "VWAP": round((open_val + high_val + low_val + close_val) / 4.0, 2),
                "Volume": volume,
                "Turnover": round(turnover, 2),
                "Trades": int(volume * np.random.uniform(0.02, 0.08)),
                "Deliverable Volume": int(volume * np.random.uniform(0.3, 0.6)),
                "%Deliverble": round(np.random.uniform(0.35, 0.65), 4)
            })
            
        # Save to CSV
        df = pd.DataFrame(df_list)
        df.to_csv(os.path.join(target_dir, f"{symbol}.csv"), index=False)
        print(f"Data Generator: Saved {len(df)} rows for {symbol} to {os.path.join(target_dir, f'{symbol}.csv')}")
        
    # Write metadata file
    meta_list = [{"Symbol": c["symbol"], "Company Name": c["name"], "Sector": c["sector"]} for c in stocks_config]
    pd.DataFrame(meta_list).to_csv(os.path.join(target_dir, "metadata.csv"), index=False)
    print("Data Generator: Saved metadata.csv")

if __name__ == "__main__":
    generate_nifty_data()
