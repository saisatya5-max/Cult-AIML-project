import numpy as np
import pandas as pd

def detect_anomalies(df):
    """
    Scan historical stock data for unusual market anomalies.
    
    Parameters:
    - df: DataFrame of stock daily records (Date, Close, Open, High, Low, Volume).
    
    Returns:
    - List of dicts representing anomaly events.
    """
    df = df.sort_values('Date').reset_index(drop=True)
    anomalies = []
    
    # Calculate benchmarks
    df['HL_Pct'] = (df['High'] - df['Low']) / (df['Low'] + 1e-10)
    df['HL_Pct_Mean'] = df['HL_Pct'].rolling(window=20).mean()
    df['HL_Pct_Std'] = df['HL_Pct'].rolling(window=20).std()
    
    df['Vol_Mean'] = df['Volume'].rolling(window=20).mean()
    
    # Standard deviation of returns for drawdown detection
    # pct_change is daily return
    df['Ret_Mean'] = df['Daily_Return'].rolling(window=20).mean()
    df['Ret_Std'] = df['Daily_Return'].rolling(window=20).std()
    
    # Start scanning from index 20 (where rolling calculations are valid)
    for i in range(20, len(df)):
        row = df.iloc[i]
        date_str = row['Date']
        symbol = row['Symbol']
        close_val = row['Close']
        
        # 1. Extreme Drawdown
        # Daily return is less than rolling mean - 3.0 * rolling std
        if row['Daily_Return'] < (row['Ret_Mean'] - 3.0 * row['Ret_Std']) and row['Daily_Return'] < -0.04:
            anomalies.append({
                "date": date_str,
                "symbol": symbol,
                "type": "Extreme Drawdown",
                "severity": "High" if row['Daily_Return'] < -0.08 else "Medium",
                "value": f"{row['Daily_Return']:.2%}",
                "description": f"Price dropped by {row['Daily_Return']:.2%} in a single day, exceeding 3 standard deviations."
            })
            
        # 2. Volatility Spike
        # Daily high-low percentage range exceeds 20-day average by 2.5 std devs
        if row['HL_Pct'] > (row['HL_Pct_Mean'] + 2.5 * row['HL_Pct_Std']) and row['HL_Pct'] > 0.03:
            anomalies.append({
                "date": date_str,
                "symbol": symbol,
                "type": "Volatility Spike",
                "severity": "High" if row['HL_Pct'] > 0.08 else "Medium",
                "value": f"{row['HL_Pct']:.2%}",
                "description": f"Intraday trading range expanded to {row['HL_Pct']:.2%}, signaling a massive volatility spike."
            })
            
        # 3. Volume Surge
        # Traded volume exceeds 3x the 20-day average
        if row['Volume'] > 3.0 * row['Vol_Mean']:
            mult = row['Volume'] / (row['Vol_Mean'] + 1e-10)
            anomalies.append({
                "date": date_str,
                "symbol": symbol,
                "type": "Volume Surge",
                "severity": "High" if mult > 5.0 else "Medium",
                "value": f"{mult:.1f}x",
                "description": f"Traded volume surged to {mult:.1f}x its 20-day moving average ({int(row['Volume']):,} shares)."
            })
            
    return anomalies

if __name__ == "__main__":
    from data_pipeline import get_processed_data
    try:
        df = get_processed_data("RELIANCE")
        anoms = detect_anomalies(df)
        print("Anomaly Detection successful:")
        print(f"Detected {len(anoms)} anomalies.")
        if len(anoms) > 0:
            print("Sample Anomaly:", anoms[0])
    except Exception as e:
        print("Anomaly Detection error:", e)
