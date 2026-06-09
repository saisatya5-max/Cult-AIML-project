import os
import pandas as pd
import numpy as np

def calculate_rsi(series, period=14):
    """Calculate Relative Strength Index (RSI) using Wilders Smoothing."""
    delta = series.diff()
    gain = (delta.clip(lower=0)).copy()
    loss = (-delta.clip(upper=0)).copy()
    
    # Use exponential moving average for smoothing
    avg_gain = gain.ewm(com=period - 1, adjust=False).mean()
    avg_loss = loss.ewm(com=period - 1, adjust=False).mean()
    
    rs = avg_gain / (avg_loss + 1e-10)
    rsi = 100 - (100 / (1 + rs))
    return rsi

def calculate_macd(series, fast=12, slow=26, signal=9):
    """Calculate Moving Average Convergence Divergence (MACD)."""
    ema_fast = series.ewm(span=fast, adjust=False).mean()
    ema_slow = series.ewm(span=slow, adjust=False).mean()
    macd_line = ema_fast - ema_slow
    signal_line = macd_line.ewm(span=signal, adjust=False).mean()
    macd_hist = macd_line - signal_line
    return macd_line, signal_line, macd_hist

def calculate_bollinger_bands(series, period=20, num_std=2):
    """Calculate Bollinger Bands (Upper, Lower, Middle, and Band Width)."""
    middle_band = series.rolling(window=period).mean()
    rolling_std = series.rolling(window=period).std()
    upper_band = middle_band + (rolling_std * num_std)
    lower_band = middle_band - (rolling_std * num_std)
    band_width = (upper_band - lower_band) / (middle_band + 1e-10)
    return upper_band, middle_band, lower_band, band_width

def compute_features(df):
    """Compute technical indicators and features from stock price DataFrame."""
    # Ensure sorted by Date
    df = df.sort_values('Date').reset_index(drop=True)
    close_prices = df['Close']
    
    # 1. Simple Moving Averages
    df['SMA_20'] = close_prices.rolling(window=20).mean()
    df['SMA_50'] = close_prices.rolling(window=50).mean()
    df['SMA_200'] = close_prices.rolling(window=200).mean()
    
    # 2. Exponential Moving Averages
    df['EMA_12'] = close_prices.ewm(span=12, adjust=False).mean()
    df['EMA_26'] = close_prices.ewm(span=26, adjust=False).mean()
    
    # 3. Relative Strength Index (RSI)
    df['RSI'] = calculate_rsi(close_prices, period=14)
    
    # 4. MACD
    df['MACD_line'], df['MACD_signal'], df['MACD_hist'] = calculate_macd(close_prices)
    
    # 5. Bollinger Bands
    df['BB_upper'], df['BB_middle'], df['BB_lower'], df['BB_width'] = calculate_bollinger_bands(close_prices)
    
    # 6. Momentum Indicators
    df['ROC'] = (close_prices.diff(10) / (close_prices.shift(10) + 1e-10)) * 100
    
    # 7. Volatility Indicators & Returns
    # Daily simple returns
    df['Daily_Return'] = close_prices.pct_change()
    
    # Annualized rolling volatility (20-day and 60-day)
    df['Volatility_20d'] = df['Daily_Return'].rolling(window=20).std() * np.sqrt(252)
    df['Volatility_60d'] = df['Daily_Return'].rolling(window=60).std() * np.sqrt(252)
    
    # Relative positions (valuable features for ML models)
    df['Dist_SMA_20'] = (close_prices - df['SMA_20']) / (df['SMA_20'] + 1e-10)
    df['Dist_SMA_50'] = (close_prices - df['SMA_50']) / (df['SMA_50'] + 1e-10)
    df['Dist_SMA_200'] = (close_prices - df['SMA_200']) / (df['SMA_200'] + 1e-10)
    df['Dist_BB_upper'] = (df['BB_upper'] - close_prices) / (close_prices + 1e-10)
    df['Dist_BB_lower'] = (close_prices - df['BB_lower']) / (close_prices + 1e-10)
    
    # Drop rows where indicators are NaN (due to rolling windows up to 200)
    # But keep the Date index, so we can align outputs
    return df

def get_processed_data(symbol, dataset_dir="./dataset"):
    """Load stock data and engineer features."""
    filepath = os.path.join(dataset_dir, f"{symbol}.csv")
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"Stock data for {symbol} not found at {filepath}")
        
    df = pd.read_csv(filepath)
    df = compute_features(df)
    return df

if __name__ == "__main__":
    # Test on single stock if run directly
    try:
        df = get_processed_data("RELIANCE")
        print("Data Pipeline test successful:")
        print(df[["Date", "Symbol", "Close", "SMA_20", "RSI", "MACD_hist", "Volatility_20d"]].dropna().tail())
    except Exception as e:
        print("Data Pipeline test error:", e)
