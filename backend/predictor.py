import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, accuracy_score, precision_score, recall_score, f1_score
import warnings
warnings.filterwarnings('ignore')

import os
import pickle

def prepare_prediction_data(df, forecast_horizon=5):
    """Create input features and target labels for machine learning."""
    # Ensure data is sorted by Date
    df = df.sort_values('Date').reset_index(drop=True)
    
    # Target 1 (Regression): 5-day forward return
    df['Target_Return'] = df['Close'].shift(-forecast_horizon) / df['Close'] - 1.0
    
    # Target 2 (Classification): 5-day forward direction (1 = UP, 0 = DOWN/FLAT)
    df['Target_Direction'] = (df['Target_Return'] > 0).astype(int)
    
    # Feature 1: Lagged returns
    df['Lag_Return_1'] = df['Daily_Return'].shift(1)
    df['Lag_Return_2'] = df['Daily_Return'].shift(2)
    df['Lag_Return_3'] = df['Daily_Return'].shift(3)
    df['Lag_Return_5'] = df['Daily_Return'].shift(5)
    
    # Features list
    features = [
        'Daily_Return', 'Lag_Return_1', 'Lag_Return_2', 'Lag_Return_3', 'Lag_Return_5',
        'RSI', 'MACD_hist', 'BB_width', 'ROC', 'Volatility_20d', 'Volatility_60d',
        'Dist_SMA_20', 'Dist_SMA_50', 'Dist_SMA_200', 'Dist_BB_upper', 'Dist_BB_lower'
    ]
    
    # Drop rows with NaN (rolling features or shifted targets)
    df_clean = df.dropna(subset=features + ['Target_Return']).copy()
    
    return df_clean, features

def train_and_predict(df, forecast_horizon=5, split_date='2018-01-01', symbol=None, models_dir=None):
    """Train forecasting models using chronological splits and return predictions/metrics."""
    df_clean, feature_cols = prepare_prediction_data(df, forecast_horizon)
    
    if len(df_clean) < 100:
        return df_clean, {}, {}
        
    # Split chronologically
    train_idx = df_clean['Date'] < split_date
    test_idx = df_clean['Date'] >= split_date
    
    df_train = df_clean[train_idx]
    df_test = df_clean[test_idx]
    
    X_train = df_train[feature_cols]
    y_train_ret = df_train['Target_Return']
    y_train_dir = df_train['Target_Direction']
    
    X_test = df_test[feature_cols]
    y_test_ret = df_test['Target_Return']
    y_test_dir = df_test['Target_Direction']
    
    # Scale features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    X_all_scaled = scaler.transform(df_clean[feature_cols])
    
    # ---------------------------
    # 1. Regression Models (Return Forecasting)
    # ---------------------------
    # Ridge regression for baseline
    ridge_model = Ridge(alpha=10.0)
    ridge_model.fit(X_train_scaled, y_train_ret)
    
    # Random Forest Regressor
    rf_reg = RandomForestRegressor(n_estimators=100, max_depth=6, random_state=42, n_jobs=-1)
    rf_reg.fit(X_train_scaled, y_train_ret)
    
    # Predict on test
    pred_ret_test = rf_reg.predict(X_test_scaled)
    
    # Evaluation metrics
    mae = mean_absolute_error(y_test_ret, pred_ret_test)
    rmse = np.sqrt(mean_squared_error(y_test_ret, pred_ret_test))
    r2 = r2_score(y_test_ret, pred_ret_test)
    
    # Predict on all data
    pred_ret_all = rf_reg.predict(X_all_scaled)
    df_clean['Expected_Return_5d'] = pred_ret_all
    
    # ---------------------------
    # 2. Classification Models (Directional Forecasting)
    # ---------------------------
    # Random Forest Classifier
    rf_clf = RandomForestClassifier(n_estimators=100, max_depth=6, random_state=42, n_jobs=-1)
    rf_clf.fit(X_train_scaled, y_train_dir)
    
    # Predict on test
    pred_dir_test = rf_clf.predict(X_test_scaled)
    
    # Evaluation metrics
    acc = accuracy_score(y_test_dir, pred_dir_test)
    prec = precision_score(y_test_dir, pred_dir_test)
    rec = recall_score(y_test_dir, pred_dir_test)
    f1 = f1_score(y_test_dir, pred_dir_test)
    
    # Predict on all data
    pred_dir_all = rf_clf.predict(X_all_scaled)
    df_clean['Predicted_Direction_5d'] = pred_dir_all
    
    # Add probability of price increase
    pred_prob_all = rf_clf.predict_proba(X_all_scaled)[:, 1]
    df_clean['Price_Increase_Probability'] = pred_prob_all
    
    # Save the scaler, rf_reg, and rf_clf models if models_dir is provided
    if models_dir and symbol:
        os.makedirs(models_dir, exist_ok=True)
        with open(os.path.join(models_dir, f"{symbol}_scaler.pkl"), "wb") as f:
            pickle.dump(scaler, f)
        with open(os.path.join(models_dir, f"{symbol}_rf_reg.pkl"), "wb") as f:
            pickle.dump(rf_reg, f)
        with open(os.path.join(models_dir, f"{symbol}_rf_clf.pkl"), "wb") as f:
            pickle.dump(rf_clf, f)
            
    # Aggregate test metrics
    metrics = {
        "regression": {
            "MAE": float(round(mae, 4)),
            "RMSE": float(round(rmse, 4)),
            "R2_Score": float(round(r2, 4))
        },
        "classification": {
            "Directional_Accuracy": float(round(acc, 4)),
            "Precision": float(round(prec, 4)),
            "Recall": float(round(rec, 4)),
            "F1_Score": float(round(f1, 4))
        }
    }
    
    # ---------------------------
    # 3. Explainability - Feature Importances
    # ---------------------------
    importances = rf_clf.feature_importances_
    feat_imp_dict = {feature_cols[i]: float(round(importances[i], 4)) for i in range(len(feature_cols))}
    # Sort by importance descending
    sorted_feat_imp = dict(sorted(feat_imp_dict.items(), key=lambda item: item[1], reverse=True))
    
    return df_clean, metrics, sorted_feat_imp

if __name__ == "__main__":
    from data_pipeline import get_processed_data
    try:
        df = get_processed_data("RELIANCE")
        df_pred, metrics, feat_imp = train_and_predict(df)
        print("Model training successful:")
        print("Metrics:", metrics)
        print("Top 5 Feature Importances:", list(feat_imp.items())[:5])
        print(df_pred[["Date", "Close", "Expected_Return_5d", "Predicted_Direction_5d", "Price_Increase_Probability"]].tail())
    except Exception as e:
        print("Model training error:", e)
