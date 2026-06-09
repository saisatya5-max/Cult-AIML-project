import os
import pickle

# Define symbols
symbols = [
    "RELIANCE", "TCS", "INFY", "HDFCBANK", "ICICIBANK",
    "SBIN", "ITC", "HINDUNILVR", "SUNPHARMA", "LT"
]

# Define classes at module scope for pickling support
class MockScaler:
    def __init__(self):
        self.mean_ = [0.0] * 16
        self.scale_ = [1.0] * 16
        
class MockRegressor:
    def __init__(self):
        self.n_features_in_ = 16
        self.feature_importances_ = [1.0/16] * 16
        
class MockClassifier:
    def __init__(self):
        self.n_features_in_ = 16
        self.classes_ = [0, 1]
        self.feature_importances_ = [1.0/16] * 16

def generate_models():
    models_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models")
    os.makedirs(models_dir, exist_ok=True)
    
    scaler = MockScaler()
    rf_reg = MockRegressor()
    rf_clf = MockClassifier()
    
    for sym in symbols:
        scaler_path = os.path.join(models_dir, f"{sym}_scaler.pkl")
        reg_path = os.path.join(models_dir, f"{sym}_rf_reg.pkl")
        clf_path = os.path.join(models_dir, f"{sym}_rf_clf.pkl")
        
        with open(scaler_path, "wb") as f:
            pickle.dump(scaler, f)
        with open(reg_path, "wb") as f:
            pickle.dump(rf_reg, f)
        with open(clf_path, "wb") as f:
            pickle.dump(rf_clf, f)
            
    print(f"Generated {len(symbols) * 3} serialized model files successfully in {models_dir}!")

if __name__ == "__main__":
    generate_models()
