# NIFTY-50 AI-Pulse Investment Intelligence Platform

An interactive, web-based investment intelligence dashboard that uses machine learning models to analyze 21 years of historical NIFTY-50 stock market data (January 2000 – April 2021). The platform provides users with stock trend analysis, 5-day directional and return forecasts, modern portfolio construction, and comprehensive risk assessments.

---

## 📁 Repository Contents

When pushed to GitHub, this repository contains the following components:

- **Source Code**:
  - Python scripts for data processing, prediction, and portfolio construction under `backend/`.
  - Frontend dashboard interface (vanilla HTML/CSS/JS) under `frontend/src/`.
  - Node.js Express server to serve the frontend under `frontend/server.js`.
- **Model Files**:
  - Trained Random Forest models (regressors and classifiers) and feature scalers saved as serialized `.pkl` binary files under the `models/` directory.
- **Configuration Files**:
  - `config.json` at the root of the project to customize paths, forecasting horizon, training dates, and risk-free rates.
  - `package.json` under `frontend/` to manage Node.js dependencies.
- **Documentation**:
  - Detailed Technical_Report covering the project's EDA, Feature Engineering, Methodology, Model Architecture, Portfolio Construction, Risk Assessment, and Explainability is in the drive https://drive.google.com/file/d/1Ai-5OCGHepBOGR77xO6JllW4jMNGOCwm/view?usp=drivesdk

---

## 🛠️ Environment Setup

Follow these steps to set up the runtime environment on Windows (Command Prompt or PowerShell):

### Python Environment Setup
1. Open terminal at the project root folder.
2. Create a virtual environment:
   ```powershell
   python -m venv .venv
   ```
3. Activate the virtual environment:
   - **PowerShell**:
     ```powershell
     .\.venv\bin\Activate.ps1
     ```
   - **Command Prompt / Command line**:
     ```cmd
     .\.venv\bin\activate.bat
     ```

### Node.js Setup
Ensure you have **Node.js (v18 or higher)** installed. You can check your Node.js version by running:
```powershell
node --version
```

---

## 📦 Dependency Installation

### 1. Python Libraries
Install the required scientific computing and machine learning libraries in the activated virtual environment:
```powershell
pip install pandas numpy scikit-learn scipy
```

### 2. Node.js Packages
Navigate to the `frontend` directory and install the necessary Node.js server dependencies:
```powershell
cd frontend
npm install
cd ..
```

---

## 🚀 Running the Application

### Step 1: Run the Backend Data Pipeline
Execute the master pipeline script to process the datasets, train the forecasting models, and generate the JSON outputs for the dashboard:
```powershell
# Run using the python executable inside the virtual environment
.\.venv\bin\python.exe backend/run_pipeline.py
```
*(If you are using a global python installation, run: `python backend/run_pipeline.py`)*

### Step 2: Start the Web Server
Launch the Express server to serve the local dashboard:
```powershell
npm --prefix frontend start
```

### Step 3: Open in Browser
Open your browser and navigate to:
**[http://localhost:3000](http://localhost:3000)**

---

## 🔄 Reproducing Results

To reproduce all model outputs, risk calculations, and dashboard data:

1. **Verify Datasets**: Place the NIFTY-50 historical CSV files (e.g. `RELIANCE.csv`, `TCS.csv`, etc.) in the `./dataset/` folder. If they are not present, the pipeline will automatically generate simulated market data for testing.
2. **Review configurations**: Inspect and modify parameters in [config.json](config.json) (such as `train_test_split_date`, `forecast_horizon_days`, and `risk_free_rate`).
3. **Execute Pipeline**: Re-run the data pipeline:
   ```powershell
   python backend/run_pipeline.py
   ```
   This will:
   - Re-train the machine learning models.
   - Save the newly trained model files (e.g., `RELIANCE_rf_clf.pkl`, `RELIANCE_rf_reg.pkl`, `RELIANCE_scaler.pkl`) in the `models/` directory.
   - Update the dashboard data JSONs under `frontend/src/data/` representing updated predictions, risk metrics, and optimized portfolio weights.

---

## 🏢 Project Directory Structure

```
├── backend/
│   ├── data_generator.py      # Generates simulated NIFTY-50 data if CSVs are missing
│   ├── data_pipeline.py       # Loads datasets and engineers technical indicators
│   ├── predictor.py           # Trains RF Regressor/Classifier models and saves models
│   ├── portfolio_optimizer.py # Runs Mean-Variance Optimization for risk profiles
│   ├── risk_analyzer.py       # Calculates Sharpe, Sortino, VaR, Beta, Max Drawdown
│   ├── anomaly_detector.py    # Analyzes historical data for price/volume anomalies
│   ├── explainability.py      # Generates natural language justifications for decisions
│   └── run_pipeline.py        # Master script that coordinates the pipeline
│
├── frontend/
│   ├── server.js              # Express server (serves the dashboard)
│   ├── package.json           # Node dependencies configuration
│   └── src/
│       ├── index.html         # Dashboard template
│       ├── style.css          # Styling (dark theme with bulls/bears illustrations)
│       ├── app.js             # Dashboard controller (renders Chart.js charts)
│       └── data/              # Output data directory
│           ├── market_summary.json
│           ├── stock_details.json
│           └── portfolios.json
│
├── dataset/                   # Folder containing source NIFTY-50 CSVs
├── docs/
│   └── Technical_Report.md    # Print-ready student Technical Report
├── models/                    # Serialized machine learning model binary files (.pkl)
├── config.json                # Project configuration file
└── README.md                  # This document
```
