# StockSense AI

Flask app for next-day stock movement predictions using pre-trained ML models.

## Overview

StockSense AI provides a clean dashboard for manual feature input or CSV batch upload, then
returns directional predictions with confidence scores. It also includes basic auth, history,
and insights views using SQLite for storage.

## What This Project Includes

- A training pipeline (from the original Colab notebook) that builds features from NIFTY-50
  stock data and trains Random Forest, XGBoost, and LightGBM classifiers
- Saved model artifacts (`.pkl`) and a scaler used by the web app
- A Flask web app for making predictions, viewing history, and seeing summary insights

## Dataset

Source dataset: NIFTY-50 Stock Market Data (2000 - 2021). The original dataset is hosted on Kaggle.

Dataset files (typical):

- Multiple per-stock CSV files
- `NIFTY50_all.csv` (combined) and `stock_metadata.csv` are excluded in the training code

### Raw Columns Used (after standardization)

The training code standardizes column names by:

- trimming spaces
- converting to lowercase
- replacing spaces with `_`

After standardization, the pipeline expects these base columns:

| Column | Meaning |
| --- | --- |
| `date` | Trading date |
| `symbol` | Stock symbol |
| `series` | Series label (dropped) |
| `trades` | Trade count (dropped) |
| `prev_close` | Previous close price |
| `open` | Opening price |
| `high` | High price |
| `low` | Low price |
| `last` | Last traded price |
| `close` | Closing price |
| `vwap` | Volume weighted average price |
| `volume` | Total volume |
| `turnover` | Turnover |
| `deliverable_volume` | Deliverable volume |
| `%deliverble` | Deliverable percentage |

Note: If your dataset uses different headers (e.g., `Deliverable Volume`), the standardization
step will map them to the names above.

## Training Pipeline (Colab Notebook Summary)

### 1) Load & Combine

- Reads all CSVs in a folder
- Excludes `NIFTY50_all.csv` and `stock_metadata.csv`
- Concatenates into one DataFrame

### 2) Clean & Preprocess

- Standardizes column names
- Converts `date` to datetime
- Sorts by `symbol` and `date`
- Drops `series` and `trades`
- Converts numeric columns to numeric type
- Drops missing values

### 3) Create Target

- `next_close` is the next day's close price per symbol
- Target is binary:
  - `1` if `next_close > close`
  - `0` otherwise

### 4) Feature Engineering

The following features are created and used for modeling:

| Feature | Description |
| --- | --- |
| `return_1d` | 1-day percent return |
| `return_3d` | 3-day percent return |
| `return_5d` | 5-day percent return |
| `ma_5` | 5-day moving average |
| `ma_10` | 10-day moving average |
| `momentum_5` | `close - ma_5` |
| `volatility_5` | 5-day rolling std of `return_1d` |
| `volume_change` | 1-day percent change in volume |
| `hl_range` | `(high - low) / close` |
| `vwap` | Volume weighted average price |

### 5) Train/Test Split (Time-Safe)

- Uses `train_test_split` with `shuffle=False`
- Test size is 20%

### 6) Scaling

- Uses `StandardScaler` fit on training data
- Applies the same scaler to test and production inputs

### 7) Models Trained

- Random Forest
- XGBoost
- LightGBM

### 8) Evaluation Outputs (Notebook)

The notebook produces:

- Class distribution plot
- Price and volume time series plots
- Feature correlation heatmap
- Feature distribution histograms
- Feature importance charts
- Accuracy comparison across models
- Confusion matrix (XGBoost)
- ROC curve (XGBoost)
- Actual vs predicted comparison plot

### 9) Saved Artifacts

The training code saves these files:

- `models/random_forest.pkl`
- `models/xgboost.pkl`
- `models/lightgbm.pkl`
- `models/scaler.pkl`

## Web App Behavior

### App Startup

- Loads model files and scaler from `models/`
- If a model fails to load, the error is logged and shown in the UI

### Prediction Flow

- Manual input: user enters 10 feature values
- CSV upload: user uploads a file with the same 10 feature columns
- Input data is validated and scaled using the saved scaler
- Predictions are generated using the selected model
- If a model supports `predict_proba`, a confidence score is shown
- If not, a probability is estimated from the decision function

### Current Model Selection

The app loads all models but currently uses XGBoost by default (`DEFAULT_MODEL_KEY = "xgboost"`).
You can extend the UI to let users switch models.

### Routes

| Route | Purpose |
| --- | --- |
| `/` | Home page |
| `/about` | About page |
| `/login` | Login form |
| `/register` | Registration form |
| `/logout` | End session |
| `/predict` | Main prediction dashboard (auth required) |
| `/insights` | Summary stats (auth required) |
| `/history` | Prediction history (auth required) |

### Prediction History & Insights

- Predictions are stored in `data/app.db`
- `users` table stores login data (hashed passwords)
- `predictions` table stores each prediction and input payload
- Insights show totals, up/down counts, and average confidence

### UI Output

- Direction: Up / Down
- Confidence: percentage ring when probability is available
- Batch results: first 200 rows are shown for large CSVs

## CSV Batch Format

The uploaded CSV must include these columns (order does not matter):

```
return_1d, return_3d, return_5d, ma_5, ma_10, momentum_5, volatility_5, volume_change, hl_range, vwap
```

## Project Structure

- `app.py` - Flask application and prediction logic
- `models/` - Saved models and scaler
- `templates/` - HTML templates
- `static/` - CSS, JS, and assets
- `data/` - SQLite database file

## Requirements

See `requirements.txt` for exact versions. The model files were created with these
versions and are sensitive to mismatches.

## Quick Start (Windows)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python app.py
```

Open `http://127.0.0.1:5000` in your browser.

## Notes

- This is a learning/demo project and is not financial advice.
- For production, run behind a proper WSGI server and secure session secrets.
