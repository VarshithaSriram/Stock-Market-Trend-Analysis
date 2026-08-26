"""
Stock Market Trend Analyst - Backend Application
Flask REST API for Stock Data Analysis, Indicator Calculation, Trend Detection & ML Prediction.
"""

import os
import io
import math
import logging
from datetime import datetime, timedelta
import numpy as np
import pandas as pd
from flask import Flask, request, jsonify, render_template, send_from_directory
from werkzeug.utils import secure_filename
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, precision_score, recall_score, confusion_matrix
import joblib

from dataset_generator import ensure_dataset_exists

# Initialize Flask App
app = Flask(__name__, static_folder="static", template_folder="templates")
app.config["SECRET_KEY"] = "stock-market-trend-analyst-secret-2024"
app.config["UPLOAD_FOLDER"] = os.path.join(os.path.dirname(__file__), "data")
app.config["MODELS_FOLDER"] = os.path.join(os.path.dirname(__file__), "models")
app.config["MAX_CONTENT_LENGTH"] = 16 * 1024 * 1024  # 16 MB max file upload

# Configure Logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

# Ensure required directories and default dataset exist
os.makedirs(app.config["UPLOAD_FOLDER"], exist_ok=True)
os.makedirs(app.config["MODELS_FOLDER"], exist_ok=True)
DEFAULT_DATASET_PATH = os.path.join(app.config["UPLOAD_FOLDER"], "stock_data.csv")
ensure_dataset_exists(DEFAULT_DATASET_PATH)

# In-memory storage / cache for processed dataframes
DATASET_CACHE = {}


def normalize_dataframe(df: pd.DataFrame, default_symbol: str = "STOCK") -> pd.DataFrame:
    """
    Standardize and clean stock dataset.
    - Handles case-insensitive and aliased column names
    - Validates mandatory OHLCV fields
    - Converts Date to ISO strings and sorts chronologically
    - Drops duplicates and handles missing numerical values
    """
    df = df.copy()

    # Column aliases map
    alias_map = {
        "date": "Date", "timestamp": "Date", "datetime": "Date",
        "symbol": "Symbol", "ticker": "Symbol", "stock": "Symbol", "name": "Symbol",
        "open": "Open", "price_open": "Open",
        "high": "High", "price_high": "High",
        "low": "Low", "price_low": "Low",
        "close": "Close", "price_close": "Close", "price": "Close",
        "adj close": "Adj Close", "adj_close": "Adj Close", "adjusted_close": "Adj Close", "adjclose": "Adj Close",
        "volume": "Volume", "vol": "Volume", "shares": "Volume"
    }

    # Rename matched columns
    new_cols = {}
    for col in df.columns:
        clean_name = str(col).strip().lower()
        if clean_name in alias_map:
            new_cols[col] = alias_map[clean_name]
    df.rename(columns=new_cols, inplace=True)

    # Check for required columns
    required_cols = ["Date", "Open", "High", "Low", "Close", "Volume"]
    missing_cols = [c for c in required_cols if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing mandatory column(s): {', '.join(missing_cols)}")

    # Add Symbol if absent
    if "Symbol" not in df.columns:
        df["Symbol"] = default_symbol
    else:
        df["Symbol"] = df["Symbol"].fillna(default_symbol).astype(str).str.strip().str.upper()

    # Add Adj Close if absent
    if "Adj Close" not in df.columns:
        df["Adj Close"] = df["Close"]

    # Parse and clean Date
    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
    df = df.dropna(subset=["Date"])
    df = df.sort_values(by=["Date"]).reset_index(drop=True)

    # Clean numeric columns
    numeric_cols = ["Open", "High", "Low", "Close", "Adj Close", "Volume"]
    for col in numeric_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # Drop rows where all prices are missing or invalid
    df = df.dropna(subset=["Close"])
    
    # Handle remaining missing numeric values using forward fill then backward fill
    df[numeric_cols] = df[numeric_cols].ffill().bfill()

    # Remove duplicate date entries per symbol
    df = df.drop_duplicates(subset=["Date", "Symbol"], keep="last")

    # Format Date as string for JSON serialization
    df["DateStr"] = df["Date"].dt.strftime("%Y-%m-%d")

    return df


def load_dataset() -> pd.DataFrame:
    """Loads and caches the current active stock dataset."""
    global DATASET_CACHE
    csv_path = DEFAULT_DATASET_PATH
    if not os.path.exists(csv_path):
        ensure_dataset_exists(csv_path)

    mtime = os.path.getmtime(csv_path)
    if "df" in DATASET_CACHE and DATASET_CACHE.get("mtime") == mtime:
        return DATASET_CACHE["df"]

    logger.info(f"Loading dataset from {csv_path}...")
    raw_df = pd.read_csv(csv_path)
    cleaned_df = normalize_dataframe(raw_df)
    DATASET_CACHE["df"] = cleaned_df
    DATASET_CACHE["mtime"] = mtime
    return cleaned_df


def calculate_indicators(df_stock: pd.DataFrame) -> pd.DataFrame:
    """
    Computes all technical indicators:
    - Moving Averages: MA20, MA50, MA200
    - Daily Returns (%)
    - 20-Day Annualized Volatility
    - Relative Strength Index (RSI - 14 period EMA)
    - MACD (12 EMA, 26 EMA, 9 EMA Signal, Histogram)
    """
    df = df_stock.copy().sort_values("Date").reset_index(drop=True)

    # 1. Moving Averages
    df["MA20"] = df["Close"].rolling(window=20, min_periods=1).mean()
    df["MA50"] = df["Close"].rolling(window=50, min_periods=1).mean()
    df["MA200"] = df["Close"].rolling(window=200, min_periods=1).mean()

    # 2. Daily Returns (%)
    df["Daily_Return"] = df["Close"].pct_change() * 100.0
    df["Daily_Return"] = df["Daily_Return"].fillna(0.0)

    # 3. Rolling Volatility (20-day annualized std dev of daily returns)
    df["Volatility"] = df["Daily_Return"].rolling(window=20, min_periods=5).std() * np.sqrt(252)
    df["Volatility"] = df["Volatility"].fillna(0.0)

    # 4. RSI (14 periods standard Wilder / EMA calculation)
    delta = df["Close"].diff()
    gain = delta.clip(lower=0.0)
    loss = -delta.clip(upper=0.0)
    avg_gain = gain.ewm(alpha=1.0 / 14.0, min_periods=14, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1.0 / 14.0, min_periods=14, adjust=False).mean()
    rs = avg_gain / (avg_loss + 1e-10)
    df["RSI"] = 100.0 - (100.0 / (1.0 + rs))
    df["RSI"] = df["RSI"].fillna(50.0)  # Neutral default for warm-up period

    # 5. MACD (Fast=12, Slow=26, Signal=9)
    ema12 = df["Close"].ewm(span=12, adjust=False).mean()
    ema26 = df["Close"].ewm(span=26, adjust=False).mean()
    df["MACD"] = ema12 - ema26
    df["MACD_Signal"] = df["MACD"].ewm(span=9, adjust=False).mean()
    df["MACD_Hist"] = df["MACD"] - df["MACD_Signal"]

    # 6. Volume Moving Average (20-day)
    df["Volume_MA20"] = df["Volume"].rolling(window=20, min_periods=1).mean()

    return df


def detect_trend(df_with_indicators: pd.DataFrame) -> dict:
    """
    Advanced Rule-Based Trend Detection Algorithm.
    Evaluates:
    - Moving Average Alignment (MA20 vs MA50, Price vs MA200)
    - Momentum (5-day and 20-day cumulative returns)
    - RSI Oscillator Strength
    - MACD Histogram Direction
    Returns:
    - trend: 'UPWARD TREND', 'DOWNWARD TREND', or 'SIDEWAYS/NEUTRAL'
    - badge_class: 'trend-up', 'trend-down', 'trend-neutral'
    - score: Trend momentum strength (-100 to +100)
    - explanation: Clear, human-readable rationale
    """
    if len(df_with_indicators) < 5:
        return {
            "trend": "SIDEWAYS/NEUTRAL",
            "badge_class": "trend-neutral",
            "score": 0,
            "explanation": "Insufficient historical data to determine a conclusive trend."
        }

    latest = df_with_indicators.iloc[-1]
    prev_5 = df_with_indicators.iloc[-5] if len(df_with_indicators) >= 5 else df_with_indicators.iloc[0]
    prev_20 = df_with_indicators.iloc[-20] if len(df_with_indicators) >= 20 else df_with_indicators.iloc[0]

    close = float(latest["Close"])
    ma20 = float(latest["MA20"])
    ma50 = float(latest["MA50"])
    ma200 = float(latest["MA200"])
    rsi = float(latest["RSI"])
    macd_hist = float(latest["MACD_Hist"])

    # Price momentum calculations
    ret_5d = ((close - float(prev_5["Close"])) / float(prev_5["Close"])) * 100.0
    ret_20d = ((close - float(prev_20["Close"])) / float(prev_20["Close"])) * 100.0

    # Trend scoring system
    bullish_points = 0
    bearish_points = 0
    reasons = []

    # 1. Moving Average Crossover (MA20 vs MA50)
    if ma20 > ma50 * 1.002:
        bullish_points += 3
        reasons.append(f"the 20-day moving average (${ma20:.2f}) is trading comfortably above the 50-day moving average (${ma50:.2f})")
    elif ma20 < ma50 * 0.998:
        bearish_points += 3
        reasons.append(f"the 20-day moving average (${ma20:.2f}) is below the 50-day moving average (${ma50:.2f})")
    else:
        reasons.append(f"the 20-day (${ma20:.2f}) and 50-day (${ma50:.2f}) moving averages are clustered closely together")

    # 2. Long-term Trend (Price vs MA200)
    if len(df_with_indicators) >= 50:
        if close > ma200:
            bullish_points += 2
            reasons.append(f"the price (${close:.2f}) is above the long-term 200-day moving average (${ma200:.2f})")
        else:
            bearish_points += 2
            reasons.append(f"the price (${close:.2f}) is trading below the long-term 200-day moving average (${ma200:.2f})")

    # 3. Short & Medium-Term Momentum
    if ret_5d > 0.5 and ret_20d > 0:
        bullish_points += 2
        reasons.append(f"recent price momentum is positive (+{ret_5d:.2f}% over the last 5 trading days and +{ret_20d:.2f}% over 20 days)")
    elif ret_5d < -0.5 and ret_20d < 0:
        bearish_points += 2
        reasons.append(f"recent price momentum is negative ({ret_5d:.2f}% over the last 5 trading days and {ret_20d:.2f}% over 20 days)")

    # 4. RSI Indicator
    if rsi > 55:
        bullish_points += 1
        if rsi > 70:
            reasons.append(f"the 14-day RSI is elevated at {rsi:.1f} (approaching overbought territory)")
        else:
            reasons.append(f"the 14-day RSI shows solid buying strength at {rsi:.1f}")
    elif rsi < 45:
        bearish_points += 1
        if rsi < 30:
            reasons.append(f"the 14-day RSI is depressed at {rsi:.1f} (approaching oversold territory)")
        else:
            reasons.append(f"the 14-day RSI shows persistent selling pressure at {rsi:.1f}")

    # 5. MACD Momentum
    if macd_hist > 0:
        bullish_points += 1
    elif macd_hist < 0:
        bearish_points += 1

    # Determine final trend
    net_score = bullish_points - bearish_points
    if net_score >= 2 and bullish_points >= 4:
        trend_label = "UPWARD TREND"
        badge_class = "trend-up"
        summary_text = "The stock is currently showing an UPWARD TREND because " + ", and ".join(reasons[:3]) + "."
    elif net_score <= -2 and bearish_points >= 4:
        trend_label = "DOWNWARD TREND"
        badge_class = "trend-down"
        summary_text = "The stock is currently showing a DOWNWARD TREND because " + ", and ".join(reasons[:3]) + "."
    else:
        trend_label = "SIDEWAYS/NEUTRAL"
        badge_class = "trend-neutral"
        summary_text = "The stock is currently showing a SIDEWAYS / NEUTRAL consolidation pattern because technical indicators present mixed signals; " + ", while ".join(reasons[:2]) + "."

    return {
        "trend": trend_label,
        "badge_class": badge_class,
        "score": net_score,
        "explanation": summary_text,
        "factors": reasons
    }


def train_and_evaluate_ml(df_stock: pd.DataFrame, symbol: str) -> dict:
    """
    Builds and trains a Machine Learning model for next-day trend direction prediction.
    Features:
    - Lagged returns, MA20 ratio, MA50 ratio, RSI, Volatility, Volume ratio, Momentum
    Target:
    - 1 if Close(t+1) > Close(t), else 0
    Split:
    - Strictly chronological (80% Train, 20% Test - NO SHUFFLING for time series)
    """
    df = calculate_indicators(df_stock).copy()

    # Feature Engineering
    df["Prev_Close"] = df["Close"].shift(1)
    df["MA20_Ratio"] = df["Close"] / (df["MA20"] + 1e-6)
    df["MA50_Ratio"] = df["Close"] / (df["MA50"] + 1e-6)
    df["Volume_Ratio"] = df["Volume"] / (df["Volume_MA20"] + 1e-6)
    df["Momentum_5D"] = df["Close"].pct_change(5) * 100.0

    # Target: 1 if next day's close is higher than current close, 0 otherwise
    df["Target"] = (df["Close"].shift(-1) > df["Close"]).astype(int)

    feature_cols = ["Prev_Close", "MA20_Ratio", "MA50_Ratio", "RSI", "Daily_Return", "Volatility", "Volume_Ratio", "Momentum_5D"]
    
    # Drop rows with NaN caused by indicators/lags/shifts
    clean_ml_df = df.dropna(subset=feature_cols + ["Target"]).reset_index(drop=True)

    if len(clean_ml_df) < 50:
        return {
            "status": "error",
            "message": f"Insufficient data ({len(clean_ml_df)} records) for ML training. Minimum 50 required."
        }

    # Chronological Split (80% Train, 20% Test)
    split_idx = int(len(clean_ml_df) * 0.8)
    train_df = clean_ml_df.iloc[:split_idx]
    test_df = clean_ml_df.iloc[split_idx:]

    X_train = train_df[feature_cols]
    y_train = train_df["Target"]
    X_test = test_df[feature_cols]
    y_test = test_df["Target"]

    # Model Pipeline: Random Forest Classifier with Standard Scaler
    clf = RandomForestClassifier(n_estimators=120, max_depth=5, min_samples_split=4, random_state=42)
    pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("classifier", clf)
    ])

    pipeline.fit(X_train, y_train)

    # Test Set Predictions & Metrics
    y_pred = pipeline.predict(X_test)
    acc = float(accuracy_score(y_test, y_pred))
    prec = float(precision_score(y_test, y_pred, zero_division=0))
    rec = float(recall_score(y_test, y_pred, zero_division=0))

    cm = confusion_matrix(y_test, y_pred)
    tn, fp, fn, tp = [int(val) for val in cm.ravel()] if cm.shape == (2, 2) else (0, 0, 0, 0)

    # Feature Importances
    importances = clf.feature_importances_.tolist()
    feature_importance_list = [
        {"feature": name, "importance": round(float(imp) * 100, 2)}
        for name, imp in sorted(zip(feature_cols, importances), key=lambda x: x[1], reverse=True)
    ]

    # Inference on the most recent trading day
    latest_features = clean_ml_df.iloc[-1:][feature_cols]
    next_day_pred = int(pipeline.predict(latest_features)[0])
    prob = pipeline.predict_proba(latest_features)[0]
    confidence = round(float(prob[next_day_pred]) * 100, 1)

    predicted_direction = "UPWARD / BULLISH" if next_day_pred == 1 else "DOWNWARD / BEARISH"
    direction_badge = "trend-up" if next_day_pred == 1 else "trend-down"

    # Save model checkpoint
    model_path = os.path.join(app.config["MODELS_FOLDER"], f"{symbol.lower()}_model.pkl")
    default_model_path = os.path.join(app.config["MODELS_FOLDER"], "model.pkl")
    try:
        joblib.dump(pipeline, model_path)
        joblib.dump(pipeline, default_model_path)
    except Exception as e:
        logger.warning(f"Could not persist model file: {e}")

    return {
        "status": "success",
        "symbol": symbol,
        "train_samples": len(train_df),
        "test_samples": len(test_df),
        "accuracy": round(acc * 100, 2),
        "precision": round(prec * 100, 2),
        "recall": round(rec * 100, 2),
        "predicted_direction": predicted_direction,
        "predicted_direction_code": next_day_pred,
        "direction_badge": direction_badge,
        "confidence": confidence,
        "confusion_matrix": {
            "true_positive": tp,
            "true_negative": tn,
            "false_positive": fp,
            "false_negative": fn
        },
        "feature_importances": feature_importance_list,
        "disclaimer": "Predictions are generated by an experimental machine learning algorithm based strictly on historical market patterns. They are for educational and analytical purposes only and DO NOT constitute financial or investment advice."
    }


# ==========================================
# REST API ENDPOINTS
# ==========================================

@app.route("/")
def index():
    """Renders the main dashboard page."""
    return render_template("index.html")


@app.route("/api/stocks", methods=["GET"])
def get_stocks():
    """
    Returns available stock symbols in the dataset with metadata.
    """
    try:
        df = load_dataset()
        symbols = sorted(df["Symbol"].unique().tolist())
        
        meta = []
        for sym in symbols:
            sub = df[df["Symbol"] == sym]
            meta.append({
                "symbol": sym,
                "count": len(sub),
                "start_date": str(sub["DateStr"].iloc[0]),
                "end_date": str(sub["DateStr"].iloc[-1]),
                "latest_close": round(float(sub["Close"].iloc[-1]), 2)
            })

        return jsonify({
            "status": "success",
            "count": len(symbols),
            "symbols": symbols,
            "stocks": meta
        })
    except Exception as e:
        logger.error(f"Error in /api/stocks: {e}", exc_info=True)
        return jsonify({"status": "error", "message": str(e)}), 500


@app.route("/api/analyze/<symbol>", methods=["GET"])
def analyze_stock(symbol: str):
    """
    Comprehensive stock market analysis endpoint.
    Query parameters:
    - start_date (optional, YYYY-MM-DD)
    - end_date (optional, YYYY-MM-DD)
    """
    try:
        symbol = symbol.strip().upper()
        df_all = load_dataset()
        
        df_stock = df_all[df_all["Symbol"] == symbol]
        if df_stock.empty:
            return jsonify({
                "status": "error",
                "message": f"Stock symbol '{symbol}' not found in active dataset. Available: {', '.join(df_all['Symbol'].unique())}"
            }), 404

        # Compute full indicator series
        df_ind = calculate_indicators(df_stock)

        # Date range filtering
        start_date = request.args.get("start_date")
        end_date = request.args.get("end_date")

        filtered_df = df_ind.copy()
        if start_date:
            filtered_df = filtered_df[filtered_df["DateStr"] >= start_date]
        if end_date:
            filtered_df = filtered_df[filtered_df["DateStr"] <= end_date]

        if filtered_df.empty:
            return jsonify({
                "status": "error",
                "message": "No data found for the selected date range."
            }), 400

        # Summary Cards Metrics
        latest_row = filtered_df.iloc[-1]
        prev_row = filtered_df.iloc[-2] if len(filtered_df) > 1 else latest_row
        
        latest_close = float(latest_row["Close"])
        prev_close = float(prev_row["Close"])
        daily_change = latest_close - prev_close
        daily_change_pct = (daily_change / prev_close) * 100.0 if prev_close != 0 else 0.0

        highest_price = float(filtered_df["High"].max())
        lowest_price = float(filtered_df["Low"].min())
        avg_close = float(filtered_df["Close"].mean())
        total_volume = int(filtered_df["Volume"].sum())
        avg_volume = float(filtered_df["Volume"].mean())
        max_volume = int(filtered_df["Volume"].max())

        # Returns Analysis
        first_close = float(filtered_df["Close"].iloc[0])
        overall_return = ((latest_close - first_close) / first_close) * 100.0 if first_close > 0 else 0.0
        
        # Weekly return (last 5 records in filtered set)
        weekly_base = float(filtered_df["Close"].iloc[-5]) if len(filtered_df) >= 5 else first_close
        weekly_return = ((latest_close - weekly_base) / weekly_base) * 100.0 if weekly_base > 0 else 0.0

        # Monthly return (last 21 records in filtered set)
        monthly_base = float(filtered_df["Close"].iloc[-21]) if len(filtered_df) >= 21 else first_close
        monthly_return = ((latest_close - monthly_base) / monthly_base) * 100.0 if monthly_base > 0 else 0.0

        # Volume Analysis
        recent_vol_20_avg = float(latest_row["Volume_MA20"]) if "Volume_MA20" in latest_row else avg_volume
        latest_volume = int(latest_row["Volume"])
        recent_vol_change_pct = ((latest_volume - recent_vol_20_avg) / recent_vol_20_avg) * 100.0 if recent_vol_20_avg > 0 else 0.0

        # Trend Detection
        trend_info = detect_trend(filtered_df)

        # Prepare Clean Chart Series Data (JSON-serializable)
        chart_dates = filtered_df["DateStr"].tolist()
        chart_data = {
            "dates": chart_dates,
            "close": [round(x, 2) for x in filtered_df["Close"].tolist()],
            "open": [round(x, 2) for x in filtered_df["Open"].tolist()],
            "high": [round(x, 2) for x in filtered_df["High"].tolist()],
            "low": [round(x, 2) for x in filtered_df["Low"].tolist()],
            "volume": filtered_df["Volume"].astype(int).tolist(),
            "volume_ma20": [round(x, 2) if not math.isnan(x) else None for x in filtered_df["Volume_MA20"].tolist()],
            "ma20": [round(x, 2) if not math.isnan(x) else None for x in filtered_df["MA20"].tolist()],
            "ma50": [round(x, 2) if not math.isnan(x) else None for x in filtered_df["MA50"].tolist()],
            "ma200": [round(x, 2) if not math.isnan(x) else None for x in filtered_df["MA200"].tolist()],
            "rsi": [round(x, 2) if not math.isnan(x) else None for x in filtered_df["RSI"].tolist()],
            "daily_return": [round(x, 2) for x in filtered_df["Daily_Return"].tolist()],
            "volatility": [round(x, 2) for x in filtered_df["Volatility"].tolist()],
            "macd": [round(x, 3) for x in filtered_df["MACD"].tolist()],
            "macd_signal": [round(x, 3) for x in filtered_df["MACD_Signal"].tolist()],
            "macd_hist": [round(x, 3) for x in filtered_df["MACD_Hist"].tolist()]
        }

        return jsonify({
            "status": "success",
            "symbol": symbol,
            "period": {
                "start": chart_dates[0],
                "end": chart_dates[-1],
                "total_trading_days": len(filtered_df)
            },
            "summary": {
                "latest_close": round(latest_close, 2),
                "previous_close": round(prev_close, 2),
                "daily_change": round(daily_change, 2),
                "daily_change_pct": round(daily_change_pct, 2),
                "highest_price": round(highest_price, 2),
                "lowest_price": round(lowest_price, 2),
                "average_close": round(avg_close, 2),
                "total_volume": total_volume,
                "average_volume": round(avg_volume, 0),
                "highest_volume": max_volume,
                "latest_volume": latest_volume,
                "recent_volume_change_pct": round(recent_vol_change_pct, 2),
                "current_trend": trend_info["trend"],
                "trend_badge": trend_info["badge_class"],
                "trend_score": trend_info["score"],
                "trend_explanation": trend_info["explanation"],
                "trend_factors": trend_info["factors"]
            },
            "returns": {
                "daily": round(daily_change_pct, 2),
                "weekly": round(weekly_return, 2),
                "monthly": round(monthly_return, 2),
                "overall": round(overall_return, 2)
            },
            "indicators_latest": {
                "ma20": round(float(latest_row["MA20"]), 2),
                "ma50": round(float(latest_row["MA50"]), 2),
                "ma200": round(float(latest_row["MA200"]), 2),
                "rsi": round(float(latest_row["RSI"]), 2),
                "volatility": round(float(latest_row["Volatility"]), 2),
                "macd": round(float(latest_row["MACD"]), 3),
                "macd_signal": round(float(latest_row["MACD_Signal"]), 3),
                "macd_hist": round(float(latest_row["MACD_Hist"]), 3)
            },
            "chart_data": chart_data
        })

    except Exception as e:
        logger.error(f"Error analyzing stock {symbol}: {e}", exc_info=True)
        return jsonify({"status": "error", "message": f"Analysis error: {str(e)}"}), 500


@app.route("/api/predict/<symbol>", methods=["GET"])
def predict_trend(symbol: str):
    """
    ML Trend Prediction Endpoint.
    Trains / evaluates model and returns next-day directional prediction & performance metrics.
    """
    try:
        symbol = symbol.strip().upper()
        df_all = load_dataset()
        df_stock = df_all[df_all["Symbol"] == symbol]

        if df_stock.empty:
            return jsonify({
                "status": "error",
                "message": f"Stock symbol '{symbol}' not found in dataset."
            }), 404

        result = train_and_evaluate_ml(df_stock, symbol)
        if result.get("status") == "error":
            return jsonify(result), 400

        return jsonify(result)
    except Exception as e:
        logger.error(f"Error predicting trend for {symbol}: {e}", exc_info=True)
        return jsonify({"status": "error", "message": f"Prediction error: {str(e)}"}), 500


@app.route("/api/compare", methods=["GET"])
def compare_stocks():
    """
    Compares multiple stocks side-by-side.
    Query parameters:
    - symbols: comma-separated list, e.g. "AAPL,MSFT,GOOGL"
    - start_date (optional)
    - end_date (optional)
    """
    try:
        symbols_param = request.args.get("symbols", "")
        symbols = [s.strip().upper() for s in symbols_param.split(",") if s.strip()]
        if not symbols:
            return jsonify({"status": "error", "message": "Provide at least one stock symbol to compare."}), 400

        df_all = load_dataset()
        start_date = request.args.get("start_date")
        end_date = request.args.get("end_date")

        comparison_data = []

        for sym in symbols:
            sub = df_all[df_all["Symbol"] == sym]
            if sub.empty:
                continue
            
            sub = calculate_indicators(sub)
            if start_date:
                sub = sub[sub["DateStr"] >= start_date]
            if end_date:
                sub = sub[sub["DateStr"] <= end_date]
                
            if sub.empty:
                continue

            # Normalized Performance (% return starting at 0%)
            base_price = float(sub["Close"].iloc[0])
            norm_returns = [round(((float(c) - base_price) / base_price) * 100.0, 2) for c in sub["Close"]]
            
            trend_info = detect_trend(sub)
            latest = sub.iloc[-1]

            comparison_data.append({
                "symbol": sym,
                "dates": sub["DateStr"].tolist(),
                "prices": [round(float(c), 2) for c in sub["Close"]],
                "normalized_returns": norm_returns,
                "latest_close": round(float(latest["Close"]), 2),
                "total_return": round(norm_returns[-1], 2),
                "volatility": round(float(latest["Volatility"]), 2),
                "rsi": round(float(latest["RSI"]), 2),
                "trend": trend_info["trend"],
                "trend_badge": trend_info["badge_class"]
            })

        if not comparison_data:
            return jsonify({"status": "error", "message": "No data found for the selected symbols and date range."}), 404

        return jsonify({
            "status": "success",
            "stocks": comparison_data
        })
    except Exception as e:
        logger.error(f"Error in /api/compare: {e}", exc_info=True)
        return jsonify({"status": "error", "message": str(e)}), 500


@app.route("/api/upload", methods=["POST"])
def upload_csv():
    """
    Handles user CSV dataset upload.
    Validates structure, saves to data directory, and refreshes the cache.
    """
    global DATASET_CACHE
    try:
        if "file" not in request.files:
            return jsonify({"status": "error", "message": "No file part in the upload request."}), 400

        file = request.files["file"]
        if file.filename == "":
            return jsonify({"status": "error", "message": "No selected file to upload."}), 400

        if not file.filename.lower().endswith(".csv"):
            return jsonify({"status": "error", "message": "Invalid file format. Please upload a standard .CSV file."}), 400

        filename = secure_filename(file.filename)
        stream = io.StringIO(file.stream.read().decode("utf-8", errors="replace"))
        
        try:
            raw_df = pd.read_csv(stream)
        except Exception as parse_err:
            return jsonify({"status": "error", "message": f"Failed to parse CSV: {str(parse_err)}"}), 400

        if raw_df.empty:
            return jsonify({"status": "error", "message": "The uploaded CSV file contains no data."}), 400

        # Infer default symbol from filename if single stock
        symbol_guess = os.path.splitext(filename)[0].upper().replace("STOCK", "").replace("DATA", "").strip() or "CUSTOM"
        
        try:
            cleaned_df = normalize_dataframe(raw_df, default_symbol=symbol_guess)
        except ValueError as val_err:
            return jsonify({"status": "error", "message": str(val_err)}), 400

        # Save to data/stock_data.csv (or dedicated uploaded file)
        target_path = DEFAULT_DATASET_PATH
        cleaned_df.drop(columns=["DateStr"], errors="ignore").to_csv(target_path, index=False)
        
        # Clear Cache
        DATASET_CACHE.clear()

        symbols = sorted(cleaned_df["Symbol"].unique().tolist())
        return jsonify({
            "status": "success",
            "message": f"Successfully uploaded and validated {len(cleaned_df)} records across {len(symbols)} stock(s).",
            "symbols": symbols,
            "total_records": len(cleaned_df),
            "date_range": {
                "start": str(cleaned_df["DateStr"].iloc[0]),
                "end": str(cleaned_df["DateStr"].iloc[-1])
            }
        })

    except Exception as e:
        logger.error(f"Error in /api/upload: {e}", exc_info=True)
        return jsonify({"status": "error", "message": f"Upload processing failed: {str(e)}"}), 500


# ==========================================
# ERROR HANDLERS (Friendly JSON Responses)
# ==========================================

@app.errorhandler(404)
def not_found_error(error):
    if request.path.startswith("/api/"):
        return jsonify({"status": "error", "message": "API endpoint or resource not found."}), 404
    return render_template("index.html"), 404


@app.errorhandler(500)
def internal_server_error(error):
    return jsonify({"status": "error", "message": "An internal server error occurred. Please verify your dataset."}), 500


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    print(f"\n=======================================================")
    print(f"🚀 Stock Market Trend Analyst Server is running!")
    print(f"🔗 Open http://127.0.0.1:{port} in your web browser.")
    print(f"=======================================================\n")
    app.run(host="0.0.0.0", port=port, debug=True)
