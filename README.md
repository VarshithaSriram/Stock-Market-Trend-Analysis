# Stock Market Trend Analyst

An interactive, beginner-friendly, and professional **Stock Market Trend Analyst Web Application** built with **Python (Flask, Pandas, Scikit-learn)** for the backend and modern **HTML5, CSS3, and JavaScript (Chart.js)** for the frontend.

The application analyzes historical stock market data, computes technical indicators, identifies directional market regimes (**UPWARD TREND, DOWNWARD TREND, or SIDEWAYS/NEUTRAL**), and provides an experimental **Machine Learning trend prediction engine**.

---

## 📸 Key Features

- **📊 Comprehensive Executive Dashboard**:
  - Real-time Summary Cards: Latest Closing Price, Period High/Low range, Average Close, Total & Average Volume, and Current Trend Badge.
  - Multi-timeframe filters (`1M`, `3M`, `6M`, `1Y`, `ALL`) and custom date range pickers.
- **📈 Interactive Charting Suite (Chart.js)**:
  - **Price & Moving Averages Chart**: Historical Close, Open, High, Low with toggleable **20-day, 50-day, and 200-day Moving Averages**.
  - **Volume Dynamics Chart**: Color-coded volume bars (Green for up-days, Red for down-days) with a 20-day Volume Moving Average trendline.
  - **RSI (14) Oscillator Chart**: Standard Wilder's RSI with 70 (Overbought) and 30 (Oversold) bands.
  - **MACD Chart**: Fast EMA (12), Slow EMA (26), Signal Line (9), and Momentum Histogram bars.
- **🧭 Algorithmic Trend Classification**:
  - Evaluates multi-period Moving Average alignment, price momentum over 5-day and 20-day horizons, RSI buying/selling pressure, and MACD divergence.
  - Generates clear natural-language rationale explaining *why* a trend was assigned.
- **💰 Returns & Volatility Analytics**:
  - Computes Daily, Weekly (5-day), Monthly (21-day), and Cumulative Period percentage returns.
  - Computes 20-day annualized rolling volatility ($\sigma \times \sqrt{252}$).
- **🤖 Machine Learning Price Direction Predictor**:
  - Binary classification model (`RandomForestClassifier` / `LogisticRegression`) predicting whether next trading day's price will increase ($1$) or decrease/remain unchanged ($0$).
  - **Strict Chronological Train/Test Split (80/20)** to prevent look-ahead bias and time-series data leakage.
  - Visualizes Accuracy, Precision, Recall, Out-of-Sample **Confusion Matrix** (TP, FP, TN, FN), and **Feature Importances**.
- **⚖️ Multi-Stock Side-by-Side Comparison**:
  - Compare multiple equities (e.g. AAPL, MSFT, GOOGL, AMZN, TSLA, NVDA) on normalized percentage performance indexed to 0%, volatility, and RSI.
- **📁 Drag-and-Drop CSV Dataset Uploader**:
  - Seamlessly upload any historical Kaggle or Yahoo Finance stock dataset with automatic column normalization and validation.

---

## 🛠️ Technology Stack

### Backend
- **Python 3.8+**
- **Flask**: Lightweight WSGI web framework and REST API server
- **Pandas**: Time-series manipulation, rolling window statistics, and dataset cleaning
- **NumPy**: Mathematical computations and vectorization
- **Scikit-learn**: Feature engineering pipeline, Random Forest classifier, and evaluation metrics
- **Joblib**: Model serialization and checkpoint persistence

### Frontend
- **HTML5**: Semantic and accessible dashboard structure
- **CSS3**: Modern financial terminal styling (CSS variables, dark/light theme toggle, glassmorphism, responsive grid & flexbox)
- **JavaScript (ES6+)**: Dynamic REST API consumer, state management, and asynchronous data pipelines
- **Chart.js (v4.4.2)**: Interactive charts with smooth tooltips and canvas management

---

## 📂 Project Structure

```text
stock-market-trend-analyst/
│
├── app.py                  # Main Flask application, REST APIs, indicators & ML pipeline
├── dataset_generator.py    # Generates realistic multi-year Kaggle-compatible stock dataset
├── requirements.txt        # Python backend dependencies
├── README.md               # Complete project documentation
│
├── data/
│   └── stock_data.csv      # Historical multi-stock dataset (AAPL, MSFT, GOOGL, AMZN, TSLA, NVDA)
│
├── models/
│   └── model.pkl           # Saved Scikit-learn trained model artifact
│
├── templates/
│   └── index.html          # Semantic single-page application dashboard
│
└── static/
    ├── css/
    │   └── style.css       # Responsive dark/light theme dashboard stylesheet
    └── js/
        └── script.js       # Chart.js visualization manager and API client
```

---

## 🚀 Installation & How to Run

### Step 1: Clone or Navigate to the Project Directory
```bash
cd "c:\Users\Dell\Desktop\Stock Market Trend Analyst"
```

### Step 2: Create and Activate a Python Virtual Environment
**On Windows:**
```bash
python -m venv venv
venv\Scripts\activate
```

**On macOS / Linux:**
```bash
python3 -m venv venv
source venv/bin/activate
```

### Step 3: Install Dependencies
```bash
pip install -r requirements.txt
```

### Step 4: Run the Flask Web Application
```bash
python app.py
```

### Step 5: Open in Your Browser
Open your browser and visit:
```text
http://127.0.0.1:5000
```

---

## 📊 Dataset Processing Pipeline

The dataset loader in [`app.py`](file:///c:/Users/Dell/Desktop/Stock%20Market%20Trend%20Analyst/app.py) handles raw CSV input with resilient preprocessing:

1. **Flexible Column Normalization**: Maps aliased or case-insensitive column names (e.g. `date`, `timestamp`, `ticker`, `symbol`, `adj_close`, `vol`) to standard names (`Date`, `Symbol`, `Open`, `High`, `Low`, `Close`, `Adj Close`, `Volume`).
2. **Date Parsing & Chronological Sorting**: Parses date strings to ISO `YYYY-MM-DD` timestamps and strictly sorts data chronologically.
3. **Deduplication**: Removes duplicate date entries per stock symbol.
4. **Missing Value Imputation**: Forward-fills (`ffill`) followed by backward-fills (`bfill`) for missing numeric prices, ensuring continuity for rolling indicator calculations.
5. **Validation**: Checks that mandatory OHLCV columns exist and contain valid numeric data.

---

## 📈 Technical Indicators & Mathematical Formulas

### 1. Moving Averages (MA)
- **20-day Moving Average (Short-term)**:
  $$\text{MA}_{20}(t) = \frac{1}{20} \sum_{i=0}^{19} \text{Close}(t-i)$$
- **50-day Moving Average (Medium-term)**:
  $$\text{MA}_{50}(t) = \frac{1}{50} \sum_{i=0}^{49} \text{Close}(t-i)$$
- **200-day Moving Average (Long-term)**:
  $$\text{MA}_{200}(t) = \frac{1}{200} \sum_{i=0}^{199} \text{Close}(t-i)$$

### 2. Relative Strength Index (RSI - 14 Periods)
Measures the velocity and magnitude of directional price movements:
$$\Delta = \text{Close}_t - \text{Close}_{t-1}$$
$$\text{Gain} = \max(\Delta, 0), \quad \text{Loss} = \max(-\Delta, 0)$$
$$\text{AvgGain} = \text{EMA}_{14}(\text{Gain}), \quad \text{AvgLoss} = \text{EMA}_{14}(\text{Loss})$$
$$\text{RS} = \frac{\text{AvgGain}}{\text{AvgLoss}}, \quad \text{RSI} = 100 - \frac{100}{1 + \text{RS}}$$
- **Overbought**: $\text{RSI} \ge 70$
- **Oversold**: $\text{RSI} \le 30$

### 3. Moving Average Convergence Divergence (MACD)
$$\text{MACD Line} = \text{EMA}_{12}(\text{Close}) - \text{EMA}_{26}(\text{Close})$$
$$\text{Signal Line} = \text{EMA}_{9}(\text{MACD Line})$$
$$\text{MACD Histogram} = \text{MACD Line} - \text{Signal Line}$$

### 4. Annualized Volatility
$$\text{Daily Return}_t = \frac{\text{Close}_t - \text{Close}_{t-1}}{\text{Close}_{t-1}} \times 100$$
$$\text{Annualized Volatility} = \text{StdDev}_{20}(\text{Daily Returns}) \times \sqrt{252}$$

---

## 🧭 Trend Detection Algorithm

The rule-based trend classification system evaluates multiple technical factors:

```
                  ┌──────────────────────────────┐
                  │ Evaluate Technical Signals:  │
                  │ 1. MA20 vs MA50 Alignment    │
                  │ 2. Price vs MA200 Baseline   │
                  │ 3. 5-Day & 20-Day Momentum   │
                  │ 4. RSI Oscillator Level      │
                  │ 5. MACD Histogram Direction  │
                  └──────────────┬───────────────┘
                                 │
                 ┌───────────────┴───────────────┐
                 ▼                               ▼
       Bullish Points ≥ 4               Bearish Points ≥ 4
     & Net Score ≥ +2                 & Net Score ≤ -2
                 │                               │
                 ▼                               ▼
      ┌────────────────────┐          ┌────────────────────┐
      │   UPWARD TREND     │          │   DOWNWARD TREND   │
      └────────────────────┘          └────────────────────┘
                 │                               │
                 └───────────────┬───────────────┘
                                 │ Otherwise (Mixed Signals)
                                 ▼
                      ┌────────────────────┐
                      │  SIDEWAYS/NEUTRAL  │
                      └────────────────────┘
```

The system automatically crafts an explanation detailing the key driving factors (e.g. MA crossovers, RSI reading, momentum percentages).

---

## 🤖 Machine Learning Trend Predictor

- **Objective**: Predict whether the stock's closing price on trading day $t+1$ will be higher than trading day $t$.
- **Target Definition**:
  $$y_t = \begin{cases} 1 & \text{if } \text{Close}_{t+1} > \text{Close}_t \\ 0 & \text{if } \text{Close}_{t+1} \le \text{Close}_t \end{cases}$$
- **Engineered Features**:
  1. `Prev_Close`: Lagged closing price
  2. `MA20_Ratio`: $\text{Close} / \text{MA}_{20}$
  3. `MA50_Ratio`: $\text{Close} / \text{MA}_{50}$
  4. `RSI`: 14-period RSI oscillator value
  5. `Daily_Return`: Percentage price change
  6. `Volatility`: 20-day rolling annualized standard deviation
  7. `Volume_Ratio`: $\text{Volume} / \text{MA}_{20}(\text{Volume})$
  8. `Momentum_5D`: 5-day percentage price change
- **Time-Series Split**: Chronological 80% training set and 20% out-of-sample test set (never randomly shuffled to prevent look-ahead bias).
- **Model**: `RandomForestClassifier` with `StandardScaler` pipeline.
- **Evaluation**: Accuracy, Precision, Recall, and Confusion Matrix:

$$\begin{pmatrix} \text{TN (True Bearish)} & \text{FP (False Bullish)} \\ \text{FN (False Bearish)} & \text{TP (True Bullish)} \end{pmatrix}$$

---

## 📁 How to Replace with Any Kaggle Stock Dataset

You can easily replace the dataset using either of the following methods:

### Option A: Using the In-App Uploader
1. Open the web dashboard at `http://127.0.0.1:5000`.
2. Click **"Upload CSV"** in the top navigation bar or switch to the **"Dataset & CSV Upload"** tab.
3. Drag and drop your `.csv` file downloaded from Kaggle (or Yahoo Finance).
4. The dashboard will automatically validate columns, parse dates, train the ML model, and refresh the dashboard.

### Option B: Replacing the File Locally
1. Place your Kaggle CSV file in the `data/` directory.
2. Rename it to `stock_data.csv` (or upload via API).
3. Ensure your CSV contains the standard columns: `Date`, `Open`, `High`, `Low`, `Close`, `Volume` (and optionally `Symbol`).
4. Restart `python app.py` or trigger a refresh in your browser.

---

## ⚖️ Financial & Educational Disclaimer

> **IMPORTANT DISCLAIMER**:
> This software is created exclusively for **educational, analytical, and informational purposes**. It does not constitute financial, investment, legal, or tax advice. Stock market trading involves substantial risk of capital loss. Historical price patterns, technical indicators, and machine learning models cannot predict future financial outcomes with certainty. Never base real-world investment decisions solely on automated tools.
