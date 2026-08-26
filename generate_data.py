"""
Generate a realistic historical multi-stock dataset for Stock Market Trend Analyst.
Generates daily OHLCV data for AAPL, MSFT, GOOGL, AMZN, TSLA, NVDA from 2021 to 2024.
"""
import os
import numpy as np
import pandas as pd
from datetime import datetime, timedelta

def generate_stock_data():
    np.random.seed(42)
    os.makedirs("data", exist_ok=True)
    os.makedirs("models", exist_ok=True)
    os.makedirs("templates", exist_ok=True)
    os.makedirs("static/css", exist_ok=True)
    os.makedirs("static/js", exist_ok=True)

    # Date range: 2021-01-04 to 2024-05-31 (trading days)
    start_date = datetime(2021, 1, 4)
    end_date = datetime(2024, 5, 31)
    
    # Generate business days
    dates = pd.bdate_range(start=start_date, end=end_date)
    
    stocks_config = {
        "AAPL": {
            "start_price": 130.0,
            "drift": 0.00045,
            "volatility": 0.016,
            "base_volume": 75000000,
            "vol_variance": 20000000
        },
        "MSFT": {
            "start_price": 220.0,
            "drift": 0.00055,
            "volatility": 0.015,
            "base_volume": 28000000,
            "vol_variance": 8000000
        },
        "GOOGL": {
            "start_price": 88.0,
            "drift": 0.0004,
            "volatility": 0.017,
            "base_volume": 32000000,
            "vol_variance": 10000000
        },
        "AMZN": {
            "start_price": 160.0,
            "drift": 0.00035,
            "volatility": 0.021,
            "base_volume": 45000000,
            "vol_variance": 15000000
        },
        "TSLA": {
            "start_price": 240.0,
            "drift": 0.0003,
            "volatility": 0.035,
            "base_volume": 90000000,
            "vol_variance": 35000000
        },
        "NVDA": {
            "start_price": 135.0,
            "drift": 0.0012,
            "volatility": 0.028,
            "base_volume": 48000000,
            "vol_variance": 20000000
        }
    }

    all_records = []

    for symbol, cfg in stocks_config.items():
        price = cfg["start_price"]
        for dt in dates:
            # Add market cycles / regimes:
            year = dt.year
            month = dt.month
            
            # Regime modifier for market dynamics (2021 bull, 2022 bear, 2023-2024 recovery/AI rally)
            regime_drift = cfg["drift"]
            regime_vol = cfg["volatility"]
            
            if year == 2021:
                regime_drift += 0.0004
            elif year == 2022:
                regime_drift -= 0.0010
                regime_vol *= 1.25
            elif year == 2023:
                regime_drift += 0.0007
            elif year >= 2024:
                regime_drift += 0.0005

            daily_return = np.random.normal(regime_drift, regime_vol)
            close_price = max(price * (1 + daily_return), 5.0)
            
            # Realistic Open, High, Low
            intra_vol = regime_vol * 0.7
            open_price = price * (1 + np.random.normal(0, intra_vol * 0.5))
            high_price = max(open_price, close_price) * (1 + abs(np.random.normal(0, intra_vol)))
            low_price = min(open_price, close_price) * (1 - abs(np.random.normal(0, intra_vol)))
            
            # Ensure proper OHLC bounds
            high_price = max(high_price, open_price, close_price)
            low_price = min(low_price, open_price, close_price)
            
            # Adj close
            adj_close = close_price * 0.995
            
            # Volume with correlation to price moves
            vol_multiplier = 1 + min(abs(daily_return) * 15, 3.0)
            volume = int(max(cfg["base_volume"] * vol_multiplier + np.random.normal(0, cfg["vol_variance"]), 1000000))
            
            all_records.append({
                "Date": dt.strftime("%Y-%m-%d"),
                "Symbol": symbol,
                "Open": round(open_price, 2),
                "High": round(high_price, 2),
                "Low": round(low_price, 2),
                "Close": round(close_price, 2),
                "Adj Close": round(adj_close, 2),
                "Volume": volume
            })
            
            price = close_price

    df = pd.DataFrame(all_records)
    # Sort chronologically and by symbol
    df = df.sort_values(by=["Date", "Symbol"]).reset_index(drop=True)
    csv_path = os.path.join("data", "stock_data.csv")
    df.to_csv(csv_path, index=False)
    print(f"Generated {len(df)} rows of multi-stock data in {csv_path}")

if __name__ == "__main__":
    generate_stock_data()
