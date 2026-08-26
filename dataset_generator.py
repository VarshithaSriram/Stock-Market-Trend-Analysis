"""
Embedded dataset generator and initial loader for Stock Market Trend Analyst.
Can be imported by app.py to guarantee a rich multi-year dataset on launch.
"""
import os
import math
import random
from datetime import datetime, timedelta

def get_default_stock_dataset_content():
    # Seed for deterministic realistic market data
    random.seed(1337)
    
    symbols_data = {
        "AAPL": {"base": 150.0, "drift": 0.0004, "vol": 0.015, "vol_base": 70000000},
        "MSFT": {"base": 280.0, "drift": 0.0006, "vol": 0.014, "vol_base": 28000000},
        "GOOGL": {"base": 110.0, "drift": 0.0003, "vol": 0.016, "vol_base": 30000000},
        "AMZN": {"base": 130.0, "drift": 0.0004, "vol": 0.020, "vol_base": 55000000},
        "TSLA": {"base": 250.0, "drift": 0.0002, "vol": 0.032, "vol_base": 95000000},
        "NVDA": {"base": 160.0, "drift": 0.0014, "vol": 0.028, "vol_base": 45000000}
    }
    
    start_date = datetime(2022, 1, 3)
    end_date = datetime(2024, 5, 31)
    
    cur_date = start_date
    dates = []
    while cur_date <= end_date:
        if cur_date.weekday() < 5: # Monday to Friday
            dates.append(cur_date)
        cur_date += timedelta(days=1)
        
    rows = ["Date,Symbol,Open,High,Low,Close,Adj Close,Volume"]
    
    for symbol, params in symbols_data.items():
        price = params["base"]
        for dt in dates:
            year = dt.year
            month = dt.month
            
            # Market macro cycle adjustments
            drift = params["drift"]
            vol = params["vol"]
            if year == 2022:
                # 2022 Bear Market
                drift -= 0.0009
                vol *= 1.2
            elif year == 2023:
                # 2023 Recovery
                drift += 0.0008
            elif year == 2024:
                # 2024 Bullish Rally
                drift += 0.0005
                
            # Periodic cycle wave
            day_idx = (dt - start_date).days
            wave = 0.003 * math.sin(day_idx / 25.0)
            
            # Box-Muller normal approximation
            u1 = max(random.random(), 1e-9)
            u2 = max(random.random(), 1e-9)
            z = math.sqrt(-2.0 * math.log(u1)) * math.cos(2.0 * math.pi * u2)
            
            ret = drift + wave + vol * z
            close_price = max(price * (1.0 + ret), 5.0)
            
            # Intraday Open, High, Low
            open_ret = (random.random() - 0.5) * vol * 0.8
            open_price = max(price * (1.0 + open_ret), 5.0)
            
            high_price = max(open_price, close_price) * (1.0 + abs(z) * vol * 0.6)
            low_price = min(open_price, close_price) * (1.0 - abs(z) * vol * 0.6)
            
            high_price = max(high_price, open_price, close_price)
            low_price = min(low_price, open_price, close_price)
            
            adj_close = round(close_price * 0.994, 2)
            
            vol_mult = 1.0 + min(abs(ret) * 12.0, 3.0) + (random.random() - 0.5) * 0.4
            volume = int(max(params["vol_base"] * vol_mult, 500000))
            
            rows.append(f"{dt.strftime('%Y-%m-%d')},{symbol},{open_price:.2f},{high_price:.2f},{low_price:.2f},{close_price:.2f},{adj_close:.2f},{volume}")
            price = close_price

    return "\n".join(rows)

def ensure_dataset_exists(csv_path="data/stock_data.csv"):
    os.makedirs(os.path.dirname(csv_path), exist_ok=True)
    if not os.path.exists(csv_path) or os.path.getsize(csv_path) < 100000:
        content = get_default_stock_dataset_content()
        with open(csv_path, "w", encoding="utf-8") as f:
            f.write(content)
        print(f"Dataset generated and written to {csv_path} with {len(content.splitlines())} lines.")

if __name__ == "__main__":
    ensure_dataset_exists()
