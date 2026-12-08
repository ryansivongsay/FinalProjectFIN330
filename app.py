import yfinance as yf
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# ==========================================
# 1. DOWNLOAD STOCK DATA
# ==========================================

ticker = "PLTR"

stock = yf.Ticker(ticker)

# Download the last 6 months of daily stock data
data = stock.history(period="6mo", interval="1d")

if data.empty:
    raise ValueError("No stock data downloaded. Check ticker or connection.")

# Extract closing price series
close = data["Close"].dropna()

# Current stock price (latest available closing price)
current_price = close.iloc[-1]

# ==========================================
# 2. CALCULATE MOVING AVERAGES
# ==========================================

data["20_MA"] = close.rolling(window=20).mean()
data["50_MA"] = close.rolling(window=50).mean()

ma20 = data["20_MA"].iloc[-1]
ma50 = data["50_MA"].iloc[-1]

# ==========================================
# 3. IDENTIFY STOCK TREND
# ==========================================

if current_price > ma20 > ma50:
    trend = "Strong Uptrend"

elif current_price < ma20 < ma50:
    trend = "Strong Downtrend"

else:
    trend = "Mixed Trend"

# ==========================================
# 4. CALCULATE 14-DAY RSI
# ==========================================

price_changes = close.diff()

gains = price_changes.clip(lower=0)
losses = -price_changes.clip(upper=0)

# Calculate average gains and losses
avg_gain = gains.ewm(
    alpha=1/14,
    min_periods=14,
    adjust=False
).mean()

avg_loss = losses.ewm(
    alpha=1/14,
    min_periods=14,
    adjust=False
).mean()

rs = avg_gain / avg_loss

data["RSI"] = 100 - (100 / (1 + rs))

rsi = data["RSI"].iloc[-1]

# Handle edge cases
if avg_loss.iloc[-1] == 0:
    rsi = 100 if avg_gain.iloc[-1] > 0 else 50

# RSI interpretation
if rsi > 70:
    rsi_status = "Overbought"

elif rsi < 30:
    rsi_status = "Oversold"

else:
    rsi_status = "Neutral"

# ==========================================
# 5. CALCULATE 20-DAY ANNUALIZED VOLATILITY
# ==========================================

# Calculate daily percentage returns
daily_returns = close.pct_change()

# Calculate rolling 20-day standard deviation
data["20D_Volatility"] = (
    daily_returns.rolling(window=20).std() * np.sqrt(252)
)

volatility = data["20D_Volatility"].iloc[-1] * 100

# Volatility classification
if volatility > 40:
    volatility_status = "High"

elif volatility > 25:
    volatility_status = "Medium"

else:
    volatility_status = "Low"

# ==========================================
# 6. GENERATE TRADING RECOMMENDATION
# ==========================================

# Score-based recommendation system
score = 0

# Trend indicator
if trend == "Strong Uptrend":
    score += 2

elif trend == "Strong Downtrend":
    score -= 2

# RSI indicator
if rsi < 30:
    score += 1

elif rsi > 70:
    score -= 1

# Volatility indicator
if volatility_status == "High":
    score -= 1

# Generate final recommendation
if score >= 2:
    recommendation = "BUY"

elif score <= -2:
    recommendation = "SELL"

else:
    recommendation = "HOLD"

# ==========================================
# 7. DISPLAY RESULTS
# ==========================================

print("\n======================================")
print("       PLTR STOCK ANALYSIS")
print("======================================")

print(f"Analysis Date: {close.index[-1].date()}")
print(f"Current Stock Price: ${current_price:.2f}")

print("\n--- Moving Averages ---")
print(f"20-Day Moving Average: ${ma20:.2f}")
print(f"50-Day Moving Average: ${ma50:.2f}")
print(f"Stock Trend: {trend}")

print("\n--- RSI Analysis ---")
print(f"14-Day RSI: {rsi:.2f}")
print(f"RSI Interpretation: {rsi_status}")

print("\n--- Volatility Analysis ---")
print(f"20-Day Annualized Volatility: {volatility:.2f}%")
print(f"Volatility Classification: {volatility_status}")

print("\n--- Trading Recommendation ---")
print(f"Final Recommendation: {recommendation}")

# ==========================================
# 8. EXPLAIN RESULTS
# ==========================================

print("\n--- STOCK ANALYSIS INTERPRETATION ---")

if trend == "Strong Uptrend":
    print("PLTR is showing bullish momentum, with its price")
    print("above both moving averages.")

elif trend == "Strong Downtrend":
    print("PLTR is showing bearish momentum, with its price")
    print("below both moving averages.")

else:
    print("PLTR is showing a mixed trend. The moving averages")
    print("do not indicate a clear upward or downward trend.")

if rsi_status == "Overbought":
    print("RSI indicates overbought conditions. A price")
    print("pullback may be possible.")

elif rsi_status == "Oversold":
    print("RSI indicates oversold conditions. A potential")
    print("price recovery may occur.")

else:
    print("RSI is neutral, indicating neither overbought")
    print("nor oversold conditions.")

if volatility_status == "High":
    print("PLTR has high volatility, suggesting larger")
    print("potential price fluctuations and increased risk.")

elif volatility_status == "Medium":
    print("PLTR has medium volatility, suggesting")
    print("moderate price fluctuations.")

else:
    print("PLTR has low volatility relative to the")
    print("specified classification thresholds.")

print(f"\nOverall Assessment: {recommendation}")

# ==========================================
# 9. PLOT STOCK PRICE AND MOVING AVERAGES
# ==========================================

plt.figure(figsize=(14, 7))

plt.plot(close.index, close,
         label="PLTR Closing Price",
         color="blue")

plt.plot(data.index, data["20_MA"],
         label="20-Day Moving Average",
         color="orange")

plt.plot(data.index, data["50_MA"],
         label="50-Day Moving Average",
         color="red")

plt.title("PLTR Stock Price and Moving Averages (6 Months)")
plt.xlabel("Date")
plt.ylabel("Stock Price ($)")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()

# ==========================================
# 10. PLOT RSI
# ==========================================

plt.figure(figsize=(14, 4))

plt.plot(data.index, data["RSI"],
         label="14-Day RSI",
         color="purple")

plt.axhline(70, color="red",
            linestyle="--", label="Overbought (70)")

plt.axhline(30, color="green",
            linestyle="--", label="Oversold (30)")

plt.title("PLTR 14-Day Relative Strength Index")
plt.xlabel("Date")
plt.ylabel("RSI")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()

# ==========================================
# 11. DISPLAY LAST 10 DAYS OF DATA
# ==========================================

print("\n--- Last 10 Trading Days ---")

print(data[
    ["Close", "20_MA", "50_MA", "RSI", "20D_Volatility"]
].tail(10).round(2))
