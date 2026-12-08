
import yfinance as yf
import pandas as pd
import numpy as np


def analyze_stock(ticker, period="6mo"):

    ticker = ticker.upper().strip()

    # Download historical stock data
    stock = yf.Ticker(ticker)

    data = stock.history(
        period=period,
        interval="1d",
        auto_adjust=True
    )

    if data.empty or len(data) < 50:
        raise ValueError(
            f"Insufficient historical data for {ticker}"
        )

    # Extract closing prices
    close = data["Close"].dropna()

    # Current available closing price
    current_price = float(close.iloc[-1])

    # Moving averages
    data["20_MA"] = close.rolling(20).mean()
    data["50_MA"] = close.rolling(50).mean()

    ma20 = float(data["20_MA"].iloc[-1])
    ma50 = float(data["50_MA"].iloc[-1])

    # Trend classification
    if current_price > ma20 > ma50:
        trend = "Strong Uptrend"

    elif current_price < ma20 < ma50:
        trend = "Strong Downtrend"

    else:
        trend = "Mixed Trend"

    # Calculate daily price changes
    changes = close.diff()

    gains = changes.clip(lower=0)
    losses = -changes.clip(upper=0)

    # Wilder's RSI calculation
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

    # Handle zero-loss situations
    data.loc[
        (avg_loss == 0) & (avg_gain > 0), "RSI"
    ] = 100

    data.loc[
        (avg_loss == 0) & (avg_gain == 0), "RSI"
    ] = 50

    rsi = float(data["RSI"].iloc[-1])

    if rsi > 70:
        rsi_status = "Overbought"

    elif rsi < 30:
        rsi_status = "Oversold"

    else:
        rsi_status = "Neutral"

    # Daily returns
    data["Daily_Return"] = close.pct_change()

    # 20-day annualized historical volatility
    data["Volatility"] = (
        data["Daily_Return"]
        .rolling(20)
        .std() * np.sqrt(252)
    )

    volatility = float(
        data["Volatility"].iloc[-1] * 100
    )

    if volatility > 40:
        volatility_status = "High"

    elif volatility > 25:
        volatility_status = "Medium"

    else:
        volatility_status = "Low"

    # Recommendation scoring model
    score = 0

    if trend == "Strong Uptrend":
        score += 2

    elif trend == "Strong Downtrend":
        score -= 2

    if rsi < 30:
        score += 1

    elif rsi > 70:
        score -= 1

    if volatility_status == "High":
        score -= 1

    if score >= 2:
        recommendation = "BUY"

    elif score <= -2:
        recommendation = "SELL"

    else:
        recommendation = "HOLD"

    # Interpretation
    interpretation = []

    if trend == "Strong Uptrend":
        interpretation.append(
            "The stock shows bullish momentum."
        )

    elif trend == "Strong Downtrend":
        interpretation.append(
            "The stock shows bearish momentum."
        )

    else:
        interpretation.append(
            "The stock has a mixed technical trend."
        )

    if rsi_status == "Overbought":
        interpretation.append(
            "RSI indicates potentially overbought conditions."
        )

    elif rsi_status == "Oversold":
        interpretation.append(
            "RSI indicates potentially oversold conditions."
        )

    else:
        interpretation.append(
            "RSI is currently in neutral territory."
        )

    if volatility_status == "High":
        interpretation.append(
            "Elevated volatility indicates increased price risk."
        )

    elif volatility_status == "Medium":
        interpretation.append(
            "Volatility is moderate."
        )

    else:
        interpretation.append(
            "Volatility is relatively low."
        )

    interpretation.append(
        f"The technical scoring model generates a {recommendation} signal."
    )

    return {
        "ticker": ticker,
        "current_price": current_price,
        "ma20": ma20,
        "ma50": ma50,
        "trend": trend,
        "rsi": rsi,
        "rsi_status": rsi_status,
        "volatility": volatility,
        "volatility_status": volatility_status,
        "score": score,
        "recommendation": recommendation,
        "interpretation": interpretation,
        "data": data,
        "close": close
    }
