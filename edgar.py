
import yfinance as yf
import pandas as pd
import numpy as np


def analyze_portfolio(holdings, period="1y"):

    prices = {}

    # Download historical prices for each holding
    for holding in holdings:

        ticker = holding["Ticker"].upper().strip()
        shares = float(holding["Shares"])

        if shares <= 0:
            continue

        history = yf.Ticker(ticker).history(
            period=period,
            interval="1d",
            auto_adjust=True
        )

        if history.empty:
            continue

        prices[ticker] = history["Close"]

    if not prices:
        raise ValueError("No valid portfolio data found.")

    price_df = pd.DataFrame(prices).sort_index()

    # Use available historical prices
    price_df = price_df.ffill().dropna()

    if price_df.empty:
        raise ValueError("Unable to align portfolio price data.")

    shares_map = {
        h["Ticker"].upper().strip(): float(h["Shares"])
        for h in holdings
        if float(h["Shares"]) > 0
    }

    cost_map = {
        h["Ticker"].upper().strip(): float(h["Avg Cost"])
        for h in holdings
        if float(h["Shares"]) > 0
    }

    valid_tickers = list(price_df.columns)

    shares_map = {
        ticker: shares_map[ticker]
        for ticker in valid_tickers
    }

    cost_map = {
        ticker: cost_map[ticker]
        for ticker in valid_tickers
    }

    # Calculate portfolio market value
    position_values = price_df.mul(
        pd.Series(shares_map)
    )

    portfolio_value = position_values.sum(axis=1)

    # Calculate current portfolio value
    current_value = float(portfolio_value.iloc[-1])

    # Calculate cost basis
    cost_basis = sum(
        shares_map[ticker] * cost_map[ticker]
        for ticker in valid_tickers
    )

    total_gain = current_value - cost_basis

    total_return = (
        (total_gain / cost_basis) * 100
        if cost_basis > 0 else 0
    )

    # Individual position analysis
    latest_prices = price_df.iloc[-1]

    positions = []

    for ticker in valid_tickers:

        shares = shares_map[ticker]
        current_price = float(latest_prices[ticker])

        invested = shares * cost_map[ticker]
        market_value = shares * current_price

        gain = market_value - invested

        gain_pct = (
            gain / invested * 100
            if invested > 0 else 0
        )

        weight = (
            market_value / current_value * 100
            if current_value > 0 else 0
        )

        positions.append({
            "Ticker": ticker,
            "Shares": shares,
            "Current Price": current_price,
            "Market Value": market_value,
            "Cost Basis": invested,
            "Gain/Loss": gain,
            "Return %": gain_pct,
            "Weight %": weight
        })

    positions_df = pd.DataFrame(positions)

    # Portfolio daily returns
    portfolio_returns = portfolio_value.pct_change().dropna()

    # Portfolio annualized volatility
    portfolio_volatility = (
        portfolio_returns.std() * np.sqrt(252) * 100
    )

    # Download S&P 500 benchmark
    benchmark_data = yf.Ticker("SPY").history(
        period=period,
        interval="1d",
        auto_adjust=True
    )

    if benchmark_data.empty:
        benchmark_return = np.nan
        comparison = None
    else:
        benchmark = benchmark_data["Close"].reindex(
            portfolio_value.index
        ).ffill().dropna()

        if len(benchmark) >= 2:
            benchmark_return = (
                benchmark.iloc[-1] / benchmark.iloc[0] - 1
            ) * 100

            portfolio_return_period = (
                portfolio_value.loc[benchmark.index].iloc[-1]
                / portfolio_value.loc[benchmark.index].iloc[0]
                - 1
            ) * 100

            comparison = pd.Series({
                "Portfolio": portfolio_return_period,
                "S&P 500 (SPY)": benchmark_return
            })
        else:
            benchmark_return = np.nan
            comparison = None

    return {
        "current_value": current_value,
        "cost_basis": cost_basis,
        "total_gain": total_gain,
        "total_return": total_return,
        "volatility": portfolio_volatility,
        "positions": positions_df,
        "portfolio_history": portfolio_value,
        "portfolio_returns": portfolio_returns,
        "benchmark_return": benchmark_return,
        "comparison": comparison
    }
