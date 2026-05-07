import yfinance as yf
import pandas as pd
import numpy as np

# ---------- SETTINGS ----------
initial_capital = 100000
lookback_period = "10y"   # keep smaller for speed

# PARAMETER GRID
stop_loss_list = [0.01, 0.02, 0.03, 0.04,0.1]# 0.05, 0.06, 0.07, 0.08, 0.09, 
drawdown_list = [0.01, 0.02, 0.03, 0.04,0.1]# 0.05, 0.06, 0.07, 0.08, 0.09, 
atr_mult_list = [1, 2, 3, 4, 10]#5, 6, 7, 8, 9, 

# ---------- LOAD NSE TICKERS ----------
def load_nse_tickers():
    df = pd.read_csv("data/EQUITY_L.csv")

    symbols = (
        df["SYMBOL"]
        .dropna()
        .astype(str)
        .str.strip()
        .unique()
        .tolist()
    )

    return [s + ".NS" for s in symbols if "&" not in s]

tickers = load_nse_tickers()[:2050]  # LIMIT for speed
print("Stocks used:", len(tickers))


# ---------- CLEAN DATA ----------
def clean_df(df):
    df = df.copy()

    # remove multi-index columns if any
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    # keep only needed columns
    df = df[["Open", "High", "Low", "Close", "Volume"]]

    return df


# ---------- UT BOT ----------
def compute_utbot(df, atr_period=1, multiplier=1):

    df = clean_df(df)

    high = df["High"]
    low = df["Low"]
    close = df["Close"]

    tr = pd.concat([
        high - low,
        (high - close.shift()).abs(),
        (low - close.shift()).abs()
    ], axis=1).max(axis=1)

    atr = tr.rolling(atr_period).mean()

    df["atr"] = atr
    df["upper"] = close - multiplier * atr
    df["lower"] = close + multiplier * atr

    trend = [1]

    for i in range(1, len(df)):
        if close.iloc[i] > df["lower"].iloc[i - 1]:
            trend.append(1)
        elif close.iloc[i] < df["upper"].iloc[i - 1]:
            trend.append(-1)
        else:
            trend.append(trend[-1])

    df["trend"] = trend
    df["buy"] = (df["trend"] == 1) & (df["trend"].shift() == -1)
    df["sell"] = (df["trend"] == -1) & (df["trend"].shift() == 1)

    df["returns"] = close.pct_change()

    return df


# ---------- LOAD DATA ONCE ----------
all_data = {}

for ticker in tickers:
    try:
        df = yf.download(ticker, period=lookback_period, progress=False)

        if df.empty:
            continue

        df = compute_utbot(df)

        all_data[ticker] = df

    except:
        continue

print("Loaded:", len(all_data))


# ---------- BACKTEST FUNCTION ----------
def run_backtest(stop_loss_pct, drawdown_pct, atr_mult):

    cash = initial_capital
    open_positions = {}
    trade_log = []
    equity_curve = []

    all_dates = sorted(
        set(date for df in all_data.values() for date in df.index)
    )

    for current_date in all_dates:

        # ---------- SELL ----------
        for ticker in list(open_positions.keys()):

            df = all_data[ticker]

            if current_date not in df.index:
                continue

            row = df.loc[current_date]
            pos = open_positions[ticker]

            pos["highest"] = max(pos["highest"], row["Close"])

            stop_price = pos["entry"] * (1 - stop_loss_pct)
            atr_stop = pos["highest"] - (row["atr"] * atr_mult)

            drawdown = (pos["highest"] - row["Close"]) / pos["highest"]

            if row["Close"] <= stop_price:
                reason = "SL"
            elif row["Close"] <= atr_stop:
                reason = "ATR"
            elif drawdown >= drawdown_pct:
                reason = "DD"
            elif row["sell"]:
                reason = "Signal"
            else:
                continue

            exit_price = row["Close"]
            pnl = (exit_price - pos["entry"]) * pos["shares"]

            cash += pos["shares"] * exit_price

            trade_log.append(pnl)

            del open_positions[ticker]

        # ---------- BUY ----------
        for ticker, df in all_data.items():

            if ticker in open_positions:
                continue

            if current_date not in df.index:
                continue

            row = df.loc[current_date]

            if row["buy"]:

                allocation = cash * 0.05
                if allocation <= 0:
                    continue

                shares = allocation / row["Close"]

                cash -= allocation

                open_positions[ticker] = {
                    "entry": row["Close"],
                    "shares": shares,
                    "highest": row["Close"]
                }

        # ---------- EQUITY ----------
        total = cash
        for ticker, pos in open_positions.items():
            df = all_data[ticker]
            if current_date in df.index:
                total += pos["shares"] * df.loc[current_date]["Close"]

        equity_curve.append(total)

    # ---------- METRICS ----------
    if len(equity_curve) == 0:
        return None

    returns = pd.Series(equity_curve).pct_change().dropna()

    sharpe = 0
    if returns.std() != 0:
        sharpe = returns.mean() / returns.std() * np.sqrt(252)

    trades = np.array(trade_log)

    win_rate = 0
    avg_win = 0
    avg_loss = 0

    if len(trades) > 0:
        wins = trades[trades > 0]
        losses = trades[trades < 0]

        win_rate = len(wins) / len(trades)
        avg_win = wins.mean() if len(wins) > 0 else 0
        avg_loss = losses.mean() if len(losses) > 0 else 0

    return {
        "final_capital": equity_curve[-1],
        "return_%": (equity_curve[-1] / initial_capital - 1) * 100,
        "sharpe": sharpe,
        "win_rate": win_rate,
        "avg_win": avg_win,
        "avg_loss": avg_loss,
        "trades": len(trades)
    }


# ---------- OPTIMIZATION ----------
results = []

for sl in stop_loss_list:
    for dd in drawdown_list:
        for atr in atr_mult_list:

            print(f"Running SL={sl}, DD={dd}, ATR={atr}")

            res = run_backtest(sl, dd, atr)

            if res is None:
                continue

            res["stop_loss"] = sl
            res["drawdown"] = dd
            res["atr_mult"] = atr

            results.append(res)


# ---------- SAVE RESULTS ----------
df_results = pd.DataFrame(results)

df_results = df_results.sort_values("final_capital", ascending=False)

df_results.to_excel("optimization_results.xlsx", index=False)

print("\nSaved → optimization_results.xlsx")
print(df_results.head())
