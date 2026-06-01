import yfinance as yf
from pathlib import Path

def fetch_stock(ticker, period="5y", interval="1d"):
    df = yf.download(
        ticker,
        period="6mo",
        #period=period,
        interval=interval,
        auto_adjust=False,
        progress=False
    )

    if df.empty:
        raise ValueError(f"データ取得失敗: {ticker}")

    Path("data/raw").mkdir(parents=True, exist_ok=True)
    df.to_csv(f"data/raw/{ticker}.csv")

    return df