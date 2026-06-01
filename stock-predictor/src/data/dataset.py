import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler

def create_dataset(df, features, seq_len):
    df = df.copy()

    # 1. 基本4特徴量
    df = df[["Close", "High", "Low", "Volume"]]

    # 2. 追加特徴量
    df["Return"] = df["Close"].pct_change()
    df["Range"] = df["High"] - df["Low"]

    delta = df["Close"].diff()
    gain = delta.where(delta > 0, 0)
    loss = -delta.where(delta < 0, 0)
    avg_gain = gain.rolling(14).mean()
    avg_loss = loss.rolling(14).mean()
    rs = avg_gain / avg_loss
    df["RSI"] = 100 - (100 / (1 + rs))

    ema12 = df["Close"].ewm(span=12, adjust=False).mean()
    ema26 = df["Close"].ewm(span=26, adjust=False).mean()
    df["MACD"] = ema12 - ema26
    df["MACD_signal"] = df["MACD"].ewm(span=9, adjust=False).mean()
    df["MACD_hist"] = df["MACD"] - df["MACD_signal"]

    df["MA20"] = df["Close"].rolling(window=20).mean()
    df["STD20"] = df["Close"].rolling(window=20).std()
    df["BB_upper"] = df["MA20"] + 2 * df["STD20"]
    df["BB_lower"] = df["MA20"] - 2 * df["STD20"]
    df.drop(columns=["STD20"], inplace=True)

    df["MA5"] = df["Close"].rolling(window=5).mean()

    # 3. 予測対象：差分
    df["Target"] = df["Close"].diff()

    # 4. 欠損除去
    df = df.dropna().reset_index(drop=True)

    # 5. features の順番で並べる
    df = df[features + ["Target"]]

    # 6. スケーラー
    scaler_close = MinMaxScaler()
    scaler_close.fit(df[["Close"]])

    scaler_all = MinMaxScaler()
    scaled = scaler_all.fit_transform(df[features])

    scaler_target = MinMaxScaler()
    scaler_target.fit(df[["Target"]])

    # 7. シーケンス生成
    X, y = [], []
    for i in range(len(df) - seq_len):
        X.append(scaled[i:i+seq_len])
        y.append(scaler_target.transform(df[["Target"]].iloc[[i+seq_len]])[0, 0])

    return (
        np.array(X),
        np.array(y).reshape(-1, 1),
        scaler_all,
        scaler_target,
        scaler_close,
        df  # ★ dropna 後の df を返す
    )