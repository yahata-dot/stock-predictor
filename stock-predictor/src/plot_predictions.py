import torch
import yaml
import numpy as np
import matplotlib.pyplot as plt

from src.data.fetcher import fetch_stock
from src.data.dataset import create_dataset
from src.model.cnn_transformer import CNNTransformer

def main():
    config = yaml.safe_load(open("config/config.yaml"))

    # 元データ
    df_raw = fetch_stock(
        config["ticker"],
        config["period"],
        config["interval"]
    )

    # ★ create_dataset から df_processed を受け取る
    X, y, scaler_all, scaler_target, scaler_close, df_processed = create_dataset(
        df_raw,
        config["features"],
        config["seq_len"]
    )

    # テストデータ分割
    split = int(len(X) * 0.8)
    X_test = X[split:]

    X_test_tensor = torch.tensor(X_test, dtype=torch.float32)

    num_features = X.shape[2]

    # モデル読み込み
    model = CNNTransformer(
        in_features=num_features,
        d_model=config["d_model"],
        nhead=config["nhead"],
        num_layers=config["num_layers"]
    )
    model.load_state_dict(torch.load("model.pth"))
    model.eval()

    # 差分予測
    pred_scaled = model(X_test_tensor).detach().numpy()
    pred_diff = scaler_target.inverse_transform(pred_scaled).flatten()

    # 各シーケンスの最後の Close（スケール済み）
    last_close_scaled = X_test[:, -1, 0].reshape(-1, 1)

    # Close 専用スケーラーで逆変換
    last_close = scaler_close.inverse_transform(last_close_scaled).flatten()

    # 絶対値復元
    pred_price = last_close + pred_diff
    print("len(pred_price) =", len(pred_price))


    # ★ create_dataset と完全同期した df_processed を使う
    actual_close = df_processed["Close"].values[-len(pred_price):]
    
    x = np.arange(len(pred_price), dtype=int)

    fig, ax = plt.subplots(figsize=(12, 6))
    ax.plot(x, actual_close, label="Actual", color="blue")
    ax.plot(x, pred_price, label="Predicted", color="red")

    ax.set_xlim(0, len(pred_price)-1)   # ★ x軸を強制固定
    ax.set_xlabel("Test Data Index")
    ax.set_ylabel("Price (JPY)")
    ax.set_title("Actual vs Predicted Close Price")
    ax.grid(True)
    ax.legend()

    plt.show()



if __name__ == "__main__":
    main()