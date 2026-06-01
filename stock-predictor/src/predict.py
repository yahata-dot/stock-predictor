import torch
import yaml
import numpy as np

from src.data.fetcher import fetch_stock
from src.data.dataset import create_dataset
from src.model.cnn_transformer import CNNTransformer

def main():
    config = yaml.safe_load(open("config/config.yaml"))

    # 元データ取得
    df_raw = fetch_stock(
        config["ticker"],
        config["period"],
        config["interval"]
    )

    # ★ create_dataset から df_processed を含む6つを受け取る
    X, y, scaler_all, scaler_target, scaler_close, df_processed = create_dataset(
        df_raw,
        config["features"],
        config["seq_len"]
    )

    # 最新の1シーケンスだけを使って予測
    X_last = X[-1:]  # shape = (1, seq_len, features)
    X_last_tensor = torch.tensor(X_last, dtype=torch.float32)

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

    # ★ 差分予測
    pred_scaled = model(X_last_tensor).detach().numpy()
    pred_diff = scaler_target.inverse_transform(pred_scaled).flatten()[0]

    # ★ 最新シーケンスの最後の Close（スケール済み）
    last_close_scaled = X_last[:, -1, 0].reshape(-1, 1)

    # ★ Close 専用スケーラーで逆変換
    last_close = scaler_close.inverse_transform(last_close_scaled).flatten()[0]

    # ★ 絶対値復元（明日の予測株価）
    pred_price = last_close + pred_diff

    print("----- Prediction Result -----")
    print(f"Last Close Price : {last_close:.2f} JPY")
    print(f"Predicted Diff   : {pred_diff:.2f} JPY")
    print(f"Predicted Close  : {pred_price:.2f} JPY")
    print("-----------------------------")

if __name__ == "__main__":
    main()