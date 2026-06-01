import torch
import torch.nn as nn
import torch.optim as optim
import yaml

from src.data.fetcher import fetch_stock
from src.data.dataset import create_dataset
from src.model.cnn_transformer import CNNTransformer

def main():
    config = yaml.safe_load(open("config/config.yaml"))

    df = fetch_stock(
        config["ticker"],
        config["period"],
        config["interval"]
    )

    X, y, scaler_all, scaler_target, scaler_close,df_processed = create_dataset(
        df,
        config["features"],
        config["seq_len"]
    )
    
    print("df rows after dropna:", len(df))
    print("X shape:", X.shape)
    print("y shape:", y.shape)

    split = int(len(X) * 0.8)
    X_train, X_val = X[:split], X[split:]
    y_train, y_val = y[:split], y[split:]

    X_train = torch.tensor(X_train, dtype=torch.float32)
    y_train = torch.tensor(y_train, dtype=torch.float32)
    X_val = torch.tensor(X_val, dtype=torch.float32)
    y_val = torch.tensor(y_val, dtype=torch.float32)

    num_features = X.shape[2]

    model = CNNTransformer(
        in_features=num_features,
        d_model=config["d_model"],
        nhead=config["nhead"],
        num_layers=config["num_layers"]
    )

    criterion = nn.SmoothL1Loss()  # ★ 振れ幅が出やすい
    optimizer = optim.Adam(model.parameters(), lr=config["lr"])

    epochs = config["epochs"]

    for epoch in range(1, epochs + 1):
        model.train()
        optimizer.zero_grad()
        pred = model(X_train)
        loss = criterion(pred, y_train)
        loss.backward()
        optimizer.step()

        model.eval()
        with torch.no_grad():
            val_pred = model(X_val)
            val_loss = criterion(val_pred, y_val)

        if epoch % 5 == 0 or epoch == 1 or epoch == epochs:
            print(f"Epoch {epoch}/{epochs}  train={loss.item():.6f}  val={val_loss.item():.6f}")

    torch.save(model.state_dict(), "model.pth")
    print("モデル保存完了: model.pth")

if __name__ == "__main__":
    main()