import torch
import torch.nn as nn

class CNNTransformer(nn.Module):
    def __init__(self, in_features, d_model, nhead, num_layers):
        super().__init__()

        self.cnn = nn.Conv1d(
            in_channels=in_features,
            out_channels=d_model,
            kernel_size=3,
            padding=1
        )

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            batch_first=True
        )
        self.transformer = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_layers
        )

        self.mlp = nn.Sequential(
            nn.Linear(d_model, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 1)
        )

    def forward(self, x):
        # x: (B, T, F)
        x = x.permute(0, 2, 1)      # (B, F, T)
        x = self.cnn(x)             # (B, d_model, T)
        x = x.permute(0, 2, 1)      # (B, T, d_model)
        x = self.transformer(x)     # (B, T, d_model)
        x = x[:, -1, :]             # (B, d_model)
        out = self.mlp(x)           # (B, 1)
        return out