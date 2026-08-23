from __future__ import annotations

import torch
import torch.nn as nn


class CRNN(nn.Module):
    """
    A simple CRNN model for license plate recognition with CTC loss.

    The CNN extracts features and reduces the height dimension; we then
    average over height to produce a sequence along the width dimension,
    which is fed into a BiLSTM and a classification head.
    """

    def __init__(
        self,
        num_classes: int,
        in_channels: int = 1,
        lstm_hidden_size: int = 384,
        lstm_layers: int = 3,
    ) -> None:
        super().__init__()

        # Feature extractor
        self.features = nn.Sequential(
            nn.Conv2d(in_channels, 64, kernel_size=3, stride=1, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),  # H/2, W/2

            nn.Conv2d(64, 128, kernel_size=3, stride=1, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),  # H/4, W/4

            nn.Conv2d(128, 256, kernel_size=3, stride=1, padding=1),
            nn.ReLU(inplace=True),

            nn.Conv2d(256, 256, kernel_size=3, stride=1, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=(2, 1), stride=(2, 1)),  # H/8, W/4

            nn.Conv2d(256, 512, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=(2, 1), stride=(2, 1)),  # H/16, W/4
        )

        self.sequence_proj = nn.Linear(512, lstm_hidden_size)

        self.rnn = nn.LSTM(
            input_size=lstm_hidden_size,
            hidden_size=lstm_hidden_size,
            num_layers=lstm_layers,
            bidirectional=True,
            dropout=0.3 if lstm_layers > 1 else 0.0,
        )

        self.classifier = nn.Linear(lstm_hidden_size * 2, num_classes)

    @staticmethod
    def time_reduction_factor() -> int:
        """Width reduction due to CNN downsampling (here: 4)."""
        return 4

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        """
        Args:
            images: [B, 1, H, W]
        Returns:
            logits: [T, B, C] where T is the time steps along width
        """
        x = self.features(images)  # [B, 512, H', W']
        # Average pool over height to get a sequence along width: [B, 512, W']
        x = x.mean(dim=2)
        # Project channel dim to LSTM hidden size for stability
        x = x.transpose(1, 2)  # [B, W', 512]
        x = self.sequence_proj(x)  # [B, W', H]
        x = x.transpose(0, 1)  # [W', B, H]

        x, _ = self.rnn(x)  # [W', B, 2*H]
        logits = self.classifier(x)  # [W', B, C]
        return logits
