"""The self-model: a small network that predicts where the camera will see the tip."""

import torch
from torch import nn

IMAGE_SIZE = 240


class TipModel(nn.Module):
    """Maps joint angles (n, 2) in radians to tip pixels (n, 2), scaled to -1..1."""

    def __init__(self, hidden: int = 64) -> None:
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(4, hidden),
            nn.Tanh(),
            nn.Linear(hidden, hidden),
            nn.Tanh(),
            nn.Linear(hidden, 2),
        )

    def forward(self, angles: torch.Tensor) -> torch.Tensor:
        # sin and cos make -180 and +180 degrees look identical, as they are for the real arm.
        features = torch.cat([torch.sin(angles), torch.cos(angles)], dim=1)
        return self.layers(features)


def scale_pixels(pixels: torch.Tensor) -> torch.Tensor:
    """0..240 pixels -> -1..1, a range that networks learn well in."""
    return pixels / (IMAGE_SIZE / 2) - 1


def unscale_pixels(scaled: torch.Tensor) -> torch.Tensor:
    """Undo scale_pixels."""
    return (scaled + 1) * (IMAGE_SIZE / 2)
