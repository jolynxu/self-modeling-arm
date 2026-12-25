"""Train the tip model on babbling data and report the error on poses it never saw."""

from pathlib import Path

import numpy as np
import torch

from self_model_arm.model import TipModel, scale_pixels, unscale_pixels

DATA = Path("data/babble.npz")
OUTPUT = Path("outputs/tip_model.pt")
N_TRAIN = 800
STEPS = 3000


def mean_pixel_error(model: TipModel, angles: torch.Tensor, pixels: torch.Tensor) -> float:
    """Average distance, in pixels, between predicted and observed tip."""
    with torch.no_grad():
        predicted = unscale_pixels(model(angles))
    return (predicted - pixels).norm(dim=1).mean().item()


def main() -> None:
    torch.manual_seed(0)
    data = np.load(DATA)
    angles = torch.tensor(data["commands"], dtype=torch.float32)
    pixels = torch.tensor(data["tip_pixels"], dtype=torch.float32)
    train_angles, test_angles = angles[:N_TRAIN], angles[N_TRAIN:]
    train_pixels, test_pixels = pixels[:N_TRAIN], pixels[N_TRAIN:]

    model = TipModel()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.003)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=STEPS + 1)

    target = scale_pixels(train_pixels)

    for step in range(STEPS + 1):

        prediction = model(train_angles) 
        loss = ((prediction-target) ** 2).mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        scheduler.step()

        if step % 500 == 0:
            error = mean_pixel_error(model, test_angles, test_pixels)
            print(f"step {step:4d}  error on unseen poses: {error:6.2f} px")

    OUTPUT.parent.mkdir(exist_ok=True)
    torch.save(model.state_dict(), OUTPUT)
    print(f"Saved {OUTPUT}")


if __name__ == "__main__":
    main()
