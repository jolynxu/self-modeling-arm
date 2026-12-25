"""Reach a target by searching for joint angles with the learned self-model."""

import torch

from self_model_arm.model import TipModel, scale_pixels

N_STARTS = 16
STEPS = 300


def find_angles(
    model: TipModel, target_pixel: torch.Tensor, joint_limits: torch.Tensor
) -> torch.Tensor:
    """Return the (2,) joint angles that the model says put the tip on target_pixel (2,)."""
    model.requires_grad_(False)  # the model is finished learning: freeze its knobs
    low, high = joint_limits[:, 0], joint_limits[:, 1]
    target = scale_pixels(target_pixel)

    # Try several random starting poses at once, because a single one can get stuck.
    angles = (low + (high - low) * torch.rand(N_STARTS, 2)).requires_grad_()
    optimizer = torch.optim.Adam([angles], lr=0.05)  # it adjusts the ANGLES, not the model

    for _ in range(STEPS):
        prediction = model(angles)
        loss = ((prediction - target) ** 2).sum()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        with torch.no_grad():
            angles.clamp_(low, high)  # stay inside what the joints can do

    with torch.no_grad():
        miss = (model(angles) - target).norm(dim=1)
    return angles.detach()[miss.argmin()]
