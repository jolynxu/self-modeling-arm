"""Motor babbling: try random poses and record what the camera sees."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from self_model_arm.sim import ArmSim
from self_model_arm.vision import find_tip_pixel


@dataclass(frozen=True)
class BabbleData:
    commands: np.ndarray  # (n, n_joints) commanded angles, radians
    tip_pixels: np.ndarray  # (n, 2) observed (column, row)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, commands=self.commands, tip_pixels=self.tip_pixels)


def babble(sim: ArmSim, n_samples: int, seed: int) -> BabbleData:
    """Collect n_samples random poses. Samples where the marker is hidden are dropped."""
    rng = np.random.default_rng(seed)
    low, high = sim.joint_limits.T
    commands, tip_pixels = [], []
    for _ in range(n_samples):
        command = rng.uniform(low, high)
        sim.move_to(command)
        pixel = find_tip_pixel(sim.capture())
        if pixel is not None:
            commands.append(command)
            tip_pixels.append(pixel)
    return BabbleData(np.array(commands), np.array(tip_pixels))
