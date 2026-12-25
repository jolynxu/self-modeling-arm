"""Reach 100 new targets three ways and compare the errors in centimetres."""

from pathlib import Path

import numpy as np
import torch

from self_model_arm.model import TipModel
from self_model_arm.reach import find_angles
from self_model_arm.sim import ArmSim
from self_model_arm.vision import find_tip_pixel

N_TARGETS = 100
N_TRAIN = 800  # the baseline may only use the same poses the model trained on


def make_targets(sim: ArmSim, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Reachable targets from new random poses: pixels to aim at, true metres for scoring."""
    rng = np.random.default_rng(seed)
    low, high = sim.joint_limits.T
    pixels, positions = [], []
    while len(pixels) < N_TARGETS:
        sim.move_to(rng.uniform(low, high))
        pixel = find_tip_pixel(sim.capture())
        if pixel is not None:
            pixels.append(pixel)
            positions.append(sim.true_tip_position())
    return np.array(pixels), np.array(positions)


def report(name: str, sim: ArmSim, commands: np.ndarray, positions: np.ndarray) -> None:
    """Drive the arm to each command and print how far the real tip is from the target."""
    errors = []
    for command, position in zip(commands, positions, strict=True):
        sim.move_to(command)
        errors.append(np.linalg.norm(sim.true_tip_position() - position) * 100)
    success = np.mean(np.array(errors) < 1.0) * 100
    print(f"{name:18s} median error {np.median(errors):6.2f} cm   within 1 cm: {success:3.0f}%")


def main() -> None:
    torch.manual_seed(0)
    sim = ArmSim()
    target_pixels, target_positions = make_targets(sim, seed=99)

    # Baseline 1: move to a random pose.
    low, high = sim.joint_limits.T
    random_commands = np.random.default_rng(1).uniform(low, high, (N_TARGETS, 2))
    report("random", sim, random_commands, target_positions)

    # Baseline 2: repeat the remembered pose whose tip was closest to the target.
    data = np.load("data/babble.npz")
    seen_commands, seen_pixels = data["commands"][:N_TRAIN], data["tip_pixels"][:N_TRAIN]
    distances = np.linalg.norm(target_pixels[:, None] - seen_pixels[None], axis=2)
    report("nearest neighbour", sim, seen_commands[distances.argmin(axis=1)], target_positions)

    # Ours: search with the self-model.
    model = TipModel()
    model.load_state_dict(torch.load(Path("outputs/tip_model.pt")))
    limits = torch.tensor(sim.joint_limits, dtype=torch.float32)
    targets = torch.tensor(target_pixels, dtype=torch.float32)
    found = np.array([find_angles(model, target, limits).numpy() for target in targets])
    report("self-model", sim, found, target_positions)
    sim.close()


if __name__ == "__main__":
    main()
