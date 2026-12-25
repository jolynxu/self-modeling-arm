"""Checks that the simulated robot, camera and tip detector work."""

import numpy as np

from self_model_arm.babble import babble
from self_model_arm.vision import find_tip_pixel


def test_arm_settles_near_command(sim):
    command = np.array([0.6, -0.9])
    sim.move_to(command)
    assert np.allclose(sim.joint_angles, command, atol=np.radians(3))


def test_tip_at_right_edge_when_arm_points_right(sim):
    sim.move_to(np.zeros(2))
    column, row = find_tip_pixel(sim.capture())
    assert column > 180  # right side of the 240-pixel-wide image
    assert abs(row - 120) < 10  # vertically centred


def test_tip_missing_returns_none():
    assert find_tip_pixel(np.full((50, 50, 3), 200, dtype=np.uint8)) is None


def test_babble_is_repeatable(sim):
    first = babble(sim, n_samples=5, seed=1)
    second = babble(sim, n_samples=5, seed=1)
    assert np.allclose(first.commands, second.commands)
    assert np.allclose(first.tip_pixels, second.tip_pixels, atol=0.5)
