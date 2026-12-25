"""Checks forward_kinematics against known poses and the simulator."""

import numpy as np
import pytest

from self_model_arm.kinematics import forward_kinematics


@pytest.mark.parametrize(
    ("angles_deg", "expected"),
    [
        ((0, 0), (0.27, 0.0)),  # straight out to the right
        ((90, 0), (0.0, 0.27)),  # straight up
        ((0, 90), (0.15, 0.12)),  # elbow bent up
        ((90, -90), (0.12, 0.15)),  # up, then right
    ],
)
def test_poses_you_can_check_by_hand(angles_deg, expected):
    assert np.allclose(forward_kinematics(np.radians(angles_deg)), expected, atol=1e-9)


def test_matches_simulator_on_random_poses(sim):
    rng = np.random.default_rng(0)
    low, high = sim.joint_limits.T
    for _ in range(20):
        sim.move_to(rng.uniform(low, high))
        predicted = forward_kinematics(sim.joint_angles)
        assert np.allclose(predicted, sim.true_tip_position(), atol=1e-6)
