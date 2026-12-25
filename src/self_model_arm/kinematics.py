"""Forward kinematics: exact tip position from joint angles, by geometry."""

import numpy as np
UPPER_ARM_LENGTH = 0.15  # metres
FOREARM_LENGTH = 0.12  # metres


def forward_kinematics(joint_angles: np.ndarray) -> np.ndarray:
    """Return the tip position (x, z) in metres for (shoulder, elbow) angles in radians.

    Angle 0 points right (+x), positive angles turn counterclockwise, and the elbow
    angle is measured relative to the upper arm.
    """
    shoulder, elbow = joint_angles

    elbow_x = UPPER_ARM_LENGTH * np.cos(shoulder)
    elbow_z = UPPER_ARM_LENGTH * np.sin(shoulder)
    
    forearm_angle = shoulder + elbow

    tip_x = elbow_x + FOREARM_LENGTH * np.cos(forearm_angle)
    tip_z = elbow_z + FOREARM_LENGTH * np.sin(forearm_angle)

    return np.array([tip_x, tip_z])