"""Thin wrapper around MuJoCo so the rest of the project never touches simulator details."""

from pathlib import Path

import mujoco
import numpy as np

MODEL_PATH = Path(__file__).with_name("arm.xml")


class ArmSim:
    """The robot: command joint angles, let physics settle, take a picture."""

    def __init__(self, image_size: int = 240) -> None:
        self._model = mujoco.MjModel.from_xml_path(str(MODEL_PATH))
        self._data = mujoco.MjData(self._model)
        self._renderer = mujoco.Renderer(self._model, height=image_size, width=image_size)
        mujoco.mj_forward(self._model, self._data)

    @property
    def joint_limits(self) -> np.ndarray:
        """Array of shape (n_joints, 2) holding (low, high) in radians."""
        return self._model.jnt_range.copy()

    @property
    def joint_angles(self) -> np.ndarray:
        """Measured angles. Gravity makes these differ slightly from the commanded ones."""
        return self._data.qpos.copy()

    def move_to(self, target: np.ndarray, seconds: float = 1.5) -> None:
        """Command the servos and simulate long enough for the arm to settle."""
        self._data.ctrl[:] = target
        for _ in range(round(seconds / self._model.opt.timestep)):
            mujoco.mj_step(self._model, self._data)
        mujoco.mj_forward(self._model, self._data)

    def capture(self) -> np.ndarray:
        """RGB image of shape (height, width, 3), dtype uint8."""
        self._renderer.update_scene(self._data, camera="side")
        return self._renderer.render()

    def true_tip_position(self) -> np.ndarray:
        """Ground-truth (x, z) of the tip in metres.

        For tests and scoring only. Training on this would be cheating: a real robot
        with a camera does not get to read its own tip position.
        """
        return self._data.site("tip").xpos[[0, 2]].copy()

    def close(self) -> None:
        self._renderer.close()
