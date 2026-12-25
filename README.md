# Self-modeling robot arm

A simulated two-joint arm that moves randomly, watches itself through a camera, learns a
model of its own body, and uses that model to reach targets.

**Status:** the robot, camera, tip detector and data collection work. 

## Setup

Needs Python 3.10 or newer. No GPU.

```bash
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
python scripts/hello_arm.py        # saves outputs/hello_arm.png
pytest tests/test_robot.py         # 4 tests, all should pass
```

On a Linux machine with no display, run `export MUJOCO_GL=egl` first.

## Layout

| Path | What it does |
|---|---|
| `src/self_model_arm/arm.xml` | The robot and camera, in MuJoCo's format |
| `src/self_model_arm/sim.py` | Move the arm, take a picture |
| `src/self_model_arm/vision.py` | Find the red tip marker in a picture |
| `src/self_model_arm/kinematics.py` | Lesson 1, yours to write |
| `src/self_model_arm/babble.py` | Random movement and data recording |
| `scripts/collect_data.py` | Save a dataset to `data/babble.npz` |

