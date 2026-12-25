# Self-modeling robot arm

A simulated two-joint robot arm that learns where its own hand is by moving randomly and watching
itself through a camera. It then uses what it learned to reach targets. It is never told its link
lengths or given any equations of motion.

![The arm in four poses, with the detected tip circled](docs/arm.png)

## How it works

1. **Babble.** The arm moves to 1,000 random poses. For each one it records the commanded joint
   angles and the pixel where the camera sees the red marker on its tip.
2. **Learn.** A small neural network learns to predict the tip's pixel from the joint angles.
3. **Reach.** To hit a target, the network is frozen and gradient descent runs on the *joint angles*
   until the predicted tip lands on the target. The arm then moves to those angles.

## Results

Each method tried to reach the same 100 targets, none of which were in the training data. Error is
the real distance between the tip and the target after the arm has moved.

| Method | Median error | Within 1 cm |
|---|---|---|
| Random pose | 28.33 cm | 0% |
| Nearest neighbour | 0.71 cm | 73% |
| **Self-model** | **0.08 cm** | **100%** |

Nearest neighbour moves to the remembered pose whose tip was closest to the target. It uses the same
800 poses the network was trained on, so the two are directly comparable.

On 200 held-out poses, the network predicts the tip to within 0.18 pixels on average, which is about
0.06 cm on the arm.

## Run it

Needs Python 3.11 or newer. No GPU required.

```bash
git clone https://github.com/jolynxu/self-modeling-arm.git
cd self-modeling-arm
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"

python scripts/collect_data.py        # babble: saves data/babble.npz
python scripts/train_tip_model.py     # learn: saves outputs/tip_model.pt
python scripts/evaluate_reaching.py   # reach: prints the results table
pytest                                # run the tests
```

On Linux without a display, run `export MUJOCO_GL=egl` first.

## Code layout

| Path | Purpose |
|---|---|
| `src/self_model_arm/arm.xml` | Robot and camera description for MuJoCo |
| `src/self_model_arm/sim.py` | Moves the arm and takes pictures |
| `src/self_model_arm/vision.py` | Finds the tip marker in an image |
| `src/self_model_arm/babble.py` | Collects random poses and observations |
| `src/self_model_arm/model.py` | The neural network |
| `src/self_model_arm/reach.py` | Searches for joint angles that reach a target |
| `src/self_model_arm/kinematics.py` | Exact tip position by geometry, checked against the simulator |

## Limitations

- Simulation only, with a planar arm and a clean background.
- The model predicts the tip, not the whole body, and relies on a coloured marker to see it.

## Related work

Inspired by self-modeling research from Columbia's Creative Machines Lab:

- [Teaching Robots to Build Simulations of Themselves](https://arxiv.org/abs/2311.12151) (Hu, Lin, Lipson)
- [Full-Body Visual Self-Modeling of Robot Morphologies](https://arxiv.org/abs/2111.06389)
  (Chen, Kwiatkowski, Vondrick, Lipson)
