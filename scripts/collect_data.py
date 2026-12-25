"""Run motor babbling and save the dataset."""

import argparse
import time
from pathlib import Path

from self_model_arm.babble import babble
from self_model_arm.sim import ArmSim


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", type=Path, default=Path("data/babble.npz"))
    args = parser.parse_args()

    sim = ArmSim()
    start = time.perf_counter()
    data = babble(sim, args.samples, args.seed)
    elapsed = time.perf_counter() - start
    sim.close()
    data.save(args.output)
    print(f"Kept {len(data.commands)}/{args.samples} samples in {elapsed:.1f} s -> {args.output}")


if __name__ == "__main__":
    main()
