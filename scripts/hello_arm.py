"""Move through a few poses, detect the tip in each, and save the pictures."""

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from self_model_arm.sim import ArmSim
from self_model_arm.vision import find_tip_pixel

POSES_DEG = [(0, 0), (90, 0), (45, 60), (135, -90)]
OUTPUT = Path("outputs/hello_arm.png")


def annotate(image: np.ndarray, pixel: np.ndarray | None) -> Image.Image:
    """Draw a green circle around the detected tip."""
    picture = Image.fromarray(image)
    if pixel is not None:
        column, row = pixel
        ImageDraw.Draw(picture).ellipse(
            [column - 9, row - 9, column + 9, row + 9], outline=(0, 160, 0), width=2
        )
    return picture


def main() -> None:
    sim = ArmSim()
    frames = []
    for pose in POSES_DEG:
        sim.move_to(np.radians(pose))
        image = sim.capture()
        pixel = find_tip_pixel(image)
        x, z = sim.true_tip_position()
        print(f"shoulder={pose[0]:4d} deg  elbow={pose[1]:4d} deg  "
              f"tip pixel={np.round(pixel, 1)}  true tip=({x:+.3f}, {z:+.3f}) m")
        frames.append(annotate(image, pixel))
    sim.close()

    width, height = frames[0].size
    sheet = Image.new("RGB", (width * len(frames), height))
    for i, frame in enumerate(frames):
        sheet.paste(frame, (i * width, 0))
    OUTPUT.parent.mkdir(exist_ok=True)
    sheet.save(OUTPUT)
    print(f"Saved {OUTPUT}")


if __name__ == "__main__":
    main()
