"""Score a trained model on the test photos."""

import argparse
import json
from pathlib import Path

import lpips
import torch
from fused_ssim import fused_ssim

from .data import load, photo
from .model import Model, Settings
from .render import render


def load_model(folder):
    folder = Path(folder)
    config = json.loads((folder / "config.json").read_text())
    model = Model(Settings(**config["settings"]))
    model.load_state(torch.load(folder / "model.pt", weights_only=True, map_location="cpu"))
    return model, config


@torch.no_grad()
def evaluate(model, data, degree=3):
    """Mean PSNR, SSIM and VGG LPIPS, and the scores of each photo.

    LPIPS sees 8-bit images in [0, 1], as in the 3D Gaussian splatting evaluation script.
    """
    vgg = lpips.LPIPS(net="vgg", verbose=False).cuda().eval()
    leaves = model.leaves()
    photos = {}
    for i in data.test:
        target = photo(data, i)
        image = render(model, leaves, data, i, degree)[0].clamp(0, 1)
        photos[data.names[i]] = dict(
            psnr=-10 * (image - target).square().mean().log10().item(),
            ssim=fused_ssim(image, target, padding="same").item(),
            lpips=vgg(image.mul(255).round().div(255), target, normalize=False).item(),
        )
    mean = {k: sum(p[k] for p in photos.values()) / len(photos) for k in ("psnr", "ssim", "lpips")}
    return dict(**mean, model_bytes=model.bytes(), gaussians=model.xyz.size, photos=photos)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, help="Output folder of a training run")
    parser.add_argument("--data", help="Scene folder, if it moved since training")
    args = parser.parse_args()
    trained, config = load_model(args.run)
    scene = load(args.data or config["data"], config["images"], config.get("train_on_all", False))
    print(json.dumps(evaluate(trained, scene, config["degree"]), indent=2))
