"""Train one scene and score it on its test photos."""

import argparse
import json
import random
import time
from dataclasses import asdict
from pathlib import Path

import torch
from fused_ssim import fused_ssim

from .data import SCENES, load, photo
from .evaluate import evaluate
from .model import GROWTH_END, Model, Settings
from .render import render

AVERAGE_EVERY = 50
# Settings that differ between the methods, unless given on the command line.
DEFAULTS = {
    "contrags+": dict(noise_sigma=3.0, far=0.2, average=2000),
    "contrags": dict(noise_sigma=0.0, far=0.0, average=0),
    "mcmc": dict(noise_sigma=0.0, far=0.0, average=0),
}
# Codebook rows as a fraction of the final Gaussians.
SH_ROWS = {"contrags+": 0.119, "contrags": 0.35}
SR_ROWS = 0.5


class Average:
    """Mean of the parameters over the last steps, summed in host memory."""

    def __init__(self, model):
        self.model, self.count = model, 0

    def add(self):
        values = [t.read().float().cpu() for t in self.model.tables.values()]
        if self.count:
            for total, value in zip(self.sums, values, strict=True):
                total += value
        else:
            self.sums = [value.clone() for value in values]
        self.count += 1

    def apply(self):
        for table, total in zip(self.model.tables.values(), self.sums, strict=True):
            table.write(slice(table.size), (total / self.count).to(table.data.device))


def degree_at(step):
    """Spherical harmonics degree. One band is added every 1000 steps."""
    return min(step // 1000, 3)


def update(model, data, i, step):
    leaves = model.leaves()
    image, alpha, scales = render(model, leaves, data, i, degree_at(step))
    target = photo(data, i)
    error = (image - target).abs().mean()
    loss = 0.8 * error + 0.2 * (1 - fused_ssim(image, target, padding="same"))
    loss = loss + model.settings.opacity_reg * alpha.mean() + 0.01 * scales.mean()
    loss.backward()
    model.step(leaves, step)
    return loss.detach()


def train(settings, data, log):
    torch.manual_seed(settings.seed)
    sampler = random.Random(settings.seed)
    model = Model(settings, data.extent)
    average = Average(model)
    order = []
    start = time.perf_counter()
    for step in range(1, settings.steps + 1):
        order = order or sampler.sample(data.train, len(data.train))
        loss = update(model, data, order.pop(), step)
        # Rows keep their meaning only once growth is over.
        averaging = step >= GROWTH_END and settings.steps - step < settings.average
        if averaging and step % AVERAGE_EVERY == 0:
            average.add()
        if step % 500 == 0 or step == settings.steps:
            record = dict(
                step=step,
                loss=loss.item(),
                gaussians=model.xyz.size,
                sh_rows=model.sh.size,
                seconds=time.perf_counter() - start,
            )
            print(json.dumps(record), flush=True)
            print(json.dumps(record), file=log, flush=True)
    if average.count:
        average.apply()
    return model


def parse():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="Scene folder")
    parser.add_argument("--out", type=Path, required=True, help="New folder for the results")
    parser.add_argument("--images", help="Image folder inside the scene folder")
    parser.add_argument(
        "--train-on-all",
        action="store_true",
        help="Hold out no photos and score the training photos",
    )
    parser.add_argument("--method", choices=list(DEFAULTS), default="contrags+")
    parser.add_argument("--steps", type=int, default=30_000)
    parser.add_argument("--start", type=int, default=100_000, help="Initial Gaussians")
    parser.add_argument("--cap", type=int, default=2_000_000, help="Final Gaussians")
    parser.add_argument(
        "--sh-rows",
        type=int,
        help="Color rows (default: 11.9%% of --cap for contrags+, 35%% for contrags)",
    )
    parser.add_argument(
        "--sr-rows",
        type=int,
        help="Scale and rotation rows, contrags only (default: 50%% of --cap)",
    )
    parser.add_argument(
        "--noise-sigma",
        type=float,
        help="Initial position noise in Gaussian sizes. 0 uses the 3DGS-MCMC noise",
    )
    parser.add_argument("--far", type=float, help="Fraction of points that start far away")
    parser.add_argument("--average", type=int, help="Final steps to average the parameters over")
    parser.add_argument(
        "--opacity-reg",
        type=float,
        help="Opacity penalty (default: 0.001 for the Deep Blending scenes, otherwise 0.01)",
    )
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    for name, value in DEFAULTS[args.method].items():
        if getattr(args, name) is None:
            setattr(args, name, value)
    if args.opacity_reg is None:
        args.opacity_reg = SCENES.get(args.data.resolve().name, {}).get("opacity_reg", 0.01)
    if args.method == "mcmc" and args.sh_rows:
        parser.error("--sh-rows needs --method contrags or contrags+")
    if args.method != "contrags" and args.sr_rows:
        parser.error("--sr-rows needs --method contrags")
    if args.method in SH_ROWS and args.sh_rows is None:
        args.sh_rows = max(args.start, round(SH_ROWS[args.method] * args.cap))
    if args.method == "contrags" and args.sr_rows is None:
        args.sr_rows = max(args.start, round(SR_ROWS * args.cap))
    if not 20 <= args.start <= args.cap or args.steps < 1:
        parser.error("Use at least one step and 20 <= start <= cap")
    for name in ("sh_rows", "sr_rows")[: dict(mcmc=0, contrags=2).get(args.method, 1)]:
        if not args.start <= getattr(args, name) <= args.cap:
            parser.error("--sh-rows and --sr-rows must be between --start and --cap")
    if min(args.noise_sigma, args.average) < 0 or not 0 <= args.far < 1:
        parser.error("--noise-sigma and --average must not be negative and --far must be below 1")
    names = Settings.__dataclass_fields__
    settings = Settings(**{k: v for k, v in vars(args).items() if k in names and v is not None})
    return args, settings


def main():
    args, settings = parse()
    data = load(args.data, args.images, args.train_on_all)
    args.out.mkdir(parents=True)
    config = dict(
        settings=asdict(settings),
        data=str(args.data),
        images=args.images,
        train_on_all=args.train_on_all,
        degree=degree_at(settings.steps),
        resolution=list(data.images.shape[1:3]),
        gpu=torch.cuda.get_device_name(),
        torch=str(torch.__version__),
    )
    (args.out / "config.json").write_text(json.dumps(config, indent=2))
    with (args.out / "log.jsonl").open("w") as log:
        model = train(settings, data, log)
    peak = torch.cuda.max_memory_allocated()
    torch.save({k: v.cpu() for k, v in model.state().items()}, args.out / "model.pt")
    results = dict(**evaluate(model, data, config["degree"]), peak_training_bytes=peak)
    (args.out / "results.json").write_text(json.dumps(results, indent=2))
    print(json.dumps({k: v for k, v in results.items() if k != "photos"}))


if __name__ == "__main__":
    main()
