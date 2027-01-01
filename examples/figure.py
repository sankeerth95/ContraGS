"""Repeat the study in examples/README.md and draw its figure. Needs matplotlib.

python -m examples.figure
"""

import json
from dataclasses import replace
from multiprocessing import Pool
from pathlib import Path
from statistics import mean, stdev

import torch

from .growing_units import METHODS, fit, make_target, psnr, units_for

HERE = Path(__file__).parent
MEMORY = (1184, 1776, 2368, 3552, 4736, 7104, 9472)
SHOWN = 4736  # Memory of the models in the top row.
GROWING, AT_ONCE = METHODS["shared, growing"], METHODS["shared, all at once"]
# The same problem with all units starting in one corner.
CORNER = {label: replace(method, spread=0.15) for label, method in METHODS.items()}
COLORS = {
    "separate, all at once": "#f2a600",
    "separate, growing": "#00b894",
    "shared, all at once": "#f47230",
    "shared, growing": "#257de0",
}
INK, GRAY, GRID = "#191919", "#666666", "#e4e4e4"


def run(job):
    label, method, memory, seed = job
    torch.set_num_threads(1)
    target = make_target(seed)
    model = fit(method, units_for(memory, method.shared), target, seed)
    picture = model.picture()
    error, brightness = (picture - target).norm(dim=-1), target.norm(dim=-1)
    covered = (error < 0.5 * brightness)[brightness > 0].double().mean().item()
    result = dict(label=label, memory=memory, seed=seed, psnr=psnr(picture, target))
    return dict(**result, covered=covered, units=model.xy.size)


def study():
    jobs = [(k, m, n, s) for n in MEMORY[::-1] for k, m in METHODS.items() for s in range(16)]
    jobs += [("corner, " + k, m, SHOWN, s) for k, m in CORNER.items() for s in range(16)]
    with Pool() as pool:
        return list(pool.imap_unordered(run, jobs, chunksize=1))


def summary(results, label, memory, key):
    values = [r[key] for r in results if r["label"] == label and r["memory"] == memory]
    return mean(values), stdev(values) / len(values) ** 0.5


def color(picture):
    """Three averages over the 32 channels, shown as red, green and blue."""
    bands = torch.stack([part.mean(-1) for part in picture.tensor_split(3, dim=-1)], -1)
    return bands.clamp(0, 1).numpy()


def pictures(seed=3, steps=(1, 500, 2000)):
    target = make_target(seed)
    tiles = [("Target", color(target), None)]
    for label in ("separate, growing", "shared, all at once"):
        method = METHODS[label]
        model = fit(method, units_for(SHOWN, method.shared), target, seed)
        title = (
            f"{label.capitalize()}\n{model.xy.size} units, {psnr(model.picture(), target):.0f} dB"
        )
        tiles.append((title, color(model.picture()), model.xy.read().clone()))

    def watch(step, model):
        if step in steps:
            when = "end" if step == steps[-1] else f"step {step}"
            score = psnr(model.picture(), target)
            title = f"Shared, growing, {when}\n{model.xy.size} units, {score:.0f} dB"
            tiles.append((title, color(model.picture()), model.xy.read().clone()))

    fit(GROWING, units_for(SHOWN, True), target, seed, watch=watch)
    return tiles


def draw(results, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {"font.size": 9, "text.color": INK, "axes.labelcolor": GRAY, "axes.edgecolor": GRID}
        | {"xtick.color": GRAY, "ytick.color": GRAY, "axes.spines.top": False}
        | {"axes.spines.right": False, "axes.titlelocation": "left", "axes.titlesize": 10}
    )
    figure = plt.figure(figsize=(10, 6.2), layout="constrained")
    top, bottom = figure.subfigures(2, 1, height_ratios=(1, 1.75))
    tiles = pictures()
    for axis, (title, picture, centers) in zip(top.subplots(1, len(tiles)), tiles, strict=True):
        axis.imshow(picture / tiles[0][1].max(), extent=(0, 48, 48, 0), vmin=0, vmax=1)
        if centers is not None:
            axis.scatter(*centers.T, s=2, color="white", linewidths=0, alpha=0.8)
        axis.set(xlim=(0, 48), ylim=(48, 0), xticks=[], yticks=[])
        axis.set_title(title, fontsize=8, loc="center")

    left, right = bottom.subplots(1, 2, width_ratios=(1.55, 1))
    for label, shade in COLORS.items():
        y, error = zip(*(summary(results, label, n, "psnr") for n in MEMORY), strict=True)
        left.errorbar(
            MEMORY, y, error, color=shade, lw=2, marker="o", ms=6, mec="white", label=label
        )
    left.set_xscale("log", base=2)
    left.axvline(10_100, color=GRAY, lw=1.5, dashes=(6, 4))
    left.text(9900, 17.5, "size of the\npicture itself", color=GRAY, ha="right", fontsize=8)
    ticks = (1000, 2000, 4000, 8000)
    left.set_xticks(ticks, [f"{tick:,}" for tick in ticks])
    left.minorticks_off()
    left.grid(color=GRID, lw=0.8)
    left.set_axisbelow(True)
    left.set(xlabel="Memory (numbers stored)", ylabel="PSNR (dB)")
    left.set_title("Equal memory: sharing and growing wins while memory is scarce")
    handles, labels = left.get_legend_handles_labels()
    left.legend(handles[::-1], labels[::-1], frameon=False, labelcolor=INK, loc="upper left")

    for i, label in enumerate(reversed(COLORS)):
        value, error = summary(results, "corner, " + label, SHOWN, "covered")
        value, error = 100 * value, 100 * error
        right.barh(i, value, 0.3, xerr=error, color=COLORS[label], ecolor=GRAY)
        right.text(value + error + 2, i, f"{value:.0f}%", va="center")
    right.set_yticks(range(len(COLORS)), reversed(COLORS), color=INK)
    right.invert_yaxis()
    right.set(xlim=(0, 100), xlabel="Object area found (%)")
    right.tick_params(axis="y", length=0)
    right.set_title("Growing escapes a bad start in one corner")
    figure.savefig(path, dpi=160)


if __name__ == "__main__":
    data = study()
    (HERE / "results.json").write_text(json.dumps(data))
    for name in METHODS:
        cells = (summary(data, name, n, "psnr") for n in MEMORY)
        print(f"{name:24}", *(f"{value:.1f}±{error:.1f}" for value, error in cells))
    for name in CORNER:
        cells = (summary(data, "corner, " + name, SHOWN, key) for key in ("psnr", "covered"))
        print(f"corner, {name:24}", *(f"{value:.2f}±{error:.2f}" for value, error in cells))
    draw(data, HERE / "growing_units.png")
