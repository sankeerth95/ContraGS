"""Print a table of finished runs, with their mean."""

import json
import sys
from pathlib import Path

rows = []
for folder in map(Path, sys.argv[1:]):
    r = json.loads((folder / "results.json").read_text())
    memory = r["model_bytes"] / 1e6, r["peak_training_bytes"] / 1e6
    rows.append((folder.name, r["psnr"], r["ssim"], r["lpips"], *memory))
if not rows:
    sys.exit("Usage: python scripts/table.py RUN...")
rows.append(("Mean", *(sum(column) / len(rows) for column in list(zip(*rows, strict=True))[1:])))
print("| Scene | PSNR | SSIM | LPIPS | Model memory (MB) | Max device allocation (MB) |")
print("| --- | ---: | ---: | ---: | ---: | ---: |")
for name, psnr, ssim, distance, model, peak in rows:
    print(f"| {name} | {psnr:.2f} | {ssim:.3f} | {distance:.3f} | {model:.0f} | {peak:.0f} |")
