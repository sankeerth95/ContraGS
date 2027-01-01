"""Photos and undistorted COLMAP cameras. The COLMAP points are not used."""

import json
import struct
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import NamedTuple

import numpy as np
import torch
from PIL import Image

# Image folder, test photos and, where it differs, opacity penalty of every scene in the README.
SCENES = json.loads(Path(__file__).with_name("scenes.json").read_text())


class Scene(NamedTuple):
    names: list[str]
    images: torch.Tensor
    matrices: torch.Tensor
    intrinsics: torch.Tensor
    centers: torch.Tensor
    train: list[int]
    test: list[int]
    extent: float


def unpack(file, layout):
    spec = struct.Struct("<" + layout)
    return spec.unpack(file.read(spec.size))


def rotation(w, x, y, z):
    return np.eye(3) + 2 * np.array(
        [
            [-y * y - z * z, x * y - z * w, x * z + y * w],
            [x * y + z * w, -x * x - z * z, y * z - x * w],
            [x * z - y * w, y * z + x * w, -x * x - y * y],
        ]
    )


def cameras(folder):
    """Name, rotation, center and size-free intrinsics of each photo, sorted by name."""
    sparse = folder / "sparse/0"
    intrinsics = {}
    with (sparse / "cameras.bin").open("rb") as f:
        for _ in range(unpack(f, "Q")[0]):
            camera, model, w, h = unpack(f, "iiQQ")
            if model != 1:
                raise ValueError("Expected undistorted PINHOLE cameras")
            fx, fy, cx, cy = unpack(f, "4d")
            intrinsics[camera] = np.array([[fx / w, 0, cx / w], [0, fy / h, cy / h], [0, 0, 1]])
    views = []
    with (sparse / "images.bin").open("rb") as f:
        for _ in range(unpack(f, "Q")[0]):
            _, *pose, camera = unpack(f, "i7di")
            name = bytearray()
            while (byte := f.read(1)) != b"\0":
                if not byte:
                    raise EOFError("Invalid COLMAP image name")
                name.extend(byte)
            f.seek(24 * unpack(f, "Q")[0], 1)
            r = rotation(*pose[:4])
            views.append((name.decode(), r, -r.T @ pose[4:], intrinsics[camera]))
    return sorted(views, key=lambda view: view[0])


def split(names, scene, train_on_all=False):
    """Indices of the train and test photos. Other scenes hold out every eighth photo.

    With train_on_all nothing is held out and the scores cover the training photos.
    """
    if train_on_all:
        return list(range(len(names))), list(range(len(names)))
    held = set(SCENES[scene]["test"] if scene in SCENES else names[::8])
    if missing := held.difference(names):
        raise ValueError(f"Missing test photos in {scene}: {sorted(missing)[:3]}")
    train = [i for i, name in enumerate(names) if name not in held]
    return train, [i for i, name in enumerate(names) if name in held]


def read_rgb(path):
    with Image.open(path) as image:
        return np.asarray(image.convert("RGB"))


def load(folder, images=None, train_on_all=False):
    """Load a scene folder. `images` overrides the image folder inside it."""
    folder = Path(folder).resolve()
    names, rotations, centers, ks = zip(*cameras(folder), strict=True)
    train, test = split(names, folder.name, train_on_all)
    if images is None:
        images = SCENES[folder.name]["images"] if folder.name in SCENES else "images"
    with ThreadPoolExecutor(4) as pool:
        photos = np.stack(list(pool.map(lambda name: read_rgb(folder / images / name), names)))
    photos = torch.from_numpy(photos).pin_memory()
    _, h, w, _ = photos.shape

    rotations, centers = np.array(rotations), np.array(centers)
    positions = centers[train]
    extent = 1.1 * np.linalg.norm(positions - positions.mean(0), axis=1).max()
    matrices = np.tile(np.eye(4), (len(names), 1, 1))
    matrices[:, :3, :3] = rotations
    matrices[:, :3, 3] = -np.einsum("nij,nj->ni", rotations, centers)
    ks = np.array(ks) * np.array([w, h, 1])[None, :, None]
    matrices, ks, centers = (
        torch.tensor(x, dtype=torch.float32, device="cuda") for x in (matrices, ks, centers)
    )
    return Scene(list(names), photos, matrices, ks, centers, train, test, float(extent))


def photo(data, i):
    """Photo i on the GPU, as 1 x 3 x H x W in [0, 1]."""
    pixels = data.images[i].to("cuda", non_blocking=True)
    return pixels.permute(2, 0, 1).contiguous()[None].float().div_(255)
