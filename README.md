# ContraGS++

ContraGS++ is our new and improved version of [ContraGS: Codebook-Condensed and Trainable Gaussian
Splatting for Fast, Memory-Efficient Reconstruction](https://arxiv.org/abs/2509.03775) (ICCV 2025).

ContraGS trains 3D Gaussian splats in compressed form. Gaussians share parameters through codebooks that
are learned during training, so the full model never has to fit in GPU memory. This repository contains:

- **ContraGS**, with one codebook for color and one for scale and rotation, as in our paper.
- **ContraGS+**, an improved version. Only color is shared, and training is changed in three ways.
- **3DGS-MCMC**, the uncompressed baseline, with the same data loading, renderer and evaluation.

ContraGS+ matches the quality of 3DGS-MCMC with a 5.2 times smaller model and a 2.9 times lower max device
allocation.

## Installation

You need Linux, an NVIDIA GPU, the CUDA toolkit and [uv](https://docs.astral.sh/uv/). We used Python 3.13,
PyTorch 2.15 and CUDA 13. gsplat compiles its CUDA code the first time it is used, which takes a few
minutes.

```bash
git clone https://github.com/sankeerth95/ContraGS.git
cd ContraGS
uv venv --python 3.13
source .venv/bin/activate
uv pip install --torch-backend cu132 -r requirements.txt
uv pip install --no-build-isolation git+https://github.com/rahul-goel/fused-ssim.git@a7c48d6dd7ac6dc39a7958c7c4452e0b10418f38
```

## Usage

```bash
bash scripts/download.sh                                          # 18 GB, to data/
python -m contrags.train --data data/garden --out runs/garden     # train and score one scene
bash scripts/run_all.sh contrags+                                 # all 13 scenes, to runs/contrags+/
```

The default method is ContraGS+ with 2 million Gaussians. For the other rows in the tables, use:

```bash
bash scripts/run_all.sh contrags+4m --cap 4000000
bash scripts/run_all.sh contrags --method contrags
bash scripts/run_all.sh mcmc --method mcmc
bash scripts/run_all.sh mcmc-changes --method mcmc --noise-sigma 3 --far 0.2 --average 2000
```

Each run writes its settings (`config.json`), training log (`log.jsonl`), model (`model.pt`) and scores
for every test photo (`results.json`). `python -m contrags.evaluate runs/garden` scores a saved model
again. Your own scenes work too, if they have undistorted COLMAP cameras in `sparse/0` and photos in
`images`. Run the tests with `python -m unittest discover -s tests`.

## Results

All scores are on test photos that were not used in training, with one run per scene and random
initialization. Max device allocation is the most GPU memory that PyTorch allocates during training.

**Mip-NeRF 360**, mean over bicycle, bonsai, counter, garden, kitchen, room and stump:

| Method | Gaussians | PSNR | SSIM | LPIPS | Model memory | Max device allocation |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 3DGS-MCMC | 2M | 29.41 | 0.881 | 0.176 | 472 MB | 2046 MB |
| 3DGS-MCMC with our training changes | 2M | 29.75 | 0.886 | 0.168 | 472 MB | 2060 MB |
| ContraGS | 2M | 28.94 | 0.871 | 0.192 | 129 MB | 797 MB |
| ContraGS+ | 2M | 29.55 | 0.882 | 0.175 | 91 MB | 708 MB |
| ContraGS+ | 4M | 29.71 | 0.888 | 0.161 | 182 MB | 1304 MB |

**Tanks and Temples**, mean over train and truck:

| Method | Gaussians | PSNR | SSIM | LPIPS | Model memory | Max device allocation |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 3DGS-MCMC | 2M | 24.14 | 0.866 | 0.149 | 472 MB | 2020 MB |
| 3DGS-MCMC with our training changes | 2M | 24.60 | 0.874 | 0.139 | 472 MB | 2033 MB |
| ContraGS | 2M | 23.53 | 0.852 | 0.170 | 129 MB | 743 MB |
| ContraGS+ | 2M | 24.43 | 0.871 | 0.145 | 91 MB | 623 MB |
| ContraGS+ | 4M | 24.75 | 0.879 | 0.127 | 182 MB | 1174 MB |

**Deep Blending**, mean over playroom and drjohnson:

| Method | Gaussians | PSNR | SSIM | LPIPS | Model memory | Max device allocation |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 3DGS-MCMC | 2M | 29.58 | 0.900 | 0.247 | 472 MB | 2042 MB |
| 3DGS-MCMC with our training changes | 2M | 29.63 | 0.903 | 0.239 | 472 MB | 2045 MB |
| ContraGS | 2M | 29.39 | 0.899 | 0.258 | 129 MB | 759 MB |
| ContraGS+ | 2M | 29.88 | 0.904 | 0.240 | 91 MB | 615 MB |

The 3DGS-MCMC models use 32-bit values. In 16 bits, like ContraGS, they would take about 248 MB. We
calculated this size but did not test the quality.

<details>
<summary>Scores for each scene (PSNR / SSIM / LPIPS)</summary>

| Scene | 3DGS-MCMC, 2M | ContraGS, 2M | ContraGS+, 2M | ContraGS+, 4M |
| --- | ---: | ---: | ---: | ---: |
| Bicycle | 25.51 / 0.775 / 0.218 | 25.09 / 0.746 / 0.256 | 25.32 / 0.770 / 0.226 | 25.51 / 0.788 / 0.188 |
| Bonsai | 32.59 / 0.949 / 0.189 | 32.09 / 0.944 / 0.200 | 32.85 / 0.950 / 0.186 | 33.03 / 0.950 / 0.178 |
| Counter | 29.34 / 0.918 / 0.183 | 28.80 / 0.911 / 0.195 | 29.31 / 0.918 / 0.182 | 29.42 / 0.921 / 0.174 |
| Garden | 27.26 / 0.860 / 0.122 | 26.53 / 0.849 / 0.139 | 27.40 / 0.862 / 0.124 | 27.65 / 0.873 / 0.105 |
| Kitchen | 31.93 / 0.933 / 0.124 | 31.56 / 0.926 / 0.137 | 32.28 / 0.934 / 0.123 | 32.47 / 0.937 / 0.115 |
| Room | 32.19 / 0.930 / 0.198 | 31.62 / 0.925 / 0.207 | 32.40 / 0.932 / 0.192 | 32.56 / 0.935 / 0.186 |
| Stump | 27.08 / 0.802 / 0.197 | 26.91 / 0.796 / 0.208 | 27.29 / 0.807 / 0.192 | 27.33 / 0.811 / 0.178 |
| Flowers | 21.92 / 0.629 / 0.312 | 21.75 / 0.611 / 0.338 | 21.78 / 0.619 / 0.318 | 21.83 / 0.635 / 0.289 |
| Treehill | 22.95 / 0.653 / 0.312 | 22.92 / 0.648 / 0.329 | 22.91 / 0.652 / 0.317 | 22.75 / 0.655 / 0.280 |
| Playroom | 30.32 / 0.910 / 0.238 | 30.07 / 0.911 / 0.247 | 30.58 / 0.914 / 0.228 | 30.42 / 0.913 / 0.221 |
| DrJohnson | 28.85 / 0.891 / 0.256 | 28.71 / 0.888 / 0.269 | 29.17 / 0.893 / 0.252 | – |
| Train | 22.34 / 0.838 / 0.178 | 21.43 / 0.817 / 0.206 | 22.69 / 0.847 / 0.168 | 23.21 / 0.857 / 0.152 |
| Truck | 25.95 / 0.894 / 0.120 | 25.63 / 0.888 / 0.133 | 26.18 / 0.896 / 0.121 | 26.28 / 0.901 / 0.103 |

</details>

**Test photos.** We sort the photos of a scene by file name and hold out every eighth one, starting with
the first. All scores use only these photos. [`contrags/scenes.json`](contrags/scenes.json) lists them.

**Resolution.** Training and evaluation use the same images: `images_4` for the outdoor Mip-NeRF 360 scenes
(bicycle, flowers, garden, stump, treehill), `images_2` for the indoor ones and `images` for playroom,
drjohnson, train and truck.

**Opacity penalty.** 0.001 for the Deep Blending scenes and 0.01 for the others, as the 3DGS-MCMC authors
recommend.

## A small example

[`examples/`](examples) applies the same idea to a small 2D problem that runs on a CPU. With the same memory,
a model that shares parameters and grows fits better than one that keeps separate parameters or starts at
full size, as long as memory is scarce.

![Shared growing units compared with other ways to fit a picture](examples/growing_units.png)

## Differences from our paper

This is a new implementation, not the code we used for our paper. Our paper used a different train/test
split, image resolution and clipping/post-processing mechanism, so its scores differ from the ones above.
Mean over the seven Mip-NeRF 360 scenes, with 2M Gaussians:

| Method | PSNR | SSIM | LPIPS | Model memory |
| --- | ---: | ---: | ---: | ---: |
| 3DGS-MCMC, reported in our paper | 30.71 | 0.908 | 0.161 | 473 MB |
| 3DGS-MCMC, this repository | 29.41 | 0.881 | 0.176 | 472 MB |
| ContraGS, reported in our paper | 30.06 | 0.899 | 0.175 | 130 MB |
| ContraGS, this repository | 28.94 | 0.871 | 0.192 | 129 MB |
| ContraGS+, this repository | 29.55 | 0.882 | 0.175 | 91 MB |

The [3DGS-MCMC authors' code](https://github.com/ubc-vision/3dgs-mcmc) gives the same scores as our baseline on
the same photos (29.39 dB). `--train-on-all` trains and scores on all photos.

**Changes to the method**

- Everything except positions and codebook indices is stored in 16 bits, also during training.
- Each Gaussian has its own brightness value that is added to its shared color.
- Crowded codebook rows are split by the position of their Gaussians. This replaces the random split and
  merge proposals of our paper, which are not part of this code.

**Further changes in ContraGS+**

- Each Gaussian has its own scale and rotation. In 16 bits they take 14 bytes, little more than a shared row
  and its index.
- The position noise is proportional to the size of a Gaussian, 20% of the initial points start far from the
  cameras, and the final model is the average over the last 2,000 steps. These three changes also improve
  3DGS-MCMC, as the first table shows.

**Correction to Table 1.** In our paper, the Tanks and Temples scores of ContraGS and most baselines are for
the train scene alone. Only the Reduced-GS score is the mean of train and truck. The mean of our ContraGS
scores over both scenes is 25.64 dB PSNR.

## Citation

```bibtex
@article{durvasula2025contrags,
  title={ContraGS: Codebook-Condensed and Trainable Gaussian Splatting for Fast, Memory-Efficient Reconstruction},
  author={Durvasula, Sankeerth and Muhunthan, Sharanshangar and Moustafa, Zain and Chen, Richard and Liang, Ruofan and Guan, Yushi and Ahuja, Nilesh and Jain, Nilesh and Panneer, Selvakumar and Vijaykumar, Nandita},
  journal={arXiv preprint arXiv:2509.03775},
  year={2025}
}
```

## Acknowledgments

This code uses [gsplat](https://github.com/nerfstudio-project/gsplat) for rasterization and
[fused-ssim](https://github.com/rahul-goel/fused-ssim) for the loss. The training procedure follows
[3DGS-MCMC](https://github.com/ubc-vision/3dgs-mcmc).
