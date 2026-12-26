# SmoothAlpha

**SmoothAlpha: A Unified Physics-Conditioned Latent-Predictive Framework for Low-Visibility Image Restoration**

Tianchi Xu, Yuanpeng He, Yuanzheng Huang, Yuanjia Wei, Wenpin Jiao, and Zhi Jin

One restoration model handles underwater, fog, and smoke images without a test-time medium label. A smooth effective extinction field provides spatial FiLM conditioning and Beer–Lambert composition. Clean-scene EMA prediction and normalized conflict projection operate during training.

![SmoothAlpha architecture](figures/architecture.png)

[Architecture PDF](figures/architecture.pdf) · [Editable SVG](figures/architecture.svg)

## Installation

Use Python 3.11. The restoration implementation uses PyTorch 2.5.1 and torchvision 0.20.1. Select the matching CUDA wheels using the [official PyTorch instructions](https://pytorch.org/get-started/previous-versions/) when training on an NVIDIA GPU.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python scripts/check_installation.py
```

The installation check runs on CPU without pretrained weights or benchmark downloads. It checks the model, fixed partitions, sampling budget, and metric definitions. LPIPS and the depth extractor download their pretrained feature weights on first use.

## Model and geometry files

Use the project's [Releases page](https://github.com/TianchiXu1/SmoothAlpha/releases) for model and geometry attachments. The source tree and these large assets are distributed separately.

| File | Contents and use |
| --- | --- |
| [`smooth_alpha_joint_seed42.pth`](https://github.com/TianchiXu1/SmoothAlpha/releases/download/v1.0.0/smooth_alpha_joint_seed42.pth) | Seed 42 · Tables II and V |
| [`smooth_alpha_joint_seed43.pth`](https://github.com/TianchiXu1/SmoothAlpha/releases/download/v1.0.0/smooth_alpha_joint_seed43.pth) | Seed 43 · Table II |
| [`smooth_alpha_joint_seed44.pth`](https://github.com/TianchiXu1/SmoothAlpha/releases/download/v1.0.0/smooth_alpha_joint_seed44.pth) | Seed 44 · Table II |
| `SmoothAlpha_Water_Test_Pairs.zip` | All 89 underwater test pairs, including degraded RGB and clean references. |
| `SmoothAlpha_Fog_Test_Pairs.zip` | All 128 fog test pairs, including degraded RGB and clean references. |
| `SmoothAlpha_Smoke_Test_Pairs.zip` | All 50 smoke test pairs, including degraded RGB and clean references. |
| `SmoothAlpha_Test_Depth_Cache.zip` | Benchmark depth maps for all 267 test pairs, split lists and per-domain metadata. |

The reported replay uses the supplied depth cache. Its metadata were reconstructed. The smoke cache closely matches depth estimated from the clean references, so these scores do not establish degraded-input-only performance. To evaluate with depth from degraded RGB alone, use the [depth extractor](#input-depth-preparation) in a separate directory without cached depth maps.

## Download and run the published test set

After installation, run the following commands from the repository root to evaluate all three checkpoints.

```bash
mkdir -p release_assets pretrained SmoothAlpha_Test_Benchmark
release=https://github.com/TianchiXu1/SmoothAlpha/releases/download/v1.0.0
for domain in Water Fog Smoke; do
  curl -fL "$release/SmoothAlpha_${domain}_Test_Pairs.zip" \
    -o "release_assets/SmoothAlpha_${domain}_Test_Pairs.zip"
  unzip -q "release_assets/SmoothAlpha_${domain}_Test_Pairs.zip"
done
curl -fL "$release/SmoothAlpha_Test_Depth_Cache.zip" \
  -o release_assets/SmoothAlpha_Test_Depth_Cache.zip
unzip -q release_assets/SmoothAlpha_Test_Depth_Cache.zip -d SmoothAlpha_Test_Benchmark
for seed in 42 43 44; do
  file="smooth_alpha_joint_seed${seed}.pth"
  curl -fL "$release/$file" -o "pretrained/$file" || exit 1
  python test.py --checkpoint "pretrained/$file" \
    --data_root ./SmoothAlpha_Test_Benchmark \
    --output "results/seed${seed}" --device cpu --save_images || exit 1
done
```

Use `--device cuda:0` for a CUDA GPU. Each checkpoint is evaluated on 89 water, 128 fog and 50 smoke test pairs. The commands write separate reports for seeds 42, 43 and 44. Training and validation pairs are obtained separately.

To aggregate the three reports, run this command in the same directory.

```bash
python - <<'PYTHON'
import json
from pathlib import Path
from statistics import mean, stdev

reports = [json.loads(Path(f"results/seed{s}/metrics.json").read_text()) for s in (42, 43, 44)]
for domain, count in (("water", 89), ("fog", 128), ("smoke", 50)):
    scores = [r["domains"][domain] for r in reports]
    assert all(s["n"] == count for s in scores)
    for metric in ("psnr", "ssim", "lpips", "uiqm", "uciqe", "sift_keypoints"):
        values = [s[metric]["mean"] for s in scores]
        print(f"{domain} {metric}: {mean(values):.6f} ± {stdev(values):.6f}")
print(f"Macro PSNR: {mean(r['macro_psnr'] for r in reports):.2f} dB")
PYTHON
```

## Inference

Place a trained restoration checkpoint at `pretrained/smooth_alpha_joint_seed42.pth`, then restore RGB images without clean references:

```bash
python infer.py --checkpoint pretrained/smooth_alpha_joint_seed42.pth \
  --input_dir images --output_dir results/restored --device cuda:0
```

The command extracts frozen Depth-Anything-v2-Small geometry from each degraded input and writes restored RGB PNGs at the paper's 256 × 256 resolution. Its first run downloads the depth estimator. Use `--device cpu` when CUDA is unavailable. The output directory must be empty, and input filenames must have distinct stems.

To reuse matching degraded-input depth maps, add `--depth_dir depth_cache`, with one finite 2D `filename.npy` per input image. Each map is normalized per image before resizing. Add `--save_fields` to also write `fields/filename.npz` containing the raw `alpha`, `T`, and `veil` arrays in height × width × RGB order. These fields use the normalized geometry scale described in the paper.

## Data

Use this layout for each medium. The filenames in `data/splits/` define the exact paper partitions; the loader reads those lists directly.

```text
SmoothAlpha_Test_Benchmark/
├── water/
│   ├── raw/
│   ├── reference/
│   ├── depth/
│   └── depth_metadata.json
├── fog/
│   ├── raw/
│   ├── reference/
│   ├── depth/
│   └── depth_metadata.json
└── smoke/
    ├── raw/
    ├── reference/
    ├── depth/
    └── depth_metadata.json
```

For example, `water/raw/0363.png` pairs with `water/reference/0363.png` and `water/depth/0363.npy`. RGB inputs are resized to 256 × 256 with PIL bilinear interpolation. Each finite 2D depth array is normalized per image to [0, 1], then bilinearly resampled to 256 × 256. Missing depth files stop execution.

| Medium | Dataset | Train | Validation | Test | Split file |
| --- | --- | ---: | ---: | ---: | --- |
| Water | UIEB | 712 | 89 | 89 | `uieb_split.json` |
| Fog | Multi-view fog from DTU | 467 | 64 | 128 | `dtu_fog_split.json` |
| Smoke | Mitsuba bunny and dragon | 200 | 50 | 50 | `mitsuba_smoke_split.json` |

Obtain the original UIEB images from the [UIEB project](https://li-chongyi.github.io/proj_benchmark.html). `data/splits/uieb_source_filenames.json` maps the released numeric filenames to the source image names. The fog pairs are the paper's synthesized DTU benchmark, and the smoke pairs are the paper's Mitsuba renders; the original [DTU data](https://roboimagedata.compute.dtu.dk/) and [Mitsuba renderer](https://www.mitsuba-renderer.org/) alone do not contain these paired benchmark images.

The three test-pair archives above provide the exact published test filenames for all domains. Training and validation pairs are separate dataset assets. A checkpoint produced by `train.py` can also be evaluated with the command below.

## Input-depth preparation

For a new input-only run, extract depth from the degraded `raw/` RGB images for both training and evaluation. The frozen [Depth-Anything-v2-Small](https://huggingface.co/depth-anything/Depth-Anything-V2-Small-hf) estimator produces the cue; clean references supervise image restoration and the training-only EMA target.

```bash
python scripts/extract_depth_anything_v2.py \
  --data_root ./SmoothAlpha_Test_Benchmark --device cuda:0
```

For a test-only archive, add `--splits test`. The extractor writes one normalized `.npy` per image and `depth_metadata.json`. A complete matching cache can be reused. The loader requires its extraction record and never substitutes constant depth for a missing array.

## Training

```bash
python train.py --config configs/smooth_alpha_joint.yaml \
  --data_root ./SmoothAlpha_Test_Benchmark \
  --output runs/smooth_alpha_joint_seed42 --device cuda:0
```

The configuration implements 50 epochs, 2,136 draws per epoch, exactly 712 draws per medium per epoch, batch size 8, and AdamW with learning rate 2e-4, weight decay 1e-4, and cosine decay to 1e-6. This gives 35,600 draws per medium and 106,800 overall. Medium gradients are separated within each mixed batch, normalized by their EMA magnitude, projected when conflicting, and combined before one optimizer update. The sampler and projection order use the configured seed.

The objective uses L1 reconstruction (1.2), MS-SSIM (0.7), stopped-gradient observation consistency (0.1), low-resolution extinction TV (0.01), and extinction amplitude, veiling TV, and output TV (0.001 each). Latent prediction has weight 0 for epochs 1–5 and 0.1 thereafter. LPIPS has weight 0 before epoch 20 and ramps from 0.1 to 0.5 over epochs 20–24. The EMA momentum follows a cosine schedule from 0.996 to 1.0.

Selection uses the mean of the three validation PSNRs every five epochs. The selected inference checkpoint is written as `runs/smooth_alpha_joint_seed42/smooth_alpha_joint_seed42.pth`. The predictor and EMA target are excluded from the distributed checkpoint. To run seeds 43 and 44, pass `--seed 43` or `--seed 44` and use a separate output directory.

## Evaluation

To evaluate the single checkpoint used for the full-model row in Table V, run the following command.

```bash
python test.py --checkpoint pretrained/smooth_alpha_joint_seed42.pth \
  --data_root ./SmoothAlpha_Test_Benchmark \
  --output results/seed42 --device cuda:0 --save_images
```

Evaluation strictly loads the restoration parameters and scores every listed test pair. It writes per-image CSVs, aggregate metrics, and optionally restored PNGs. PSNR and channel-averaged SSIM use floating-point RGB in [0, 1]; LPIPS uses AlexNet features on RGB scaled to [-1, 1]. UIQM and UCIQE use the quantized restored RGB. `sift_keypoints` reports detected keypoints, as used for the paper's structural contrast indicator; `sift_matches` separately reports reference matches using a 0.75 nearest-neighbor ratio test. A metric's `image_std` measures variation across images, not across training seeds. The three-domain PSNR is an unweighted mean of the three domain means.

## Results reported in the paper

[Table II](https://tianchixu1.github.io/papers/SmoothAlpha.pdf#page=7) reports the mean and sample standard deviation across seeds 42, 43 and 44. Within each seed, the three-domain mean gives the domains equal weight.

| Domain | PSNR (dB) | SSIM | LPIPS | UIQM | UCIQE | SIFT keypoints |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Underwater (UIEB) | 23.45 ± 0.14 | 0.907 ± 0.002 | 0.100 ± 0.001 | 4.474 ± 0.003 | 0.381 ± 0.001 | 743.3 ± 4.0 |
| Fog (Multiview) | 27.98 ± 0.78 | 0.927 ± 0.009 | 0.052 ± 0.003 | 4.373 ± 0.010 | 0.332 ± 0.002 | 194.0 ± 3.9 |
| Smoke (Mitsuba) | 47.41 ± 0.56 | 0.9970 ± 0.0002 | 0.0052 ± 0.0003 | — | — | 6.9 ± 0.5 |

The three-seed macro PSNR is **32.95 dB**. [Table V](https://tianchixu1.github.io/papers/SmoothAlpha.pdf#page=10) uses **seed 42** for the full-model row, with PSNRs of 23.46, 28.31 and 47.39 dB, macro PSNR of 33.05 dB and mean LPIPS of 0.052.

### CPU replay with the supplied cache

The three-checkpoint replay on 267 pairs per seed matched the printed PSNR, SSIM, LPIPS and UCIQE values. All five Table V full-model scores matched at the displayed precision. Four Table II entries differed on this CPU run (Python 3.11, PyTorch 2.5.1, OpenCV 4.10.0.84).

| Domain | Metric | CPU replay | Table II |
| --- | --- | ---: | ---: |
| Underwater | UIQM | 4.476 ± 0.004 | 4.474 ± 0.003 |
| Underwater | SIFT keypoints | 743.2 ± 4.0 | 743.3 ± 4.0 |
| Fog | UIQM | 4.375 ± 0.006 | 4.373 ± 0.010 |
| Smoke | SIFT keypoints | 6.9 ± 0.4 | 6.9 ± 0.5 |

The deployed restoration network contains 7,905,624 parameters (excluding the frozen 24,785,089-parameter Depth-Anything-v2 ViT-S estimator).

## Repository

```text
configs/     Joint training configuration
models/      Restoration model, losses, and training-only latent prediction
data/        Paired loader, exact exposure sampler, and fixed split lists
scripts/     Input-depth extraction and installation checks
figures/     Architecture figure
train.py     Joint training
test.py      Paired evaluation
infer.py     RGB directory restoration without clean references
metrics.py   Paired, underwater, and structural metrics
```

## Citation

Please cite the paper title and authors above when using SmoothAlpha. Citation metadata is provided in [CITATION.cff](CITATION.cff). Original source code uses the [MIT license](LICENSE); third-party datasets and pretrained feature models retain their original licenses. See [CONTRIBUTING.md](CONTRIBUTING.md) for development and issue-reporting guidance.
