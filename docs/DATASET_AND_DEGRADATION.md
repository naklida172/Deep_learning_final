# Dataset & Degradation Guide

This page covers how we load **Flickr2K** (using your Google Drive copy in `base/` first), why we sped up patch slicing, and how we make realistic low-quality inputs for training.

See [ARCHITECTURE.md](./ARCHITECTURE.md) for how this connects to training and [STORAGE_AND_COLAB_GUIDE.md](./STORAGE_AND_COLAB_GUIDE.md) for storage rules.

## Loading Flickr2K (Drive Copy First, Hugging Face Fallback)

The ETH Zurich server for `DIV2K` was slow, so we use **Flickr2K** (**2,650 high-res 2K photos**). On reruns, Section **3.1** checks sources in this order:

1. **Already unpacked:** if `/content/data/Flickr2K` already has at least `2,650` HR images, it skips loading.
2. **Your Google Drive zip (`base/Flickr2K.zip`):** copies `MyDrive/photo_enhancement_diploma/base/Flickr2K.zip` straight to `/content/data/Flickr2K.zip`, unpacks locally, checks the count, and deletes **only the temporary local zip copy**. Your Drive file in `base/` is never changed or deleted.
3. **Direct download fallback:** if `base/Flickr2K.zip` is missing, it downloads from Hugging Face (`yangtao9009/Flickr2K`), with SNU kept as a backup link.

| Source | Location / URL | Min Photos | Archive Size |
|---|---|---:|---:|
| Drive (primary) | `MyDrive/photo_enhancement_diploma/base/Flickr2K.zip` | 2,650 | ~10 GB |
| Hugging Face (fallback) | `https://huggingface.co/datasets/yangtao9009/Flickr2K/resolve/main/Flickr2K.zip` | 2,650 | ~10 GB |
| SNU (backup) | `https://cv.snu.ac.kr/research/EDSR/Flickr2K.tar` | 2,650 | ~10 GB |

## Train / Validation Split

- Fixed seed (`cfg.seed = 42`) shuffles all `2,650` images before splitting so validation photos never leak into training:
  - **Validation:** `100` photos (`val_hr_paths`)
  - **Training:** `2,550` photos (`train_hr_paths`; or fewer if you set `cfg.max_train_images`)
- `collect_hr_images()` searches subfolders recursively for `.png`/`.jpg`/`.jpeg` while ignoring macOS junk (`__macosx`) and LR folders (`lr`, `bicubic`, `unknown`, `mild`, `difficult`).

## Fast Lossless Patch Slicing

During our first Colab run, slicing `15` zlib-compressed patches per photo on a single CPU thread was the slowest setup step. To speed it up noticeably without losing quality, Section **3.2** now uses:

- **`max_patches_per_image = 8`:** gives **`20,400` patches** across all `2,550` training scenes — roughly half the slicing time and half the epoch time on T4 while keeping every scene in training.
- **Lossless uncompressed PNG (`cv2.IMWRITE_PNG_COMPRESSION = 0`):** skips zlib CPU work when saving patches and when PyTorch reads them back.
- **`ThreadPoolExecutor` with 2 workers:** matches Colab's 2 CPU cores (OpenCV releases the Python GIL during image decoding/encoding).
- **`.manifest.json` check:** tracks `dataset`, `patch_size`, `stride`, `max_patches_per_image`, `num_source_images`, `seed`, and `png_compression`. If any setting changes, old patches are cleared and rebuilt automatically.

## Making Realistic Bad Photos (`PhotoDegradation`)

When `cfg.practical_degradation = True`, we take a random `128×128` crop (`cfg.train_crop_size`) inside each cached `256×256` HR patch and turn it into a `32×32` LR input in 4 steps (same crop size used in the official ESRGAN paper, reusing your existing `256×256` cache with no re-slicing):

| Step | What We Do | Chance | Settings | What It Copies |
|---:|---|---:|---|---|
| **1** | Gaussian Blur | `50%` | Kernel `3` or `5`, `σ` from `0.2` to `1.5` | Slight softness or out-of-focus shot |
| **2** | 4× Downscale | `100%` | Random `INTER_CUBIC`, `INTER_AREA`, or `INTER_LINEAR` | Different camera/app resize filters |
| **3** | Gaussian Noise | `50%` | `σ` from `1.0` to `10.0` (0–255 scale), clipped to `uint8` | Grain from high ISO or low light |
| **4** | JPEG Compression | `70%` | Quality from `50` to `95` | Saving/sending photos on apps |

> **Small OpenCV catch:** OpenCV expects **BGR** colors when encoding/decoding JPEG. Due to that, we convert `RGB → BGR` before `cv2.imencode(".jpg", ...)` and back to `RGB` right after decoding.

When `cfg.practical_degradation = False`, we only do clean bicubic `4×` downscaling.

## Training Augmentation & Fair Validation

- **Training (`mode="train"`):** random `128×128` crop inside the cached `256×256` patch, random horizontal flip, random vertical flip, random 90-degree turn, and fresh random degradation each time a patch is read. DataLoader uses `persistent_workers=True` and `prefetch_factor=4` so the GPU stays busy.
- **Validation (`mode="val"`):** fixed `512×512` center crop (rounded down to a multiple of `scale`) on the `100` held-out `Flickr2K` photos, with a fixed random seed per image (`cfg.seed + idx`). That keeps `PSNR`, `SSIM`, and `LPIPS` fair across every epoch and model.
