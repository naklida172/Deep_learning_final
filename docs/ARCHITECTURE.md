# Architecture & Notebook Guide

This page explains how the pieces of our **Photo Quality Enhancement** app fit together, from loading `Flickr2K` to running the interactive Gradio demo.

For setup steps, see [README.md](./README.md). For data details, see [DATASET_AND_DEGRADATION.md](./DATASET_AND_DEGRADATION.md). For Drive limit rules, see [STORAGE_AND_COLAB_GUIDE.md](./STORAGE_AND_COLAB_GUIDE.md).

## End-to-End Flow

```mermaid
flowchart LR
    A["Drive base/Flickr2K.zip (or Hugging Face)"] --> B["Local Colab Split (/content/data: 2,550 Train / 100 Val)"]
    B --> C["Fast 256x256 Patches (PNG lvl 0, 2 threads)"]
    C --> D["PhotoDegradation (Blur + 4x + Noise + JPEG)"]
    D --> E["PyTorch DataLoader (LR 32x32, HR 128x128, bs=32)"]
    E --> F["Stage 1: RRDBNet + Bicubic Skip (Charbonnier L1, AMP)"]
    F --> G["Stage 2: RRDBNet + VGG19 + PatchGAN"]
    F --> H["DriveStorageManager (Hard Limit, ignores base/)"]
    G --> H
    H --> I["Google Drive (config, checkpoints, samples, logs)"]
    G --> J["Evaluation (PSNR / SSIM / LPIPS)"]
    G --> K["Gradio Demo (Tiled Inference + Slider)"]
```

## The 8 Notebook Sections

| # | Section | What It Does | Status |
|---:|---|---|---|
| **1** | Environment Setup & Hardware Check | Installs missing packages in Colab, imports our tools, sets a seed helper, and prints GPU, VRAM, CPU cores, and free disk space | Ready |
| **2** | Settings & Google Drive Storage Limit | Mounts Drive, stores all options in `Config`, and sets up `DriveStorageManager` with a hard byte cap while ignoring `base/` | Ready |
| **3** | Dataset Setup (Flickr2K) & Fast Patch Preparation | Copies `base/Flickr2K.zip` from Drive (or downloads from Hugging Face), splits `2,550` train / `100` val, and slices `20,400` fast lossless patches | Ready |
| **4** | Degradation Pipeline, Dataset & Sanity Check | Simulates blurry/noisy/compressed inputs, builds train and val loaders, prints baseline Bicubic PSNR, and plots 4 sample pairs | Ready |
| **5** | Model Architecture | Implements `ResidualDenseBlock`, `RRDB`, `RRDBNet`, `CharbonnierLoss`, `VGGPerceptualLoss`, and `PatchGANDiscriminator` | Ready |
| **6** | Two-Stage Training | Runs Stage 1 (PSNR) and Stage 2 (Perceptual + GAN) with PyTorch 2.x `torch.amp`, auto-resume (`latest_stage*.pt`), and preview plots | Ready |
| **7** | Evaluation & Comparison | Compares `Bicubic`, `Stage 1`, and `Stage 2` on all `100` held-out photos (`PSNR`, `SSIM`, `LPIPS`), plots curves, and saves zoomed side-by-side crops | Ready |
| **8** | Interactive Gradio Demo | Serves a live Colab web app (`share=True`) with tiled inference, model selector, live bad-photo simulator, and `gr.ImageSlider` | Ready |

## Model Architecture (Section 5)

### Generator — `RRDBNet` (`ARCH_VERSION = "rrdb_bicubic_skip_v2"`)
A compact version of the ESRGAN / Real-ESRGAN generator tuned for a Colab T4 GPU:
- **Upscaling:** `scale = 4` (two `2×` nearest-neighbor + conv upsampling steps; also supports `scale = 2`)
- **Global bicubic skip:** returns `bicubic(x) + residual` (`conv_last` scaled by `0.01`), so the model starts at Bicubic quality from step 0 instead of wasting epochs re-learning basic colors
- **Channels:** `num_feat = 64`
- **Blocks:** `num_block = 8` `RRDB` blocks (each has 3 `ResidualDenseBlock` modules with `num_grow_ch = 32` and `0.2` residual scaling)
- **T4 speedups:** `cudnn.benchmark = True` and `channels_last` memory format on CUDA
- **Input / Output:** RGB tensors in `[0, 1]`, `(N, 3, H, W)` → `(N, 3, 4H, 4W)` (trained on `32×32 → 128×128`, evaluated on `128×128 → 512×512` and full-size photos)

### Discriminator — `PatchGANDiscriminator` (Stage 2)
- 5 spectral-normalized conv layers (`nn.utils.spectral_norm`) downsampling `256×256` HR images into a `16×16` map of patch realism logits.
- Uses label smoothing (`0.9` for real targets) with `BCEWithLogitsLoss` to keep training stable.

### Perceptual Helper — `VGGPerceptualLoss` (Stage 2)
- Frozen pretrained `VGG19` split into **4 `nn.Sequential` slices** (`[:9]`, `[9:18]`, `[18:27]`, `[27:35]`), normalized with ImageNet mean/std cast to the active dtype.
- Runs convolutions inside `torch.amp.autocast("cuda")` for T4 FP16 speed, while casting features to `float32` inside `F.l1_loss(x.float(), y.float())` for stability.
- Weighted L1 across slices: `(0.1, 0.2, 0.4, 1.0)`.

## Two-Stage Training (Section 6)

1. **Stage 1 (`train_stage1` — PSNR Pretraining):**
   - Prints the exact `val_loader` Bicubic baseline (`PSNR` & `SSIM`) before Epoch 1 so you have a fair apples-to-apples comparison.
   - `CharbonnierLoss`, `AdamW` (`lr=2e-4`), `CosineAnnealingLR`, `torch.amp.autocast("cuda")`, grad clip `1.0`.
   - Saves `checkpoints/best_stage1.pt` (highest validation `PSNR`), `checkpoints/latest_stage1.pt` (full resume state overwritten each epoch), and rolling `checkpoints/ckpt_stage1_e*.pt` every `4` epochs.
   - Tags every checkpoint with `arch_version = "rrdb_bicubic_skip_v2"` so older pre-skip checkpoints are never loaded by mistake.
2. **Stage 2 (`train_stage2` — Perceptual + GAN Fine-Tuning, `7` epochs):**
   - Loads `checkpoints/best_stage1.pt` automatically (or resumes from `checkpoints/latest_stage2.pt`).
   - **Fast single-pass step:** computes `gen_hr = generator(lr)` **once** per batch (reused for both D and G updates), and temporarily freezes discriminator `requires_grad` inside `try ... finally` during the generator backward pass. Cuts Stage 2 epoch time roughly in half with identical math.
   - Generator loss: `0.05 * Charbonnier + 1.0 * VGG19 + 0.005 * PatchGAN`.
   - Saves `checkpoints/best_stage2.pt` (lowest validation `LPIPS`), `checkpoints/latest_stage2.pt`, and rolling `checkpoints/ckpt_stage2_e*.pt` every `4` epochs.

## Tiled Inference for Big Photos (Section 8)

Enlarging a large uploaded photo (like `1000×1000` → `4000×4000`) in one pass can easily run out of VRAM on a 15 GB T4 GPU. `enhance_image_tiled()` solves that by splitting the input into overlapping tiles:
- **`tile_size = 256`:** each input tile is up to `256×256` (works on any image size, even non-multiples or tiny images).
- **`tile_pad = 16`:** adds `16` pixels of neighbor context around each tile before running the model, then trims `16 × scale = 64` px from the output border so tile edges stay invisible.
- Stitches finished tiles on CPU memory and returns the full-resolution `PIL.Image` to Gradio.
- The Gradio interface uses upload-only input (`sources=["upload"]`, no webcam button), an **Output Size** selector (`1×` / `2×` / `4×`, resizing the `4×` output cleanly with `LANCZOS`), a live tile-by-tile progress bar (`gr.Progress()`), a **Low-Light Brightness Boost** slider (gamma + mild LAB CLAHE before enhancement), and an optional `384px` fast mode cap (checked automatically on CPU).
