# Photo Quality Enhancement — Project Notes

*Diploma Topic №27: Улучшение качества фотографии (4× Super-Resolution & Restoration)*

This is our diploma project for cleaning up low-quality photos and making them **4× larger** in Google Colab. Everyday photos often lose quality due to low resolution, slight blur, noise, and JPEG compression. To help fix that, we train an **RRDBNet** model in two steps: first for accurate colors and structure, and then for sharper natural details.

All 8 sections of `photo_enhancement_diploma.ipynb` are now implemented and ready to run in Google Colab.

## Main Choices We Made

| Part | Our Choice | Why We Picked It |
|---|---|---|
| **Runtime** | Google Colab (`T4` GPU, FP16 AMP) | Easy to run for free or low cost with PyTorch CUDA |
| **Dataset** | **Flickr2K** (`2,650` high-res photos: `2,550` train + `100` valid) | Uses your Drive copy `base/Flickr2K.zip` first on reruns, or downloads from Hugging Face if missing |
| **Patch Cache** | `256×256` cached patches with random **`128×128`** training crops (`LR 32×32`) | Matches official ESRGAN training size; ~3–4× faster on T4 with zero quality loss |
| **Drive Limit** | `DriveStorageManager` (`drive_max_mb=1024`, ignores `base/`) | Stops our artifacts from filling Google Drive while protecting `base/Flickr2K.zip` |
| **Model** | `RRDBNet` + bicubic skip (`scale=4`, `num_block=8`, `num_feat=64`) | Starts at Bicubic quality from step 0 so training converges much faster on a T4 GPU |
| **Training** | Stage 1 (`12` epochs, Charbonnier L1) → Stage 2 (`7` epochs, L1 + `VGG19` + `PatchGAN`) | Balances accuracy (`PSNR`/`SSIM`) with sharp textures (`LPIPS`); single-pass G + frozen D + 4-slice FP16 VGG19 cuts Stage 2 time roughly in half |
| **Demo** | Gradio (`gr.ImageSlider`, tiled inference, `share=True`) | Simple before/after web demo that works on big photos without crashing VRAM |

## Project Files

```text
Deep_learning_final/
├── photo_enhancement_diploma.ipynb   # Complete Colab notebook (Sections 1–8 ready)
├── photo_enhancer_app.ipynb          # Minimal standalone Gradio app (loads checkpoints only)
├── evaluate_models.ipynb             # One-click "Run all" evaluation & comparison notebook (no training)
└── docs/
    ├── README.md                     # This overview and quickstart
    ├── ARCHITECTURE.md               # Pipeline diagram, 8 sections, model, training, tiled demo
    ├── DATASET_AND_DEGRADATION.md    # Drive base/ zip priority, fast patch slicing, degradation steps
    └── STORAGE_AND_COLAB_GUIDE.md    # Local disk vs Drive, base/ protection, hard limit rules & T4 tips
```

## Quickstart in Google Colab

1. Upload `photo_enhancement_diploma.ipynb` to Google Colab.
2. Go to **Runtime → Change runtime type → Hardware accelerator: T4 GPU**.
3. Check the main options in Section **2.1** (`Config`):
   - `drive_dataset_zip`: `"base/Flickr2K.zip"` (checked first inside `work_dir` before Hugging Face).
   - `train_crop_size`: `128` (random `128×128` crop inside each cached `256×256` patch; `batch_size=32`).
   - `stage1_epochs`: `12` | `stage2_epochs`: `7` (both auto-resume from `latest_stage*.pt`, with `arch_version` safety checks).
   - `drive_max_mb`: hard size limit in MiB for artifacts inside `work_dir` (`base/` is ignored).
4. Run Sections **1–8** from top to bottom. Section **7** builds your `PSNR`/`SSIM`/`LPIPS` comparison table and zoomed crops, and Section **8** launches the live Gradio link.

## After a Colab Disconnect (No Retraining Needed!)

If Colab reconnects to a fresh VM after training finishes, your `best_stage1.pt` and `best_stage2.pt` are already safe on Google Drive:
- **Gradio App only (~15 sec, minimal file):** open `photo_enhancer_app.ipynb` in Colab and press **Runtime → Run all**.
- **Eval table, curves & comparison grid (easiest):** open `evaluate_models.ipynb` in Colab and press **Runtime → Run all** (pulls only the `100` validation photos straight from `base/Flickr2K.zip` with no retraining).

## Other Docs

- **[ARCHITECTURE.md](./ARCHITECTURE.md)** — How the whole pipeline connects, all 8 sections, `RRDBNet` / `PatchGAN` / `VGG19`, two-stage training, and tiled inference.
- **[DATASET_AND_DEGRADATION.md](./DATASET_AND_DEGRADATION.md)** — Drive `base/Flickr2K.zip` priority loading, Hugging Face fallback, fast uncompressed patch slicing, and the 4 degradation steps.
- **[STORAGE_AND_COLAB_GUIDE.md](./STORAGE_AND_COLAB_GUIDE.md)** — Local disk vs Google Drive, `ignore_dirs=("base",)` protection, checkpoint rules, and T4 usage tips.
