# Storage & Google Colab Guide

This note explains why we split files between Colab's local disk and Google Drive, how `base/` stays protected from our `1024 MiB` artifact limit, and what to expect on a Colab T4 GPU.

See [README.md](./README.md) for quickstart and [ARCHITECTURE.md](./ARCHITECTURE.md) for the overall plan.

## Local Disk vs Google Drive

| Where | Path in Colab | What Goes Here | Why |
|---|---|---|---|
| **Local disk** | `/content/data` | Unpacked `Flickr2K` photos, `20,400` fast uncompressed patches, `.tmp_drive_stage/` | Fast reads during training, and uses plenty of free Colab SSD (~112 GB) |
| **Drive — `base/`** | `MyDrive/photo_enhancement_diploma/base/Flickr2K.zip` | Your uploaded dataset zip (~10 GB) | Fast copy source on reruns; **ignored and protected** by `DriveStorageManager` |
| **Drive — artifacts** | `MyDrive/photo_enhancement_diploma/{checkpoints,samples,logs,config.json}` | Model weights, resume files, plots, JSON logs | Survives Colab disconnects and stays strictly under `drive_max_mb` |

Try not to unpack training patches onto Google Drive. Reading thousands of small images over Drive is much slower than reading from `/content/data`.

## How `DriveStorageManager` Enforces the Hard Limit

All artifact saves (`config.json`, checkpoints, plots, logs) go through `drive_storage` instead of writing straight to Google Drive.

### Settings in `Config`

| Setting | Default | What It Means |
|---|---|---|
| `drive_dataset_zip` | `"base/Flickr2K.zip"` | Dataset zip inside `work_dir` copied first before trying Hugging Face |
| `drive_max_mb` | `1024` | Hard limit in **MiB** for artifact files inside `work_dir` (excludes `base/`) |
| `keep_last_checkpoints` | `2` | How many rolling checkpoints we keep when old ones get cleaned up |
| `drive_on_exceed` | `"raise"` | `"raise"` stops with `DriveQuotaExceededError`; `"skip"` prints a warning and skips saving |

### Safety Rules Built In

1. **Protects and ignores `base/`:** `ignore_dirs=("base",)` skips `base/` when measuring usage, never deletes anything inside `base/`, and raises `ValueError` if code tries to save a file into `base/`.
2. **Stage locally first:** `save_json`, `save_torch`, and `save_figure` write to a temporary file inside `cfg.temp_stage_dir` on local disk first, so we know the exact file size before copying anything to Drive.
3. **Count only the size difference when replacing:** overwriting `config.json`, `latest_stage1.pt`, or `best_stage1.pt` counts `current_usage - old_file_size + new_file_size`.
4. **Clean up only rolling checkpoints:**
   - **Can be deleted (oldest first):** files directly inside `checkpoints/` starting with `ckpt_` or `epoch_` and ending with `.pt` or `.pth`.
   - **Protected (never auto-deleted):** `checkpoints/best_*.pt`, `checkpoints/latest_*.pt`, `checkpoints/final_*.pt`, `config.json`, `samples/*`, and `logs/*`.
5. **Hard stop if still too big:** if projected size is still above `drive_max_mb`, the temp file is deleted and either `DriveQuotaExceededError` is raised (`"raise"`) or `None` is returned (`"skip"`). Nothing over the limit is written.
6. **Safe swapping with `.part` files:** files are copied to `<name>.part` first and then swapped in with `os.replace()`. If copying fails halfway, the `.part` file is removed.
7. **Stay inside our folder:** relative paths like `../escape.txt` are blocked with `ValueError`.

## Checkpoint Layout & Typical Size Budget

| File | Purpose | Approx. Size | Auto-Pruned? |
|---|---|---:|---|
| `checkpoints/latest_stage1.pt` | Full Stage 1 resume state (model + AdamW + scheduler + scaler) | ~90–110 MB | No (overwritten each epoch) |
| `checkpoints/best_stage1.pt` | Best Stage 1 generator weights (`PSNR`) | ~25–30 MB | No |
| `checkpoints/latest_stage2.pt` | Full Stage 2 resume state (G + D + both optimizers + schedulers) | ~160–200 MB | No (overwritten each epoch) |
| `checkpoints/best_stage2.pt` | Best Stage 2 generator weights (`LPIPS`) | ~25–30 MB | No |
| `checkpoints/ckpt_stage*_e*.pt` | Periodic rolling snapshots (every `4` epochs) | ~25–30 MB each | Yes (keeps `keep_last_checkpoints=2`) |

Total steady-state artifact usage stays around **~350–450 MB**, leaving comfortable room under our **`1024 MiB`** hard limit.

## Colab T4 Tips & Disconnect Recovery

- **If Colab disconnects mid-training:** re-run Sections **1–5** (Section `3.1` copies `base/Flickr2K.zip` from Drive locally, and Section `3.2` slices `20,400` patches quickly with compression `0` and 2 threads). Then re-run Section **6** — `train_stage1` and `train_stage2` automatically resume from `latest_stage1.pt` / `latest_stage2.pt`.
- **If Colab disconnects *after* training finishes (fresh VM without pip packages):**
  - **Gradio Demo only (~15 sec):** run **`1.1 → 1.2 → 2.1 → 2.2 → 4.1 → 5.1 → 6.1 → 8.1`** (no dataset download or patch slicing needed — `4.1` safely skips loaders when Section 3 was not run).
  - **Eval table & comparison grid only:** run **`1.1 → 1.2 → 2.1 → 2.2 → 3.1 → 4.1 → 5.1 → 6.1 → 7.1`** (skips 5-min patch slicing in `3.2`).
  - Sections `6.3`, `7.1`, and `8.1` also auto-install `lpips`, `torchmetrics`, or `gradio` in Colab if a fresh VM lost them.
- **VRAM budget (T4 15 GB):** `train_crop_size=128`, `batch_size=32`, FP16 AMP, `channels_last`, and `cudnn.benchmark=True` fit comfortably and train roughly **3–4× faster** than `256×256`. If Stage 2 ever hits OOM, lower `cfg.batch_size` to `16` or `24`.
- **Architecture version check:** all new checkpoints save `arch_version="rrdb_bicubic_skip_v2"`. If an older pre-skip `latest_stage1.pt` is sitting on Drive, Stage 1 automatically resets cleanly from epoch 1 instead of crashing.
- **If you see `DriveQuotaExceededError`:** run `drive_storage.print_usage()`, remove old files you no longer need in `checkpoints/` or `samples/`, or raise `cfg.drive_max_mb` if you have extra space on Drive.
