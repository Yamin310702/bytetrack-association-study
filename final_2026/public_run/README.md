# Run Combined V138 with public weights and official MOT17

## Download only what is needed

- [Final code-only ZIP](https://raw.githubusercontent.com/Yamin310702/bytetrack-association-study/main/final_2026/code_only/V138_Final_Code_Only.zip) — approximately 0.52 MB.
- [Required frozen weights ZIP](https://raw.githubusercontent.com/Yamin310702/bytetrack-association-study/main/final_2026/weights/V138_Required_Weights.zip) — 38.0 MiB; 23 checkpoint files for all three reported seeds/scenes.
- [Ready-to-run public-input Kaggle notebook](https://github.com/Yamin310702/bytetrack-association-study/blob/main/final_2026/notebooks/V138_Public_Weights_MOT17_Kaggle_T4.ipynb).
- [Official MOT17 dataset page](https://motchallenge.net/data/MOT17/) — use its **MOT17.zip** download. This project does not redistribute dataset images or GT.

Weights ZIP SHA256: `aee90a1dd46f5c44cf94fc0f2e363abf0cacb220f1a1468ba51c97b176c6fe4d`. Per-file hashes are in [WEIGHTS_SHA256.json](https://github.com/Yamin310702/bytetrack-association-study/blob/main/final_2026/weights/WEIGHTS_SHA256.json). Original checkpoint files are unchanged, including any stored training/optimizer metadata. These are existing frozen models; this setup does not train or tune them. YOLO and OSNet remain upstream pretrained components; see [THIRD_PARTY.md](https://github.com/Yamin310702/bytetrack-association-study/blob/main/final_2026/THIRD_PARTY.md).

## Easy Kaggle steps

1. Download MOT17 from the official page. Use the **training** sequences `MOT17-04-FRCNN`, `MOT17-05-FRCNN` and `MOT17-11-FRCNN`. Each needs `img1/`, `gt/gt.txt` and `seqinfo.ini`. The complete original `MOT17.zip` also works. Do not use the unlabeled test set.
2. Upload that ZIP or the extracted training folders as a **private Kaggle dataset**, then attach it with **Add Input**. Keep the dataset's original file names and bytes.
3. Download/import `V138_Public_Weights_MOT17_Kaggle_T4.ipynb` into Kaggle. Enable **Internet** and select a **T4** GPU session. Kaggle may allocate two T4s; the notebook uses only one visible GPU.
4. Run cells from top to bottom. Step 3 automatically downloads and verifies the code and 38 MB weights. Usually leave `MOT17_INPUT=None`; if auto-detection cannot find the data, enter the exact ZIP or extracted training-folder path under `/kaggle/input`.
5. Wait for the checks and 30-frame smoke run. Continue to the full three-scene reference, accuracy/GT-position evaluation, and **four paired repeats**. The notebook stops if inputs, hashes, outputs or GPU identity do not match the protocol.
6. Download the final results ZIP from **Kaggle Output / files**. It contains accuracy, position error, runtime/memory tables and figures. No Google Drive is needed.

You do **not** need the former private `V138_T4_Assets.zip` or `V138_T4_Images.zip` for this new public-input notebook. Older notebooks still use those original bundles; use the new notebook above for this download workflow.

## Expected data structure

```text
MOT17/train/
  MOT17-04-FRCNN/
    img1/000001.jpg ... 001050.jpg
    gt/gt.txt
    seqinfo.ini
  MOT17-05-FRCNN/  # 837 frames, same subfolders
  MOT17-11-FRCNN/  # 900 frames, same subfolders
```

Only 2,787 frames are used. The helper verifies all 2,895 required source/model/data/manifest files against the original recorded hashes, including 23 checkpoints. Historical cached detections, old prediction outputs and experiment logs are unnecessary: reference predictions and shared YOLO detections are generated fresh.

## What the comparison means

Both trackers receive identical detections from the same frozen YOLO checkpoint. Official ByteTrack uses the pinned tracker source; this is not a reproduction of the original paper's YOLOX benchmark. Combined V138 uses FP32 and OSNet batch limit 64, with unchanged thresholds and model weights. Accuracy covers seeds 20261201/2/3; four timing pairs use predeclared primary seed 20261203, in AB/BA/BA/AB order.

These three scenes were used during development, so this remains a controlled development comparison. The public notebook changes input preparation only; it does not supply a new experimental result. A new T4 run must pass verification before its accuracy or performance can be reported. Do not pool measurements from different hardware sessions.

## Local input preparation (optional)

If the code and weights ZIPs have already been extracted, the standard-library helper can validate and assemble runtime inputs:

```bash
python prepare_public_assets.py --code-root /path/to/V138_Final_Code --weights-root /path/to/V138_Weights --mot-root /path/to/MOT17/train --out /path/to/V138_T4_assets
```

Use a separate output folder. It links verified existing files rather than duplicating the images; keep the source folders available. If `--mot-root` points to the official ZIP, only the three required scenes are extracted. Neural execution still requires the notebook's matching PyTorch/CUDA environment and dependencies.
