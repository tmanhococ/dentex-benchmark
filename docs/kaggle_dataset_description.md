**Subtitle (Kaggle, max 80 chars):**
DENTEX panoramic X-rays + 1,086 tooth-swap synthetic images, COCO format

---

# DENTEX v2 Tooth-Swap Augmented Dataset

This is the DENTEX *quadrant-enumeration-disease* data (705 panoramic dental X-rays) split into train and validation sets. The train set also comes with **1,086 synthetic images**, made by swapping real diseased teeth between train X-rays. All labels are COCO JSON. Each box keeps its **FDI tooth number** and **polygon segmentation**.

It is intended for training and comparing dental disease detectors **with and without** augmentation, using the same split.

## Contents

Everything is in one archive, `dentex_v2_augmented.zip` (5.56 GB, 10,136 files). It was zipped because Kaggle does not keep notebook outputs that have thousands of loose files. Kaggle may already have extracted it when you attach the dataset. If not, see *Usage* below.

```
dentex_v2_augmented/
├── images/
│   ├── train/        564 original train X-rays
│   ├── val/          141 original validation X-rays (never augmented)
│   └── synthetic/    1,086 synthetic X-rays, syn_<image_id>_<variant>.png
├── annotations/
│   ├── instances_train.json       original train labels
│   ├── instances_train_aug.json   original train + synthetic labels
│   └── instances_val.json         validation labels
├── tooth_bank/       2,776 diseased-tooth patches, masks, ROI masks + bank.json
├── augment_state/    recipes.jsonl (exact parameters of every synthetic image), manifest, QC summary
├── README.md
├── dataset_info.json
├── bank_report.json
├── qc_before_after.png
└── labels_check.png
```

The folder `dentex_v2_augmented_info/` holds copies of the small files (README, `dataset_info.json`, QC images) outside the archive, so you can preview them on Kaggle.

## Splits and label counts

| Split | Images | Boxes | Caries | Deep Caries | Periapical Lesion | Impacted Tooth |
|---|---:|---:|---:|---:|---:|---:|
| train (original) | 564 | 2,838 | 1,721 | 493 | 128 | 496 |
| train_aug (original + synthetic) | 1,650 | 8,575 | 4,898 | 1,714 | 506 | 1,457 |
| val | 141 | 691 | 468 | 85 | 30 | 108 |

**Category IDs:**

| ID | Class |
|---:|---|
| 1 | Caries |
| 2 | Deep Caries |
| 3 | Periapical Lesion |
| 4 | Impacted Tooth |

**Labels and split:**
- 100% of annotations carry an FDI number and a polygon.
- The split is 80/20 at the image level with seed 42; no image appears in both train and val.
- `file_name` holds only the file name. Look images up recursively under `images/`.

## How the synthetic images were made

1. **Tooth bank.** Every diseased tooth in the *train* split is cut out along its DENTEX polygon. Each cut tooth is stored with its class and FDI number: 2,776 teeth in total (1,692 caries, 460 deep caries, 128 periapical, 496 impacted).
2. **Swap.** In a train image, an annotated tooth is replaced by a bank tooth from a *different* train image.
   - **Position:** the bank tooth must have the **same FDI number**, or its left/right mirror (e.g. 36 ↔ 46), in which case it is flipped horizontally. It never comes from the other jaw.
   - **Class:** it may differ from the class of the tooth it replaces. Impacted teeth are only placed at third-molar (x8) positions.
   - **Fitting:** the patch is scaled and aligned to the target tooth within a size limit, then blended at the seam.
   - **Labels:** the box, polygon and class are updated to describe the pasted tooth.
3. **Volume.** Two variants were requested per train image. 1,086 of the 1,128 were produced; for the other 42, no valid swap was found. There were 2,009 swap operations in total (about 1.85 per synthetic image).
4. **Quality check.** A seam score compares the image gradient on the paste boundary with the gradient in thin rings just inside and outside it. A value of about 1.0 or lower means no visible edge at the seam. The median was 1.016, the 90th percentile 1.053, and no image exceeded the rejection threshold of 2.5. `qc_before_after.png` shows sample pairs.

Validation images are never used for the tooth bank or for augmentation.

**Reproducibility:**
- Code: [dentex-benchmark](https://github.com/tmanhococ/dentex-benchmark), commit `3b1616c`, notebook `06_kaggle_dentex_augment_dataset_export.ipynb`.
- Parameters: seed 42, 2 variants per image.
- `augment_state/recipes.jsonl` records the source tooth and transform of every synthetic image.

## Usage

### 1. Locate (and if needed extract) the data

```python
import zipfile
from pathlib import Path

found = list(Path('/kaggle/input').rglob('instances_train_aug.json'))
if found:                                   # Kaggle already extracted the archive
    ROOT = found[0].parent.parent
else:                                       # extract the zip to local disk (~1-2 min)
    zip_path = next(Path('/kaggle/input').rglob('dentex_v2_augmented.zip'))
    zipfile.ZipFile(zip_path).extractall('/tmp')
    ROOT = Path('/tmp/dentex_v2_augmented')
print(ROOT)
```

### 2. Load the annotations

```python
import json

ann_train = json.loads((ROOT / 'annotations/instances_train.json').read_text())      # baseline
ann_aug   = json.loads((ROOT / 'annotations/instances_train_aug.json').read_text())  # augmented
ann_val   = json.loads((ROOT / 'annotations/instances_val.json').read_text())

# file_name -> full path (images are in train/, val/ or synthetic/)
IMG = {p.name: p for p in (ROOT / 'images').rglob('*.png')}

im = ann_aug['images'][0]
boxes = [a for a in ann_aug['annotations'] if a['image_id'] == im['id']]
print(IMG[im['file_name']], [(a['category_id'], a['fdi'], a['bbox']) for a in boxes])
```

`bbox` is COCO `[x, y, width, height]` in pixels; `segmentation` is a COCO polygon list. The files work directly with `pycocotools`, torchvision, Detectron2 and MMDetection. Point the image root at `images/` with a recursive lookup, or symlink the three sub-folders into one directory.

### 3. Suggested experiment protocol

- **Baseline:** train on `instances_train.json` and evaluate on `instances_val.json`.
- **Augmented:** train on `instances_train_aug.json` and evaluate on the same `instances_val.json`.

Report COCO mAP@0.5 (overall and per class) on val.

## Limitations, please read

- **No separate test set.** Val is the only held-out split. If you use it both to choose checkpoints and to report scores, the scores are optimistic. For a fair final number, hold out part of val or use the official DENTEX test set.
- **Unequal training compute.** `train_aug` has about 2.9× more images than `train`. At the same number of epochs, augmented models get about 3× more gradient steps. Compare against a baseline trained for the same number of *steps*, not only the same number of epochs.
- **Rare classes are recombined, not diversified.** The 506 periapical boxes in `train_aug` all come from the same 128 real lesions. Val has only 30 periapical boxes, so per-class scores for this class are noisy.
- **Synthetic artefacts.** The seam QC is a proxy. Some swaps may still look anatomically implausible (crown/root mismatch, overlap with neighbouring teeth). Check `qc_before_after.png` and sample images yourself.
- **Single augmentation run.** There is one seed and 2 variants per image.

## Source and license

Derived from **DENTEX** (Dental Enumeration and Diagnosis on Panoramic X-rays challenge, MICCAI 2023). The original images and labels belong to the DENTEX authors; this dataset only re-splits and augments them. Please follow the original DENTEX license (CC BY-NC-SA 4.0, non-commercial) and cite the original work:

> Hamamci, I. E., et al. *DENTEX: An Abscess Dental Enumeration and Diagnosis Benchmark for Panoramic X-rays.* arXiv:2305.19112, 2023.

If you use the augmented images or the tooth bank, please also link this dataset and the code repository.
