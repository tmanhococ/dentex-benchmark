# Augmentation parameter sweep on dentex_v3_augmented (notebooks 09 and 10)

## Why
The supervisor was not convinced by the tooth-swap results; the likely question is *why this augmentation suits
dental panoramic radiographs and why these parameters*. The answer must come from controlled variants of the
branch that was actually trained on, each tied to a property of panoramic X-rays, plus measurements and retraining.

## Source dataset
`dentex_v3_augmented` (built by `notebooks/dentex_viz_result.ipynb`): train split with branches `no_aug`,
`basic_aug`, `domain_aug`; val and test untouched; DENTEX schema (`train.json`, `train_<branch>.json`, `val.json`,
`test.json`) plus `coco_format/`. Notebook 06's `dentex_v2_augmented` is **not** used.

## Notebook 09: rebuild only domain_aug
- Keeps no_aug, basic_aug, val, test byte-identical; rebuilds the tooth bank from the no_aug images.
- `default` reads its domain parameters from the input's `dataset_info.json` and reruns the same
  candidate -> seam-score QC -> rarity selection; Cell 5 checks that its selection and recipes equal the input's
  `metadata/domain_aug_recipes.jsonl` (verified identical on mock data, including images and `train.json`).
- 21 variants, each changing one factor: anatomy (placement, mirror, scale range), intensity matching, blending
  (mode, core erosion), inpainting, ops per image, class weighting, selection (QC off, random instead of rarity),
  seed. `cfg` changes the swap config, `domain` the branch parameters.
- Output: one zip `dentex_v3_sweep.zip` in the v3 layout. `default` fills `train.json` / `train_domain_aug.json` /
  `train_images/domain_aug/`; every variant adds `train_sweep_<v>.json`, `train_domain_aug_<v>.json`,
  `train_images/domain_aug_<v>/`, `coco_format/instances_train_sweep_<v>.json`, `metadata/sweep/<v>/`
  (config, every candidate with recipe and QC, selected recipes). Variants beyond `SIZE_BUDGET_GB` keep recipes only.
- Retraining: use `train_sweep_<v>.json` instead of `train.json`; nothing else changes.

## Notebook 10: evaluation
Replays recipes with notebook 08's `trace_recipe` (verbatim), checked pixel by pixel against `execute()` and the
images stored in the dataset. Metrics per swap: seam vs the same curve before the swap, edge step, intensity shift,
texture ratios, core correlation (lesion preserved), residual contour of the replaced tooth, label/box IoU; per
variant: anatomy of pairs, distortion, class balance of `train_sweep_<v>.json`. Two scopes: `candidates` (same images
for all variants, paired when swaps are identical) and `selected` (images actually in the branch). Wilcoxon or
Mann-Whitney vs default, Holm correction, bootstrap CI.

## Not covered
Effect on mAP needs retraining per variant (GPU quota): pick a few variants from the scorecard.
