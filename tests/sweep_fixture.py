"""Mock DENTEX quadrant-enumeration-disease data that looks enough like a panoramic radiograph for the
notebook 09/10 tests: noisy background, 32 FDI tooth positions of different sizes, textured teeth, and
caries / deep caries / periapical lesions drawn inside the teeth. Only diseased teeth are annotated, as in DENTEX."""

import json
from pathlib import Path

import cv2
import numpy as np

W, H = 960, 440
# DENTEX category ids: category_id_1 = quadrant - 1, category_id_2 = tooth number - 1,
# category_id_3: 0 Impacted, 1 Caries, 2 Periapical Lesion, 3 Deep Caries
CAT3 = {"impacted": 0, "caries": 1, "periapical": 2, "deep_caries": 3}


def _tooth_geometry(q, t):
    """Center and half sizes of tooth t (1..8) in quadrant q (1..4); quadrants 1/4 are on the image left."""
    side = -1 if q in (1, 4) else 1
    upper = q in (1, 2)
    cx = W / 2 + side * (18 + (t - 1) * 52)
    cy = 140 if upper else 300
    hw = 14 + 3 * t
    hh = 62 - 2 * t
    return cx, cy, hw, hh, upper


def _ellipse_poly(cx, cy, hw, hh, n=24):
    a = np.linspace(0, 2 * np.pi, n, endpoint=False)
    return [float(v) for xy in zip(cx + hw * np.cos(a), cy + hh * np.sin(a)) for v in xy]


def make_panoramic_dentex(root, n_images=14, seed=0):
    root = Path(root)
    img_dir = root / "xrays"
    img_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:H, 0:W]
    images, anns, ann_id = [], [], 1
    for i in range(n_images):
        exposure = rng.uniform(0.8, 1.2)
        img = (60 + 40 * np.exp(-((xx - W / 2) ** 2) / (2 * 260.0 ** 2))) * exposure
        img = img + rng.normal(0, 6, (H, W))
        positions = [(q, t) for q in range(1, 5) for t in range(1, 9)]
        diseased = {positions[k] for k in rng.choice(len(positions), size=7, replace=False)}
        for q, t in positions:
            cx, cy, hw, hh, upper = _tooth_geometry(q, t)
            if t == 8 and (q, t) in diseased:
                cy += 25 if upper else -25  # impacted third molar sits off the occlusal line
            mask = np.zeros((H, W), np.uint8)
            cv2.ellipse(mask, (int(cx), int(cy)), (int(hw), int(hh)), 0, 0, 360, 255, -1)
            tooth = (150 + 25 * np.sin(yy / 7.0) * np.cos(xx / 11.0)) * exposure + rng.normal(0, 5, (H, W))
            img[mask > 0] = tooth[mask > 0]
            if (q, t) not in diseased:
                continue
            kind = "impacted" if t == 8 else ["caries", "deep_caries", "periapical"][int(rng.integers(0, 3))]
            crown_y = cy + (hh * 0.55 if upper else -hh * 0.55)
            apex_y = cy - (hh * 0.9 if upper else -hh * 0.9)
            if kind in ("caries", "deep_caries"):
                r = 5 if kind == "caries" else 10
                cv2.circle(img, (int(cx + rng.uniform(-hw / 3, hw / 3)), int(crown_y)), r, 70 * exposure, -1)
            elif kind == "periapical":
                cv2.circle(img, (int(cx), int(apex_y)), 12, 45 * exposure, -1)
            poly = _ellipse_poly(cx, cy, hw, hh)
            anns.append({"id": ann_id, "image_id": i + 1, "iscrowd": 0,
                         "category_id_1": q - 1, "category_id_2": t - 1, "category_id_3": CAT3[kind],
                         "bbox": [cx - hw, cy - hh, 2 * hw, 2 * hh], "area": float(np.pi * hw * hh), "segmentation": [poly]})
            ann_id += 1
        cv2.imwrite(str(img_dir / f"train_{i}.png"), np.clip(img, 0, 255).astype(np.uint8))
        images.append({"id": i + 1, "file_name": f"train_{i}.png", "width": W, "height": H})
    data = {
        "images": images, "annotations": anns,
        "categories_1": [{"id": k, "name": str(k + 1)} for k in range(4)],
        "categories_2": [{"id": k, "name": str(k + 1)} for k in range(8)],
        "categories_3": [{"id": 0, "name": "Impacted"}, {"id": 1, "name": "Caries"},
                         {"id": 2, "name": "Periapical Lesion"}, {"id": 3, "name": "Deep Caries"}],
    }
    raw = root / "train_quadrant_enumeration_disease.json"
    raw.write_text(json.dumps(data), encoding="utf-8")
    return raw


def make_dentex_split(root, n_train=12, n_val=2, n_test=3, seed=0):
    """DENTEX already split into train/val/test, as the notebook that builds dentex_v3_augmented expects:
    <root>/{train,val,test}.json (DENTEX schema with categories_1/2/3) and <root>/{train,val,test}_images/."""
    root = Path(root)
    raw = make_panoramic_dentex(root / "_raw", n_images=n_train + n_val + n_test, seed=seed)
    data = json.loads(raw.read_text(encoding="utf-8"))
    cats = {k: data[k] for k in ("categories_1", "categories_2", "categories_3")}
    bounds = {"train": (0, n_train), "val": (n_train, n_train + n_val), "test": (n_train + n_val, n_train + n_val + n_test)}
    for split, (a, b) in bounds.items():
        imgs = data["images"][a:b]
        ids = {im["id"] for im in imgs}
        out = root / f"{split}_images"
        out.mkdir(parents=True, exist_ok=True)
        for im in imgs:
            (out / im["file_name"]).write_bytes((raw.parent / "xrays" / im["file_name"]).read_bytes())
        js = {"images": imgs, "annotations": [x for x in data["annotations"] if x["image_id"] in ids], **cats}
        (root / f"{split}.json").write_text(json.dumps(js), encoding="utf-8")
    import shutil
    shutil.rmtree(root / "_raw")
    return root
