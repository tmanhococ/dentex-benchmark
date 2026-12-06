"""
Generates notebooks/08_kaggle_visualize_augment_pipeline.ipynb

Replays real tooth-swap recipes from the DENTEX v2 augmented Kaggle Dataset (exported by notebook 06) and
saves an image of every processing step for K source/target tooth pairs: bank patch and ROI, candidate
filtering, affine warp, intensity matching, inpainting, core-preserving blending, seam score and label
update. Every replay is checked pixel by pixel against dentex_bench.augment.recipe.execute and against the
synthetic image stored in the dataset. All outputs go into one zip in /kaggle/working.
"""

import json
from pathlib import Path


def build_cells():
    cells = []

    def md(text):
        cells.append({"cell_type": "markdown", "metadata": {}, "source": [line + "\n" for line in text.strip().split("\n")]})

    def code(text):
        cells.append({"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [],
                      "source": [line + "\n" for line in text.strip().split("\n")]})

    md(r"""# 🦷 DENTEX v2: Minh hoạ từng bước của pipeline tooth-swap

Notebook này **không sinh dữ liệu mới**. Nó lấy các recipe thật trong dataset augmented (notebook 06), chạy lại từng thao tác hoán đổi răng bằng đúng các hàm của `dentex_bench.augment`, và lưu ảnh của mọi bước trung gian cho **K cặp răng** (răng nguồn → răng đích).

**Cách chạy trên Kaggle**
1. *Add Input*: dataset `dentex-tmanh-augmented-dataset` (Output của notebook 06).
2. *Settings*: Accelerator = **None** (CPU là đủ); *Internet* = **On** (để clone code).
3. *Run All*. Khoảng 5–15 phút. Kết quả: `/kaggle/working/viz_pipeline.zip` (tải về ở tab Output).

**Kiểm chứng:** mỗi lần chạy lại được so từng pixel với `recipe.execute()` và với ảnh `syn_*.png` có sẵn trong dataset. Bảng `pairs.csv` ghi kết quả so khớp; nếu không khớp thì notebook báo lỗi chứ không lưu ảnh sai.""")

    md("## ⚙️ Cell 1: Cấu hình")
    code(r"""import os, sys, json, time, shutil, socket, subprocess, zipfile
from pathlib import Path
from collections import Counter, defaultdict

IN_KAGGLE = Path('/kaggle/input').is_dir()
K_PAIRS = 16                 # số cặp răng minh hoạ (10–20)
SEED = 42                    # chọn cặp một cách tái lập được
N_BLEND_DEMO = 3             # số cặp dùng để so sánh các chế độ hoà trộn
REPO_URL = 'https://github.com/tmanhococ/dentex-benchmark.git'
BRANCH = 'main'

DATA_ROOT = '/kaggle/input' if IN_KAGGLE else os.environ.get('VIZ_DATA_ROOT', 'outputs/viz_fixture')
WORK_DIR = '/tmp/dentex_viz' if IN_KAGGLE else os.environ.get('VIZ_WORK_DIR', 'outputs/viz_work')
OUT = Path('/kaggle/working/viz_pipeline' if IN_KAGGLE else os.environ.get('VIZ_OUT', 'outputs/viz_pipeline')).resolve()
if OUT.exists():
    shutil.rmtree(OUT)
OUT.mkdir(parents=True)
T_START = time.time()
print('Kaggle:', IN_KAGGLE, '| dữ liệu:', DATA_ROOT, '| kết quả:', OUT)
""")

    md("## 📥 Cell 2: Lấy mã nguồn (cần Internet = On)")
    code(r"""def internet_ok(host='github.com', port=443, timeout=5):
    try:
        socket.create_connection((host, port), timeout=timeout).close()
        return True
    except OSError:
        return False

if IN_KAGGLE:
    if not internet_ok():
        raise RuntimeError('Không có Internet. Settings → Internet → On, rồi chạy lại.')
    REPO_DIR = Path(WORK_DIR) / 'dentex-benchmark'
    REPO_DIR.parent.mkdir(parents=True, exist_ok=True)
    if not (REPO_DIR / 'dentex_bench').is_dir():
        subprocess.run(['git', 'clone', '-q', '-b', BRANCH, REPO_URL, str(REPO_DIR)], check=True)
    else:
        subprocess.run(['git', '-C', str(REPO_DIR), 'fetch', '-q', 'origin', BRANCH], check=True)
        subprocess.run(['git', '-C', str(REPO_DIR), 'reset', '-q', '--hard', f'origin/{BRANCH}'], check=True)
    os.chdir(str(REPO_DIR))
else:
    REPO_DIR = Path(os.environ.get('VIZ_REPO_DIR', '.')).resolve()
if str(REPO_DIR) not in sys.path:
    sys.path.insert(0, str(REPO_DIR))
commit = subprocess.run(['git', '-C', str(REPO_DIR), 'rev-parse', '--short', 'HEAD'], capture_output=True, text=True).stdout.strip()
print('Mã nguồn:', REPO_DIR, '| commit:', commit or '(không phải git repo)')
""")

    md(r"""## 🔍 Cell 3: Tìm dataset và nạp nhãn, recipe, tooth bank

Cần các phần: `annotations/instances_train.json`, `augment_state/recipes.jsonl`, `tooth_bank/` và `images/` (train + synthetic). Nếu dataset chỉ có file zip thì giải nén vào `WORK_DIR`.""")
    code(r"""import numpy as np
import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from dentex_bench.augment.bank import ToothBank
from dentex_bench.augment.io_utils import read_image_lossless

found = list(Path(DATA_ROOT).rglob('recipes.jsonl'))
if not found:
    zips = list(Path(DATA_ROOT).rglob('dentex_v2_augmented.zip'))
    if not zips:
        raise FileNotFoundError(f'Không thấy recipes.jsonl hay dentex_v2_augmented.zip trong {DATA_ROOT}. Hãy Add Input dataset của notebook 06.')
    extract_to = Path(WORK_DIR) / 'dataset'
    if not list(extract_to.rglob('recipes.jsonl')):
        print('Giải nén', zips[0], '→', extract_to)
        zipfile.ZipFile(zips[0]).extractall(extract_to)
    found = list(extract_to.rglob('recipes.jsonl'))
RECIPES_FILE = found[0]
DS_ROOT = RECIPES_FILE.parent.parent
ANN_FILE = next(DS_ROOT.rglob('instances_train.json'))
BANK_DIR = next(DS_ROOT.rglob('bank_index.jsonl')).parent
IMG_ROOT = DS_ROOT / 'images'
IMG = {p.name: p for p in IMG_ROOT.rglob('*.png')}
print('Dataset:', DS_ROOT)
print('  nhãn:', ANN_FILE.relative_to(DS_ROOT), '| bank:', BANK_DIR.relative_to(DS_ROOT), '| ảnh:', len(IMG))

train = json.loads(ANN_FILE.read_text(encoding='utf-8'))
IMG_INFO = {im['id']: im for im in train['images']}
ANNS = defaultdict(list)
for a in train['annotations']:
    ANNS[a['image_id']].append(a)
RECIPES = [json.loads(l) for l in RECIPES_FILE.read_text(encoding='utf-8').splitlines() if l.strip()]
bank = ToothBank.load(BANK_DIR)
print(f'{len(train["images"])} ảnh train, {len(train["annotations"])} nhãn | {len(RECIPES)} recipe | bank {len(bank.entries)} răng')

CAT = {1: 'Caries', 2: 'Deep Caries', 3: 'Periapical Lesion', 4: 'Impacted Tooth'}
ROI_NAME = {'caries': 'Caries', 'deep_caries': 'Deep Caries', 'periapical': 'Periapical Lesion', 'impacted': 'Impacted Tooth'}
ROI_PRIORITY = ['periapical', 'impacted', 'deep_caries', 'caries']
CAT_TO_ROI = {1: 'caries', 2: 'deep_caries', 3: 'periapical', 4: 'impacted'}

def load_image(image_id):
    name = IMG_INFO[image_id]['file_name']
    p = IMG.get(Path(name).name)
    if p is None:
        raise FileNotFoundError(f'Ảnh {name} (id {image_id}) không có trong {IMG_ROOT}')
    return read_image_lossless(p)

def tooth_class(image_id, fdi):
    # Lớp đại diện của một răng trong ảnh gốc (cùng thứ tự ưu tiên với tooth bank)
    cls = {CAT_TO_ROI[a['category_id']] for a in ANNS[image_id] if a.get('fdi') == fdi}
    return next((c for c in ROI_PRIORITY if c in cls), None)
""")

    md(r"""## 📊 Cell 4: Thống kê toàn bộ recipe

Các con số mô tả *toàn bộ* quá trình augment (không chỉ K cặp): số thao tác mỗi ảnh, tỉ lệ lật gương, lớp răng nguồn so với lớp răng bị thay, hệ số co giãn, mã từ chối, phân bố seam score.""")
    code(r"""from dentex_bench.augment.fdi import tooth_number, quadrant

ops_per_recipe = Counter(len(r['ops']) for r in RECIPES)
mirror = Counter(bool(op['mirror']) for r in RECIPES for op in r['ops'])
src_cls = Counter(bank.get(op['source_entry_id']).roi_class for r in RECIPES for op in r['ops'])
tooth_no = Counter(tooth_number(op['target_fdi']) for r in RECIPES for op in r['ops'])
jaw = Counter('trên' if quadrant(op['target_fdi']) in (1, 2) else 'dưới' for r in RECIPES for op in r['ops'])
rejections = Counter(rj['code'] for r in RECIPES for rj in r.get('rejections', []))
trans = Counter()
sx_all, sy_all, rot_all = [], [], []
for r in RECIPES:
    for op in r['ops']:
        e = bank.get(op['source_entry_id'])
        trans[(tooth_class(r['target_image_id'], op['target_fdi']), e.roi_class)] += 1
        b = op['target_tooth_ref']['bbox']
        sx_all.append(b[2] / max(1.0, e.bbox_xywh[2]) * op['scale_jitter'])
        sy_all.append(b[3] / max(1.0, e.bbox_xywh[3]) * op['scale_jitter'])
        rot_all.append(op['rotate_jitter'])

seams = []
syn_log = list(DS_ROOT.rglob('synthetic.jsonl'))
if syn_log:
    for l in syn_log[0].read_text(encoding='utf-8').splitlines():
        if l.strip():
            seams += json.loads(l).get('seam_scores', [])
qc_files = list(DS_ROOT.rglob('qc_summary.json'))

stats = {
    'recipes': len(RECIPES), 'ops': sum(ops_per_recipe[k] * k for k in ops_per_recipe),
    'ops_per_recipe': dict(sorted(ops_per_recipe.items())),
    'mirror_ops': mirror[True], 'non_mirror_ops': mirror[False],
    'source_class': {ROI_NAME[k]: v for k, v in src_cls.items()},
    'target_tooth_number': dict(sorted(tooth_no.items())), 'target_jaw': dict(jaw),
    'rejections': dict(rejections),
    'class_transition_target_to_source': {f'{ROI_NAME.get(a, a)} -> {ROI_NAME[b]}': v for (a, b), v in sorted(trans.items(), key=lambda x: -x[1])},
    'scale_x': {'min': float(np.min(sx_all)), 'median': float(np.median(sx_all)), 'max': float(np.max(sx_all))},
    'scale_y': {'min': float(np.min(sy_all)), 'median': float(np.median(sy_all)), 'max': float(np.max(sy_all))},
    'rotate_jitter_deg': {'min': float(np.min(rot_all)), 'max': float(np.max(rot_all))},
    'bank_by_class': dict(Counter(ROI_NAME[e.roi_class] for e in bank.entries)),
    'seam_scores_logged': len(seams),
}
if seams:
    stats['seam'] = {'median': float(np.median(seams)), 'p90': float(np.percentile(seams, 90)), 'max': float(np.max(seams))}
if qc_files:
    stats['qc_summary_file'] = json.loads(qc_files[0].read_text(encoding='utf-8'))
(OUT / 'stats.json').write_text(json.dumps(stats, indent=2, ensure_ascii=False), encoding='utf-8')
print(json.dumps(stats, indent=2, ensure_ascii=False))

# Biểu đồ thống kê
classes = ['caries', 'deep_caries', 'periapical', 'impacted']
fig, axes = plt.subplots(1, 3, figsize=(16, 4.2))
mat = np.array([[trans[(t, s)] for s in classes] for t in classes])
im = axes[0].imshow(mat, cmap='Blues')
for i in range(4):
    for j in range(4):
        axes[0].text(j, i, mat[i, j], ha='center', va='center', color='white' if mat[i, j] > mat.max() / 2 else 'black')
axes[0].set_xticks(range(4)); axes[0].set_xticklabels([ROI_NAME[c] for c in classes], rotation=20, fontsize=8)
axes[0].set_yticks(range(4)); axes[0].set_yticklabels([ROI_NAME[c] for c in classes], fontsize=8)
axes[0].set_xlabel('Lớp răng nguồn (dán vào)'); axes[0].set_ylabel('Lớp răng đích (bị thay)')
axes[0].set_title('Chuyển lớp trong các thao tác hoán đổi')
axes[1].hist(sx_all, bins=30, alpha=.7, label='s_x'); axes[1].hist(sy_all, bins=30, alpha=.7, label='s_y')
axes[1].axvline(0.75, color='k', ls=':'); axes[1].axvline(1.33, color='k', ls=':')
axes[1].set_title('Hệ số co giãn nguồn → đích'); axes[1].legend()
if seams:
    axes[2].hist(seams, bins=40, color='tab:green'); axes[2].axvline(1.0, color='k', ls=':')
    axes[2].set_title(f'Seam score ({len(seams)} thao tác)')
else:
    axes[2].bar(range(len(rejections)), list(rejections.values())); axes[2].set_xticks(range(len(rejections)))
    axes[2].set_xticklabels(list(rejections.keys()), rotation=20); axes[2].set_title('Mã từ chối')
plt.tight_layout(); plt.savefig(OUT / 'stats_overview.png', dpi=150); plt.close()
""")

    md(r"""## 🦷 Cell 5: Tooth bank — mỗi lớp vài răng mẫu

Mỗi mục trong bank là một răng bệnh cắt theo polygon DENTEX: **patch** (ảnh), **mask răng** (vàng) và **ROI** đã nới theo lớp (xanh lá). Vành ngoài 15 px (xanh dương) dùng để đo thống kê nền quanh răng.""")
    code(r"""from dentex_bench.augment.masks import compute_ring_mask

def rgb(img):
    if img.ndim == 2:
        return cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
    return img[:, :, :3].copy() if img.shape[2] >= 3 else cv2.cvtColor(img[:, :, 0], cv2.COLOR_GRAY2RGB)

def gray(img):
    if img.ndim == 2:
        return img
    return img[:, :, 0] if img.shape[2] == 1 else cv2.cvtColor(img[:, :, :3], cv2.COLOR_RGB2GRAY)

def contour(img, mask, color, th=1):
    cs, _ = cv2.findContours((mask > 0).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(img, cs, -1, color, th)
    return img

def bank_masks(e):
    tm = gray(read_image_lossless(bank.resolve_path(e.mask_path)))
    rm = gray(read_image_lossless(bank.resolve_path(e.roi_mask_path)))
    return (tm > 0).astype(np.uint8) * 255, (rm > 0).astype(np.uint8) * 255

YELLOW, GREEN, RED, CYAN, ORANGE, MAGENTA = (255, 220, 0), (0, 200, 0), (230, 30, 30), (0, 170, 255), (255, 140, 0), (220, 0, 220)
rng_vis = np.random.default_rng(SEED)
n_per = 6
fig, axes = plt.subplots(4, n_per, figsize=(2.6 * n_per, 11))
for i, c in enumerate(classes):
    pool = bank.by_class(c)
    pick = rng_vis.choice(len(pool), size=min(n_per, len(pool)), replace=False) if pool else []
    for j in range(n_per):
        ax = axes[i, j]; ax.axis('off')
        if j >= len(pick):
            continue
        e = pool[int(pick[j])]
        patch = rgb(read_image_lossless(bank.resolve_path(e.patch_path)))
        tm, rm = bank_masks(e)
        ring = compute_ring_mask(rm, 15)
        vis = patch.copy()
        vis[ring > 0] = (0.75 * vis[ring > 0] + 0.25 * np.array(CYAN)).astype(np.uint8)
        contour(vis, tm, YELLOW, 2); contour(vis, rm, GREEN, 2)
        ax.imshow(vis); ax.set_title(f'{ROI_NAME[c]}\nFDI {e.fdi} | {e.entry_id}', fontsize=8)
plt.tight_layout(); plt.savefig(OUT / 'bank_examples.png', dpi=130); plt.close()
print('Đã lưu bank_examples.png')
""")

    md(r"""## 🎯 Cell 6: Chọn K cặp răng

Lấy cân bằng theo lớp răng nguồn (Caries / Deep Caries / Periapical / Impacted), xen kẽ thao tác có và không lật gương.""")
    code(r"""rng = np.random.default_rng(SEED)
by_cls = defaultdict(list)
for ri, r in enumerate(RECIPES):
    for oi, op in enumerate(r['ops']):
        by_cls[bank.get(op['source_entry_id']).roi_class].append((ri, oi, bool(op['mirror'])))
for c in by_cls:
    order = rng.permutation(len(by_cls[c]))
    items = [by_cls[c][i] for i in order]
    mir = [x for x in items if x[2]]; non = [x for x in items if not x[2]]
    by_cls[c] = [x for pair in zip(non, mir) for x in pair] + non[len(mir):] + mir[len(non):]
SELECTED, used_recipes = [], set()
while len(SELECTED) < K_PAIRS and any(by_cls.values()):
    for c in classes:
        while by_cls[c]:
            ri, oi, _ = by_cls[c].pop(0)
            if ri not in used_recipes:            # mỗi recipe tối đa một cặp, để ảnh đa dạng
                SELECTED.append((ri, oi)); used_recipes.add(ri)
                break
        if len(SELECTED) >= K_PAIRS:
            break
print(f'Chọn {len(SELECTED)} cặp:', Counter(bank.get(RECIPES[ri]['ops'][oi]['source_entry_id']).roi_class for ri, oi in SELECTED))
""")

    md(r"""## 🔬 Cell 7: Chạy lại recipe và ghi lại mọi bước trung gian

`trace_recipe` làm **đúng** các phép tính của `dentex_bench.augment.recipe.execute` (cùng hàm, cùng tham số, cùng thứ tự), chỉ thêm việc giữ lại ảnh trung gian. Sau đó kết quả cuối được so từng pixel với `execute()` và với ảnh `syn_*.png` trong dataset.""")
    code(r"""from dentex_bench.augment.recipe import Recipe, execute, _target_tooth_mask, _gray, _match_layout
from dentex_bench.augment.geometry import compute_affine_matrix, warp_image, warp_mask
from dentex_bench.augment.blending import inpaint_target_tooth, apply_intensity_match, compute_intensity_match_params, blend_images
from dentex_bench.augment.qc import compute_seam_score
from dentex_bench.augment.labels import update_annotations_for_swap
from dentex_bench.augment.placement import SwapOp, check_scale_rule
from dentex_bench.augment.fdi import is_valid_swap_pair

def trace_recipe(rec):
    out_img = load_image(rec['target_image_id'])
    out_anns = [dict(a) for a in ANNS[rec['target_image_id']]]
    h, w = out_img.shape[:2]
    traces = []
    for oi, op_data in enumerate(rec['ops']):
        t = {'op_index': oi, 'before': out_img.copy(), 'anns_before': [dict(a) for a in out_anns], 'skipped': None}
        src_entry = bank.get(op_data['source_entry_id'])
        target_ref = op_data.get('target_tooth_ref', {})
        dst_bbox = [float(v) for v in target_ref.get('bbox', [0.0, 0.0, 0.0, 0.0])]
        t.update(src_entry=src_entry, target_ref=target_ref, dst_bbox=dst_bbox, op=op_data)
        if len(dst_bbox) < 4 or dst_bbox[2] <= 0 or dst_bbox[3] <= 0:
            t['skipped'] = 'bbox'; traces.append(t); continue

        patch = _match_layout(read_image_lossless(bank.resolve_path(src_entry.patch_path)), out_img)
        roi_src = read_image_lossless(bank.resolve_path(src_entry.roi_mask_path))
        roi_src = (_gray(roi_src) > 0).astype(np.uint8) * 255
        src_roi = src_entry.roi_xywh
        src_bw = max(1.0, float(src_entry.bbox_xywh[2])); src_bh = max(1.0, float(src_entry.bbox_xywh[3]))
        src_cx = (src_entry.bbox_xywh[0] - src_roi[0]) + src_bw / 2.0
        src_cy = (src_entry.bbox_xywh[1] - src_roi[1]) + src_bh / 2.0
        dst_cx = dst_bbox[0] + dst_bbox[2] / 2.0; dst_cy = dst_bbox[1] + dst_bbox[3] / 2.0
        scale_jitter = float(op_data.get('scale_jitter', 1.0))
        sx = (dst_bbox[2] / src_bw) * scale_jitter; sy = (dst_bbox[3] / src_bh) * scale_jitter
        M = compute_affine_matrix((src_cx, src_cy), (dst_cx, dst_cy), 0.0, float(op_data.get('rotate_jitter', 0.0)),
                                  sx, sy, mirror=bool(op_data.get('mirror', False)))
        warped_patch = warp_image(patch, M, (w, h))
        warped_roi = warp_mask(roi_src, M, (w, h))
        valid = warp_mask(np.full(patch.shape[:2], 255, dtype=np.uint8), M, (w, h))
        t.update(patch=patch, roi_src=roi_src, M=M, sx=sx, sy=sy, warped_raw=warped_patch.copy(), warped_roi=warped_roi, valid=valid)
        if not np.any(warped_roi):
            t['skipped'] = 'empty_roi'; traces.append(t); continue

        intensity_cfg = op_data.get('intensity') or {}
        mode = intensity_cfg.get('mode', 'meanstd') if isinstance(intensity_cfg, dict) else 'meanstd'
        ring = compute_ring_mask(warped_roi, ring_width_px=15)
        t.update(ring=ring, intensity_mode=mode, a=None, b=None)
        if mode != 'none' and isinstance(intensity_cfg, dict) and ('a' in intensity_cfg or 'lut' in intensity_cfg):
            warped_patch = apply_intensity_match(warped_patch, intensity_cfg)
        elif mode == 'meanstd':
            src_px = _gray(warped_patch)[cv2.bitwise_and(ring, valid) > 0].astype(np.float64)
            dst_px = _gray(out_img)[ring > 0].astype(np.float64)
            t.update(src_ring_px=src_px, dst_ring_px=dst_px)
            if src_px.size and dst_px.size:
                if src_px.std() < 1.0 or dst_px.std() < 1.0:
                    a = 1.0
                else:
                    a = float(np.clip(dst_px.std() / src_px.std(), 0.8, 1.25))
                b = float(dst_px.mean() - a * src_px.mean())
                warped_patch = apply_intensity_match(warped_patch, {'mode': 'meanstd', 'a': a, 'b': b})
                t.update(a=a, b=b, a_raw=float(dst_px.std() / max(src_px.std(), 1e-6)))
        elif mode == 'histogram':
            params = compute_intensity_match_params(_gray(warped_patch), _gray(out_img), cv2.bitwise_and(ring, valid), ring, mode='histogram')
            warped_patch = apply_intensity_match(warped_patch, params)
        t['warped_matched'] = warped_patch.copy()
        if t.get('src_ring_px') is not None:
            t['src_ring_px_after'] = _gray(warped_patch)[cv2.bitwise_and(ring, valid) > 0].astype(np.float64)

        inpaint_cfg = op_data.get('inpaint', {})
        t['inpaint_mask'] = None
        if not isinstance(inpaint_cfg, dict) or inpaint_cfg.get('enabled', True):
            grow = max(3, int(round(0.04 * dst_bbox[2])))
            k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * grow + 1, 2 * grow + 1))
            tooth_mask_dst = _target_tooth_mask(target_ref, h, w)
            target_mask = cv2.dilate(tooth_mask_dst, k)
            radius = inpaint_cfg.get('radius', 5) if isinstance(inpaint_cfg, dict) else 5
            # inpaint_target_tooth nới thêm 5x5 trước khi gọi cv2.inpaint: ghi lại đúng vùng đó
            inpaint_region = cv2.dilate(target_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
            out_img = inpaint_target_tooth(out_img, target_mask, radius=radius)
            t.update(tooth_mask_dst=tooth_mask_dst, inpaint_mask=inpaint_region, grow=grow, radius=radius)
        t['after_inpaint'] = out_img.copy()

        paste_mask = cv2.bitwise_and(warped_roi, valid)
        blend_mode = op_data.get('blend_mode', 'core_preserving')
        fs = float(op_data.get('feather_sigma', 5.0)); ce = int(op_data.get('core_erode_px', 6))
        out_img = blend_images(warped_patch, out_img, paste_mask, mode=blend_mode, feather_sigma=fs, core_erode_px=ce)
        kk = max(1, ce * 2 + 1)
        core = cv2.erode(paste_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kk, kk)))
        kf = int(fs * 4 + 1) | 1
        alpha = cv2.GaussianBlur(paste_mask.astype(np.float32) / 255.0, (kf, kf), fs)
        alpha_eff = np.where(core > 0, 1.0, alpha)
        seam = float(compute_seam_score(out_img, paste_mask))
        t.update(paste_mask=paste_mask, core=core, alpha=alpha, alpha_eff=alpha_eff, blend_mode=blend_mode,
                 feather_sigma=fs, core_erode_px=ce, after_blend=out_img.copy(), seam=seam)

        op = SwapOp(op=op_data.get('op', 'swap'), source_entry_id=op_data['source_entry_id'], target_image_id=rec['target_image_id'],
                    target_fdi=op_data['target_fdi'], target_tooth_ref=target_ref, mirror=op_data.get('mirror', False))
        out_anns = update_annotations_for_swap(out_anns, op, src_entry, M, w, h)
        t['anns_after'] = [dict(a) for a in out_anns]
        traces.append(t)
    return out_img, out_anns, traces

def candidate_funnel(rec, op_data):
    # Tái hiện các bộ lọc của generate_swap_plan cho răng đích đã biết (không cần RNG)
    tgt = op_data['target_fdi']; bbox = op_data['target_tooth_ref']['bbox']
    pool = [e for e in bank.entries if e.image_id != rec['target_image_id']]
    steps = [('Toàn bộ bank', len(bank.entries)), ('Khác ảnh đích', len(pool))]
    if tooth_number(tgt) != 8:
        pool = [e for e in pool if e.roi_class != 'impacted']
    steps.append(('Luật răng mọc ngầm', len(pool)))
    matched = [(e, is_valid_swap_pair(e.fdi, tgt, allow_mirror=True)[1]) for e in pool if is_valid_swap_pair(e.fdi, tgt, allow_mirror=True)[0]]
    steps.append((f'Khớp FDI {tgt} (cùng/gương)', len(matched)))
    scaled = [(e, m) for e, m in matched if check_scale_rule(e.bbox_xywh, bbox, 0.75, 1.33)]
    steps.append(('Tỉ lệ 0,75–1,33', len(scaled)))
    cnt = Counter(e.roi_class for e, _ in scaled)
    wts = {c: (1.0 / n) ** 0.5 for c, n in cnt.items()}
    tot = sum(wts[c] * n for c, n in cnt.items())
    prob = {ROI_NAME[c]: wts[c] * n / tot for c, n in cnt.items()} if tot else {}
    return {'steps': steps, 'class_counts': {ROI_NAME[c]: n for c, n in cnt.items()}, 'class_prob': prob,
            'mirror_candidates': sum(1 for _, m in scaled if m)}

def reference_output(rec):
    loader = lambda iid: (load_image(iid), [dict(a) for a in ANNS[iid]])
    img, anns, meta = execute(Recipe.from_dict(rec), loader, bank)
    return img, meta

TRACES = {}
for ri, oi in SELECTED:
    rec = RECIPES[ri]
    final, final_anns, traces = trace_recipe(rec)
    ref, meta = reference_output(rec)
    same_exec = bool(np.array_equal(final, ref))
    syn_name = f"syn_{rec['target_image_id']}_{rec['rng_key'][-1]}.png"
    syn_diff = None
    if syn_name in IMG:
        syn = read_image_lossless(IMG[syn_name])
        syn_diff = int(np.abs(syn.astype(np.int32) - final.astype(np.int32)).max()) if syn.shape == final.shape else -1
    if not same_exec:
        raise AssertionError(f'{rec["recipe_id"]}: bản chạy lại khác execute() — dừng để không lưu ảnh sai')
    TRACES[(ri, oi)] = {'traces': traces, 'final': final, 'final_anns': final_anns, 'same_exec': same_exec,
                        'syn_name': syn_name, 'syn_max_abs_diff': syn_diff, 'funnel': candidate_funnel(rec, rec['ops'][oi])}
    print(f"{rec['recipe_id']} op {oi}: khớp execute()={same_exec} | so với {syn_name}: max|Δ|={syn_diff}")
""")

    md(r"""## 🖼️ Cell 8: Vẽ ảnh từng bước cho mỗi cặp

Mỗi cặp có một thư mục `pairs/pair_XX/` chứa các ảnh riêng lẻ (đánh số theo bước) và một ảnh ghép `steps.png`. Vùng cắt (crop) giống nhau ở mọi bước để dễ so sánh.""")
    code(r"""def crop_window(t, h, w, margin=0.6):
    boxes = [t['dst_bbox']]
    ys, xs = np.where(t['paste_mask'] > 0)
    if len(xs):
        boxes.append([xs.min(), ys.min(), xs.max() - xs.min(), ys.max() - ys.min()])
    x1 = min(b[0] for b in boxes); y1 = min(b[1] for b in boxes)
    x2 = max(b[0] + b[2] for b in boxes); y2 = max(b[1] + b[3] for b in boxes)
    mx, my = (x2 - x1) * margin, (y2 - y1) * margin
    s = max(x2 - x1 + 2 * mx, y2 - y1 + 2 * my)   # khung vuông
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    X1, Y1 = int(max(0, cx - s / 2)), int(max(0, cy - s / 2))
    X2, Y2 = int(min(w, cx + s / 2)), int(min(h, cy + s / 2))
    return X1, Y1, X2, Y2

def cr(a, win):
    X1, Y1, X2, Y2 = win
    return a[Y1:Y2, X1:X2]

def upscale(img, target=520):
    hh, ww = img.shape[:2]
    f = target / max(hh, ww)
    if f <= 1:
        return img
    interp = cv2.INTER_NEAREST if img.dtype == np.uint8 and img.ndim == 2 and set(np.unique(img)) <= {0, 255} else cv2.INTER_CUBIC
    return cv2.resize(img, (int(ww * f), int(hh * f)), interpolation=interp)

def save(path, img):
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), cv2.cvtColor(img, cv2.COLOR_RGB2BGR) if img.ndim == 3 else img)

def draw_anns(img, anns, color, offset=(0, 0), scale=1.0, label=True, th=2):
    for a in anns:
        x, y, bw, bh = a['bbox']
        x, y = (x - offset[0]) * scale, (y - offset[1]) * scale
        cv2.rectangle(img, (int(x), int(y)), (int(x + bw * scale), int(y + bh * scale)), color, th)
        if label:
            cv2.putText(img, f"{a.get('fdi')} {CAT[a['category_id']][:4]}", (int(x), max(12, int(y) - 4)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv2.LINE_AA)
    return img

def full_with_box(img, anns, hl_fdi=None, poly_color=YELLOW, hl_color=RED, maxw=1600, rect=None):
    vis = rgb(img)
    for a in anns:
        c = hl_color if a.get('fdi') == hl_fdi else poly_color
        for p in a.get('segmentation') or []:
            cv2.polylines(vis, [np.asarray(p, dtype=np.int32).reshape(-1, 2)], True, c, 4 if c == hl_color else 2)
        x, y = int(a['bbox'][0]), int(a['bbox'][1])
        cv2.putText(vis, str(a.get('fdi')), (x, max(30, y - 8)), cv2.FONT_HERSHEY_SIMPLEX, 1.1, c, 3, cv2.LINE_AA)
    if rect is not None:
        cv2.rectangle(vis, (rect[0], rect[1]), (rect[2], rect[3]), CYAN, 4)
    f = maxw / vis.shape[1]
    return cv2.resize(vis, (maxw, int(vis.shape[0] * f)), interpolation=cv2.INTER_AREA) if f < 1 else vis

def blend_color(base, mask, color, a=0.45):
    out = base.copy()
    m = mask > 0
    out[m] = ((1 - a) * out[m] + a * np.array(color)).astype(np.uint8)
    return out

ROWS = []
for n, (ri, oi) in enumerate(SELECTED, 1):
    rec = RECIPES[ri]; T = TRACES[(ri, oi)]; t = T['traces'][oi]
    if t['skipped']:
        print('bỏ qua', rec['recipe_id'], oi, t['skipped']); continue
    e = t['src_entry']; op = t['op']
    d = OUT / 'pairs' / f'pair_{n:02d}'
    h, w = t['before'].shape[:2]
    win = crop_window(t, h, w)
    P = {}   # tên bước -> ảnh RGB

    # Bước 1: ảnh đích toàn cảnh, răng đích viền đỏ
    P['01_target_full'] = full_with_box(t['before'], t['anns_before'], hl_fdi=op['target_fdi'], rect=win)
    # Bước 2: ảnh nguồn toàn cảnh, răng nguồn viền xanh lá, khung cắt bank
    src_img = load_image(e.image_id)
    rx, ry, rw, rh = e.roi_xywh
    P['02_source_full'] = full_with_box(src_img, ANNS[e.image_id], hl_fdi=e.fdi, hl_color=GREEN, rect=(rx, ry, rx + rw, ry + rh))
    # Bước 3: patch trong bank với mask răng (vàng), ROI (xanh lá), vành 15 px (xanh dương)
    tm, rm = bank_masks(e)
    pv = rgb(t['patch']); pv = blend_color(pv, compute_ring_mask(rm, 15), CYAN, 0.2)
    contour(pv, tm, YELLOW); contour(pv, rm, GREEN)
    P['03_bank_patch'] = upscale(pv, 420)
    # Bước 4: răng đích trước khi thay (crop) + vùng sẽ xoá
    tv = rgb(cr(t['before'], win)); contour(tv, cr(t['tooth_mask_dst'], win), RED)
    if t['inpaint_mask'] is not None:
        contour(tv, cr(t['inpaint_mask'], win), ORANGE, 1)
    P['04_target_crop'] = upscale(tv)
    # Bước 5: patch sau biến đổi affine, đặt lên ảnh đích (chưa khớp cường độ)
    wv = rgb(cr(t['before'], win)) // 3
    vm = cr(t['valid'], win) > 0
    wv[vm] = rgb(cr(t['warped_raw'], win))[vm]
    contour(wv, cr(t['warped_roi'], win), GREEN); contour(wv, cr(t['tooth_mask_dst'], win), RED, 1)
    P['05_warped'] = upscale(wv)
    # Bước 6: khớp cường độ — vành 15 px dùng để đo, trước / sau
    iv_b = rgb(cr(t['warped_raw'], win)); iv_a = rgb(cr(t['warped_matched'], win))
    for iv in (iv_b, iv_a):
        iv[:] = blend_color(iv, cr(cv2.bitwise_and(t['ring'], t['valid']), win), CYAN, 0.2)
        contour(iv, cr(t['warped_roi'], win), GREEN, 1)
    P['06a_intensity_before'] = upscale(iv_b); P['06b_intensity_after'] = upscale(iv_a)
    # Bước 7: xoá răng đích bằng inpainting (Telea)
    inv = rgb(cr(t['after_inpaint'], win))
    if t['inpaint_mask'] is not None:
        contour(inv, cr(t['inpaint_mask'], win), ORANGE, 1)
    P['07_inpainted'] = upscale(inv)
    # Bước 8: mặt nạ hoà trộn — lõi giữ nguyên (xanh lá), vành feather (cam), alpha hiệu dụng
    base = rgb(cr(t['after_inpaint'], win))
    band = cv2.subtract(t['paste_mask'], t['core'])
    mv = blend_color(blend_color(base, cr(t['core'], win), GREEN, 0.5), cr(band, win), ORANGE, 0.6)
    P['08a_blend_masks'] = upscale(mv)
    P['08b_alpha'] = upscale(cv2.applyColorMap((cr(t['alpha_eff'], win) * 255).astype(np.uint8), cv2.COLORMAP_VIRIDIS)[:, :, ::-1].copy())
    # Bước 9: kết quả sau hoà trộn
    P['09_blended'] = upscale(rgb(cr(t['after_blend'], win)))
    # Bước 10: seam score — độ lớn gradient, biên (đỏ), vành trong (vàng) / ngoài (xanh dương) 3 px
    g = gray(t['after_blend']).astype(np.float32)
    G = np.abs(cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)) + np.abs(cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3))
    Gc = cr(G, win); Gv = np.clip(Gc / (np.percentile(Gc, 99) + 1e-6) * 255, 0, 255).astype(np.uint8)
    sv = cv2.cvtColor(Gv, cv2.COLOR_GRAY2RGB)
    M_ = t['paste_mask']; k1 = np.ones((3, 3), np.uint8); k3 = np.ones((7, 7), np.uint8)
    boundary = cv2.bitwise_xor(cv2.dilate(M_, k1), cv2.erode(M_, k1))
    sv = blend_color(sv, cr(cv2.subtract(M_, cv2.erode(M_, k3)), win), YELLOW, 0.35)
    sv = blend_color(sv, cr(cv2.subtract(cv2.dilate(M_, k3), M_), win), CYAN, 0.35)
    sv = blend_color(sv, cr(boundary, win), RED, 0.8)
    P['10_seam'] = upscale(sv)
    # Bước 11: nhãn — bỏ nhãn cũ của răng đích (đỏ), thêm nhãn mới của răng dán vào (xanh lá)
    X1, Y1 = win[0], win[1]
    lv = rgb(cr(t['after_blend'], win)); f = 520 / max(lv.shape[:2]); lv = upscale(lv)
    old = [a for a in t['anns_before'] if a.get('fdi') == op['target_fdi']]
    new = [a for a in t['anns_after'] if a.get('fdi') == op['target_fdi'] and a.get('synthetic')]
    draw_anns(lv, old, RED, (X1, Y1), f if f > 1 else 1.0); draw_anns(lv, new, GREEN, (X1, Y1), f if f > 1 else 1.0)
    P['11_labels'] = lv
    # Bước 12: toàn cảnh trước / sau
    P['12a_full_before'] = full_with_box(T['traces'][0]['before'], [], rect=win)
    P['12b_full_after'] = full_with_box(T['final'], [], rect=win)
    for k, v in P.items():
        save(d / f'{k}.png', v)

    # Ảnh ghép tất cả các bước
    titles = {
        '01_target_full': f'1. Ảnh đích, răng {op["target_fdi"]} (đỏ)', '02_source_full': f'2. Ảnh nguồn, răng {e.fdi} (xanh)',
        '03_bank_patch': f'3. Bank: {ROI_NAME[e.roi_class]}\nmask (vàng), ROI (xanh), vành (lam)',
        '04_target_crop': '4. Răng đích + vùng sẽ xoá (cam)',
        '05_warped': f'5. Affine: s=({t["sx"]:.2f},{t["sy"]:.2f}) {"lật ngang" if op["mirror"] else "không lật"}, xoay {op["rotate_jitter"]:+.1f}°',
        '06a_intensity_before': '6a. Trước khớp cường độ', '06b_intensity_after': f'6b. Sau: a={t["a"]:.3f}, b={t["b"]:+.1f}' if t['a'] is not None else '6b. Sau khớp cường độ',
        '07_inpainted': f'7. Inpaint Telea (r={t.get("radius")})', '08a_blend_masks': f'8a. Lõi (xanh) / vành feather (cam), co {t["core_erode_px"]} px',
        '08b_alpha': f'8b. Alpha hiệu dụng (σ={t["feather_sigma"]:g})', '09_blended': '9. Kết quả hoà trộn',
        '10_seam': f'10. Gradient, seam = {t["seam"]:.3f}', '11_labels': '11. Nhãn cũ (đỏ) → nhãn mới (xanh)',
    }
    order = list(titles)
    fig, axes = plt.subplots(3, 5, figsize=(25, 15.5))
    for ax in axes.ravel():
        ax.axis('off')
    for ax, k in zip(axes.ravel(), order):
        ax.imshow(P[k]); ax.set_title(titles[k], fontsize=11)
    ax = axes.ravel()[len(order)]
    fn = T['funnel']
    ax.barh([s for s, _ in fn['steps']][::-1], [v for _, v in fn['steps']][::-1], color='tab:blue')
    for i, (_, v) in enumerate(fn['steps'][::-1]):
        ax.text(v, i, f' {v}', va='center', fontsize=9)
    ax.set_title('Lọc ứng viên răng nguồn', fontsize=11); ax.axis('on')
    ax = axes.ravel()[len(order) + 1]; ax.axis('on')
    if fn['class_prob']:
        ks = list(fn['class_prob']); ax.bar(range(len(ks)), [fn['class_prob'][k] for k in ks], color='tab:orange')
        ax.set_xticks(range(len(ks))); ax.set_xticklabels([f'{k}\n(n={fn["class_counts"][k]})' for k in ks], fontsize=8)
        ax.set_title('Xác suất chọn theo lớp ∝ n·(1/n)^0,5', fontsize=11)
    fig.suptitle(f'Cặp {n:02d} — {rec["recipe_id"]}, thao tác {oi}: {e.entry_id} ({ROI_NAME[e.roi_class]}) → răng {op["target_fdi"]} '
                 f'của ảnh {rec["target_image_id"]}', fontsize=14)
    plt.tight_layout(); plt.savefig(d / 'steps.png', dpi=90); plt.close()

    # Histogram cường độ trên vành trước/sau khớp
    if t.get('src_ring_px') is not None and t['a'] is not None:
        plt.figure(figsize=(6, 3.4))
        bins = np.linspace(0, 255, 52)
        plt.hist(t['dst_ring_px'], bins=bins, alpha=.55, density=True, label='vành quanh răng đích')
        plt.hist(t['src_ring_px'], bins=bins, alpha=.55, density=True, label='vành răng nguồn (trước)')
        plt.hist(t['src_ring_px_after'], bins=bins, histtype='step', lw=2, density=True, color='k', label='vành răng nguồn (sau)')
        plt.legend(fontsize=8); plt.xlabel('Cường độ'); plt.title(f'Khớp mean/std: a={t["a"]:.3f}, b={t["b"]:+.1f}')
        plt.tight_layout(); plt.savefig(d / '06c_intensity_hist.png', dpi=130); plt.close()

    target_classes = sorted({CAT[a['category_id']] for a in t['anns_before'] if a.get('fdi') == op['target_fdi']})
    row = {'pair': n, 'recipe_id': rec['recipe_id'], 'op_index': oi, 'target_image_id': rec['target_image_id'],
           'target_fdi': op['target_fdi'], 'target_classes': '; '.join(target_classes),
           'source_entry': e.entry_id, 'source_fdi': e.fdi, 'source_class': ROI_NAME[e.roi_class],
           'source_labels': '; '.join(e.labels), 'mirror': bool(op['mirror']), 'scale_x': round(t['sx'], 4), 'scale_y': round(t['sy'], 4),
           'scale_jitter': round(op['scale_jitter'], 4), 'rotate_jitter_deg': round(op['rotate_jitter'], 3),
           'gain_a': None if t['a'] is None else round(t['a'], 4), 'gain_a_unclipped': None if t.get('a_raw') is None else round(t['a_raw'], 4),
           'offset_b': None if t['b'] is None else round(t['b'], 2), 'inpaint_grow_px': t.get('grow'), 'inpaint_radius': t.get('radius'),
           'paste_area_px': int(np.count_nonzero(t['paste_mask'])), 'core_area_px': int(np.count_nonzero(t['core'])),
           'seam_score': round(t['seam'], 4), 'new_labels': len(new), 'old_labels': len(old),
           'match_execute': T['same_exec'], 'syn_file': T['syn_name'], 'syn_max_abs_diff': T['syn_max_abs_diff'],
           'candidates': ' > '.join(f'{s}: {v}' for s, v in fn['steps']), 'class_prob': json.dumps({k: round(v, 3) for k, v in fn['class_prob'].items()}, ensure_ascii=False)}
    ROWS.append(row)
    (d / 'info.json').write_text(json.dumps(row, indent=2, ensure_ascii=False), encoding='utf-8')
    print(f'cặp {n:02d}: {e.entry_id} → {op["target_fdi"]} | seam {t["seam"]:.3f} | a={row["gain_a"]} b={row["offset_b"]}')

import csv
with open(OUT / 'pairs.csv', 'w', newline='', encoding='utf-8') as f:
    wcsv = csv.DictWriter(f, fieldnames=list(ROWS[0].keys())); wcsv.writeheader(); wcsv.writerows(ROWS)
print('Đã lưu', len(ROWS), 'cặp vào', OUT / 'pairs')
""")

    md(r"""## 🧪 Cell 9: So sánh các chế độ hoà trộn trên cùng một thao tác

Dùng đúng đầu vào của bước 9 (patch đã khớp cường độ, ảnh đã inpaint, cùng mask), chỉ đổi `mode`. Đo **seam score** (mép) và **độ lệch trung bình trong lõi** so với patch nguồn (lõi càng lệch thì dấu hiệu bệnh càng bị thay đổi).""")
    code(r"""MODES = ['hard', 'feather', 'poisson_normal', 'core_preserving']
blend_rows = []
demo = [k for k in SELECTED if not TRACES[k]['traces'][k[1]]['skipped']][:N_BLEND_DEMO]
for di, (ri, oi) in enumerate(demo, 1):
    t = TRACES[(ri, oi)]['traces'][oi]
    h, w = t['before'].shape[:2]; win = crop_window(t, h, w, margin=0.35)
    core = t['core'] > 0
    fig, axes = plt.subplots(1, len(MODES), figsize=(5 * len(MODES), 5.4))
    for ax, m in zip(axes, MODES):
        res = blend_images(t['warped_matched'], t['after_inpaint'], t['paste_mask'], mode=m,
                           feather_sigma=t['feather_sigma'], core_erode_px=t['core_erode_px'])
        seam = float(compute_seam_score(res, t['paste_mask']))
        core_dev = float(np.abs(gray(res).astype(np.float32)[core] - gray(t['warped_matched']).astype(np.float32)[core]).mean())
        blend_rows.append({'demo': di, 'recipe_id': RECIPES[ri]['recipe_id'], 'op_index': oi, 'mode': m,
                           'seam_score': round(seam, 4), 'core_mean_abs_dev': round(core_dev, 3)})
        save(OUT / 'blend_modes' / f'demo_{di:02d}_{m}.png', upscale(rgb(cr(res, win))))
        ax.imshow(upscale(rgb(cr(res, win)))); ax.axis('off')
        ax.set_title(f'{m}\nseam {seam:.3f} | lệch lõi {core_dev:.2f}', fontsize=11)
    plt.tight_layout(); plt.savefig(OUT / 'blend_modes' / f'demo_{di:02d}.png', dpi=100); plt.close()
with open(OUT / 'blend_modes' / 'blend_modes.csv', 'w', newline='', encoding='utf-8') as f:
    wcsv = csv.DictWriter(f, fieldnames=list(blend_rows[0].keys())); wcsv.writeheader(); wcsv.writerows(blend_rows)
for r in blend_rows:
    print(r)
""")

    md("## 🗂️ Cell 10: Ảnh tổng quan K cặp và đóng gói")
    code(r"""cols = 4
rows_n = int(np.ceil(len(ROWS) / cols))
fig, axes = plt.subplots(rows_n, cols * 2, figsize=(cols * 2 * 2.6, rows_n * 2.9))
axes = np.atleast_2d(axes)
for ax in axes.ravel():
    ax.axis('off')
for i, row in enumerate(ROWS):
    d = OUT / 'pairs' / f'pair_{row["pair"]:02d}'
    r_, c_ = divmod(i, cols)
    for j, (k, lab) in enumerate([('04_target_crop', 'trước'), ('09_blended', 'sau')]):
        im = cv2.cvtColor(cv2.imread(str(d / f'{k}.png')), cv2.COLOR_BGR2RGB)
        ax = axes[r_, 2 * c_ + j]; ax.imshow(im)
        ax.set_title(f'#{row["pair"]:02d} {lab}: ' + (f'{row["target_fdi"]}' if j == 0 else f'{row["source_class"][:10]}'), fontsize=8)
plt.tight_layout(); plt.savefig(OUT / 'pairs_overview.png', dpi=110); plt.close()

summary = {'code_commit': commit, 'dataset': str(DS_ROOT), 'k_pairs': len(ROWS), 'seed': SEED,
           'all_match_execute': all(r['match_execute'] for r in ROWS),
           'syn_max_abs_diff': max((r['syn_max_abs_diff'] or 0) for r in ROWS) if ROWS else None,
           'minutes': round((time.time() - T_START) / 60, 1)}
(OUT / 'summary.json').write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding='utf-8')
print(json.dumps(summary, indent=2, ensure_ascii=False))

zip_path = OUT.parent / 'viz_pipeline.zip'
if zip_path.exists():
    zip_path.unlink()
with zipfile.ZipFile(zip_path, 'w', zipfile.ZIP_DEFLATED) as z:
    for p in sorted(OUT.rglob('*')):
        if p.is_file():
            z.write(p, p.relative_to(OUT.parent))
print(f'✅ {zip_path} ({zip_path.stat().st_size / 1e6:.1f} MB, {sum(1 for p in OUT.rglob("*") if p.is_file())} file)')
""")
    return cells


def create_notebook():
    nb = {
        "cells": build_cells(),
        "metadata": {
            "kaggle": {"accelerator": "none", "isInternetEnabled": True, "isGpuEnabled": False,
                       "language": "python", "sourceType": "notebook"},
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python"},
        },
        "nbformat": 4,
        "nbformat_minor": 4,
    }
    out_file = Path(__file__).resolve().parent.parent / "notebooks" / "08_kaggle_visualize_augment_pipeline.ipynb"
    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_text(json.dumps(nb, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Generated notebook at: {out_file}")


if __name__ == "__main__":
    create_notebook()
