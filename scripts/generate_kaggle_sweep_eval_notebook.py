"""
Generates notebooks/10_kaggle_evaluate_augment_sweep.ipynb

Evaluates the domain_aug variants produced by notebook 09 (dataset `dentex_v3_sweep`, dentex_v3_augmented layout). It follows the template of notebook 08: replays
real recipes with the same step-by-step tracer (taken verbatim from notebook 08's generator and checked pixel
by pixel against recipe.execute), and adds measurements that tie each design choice to a property of dental
panoramic radiographs: anatomy (FDI / tooth type / distortion), boundary realism (seam score against the same
curve on the unmodified image), exposure (intensity step and shift), lesion preservation inside the tooth
(core correlation), removal of the replaced tooth (residual contour) and class balance. Every variant is compared
with `default` at two levels: the candidate pool (every training image gets one candidate; paired test when the swap
operations are identical) and the images actually selected into each variant's domain_aug branch. All outputs go into one zip.
"""

import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def trace_source_from_nb08():
    """The trace_recipe function of notebook 08, unchanged."""
    spec = importlib.util.spec_from_file_location("gen08", ROOT / "scripts" / "generate_kaggle_viz_notebook.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    src = next("".join(c["source"]) for c in mod.build_cells() if c["cell_type"] == "code" and "def trace_recipe" in "".join(c["source"]))
    start = src.index("from dentex_bench.augment.recipe import")
    end = src.index("def candidate_funnel")
    return src[start:end].rstrip() + "\n"


def build_cells():
    cells = []

    def md(text):
        cells.append({"cell_type": "markdown", "metadata": {}, "source": [line + "\n" for line in text.strip().split("\n")]})

    def code(text):
        cells.append({"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [],
                      "source": [line + "\n" for line in text.strip().split("\n")]})

    md(r"""# 🦷 DENTEX v3: Đánh giá các bộ dữ liệu augmented của notebook 09

Notebook này **không sinh dữ liệu mới và không train**. Nó đọc dataset `dentex_v3_sweep` (Output của notebook 09: ảnh `no_aug`, tooth bank, và với mỗi biến thể là mọi ứng viên kèm recipe + các ảnh được chọn vào nhánh `domain_aug`), chạy lại các thao tác hoán đổi răng bằng đúng hàm truy vết của notebook 08, và đo xem mỗi lựa chọn trong pipeline có hợp với **phim X-quang toàn cảnh** hay không. Mọi biến thể được so với `default` (= nhánh `domain_aug` của `dentex_v3_augmented` đã dùng để train).

Đo ở **hai mức**:
* **ứng viên** (`candidates`): cùng `N_EVAL_IMAGES` ảnh train cho mọi biến thể, mỗi ảnh một ứng viên. Đo *cơ chế ghép*; biến thể chỉ đổi cách ghép có đúng cùng cặp răng với `default` nên so ghép cặp.
* **ảnh được chọn** (`selected`): tối đa `N_EVAL_SELECTED` ảnh thật sự nằm trong nhánh `domain_aug` của biến thể (sau QC seam và chọn theo điểm hiếm). Đo *dữ liệu đem đi train*; đây là mức dùng cho các biến thể `qc_off`, `select_random`, `ops_*`, `class_power_*`.

### Câu hỏi và chỉ số
| Câu hỏi về phim X-quang răng | Chỉ số (mỗi thao tác) | Tốt khi |
|---|---|---|
| Răng dán vào có đúng giải phẫu? | `same_type` (cùng nhóm răng cửa/nanh/tiền hàm/hàm), `same_jaw`, `aspect_dev` = \|ln(s_x/s_y)\| (méo), `scale_dev` = \|ln √(s_x·s_y)\| | cùng loại 100 %, méo nhỏ |
| Mép ghép có giống ranh giới thật? | `seam` trên ảnh kết quả và `seam_nat` = **cùng đường cong** trên ảnh trước khi ghép; `seam_dev` = \|ln(seam/seam_nat)\| | `seam_dev` nhỏ |
| Độ sáng có hợp phim đích (độ phơi sáng khác nhau giữa các phim)? | `step_dev`: chênh sáng hai bên mép (vành 5 px) so với ảnh gốc; `shift` = \|chênh sáng trung bình vùng dán\| / độ lệch chuẩn nền | nhỏ |
| Dấu hiệu bệnh bên trong răng có được giữ? | `core_ncc`: tương quan giữa lõi răng sau ghép và răng nguồn **trước** khớp cường độ (không đổi khi chỉnh sáng tuyến tính); `core_mad`: lệch tuyệt đối với răng nguồn đã khớp cường độ | `core_ncc` ≈ 1, `core_mad` ≈ 0 |
| Răng cũ có bị xoá hết (không có viền kép)? | `ghost`: năng lượng gradient trên dải viền răng cũ (±2 px) mà răng mới không che, chia cho ảnh gốc; chỉ có khi răng mới nhỏ hơn hoặc lệch so với răng cũ | < 1 (viền cũ đã mất) |
| Kết cấu (nhiễu, độ nét) có như phim thật? | `tex_std`, `tex_grad`, `tex_lap`: tỉ lệ độ lệch chuẩn, gradient và phương sai Laplacian của vùng dán so với chính vùng đó trên ảnh gốc; `tex_dev` = trung bình \|ln tỉ lệ\| | `tex_dev` nhỏ |
| Nhãn mới có khớp răng mới? | `label_iou`: IoU giữa hộp nhãn mới và hộp răng nguồn sau biến đổi | ≈ 1 |
| Lớp hiếm có được bổ sung? | tỉ lệ từng lớp trong `train_sweep_<biến thể>.json` (no_aug + basic_aug + domain_aug), entropy chuẩn hoá | cân bằng hơn no_aug + basic_aug |

So sánh với `default`: nếu biến thể có **cùng thao tác** (cùng răng nguồn, răng đích) thì dùng kiểm định ghép cặp Wilcoxon, ngược lại dùng Mann–Whitney. p được hiệu chỉnh Holm trên các biến thể. Khoảng tin cậy 95 % của trung vị lấy bằng bootstrap.

### Cách chạy trên Kaggle
1. *Add Input*: dataset tạo từ Output của notebook 09 (`dentex_v3_sweep`, thư mục Kaggle đã giải nén hoặc file `dentex_v3_sweep.zip`).
2. *Settings*: Accelerator = **None**; *Internet* = **On**.
3. *Save & Run All*. Thời gian tỉ lệ với `N_EVAL_IMAGES` × số biến thể (khoảng 1–2 giờ với mặc định). Kết quả: `/kaggle/working/eval_sweep.zip`.""")

    md("## ⚙️ Cell 1: Cấu hình")
    code(r"""DATA_ROOT = '/kaggle/input'          # Output của notebook 09
OUTPUT_ROOT = '/kaggle/working'
WORK_DIR = '/tmp/dentex_eval'
REPO_URL = 'https://github.com/tmanhococ/dentex-benchmark.git'
BRANCH = 'main'

N_EVAL_IMAGES = 100        # mức ứng viên: số ảnh train dùng để đo (cùng một tập ảnh cho mọi biến thể)
N_EVAL_SELECTED = 100      # mức ảnh được chọn: tối đa số ảnh domain_aug của mỗi biến thể được đo
SEED = 42                  # chọn ảnh, bootstrap
CHECK_EXECUTE = 3          # số recipe mỗi biến thể được so từng pixel với recipe.execute()
CHECK_STORED = 2           # số ảnh domain_aug mỗi biến thể được so từng pixel với ảnh đã lưu trong dataset
N_VIS_IMAGES = 4           # số ảnh dùng cho hình so sánh giữa các biến thể
N_BOOT = 1000              # số lần bootstrap
VARIANTS_TO_EVAL = None    # vd ['default', 'blend_hard']; None = mọi biến thể trong manifest
""")

    md("## 💻 Cell 2: Môi trường, mã nguồn (cần Internet = On)")
    code(r"""import os, sys, json, time, shutil, socket, subprocess, zipfile, csv
from pathlib import Path
from collections import Counter, defaultdict

T_START = time.time()
IN_KAGGLE = Path('/kaggle/working').is_dir()

def internet_ok(host='github.com', port=443, timeout=5):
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
    REPO_DIR = Path('.').resolve()
if str(REPO_DIR) not in sys.path:
    sys.path.insert(0, str(REPO_DIR))
commit = subprocess.run(['git', '-C', str(REPO_DIR), 'rev-parse', '--short', 'HEAD'], capture_output=True, text=True).stdout.strip()
print('Mã nguồn:', REPO_DIR, '| commit:', commit or '(không phải git repo)')

import numpy as np
import cv2
cv2.setNumThreads(0)
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
try:
    from scipy.stats import wilcoxon, mannwhitneyu
except ImportError:
    wilcoxon = mannwhitneyu = None
    print('⚠️ Không có scipy: bỏ qua kiểm định thống kê')
from tqdm import tqdm

OUT = Path(OUTPUT_ROOT) / 'eval_sweep'
if OUT.exists():
    shutil.rmtree(OUT)
for d in ['figures', 'examples', 'steps']:
    (OUT / d).mkdir(parents=True)
WORK = Path(WORK_DIR)
WORK.mkdir(parents=True, exist_ok=True)
""")

    md(r"""## 🔍 Cell 3: Nạp dataset `dentex_v3_sweep`: manifest, ứng viên + recipe của mọi biến thể, ảnh no_aug, tooth bank

Dùng thư mục Kaggle đã giải nén; nếu chỉ có `dentex_v3_sweep.zip` thì giải nén vào `WORK_DIR`.""")
    code(r"""from dentex_bench.augment.bank import ToothBank
from dentex_bench.augment.io_utils import read_image_lossless
from dentex_bench.data.parser import normalize_category_name

def find_ds(root):
    hits = sorted((m.parent.parent.parent for m in Path(root).rglob('manifest.json')
                   if m.parent.name == 'sweep' and m.parent.parent.name == 'metadata'), key=lambda d: (len(d.parts), str(d)))
    return hits[0] if hits else None

DS = find_ds(DATA_ROOT)
if DS is None:
    zips = [z for z in Path(DATA_ROOT).rglob('*.zip') if 'sweep' in z.name]
    if not zips:
        raise FileNotFoundError(f'Không thấy dataset của notebook 09 (metadata/sweep/manifest.json) hay dentex_v3_sweep.zip trong {DATA_ROOT}.')
    extract_to = WORK / 'sweep'
    if find_ds(extract_to) is None:
        print('Giải nén', zips[0], '→', extract_to)
        zipfile.ZipFile(zips[0]).extractall(extract_to)
    DS = find_ds(extract_to)
SW = DS / 'metadata' / 'sweep'
MANIFEST = json.loads((SW / 'manifest.json').read_text(encoding='utf-8'))
print('Dataset:', DS, '| commit notebook 09:', MANIFEST.get('code_commit'), '| default trùng dataset đầu vào:', MANIFEST.get('default_matches_input'))

train = json.loads((SW / 'instances_train_no_aug.json').read_text(encoding='utf-8'))   # COCO của repo (category_id 1..4 + fdi)
bank = ToothBank.load(next((DS / 'metadata' / 'tooth_bank').rglob('bank_index.jsonl')).parent)
IMG = {p.name: p for p in (DS / 'train_images' / 'no_aug').glob('*.png')}
IMG_INFO = {im['id']: im for im in train['images']}
ANNS = defaultdict(list)
for a in train['annotations']:
    ANNS[a['image_id']].append(a)

NAMES = [n for n in MANIFEST['variants'] if (SW / n / 'candidates.jsonl').is_file() and (VARIANTS_TO_EVAL is None or n in VARIANTS_TO_EVAL)]
if 'default' not in NAMES:
    raise ValueError('Cần biến thể default để so sánh')
NAMES = ['default'] + [n for n in NAMES if n != 'default']
VINFO = {n: json.loads((SW / n / 'variant.json').read_text(encoding='utf-8')) for n in NAMES}
CANDS = {n: [json.loads(l) for l in (SW / n / 'candidates.jsonl').read_text(encoding='utf-8').splitlines() if l.strip()] for n in NAMES}
RECIPES = {n: [c['recipe'] for c in CANDS[n] if c.get('recipe')] for n in NAMES}            # mọi ứng viên có recipe
SELECTED = {n: {c['recipe']['recipe_id']: c['file_name'] for c in CANDS[n] if c.get('selected')} for n in NAMES}  # recipe_id -> ảnh trong dataset
GROUP = {n: VINFO[n]['group'] for n in NAMES}
GROUPS = list(dict.fromkeys(GROUP[n] for n in NAMES))
print(f"{len(train['images'])} ảnh no_aug | bank {len(bank.entries)} răng")
for n in NAMES:
    print(f"  {n:15s} {GROUP[n]:13s} {len(RECIPES[n]):5d} ứng viên có recipe | {len(SELECTED[n]):4d} ảnh được chọn | {VINFO[n]['export']}")

CAT = {1: 'Caries', 2: 'Deep Caries', 3: 'Periapical Lesion', 4: 'Impacted Tooth'}
ROI_NAME = {'caries': 'Caries', 'deep_caries': 'Deep Caries', 'periapical': 'Periapical Lesion', 'impacted': 'Impacted Tooth'}

def load_image(image_id):
    name = IMG_INFO[image_id]['file_name']
    p = IMG.get(Path(name).name)
    if p is None:
        raise FileNotFoundError(f'Ảnh {name} (id {image_id}) không có trong {DS / "train_images" / "no_aug"}')
    return read_image_lossless(p)

def rgb(img):
    if img.ndim == 2:
        return cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
    return img[:, :, :3].copy() if img.shape[2] >= 3 else cv2.cvtColor(img[:, :, 0], cv2.COLOR_GRAY2RGB)

def gray(img):
    if img.ndim == 2:
        return img
    return img[:, :, 0] if img.shape[2] == 1 else cv2.cvtColor(img[:, :, :3], cv2.COLOR_RGB2GRAY)
""")

    md(r"""## 📊 Cell 4: Thống kê trên **toàn bộ** recipe của mỗi biến thể

Không cần ảnh: giải phẫu của từng cặp răng (cùng số FDI, đối xứng, cùng nhóm răng, cùng hàm) và độ méo, trên **mọi ứng viên**; phân bố lớp của tập train mà biến thể tạo ra (`train_sweep_<biến thể>.json` = no_aug + basic_aug + domain_aug của biến thể; biến thể chỉ lưu recipe thì ước lượng từ recipe của ảnh được chọn).""")
    code(r"""from dentex_bench.augment.fdi import tooth_number, quadrant

def tooth_type(fdi):
    t = tooth_number(fdi)
    return 'cửa' if t <= 2 else 'nanh' if t == 3 else 'tiền hàm' if t <= 5 else 'hàm'

def fdi_relation(src, dst):
    if src == dst:
        return 'cùng số FDI'
    if tooth_number(src) == tooth_number(dst):
        return 'đối xứng' if (quadrant(src) in (1, 2)) == (quadrant(dst) in (1, 2)) else 'cùng số, khác hàm'
    return 'cùng nhóm răng' if tooth_type(src) == tooth_type(dst) else 'khác nhóm răng'

def native_counts(js):
    # Đếm nhãn theo lớp trong file nhãn schema DENTEX (category_id_3 0-based, tên trong categories_3)
    m = {c['id']: normalize_category_name(c['name']) for c in js['categories_3']}
    return Counter(CAT[m[a['category_id_3']]] for a in js['annotations'])

load_ds = lambda n: json.loads((DS / n).read_text(encoding='utf-8'))
orig_counts = native_counts(load_ds('train_no_aug.json')) + native_counts(load_ds('train_basic_aug.json'))   # train khi không có domain_aug
POP, POP_OPS = {}, []
for n in NAMES:
    rel, est = Counter(), Counter(orig_counts)
    for r in RECIPES[n]:
        sel = r['recipe_id'] in SELECTED[n]
        labels = Counter(CAT[a['category_id']] for a in ANNS[r['target_image_id']])
        for oi, op in enumerate(r['ops']):
            e = bank.get(op['source_entry_id'])
            b = op['target_tooth_ref']['bbox']
            sx = b[2] / max(1.0, e.bbox_xywh[2]) * op['scale_jitter']
            sy = b[3] / max(1.0, e.bbox_xywh[3]) * op['scale_jitter']
            rl = fdi_relation(e.fdi, op['target_fdi'])
            rel[rl] += 1
            POP_OPS.append({'variant': n, 'recipe_id': r['recipe_id'], 'selected': sel, 'op_index': oi, 'source_fdi': e.fdi, 'target_fdi': op['target_fdi'],
                            'relation': rl, 'same_type': tooth_type(e.fdi) == tooth_type(op['target_fdi']),
                            'same_jaw': (quadrant(e.fdi) in (1, 2)) == (quadrant(op['target_fdi']) in (1, 2)),
                            'mirror': bool(op['mirror']), 'source_class': ROI_NAME[e.roi_class],
                            'aspect_dev': abs(np.log(sx / sy)), 'scale_dev': abs(np.log(np.sqrt(sx * sy)))})
            labels -= Counter(CAT[a['category_id']] for a in ANNS[r['target_image_id']] if a.get('fdi') == op['target_fdi'])
            labels += Counter(CAT[a['category_id']] for a in e.annotations)
        if sel:
            est += labels
    exact = (DS / f'train_sweep_{n}.json').is_file()
    final_counts = native_counts(load_ds(f'train_sweep_{n}.json')) if exact else est
    ops = [o for o in POP_OPS if o['variant'] == n]
    p = np.array([final_counts[c] for c in CAT.values()], dtype=float); p = p / p.sum()
    POP[n] = {
        'candidates_with_recipe': len(RECIPES[n]), 'ops': len(ops), 'selected': len(SELECTED[n]),
        'selected_ops': sum(1 for o in ops if o['selected']),
        'pct_same_type': 100 * np.mean([o['same_type'] for o in ops]) if ops else np.nan,
        'pct_same_jaw': 100 * np.mean([o['same_jaw'] for o in ops]) if ops else np.nan,
        'pct_mirror': 100 * np.mean([o['mirror'] for o in ops]) if ops else np.nan,
        'aspect_dev_median': float(np.median([o['aspect_dev'] for o in ops])) if ops else np.nan,
        'aspect_dev_p90': float(np.percentile([o['aspect_dev'] for o in ops], 90)) if ops else np.nan,
        'scale_dev_median': float(np.median([o['scale_dev'] for o in ops])) if ops else np.nan,
        'class_counts_exact': exact,
        'class_entropy': float(-(p[p > 0] * np.log(p[p > 0])).sum() / np.log(len(CAT))),
        **{f'share_{c}': round(100 * final_counts[c] / sum(final_counts.values()), 2) for c in CAT.values()},
        **{f'rel_{k}': v for k, v in rel.items()},
    }
p0 = np.array([orig_counts[c] for c in CAT.values()], dtype=float); p0 /= p0.sum()
ORIG_ENTROPY = float(-(p0[p0 > 0] * np.log(p0[p0 > 0])).sum() / np.log(len(CAT)))

with open(OUT / 'recipe_ops.csv', 'w', newline='', encoding='utf-8') as f:
    w = csv.DictWriter(f, fieldnames=list(POP_OPS[0].keys())); w.writeheader(); w.writerows(POP_OPS)
pop_rows = [{'variant': n, 'group': GROUP[n], **{k: (round(v, 4) if isinstance(v, float) else v) for k, v in POP[n].items()}} for n in NAMES]
keys = list(dict.fromkeys(k for r in pop_rows for k in r))
with open(OUT / 'recipe_stats.csv', 'w', newline='', encoding='utf-8') as f:
    w = csv.DictWriter(f, fieldnames=keys, restval=0); w.writeheader(); w.writerows(pop_rows)
print(f"no_aug + basic_aug: {dict(orig_counts)} | entropy lớp {ORIG_ENTROPY:.3f}")
for r in pop_rows:
    print(f"{r['variant']:15s} thao tác {r['ops']:5d} | chọn {r['selected']:4d} ảnh | cùng nhóm răng {r['pct_same_type']:5.1f}% | méo (trung vị) {r['aspect_dev_median']:.3f} | "
          f"Periapical {r['share_Periapical Lesion']:5.2f}% | entropy {r['class_entropy']:.3f}")

COLORS = {g: c for g, c in zip(GROUPS, plt.cm.tab10.colors)}
xs = np.arange(len(NAMES))
fig, axes = plt.subplots(2, 2, figsize=(20, 11))
rels = ['cùng số FDI', 'đối xứng', 'cùng số, khác hàm', 'cùng nhóm răng', 'khác nhóm răng']
bottom = np.zeros(len(NAMES))
for k in rels:
    vals = np.array([100 * POP[n].get(f'rel_{k}', 0) / max(1, POP[n]['ops']) for n in NAMES])
    axes[0, 0].bar(xs, vals, bottom=bottom, label=k); bottom += vals
axes[0, 0].set_title('Quan hệ răng nguồn → răng đích (% thao tác, mọi ứng viên)'); axes[0, 0].legend(fontsize=8)
data = [[o['aspect_dev'] for o in POP_OPS if o['variant'] == n] or [0] for n in NAMES]
bp = axes[0, 1].boxplot(data, showfliers=False, patch_artist=True)
for patch, n in zip(bp['boxes'], NAMES):
    patch.set_facecolor(COLORS[GROUP[n]])
axes[0, 1].set_title('Độ méo |ln(s_x/s_y)| của răng dán vào'); axes[0, 1].set_xticks(xs + 1)
bottom = np.zeros(len(NAMES) + 1)
for c in CAT.values():
    vals = np.array([100 * p0[list(CAT.values()).index(c)]] + [POP[n][f'share_{c}'] for n in NAMES])
    axes[1, 0].bar(np.arange(len(NAMES) + 1), vals, bottom=bottom, label=c); bottom += vals
axes[1, 0].set_xticks(np.arange(len(NAMES) + 1)); axes[1, 0].set_xticklabels(['no_aug+basic'] + NAMES, rotation=60, ha='right', fontsize=8)
axes[1, 0].set_title('Tỉ lệ lớp trong train_sweep_<biến thể>.json (%)'); axes[1, 0].legend(fontsize=8)
axes[1, 1].bar(xs, [POP[n]['selected_ops'] for n in NAMES], color=[COLORS[GROUP[n]] for n in NAMES])
axes[1, 1].set_title('Số răng được thay trong các ảnh domain_aug được chọn (= số nhãn ghép)')
for ax in [axes[0, 0], axes[1, 1]]:
    ax.set_xticks(xs); ax.set_xticklabels(NAMES, rotation=60, ha='right', fontsize=8)
axes[0, 1].set_xticklabels(NAMES, rotation=60, ha='right', fontsize=8)
plt.tight_layout(); plt.savefig(OUT / 'figures' / 'population.png', dpi=110); plt.close()
""")

    md(r"""## 🔬 Cell 5: Hàm truy vết (giữ nguyên từ notebook 08) và các chỉ số trên ảnh

`trace_recipe` được chép nguyên văn từ notebook 08: nó làm đúng các bước của `recipe.execute` và giữ lại ảnh trung gian. Các chỉ số được tính trong một khung quanh vùng dán, **so với chính vùng đó trên ảnh trước khi ghép**, nên mỗi thao tác tự có mốc tự nhiên của nó.""")
    code(trace_source_from_nb08() + r"""
from dentex_bench.augment.masks import compute_ring_mask

def sobel_mag(g):
    g = g.astype(np.float32)
    return np.abs(cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)) + np.abs(cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3))

def rings(m, width):
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * width + 1, 2 * width + 1))
    return cv2.subtract(m, cv2.erode(m, k)), cv2.subtract(cv2.dilate(m, k), m)

def ncc(a, b):
    a = a - a.mean(); b = b - b.mean()
    d = np.sqrt((a * a).sum() * (b * b).sum())
    return float((a * b).sum() / d) if d > 0 else np.nan

def safe_ratio(a, b):
    return float(a / b) if b > 1e-6 else np.nan

def box_iou(a, b):
    ax2, ay2, bx2, by2 = a[0] + a[2], a[1] + a[3], b[0] + b[2], b[1] + b[3]
    iw, ih = max(0.0, min(ax2, bx2) - max(a[0], b[0])), max(0.0, min(ay2, by2) - max(a[1], b[1]))
    inter = iw * ih
    union = a[2] * a[3] + b[2] * b[3] - inter
    return inter / union if union > 0 else np.nan

def op_metrics(t):
    pm = t['paste_mask']
    h, w = pm.shape
    tm = _target_tooth_mask(t['target_ref'], h, w)
    ys, xs = np.where(cv2.bitwise_or(pm, tm) > 0)
    pad = 40
    y1, y2, x1, x2 = max(0, ys.min() - pad), min(h, ys.max() + pad + 1), max(0, xs.min() - pad), min(w, xs.max() + pad + 1)
    S = lambda a: a[y1:y2, x1:x2]
    B = gray(S(t['before'])).astype(np.float32); A = gray(S(t['after_blend'])).astype(np.float32)
    P, T, core = S(pm), S(tm), S(t['core'])
    raw = gray(S(t['warped_raw'])).astype(np.float32); matched = gray(S(t['warped_matched'])).astype(np.float32)
    m = {}
    m['seam'] = float(compute_seam_score(A.astype(np.uint8), P))
    m['seam_nat'] = float(compute_seam_score(B.astype(np.uint8), P))
    m['seam_dev'] = abs(np.log(max(m['seam'], 1e-3) / max(m['seam_nat'], 1e-3)))
    rin, rout = rings(P, 5)
    step = abs(A[rin > 0].mean() - A[rout > 0].mean()); step_nat = abs(B[rin > 0].mean() - B[rout > 0].mean())
    m['step'], m['step_nat'] = float(step), float(step_nat)
    m['step_dev'] = abs(np.log((step + 1.0) / (step_nat + 1.0)))
    m['shift'] = abs(float(A[P > 0].mean() - B[P > 0].mean())) / (float(B[rout > 0].std()) + 1.0)
    GA, GB = sobel_mag(A), sobel_mag(B)
    LA, LB = cv2.Laplacian(A, cv2.CV_32F), cv2.Laplacian(B, cv2.CV_32F)
    m['tex_std'] = safe_ratio(A[P > 0].std(), B[P > 0].std())
    m['tex_grad'] = safe_ratio(GA[P > 0].mean(), GB[P > 0].mean())
    m['tex_lap'] = safe_ratio(LA[P > 0].var(), LB[P > 0].var())
    m['tex_dev'] = float(np.nanmean([abs(np.log(v)) for v in (m['tex_std'], m['tex_grad'], m['tex_lap']) if v and v > 0])) if any(
        v and v > 0 for v in (m['tex_std'], m['tex_grad'], m['tex_lap'])) else np.nan
    if np.count_nonzero(core) > 20:
        m['core_ncc'] = ncc(A[core > 0], raw[core > 0])
        m['core_mad'] = float(np.abs(A[core > 0] - matched[core > 0]).mean())
    else:
        m['core_ncc'] = m['core_mad'] = np.nan
    # Dải viền của răng cũ (±2 px quanh đường viền) mà răng mới không che: còn cạnh ở đây = viền kép
    k5 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    R = cv2.bitwise_and(cv2.subtract(cv2.dilate(T, k5), cv2.erode(T, k5)), cv2.bitwise_not(P))
    m['ghost'] = safe_ratio(GA[R > 0].mean(), GB[R > 0].mean()) if np.count_nonzero(R) > 20 else np.nan
    m['ghost_px'] = int(np.count_nonzero(R))
    # Nhãn: hộp bao các nhãn mới của răng đích so với hộp răng nguồn sau biến đổi
    new = [a for a in t['anns_after'] if a.get('fdi') == t['op']['target_fdi'] and a.get('synthetic')]
    src_tm = (gray(read_image_lossless(bank.resolve_path(t['src_entry'].mask_path))) > 0).astype(np.uint8) * 255
    wt = warp_mask(src_tm, t['M'], (w, h))
    if new and np.any(wt):
        bx = [min(a['bbox'][0] for a in new), min(a['bbox'][1] for a in new)]
        bx += [max(a['bbox'][0] + a['bbox'][2] for a in new) - bx[0], max(a['bbox'][1] + a['bbox'][3] for a in new) - bx[1]]
        yy, xx = np.where(wt > 0)
        m['label_iou'] = box_iou(bx, [xx.min(), yy.min(), xx.max() - xx.min() + 1, yy.max() - yy.min() + 1])
    else:
        m['label_iou'] = np.nan
    m['new_labels'] = len(new)
    m['window'] = (x1, y1, x2, y2)
    return m
""")

    md(r"""## 🧪 Cell 6: Đo trên cùng một tập ảnh cho mọi biến thể

* Mức **ứng viên**: chọn ngẫu nhiên `N_EVAL_IMAGES` ảnh train (cố định theo `SEED`), lấy ứng viên `rec_<ảnh>_0` của các ảnh đó ở mọi biến thể.
* Mức **ảnh được chọn**: lấy ngẫu nhiên tối đa `N_EVAL_SELECTED` ảnh trong nhánh `domain_aug` của từng biến thể.

Mỗi recipe được chạy lại bằng `trace_recipe`; vài recipe được so từng pixel với `execute()` và với ảnh đã lưu trong `train_images/<thư mục domain_aug của biến thể>/` (sai một pixel là dừng).""")
    code(r"""rng = np.random.default_rng(SEED)
all_ids = sorted(IMG_INFO)
EVAL_IDS = sorted(int(i) for i in rng.choice(all_ids, size=min(N_EVAL_IMAGES, len(all_ids)), replace=False))
VIS_IDS = [i for i in EVAL_IDS if any(r['recipe_id'] == f'rec_{i}_0' for r in RECIPES['default'])][:N_VIS_IMAGES]

def reference_output(rec):
    loader = lambda iid: (load_image(iid), [dict(a) for a in ANNS[iid]])
    img, anns, meta = execute(Recipe.from_dict(rec), loader, bank)
    return img

def stored_synthetic(name, rec):
    # Ảnh domain_aug mà notebook 09 lưu vào dataset (chỉ có với ảnh được chọn của biến thể xuất đủ ảnh)
    folder, fn = VINFO[name].get('folder'), SELECTED[name].get(rec['recipe_id'])
    p = DS / 'train_images' / folder / fn if folder and fn else None
    return read_image_lossless(p) if p is not None and p.is_file() else None

ROWS, CHECKS, VIS, STEPS = [], [], defaultdict(dict), {}
for n in NAMES:
    by_id = {r['recipe_id']: r for r in RECIPES[n]}
    in_eval = {f'rec_{i}_0' for i in EVAL_IDS if f'rec_{i}_0' in by_id}
    sel_ids = sorted(SELECTED[n])
    pick = set(np.random.default_rng([SEED, 1]).choice(len(sel_ids), size=min(N_EVAL_SELECTED, len(sel_ids)), replace=False).tolist()) if sel_ids else set()
    in_sel = {r for k, r in enumerate(sel_ids) if k in pick}
    recs = [by_id[i] for i in sorted(in_eval | in_sel, key=lambda x: (x not in in_eval, x))]
    n_exec = n_stored = 0
    for k, rec in enumerate(tqdm(recs, desc=n, file=sys.stdout, mininterval=20, ncols=100)):
        final, final_anns, traces = trace_recipe(rec)
        if k < CHECK_EXECUTE:
            if not np.array_equal(final, reference_output(rec)):
                raise AssertionError(f'{n} {rec["recipe_id"]}: bản chạy lại khác execute() — dừng để không báo số sai')
            n_exec += 1
        if n_stored < CHECK_STORED and rec['recipe_id'] in SELECTED[n]:
            syn = stored_synthetic(n, rec)
            if syn is not None:
                diff = int(np.abs(syn.astype(np.int32) - final.astype(np.int32)).max()) if syn.shape == final.shape else -1
                CHECKS.append({'variant': n, 'recipe_id': rec['recipe_id'], 'check': 'stored_domain_aug', 'max_abs_diff': diff})
                if diff != 0:
                    raise AssertionError(f'{n} {rec["recipe_id"]}: ảnh tái lập khác ảnh trong dataset (max|Δ|={diff})')
                n_stored += 1
        for oi, t in enumerate(traces):
            if t['skipped']:
                continue
            m = op_metrics(t)
            op = t['op']
            ROWS.append({'variant': n, 'group': GROUP[n], 'recipe_id': rec['recipe_id'], 'target_image_id': rec['target_image_id'],
                         'in_eval': rec['recipe_id'] in in_eval, 'selected': rec['recipe_id'] in SELECTED[n],
                         'op_index': oi, 'target_fdi': op['target_fdi'], 'source_entry': op['source_entry_id'],
                         'source_class': ROI_NAME[t['src_entry'].roi_class], 'mirror': bool(op['mirror']),
                         'blend_mode': t.get('blend_mode'), 'intensity_mode': t.get('intensity_mode'),
                         'pair_key': f"{rec['target_image_id']}|{oi}|{op['source_entry_id']}|{op['target_fdi']}|{int(bool(op['mirror']))}",
                         **{k2: v for k2, v in m.items() if k2 != 'window'}})
            if oi == 0 and rec['target_image_id'] in VIS_IDS and rec['recipe_id'] in in_eval:
                x1, y1, x2, y2 = m['window']
                VIS[rec['target_image_id']][n] = {'after': rgb(t['after_blend'])[y1:y2, x1:x2].copy(),
                                                  'before': rgb(t['before'])[y1:y2, x1:x2].copy(), 'fdi': op['target_fdi'],
                                                  'src': t['src_entry'].entry_id, 'cls': ROI_NAME[t['src_entry'].roi_class]}
                if rec['target_image_id'] == VIS_IDS[0]:
                    STEPS[n] = {k2: rgb(t[k2])[y1:y2, x1:x2].copy() for k2 in ['before', 'warped_raw', 'warped_matched', 'after_inpaint', 'after_blend']}
                    STEPS[n]['fdi'] = op['target_fdi']
    CHECKS.append({'variant': n, 'check': 'execute', 'recipes_checked': n_exec, 'recipes_evaluated': len(recs),
                   'candidates_evaluated': len(in_eval), 'selected_evaluated': len(in_sel), 'stored_checked': n_stored})
    print(f'{n}: {len(in_eval)} ứng viên + {len(in_sel)} ảnh được chọn ({len(recs)} recipe), {sum(1 for r in ROWS if r["variant"] == n)} thao tác | '
          f'khớp execute() {n_exec}/{min(CHECK_EXECUTE, len(recs))} | khớp ảnh đã lưu {n_stored}')

METRIC_KEYS = ['seam', 'seam_nat', 'seam_dev', 'step', 'step_nat', 'step_dev', 'shift', 'tex_std', 'tex_grad', 'tex_lap', 'tex_dev',
               'core_ncc', 'core_mad', 'ghost', 'label_iou']
with open(OUT / 'per_op_metrics.csv', 'w', newline='', encoding='utf-8') as f:
    w = csv.DictWriter(f, fieldnames=list(ROWS[0].keys())); w.writeheader()
    for r in ROWS:
        w.writerow({k: (round(v, 5) if isinstance(v, float) else v) for k, v in r.items()})
(OUT / 'verification.json').write_text(json.dumps(CHECKS, indent=2, ensure_ascii=False), encoding='utf-8')
print(f'{len(ROWS)} thao tác được đo | {(time.time() - T_START) / 60:.1f} phút')
""")

    md(r"""## 📈 Cell 7: So sánh từng biến thể với `default`

`better` cho biết hướng tốt của chỉ số. Mỗi chỉ số được so ở hai mức (`scope`): `candidates` (cùng tập ảnh, mọi ứng viên) và `selected` (ảnh thật sự trong nhánh domain_aug). Nếu hai biến thể có cùng thao tác (cùng `pair_key`) thì so ghép cặp, nếu không thì so hai mẫu độc lập. Kết luận chỉ là **"tốt hơn" / "kém hơn"** khi p (đã hiệu chỉnh Holm trên các biến thể) < 0,05; còn lại là **"≈"**.""")
    code(r"""BETTER = {'seam_dev': 'lower', 'step_dev': 'lower', 'shift': 'lower', 'tex_dev': 'lower', 'core_ncc': 'higher', 'core_mad': 'lower',
          'ghost': 'lower', 'label_iou': 'higher'}
LABEL = {'seam_dev': 'Mép ghép lệch so với ảnh gốc', 'step_dev': 'Chênh sáng ở mép', 'shift': 'Lệch độ sáng vùng dán',
         'tex_dev': 'Kết cấu lệch so với ảnh gốc', 'core_ncc': 'Giữ cấu trúc lõi (tổn thương)', 'core_mad': 'Lõi bị thay đổi',
         'ghost': 'Viền răng cũ còn sót', 'label_iou': 'Nhãn khớp răng mới'}

SCOPES = {'candidates': 'in_eval', 'selected': 'selected'}

def vals(n, k, scope):
    f = SCOPES[scope]
    return np.array([r[k] for r in ROWS if r['variant'] == n and r[f] and r[k] is not None and np.isfinite(r[k])], dtype=float)

def boot_ci(x):
    if len(x) < 3:
        return (np.nan, np.nan)
    b = np.random.default_rng(SEED).choice(x, size=(N_BOOT, len(x)), replace=True)
    return tuple(np.percentile(np.median(b, axis=1), [2.5, 97.5]))

def compare(n, k, scope):
    if wilcoxon is None:
        return np.nan, 'none', 0
    f = SCOPES[scope]
    a = {r['pair_key']: r[k] for r in ROWS if r['variant'] == 'default' and r[f] and np.isfinite(r[k])}
    b = {r['pair_key']: r[k] for r in ROWS if r['variant'] == n and r[f] and np.isfinite(r[k])}
    common = sorted(set(a) & set(b))
    if len(common) >= 0.8 * max(len(a), len(b)) and len(common) >= 5:
        d = np.array([b[c] - a[c] for c in common])
        if np.allclose(d, 0):
            return 1.0, 'paired', len(common)
        return float(wilcoxon(d).pvalue), 'paired', len(common)
    x, y = vals('default', k, scope), vals(n, k, scope)
    if len(x) < 5 or len(y) < 5:
        return np.nan, 'too_few', 0
    return float(mannwhitneyu(x, y).pvalue), 'independent', min(len(x), len(y))

def holm(ps):
    idx = [i for i, p in enumerate(ps) if np.isfinite(p)]
    order = sorted(idx, key=lambda i: ps[i])
    out, run = [np.nan] * len(ps), 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (len(order) - rank) * ps[i]))
        out[i] = run
    return out

SUMMARY = []
for scope in SCOPES:
    for k in BETTER:
        others = [n for n in NAMES if n != 'default']
        tests = [compare(n, k, scope) for n in others]
        padj = dict(zip(others, holm([t[0] for t in tests])))
        tinfo = dict(zip(others, tests))
        d0 = vals('default', k, scope)
        d_med = float(np.median(d0)) if len(d0) else np.nan
        for n in NAMES:
            x = vals(n, k, scope)
            med = float(np.median(x)) if len(x) else np.nan
            lo, hi = boot_ci(x)
            row = {'scope': scope, 'variant': n, 'group': GROUP[n], 'metric': k, 'better': BETTER[k], 'n': len(x), 'median': med,
                   'ci_low': lo, 'ci_high': hi, 'default_median': d_med, 'test': '', 'n_test': '', 'p': np.nan, 'p_holm': np.nan, 'verdict': 'mốc'}
            if n != 'default':
                p, kind, nt = tinfo[n]
                row.update(test=kind, n_test=nt, p=p, p_holm=padj[n])
                if np.isfinite(padj[n]) and padj[n] < 0.05 and np.isfinite(med) and np.isfinite(d_med) and med != d_med:
                    good = (med < d_med) if BETTER[k] == 'lower' else (med > d_med)
                    row['verdict'] = 'tốt hơn' if good else 'kém hơn'
                else:
                    row['verdict'] = '≈'
            SUMMARY.append(row)
with open(OUT / 'variant_summary.csv', 'w', newline='', encoding='utf-8') as f:
    w = csv.DictWriter(f, fieldnames=list(SUMMARY[0].keys())); w.writeheader()
    for r in SUMMARY:
        w.writerow({k: (round(v, 5) if isinstance(v, float) else v) for k, v in r.items()})

# Bảng điểm cho từng mức: hàng = biến thể, cột = chỉ số; màu = trung vị chuẩn hoá theo default (xanh = tốt hơn), chữ = kết luận
metrics = list(BETTER)
for scope in SCOPES:
    mat = np.full((len(NAMES), len(metrics)), np.nan)
    txt = [[''] * len(metrics) for _ in NAMES]
    for r in SUMMARY:
        if r['scope'] != scope:
            continue
        i, j = NAMES.index(r['variant']), metrics.index(r['metric'])
        if np.isfinite(r['median']) and np.isfinite(r['default_median']):
            rel = (r['median'] - r['default_median']) / (abs(r['default_median']) + 1e-6)
            mat[i, j] = np.clip(-rel if r['better'] == 'lower' else rel, -1, 1)
        txt[i][j] = {'tốt hơn': '▲', 'kém hơn': '▼', '≈': '≈', 'mốc': '•'}[r['verdict']] + (f"\n{r['median']:.3g}" if np.isfinite(r['median']) else '')
    fig, ax = plt.subplots(figsize=(1.7 * len(metrics) + 3, 0.5 * len(NAMES) + 2))
    ax.imshow(mat, cmap='RdYlGn', vmin=-1, vmax=1, aspect='auto')
    for i in range(len(NAMES)):
        for j in range(len(metrics)):
            ax.text(j, i, txt[i][j], ha='center', va='center', fontsize=7)
    ax.set_xticks(range(len(metrics))); ax.set_xticklabels([LABEL[m] for m in metrics], rotation=25, ha='right', fontsize=8)
    ax.set_yticks(range(len(NAMES))); ax.set_yticklabels([f'{n} ({GROUP[n]})' for n in NAMES], fontsize=8)
    ax.set_title(f'[{scope}] So với default: ▲ tốt hơn, ▼ kém hơn (p Holm < 0,05), ≈ không khác; số = trung vị')
    plt.tight_layout(); plt.savefig(OUT / 'figures' / f'scorecard_{scope}.png', dpi=120); plt.close()

# Phân bố từng chỉ số theo biến thể (mức ứng viên)
fig, axes = plt.subplots(len(metrics), 1, figsize=(max(12, 0.7 * len(NAMES)), 3.2 * len(metrics)))
for ax, k in zip(axes, metrics):
    data = [vals(n, k, 'candidates') if len(vals(n, k, 'candidates')) else np.array([np.nan]) for n in NAMES]
    bp = ax.boxplot(data, showfliers=False, patch_artist=True)
    for patch, n in zip(bp['boxes'], NAMES):
        patch.set_facecolor(COLORS[GROUP[n]])
    ax.axhline(np.nanmedian(data[0]), color='k', ls=':', lw=1)
    ax.set_title(f"{LABEL[k]} ({k}, {'thấp' if BETTER[k] == 'lower' else 'cao'} hơn là tốt) — mức ứng viên", fontsize=10)
    ax.set_xticklabels(NAMES, rotation=45, ha='right', fontsize=8)
plt.tight_layout(); plt.savefig(OUT / 'figures' / 'metrics_boxplots.png', dpi=100); plt.close()

for scope in SCOPES:
    print(f'--- {scope}')
    for n in NAMES[1:]:
        v = {r['metric']: r['verdict'] for r in SUMMARY if r['variant'] == n and r['scope'] == scope}
        print(f"{n:15s} " + ' | '.join(f"{k}: {v[k]}" for k in metrics))
""")

    md(r"""## 🖼️ Cell 8: Hình so sánh giữa các biến thể

- `examples/<nhóm>.png`: mỗi hàng là một ảnh, mỗi cột là một biến thể trong nhóm (cột đầu là ảnh gốc, cột hai là `default`), cắt quanh răng bị thay đầu tiên.
- `steps/steps_by_variant.png`: theo khuôn notebook 08, các bước (trước → affine → khớp cường độ → inpaint → hoà trộn) của **cùng một ảnh** ở mọi biến thể, để thấy biến thể khác nhau ở bước nào.""")
    code(r"""def upscale(img, target=300):
    f = target / max(img.shape[:2])
    return cv2.resize(img, (int(img.shape[1] * f), int(img.shape[0] * f)), interpolation=cv2.INTER_CUBIC) if f > 1 else img

for g in GROUPS:
    cols = ['default'] + [n for n in NAMES if GROUP[n] == g and n != 'default']
    rows_ = [i for i in VIS_IDS if 'default' in VIS[i]]
    if not rows_:
        continue
    fig, axes = plt.subplots(len(rows_), len(cols) + 1, figsize=(3.2 * (len(cols) + 1), 3.4 * len(rows_)))
    axes = np.atleast_2d(axes)
    for r_, iid in enumerate(rows_):
        axes[r_, 0].imshow(upscale(VIS[iid]['default']['before'])); axes[r_, 0].set_title(f"ảnh {iid}: trước (răng {VIS[iid]['default']['fdi']})", fontsize=8)
        for c_, n in enumerate(cols, 1):
            ax = axes[r_, c_]
            if n in VIS[iid]:
                v = VIS[iid][n]
                ax.imshow(upscale(v['after'])); ax.set_title(f"{n}\nrăng {v['fdi']} ← {v['cls']}", fontsize=8)
        for ax in axes[r_]:
            ax.axis('off')
    fig.suptitle(f'Nhóm {g}', fontsize=13)
    plt.tight_layout(); plt.savefig(OUT / 'examples' / f"{g.replace(' ', '_').replace(',', '')}.png", dpi=100); plt.close()

step_names = [('before', 'Trước'), ('warped_raw', 'Sau affine'), ('warped_matched', 'Sau khớp cường độ'),
              ('after_inpaint', 'Sau inpaint'), ('after_blend', 'Kết quả')]
if STEPS:
    vs = [n for n in NAMES if n in STEPS]
    fig, axes = plt.subplots(len(vs), len(step_names), figsize=(3.0 * len(step_names), 3.0 * len(vs)))
    axes = np.atleast_2d(axes)
    for i, n in enumerate(vs):
        for j, (k, lab) in enumerate(step_names):
            axes[i, j].imshow(upscale(STEPS[n][k], 260)); axes[i, j].axis('off')
            axes[i, j].set_title(f'{n}: {lab}' if j == 0 else lab, fontsize=8)
    fig.suptitle(f'Ảnh {VIS_IDS[0]}: từng bước ở mọi biến thể', fontsize=13)
    plt.tight_layout(); plt.savefig(OUT / 'steps' / 'steps_by_variant.png', dpi=90); plt.close()
print('Đã lưu hình vào', OUT / 'examples', 'và', OUT / 'steps')
""")

    md(r"""## 🧾 Cell 9: Bảng lý do chọn tham số, báo cáo và đóng gói

`parameter_rationale.csv` / `findings.md` ghép lý do của từng biến thể (từ notebook 09) với kết quả đo được. Văn bản chỉ chép số liệu và kết luận thống kê; phần diễn giải để người viết báo cáo tự viết.""")
    code(r"""verdict = {(r['scope'], r['variant'], r['metric']): r for r in SUMMARY}
rat_rows = []
for n in NAMES:
    row = {'variant': n, 'group': GROUP[n], 'change': json.dumps(VINFO[n]['change'], ensure_ascii=False), 'why': VINFO[n]['why'],
           'export': VINFO[n]['export'], 'train_json': VINFO[n].get('train_json'), 'selected': POP[n]['selected'],
           'synthetic_labels': POP[n]['selected_ops'], 'pct_same_type': round(POP[n]['pct_same_type'], 2),
           'aspect_dev_median': round(POP[n]['aspect_dev_median'], 4), 'class_entropy': round(POP[n]['class_entropy'], 4)}
    for scope in SCOPES:
        for k in BETTER:
            r = verdict[(scope, n, k)]
            row[f'{scope}:{k}'] = r['verdict'] if n != 'default' else (f"{r['median']:.4g}" if np.isfinite(r['median']) else '')
    rat_rows.append(row)
with open(OUT / 'parameter_rationale.csv', 'w', newline='', encoding='utf-8') as f:
    w = csv.DictWriter(f, fieldnames=list(rat_rows[0].keys())); w.writeheader(); w.writerows(rat_rows)

lines = [f'# Đánh giá các biến thể augment (notebook 10)', '',
         f"Code commit `{commit}` | notebook 09 commit `{MANIFEST.get('code_commit')}` | {len(EVAL_IDS)} ảnh mức ứng viên | {len(ROWS)} thao tác | "
         f"default trùng nhánh domain_aug của dataset đầu vào: {MANIFEST.get('default_matches_input')}", '',
         f'no_aug + basic_aug: entropy lớp {ORIG_ENTROPY:.3f}, ' + ', '.join(f'{c} {100 * p0[i]:.1f}%' for i, c in enumerate(CAT.values())), '']
for g in GROUPS:
    lines.append(f'## {g}')
    for n in [x for x in NAMES if GROUP[x] == g]:
        lines.append(f"### `{n}` — {json.dumps(VINFO[n]['change'], ensure_ascii=False)}")
        lines.append(f"{VINFO[n]['why']}")
        P_ = POP[n]
        lines.append(f"- Mọi ứng viên: {P_['ops']} thao tác trên {P_['candidates_with_recipe']} ảnh; cùng nhóm răng {P_['pct_same_type']:.1f}%; "
                     f"méo trung vị {P_['aspect_dev_median']:.3f} (p90 {P_['aspect_dev_p90']:.3f})")
        lines.append(f"- Nhánh domain_aug: {P_['selected']} ảnh, {P_['selected_ops']} nhãn ghép; train ({VINFO[n].get('train_json') or 'chỉ recipe'}): "
                     f"entropy lớp {P_['class_entropy']:.3f}{'' if P_['class_counts_exact'] else ' (ước lượng)'}, "
                     f"Periapical {P_['share_Periapical Lesion']:.2f}%, Impacted {P_['share_Impacted Tooth']:.2f}%")
        for scope in SCOPES:
            for k in BETTER:
                r = verdict[(scope, n, k)]
                if not r['n']:
                    continue
                s = f"- [{scope}] {LABEL[k]} (`{k}`): trung vị {r['median']:.4g} [CI {r['ci_low']:.4g}–{r['ci_high']:.4g}], n={r['n']}"
                if n != 'default':
                    s += f"; default {r['default_median']:.4g}; {r['test']} p_holm={r['p_holm']:.3g} → **{r['verdict']}**"
                lines.append(s)
        lines.append('')
lines += ['## Ghi chú', '- `seam_dev`, `step_dev`, `tex_dev` so với **chính vùng đó trên ảnh trước khi ghép**, nên 0 nghĩa là giống ảnh gốc.',
          '- `candidates` đo cơ chế ghép trên cùng tập ảnh; `selected` đo đúng các ảnh nằm trong nhánh domain_aug (sau QC seam và chọn theo điểm hiếm).',
          '- Tỉ lệ lớp lấy từ `train_sweep_<biến thể>.json`; biến thể chỉ lưu recipe thì ước lượng từ recipe của ảnh được chọn.',
          '- Các chỉ số này đo **chất lượng dữ liệu**, không phải mAP. Tác dụng lên mô hình cần train lại bằng `train_sweep_<biến thể>.json`.']
(OUT / 'findings.md').write_text('\n'.join(lines), encoding='utf-8')

summary = {'code_commit': commit, 'sweep_commit': MANIFEST.get('code_commit'), 'default_matches_input': MANIFEST.get('default_matches_input'),
           'variants': NAMES, 'eval_images': len(EVAL_IDS),
           'ops_measured': len(ROWS), 'checks': CHECKS, 'minutes': round((time.time() - T_START) / 60, 1)}
(OUT / 'summary.json').write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding='utf-8')

zip_path = OUT.parent / 'eval_sweep.zip'
if zip_path.exists():
    zip_path.unlink()
with zipfile.ZipFile(zip_path, 'w', zipfile.ZIP_DEFLATED) as z:
    for p in sorted(OUT.rglob('*')):
        if p.is_file():
            z.write(p, p.relative_to(OUT.parent))
print('\n'.join(lines[:12]))
print(f'✅ {zip_path} ({zip_path.stat().st_size / 1e6:.1f} MB) | {summary["minutes"]} phút')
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
    out_file = ROOT / "notebooks" / "10_kaggle_evaluate_augment_sweep.ipynb"
    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_text(json.dumps(nb, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Generated notebook at: {out_file}")


if __name__ == "__main__":
    create_notebook()
