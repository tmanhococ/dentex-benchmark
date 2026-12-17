"""
Generates notebooks/09_kaggle_augment_param_sweep.ipynb

Input: the `dentex_v3_augmented` Kaggle dataset (train/val/test split, train branches no_aug / basic_aug /
domain_aug, DENTEX schema). The sweep keeps no_aug, basic_aug, val and test untouched and rebuilds ONLY the
domain_aug (tooth-swap) branch once per parameter variant, with the same candidate -> QC -> rarity selection as the
notebook that built dentex_v3_augmented. Each variant changes one parameter relative to `default`, which is read
from the input's dataset_info.json so that `default` reproduces the domain_aug branch that was trained on.

Output: one zip in the dentex_v3_augmented layout. The default variant fills `train_images/domain_aug/`,
`train.json`, `train_domain_aug.json`; every variant v adds `train_images/domain_aug_<v>/`, `train_sweep_<v>.json`,
`train_domain_aug_<v>.json`, `coco_format/instances_train_sweep_<v>.json` and `metadata/sweep/<v>/` (config,
all candidates with recipes, selected recipes). Notebook 10 evaluates the variants.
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

    md(r"""# 🦷 DENTEX v3 sweep: sinh lại nhánh domain_aug với nhiều bộ tham số

**Mục đích.** Dataset `dentex_v3_augmented` có một nhánh `domain_aug` (tooth swap) sinh bằng **một** bộ tham số. Notebook này trả lời câu hỏi *"vì sao pipeline này hợp với phim X-quang toàn cảnh, và vì sao chọn các tham số đó?"*. Cách làm: sinh lại nhánh `domain_aug` nhiều lần, **mỗi lần chỉ đổi một yếu tố**, mỗi yếu tố gắn với một đặc điểm của phim X-quang răng. Notebook 10 đo và so sánh các biến thể; notebook train (DINO…) train lại bằng file `train_sweep_<biến thể>.json`.

**Giữ nguyên:** `no_aug`, `basic_aug`, `val`, `test` (copy nguyên byte từ dataset đầu vào), cùng tooth bank (dựng lại từ đúng ảnh `no_aug`), cùng cách chọn ảnh như notebook tạo `dentex_v3_augmented`: mỗi ảnh train sinh ứng viên → loại ứng viên có seam score vượt ngưỡng → lấy `N` ứng viên có điểm hiếm cao nhất, tối đa 1 ảnh cho mỗi ảnh gốc. Tham số của `default` được **đọc từ `dataset_info.json`** của dataset đầu vào, nên `default` phải ra đúng nhánh `domain_aug` đã dùng để train; Cell 6 kiểm tra điều này.

### Các biến thể (sửa ở Cell 0)
| Nhóm | Đặc điểm của phim X-quang răng | Biến thể (so với `default`) |
|---|---|---|
| Giải phẫu | Mỗi răng có vị trí và hình dạng cố định theo số FDI; cung răng gần đối xứng trái–phải | `place_random` (bỏ ràng buộc FDI), `no_mirror` (không dùng răng đối xứng), `scale_tight` / `scale_wide` (dải co giãn 0,90–1,11 / 0,50–2,00) |
| Cường độ | Độ phơi sáng và độ dày mô mềm khác nhau giữa các phim | `intensity_none`, `intensity_hist` |
| Hoà trộn | Dấu hiệu bệnh nằm **bên trong** răng (sâu ở thân, tổn thương quanh chóp ở chân), không được làm mờ | `blend_hard`, `blend_feather`, `blend_poisson`, `core_3` / `core_12` |
| Xoá răng cũ | Răng mới không trùng khít răng cũ, viền răng cũ dễ lộ | `no_inpaint` |
| Lượng | Mỗi ảnh ghép thay bao nhiêu răng | `ops_1` / `ops_5` |
| Cân bằng lớp | Periapical và Impacted hiếm | `class_power_0` (không cân bằng), `class_power_05` (mức của notebook 05/06 cũ) |
| Chọn ảnh | QC và ưu tiên lớp hiếm khi chọn ảnh ghép | `qc_off` (không lọc seam score), `select_random` (chọn ngẫu nhiên thay vì theo điểm hiếm) |
| Ngẫu nhiên | Kết luận không được phụ thuộc một lần bốc thăm | `seed_1`, `seed_2` |

### Cách chạy trên Kaggle
1. **Add Input**: dataset `dentex_v3_augmented` (thư mục đã giải nén hoặc file `dentex_v3_augmented.zip`).
2. **Settings**: Accelerator = **None** (CPU); *Internet* = **On** (để clone code).
3. **Save Version → Save & Run All (Commit)**. Mỗi biến thể chạy lại tooth swap cho mọi ảnh train (khoảng 5–15 phút trên 4 nhân), cả notebook vài giờ.

### Output (`/kaggle/working`)
`dentex_v3_sweep.zip` (Kaggle tự giải nén khi tạo Dataset) có **đúng cấu trúc `dentex_v3_augmented`**, thêm ảnh và file nhãn của từng biến thể:
```
train_images/no_aug, basic_aug       như dataset đầu vào
train_images/domain_aug/             nhánh domain_aug của biến thể default
train_images/domain_aug_<biến thể>/  nhánh domain_aug của từng biến thể khác
train.json, train_domain_aug.json    = biến thể default (giống hệt tên file của dentex_v3_augmented)
train_sweep_<biến thể>.json          no_aug + basic_aug + domain_aug của biến thể (schema DENTEX như train.json)
train_domain_aug_<biến thể>.json     chỉ nhánh domain_aug của biến thể
train_no_aug.json, train_basic_aug.json, val.json, test.json, val_images/, test_images/
coco_format/instances_{train,val,test}.json, instances_train_sweep_<biến thể>.json
metadata/tooth_bank/                 tooth bank (notebook 10 dùng lại)
metadata/sweep/<biến thể>/           config.yaml, variant.json, candidates.jsonl (mọi ứng viên + recipe), domain_aug_recipes.jsonl
metadata/sweep/manifest.json         danh sách biến thể, số ảnh, dung lượng, thời gian, kết quả kiểm tra default
```
Muốn train trên biến thể `blend_hard`: trong notebook train, đọc `train_sweep_blend_hard.json` thay cho `train.json` (mọi thứ khác giữ nguyên). Biến thể vượt `SIZE_BUDGET_GB` chỉ được lưu recipe trong `metadata/sweep/<biến thể>/` và tái lập y hệt bằng cách chạy lại notebook với `ONLY = ['<biến thể>']`.""")

    md("## ⚙️ Cell 0: Cấu hình")
    code(r"""DATA_ROOT = '/kaggle/input'          # nơi Kaggle gắn dataset dentex_v3_augmented
OUTPUT_ROOT = '/kaggle/working'      # được lưu thành Output của version
RUN_TAG = 'dentex_v3_sweep'          # tên zip và thư mục gốc trong zip
WORK_DIR = '/tmp/dentex_sweep'       # mã nguồn, tooth bank, ảnh ứng viên tạm

REPO_URL = 'https://github.com/tmanhococ/dentex-benchmark.git'
BRANCH = 'main'

WORKERS = None                       # số luồng song song (None = số CPU)
SIZE_BUDGET_GB = 19.0                # Kaggle giữ tối đa ~20 GB Output; biến thể vượt ngưỡng chỉ lưu recipe
ONLY = None                          # vd ['default', 'blend_hard'] để chỉ chạy vài biến thể; None = tất cả

# Tham số domain_aug của default. None = đọc từ dataset_info.json của dataset đầu vào (khuyên dùng:
# default sẽ tái lập đúng nhánh domain_aug đã train). Khoá: class_weight_power, ops, variants_per_image,
# max_per_source, max_seam, rarity_power, n (số ảnh domain_aug), seed.
DEFAULT_DOMAIN = None

# name: (nhóm, thay đổi so với default, lý do / câu hỏi mà biến thể trả lời)
#   'cfg':    ghi đè configs/augment/base.yaml (cách ghép một răng)
#   'domain': ghi đè tham số nhánh domain_aug (số răng/ảnh, trọng số lớp, QC, cách chọn ảnh, seed)
VARIANTS = {
    'default':        ('Gốc', {}, 'Đúng tham số đã sinh nhánh domain_aug của dentex_v3_augmented: ghép theo FDI (cho phép đối xứng), co giãn 0,75–1,33, khớp mean/std, inpaint răng cũ, hoà trộn giữ lõi (co 6 px), lọc seam score, chọn ảnh theo điểm hiếm.'),
    'place_random':   ('Giải phẫu', {'cfg': {'placement': {'mode': 'random'}}}, 'Bỏ ràng buộc FDI: răng bệnh bất kỳ dán vào chỗ răng bất kỳ (vd răng hàm vào chỗ răng cửa). Ràng buộc giải phẫu có giữ ảnh hợp lý hơn không?'),
    'no_mirror':      ('Giải phẫu', {'cfg': {'placement': {'allow_mirror': False}}}, 'Chỉ lấy răng cùng số FDI, không lấy răng đối xứng (vd 36 ↔ 46). Lật gương có tăng nguồn mà không làm hỏng hình dạng không?'),
    'scale_tight':    ('Giải phẫu', {'cfg': {'geometry': {'scale_min': 0.90, 'scale_max': 1.11}}}, 'Chỉ nhận răng nguồn gần cùng kích thước: ít méo hơn nhưng ít ứng viên hơn.'),
    'scale_wide':     ('Giải phẫu', {'cfg': {'geometry': {'scale_min': 0.50, 'scale_max': 2.00}}}, 'Nhận răng nguồn to/nhỏ gấp đôi: nhiều ứng viên nhưng răng bị kéo giãn, tổn thương bị đổi kích thước.'),
    'intensity_none': ('Cường độ', {'cfg': {'blend': {'intensity_match': 'none'}}}, 'Không chỉnh độ sáng răng nguồn theo phim đích: răng mới sáng/tối lệch vì mỗi phim có độ phơi sáng khác nhau.'),
    'intensity_hist': ('Cường độ', {'cfg': {'blend': {'intensity_match': 'histogram'}}}, 'Khớp histogram thay cho mean/std: khớp chặt hơn nhưng có thể làm đổi độ tương phản bên trong tổn thương.'),
    'blend_hard':     ('Hoà trộn', {'cfg': {'blend': {'mode': 'hard'}}}, 'Dán cứng, không làm mềm mép: lõi giữ nguyên nhưng mép lộ.'),
    'blend_feather':  ('Hoà trộn', {'cfg': {'blend': {'mode': 'feather'}}}, 'Làm mềm toàn vùng bằng Gaussian: mép mịn nhưng phần trong răng (nơi có tổn thương) cũng bị trộn với nền.'),
    'blend_poisson':  ('Hoà trộn', {'cfg': {'blend': {'mode': 'poisson_normal'}}}, 'Poisson (seamlessClone): mép mịn nhưng cường độ bên trong bị kéo theo nền.'),
    'core_3':         ('Hoà trộn', {'cfg': {'blend': {'core_erode_px': 3}}}, 'Lõi giữ nguyên rộng hơn (chỉ co 3 px): mép hẹp hơn.'),
    'core_12':        ('Hoà trộn', {'cfg': {'blend': {'core_erode_px': 12}}}, 'Lõi giữ nguyên hẹp hơn (co 12 px): mép rộng hơn, dễ chạm vào tổn thương sát mép.'),
    'no_inpaint':     ('Xoá răng cũ', {'cfg': {'blend': {'inpaint_target': False}}}, 'Không xoá răng đích trước khi dán: viền răng cũ còn lộ quanh răng mới (đường viền kép).'),
    'ops_1':          ('Lượng', {'domain': {'ops': [1, 1]}}, 'Mỗi ảnh ghép chỉ thay 1 răng.'),
    'ops_5':          ('Lượng', {'domain': {'ops': [1, 5]}}, 'Mỗi ảnh ghép thay tới 5 răng: nhiều nhãn mới hơn, ảnh xa ảnh thật hơn.'),
    'class_power_0':  ('Cân bằng lớp', {'domain': {'class_weight_power': 0.0}}, 'Không cân bằng lớp: răng nguồn bốc theo tần suất tự nhiên (Caries chiếm đa số).'),
    'class_power_05': ('Cân bằng lớp', {'domain': {'class_weight_power': 0.5}}, 'Cân bằng một nửa, mức của notebook 05/06 cũ.'),
    'qc_off':         ('Chọn ảnh', {'domain': {'max_seam': None}}, 'Không loại ứng viên theo seam score: ảnh có mép ghép lộ cũng được chọn.'),
    'select_random':  ('Chọn ảnh', {'domain': {'select': 'random'}}, 'Chọn ngẫu nhiên trong các ứng viên đạt QC thay vì ưu tiên ảnh có nhiều nhãn hiếm.'),
    'seed_1':         ('Ngẫu nhiên', {'domain': {'seed': 1}}, 'Như default, seed khác: kết luận có giữ khi bốc thăm lại không?'),
    'seed_2':         ('Ngẫu nhiên', {'domain': {'seed': 2}}, 'Như seed_1, seed thứ ba.'),
}
""")

    md("## 💻 Cell 1: Môi trường, mã nguồn (cần Internet = On)")
    code(r"""import os, sys, json, time, shutil, socket, subprocess, zipfile, copy, math
from pathlib import Path
from collections import Counter, defaultdict

NB_START = time.time()
IN_KAGGLE = Path('/kaggle/working').is_dir()
WORKERS = int(WORKERS or os.cpu_count() or 2)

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
    subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'pyyaml'], check=True)
else:
    REPO_DIR = Path('.').resolve()
if str(REPO_DIR) not in sys.path:
    sys.path.insert(0, str(REPO_DIR))
commit = subprocess.run(['git', 'rev-parse', '--short', 'HEAD'], capture_output=True, text=True).stdout.strip()
print('Mã nguồn:', Path.cwd(), '| commit:', commit or '(không phải git repo)', '| luồng:', WORKERS)

import cv2
cv2.setNumThreads(0)
import numpy as np
import yaml
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from tqdm import tqdm
from concurrent.futures import ThreadPoolExecutor

def pmap(fn, items, desc):
    # Chạy song song bằng luồng (OpenCV/NumPy nhả GIL); giữ đúng thứ tự đầu vào (giống notebook tạo dentex_v3_augmented)
    items = list(items)
    with ThreadPoolExecutor(max_workers=WORKERS) as ex:
        return list(tqdm(ex.map(fn, items), total=len(items), desc=desc, file=sys.stdout, mininterval=20, ncols=100))

def write_json(path, obj, indent=None):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(obj, indent=indent, ensure_ascii=False), encoding='utf-8')

OUT = Path(OUTPUT_ROOT)
OUT.mkdir(parents=True, exist_ok=True)
WORK = Path(WORK_DIR)
WORK.mkdir(parents=True, exist_ok=True)
unknown = [n for n in (ONLY or []) if n not in VARIANTS]
if unknown:
    raise ValueError(f'Tên biến thể không có trong VARIANTS: {unknown}')
""")

    md(r"""## 🔍 Cell 2: Tìm dataset `dentex_v3_augmented`

Cần thư mục có `train_no_aug.json`, `train_basic_aug.json`, `val.json`, `test.json` và `train_images/`. Nếu chỉ có `dentex_v3_augmented.zip` thì giải nén vào `WORK_DIR`. Output của chính notebook này (tên chứa `RUN_TAG`) được bỏ qua.""")
    code(r"""from dentex_bench.data.parser import convert_dentex_annotations_to_coco, normalize_category_name

NEED = ['train_no_aug.json', 'train_basic_aug.json', 'val.json', 'test.json']

def skip(p):
    return any(RUN_TAG in part for part in Path(p).parts)

def find_source(root):
    hits = sorted((j.parent for j in Path(root).rglob('train_no_aug.json')
                   if not skip(j) and all((j.parent / n).is_file() for n in NEED) and (j.parent / 'train_images').is_dir()),
                  key=lambda d: (len(d.parts), str(d)))
    return hits[0] if hits else None

SRC = find_source(DATA_ROOT)
if SRC is None:
    zips = [p for p in Path(DATA_ROOT).rglob('*.zip') if not skip(p) and 'dentex_v3_augmented' in p.name]
    if not zips:
        raise FileNotFoundError(f'Không thấy dataset dentex_v3_augmented ({", ".join(NEED)} + train_images/) hay dentex_v3_augmented.zip trong {DATA_ROOT}.')
    extract_to = WORK / 'source'
    if find_source(extract_to) is None:
        print('Giải nén', zips[0], '→', extract_to)
        zipfile.ZipFile(zips[0]).extractall(extract_to)
    SRC = find_source(extract_to)
print('Dataset đầu vào:', SRC)

load = lambda n: json.loads((SRC / n).read_text(encoding='utf-8-sig'))
NO_AUG, BASIC_JSON = load('train_no_aug.json'), load('train_basic_aug.json')
SRC_INFO = load('dataset_info.json') if (SRC / 'dataset_info.json').is_file() else {}
CATS = {k: NO_AUG[k] for k in ('categories_1', 'categories_2', 'categories_3')}
NATIVE_TO_CLS = {c['id']: normalize_category_name(c['name']) for c in CATS['categories_3']}
CLS_TO_NATIVE = {v: k for k, v in NATIVE_TO_CLS.items()}
NATIVE_TO_QUAD = {c['id']: int(c['name']) for c in CATS['categories_1']}
NATIVE_TO_TOOTH = {c['id']: int(c['name']) for c in CATS['categories_2']}
QUAD_TO_NATIVE = {v: k for k, v in NATIVE_TO_QUAD.items()}
TOOTH_TO_NATIVE = {v: k for k, v in NATIVE_TO_TOOTH.items()}
CLASS_NAMES = {1: 'Caries', 2: 'Deep Caries', 3: 'Periapical Lesion', 4: 'Impacted Tooth'}

def fdi_of(a):
    return NATIVE_TO_QUAD[a['category_id_1']] * 10 + NATIVE_TO_TOOTH[a['category_id_2']]

# Ảnh no_aug: tên file trần (bỏ tiền tố "no_aug/"), giữ id gốc và thứ tự như notebook tạo dataset
IMG_TRAIN = SRC / 'train_images' / 'no_aug'
RAW_IMAGES = [{'id': im['id'], 'file_name': im['file_name'].split('/', 1)[-1], 'width': im['width'], 'height': im['height']}
              for im in sorted(NO_AUG['images'], key=lambda im: im['id'])]   # thứ tự ứng viên quyết định tiebreak: sắp theo id như notebook gốc
RAW_IDS = {im['id'] for im in RAW_IMAGES}
missing = [im['file_name'] for im in RAW_IMAGES if not (IMG_TRAIN / im['file_name']).is_file()]
if missing:
    raise FileNotFoundError(f'Thiếu {len(missing)} ảnh no_aug trong {IMG_TRAIN}, ví dụ {missing[:3]}')
NATIVE_ANNS = defaultdict(list)
for a in NO_AUG['annotations']:
    NATIVE_ANNS[a['image_id']].append(a)

PROC = WORK / 'processed'
PROC.mkdir(parents=True, exist_ok=True)
write_json(PROC / 'train_no_aug_native.json', {'images': RAW_IMAGES, 'annotations': NO_AUG['annotations'], **CATS})
RAW_COCO_TRAIN = PROC / 'instances_train_raw.json'
convert_dentex_annotations_to_coco(PROC / 'train_no_aug_native.json', RAW_COCO_TRAIN, PROC / '_unused.json', split_ratio=1.0, seed=42)
RAW_COCO = json.loads(RAW_COCO_TRAIN.read_text(encoding='utf-8'))
COCO_ANNS = defaultdict(list)
for a in RAW_COCO['annotations']:
    COCO_ANNS[a['image_id']].append(a)

# Tham số domain_aug của default: từ dataset_info.json (cấu hình đã sinh dentex_v3_augmented)
src_dom = (SRC_INFO.get('config') or {}).get('domain') or {}
n_domain_src = sum(1 for im in load('train_domain_aug.json')['images']) if (SRC / 'train_domain_aug.json').is_file() else None
DEFAULT = {'class_weight_power': 1.0, 'ops': [1, 3], 'variants_per_image': 1, 'max_per_source': 1, 'max_seam': 2.5,
           'rarity_power': 1.0, 'n': n_domain_src or (SRC_INFO.get('config') or {}).get('N_DOMAIN_AUG') or 200,
           'seed': SRC_INFO.get('seed', 42), 'select': 'rarity'}
DEFAULT.update({k: v for k, v in src_dom.items() if k in DEFAULT})
if DEFAULT_DOMAIN:
    DEFAULT.update(DEFAULT_DOMAIN)
print(f"no_aug {len(RAW_IMAGES)} ảnh / {len(NO_AUG['annotations'])} nhãn | basic_aug {len(BASIC_JSON['images'])} ảnh | "
      f"commit dataset đầu vào: {SRC_INFO.get('code_commit')}")
print('Tham số domain_aug của default:', DEFAULT)
""")

    md(r"""## 🦷 Cell 3: Tooth bank (dựng lại từ ảnh `no_aug`, giống notebook tạo dataset)""")
    code(r"""from dentex_bench.augment.bank_builder import build_tooth_bank
from dentex_bench.augment.io_utils import read_image_lossless, write_image_lossless

BANK_DIR = WORK / 'tooth_bank'
if BANK_DIR.exists():
    shutil.rmtree(BANK_DIR)
t0 = time.time()
bank, bank_report = build_tooth_bank(RAW_COCO_TRAIN, IMG_TRAIN, BANK_DIR)
if not bank.entries:
    raise ValueError('Tooth bank rỗng: không có răng bệnh nào có FDI + polygon')
print(f"Tooth bank: {len(bank.entries)} răng | {time.time() - t0:.0f}s")
raw_cls = Counter(a['category_id'] for i in RAW_IDS for a in COCO_ANNS[i])
""")

    md(r"""## 🧬 Cell 4: Sinh nhánh domain_aug cho từng biến thể

Với mỗi biến thể: cấu hình = `configs/augment/base.yaml` + tham số domain_aug (như notebook tạo dataset) + **đúng một thay đổi**. Mỗi ảnh train sinh ứng viên → QC (seam score) → chọn `n` ảnh theo điểm hiếm, tối đa `max_per_source` ảnh mỗi ảnh gốc. Ảnh được chọn và mọi file nhãn được ghi thẳng vào `dentex_v3_sweep.zip`; ảnh ứng viên tạm bị xoá ngay sau đó.""")
    code(r"""from dentex_bench.augment.config import load_config, _deep_merge
from dentex_bench.augment.recipe import resolve, execute
from dentex_bench.augment.locator import AnnotationToothLocator

BASE = yaml.safe_load(Path('configs/augment/base.yaml').read_text(encoding='utf-8'))
ZIP_PATH = OUT / f'{RUN_TAG}.zip'
ZIP_PATH.unlink(missing_ok=True)
STAGE = WORK / 'stage'
shutil.rmtree(STAGE, ignore_errors=True)
STAGE.mkdir(parents=True)

def add_to_zip(items):
    # items: [(file trên đĩa, đường dẫn trong dataset)]; PNG đã nén sẵn nên dùng ZIP_STORED
    with zipfile.ZipFile(ZIP_PATH, 'a', compression=zipfile.ZIP_STORED, allowZip64=True) as zf:
        for src, arc in items:
            zf.write(src, arcname=f'{RUN_TAG}/{arc}')

def tree_items(src_dir, arc_prefix):
    return [(p, f'{arc_prefix}/{p.relative_to(src_dir).as_posix()}') for p in sorted(Path(src_dir).rglob('*')) if p.is_file()]

def poly_area(P):
    if len(P) < 3:
        return 0.0
    x, y = P[:, 0], P[:, 1]
    return float(abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))) / 2)

def repo_ann_to_native(a):
    # Nhãn ghép (định dạng repo) → schema DENTEX gốc, giống notebook tạo dentex_v3_augmented
    fdi = int(a['fdi'])
    polys = [np.asarray(s, dtype=np.float64).reshape(-1, 2) for s in a.get('segmentation') or [] if len(s) >= 6]
    return {'iscrowd': 0, 'bbox': [round(float(v), 2) for v in a['bbox']],
            'segmentation': [[round(float(v), 2) for v in P.reshape(-1)] for P in polys],
            'area': round(sum(poly_area(P) for P in polys), 2) if polys else round(float(a['bbox'][2] * a['bbox'][3]), 2),
            'category_id_1': QUAD_TO_NATIVE[fdi // 10], 'category_id_2': TOOTH_TO_NATIVE[fdi % 10],
            'category_id_3': CLS_TO_NATIVE[int(a['category_id'])], 'synthetic': True, 'source_entry_id': a.get('source_entry_id')}

def variant_params(name):
    d = copy.deepcopy(DEFAULT)
    d.update(VARIANTS[name][1].get('domain', {}))
    cfg = _deep_merge(BASE, {
        'global_seed': int(d['seed']),
        'paths': {'train_ann': str(RAW_COCO_TRAIN), 'val_ann': str(SRC / 'coco_format' / 'instances_val.json'), 'img_dir': str(IMG_TRAIN), 'out_root': str(WORK / 'augment')},
        'placement': {'class_weight_power': float(d['class_weight_power']), 'min_ops': int(d['ops'][0]), 'max_ops': int(d['ops'][1])},
        'qc': {'max_seam_score': float(d['max_seam']) if d['max_seam'] is not None else 1e9},
        'output': {'formats': ['coco'], 'include_originals': False},
    })
    return d, _deep_merge(cfg, VARIANTS[name][1].get('cfg', {}))

next_img0 = max(im['id'] for im in NO_AUG['images'] + BASIC_JSON['images']) + 1
next_ann0 = max(a['id'] for a in NO_AUG['annotations'] + BASIC_JSON['annotations']) + 1
RARITY_BASE = {c: (sum(raw_cls.values()) / (4 * raw_cls[c])) if raw_cls[c] else 0.0 for c in CLASS_NAMES}

def run_variant(name):
    d, cfg_dict = variant_params(name)
    vdir = STAGE / 'metadata' / 'sweep' / name
    vdir.mkdir(parents=True, exist_ok=True)
    (vdir / 'config.yaml').write_text(yaml.safe_dump(cfg_dict, sort_keys=False, allow_unicode=True), encoding='utf-8')
    cfg = load_config(vdir / 'config.yaml')
    cand_dir = WORK / 'cands' / name
    shutil.rmtree(cand_dir, ignore_errors=True)
    cand_dir.mkdir(parents=True)

    def task(t):
        im, v = t
        anns = COCO_ANNS[im['id']]
        locator = AnnotationToothLocator([dict(a) for a in anns if a.get('fdi') is not None])
        rec = resolve(im['id'], ('offline', im['id'], v), cfg, bank, locator, target_file=im['file_name'])
        res = {'image_id': im['id'], 'variant': v, 'source_file_name': im['file_name'], 'status': 'no_valid_swap'}
        if rec is not None:
            base = read_image_lossless(IMG_TRAIN / im['file_name'])
            syn_img, syn_anns, m = execute(rec, lambda iid: (base.copy(), [dict(a) for a in anns]), bank)
            fname = f'domain_{Path(im["file_name"]).stem}_v{v}.png'
            write_image_lossless(cand_dir / fname, syn_img)
            res.update(status='ok', file_name=fname, width=int(syn_img.shape[1]), height=int(syn_img.shape[0]),
                       recipe=rec.to_dict(), seam_scores=[float(s) for s in m.get('seam_scores', [])], annotations=syn_anns)
        return res

    targets = [im for im in RAW_IMAGES if any(a.get('fdi') is not None for a in COCO_ANNS[im['id']])]
    t0 = time.time()
    cands = pmap(task, [(im, v) for v in range(int(d['variants_per_image'])) for im in targets], f'{name}: ứng viên')

    # QC + điểm hiếm + chọn ảnh: giống notebook tạo dentex_v3_augmented
    rarity = {c: w ** d['rarity_power'] for c, w in RARITY_BASE.items()}
    rng_d = np.random.default_rng([int(d['seed']), 3])
    for r in cands:
        syn = [a for a in r.get('annotations', []) if a.get('synthetic')]
        seams = r.get('seam_scores') or []
        r['n_synthetic'] = len(syn)
        r['seam_max'] = max(seams) if seams else None
        r['score'] = round(sum(rarity[a['category_id']] for a in syn), 4)
        if r['status'] != 'ok':
            r['qc'] = 'no_valid_swap'
        elif not syn:
            r['qc'] = 'no_synthetic_label'
        elif d['max_seam'] is not None and r['seam_max'] is not None and r['seam_max'] > d['max_seam']:
            r['qc'] = 'seam_above_max'
        else:
            r['qc'] = 'pass'
        r['tiebreak'] = float(rng_d.random())
    passed = [r for r in cands if r['qc'] == 'pass']
    if d['select'] == 'random':
        ranked = sorted(passed, key=lambda r: r['tiebreak'])
    else:
        ranked = sorted(passed, key=lambda r: (-r['score'], r['seam_max'] or 0.0, r['tiebreak']))
    per_src, chosen = Counter(), []
    for r in ranked:
        if len(chosen) >= int(d['n']):
            break
        if per_src[r['image_id']] < int(d['max_per_source']):
            chosen.append(r)
            per_src[r['image_id']] += 1
    for r in chosen:
        kept_fdis = Counter(int(a['fdi']) for a in r['annotations'] if not a.get('synthetic'))
        kept = [dict(a) for a in NATIVE_ANNS[r['image_id']] if fdi_of(a) in kept_fdis]
        if Counter(fdi_of(a) for a in kept) != kept_fdis:
            raise RuntimeError(f'{name}: nhãn giữ lại của {r["file_name"]} không khớp nhãn gốc')
        r['native_annotations'] = kept + [repo_ann_to_native(a) for a in r['annotations'] if a.get('synthetic')]
    sel = {(r['image_id'], r['variant']) for r in chosen}
    with open(vdir / 'candidates.jsonl', 'w', encoding='utf-8') as f:
        for r in cands:
            f.write(json.dumps({k: r.get(k) for k in ['image_id', 'variant', 'source_file_name', 'file_name', 'status', 'qc', 'seam_scores',
                                                     'seam_max', 'score', 'n_synthetic', 'recipe']} | {'selected': (r['image_id'], r['variant']) in sel}) + '\n')
    with open(vdir / 'domain_aug_recipes.jsonl', 'w', encoding='utf-8') as f:
        for r in chosen:
            f.write(json.dumps({'file_name': r['file_name'], 'seam_scores': r['seam_scores'], 'rarity_score': r['score'], 'recipe': r['recipe']}) + '\n')
    stats = {'candidates': len(cands), 'qc': dict(Counter(r['qc'] for r in cands)), 'selected': len(chosen),
             'selected_synthetic_labels': dict(Counter(CLASS_NAMES[a['category_id']] for r in chosen for a in r['annotations'] if a.get('synthetic'))),
             'ops': sum(len(r['recipe']['ops']) for r in cands if r.get('recipe')),
             'rejections': dict(Counter(rj['code'] for r in cands if r.get('recipe') for rj in r['recipe'].get('rejections', []))),
             'seam_median_selected': float(np.median([s for r in chosen for s in r['seam_scores']])) if chosen else None,
             'minutes': round((time.time() - t0) / 60, 2)}
    if len(chosen) < int(d['n']):
        print(f"⚠️ {name}: chỉ {len(chosen)}/{d['n']} ứng viên đạt QC")
    return d, cands, chosen, stats, cand_dir

def train_jsons(name, chosen, folder):
    # train_sweep_<v>.json = no_aug + basic_aug (nguyên như dataset đầu vào) + domain_aug của biến thể; id nối tiếp như notebook gốc
    nimg, nann = next_img0, next_ann0
    dom_imgs, dom_anns = [], []
    for r in chosen:
        dom_imgs.append({'height': r['height'], 'width': r['width'], 'id': nimg, 'file_name': f'{folder}/{r["file_name"]}', 'branch': 'domain_aug',
                         'source_image_id': r['image_id'], 'source_file_name': r['source_file_name'], 'seam_scores': r['seam_scores'],
                         'rarity_score': r['score'], 'recipe_id': r['recipe']['recipe_id'], 'sweep_variant': name})
        for a in r['native_annotations']:
            dom_anns.append({**a, 'id': nann, 'image_id': nimg})
            nann += 1
        nimg += 1
    info = {'description': f'DENTEX {RUN_TAG} train (variant {name})', 'seed': DEFAULT['seed'], 'code_commit': commit, 'sweep_variant': name}
    full = {'info': info, 'images': NO_AUG['images'] + BASIC_JSON['images'] + dom_imgs,
            'annotations': NO_AUG['annotations'] + BASIC_JSON['annotations'] + dom_anns, **CATS}
    dom = {'info': info, 'images': dom_imgs, 'annotations': dom_anns, **CATS}
    return full, dom

def coco_train(native_json_path, out_path):
    # coco_format như dataset gốc: category_id 1..4 + fdi, file_name tính từ gốc dataset, giữ branch
    convert_dentex_annotations_to_coco(native_json_path, out_path, PROC / '_unused_coco.json', split_ratio=1.0, seed=42)
    c = json.loads(Path(out_path).read_text(encoding='utf-8'))
    nat = json.loads(Path(native_json_path).read_text(encoding='utf-8'))
    branch = {im['id']: im.get('branch') for im in nat['images']}
    for im in c['images']:
        im['file_name'] = 'train_images/' + im['file_name']
        if branch.get(im['id']):
            im['branch'] = branch[im['id']]
    write_json(out_path, c)

# Phần dùng chung trước: no_aug, basic_aug, val, test, json gốc, coco val/test, tooth bank
common = tree_items(SRC / 'train_images' / 'no_aug', 'train_images/no_aug') + tree_items(SRC / 'train_images' / 'basic_aug', 'train_images/basic_aug')
common += tree_items(SRC / 'val_images', 'val_images') + tree_items(SRC / 'test_images', 'test_images')
common += [(SRC / n, n) for n in NEED]
common += [(SRC / 'coco_format' / f'instances_{s}.json', f'coco_format/instances_{s}.json') for s in ('val', 'test') if (SRC / 'coco_format' / f'instances_{s}.json').is_file()]
common += [(SRC / 'metadata' / f, f'metadata/{f}') for f in ['basic_aug_params.jsonl', 'code_commit.txt'] if (SRC / 'metadata' / f).is_file()]
common += tree_items(BANK_DIR, 'metadata/tooth_bank') + [(RAW_COCO_TRAIN, 'metadata/sweep/instances_train_no_aug.json')]
if (SRC / 'dataset_info.json').is_file():
    common.append((SRC / 'dataset_info.json', 'metadata/source_dataset_info.json'))
t0 = time.time()
add_to_zip(common)
used_gb = ZIP_PATH.stat().st_size / 1024**3
print(f'📦 Phần dùng chung: {len(common)} file, {used_gb:.2f} GB, {time.time() - t0:.0f}s')

RESULTS = {}
names = ['default'] + [n for n in VARIANTS if n != 'default']
names = [n for n in names if ONLY is None or n in ONLY]
for i, name in enumerate(names, 1):
    group, change, why = VARIANTS[name]
    print(f"\n[{i}/{len(names)}] {name} ({group}) | thay đổi: {change or '—'}")
    d, cands, chosen, stats, cand_dir = run_variant(name)
    folder = 'domain_aug' if name == 'default' else f'domain_aug_{name}'
    need_gb = sum((cand_dir / r['file_name']).stat().st_size for r in chosen) / 1024**3
    export = 'full'
    if used_gb + need_gb > SIZE_BUDGET_GB:
        export = 'recipes (vượt SIZE_BUDGET_GB)'
        print(f'⚠️ {name}: cần {need_gb:.2f} GB, đã dùng {used_gb:.2f}/{SIZE_BUDGET_GB} GB → chỉ lưu recipe')
    vdir = STAGE / 'metadata' / 'sweep' / name
    info = {'name': name, 'group': group, 'change': change, 'why': why, 'domain': d, 'export': export, 'folder': folder if export == 'full' else None,
            'train_json': f'train_sweep_{name}.json' if export == 'full' else None, 'code_commit': commit, **stats}
    write_json(vdir / 'variant.json', info, indent=2)
    items = tree_items(vdir, f'metadata/sweep/{name}')
    if export == 'full':
        full, dom = train_jsons(name, chosen, folder)
        write_json(STAGE / f'train_sweep_{name}.json', full)
        write_json(STAGE / f'train_domain_aug_{name}.json', dom)
        coco_train(STAGE / f'train_sweep_{name}.json', STAGE / 'coco_format' / f'instances_train_sweep_{name}.json')
        items += [(cand_dir / r['file_name'], f'train_images/{folder}/{r["file_name"]}') for r in chosen]
        items += [(STAGE / f'train_sweep_{name}.json', f'train_sweep_{name}.json'), (STAGE / f'train_domain_aug_{name}.json', f'train_domain_aug_{name}.json'),
                  (STAGE / 'coco_format' / f'instances_train_sweep_{name}.json', f'coco_format/instances_train_sweep_{name}.json')]
        if name == 'default':
            # Tên file như dentex_v3_augmented: train.json / train_domain_aug.json / coco_format/instances_train.json
            items += [(STAGE / 'train_sweep_default.json', 'train.json'), (STAGE / 'train_domain_aug_default.json', 'train_domain_aug.json'),
                      (STAGE / 'coco_format' / 'instances_train_sweep_default.json', 'coco_format/instances_train.json'),
                      (vdir / 'domain_aug_recipes.jsonl', 'metadata/domain_aug_recipes.jsonl')]
    add_to_zip(items)
    used_gb = ZIP_PATH.stat().st_size / 1024**3
    shutil.rmtree(cand_dir, ignore_errors=True)
    RESULTS[name] = info
    print(f"  ứng viên {stats['candidates']} | QC {stats['qc']} | chọn {stats['selected']} | nhãn ghép {stats['selected_synthetic_labels']} | "
          f"{stats['minutes']} phút | zip {used_gb:.2f} GB")
""")

    md(r"""## ✅ Cell 5: Kiểm tra toàn vẹn, `default` trùng dataset đầu vào, tổng kết

* Mọi ảnh trong mọi `train_sweep_<biến thể>.json` có trong zip; id ảnh/nhãn không trùng.
* So recipe của các ảnh `domain_aug` mà `default` chọn với `metadata/domain_aug_recipes.jsonl` của dataset đầu vào: trùng hoàn toàn nghĩa là mọi so sánh lấy đúng dataset đã train làm mốc.""")
    code(r"""import csv

with zipfile.ZipFile(ZIP_PATH) as zf:
    in_zip = {n[len(RUN_TAG) + 1:] for n in zf.namelist() if not n.endswith('/')}
problems = []
for name, info in RESULTS.items():
    if info['export'] != 'full':
        continue
    c = json.loads((STAGE / f'train_sweep_{name}.json').read_text(encoding='utf-8'))
    lost = [im['file_name'] for im in c['images'] if f"train_images/{im['file_name']}" not in in_zip]
    if lost:
        problems.append(f'{name}: {len(lost)} ảnh không có trong zip, ví dụ {lost[:3]}')
    if len({im['id'] for im in c['images']}) != len(c['images']) or len({a['id'] for a in c['annotations']}) != len(c['annotations']):
        problems.append(f'{name}: id ảnh hoặc id nhãn bị trùng')
if problems:
    raise RuntimeError('Kiểm tra toàn vẹn thất bại:\n' + '\n'.join(problems))
print('✅ Mọi ảnh trong các file train_sweep_*.json đều có trong zip; id không trùng.')

default_check = None
src_rec = SRC / 'metadata' / 'domain_aug_recipes.jsonl'
if 'default' in RESULTS and src_rec.is_file():
    a = [json.loads(l) for l in src_rec.read_text(encoding='utf-8').splitlines() if l.strip()]
    b = [json.loads(l) for l in (STAGE / 'metadata' / 'sweep' / 'default' / 'domain_aug_recipes.jsonl').read_text(encoding='utf-8').splitlines() if l.strip()]
    same_files = [x['file_name'] for x in a] == [y['file_name'] for y in b]
    same_recipes = same_files and all(x['recipe'] == y['recipe'] for x, y in zip(a, b))
    default_check = {'domain_images_input': len(a), 'domain_images_default': len(b), 'same_selection': same_files, 'identical_recipes': same_recipes}
    print('default so với dataset đầu vào:', default_check)
    if not same_recipes:
        print('⚠️ default KHÁC nhánh domain_aug của dataset đầu vào (code hoặc tham số đã đổi). Mốc so sánh là default của notebook này, '
              'nên cần train lại cả default.')

manifest = {'run_tag': RUN_TAG, 'code_commit': commit, 'source_dataset': str(SRC), 'source_code_commit': SRC_INFO.get('code_commit'),
            'default_domain': DEFAULT, 'default_matches_input': default_check, 'size_budget_gb': SIZE_BUDGET_GB,
            'zip_gb': round(ZIP_PATH.stat().st_size / 1024**3, 3), 'tooth_bank_entries': len(bank.entries),
            'variants': RESULTS, 'minutes': round((time.time() - NB_START) / 60, 1), 'created': time.strftime('%Y-%m-%d %H:%M:%S')}
write_json(STAGE / 'metadata' / 'sweep' / 'manifest.json', manifest, indent=2)

rows = [{'variant': n, 'group': r['group'], 'export': r['export'], 'candidates': r['candidates'], 'qc_pass': r['qc'].get('pass', 0),
         'seam_above_max': r['qc'].get('seam_above_max', 0), 'selected': r['selected'], 'ops_all_candidates': r['ops'],
         **{f'syn_{c}': r['selected_synthetic_labels'].get(c, 0) for c in CLASS_NAMES.values()},
         'seam_median_selected': r['seam_median_selected'], 'minutes': r['minutes']} for n, r in RESULTS.items()]
with open(STAGE / 'metadata' / 'sweep' / 'summary.csv', 'w', newline='', encoding='utf-8') as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)

fig, axes = plt.subplots(1, 2, figsize=(18, 5))
xs = np.arange(len(rows))
axes[0].bar(xs, [r['qc_pass'] for r in rows], label='đạt QC'); axes[0].bar(xs, [r['seam_above_max'] for r in rows], bottom=[r['qc_pass'] for r in rows], label='seam vượt ngưỡng')
axes[0].set_xticks(xs); axes[0].set_xticklabels([r['variant'] for r in rows], rotation=60, ha='right', fontsize=8)
axes[0].set_title('Ứng viên domain_aug'); axes[0].legend(fontsize=8)
bottom = np.zeros(len(rows))
for c in CLASS_NAMES.values():
    vals = np.array([r[f'syn_{c}'] for r in rows], dtype=float)
    axes[1].bar(xs, vals, bottom=bottom, label=c); bottom += vals
axes[1].set_xticks(xs); axes[1].set_xticklabels([r['variant'] for r in rows], rotation=60, ha='right', fontsize=8)
axes[1].set_title('Nhãn ghép trong các ảnh domain_aug được chọn'); axes[1].legend(fontsize=8)
plt.tight_layout(); plt.savefig(STAGE / 'metadata' / 'sweep' / 'summary.png', dpi=110); plt.close()

readme = f'''# DENTEX v3 domain_aug parameter sweep ({RUN_TAG})

Built from `{SRC.name}` (dentex_v3_augmented, code commit `{SRC_INFO.get('code_commit')}`) with dentex-benchmark commit `{commit}`.
no_aug, basic_aug, val and test are byte-identical copies of the input. Only the domain_aug (tooth-swap) branch is
rebuilt, once per variant, with the input's candidate -> seam-score QC -> rarity selection ({DEFAULT['n']} images,
at most {DEFAULT['max_per_source']} per source image). Each variant changes one parameter relative to `default`.

* `train.json`, `train_domain_aug.json`, `train_images/domain_aug/`: the `default` variant (same file names as dentex_v3_augmented).
* `train_sweep_<variant>.json`: no_aug + basic_aug + that variant's domain_aug, DENTEX schema; `file_name` relative to `train_images/`.
* `train_domain_aug_<variant>.json`, `train_images/domain_aug_<variant>/`, `coco_format/instances_train_sweep_<variant>.json`.
* `metadata/sweep/<variant>/`: `config.yaml` (full augmentation config), `variant.json` (change, reason, counts),
  `candidates.jsonl` (every candidate with its recipe and QC result), `domain_aug_recipes.jsonl` (selected images).
* `metadata/tooth_bank/`, `metadata/sweep/instances_train_no_aug.json`: the bank and the COCO labels it was cut from.

To train on a variant, read `train_sweep_<variant>.json` instead of `train.json`.

| variant | group | change | selected | synthetic labels (C / DC / PL / IMP) | export |
|---|---|---|---|---|---|
''' + '\n'.join(f"| {n} | {r['group']} | `{json.dumps(r['change'], ensure_ascii=False)}` | {r['selected']} | " +
                ' / '.join(str(r['selected_synthetic_labels'].get(c, 0)) for c in CLASS_NAMES.values()) + f" | {r['export']} |"
                for n, r in RESULTS.items()) + '\n'
(STAGE / 'README.md').write_text(readme, encoding='utf-8')
add_to_zip([(STAGE / 'README.md', 'README.md'), (STAGE / 'metadata' / 'sweep' / 'manifest.json', 'metadata/sweep/manifest.json'),
            (STAGE / 'metadata' / 'sweep' / 'summary.csv', 'metadata/sweep/summary.csv'), (STAGE / 'metadata' / 'sweep' / 'summary.png', 'metadata/sweep/summary.png')])
with zipfile.ZipFile(ZIP_PATH) as zf:
    bad = zf.testzip()
if bad:
    raise RuntimeError(f'Zip hỏng ở {bad}')

# Vài file nhỏ ngoài zip để xem nhanh trên Kaggle
INFO = OUT / f'{RUN_TAG}_info'
shutil.rmtree(INFO, ignore_errors=True)
INFO.mkdir()
for p in [STAGE / 'README.md', STAGE / 'metadata' / 'sweep' / 'manifest.json', STAGE / 'metadata' / 'sweep' / 'summary.csv', STAGE / 'metadata' / 'sweep' / 'summary.png']:
    shutil.copy2(p, INFO / p.name)
for r in rows:
    print(f"{r['variant']:15s} {r['export']:6s} | đạt QC {r['qc_pass']:4d}/{r['candidates']:4d} | chọn {r['selected']:4d} | "
          f"C/DC/PL/IMP {[r[f'syn_{c}'] for c in CLASS_NAMES.values()]}")
print(f"\n✅ {ZIP_PATH.name}: {manifest['zip_gb']} GB | {manifest['minutes']} phút. Xong: tab Output → New Dataset, rồi chạy notebook 10.")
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
    out_file = Path(__file__).resolve().parent.parent / "notebooks" / "09_kaggle_augment_param_sweep.ipynb"
    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_text(json.dumps(nb, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Generated notebook at: {out_file}")


if __name__ == "__main__":
    create_notebook()
