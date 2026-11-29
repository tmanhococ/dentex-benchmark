"""
Generates notebooks/07_kaggle_dentex_train_augmented_long.ipynb

Long training (about 10 hours on Kaggle T4 x2) of HierarchicalNet and DiffusionNet on the augmented DENTEX
dataset exported by notebook 06 (the Kaggle Dataset made from its Output). No augmentation is run here:
the notebook only finds that dataset, trains with larger settings (higher resolution, cosine LR, bigger
DiffusionNet head), one model per GPU in parallel, and evaluates best.pth on the validation split.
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

    md(r"""# 🦷 DENTEX v2: Train dài HierarchicalNet & DiffusionNet trên dữ liệu đã augment

Notebook này **không chạy augment**. Nó dùng dataset do notebook 06 xuất ra (Kaggle Dataset `dentex_v2_augmented`), train 2 model với cấu hình lớn hơn notebook 05, rồi đánh giá trên tập val.

| | Notebook 05 | Notebook 07 (mặc định) |
|---|---|---|
| Epoch | 5 | tối đa 50 (HierarchicalNet) / 80 (DiffusionNet), tự co lại cho vừa ~10 giờ |
| Độ phân giải | 800 / 1333 | 1024 / 2048 |
| Batch hiệu dụng | 2 × 2 = 4 | 2 × 4 = 8 |
| Learning rate | 1e-4 cố định | 1e-4, giảm theo cosine xuống 5% |
| DiffusionNet | 100 proposal, 3 stage | 300 proposal, 6 stage |
| GPU | 1 | 2 model chạy song song, mỗi model 1 GPU |

### Cách chạy
1. **Add Input**: dataset Kaggle bạn tạo từ Output của notebook 06 (có `dentex_v2_augmented/annotations/instances_train_aug.json`, hoặc file `dentex_v2_augmented.zip`).
2. **Settings**: *Accelerator* = **GPU T4 x2**; *Internet* = **On** (để clone code).
3. **Save Version → Save & Run All (Commit)**. Chạy nền tối đa 12 giờ, tắt trình duyệt cũng được.

### Thời gian & an toàn
- `TIME_BUDGET_HOURS = 11`: cả hai model train song song tới khoảng 10h20, chừa thời gian đánh giá và lưu Output.
- `--auto-epochs`: sau epoch đầu, mỗi model đo thời gian một epoch và **co số epoch lại cho vừa ngân sách**, để lịch cosine LR chạy hết thay vì bị cắt giữa chừng.
- `last.pth`, `best.pth`, `history.json` ghi sau mỗi epoch. Nếu hết giờ (trạng thái `partial`), chạy version sau với *Add Input → output của chính notebook này*: Cell 1 tự copy checkpoint về và train tiếp.
- Nếu một model hết bộ nhớ GPU, nó được chạy lại với batch nhỏ hơn (giữ nguyên batch hiệu dụng).

### Lưu ý khi đọc kết quả
`best.pth` được chọn theo val mAP50 và cũng báo cáo trên chính tập val đó, nên số liệu hơi lạc quan. Notebook này không có baseline (không augment) cùng cấu hình, nên **chưa** dùng để kết luận tác dụng của augment; muốn vậy, đặt `DATASET = 'baseline'` và chạy thêm một version.""")

    md("## ⚙️ Cell 0: Cấu hình")
    code(r"""DATA_ROOT = '/kaggle/input'          # nơi Kaggle gắn dataset augmented
OUTPUT_ROOT = '/kaggle/working'      # được lưu thành Output của version
RUN_TAG = 'v2_long_train'            # kết quả nằm trong OUTPUT_ROOT/RUN_TAG
WORK_DIR = '/tmp/dentex_work'        # mã nguồn, dữ liệu giải nén (nếu dataset là file zip)

REPO_URL = 'https://github.com/tmanhococ/dentex-benchmark.git'
BRANCH = 'main'

DATASET = 'augmented'                # 'augmented' (instances_train_aug.json) hoặc 'baseline' (instances_train.json)

# Mỗi model một cấu hình. epochs là mức tối đa; --auto-epochs co lại cho vừa ngân sách thời gian.
RUNS = {
    'hierarchical_net': dict(epochs=50, img_size=1024, max_size=2048, batch_size=2, grad_accum=4, lr=1e-4),
    'diffusion_net':    dict(epochs=80, img_size=1024, max_size=2048, batch_size=2, grad_accum=4, lr=1e-4,
                             num_proposals=300, num_stages=6),
}
LR_SCHEDULE = 'cosine'               # 'cosine' hoặc 'constant'
MIN_LR_RATIO = 0.05                  # LR cuối = 5% LR đầu
EVAL_INTERVAL = 1                    # đánh giá val mỗi epoch (chọn best.pth theo val mAP50)

TIME_BUDGET_HOURS = 11.0             # Kaggle giới hạn 12h/phiên
EVAL_RESERVE_MIN = 40                # phút giữ lại cho đánh giá cuối và lưu Output
MONITOR_EVERY_MIN = 5                # in tiến độ mỗi N phút
POLL_SECONDS = 20                    # chu kỳ kiểm tra tiến trình train

# Kết quả notebook 05 (log Kaggle 26/11/2026: 5 epoch, 800/1333, best.pth trên cùng tập val) để so sánh
REFERENCE_05 = {
    'hierarchical_net': {'mAP50': 0.4959, 'mAP50_95': 0.3110},
    'diffusion_net':    {'mAP50': 0.3430, 'mAP50_95': 0.1883},
}
""")

    md("## 💻 Cell 1: GPU, thư mục output, khôi phục checkpoint từ version trước")
    code(r"""import os, sys, json, time, shutil, socket, subprocess
from pathlib import Path
import torch

NB_START = time.time()
IN_KAGGLE = Path('/kaggle/working').is_dir()

N_GPUS = torch.cuda.device_count()
for i in range(N_GPUS):
    props = torch.cuda.get_device_properties(i)
    print(f'GPU {i}: {props.name} | VRAM {props.total_memory / 1024**3:.1f} GB')
if N_GPUS:
    try:
        (torch.ones(8, device='cuda') * 2).sum().item()
    except Exception as e:
        raise RuntimeError(f'GPU không chạy được với torch {torch.__version__} ({e}). Settings → Accelerator → GPU T4 x2.')
    if N_GPUS < 2:
        print('⚠️ Chỉ có 1 GPU: 2 model sẽ train lần lượt, mỗi model được ít thời gian hơn. Chọn GPU T4 x2 để chạy song song.')
else:
    print('⚠️ Không có GPU: train sẽ rất chậm. Settings → Accelerator → GPU T4 x2.')
print(f'torch {torch.__version__} | CUDA {torch.version.cuda}')

OUT = Path(OUTPUT_ROOT) / RUN_TAG
OUT.mkdir(parents=True, exist_ok=True)
CKPT_ROOT = OUT / 'checkpoints' / DATASET
print('Kết quả lưu tại:', OUT)

def read_history(run_dir):
    h = Path(run_dir) / 'history.json'
    try:
        return json.loads(h.read_text(encoding='utf-8')) if h.is_file() else []
    except Exception:
        return []

def find_previous_outputs(root, tag, max_depth=6):
    found, root = [], Path(root)
    if not root.is_dir():
        return found
    for cur, dirs, _ in os.walk(root):
        if len(Path(cur).relative_to(root).parts) >= max_depth:
            dirs[:] = []
            continue
        if Path(cur).name == tag and (Path(cur) / 'checkpoints').is_dir():
            found.append(Path(cur))
            dirs[:] = []
    return found

restored = []
for prev in [p for p in find_previous_outputs(DATA_ROOT, RUN_TAG) if p.resolve() != OUT.resolve()]:
    for run_dir in sorted((prev / 'checkpoints').glob('*/*')):
        if not (run_dir / 'last.pth').is_file():
            continue
        dst = OUT / 'checkpoints' / run_dir.parent.name / run_dir.name
        if len(read_history(run_dir)) > len(read_history(dst)):
            if dst.exists():
                shutil.rmtree(dst)
            shutil.copytree(run_dir, dst)
            restored.append(f'{run_dir.parent.name}/{run_dir.name}: {len(read_history(dst))} epoch (từ {prev})')
    if (prev / 'logs').is_dir():
        shutil.copytree(prev / 'logs', OUT / 'logs', dirs_exist_ok=True)
print('Khôi phục checkpoint:', *(restored or ['không có (chạy mới từ đầu)']), sep='\n  ')
""")

    md("## 📥 Cell 2: Lấy mã nguồn mới nhất (cần Internet = On)")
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
    subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'pycocotools', 'pyyaml', 'tabulate', 'scipy'], check=True)
else:
    REPO_DIR = Path('.').resolve()
if str(REPO_DIR) not in sys.path:
    sys.path.insert(0, str(REPO_DIR))
commit = subprocess.run(['git', 'rev-parse', '--short', 'HEAD'], capture_output=True, text=True).stdout.strip()
print('Thư mục làm việc:', Path.cwd(), '| commit:', commit or '(không phải git repo)')
(OUT / 'code_commit.txt').write_text(commit + '\n', encoding='utf-8')
""")

    md(r"""## 🔍 Cell 3: Tìm dataset augmented trong `/kaggle/input`

Tìm `instances_train_aug.json`; nếu dataset chỉ có file zip thì giải nén vào `WORK_DIR` (khoảng 1–2 phút). Kiểm tra mọi ảnh trong file nhãn đều có mặt, rồi trỏ `data/processed/instances_val.json` và `data/raw` của repo vào dataset.""")
    code(r"""import zipfile
from collections import Counter

def skip(p):
    return RUN_TAG in Path(p).parts

found = [p for p in Path(DATA_ROOT).rglob('instances_train_aug.json') if not skip(p)]
if not found:
    zips = [p for p in Path(DATA_ROOT).rglob('dentex_v2_augmented.zip') if not skip(p)]
    if not zips:
        raise FileNotFoundError(f'Không thấy instances_train_aug.json hay dentex_v2_augmented.zip trong {DATA_ROOT}. '
                                'Hãy Add Input dataset tạo từ Output của notebook 06.')
    extract_to = Path(WORK_DIR) / 'dataset'
    if not list(extract_to.rglob('instances_train_aug.json')):
        print('Giải nén', zips[0], '→', extract_to)
        t0 = time.time()
        zipfile.ZipFile(zips[0]).extractall(extract_to)
        print(f'⏱️ Giải nén: {time.time() - t0:.0f}s')
    found = list(extract_to.rglob('instances_train_aug.json'))
DS_ROOT = found[0].parent.parent
ANN_DIR, IMG_ROOT = DS_ROOT / 'annotations', DS_ROOT / 'images'
TRAIN_ANN = ANN_DIR / ('instances_train_aug.json' if DATASET == 'augmented' else 'instances_train.json')
print('Dataset:', DS_ROOT)
info_file = DS_ROOT / 'dataset_info.json'
if info_file.is_file():
    info = json.loads(info_file.read_text(encoding='utf-8'))
    print(f"  tạo bởi commit {info.get('code_commit')} | seed {info.get('seed')} | {info.get('synthetic_images')} ảnh ghép")

on_disk = {p.name for p in IMG_ROOT.rglob('*') if p.is_file()}
CLASS_NAMES = {1: 'Caries', 2: 'Deep Caries', 3: 'Periapical Lesion', 4: 'Impacted Tooth'}
for name in [TRAIN_ANN.name, 'instances_val.json']:
    c = json.loads((ANN_DIR / name).read_text(encoding='utf-8'))
    lost = [im['file_name'] for im in c['images'] if im['file_name'] not in on_disk]
    if lost:
        raise FileNotFoundError(f'{name}: thiếu {len(lost)} ảnh, ví dụ {lost[:3]}')
    per_class = dict(Counter(CLASS_NAMES[a['category_id']] for a in c['annotations']))
    print(f"  {name}: {len(c['images'])} ảnh, {len(c['annotations'])} nhãn {per_class}")

# scripts/train.py đọc val ở data/processed/instances_val.json và tìm ảnh (đệ quy) trong data/raw
local_proc, local_raw = Path('data/processed'), Path('data/raw')
local_proc.mkdir(parents=True, exist_ok=True)
shutil.copy2(ANN_DIR / 'instances_val.json', local_proc / 'instances_val.json')
VAL_ANN = local_proc / 'instances_val.json'
if local_raw.is_symlink() or local_raw.is_file():
    local_raw.unlink()
elif local_raw.exists():
    shutil.rmtree(local_raw)
try:
    os.symlink(IMG_ROOT.resolve(), local_raw, target_is_directory=True)
except OSError:
    shutil.copytree(IMG_ROOT / 'val', local_raw / 'val')  # máy không cho tạo symlink: chỉ cần ảnh val
print('✅ Dữ liệu sẵn sàng | val ảnh trong', local_raw)
""")

    md(r"""## 🏋️ Cell 4: Train song song (mỗi model 1 GPU) — có checkpoint, giới hạn thời gian, tự co số epoch

Mỗi model chạy trong một tiến trình riêng, log đầy đủ ghi vào `OUT/logs/train_<model>.log`. Notebook in tóm tắt tiến độ mỗi `MONITOR_EVERY_MIN` phút (epoch, loss, val mAP50, LR, thời gian/epoch). Nếu chỉ có 1 GPU, các model chạy lần lượt.""")
    code(r"""def run_done(run_dir, max_epochs):
    hist = read_history(run_dir)
    if not hist:
        return False
    return int(hist[-1]['epoch']) >= int(hist[-1].get('planned_epochs', max_epochs))

def minutes_left():
    return TIME_BUDGET_HOURS * 60 - (time.time() - NB_START) / 60 - EVAL_RESERVE_MIN

def log_tail(path, n_bytes=3000):
    try:
        with open(path, 'rb') as f:
            f.seek(0, 2); size = f.tell(); f.seek(max(0, size - n_bytes))
            text = f.read().decode('utf-8', errors='replace')
    except OSError:
        return ''
    parts = [p.strip() for p in text.replace('\r', '\n').split('\n') if p.strip()]
    return parts[-1][:140] if parts else ''

def build_cmd(model, cfg, time_limit):
    cmd = [sys.executable, '-u', 'scripts/train.py', '--model', model, '--epochs', cfg['epochs'],
           '--batch-size', cfg['batch_size'], '--grad-accum', cfg['grad_accum'], '--lr', cfg['lr'],
           '--img-size', cfg['img_size'], '--max-size', cfg['max_size'],
           '--lr-schedule', LR_SCHEDULE, '--min-lr-ratio', MIN_LR_RATIO,
           '--eval-interval', EVAL_INTERVAL, '--resume', '--auto-epochs',
           '--output_dir', CKPT_ROOT, '--train-ann', TRAIN_ANN, '--time-limit-min', f'{time_limit:.1f}']
    if 'num_proposals' in cfg:
        cmd += ['--num-proposals', cfg['num_proposals']]
    if 'num_stages' in cfg:
        cmd += ['--num-stages', cfg['num_stages']]
    return [str(c) for c in cmd]

def start_run(model, gpu):
    cfg = RUNS[model]
    log_path = OUT / 'logs' / f'train_{model}.log'
    log_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = build_cmd(model, cfg, minutes_left())
    env = os.environ.copy()
    env['PYTHONUNBUFFERED'] = '1'
    env['TQDM_MININTERVAL'] = '30'
    if gpu is not None:
        env['CUDA_VISIBLE_DEVICES'] = str(gpu)
    log = open(log_path, 'ab')
    log.write(f"\n===== {time.strftime('%Y-%m-%d %H:%M:%S')} GPU {gpu} {' '.join(cmd)}\n".encode())
    log.flush()
    proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env)
    print(f"▶️ {model} trên GPU {gpu} | batch {cfg['batch_size']}×{cfg['grad_accum']} | {cfg['img_size']}/{cfg['max_size']} "
          f"| tối đa {cfg['epochs']} epoch | ngân sách {minutes_left():.0f} phút")
    return {'proc': proc, 'log': log, 'log_path': log_path, 't0': time.time()}

def print_progress(running):
    print(f"\n--- {time.strftime('%H:%M:%S')} | đã chạy {(time.time() - NB_START) / 3600:.2f} giờ | còn {minutes_left():.0f} phút ngân sách ---")
    for model, r in running.items():
        hist = read_history(CKPT_ROOT / model)
        if hist:
            h = hist[-1]
            best = max(x.get('val_mAP50', float('-inf')) for x in hist)
            print(f"{model:17s} epoch {h['epoch']}/{h.get('planned_epochs', RUNS[model]['epochs'])} | loss {h['loss']:.4f} | "
                  f"val mAP50 {h.get('val_mAP50', float('nan')):.4f} (best {best:.4f}) | lr {h.get('lr', 0):.2e} | "
                  f"{h.get('seconds', 0) / 60:.1f} phút/epoch")
        else:
            print(f'{model:17s} đang chạy epoch đầu…')
        print(f"{'':17s} {log_tail(r['log_path'])}")

gpus = list(range(N_GPUS)) if N_GPUS else [None]
queue = [m for m in RUNS if not run_done(CKPT_ROOT / m, RUNS[m]['epochs'])]
train_status = {m: 'done (từ version trước)' for m in RUNS if m not in queue}
running, free = {}, list(gpus)
last_report = 0.0
while queue or running:
    while queue and free:
        if minutes_left() < 15:
            for m in queue:
                train_status[m] = 'not started (hết ngân sách thời gian)'
            queue = []
            break
        model = queue.pop(0)
        running[model] = {**start_run(model, free[0]), 'gpu': free.pop(0)}
    for model in list(running):
        r = running[model]
        rc = r['proc'].poll()
        if rc is None:
            continue
        r['log'].close()
        free.append(r['gpu'])
        del running[model]
        hist = read_history(CKPT_ROOT / model)
        cfg = RUNS[model]
        if rc != 0 and 'out of memory' in log_tail(r['log_path'], 20000).lower() and cfg['batch_size'] > 1:
            cfg['grad_accum'] *= cfg['batch_size']
            cfg['batch_size'] = 1
            print(f'⚠️ {model}: hết bộ nhớ GPU → chạy lại với batch 1 × {cfg["grad_accum"]} (cùng batch hiệu dụng)')
            queue.insert(0, model)
            continue
        if rc != 0:
            train_status[model] = f'FAILED (exit {rc}, {len(hist)} epoch) - xem logs/train_{model}.log'
        elif run_done(CKPT_ROOT / model, cfg['epochs']):
            train_status[model] = f'done ({len(hist)} epoch)'
        else:
            train_status[model] = f'partial ({len(hist)} epoch, hết giờ: chạy version sau để train tiếp)'
        print(f"⏹️ {model}: {train_status[model]} sau {(time.time() - r['t0']) / 60:.0f} phút")
        (OUT / 'train_status.json').write_text(json.dumps(train_status, indent=2, ensure_ascii=False), encoding='utf-8')
    if running and time.time() - last_report >= MONITOR_EVERY_MIN * 60:
        print_progress(running)
        last_report = time.time()
    if running:
        time.sleep(POLL_SECONDS)

(OUT / 'train_status.json').write_text(json.dumps(train_status, indent=2, ensure_ascii=False), encoding='utf-8')
print('\n=== Tổng kết train ===')
for k, v in train_status.items():
    print(f'{k:17s} {v}')
""")

    md(r"""## 📊 Cell 5: Đánh giá `best.pth` trên val & so sánh với notebook 05

Mọi con số đọc từ `scripts/evaluate.py` (COCO eval). Cấu hình model (độ phân giải, số proposal/stage) được khôi phục từ checkpoint. Cột `nb05_*` là kết quả notebook 05 (5 epoch, 800/1333) để tham khảo; cả hai đều chọn và báo cáo trên cùng tập val.""")
    code(r"""import csv
import pandas as pd
import matplotlib.pyplot as plt

def run_logged(cmd, log_path):
    log_path.parent.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env['PYTHONUNBUFFERED'] = '1'
    if N_GPUS:
        env['CUDA_VISIBLE_DEVICES'] = '0'
    with open(log_path, 'a', encoding='utf-8') as log:
        res = subprocess.run([str(c) for c in cmd], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=env, text=True)
        log.write(res.stdout)
    print(res.stdout[-1500:])
    return res.returncode

rows = []
for model in RUNS:
    run_dir = CKPT_ROOT / model
    ckpt = run_dir / 'best.pth'
    if not ckpt.is_file():
        print(f'⚠️ {model}: không có best.pth, bỏ qua.')
        continue
    eval_dir = OUT / 'eval' / model
    rc = run_logged([sys.executable, '-u', 'scripts/evaluate.py', '--model', model, '--checkpoint', ckpt,
                     '--val_ann', VAL_ANN, '--img_dir', local_raw, '--output_dir', eval_dir], OUT / 'logs' / f'eval_{model}.log')
    metrics_csv = eval_dir / 'metrics.csv'
    if rc != 0 or not metrics_csv.is_file():
        print(f'❌ {model}: đánh giá lỗi (exit {rc})')
        continue
    with open(metrics_csv, newline='', encoding='utf-8') as f:
        m = next(csv.DictReader(f))
    hist = read_history(run_dir)
    best = max(hist, key=lambda h: h.get('val_mAP50', float('-inf')))
    row = {'model': model, 'data': DATASET, 'epochs': len(hist), 'best_epoch': best['epoch'],
           'img': f"{RUNS[model]['img_size']}/{RUNS[model]['max_size']}"}
    for k in ['mAP50', 'mAP50_95', 'AP_Caries', 'AP_DeepCaries', 'AP_PeriapicalLesion', 'AP_ImpactedTooth', 'latency_ms']:
        if k in m and m[k] not in ('', None):
            row[k] = float(m[k])
    ref = REFERENCE_05.get(model, {}) if DATASET == 'augmented' else {}
    row['nb05_mAP50'] = ref.get('mAP50')
    row['nb05_mAP50_95'] = ref.get('mAP50_95')
    rows.append(row)

if rows:
    table = pd.DataFrame(rows)
    table.to_csv(OUT / 'results_table.csv', index=False)
    display(table.style.format({c: '{:.4f}' for c in table.columns if c.startswith(('mAP', 'AP_', 'nb05'))}, na_rep='-'))
    print('Đã lưu', OUT / 'results_table.csv')
else:
    print('Chưa có model nào được đánh giá.')

fig, axes = plt.subplots(2, len(RUNS), figsize=(6 * len(RUNS), 7), squeeze=False)
for col, model in enumerate(RUNS):
    hist = read_history(CKPT_ROOT / model)
    if not hist:
        continue
    ep = [h['epoch'] for h in hist]
    axes[0][col].plot(ep, [h.get('val_mAP50', float('nan')) for h in hist], 'b-o', ms=3, label='val mAP50')
    axes[0][col].plot(ep, [h.get('val_mAP50_95', float('nan')) for h in hist], 'g-s', ms=3, label='val mAP50-95')
    if model in REFERENCE_05 and DATASET == 'augmented':
        axes[0][col].axhline(REFERENCE_05[model]['mAP50'], color='gray', ls='--', label='nb05 mAP50')
    axes[0][col].set_title(model); axes[0][col].legend(); axes[0][col].grid(alpha=0.3)
    axes[1][col].plot(ep, [h['loss'] for h in hist], 'r-', label='train loss')
    ax2 = axes[1][col].twinx()
    ax2.plot(ep, [h.get('lr', float('nan')) for h in hist], 'k:', label='lr')
    axes[1][col].set_xlabel('epoch'); axes[1][col].legend(loc='upper right'); axes[1][col].grid(alpha=0.3)
plt.tight_layout(); plt.savefig(OUT / 'training_curves.png', dpi=100); plt.show()
""")

    md(r"""## 📦 Cell 6: Gói kết quả nhẹ để tải về

`results_small.zip` chứa bảng kết quả, đường cong, history, trạng thái và log (không có `.pth`). Checkpoint vẫn nằm trong `OUT/checkpoints` để version sau train tiếp hoặc để dùng suy luận.""")
    code(r"""small = Path(OUTPUT_ROOT) / 'results_small.zip'
with zipfile.ZipFile(small, 'w', zipfile.ZIP_DEFLATED) as z:
    for p in sorted(OUT.rglob('*')):
        if p.is_file() and p.suffix != '.pth':
            z.write(p, p.relative_to(OUT.parent))
total_gb = sum(p.stat().st_size for p in OUT.rglob('*') if p.is_file()) / 1024**3
print(f'{small} ({small.stat().st_size / 1024**2:.1f} MB) | toàn bộ {OUT}: {total_gb:.2f} GB')
print(f'Tổng thời gian notebook: {(time.time() - NB_START) / 3600:.2f} giờ')
print(json.dumps(json.loads((OUT / 'train_status.json').read_text(encoding='utf-8')), indent=2, ensure_ascii=False))
""")
    return cells


def create_notebook():
    nb = {
        "cells": build_cells(),
        "metadata": {
            "kaggle": {"accelerator": "nvidiaTeslaT4", "isInternetEnabled": True, "isGpuEnabled": True,
                       "language": "python", "sourceType": "notebook"},
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python"},
        },
        "nbformat": 4,
        "nbformat_minor": 4,
    }
    out_file = Path(__file__).resolve().parent.parent / "notebooks" / "07_kaggle_dentex_train_augmented_long.ipynb"
    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_text(json.dumps(nb, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Generated notebook at: {out_file}")


if __name__ == "__main__":
    create_notebook()
