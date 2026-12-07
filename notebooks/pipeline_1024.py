"""Pipeline TA-DVC hybrid chạy trên Colab T4 (sinh tự động từ tad_hybrid_mot17.ipynb).
   Sinh bởi build/gen_colab.py — đừng sửa tay.
"""

# ================= launcher: dữ liệu + môi trường Colab =================
import os, sys, subprocess, zipfile, urllib.request, shutil, pathlib
os.environ.setdefault("MPLBACKEND", "Agg")
import matplotlib; matplotlib.use("Agg", force=True)

ROOT = "/content/mot17"
SEQS = ["MOT17-02-FRCNN", "MOT17-04-FRCNN", "MOT17-05-FRCNN", "MOT17-09-FRCNN",
        "MOT17-10-FRCNN", "MOT17-11-FRCNN", "MOT17-13-FRCNN"]

def need_data():
    return not os.path.isdir(os.path.join(ROOT, "MOT17", "train", "MOT17-02-FRCNN"))

if need_data():
    tok = os.environ.get("KAGGLE_TOKEN", "").strip()
    assert tok, "thiếu KAGGLE_TOKEN"
    zp = "/content/mot17.zip"
    if not os.path.exists(zp) or os.path.getsize(zp) < 2**30:
        req = urllib.request.Request("https://www.kaggle.com/api/v1/datasets/download/ahmedsamir1598/mot17challenge",
                                     headers={"Authorization": f"Bearer {tok}"})
        t0 = time_tmp = __import__("time").time()
        with urllib.request.urlopen(req, timeout=1800) as r, open(zp, "wb") as f:
            shutil.copyfileobj(r, f, 1 << 22)
        print(f"tải dataset: {os.path.getsize(zp)/2**30:.2f} GB trong {__import__('time').time()-t0:.0f}s")
    os.makedirs(ROOT, exist_ok=True)
    with zipfile.ZipFile(zp) as z:
        keep = [n for n in z.namelist()
                if any(f"MOT17/train/{s}/" in n for s in SEQS) and n.endswith((".jpg", ".ini", ".txt"))]
        print("giải nén", len(keep), "file")
        z.extractall(ROOT, members=keep)
    print("xong dữ liệu:", ROOT)

# /kaggle là read-only trên Colab -> dò dữ liệu qua MOT17_ROOT, ghi ra /content/working
os.makedirs("/content/working", exist_ok=True)
os.environ["MOT17_ROOT"] = ROOT
os.environ["OUT_DIR"] = "/content/working"

# gói phụ thuộc, giữ nguyên numpy của máy
import numpy as _np
open("/tmp/np_constraint.txt", "w").write(f"numpy=={_np.__version__}\n")
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-c", "/tmp/np_constraint.txt",
                "ultralytics", "lap", "pytorch-msssim", "motmetrics", "imageio-ffmpeg"], check=True)
import importlib
for m in ("numpy", "cv2", "pandas", "ultralytics", "motmetrics", "pytorch_msssim"):
    importlib.import_module(m)
print("deps OK |", _np.__version__)
# =======================================================================

import os, glob, math, random, re, time, json, shutil, tempfile, configparser, subprocess
import numpy as np, cv2, pandas as pd
import torch, torch.nn as nn, torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import matplotlib.pyplot as plt
from tqdm.auto import tqdm
from scipy.optimize import linear_sum_assignment

if not hasattr(np, 'asfarray'):                     # motmetrics cũ dùng np.asfarray
    np.asfarray = lambda a, dtype=np.float64: np.asarray(a, dtype=dtype)

# ===== Cấu hình =====
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
torch.backends.cudnn.benchmark = True
random.seed(0); np.random.seed(0); torch.manual_seed(0)

OUT        = os.environ.get('OUT_DIR', '/kaggle/working')
DET_W      = 'yolov8s.pt'
TARGET_H   = 576            # chiều cao làm việc; bề rộng làm tròn bội 64
CHUNK      = 150            # số khung mỗi đoạn đánh giá
T_BUDGET_H = 3.5            # ngân sách giờ cho cả notebook; quá thì dừng và lưu
T_START    = time.time()
def left_h(): return T_BUDGET_H - (time.time() - T_START) / 3600

GOP        = 8              # ràng buộc low-latency của đề tài
MOT_CONF   = 0.25           # ngưỡng conf khi tính MOT (tracker vẫn chạy ở conf thấp)
DET_CONF   = 0.05           # ngưỡng thấp để AP@50 có đủ điểm trên đường PR

ENC_BASE   = dict(preset='medium', keyint=GOP, bframes=3, tune=None)
CRF_ANCHOR = [28, 32, 36]
ENC_ANCHOR = dict(preset='veryfast', keyint=GOP, bframes=0, tune='zerolatency')   # tune=None vì zerolatency ép bf=0   # lớp 1 đã thắng: medium + B-frame, vẫn GOP=8
AQ_STR     = 'aq-mode=3:aq-strength=1.2'                    # AQ mạnh = phân bổ bit theo nội dung, không cần side info
ZONE_DQ    = 3                                             # biên QP theo khung nhỏ hơn vòng trước (±6 quá tay)
CRF_BASE   = [30, 34, 38]         # x265 đều
CRF_ZONE   = [28, 32, 36, 40, 44]         # x265 + QP offset theo tỉ lệ ROI của khung
CRF_PLATE  = [24, 30, 36, 42]             # x265 2 lớp: fg = crf, bg = crf + PLATE_DQ
PLATE_DQ   = 14
CRF_ORACLE = []                     # plate dùng hộp GT (cận trên, không thực tế)
CRF_Q      = []                 # roi-qp: 1 stream, QP theo khung + AQ
CRF_AQ     = [34]                         # chỉ AQ, không zones (tách tác dụng)
RESTORE_ON = {'x265': [34]}   # điểm có thêm bản +restore
RUN_RESTORE = True          # lớp 3: train mạng khôi phục trước khi đo
RESTORE_ITERS = 6000        # vòng 3: train lâu hơn (vòng 2 chỉ 1500)
DET_ITERS     = 2500        # khởi động tiếp từ ckpt rồi thêm detection loss
LAM_DET       = 0.3
BANK_N = 800               # số mẫu (giải mã t, giải mã t-1, gốc t + hộp GT) sinh bằng x265 thật
RESTORE_CKPT = f'{OUT}/restorer_v2.pt'
DET_CKPT     = f'{OUT}/restorer_v3.pt'
DET2_CKPT    = f'{OUT}/restorer_v3b.pt'   # bản sửa: bỏ hinge (hinge luôn = 0) 
TARGET_BPP = [0.02, 0.03, 0.04]

_roots = [r for r in (os.environ.get('MOT17_ROOT', ''), '/kaggle/input', '/content/mot17', '/content') if r and os.path.isdir(r)]
cands = []
for _r in _roots:
    cands += glob.glob(os.path.join(_r, '**', 'MOT17-02-FRCNN'), recursive=True)
assert cands, 'Không thấy MOT17-02-FRCNN'
TRAIN_DIR = os.path.dirname(cands[0])

TRAIN_SEQS = ['MOT17-02-FRCNN', 'MOT17-04-FRCNN', 'MOT17-10-FRCNN', 'MOT17-11-FRCNN', 'MOT17-13-FRCNN']
EVAL_SEQS  = [('MOT17-05-FRCNN', [1, 301, 601]), ('MOT17-09-FRCNN', [1, 151, 301])]      # giữ lại, không train
SEEN_SEQS  = []                                   # 1 đoạn/chuỗi để kiểm tra
EVAL_ALL   = EVAL_SEQS + SEEN_SEQS                                            # đủ 7 chuỗi

RES_CSV   = f'{OUT}/results.csv'
TRK_CSV   = f'{OUT}/tracks.csv'  # nhật ký track, để chấm lại mà không phải chạy tracker
print('TRAIN_DIR =', TRAIN_DIR, '| device =', DEVICE, '| giờ còn lại', round(left_h(), 2))
print('chuỗi đánh giá:', [s for s, _ in EVAL_ALL])

# ===== 1. Dữ liệu MOT17 =====
def seq_info(seq_dir):
    cp = configparser.ConfigParser(); cp.read(os.path.join(seq_dir, 'seqinfo.ini'))
    s = cp['Sequence']
    return int(s['imWidth']), int(s['imHeight']), float(s['frameRate']), int(s['seqLength'])

def target_size(w, h):
    nh = TARGET_H
    return 1024, nh   # hình học gốc của neural baseline, áp cho cả 3 phương pháp

def _gt_raw(seq_dir):
    return np.loadtxt(os.path.join(seq_dir, 'gt', 'gt.txt'), delimiter=',')

def _gt_dict(g, sx, sy, frames=None):
    out = {}
    for f in np.unique(g[:, 0]).astype(int):
        if frames is not None and f not in frames: continue
        r = g[g[:, 0] == f]
        b = r[:, 2:6].copy(); b[:, [0, 2]] *= sx; b[:, [1, 3]] *= sy
        out[f] = (r[:, 1].astype(int), b)
    return out

DIST_CLASSES = (2, 7, 8, 12)     # person-on-vehicle, static person, distractor, reflection

def load_gt(seq_dir, sx, sy, frames=None):
    """Người đi bộ đang hoạt động (conf=1, class=1) — tập tính MOTA/HOTA."""
    g = _gt_raw(seq_dir)
    g = g[(g[:, 6] == 1) & (g[:, 7] == 1)]
    return _gt_dict(g, sx, sy, frames)

def load_dist(seq_dir, sx, sy, frames=None):
    """Vùng bỏ qua: mọi box thuộc lớp distractor, bất kể conf."""
    g = _gt_raw(seq_dir)
    g = g[np.isin(g[:, 7].astype(int), DIST_CLASSES)]
    return _gt_dict(g, sx, sy, frames)

def read_frame(seq_dir, f, nw, nh):
    img = cv2.imread(os.path.join(seq_dir, 'img1', f'{f:06d}.jpg'))
    img = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

def gt_mask(gt, n, H, W):
    """Mặt nạ hộp GT (không feather) — chỉ dùng để báo PSNR_in / PSNR_out cho công bằng."""
    m = np.zeros((n, H, W, 1), np.float32)
    for i in range(n):
        if i in gt:
            for x, y, bw, bh in gt[i][1]:
                m[i, max(int(y), 0):max(int(y + bh), 0), max(int(x), 0):max(int(x + bw), 0)] = 1
    return m

def load_chunk(seq, start=1, n=CHUNK):
    d = os.path.join(TRAIN_DIR, seq)
    w, h, fps, L = seq_info(d); nw, nh = target_size(w, h)
    n = min(n, L - start + 1)
    idx = range(start, start + n)
    frames = np.stack([read_frame(d, f, nw, nh) for f in idx])
    gt   = load_gt(d, nw / w, nh / h, set(idx))
    dist = load_dist(d, nw / w, nh / h, set(idx))
    return frames, {f - start: gt[f] for f in idx if f in gt}, {f - start: dist[f] for f in idx if f in dist}, gt_mask({f - start: gt[f] for f in idx if f in gt}, n, nh, nw), fps

fr, g, dd, gm, fps0 = load_chunk('MOT17-09-FRCNN', 1, 8)
print('thử:', fr.shape, '| gt khung 0:', 0 if 0 not in g else len(g[0][0]), '| distractor khung 0:', len(dd.get(0, (0, 0))[0]), '| fps', fps0)

# ===== 2. Đo lường: IoU, MOTA/IDF1/recall (có distractor), HOTA, AP@50, PSNR =====
def iou_xywh(a, b):
    a, b = np.asarray(a, float).reshape(-1, 4), np.asarray(b, float).reshape(-1, 4)
    if not len(a) or not len(b): return np.zeros((len(a), len(b)))
    iw = np.clip(np.minimum(a[:, None, 0] + a[:, None, 2], b[None, :, 0] + b[None, :, 2]) - np.maximum(a[:, None, 0], b[None, :, 0]), 0, None)
    ih = np.clip(np.minimum(a[:, None, 1] + a[:, None, 3], b[None, :, 1] + b[None, :, 3]) - np.maximum(a[:, None, 1], b[None, :, 1]), 0, None)
    inter = iw * ih
    return inter / np.maximum(a[:, None, 2] * a[:, None, 3] + b[None, :, 2] * b[None, :, 3] - inter, 1e-9)

def mot_metrics(gt, tr, n, dist=None, iou_thr=0.5):
    """MOT chuẩn + khử distractor: box trùng vùng bỏ qua bị loại khỏi FP, đếm riêng vào FP_dist."""
    import motmetrics as mm
    acc, empty = mm.MOTAccumulator(auto_id=True), (np.zeros(0, int), np.zeros((0, 4)))
    fp_dist = 0
    for f in range(n):
        gid, gb = gt.get(f, empty)
        tid, tb = tr.get(f, empty)
        if dist and f in dist and len(tid):
            d2 = 1.0 - iou_xywh(dist[f][1], tb)
            keep = ~(d2 < 1.0 - iou_thr).any(0)
            fp_dist += int((~keep).sum()); tid, tb = tid[keep], tb[keep]
        d = (1.0 - iou_xywh(gb, tb)) if (len(gid) and len(tid)) else np.full((len(gid), len(tid)), np.nan)
        if d.size: d[d > 1.0 - iou_thr] = np.nan
        acc.update(gid.tolist(), tid.tolist(), d)
    s = mm.metrics.create().compute(
        acc, metrics=['mota', 'idf1', 'num_false_positives', 'num_misses', 'num_switches', 'num_detections'], name='x')
    v = lambda k: float(s[k].iloc[0])
    det, miss, fp = v('num_detections'), v('num_misses'), v('num_false_positives')
    return dict(MOTA=100 * v('mota'), IDF1=100 * v('idf1'), FP=fp, FN=miss, IDsw=v('num_switches'),
                Recall=100 * det / max(det + miss, 1), Prec=100 * det / max(det + fp, 1), FP_dist=fp_dist)

def hota(gt, tr, n):
    gids = sorted({i for v in gt.values() for i in v[0]}); tids = sorted({i for v in tr.values() for i in v[0]})
    if not gids or not tids: return 0.0
    gmap = {g: k for k, g in enumerate(gids)}; tmap = {t: k for k, t in enumerate(tids)}
    G, T = len(gids), len(tids)
    gc, tc, pot, per = np.zeros(G), np.zeros(T), np.zeros((G, T)), []
    for f in range(n):
        gi = np.array([gmap[i] for i in gt[f][0]], int) if f in gt else np.zeros(0, int)
        ti = np.array([tmap[i] for i in tr[f][0]], int) if f in tr else np.zeros(0, int)
        gc[gi] += 1; tc[ti] += 1; S = None
        if len(gi) and len(ti):
            S = iou_xywh(gt[f][1], tr[f][1]); pot[np.ix_(gi, ti)] += S
        per.append((gi, ti, S))
    gs = pot / np.maximum(gc[:, None] + tc[None, :] - pot, 1e-9)
    vals = []
    for a in np.arange(0.05, 0.96, 0.05):
        TP = FN = FP = 0; M = np.zeros((G, T))
        for gi, ti, S in per:
            if S is None: FN += len(gi); FP += len(ti); continue
            r, c = linear_sum_assignment(-(gs[np.ix_(gi, ti)] * S))
            ok = S[r, c] >= a - 1e-9; r, c = r[ok], c[ok]
            TP += len(r); FN += len(gi) - len(r); FP += len(ti) - len(r); M[gi[r], ti[c]] += 1
        ass = M / np.maximum(gc[:, None] + tc[None, :] - M, 1e-9)
        vals.append(np.sqrt(TP / max(TP + FN + FP, 1) * (M * ass).sum() / max(TP, 1)))
    return float(np.mean(vals))

def ap50(gt, tr, n, iou_thr=0.5):
    """AP@0.5 kiểu VOC trên đầu ra tracker (một lượt forward)."""
    dets = [(float(c[k]), f, b[k]) for f, (_, b, c) in tr.items() for k in range(len(b))]
    if not dets: return 0.0
    dets.sort(key=lambda x: -x[0])
    used = {f: np.zeros(len(gt[f][1]), bool) for f in gt}
    tp = np.zeros(len(dets))
    for i, (_, f, b) in enumerate(dets):
        if f not in gt or not len(gt[f][1]): continue
        ious = np.where(used[f], -1.0, iou_xywh(b[None], gt[f][1])[0])
        j = int(np.argmax(ious))
        if ious[j] >= iou_thr: used[f][j] = True; tp[i] = 1
    npos = sum(len(v[1]) for v in gt.values())
    if not npos: return 0.0
    ctp, cfp = np.cumsum(tp), np.cumsum(1 - tp)
    rec, prec = ctp / npos, ctp / np.maximum(ctp + cfp, 1e-9)
    rec = np.concatenate([[0], rec, [1]]); prec = np.concatenate([[0], prec, [0]])
    for k in range(len(prec) - 2, -1, -1): prec[k] = max(prec[k], prec[k + 1])
    idx = np.where(rec[1:] != rec[:-1])[0]
    return float(100 * np.sum((rec[idx + 1] - rec[idx]) * prec[idx + 1]))

def quality(ref, rec, mask=None, bs=10):
    from pytorch_msssim import ms_ssim
    ps, ms, pin, pout = [], [], [], []
    for i in range(0, len(ref), bs):
        a = torch.from_numpy(ref[i:i + bs]).permute(0, 3, 1, 2).float().to(DEVICE)
        b = torch.from_numpy(rec[i:i + bs]).permute(0, 3, 1, 2).float().to(DEVICE)
        mse = ((a - b) ** 2).mean((1, 2, 3)).clamp_min(1e-10)
        ps += (10 * torch.log10(255 ** 2 / mse)).tolist()
        ms += ms_ssim(a, b, data_range=255, size_average=False).tolist()
        if mask is not None:
            m = torch.from_numpy(mask[i:i + bs]).permute(0, 3, 1, 2).float().to(DEVICE)
            for k in range(a.shape[0]):
                for sel, acc in ((m[k] > 0.5, pin), (m[k] <= 0.5, pout)):
                    if int(sel.sum()) >= 16:
                        e = ((a[k] - b[k]) ** 2)[sel.expand_as(a[k])].mean().clamp_min(1e-10)
                        acc.append((10 * torch.log10(255 ** 2 / e)).item())
    out = dict(PSNR=float(np.mean(ps)), MSSSIM=float(np.mean(ms)))
    if mask is not None:
        out['PSNR_in'] = float(np.mean(pin)) if pin else float('nan')
        out['PSNR_out'] = float(np.mean(pout)) if pout else float('nan')
    return out

# ===== 3. Tracker: một lượt, lưu track ra CSV =====
def run_tracker(frames, weights=None, imgsz=1024):
    from ultralytics import YOLO
    det = YOLO(weights or DET_W)
    out = {}
    for i, fr in enumerate(frames):
        r = det.track(np.ascontiguousarray(fr[:, :, ::-1]), persist=True, tracker='bytetrack.yaml', classes=[0],
                      conf=DET_CONF, imgsz=imgsz, device=0 if DEVICE == 'cuda' else 'cpu', verbose=False)[0]
        if r.boxes is not None and len(r.boxes):
            b = r.boxes.xyxy.cpu().numpy(); cf = r.boxes.conf.cpu().numpy()
            bb = np.stack([b[:, 0], b[:, 1], b[:, 2] - b[:, 0], b[:, 3] - b[:, 1]], 1)
            ids = r.boxes.id.int().cpu().numpy() if r.boxes.id is not None else -np.ones(len(b), int)
            out[i] = (ids, bb, cf)
    return out

def mot_view(tr, conf=MOT_CONF):
    """Bỏ track conf thấp trước khi tính MOT; AP@50 vẫn dùng toàn bộ."""
    keep = {f: (v[0][v[2] >= conf], v[1][v[2] >= conf]) for f, v in tr.items() if (v[2] >= conf).any()}
    return keep

def queue_tracks(rows, cid, method, point, tr):
    for f, (ids, b, c) in tr.items():
        for k in range(len(b)):
            rows.append(dict(chunk=cid, method=method, point=str(point), frame=f, id=int(ids[k]),
                             x=float(b[k, 0]), y=float(b[k, 1]), w=float(b[k, 2]), h=float(b[k, 3]), conf=float(c[k])))

# ===== 4. Codec: x265 qua ffmpeg, đo bit thật =====
_FF = None
def get_ffmpeg():
    global _FF
    if _FF is None:
        exe = shutil.which('ffmpeg')
        ok = exe and 'libx265' in subprocess.run([exe, '-hide_banner', '-encoders'], capture_output=True, text=True).stdout
        if not ok:
            import imageio_ffmpeg
            exe = imageio_ffmpeg.get_ffmpeg_exe()
        _FF = exe
    return _FF

def x265_params(keyint=GOP, bframes=0, zones=None, extra=''):
    p = f'keyint={keyint}:min-keyint={keyint}:scenecut=0:bframes={bframes}:log-level=error'
    if zones: p += f':zones={zones}'
    if extra: p += ':' + extra
    return p

def encode_x265(frames, fps, crf, preset='veryfast', keyint=GOP, bframes=0, zones=None, extra='', tune='zerolatency'):
    """Encode + decode, trả (khung đã giải mã, số bit thật của file)."""
    ff, tmp = get_ffmpeg(), tempfile.mkdtemp()
    out = f'{tmp}/o.mp4'
    N, H, W, _ = frames.shape
    cmd = [ff, '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{W}x{H}',
           '-r', str(fps), '-i', '-', '-c:v', 'libx265', '-preset', preset, '-crf', str(crf)]
    if tune: cmd += ['-tune', tune]          # zerolatency ép bframes=0 -> chỉ dùng khi bframes=0
    cmd += ['-pix_fmt', 'yuv420p', '-x265-params', x265_params(keyint, bframes, zones, extra), out]
    subprocess.run(cmd, input=frames.tobytes(), check=True)
    bits = os.path.getsize(out) * 8
    raw = subprocess.run([ff, '-loglevel', 'error', '-i', out, '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-'],
                         capture_output=True, check=True).stdout
    rec = np.frombuffer(raw, np.uint8).reshape(-1, H, W, 3)[:N]
    shutil.rmtree(tmp, ignore_errors=True)
    return rec.copy(), bits

_BASE_GRAY = None
def flat_gray(h=64, w=64, fps=30):
    """Giá trị RGB thực của mảng phẳng 128 sau round-trip yuv420p (đo, không giả định là 128)."""
    global _BASE_GRAY
    if _BASE_GRAY is None:
        f = np.full((4, h, w, 3), 128, np.uint8)
        rec, _ = encode_x265(f, fps, 20)
        _BASE_GRAY = rec.reshape(-1, 3).mean(0)
    return _BASE_GRAY

def zones_from_share(share, qp_base, dq=6):
    """x265 `zones` đặt QP TUYỆT ĐỐI cho từng khoảng khung (không phải offset như tài liệu hay hiểu).
    Chia 2 dải theo trung vị tỉ lệ ROI: khung nhiều ROI nhận QP thấp hơn qp_base - dq."""
    if share is None or qp_base is None: return None
    band = (share > np.median(share)).astype(int)
    zs = []
    for b, q in ((0, qp_base + dq), (1, qp_base - dq)):
        idx = np.where(band == b)[0]
        if not len(idx): continue
        for r in np.split(idx, np.where(np.diff(idx) != 1)[0] + 1):
            zs.append((int(r[0]), int(r[-1]), int(np.clip(round(q), 1, 51))))
    zs.sort()                                            # x265 tra zone theo thứ tự khung
    return '/'.join(f'{a},{b},q={q}' for a, b, q in zs)

def avg_qp(frames, fps, crf, **enc):
    """CRF của x265 là chỉ số chất lượng, không phải QP. Log info in ra 'Avg QP:x.xx' -> đọc lại."""
    kw = dict(preset='veryfast', keyint=GOP, bframes=0, tune='zerolatency'); kw.update(enc)
    tune = kw.pop('tune', None)
    ff, tmp = get_ffmpeg(), tempfile.mkdtemp()
    out = f'{tmp}/o.mp4'; H, W = frames.shape[1:3]
    cmd = [ff, '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{W}x{H}',
           '-r', str(fps), '-i', '-', '-c:v', 'libx265', '-preset', kw['preset'], '-crf', str(crf)]
    if tune: cmd += ['-tune', tune]
    cmd += ['-pix_fmt', 'yuv420p', '-x265-params',
            x265_params(kw['keyint'], kw['bframes'], None, 'log-level=info'), out]
    p = subprocess.run(cmd, input=frames.tobytes(), capture_output=True)
    m = re.findall(r'Avg QP:([\d.]+)', p.stderr.decode('utf-8', 'replace'))
    shutil.rmtree(tmp, ignore_errors=True)
    return float(m[-1]) if m else float(crf)

def probe_zones(frames, fps, crf=36, dq=-12, **enc):
    """Kiểm tra `zones` có thật sự tác động (nếu không, x265 bỏ qua im lặng)."""
    _, b0 = encode_x265(frames, fps, crf, **enc)
    q = int(np.clip(round(avg_qp(frames, fps, crf, **enc)) + dq, 1, 51))
    _, b1 = encode_x265(frames, fps, crf, zones=f'0,{len(frames) - 1},q={q}', **enc)
    return b0, b1, b1 != b0

# ===== 5. ROI phía encoder =====
_DET = {}
def detect_boxes(frames, imgsz=1024, conf=0.25):
    from ultralytics import YOLO
    if 'm' not in _DET: _DET['m'] = YOLO(DET_W)
    out = {}
    for i, fr in enumerate(frames):
        r = _DET['m'].predict(np.ascontiguousarray(fr[:, :, ::-1]), classes=[0], conf=conf, imgsz=imgsz,
                              device=0 if DEVICE == 'cuda' else 'cpu', verbose=False)[0]
        if r.boxes is not None and len(r.boxes):
            b = r.boxes.xyxy.cpu().numpy()
            out[i] = np.stack([b[:, 0], b[:, 1], b[:, 2] - b[:, 0], b[:, 3] - b[:, 1]], 1)
    return out

def _stabilize(m, twin):
    """Ổn định mặt nạ theo thời gian: hợp với khung trước/sau trong ±twin."""
    if twin <= 0: return m
    o = m.copy()
    for s in range(1, twin + 1):
        o[s:] = np.maximum(o[s:], m[:-s]); o[:-s] = np.maximum(o[:-s], m[s:])
    return o

def hard_alpha(boxes, N, H, W, margin=0.10, twin=2):
    """Mặt nạ nhị phân (N,H,W,1) từ hộp: giãn biên, hợp theo thời gian."""
    m = np.zeros((N, H, W), np.float32)
    for i, b in boxes.items():
        for x, y, w, h in b:
            x0, y0 = int(max(x - margin * w, 0)), int(max(y - margin * h, 0))
            x1, y1 = int(min(x + w * (1 + margin), W)), int(min(y + h * (1 + margin), H))
            m[i, y0:y1, x0:x1] = 1
    return _stabilize(m, twin)[..., None]

def roi_share(boxes, N, H, W):
    return hard_alpha(boxes, N, H, W, margin=0.0, twin=0)[..., 0].reshape(N, -1).mean(1)

def recover_mask(recA, thr=10, close=15, dil=1, twin=1):
    """Mặt nạ giải mã được từ chính lớp foreground (nền phẳng): không tốn bit phụ."""
    base = flat_gray()
    d = np.abs(recA.astype(np.int16) - base[None, None, None, :]).max(-1)
    m = (d > thr).astype(np.uint8)
    k = np.ones((close, close), np.uint8)
    m = np.stack([cv2.morphologyEx(x, cv2.MORPH_CLOSE, k) for x in m])
    m = np.stack([cv2.dilate(x, np.ones((dil, dil), np.uint8)) for x in m])
    return _stabilize(m.astype(np.float32), twin)[..., None]

def plate_roi(frames, a, fps, crf_fg, crf_bg, sigma=8):
    """ROI không gian bằng 2 lớp: (fg giữ nguyên pixel người trên nền phẳng) + (bg nén mạnh)."""
    crf_fg, crf_bg = int(np.clip(crf_fg, 0, 51)), int(np.clip(crf_bg, 0, 51))   # x265 chỉ nhận CRF 0..51
    n = len(frames)
    k = int(sigma * 6) | 1
    blur = np.stack([cv2.GaussianBlur(f, (k, k), sigma) for f in frames]).astype(np.float32)
    fg = (frames * a + (1 - a) * 128.0).round().clip(0, 255).astype(np.uint8)
    bg = (frames * (1 - a) + a * blur).round().clip(0, 255).astype(np.uint8)
    recA, bA = encode_x265(fg, fps, crf_fg)
    recB, bB = encode_x265(bg, fps, crf_bg)
    m = recover_mask(recA)
    comp = (m * recA.astype(np.float32) + (1 - m) * recB.astype(np.float32)).round().clip(0, 255).astype(np.uint8)
    assert comp.shape[0] == n
    return comp, bA + bB, bA, bB, m


# ===== 6. Mạng khôi phục ở decoder (lớp 3) =====
class RB(nn.Module):
    def __init__(self, c):
        super().__init__(); self.c1 = nn.Conv2d(c, c, 3, 1, 1); self.c2 = nn.Conv2d(c, c, 3, 1, 1); self.a = nn.ReLU()
    def forward(self, x): return x + self.c2(self.a(self.c1(self.a(x))))

class Restorer(nn.Module):
    """Vào: frame hiện tại + frame trước (đã giải mã). Ra: residual cộng vào frame hiện tại."""
    def __init__(self, base=32):
        super().__init__()
        self.e1 = nn.Sequential(nn.Conv2d(6, base, 3, 1, 1), nn.ReLU(), RB(base))
        self.e2 = nn.Sequential(nn.Conv2d(base, base * 2, 3, 2, 1), nn.ReLU(), RB(base * 2))
        self.e3 = nn.Sequential(nn.Conv2d(base * 2, base * 4, 3, 2, 1), nn.ReLU(), RB(base * 4))
        self.d2 = nn.Sequential(nn.Conv2d(base * 4 + base * 2, base * 2, 3, 1, 1), nn.ReLU(), RB(base * 2))
        self.d1 = nn.Sequential(nn.Conv2d(base * 2 + base, base, 3, 1, 1), nn.ReLU(), RB(base))
        self.out = nn.Conv2d(base, 3, 3, 1, 1)
    def forward(self, cur, prev):
        a = self.e1(torch.cat([cur, prev], 1)); b = self.e2(a); c = self.e3(b)
        y = self.d2(torch.cat([F.interpolate(c, scale_factor=2, mode='nearest'), b], 1))
        y = self.d1(torch.cat([F.interpolate(y, scale_factor=2, mode='nearest'), a], 1))
        return (cur + self.out(y)).clamp(0, 1)

class DetFeat(nn.Module):
    """Feature loss: đặc trưng YOLOv8s đóng băng (layer 6) — gradient chảy vào input, không vào trọng số."""
    def __init__(self, w=DET_W):
        super().__init__()
        from ultralytics import YOLO
        self.m = YOLO(w).model.float().eval()
        for p in self.m.parameters(): p.requires_grad_(False)
        self.f = None
        self.m.model[6].register_forward_hook(self._h)
    def _h(self, mod, inp, out): self.f = out
    def forward(self, x):
        self.m(x.float()); f = self.f; self.f = None
        return f

class DetLoss(nn.Module):
    """Detection loss thật: criterion của YOLOv8s với hộp GT, trọng số đóng băng.
    Hai cái bẫy đã gặp: (1) `m.args` phải là IterableSimpleNamespace chứ không phải dict,
    (2) criterion giữ `proj`/assigner theo device lúc khởi tạo -> phải tạo lại sau khi .to(DEVICE)."""
    def __init__(self, w=DET_W):
        super().__init__()
        from ultralytics import YOLO
        from ultralytics.cfg import get_cfg
        self.m = YOLO(w).model.float().eval()
        self.m.args = get_cfg()
        for p in self.m.parameters(): p.requires_grad_(False)
        self.crit = None
    def to(self, *a, **k):
        r = super().to(*a, **k); self.crit = None; return r
    def _criterion(self):
        if self.crit is None: self.crit = self.m.init_criterion()
        return self.crit
    def forward(self, imgs, boxes, nbox):
        dev = next(self.m.parameters()).device
        imgs, boxes, nbox = imgs.to(dev), boxes.to(dev), nbox.to(dev)
        B = imgs.shape[0]
        tot_box = int(nbox.sum())
        if tot_box == 0: return imgs.sum() * 0.0
        idx = torch.repeat_interleave(torch.arange(B, device=dev), nbox)
        bb = torch.cat([boxes[i, :int(nbox[i]), :4] for i in range(B)], 0)
        batch = {'img': imgs.float(), 'cls': torch.zeros((bb.shape[0], 1), device=dev),
                 'bboxes': bb, 'batch_idx': idx.float()}
        loss, _ = self._criterion()(self.m(imgs.float()), batch)
        return (loss.sum() if loss.dim() else loss) / float(tot_box)

def _crop_boxes(boxes, top, left, size):
    """Hộp GT (xywh, toạ độ ảnh đã resize) -> xywh chuẩn hoá trong crop, chỉ giữ hộp có tâm nằm trong crop."""
    out = np.zeros((40, 4), np.float32)
    if not len(boxes): return out, 0
    b = boxes.astype(np.float32).copy()
    b[:, 0] -= left; b[:, 1] -= top
    cx = b[:, 0] + b[:, 2] / 2; cy = b[:, 1] + b[:, 3] / 2
    ok = (cx >= 0) & (cx < size) & (cy >= 0) & (cy < size) & (b[:, 2] > 3) & (b[:, 3] > 3)
    b = b[ok][:40]
    if len(b):
        out[:len(b), 0] = np.clip(b[:, 0] / size, 0, 1)
        out[:len(b), 1] = np.clip(b[:, 1] / size, 0, 1)
        out[:len(b), 2] = np.clip(b[:, 2] / size, 0, 1)
        out[:len(b), 3] = np.clip(b[:, 3] / size, 0, 1)
    return out, len(b)

def build_bank(path, n, seqs, size=256, crfs=(34, 38, 42, 46), crop=(384, 640), fresh=False):
    """Sinh (giải mã t, giải mã t-1, gốc t, hộp GT) bằng x265 thật. Hộp GT là nhãn cho detection loss."""
    bpath, npath = path.replace('.npy', '_boxes.npy'), path.replace('.npy', '_nbox.npy')
    if os.path.exists(path) and os.path.exists(bpath) and not fresh:
        print('bank có sẵn:', path, np.load(path, mmap_mode='r').shape); return path
    arr = np.zeros((n, 3, size, size, 3), np.uint8)
    bxs = np.zeros((n, 40, 4), np.float32); nbs = np.zeros(n, np.int16)
    items = []
    for s in seqs:
        d = os.path.join(TRAIN_DIR, s); w, h, fps, L = seq_info(d); nw, nh = target_size(w, h)
        items.append((d, nw, nh, L, fps, load_gt(d, nw / w, nh / h)))
    ch, cw = crop
    for i in tqdm(range(n), desc='bank'):
        d, nw, nh, L, fps, gt = random.choice(items)
        f0 = random.randint(1, max(L - 3, 1))
        top, left = random.randint(0, nh - ch), random.randint(0, nw - cw)
        fr = np.stack([read_frame(d, f0 + k, nw, nh)[top:top + ch, left:left + cw] for k in range(3)])
        crf = random.choice(crfs)
        dec, _ = encode_x265(fr, fps, crf, **ENC_BASE)
        y0, x0 = random.randint(0, ch - size), random.randint(0, cw - size)
        arr[i, 0] = dec[1, y0:y0 + size, x0:x0 + size]
        arr[i, 1] = dec[0, y0:y0 + size, x0:x0 + size]
        arr[i, 2] = fr[1, y0:y0 + size, x0:x0 + size]
        bx, nb = _crop_boxes(gt.get(f0 + 1, (None, np.zeros((0, 4))))[1], top + y0, left + x0, size)
        bxs[i], nbs[i] = bx, nb
    np.save(path, arr); np.save(bpath, bxs); np.save(npath, nbs)
    print(f'bank: {arr.shape} | hộp GT: TB {nbs.mean():.1f} hộp/mẫu')
    return path

class BankDS(Dataset):
    def __init__(self, path, crop=224):
        self.a = np.load(path, mmap_mode='r'); self.c = crop
        self.b = np.load(path.replace('.npy', '_boxes.npy'), mmap_mode='r')
        self.n = np.load(path.replace('.npy', '_nbox.npy'), mmap_mode='r')
    def __len__(self): return len(self.a)
    def __getitem__(self, i):
        s = self.a.shape[-3]; c = self.c
        y, x = random.randint(0, s - c), random.randint(0, s - c)
        t = torch.from_numpy(np.ascontiguousarray(self.a[i, :, y:y + c, x:x + c])).permute(0, 3, 1, 2).float().div(255)
        flip = random.random() < 0.5
        if flip: t = torch.flip(t, [3])
        nb = int(self.n[i]); bx = torch.from_numpy(np.array(self.b[i], np.float32)).clone()
        if flip and nb: bx[:nb, 0] = 1.0 - bx[:nb, 0] - bx[:nb, 2]
        return t[0], t[1], t[2], bx, torch.tensor(nb)          # cur, prev, ref, boxes(40,4), nbox

def train_restorer(bank, iters=2400, bs=16, lr=2e-4, lam_feat=0.5, lam_det=0.0,
                   ckpt=f'{OUT}/restorer.pt', init=None):
    net = Restorer().to(DEVICE)
    if os.path.exists(ckpt):
        net.load_state_dict(torch.load(ckpt, map_location=DEVICE)); print('nạp lại', ckpt); return net
    if init and os.path.exists(init):
        net.load_state_dict(torch.load(init, map_location=DEVICE)); print('khởi động từ', init)
    feat = DetFeat().to(DEVICE)
    det = DetLoss().to(DEVICE) if lam_det > 0 else None
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=iters, pct_start=0.1)
    try: scaler = torch.amp.GradScaler('cuda', enabled=DEVICE == 'cuda')
    except Exception: scaler = torch.cuda.amp.GradScaler(enabled=DEVICE == 'cuda')
    size = np.load(bank, mmap_mode='r').shape[-3]
    ds = BankDS(bank, crop=min(224, size)); bs = max(1, min(bs, len(ds)))
    dl = DataLoader(ds, batch_size=bs, shuffle=True, num_workers=2, drop_last=len(ds) > bs, persistent_workers=True)
    it, step, run = iter(dl), 0, []
    pbar = tqdm(total=iters, desc='restorer' + ('+det' if det else ''))
    while step < iters:
        if left_h() < 0.6: print('hết giờ, dừng train'); break
        try: cur, prev, ref, bx, nb = next(it)
        except StopIteration: it = iter(dl); cur, prev, ref, bx, nb = next(it)
        cur, prev, ref, bx, nb = cur.to(DEVICE), prev.to(DEVICE), ref.to(DEVICE), bx.to(DEVICE), nb.to(DEVICE)
        with torch.no_grad(): fr = feat(ref).detach()
        with torch.autocast('cuda', enabled=DEVICE == 'cuda'):
            out = net(cur, prev)
        out = out.float().clamp(0, 1)
        l1 = F.l1_loss(out, ref)
        with torch.autocast('cuda', enabled=False):
            lf = F.mse_loss(feat(out), fr)
        loss = l1 + lam_feat * lf
        ld = ld0 = None
        if det is not None:
            ld = det(out, bx, nb)
            with torch.no_grad(): ld0 = det(ref, bx, nb).detach()
            # hinge cũ luôn bằng 0 vì ảnh khôi phục vốn đã có det loss thấp hơn ảnh gốc -> không có gradient.
            # Dùng tỉ lệ trực tiếp để luôn có tín hiệu.
            loss = loss + lam_det * (ld / ld0.clamp_min(1e-6))
        opt.zero_grad(set_to_none=True); scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sch.step()
        run.append((l1.item(), lf.item(), 0.0 if ld is None else ld.item(), 0.0 if ld0 is None else ld0.item()))
        step += 1
        if step % 50 == 0:
            m1, m2, m3, m4 = np.mean([r[0] for r in run[-50:]]), np.mean([r[1] for r in run[-50:]]), \
                             np.mean([r[2] for r in run[-50:]]), np.mean([r[3] for r in run[-50:]])
            extra = f' det={m3:.2f}/{m4:.2f}' if det is not None else ''
            pbar.set_postfix(L1=round(m1, 4), feat=round(m2, 5)); pbar.update(50)
            if det is not None: print(f'  step {step}: L1 {m1:.4f} feat {m2:.5f} det {m3:.2f} (gốc {m4:.2f})')
    pbar.close()
    torch.save(net.state_dict(), ckpt); print('lưu', ckpt)
    return net

@torch.no_grad()
def apply_restorer(net, frames):
    t = torch.from_numpy(frames).permute(0, 3, 1, 2).float().div(255).to(DEVICE)
    out, prev = [], t[0]
    for i in range(len(t)):
        out.append(net(t[i:i + 1], prev[None]).clamp(0, 1))
        prev = t[i]
    y = torch.cat(out)
    return (y.mul(255).round().clamp(0, 255).byte().permute(0, 2, 3, 1).cpu().numpy())

# ===== 7. Lớp 1 — dải điều chỉnh x265 (rẻ, chạy song song) =====
RUN_L1 = True
L1_CFG = [('base (veryfast, gop8, bf0)', dict(preset='veryfast', keyint=8,  bframes=0)),
          ('medium, gop8, bf0',         dict(preset='medium',   keyint=8,  bframes=0)),
          ('medium, gop8, bf3',         dict(preset='medium',   keyint=8,  bframes=3)),
          ('medium, gop32, bf3 (phá ràng buộc)', dict(preset='medium', keyint=32, bframes=3))]
L1_ROWS = f'{OUT}/l1_sweep.csv'

if RUN_L1:
    fr, _, _, _, fps = load_chunk('MOT17-05-FRCNN', 1, 60)
    b0, b1, ok = probe_zones(fr, fps, 36, **ENC_BASE)
    bb = lambda b: b / (len(fr) * fr.shape[1] * fr.shape[2])
    print(f'zones có tác động: {ok}  ({bb(b0):.4f} -> {bb(b1):.4f} bpp)')
    ZONES_OK = bool(ok)
    QP_BASE = {c: avg_qp(fr, fps, c, **ENC_BASE) for c in sorted(set(CRF_Q) | set(CRF_BASE))}
    print('CRF -> Avg QP     :', {k: round(v, 1) for k, v in QP_BASE.items()})
    assert all(QP_BASE[a] < QP_BASE[b] for a, b in zip(sorted(QP_BASE), sorted(QP_BASE)[1:])), QP_BASE
    k0 = sorted(QP_BASE)[len(QP_BASE) // 2]      # CRF giữa của lưới, không hardcode 36
    print(f'zones dùng QP tuyệt đối, ví dụ CRF {k0} ->',
          zones_from_share(np.r_[np.zeros(30), np.ones(30)], QP_BASE[k0]))
    rows = []
    for name, kw in L1_CFG:
        tune = 'zerolatency' if kw['bframes'] == 0 else None
        for crf in (32, 40):
            _, bits = encode_x265(fr, fps, crf, tune=tune, **kw)
            rows.append(dict(cfg=name, crf=crf, bpp=bits / (len(fr) * fr.shape[1] * fr.shape[2]),
                             **{k: v for k, v in kw.items()}))
    L1 = pd.DataFrame(rows); L1.to_csv(L1_ROWS, index=False)
    print(L1.pivot_table(index='cfg', columns='crf', values='bpp').round(4).to_string())
else:
    ZONES_OK, QP_BASE = False, {}

# ===== 8. Lớp 3 thật sự: train restorer (v2 = L1+feature, v3 = thêm detection loss) =====
RUN_TRAIN = RUN_RESTORE
BANK = build_bank(f'{OUT}/bank_train.npy', BANK_N, TRAIN_SEQS) if RUN_TRAIN else None
net_v2 = train_restorer(BANK, iters=RESTORE_ITERS, ckpt=RESTORE_CKPT) if RUN_TRAIN else None
net_v3 = train_restorer(BANK, iters=DET_ITERS, ckpt=DET_CKPT, init=RESTORE_CKPT,
                        lam_det=LAM_DET) if RUN_TRAIN else None
net_v3b = None

# sanity-check trên bank giữ lại: v3 phải có detection loss thấp hơn v2, PSNR không được sụp
if net_v2 is not None:
    v = build_bank(f'{OUT}/bank_val.npy', 60, ['MOT17-02-FRCNN'], fresh=False)
    dv = np.load(v, mmap_mode='r')
    dec, ref = dv[:, 0], dv[:, 2]
    p0 = quality(ref, dec)['PSNR']
    for tag, net in (('v2 (L1+feat)', net_v2), ('v3 (+det loss)', net_v3)):
        if net is None: continue
        print(f'PSNR bank {tag:14s}: {p0:.2f} -> {quality(ref, apply_restorer(net, dec))["PSNR"]:.2f}')
    if net_v3 is not None:
        bx = torch.from_numpy(np.load(v.replace('.npy', '_boxes.npy'))).float()
        nb = torch.from_numpy(np.load(v.replace('.npy', '_nbox.npy')).astype('int64'))
        dl = DetLoss().to(DEVICE)
        t = torch.from_numpy(dec).permute(0, 3, 1, 2).float().div(255).to(DEVICE)
        def det_of(net):
            outs = [net(t[i:i + 1], t[max(i - 1, 0):max(i, 1)]).clamp(0, 1) for i in range(len(t))]
            return float(dl(torch.cat(outs), bx, nb).item())
        d2, d3 = det_of(net_v2), det_of(net_v3)
        print(f'det loss/box     : v2 {d2:.3f} | v3 {d3:.3f} (thấp hơn là tốt)')
        if d3 > d2: print('CẢNH BÁO: v3 không thấp hơn v2 — kiểm tra LAM_DET/khởi động')
# ===== 9. Vòng chạy chính (resume theo chunk/method/point) =====
ROWS = pd.read_csv(RES_CSV).to_dict('records') if os.path.exists(RES_CSV) else []
DONE = {(r['chunk'], r['method'], str(r['point'])) for r in ROWS}
TRK = []
num_cols = ['bpp', 'kbps', 'PSNR', 'MSSSIM', 'PSNR_in', 'PSNR_out', 'MOTA', 'IDF1', 'HOTA', 'Recall', 'Prec', 'FP', 'FN', 'IDsw', 'FP_dist']
NETS = {'res': globals().get('net_v2'), 'resD': globals().get('net_v3'), 'resD2': globals().get('net_v3b')}

ROWMAP = {(r['chunk'], r['method'], str(r['point'])): r for r in ROWS}

def add_point(cid, method, point, ref, rec, bits, gt, dist, gmask, fps, nets=None):
    """Đo điểm nền nếu chưa có, rồi đo các bản +restore còn thiếu.
    Vòng ngoài không được `continue` theo dòng nền: dòng nền có thể đã có trong
    results.csv trong khi dòng +restore thì chưa — phải xét riêng từng khoá."""
    N, H, W, _ = ref.shape
    key = (cid, method, str(point))
    if key in ROWMAP:
        d = dict(ROWMAP[key])
    else:
        tr = run_tracker(rec)
        queue_tracks(TRK, cid, method, point, tr)
        d = mot_metrics(gt, mot_view(tr), N, dist)
        d['HOTA'] = 100 * hota(gt, mot_view(tr), N)
        d['AP50'] = ap50(gt, tr, N)
        d.update(quality(ref, rec, gmask))
        d.update(chunk=cid, method=method, point=str(point), bpp=bits / (N * H * W), kbps=bits / (N / fps) / 1000)
        ROWS.append(d); DONE.add(key); ROWMAP[key] = d
    for tag, net in (nets or {}).items():
        k2 = (cid, f'{method}+{tag}', str(point))
        if net is None or k2 in ROWMAP: continue
        if str(point) not in [str(p) for p in RESTORE_ON.get(method, [])]: continue
        rec2 = apply_restorer(net, rec)
        tr2 = run_tracker(rec2)
        queue_tracks(TRK, cid, f'{method}+{tag}', point, tr2)
        row = dict(d); row['method'] = f'{method}+{tag}'
        row.update(mot_metrics(gt, mot_view(tr2), N, dist))
        row['HOTA'] = 100 * hota(gt, mot_view(tr2), N); row['AP50'] = ap50(gt, tr2, N)
        row.update(quality(ref, rec2, gmask))
        ROWS.append(row); DONE.add(k2); ROWMAP[k2] = row

def flush():
    if not ROWS: return
    pd.DataFrame(ROWS)[['chunk', 'method', 'point'] + num_cols + ['AP50']].to_csv(RES_CSV, index=False)
    if TRK:
        pd.DataFrame(TRK).to_csv(TRK_CSV, mode='a', header=not os.path.exists(TRK_CSV), index=False)
        TRK.clear()

chunks = [(f'{s.split("-")[1]}@{st}', s, st) for s, sts in EVAL_ALL for st in sts]
for cid, seq, st in tqdm(chunks, desc='chunks'):
    if left_h() < 0.5: print('hết ngân sách giờ, dừng'); break
    frames, gt, dist, gmask, fps = load_chunk(seq, st)
    boxes = detect_boxes(frames)
    share = roi_share(boxes, *frames.shape[:3])

    add_point(cid, 'raw', '-', frames, frames, 0.0, gt, dist, gmask, fps, NETS)
    for crf in CRF_ANCHOR:
        rec, bits = encode_x265(frames, fps, crf, **ENC_ANCHOR)
        add_point(cid, 'x265-anchor', crf, frames, rec, bits, gt, dist, gmask, fps, NETS)
    for crf in CRF_BASE:                                    # nền: medium/gop8/bf3 (lớp 1 đã thắng)
        rec, bits = encode_x265(frames, fps, crf, **ENC_BASE)
        add_point(cid, 'x265', crf, frames, rec, bits, gt, dist, gmask, fps, NETS)
    for crf in CRF_AQ:                                      # chỉ AQ mạnh, không zones
        rec, bits = encode_x265(frames, fps, crf, extra=AQ_STR, **ENC_BASE)
        add_point(cid, 'roi-aq', crf, frames, rec, bits, gt, dist, gmask, fps, NETS)
    for crf in CRF_Q:                                       # 1 stream: QP theo khung + AQ
        rec, bits = encode_x265(frames, fps, crf, zones=zones_from_share(share, QP_BASE.get(crf), ZONE_DQ),
                                extra=AQ_STR, **ENC_BASE)
        add_point(cid, 'roi-qp', crf, frames, rec, bits, gt, dist, gmask, fps, NETS)
    agt = hard_alpha({i: v[1] for i, v in gt.items()}, *frames.shape[:3])
    for crf in CRF_ORACLE:                                  # trần: plate với hộp GT
        rec, bits, _, _, _ = plate_roi(frames, agt, fps, crf, min(crf + PLATE_DQ, 51))
        add_point(cid, 'roi-oracle', crf, frames, rec, bits, gt, dist, gmask, fps, NETS)
    flush()

flush()
D = pd.DataFrame(ROWS)
print(len(D), 'điểm đo |', D.chunk.nunique(), 'đoạn |', D.method.nunique(), 'phương pháp')
# ===== 10. Lớp 4 — cận trên: fine-tune YOLO trên khung đã nén =====
RUN_L4 = False
L4_CRF, L4_EPOCHS, L4_SEQS, L4_N = 44, 2, ['MOT17-02-FRCNN', 'MOT17-04-FRCNN', 'MOT17-10-FRCNN'], 180

def build_yolo_set(root, crf, seqs, n_frames, imgsz=640):
    """Ghi ảnh đã nén + nhãn YOLO từ GT để fine-tune."""
    img_dir, lbl_dir = f'{root}/images/train', f'{root}/labels/train'
    os.makedirs(img_dir, exist_ok=True); os.makedirs(lbl_dir, exist_ok=True)
    per = max(n_frames // len(seqs), 1); k = 0
    for s in seqs:
        d = os.path.join(TRAIN_DIR, s); w, h, fps, L = seq_info(d); nw, nh = target_size(w, h)
        gt = load_gt(d, nw / w, nh / h)
        frames = np.stack([read_frame(d, f, nw, nh) for f in range(1, per + 1)])
        dec, _ = encode_x265(frames, fps, crf)
        for i in range(len(dec)):
            f = i + 1
            if f not in gt: continue
            cv2.imwrite(f'{img_dir}/{k:05d}.jpg', cv2.cvtColor(dec[i], cv2.COLOR_RGB2BGR))
            lines = []
            for x, y, bw, bh in gt[f][1]:
                cx, cy = (x + bw / 2) / nw, (y + bh / 2) / nh
                if 0 <= cx <= 1 and 0 <= cy <= 1:
                    lines.append(f'0 {cx:.6f} {cy:.6f} {bw / nw:.6f} {bh / nh:.6f}')
            open(f'{lbl_dir}/{k:05d}.txt', 'w').write('\n'.join(lines)); k += 1
    yaml = f'{root}/data.yaml'
    open(yaml, 'w').write(f'path: {root}\ntrain: images/train\nval: images/train\nnames:\n  0: person\n')
    return yaml, k

L4_W = None
if RUN_L4:
    try:
        yml, nimg = build_yolo_set(f'{OUT}/l4', L4_CRF, L4_SEQS, L4_N)
        from ultralytics import YOLO
        m = YOLO(DET_W)
        m.train(data=yml, epochs=L4_EPOCHS, imgsz=640, batch=16, device=0 if DEVICE == 'cuda' else 'cpu',
                workers=2, exist_ok=True, plots=False, verbose=False, project=f'{OUT}/l4run', name='ft')
        L4_W = sorted(glob.glob(f'{OUT}/l4run/ft*/weights/best.pt'), key=os.path.getmtime)[-1]
        print('fine-tuned:', L4_W, '| ảnh:', nimg)
    except Exception as e:
        print('L4 lỗi, bỏ qua:', repr(e)); L4_W = None

if L4_W:
    cid, seq, st = '05@1', 'MOT17-05-FRCNN', 1
    frames, gt, dist, gmask, fps = load_chunk(seq, st)
    rec, bits = encode_x265(frames, fps, L4_CRF)
    for tag, w in (('x265(L4-det gốc)', DET_W), ('x265(L4-det fine-tuned)', L4_W)):
        tr = run_tracker(rec, weights=w)
        d = mot_metrics(gt, mot_view(tr), len(frames), dist)
        d['HOTA'] = 100 * hota(gt, mot_view(tr), len(frames)); d['AP50'] = ap50(gt, tr, len(frames))
        print(f"{tag:26s} HOTA {d['HOTA']:6.2f}  MOTA {d['MOTA']:6.2f}  Recall {d['Recall']:5.1f}  AP50 {d['AP50']:5.2f}")

# ===== 11. Tổng hợp: bảng, nội suy tại bpp cố định, bootstrap theo clip =====
from scipy import stats
D = pd.read_csv(RES_CSV)
MET = ['HOTA', 'Recall', 'AP50', 'MOTA', 'IDF1']
NUM = ['bpp', 'kbps', 'PSNR', 'MSSSIM', 'PSNR_in', 'PSNR_out', 'MOTA', 'IDF1', 'HOTA', 'Recall', 'AP50', 'FP', 'FN', 'IDsw', 'FP_dist']

g = D.groupby(['method', 'point'], sort=False)
A = pd.concat([g[NUM].mean(), g[['HOTA', 'MOTA', 'IDF1']].std().add_suffix('_sd')], axis=1).reset_index()
A.to_csv(f'{OUT}/table_main.csv', index=False)
print(A[['method', 'point', 'bpp', 'PSNR', 'PSNR_in', 'PSNR_out', 'HOTA', 'Recall', 'AP50', 'MOTA']].round(3).to_string(index=False))

def interp_curve(sub, metric, x):
    sub = sub.sort_values('bpp')
    return float(np.interp(np.log(x), np.log(sub.bpp.values), sub[metric].values))

def paired(A_, B_, metric, target, n_boot=2000):
    """Δ tại cùng bpp, ghép theo clip; CI bootstrap theo clip (n clip nhỏ -> chỉ là chỉ báo)."""
    ds, used = [], 0
    for c, sub in D[D.method == A_].groupby('chunk'):
        s2 = D[(D.method == B_) & (D.chunk == c)]
        if s2.empty: continue
        if not (sub.bpp.min() <= target <= sub.bpp.max() and s2.bpp.min() <= target <= s2.bpp.max()): continue
        ds.append(interp_curve(sub, metric, target) - interp_curve(s2, metric, target)); used += 1
    if not ds: return None
    ds = np.asarray(ds); rng = np.random.default_rng(0)
    bs = rng.choice(ds, (n_boot, len(ds)), replace=True).mean(1)
    return dict(method=A_, ref=B_, metric=metric, bpp=target, n=used, delta=float(ds.mean()),
                lo=float(np.percentile(bs, 2.5)), hi=float(np.percentile(bs, 97.5)), win=int((ds > 0).sum()))

rows = []
for meth in [m for m in A.method.unique() if m != 'raw' and m != 'x265']:
    for mt in MET:
        for t in TARGET_BPP:
            r = paired(meth, 'x265', mt, t)
            if r: rows.append(r)
S = pd.DataFrame(rows)
if len(S):
    S.to_csv(f'{OUT}/table_delta.csv', index=False)
    print('\nΔ tại cùng bpp (dương = tốt hơn x265). CI bootstrap theo clip, n_clip nhỏ nên chỉ tham khảo.\n')
    print(S.pivot_table(index=['method', 'metric'], columns='bpp', values='delta').round(2).to_string())
else:
    print('chưa đủ điểm cắt nhau giữa các đường cong để nội suy')

# ===== 12. Hình: HOTA / Recall / AP50 / MOTA / IDF1 / PSNR theo bpp =====
D = pd.read_csv(RES_CSV)
METS = ['HOTA', 'Recall', 'AP50', 'MOTA', 'IDF1', 'PSNR']
fig, axs = plt.subplots(2, 3, figsize=(18, 9))
for ax, mt in zip(axs.ravel(), METS):
    for meth, gm in D[D.method != 'raw'].groupby('method', sort=False):
        gm = gm.groupby('point', as_index=False)[['bpp', mt]].mean().sort_values('bpp')
        base = meth.replace('+res', '')
        lw = 3 if base == 'x265' else 1.6
        ls = '--' if '+res' in meth else '-'
        ax.plot(gm.bpp, gm[mt], ls, lw=lw, marker='o', ms=3, label=meth)
    raw = D[D.method == 'raw'][mt].mean()
    if mt != 'PSNR' and np.isfinite(raw): ax.axhline(raw, ls=':', c='gray', label='raw video')
    ax.set_xscale('log'); ax.set_xlabel('bpp (log)'); ax.set_ylabel(mt); ax.grid(alpha=.3)
axs[0, 0].legend(fontsize=7); plt.suptitle('x265 vs ROI encoder vs decoder restorer — MOT17'); plt.tight_layout()
plt.savefig(f'{OUT}/curves.png', dpi=150); plt.show()

# đánh đổi có chủ ý: PSNR trong ROI phải tăng, ngoài ROI phải giảm
print('\nPSNR tách vùng (trung bình theo clip) — ROI phải thắng ở cột "in":')
print(D[D.method != 'raw'].groupby('method')[['PSNR_in', 'PSNR_out', 'PSNR']].mean().round(2).to_string())
print('file:', RES_CSV, '|', TRK_CSV, '|', f'{OUT}/table_main.csv', '|', f'{OUT}/table_delta.csv', '|', f'{OUT}/curves.png')


# ================= thu gom artifact =================
import pandas as _p
OUTDIR = "/content/out"
os.makedirs(OUTDIR, exist_ok=True)
for f in os.listdir(os.environ.get("OUT_DIR", "/kaggle/working")):
    p = os.path.join(os.environ.get("OUT_DIR", "/kaggle/working"), f)
    if os.path.isfile(p) and f not in ("bank_train.npy", "bank_val.npy", "yolov8s.pt"):
        shutil.copy(p, os.path.join(OUTDIR, f))
print("artifact:", sorted(os.listdir(OUTDIR)))
print("DONE")
