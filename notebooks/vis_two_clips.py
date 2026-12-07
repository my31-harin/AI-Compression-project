# -*- coding: utf-8 -*-
"""Quét lại ngưỡng conf trên đúng restorer v2 + nền tuned của slide 6 (5 clip, 768p)."""
import os, sys, re, subprocess, zipfile, urllib.request, shutil, time, json, math, random, tempfile, configparser
import numpy as np, pandas as pd, cv2, torch, torch.nn as nn, torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from scipy.optimize import linear_sum_assignment
from tqdm.auto import tqdm
if not hasattr(np, 'asfarray'):
    np.asfarray = lambda a, dtype=np.float64: np.asarray(a, dtype=dtype)

TOK = os.environ["KAGGLE_TOKEN"]; ROOT = "/content/mot17"
SEQS = ["MOT17-02-FRCNN","MOT17-04-FRCNN","MOT17-05-FRCNN","MOT17-09-FRCNN","MOT17-10-FRCNN","MOT17-11-FRCNN","MOT17-13-FRCNN"]
if not os.path.isdir(os.path.join(ROOT,"MOT17","train","MOT17-02-FRCNN")):
    zp="/content/mot17.zip"
    if not os.path.exists(zp) or os.path.getsize(zp) < 2**30:
        req=urllib.request.Request("https://www.kaggle.com/api/v1/datasets/download/ahmedsamir1598/mot17challenge",
                                   headers={"Authorization": f"Bearer {TOK}"})
        with urllib.request.urlopen(req, timeout=1800) as r, open(zp,"wb") as f:
            shutil.copyfileobj(r, f, 1<<22)
    with zipfile.ZipFile(zp) as z:
        keep=[n for n in z.namelist() if any(f"MOT17/train/{s}/" in n for s in SEQS) and n.endswith((".jpg",".ini",".txt"))]
        z.extractall(ROOT, members=keep)
for mod, pkg in (("ultralytics","ultralytics lap"), ("motmetrics","motmetrics"), ("pytorch_msssim","pytorch-msssim")):
    try: __import__(mod)
    except Exception: subprocess.run([sys.executable,"-m","pip","install","-q",*pkg.split()], check=True)

T_BUDGET_H = 3.5; T_START = time.time()
def left_h(): return T_BUDGET_H - (time.time() - T_START) / 3600
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
torch.backends.cudnn.benchmark = True
random.seed(0); np.random.seed(0); torch.manual_seed(0)
OUT = '/content/working'; os.makedirs(OUT, exist_ok=True)
DET_W='yolov8s.pt'; DET_CONF=0.05; MOT_CONF=0.25; TARGET_H=576; CHUNK=150; GOP=8
TRAIN_DIR = os.path.join(ROOT, "MOT17", "train")
TRAIN_SEQS = ['MOT17-02-FRCNN','MOT17-04-FRCNN','MOT17-10-FRCNN','MOT17-11-FRCNN','MOT17-13-FRCNN']
ENC_BASE = dict(preset='medium', keyint=GOP, bframes=3, tune=None)
def target_size(w, h):
    nh = TARGET_H; return int(round(w * nh / h / 64)) * 64, nh


# ===== 1. Dữ liệu MOT17 =====
def seq_info(seq_dir):
    cp = configparser.ConfigParser(); cp.read(os.path.join(seq_dir, 'seqinfo.ini'))
    s = cp['Sequence']
    return int(s['imWidth']), int(s['imHeight']), float(s['frameRate']), int(s['seqLength'])

def target_size(w, h):
    nh = TARGET_H
    nw = int(round(w * nh / h / 64)) * 64
    return nw, nh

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


# ===== minh hoạ 2 clip: cái được và cái mất =====
from ultralytics import YOLO
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

net = Restorer().to(DEVICE)
if os.path.exists('/content/restorer_v2.pt'):
    net.load_state_dict(torch.load('/content/restorer_v2.pt', map_location=DEVICE))
    print('nạp ckpt có sẵn')
else:
    print('không có ckpt -> train lại (15 phút)')
    BANK = build_bank(f'{OUT}/bank_train.npy', 800, TRAIN_SEQS)
    net = train_restorer(BANK, iters=6000, ckpt='/content/restorer_v2.pt')
net.eval()
print('restorer v2 nạp từ ckpt | params %.2fM' % (sum(p.numel() for p in net.parameters())/1e6))

OUTD = '/content/out'; os.makedirs(OUTD, exist_ok=True)
CLIPS = [("02@1", "MOT17-02-FRCNN", 1), ("09@1", "MOT17-09-FRCNN", 1)]   # clip thắng và clip thua HOTA
det = YOLO(DET_W)

def boxes_of(frames, thr=0.25):
    out = []
    for fr in frames:
        r = det.predict(np.ascontiguousarray(fr[:, :, ::-1]), classes=[0], conf=thr, imgsz=1024,
                        device=0 if DEVICE == 'cuda' else 'cpu', verbose=False)[0]
        out.append(0 if r.boxes is None else len(r.boxes))
    return np.array(out)

summary = []
for cid, seq, st in CLIPS:
    frames, gt, dist, gmask, fps = load_chunk(seq, st)
    rec, bits = encode_x265(frames, fps, 38, **ENC_BASE)
    rec2 = apply_restorer(net, rec)
    H, W = frames.shape[1:3]

    psnr_d = np.array([10*np.log10(255**2/max(((frames[i].astype(float)-rec[i])**2).mean(),1e-9)) for i in range(len(frames))])
    psnr_r = np.array([10*np.log10(255**2/max(((frames[i].astype(float)-rec2[i])**2).mean(),1e-9)) for i in range(len(frames))])
    nd, nr = boxes_of(rec), boxes_of(rec2)

    # khung để vẽ: khung có nhiều người nhất
    f = int(np.argmax([len(gt[i][1]) if i in gt else 0 for i in range(len(frames))]))
    bs = gt[f][1] if f in gt else np.zeros((0, 4))

    def pick_crops(boxes, k=2):
        """chọn k hộp là NGƯỜI khác nhau: diện tích vừa phải, không chồng nhau."""
        cand = [(i, b) for i, b in enumerate(boxes) if 250 <= b[2]*b[3] <= 40000]
        cand.sort(key=lambda t: -t[1][2]*t[1][3])
        out = []
        for i, b in cand:
            if all((max(0, min(b[0]+b[2], c[0]+c[2]) - max(b[0], c[0])) *
                    max(0, min(b[1]+b[3], c[1]+c[3]) - max(b[1], c[1]))) /
                   max(1e-9, min(b[2]*b[3], c[2]*c[3])) < 0.25 for c in out):
                out.append(b)
            if len(out) == k: break
        return out

    crops = []
    for b in pick_crops(bs):
        x, y, w, h = b; pad = 0.9
        crops.append((max(int(x-pad*w), 0), max(int(y-pad*h), 0),
                      min(int(x+w*(1+pad)), W), min(int(y+h*(1+pad)), H)))

    fig, ax = plt.subplots(3, 1+len(crops), figsize=(4.0*(1+len(crops)), 9.6))
    if len(crops) == 0:
        ax = ax.reshape(3, 1)
    for r, (img, name, pv) in enumerate(((frames[f], 'Original', None),
                                         (rec[f], 'Decoded · CRF 38', psnr_d[f]),
                                         (rec2[f], 'Decoded + restorer', psnr_r[f]))):
        ax[r, 0].imshow(img); ax[r, 0].axis('off')
        ax[r, 0].text(0.01, 0.97, name, transform=ax[r, 0].transAxes, va='top', ha='left', fontsize=10,
                      color='#0b0f14', bbox=dict(fc='white', ec='none', alpha=.85, pad=2))
        if pv is not None:
            ax[r, 0].text(0.99, 0.03, f'{pv:.2f} dB', transform=ax[r, 0].transAxes, va='bottom', ha='right',
                          fontsize=9, color='#0b0f14', bbox=dict(fc='white', ec='none', alpha=.85, pad=2))
        if r == 0 and len(bs):
            for x, y, w, h in bs:
                ax[r, 0].add_patch(Rectangle((x, y), w, h, fill=False, ec='#00c2a8', lw=1.1))
        for c, (x0, y0, x1, y1) in enumerate(crops):
            ax[r, c+1].imshow(img[y0:y1, x0:x1]); ax[r, c+1].axis('off')
            if r == 0:
                ax[r, c+1].text(0.01, 0.97, f'Crop {c+1}', transform=ax[r, c+1].transAxes, va='top',
                                fontsize=10, color='#0b0f14', bbox=dict(fc='white', ec='none', alpha=.85, pad=2))
    fig.suptitle(f'{cid} · frame {f+1} · {W}x{H} · bpp {bits/(len(frames)*H*W):.4f}', fontsize=12)
    plt.tight_layout(); p1 = f'{OUTD}/fig_frames_{cid.replace("@","_")}.png'; plt.savefig(p1, dpi=130); plt.close(fig)

    fig, ax = plt.subplots(1, 2, figsize=(12, 3.6))
    ax[0].plot(psnr_d, lw=1.4, label=f'decoded  (mean {psnr_d.mean():.2f} dB)')
    ax[0].plot(psnr_r, lw=1.4, label=f'+ restorer (mean {psnr_r.mean():.2f} dB)')
    ax[0].set_xlabel('frame'); ax[0].set_ylabel('PSNR vs original (dB)'); ax[0].grid(alpha=.3); ax[0].legend(fontsize=9)
    ax[0].set_title(f'{cid}: PSNR per frame', fontsize=11, loc='left')
    ax[1].plot(nd, lw=1.4, label=f'decoded  (mean {nd.mean():.1f})')
    ax[1].plot(nr, lw=1.4, label=f'+ restorer (mean {nr.mean():.1f})')
    ax[1].set_xlabel('frame'); ax[1].set_ylabel('detections at conf ≥ 0.25'); ax[1].grid(alpha=.3); ax[1].legend(fontsize=9)
    ax[1].set_title(f'{cid}: how many people the tracker sees', fontsize=11, loc='left')
    plt.tight_layout(); p2=f'{OUTD}/fig_trace_{cid.replace("@","_")}.png'; plt.savefig(p2, dpi=130); plt.close(fig)

    summary.append(dict(clip=cid, bpp=bits/(len(frames)*H*W), psnr_dec=psnr_d.mean(), psnr_res=psnr_r.mean(),
                        det_dec=nd.mean(), det_res=nr.mean(), frames=len(frames)))
    print(f'{cid}: PSNR {psnr_d.mean():.2f} -> {psnr_r.mean():.2f} | det/frame {nd.mean():.1f} -> {nr.mean():.1f} | {p1} , {p2}', flush=True)

pd.DataFrame(summary).to_csv(f'{OUTD}/vis_summary.csv', index=False)
print(pd.DataFrame(summary).round(3).to_string(index=False))
print('files:', sorted(os.listdir(OUTD)))
