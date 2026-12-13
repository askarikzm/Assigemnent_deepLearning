import os, time, json, random, copy, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
SEED = 42
SMOKE = os.environ.get("SMOKE", "0") == "1"
ROOT = os.environ.get("RAMAN_ROOT", "/workspace/raman")
SUF = "_smoke" if SMOKE else ""
RES = os.path.join(ROOT, "results" + SUF); CK = os.path.join(ROOT, "ckpt" + SUF); DATA = os.path.join(ROOT, "data")
for d in [CK] + [f"{RES}/{s}" for s in ["models", "metrics", "figures", "logs", "code"]]:
    os.makedirs(d, exist_ok=True)
DEV = "cuda" if torch.cuda.is_available() else "cpu"
GRID = np.linspace(500, 1598, 512)
MODELS = ["vgg16", "alexnet", "resnet50", "vit_b_16", "swin_t"]
BALANCE = ["unbalanced", "smote", "svmsmote", "gan"]
T0 = time.time()

def seed_all(s=SEED):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)

def log(msg):
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    with open(f"{RES}/logs/pipeline.log", "a") as f: f.write(line + "\n")

def step_done(n): return os.path.exists(f"{CK}/{n}.done")
def mark_done(n, note=""):
    open(f"{CK}/{n}.done", "w").write(f"{time.time()}\n{note}")
def reduced(note):
    log("REDUCED: " + note)
    with open(f"{RES}/logs/reductions.txt", "a") as f: f.write(note + "\n")

# ---------------- preprocessing (same for public + own data) ----------------
from scipy.signal import savgol_filter
from pybaselines import Baseline
from joblib import Parallel, delayed

def _prep_one(x):
    s = savgol_filter(x, 11, 3)
    base = Baseline(x_data=GRID).arpls(s, lam=1e5)[0]
    return s - base

def preprocess(X, n_jobs=32):
    """Savitzky-Golay -> arPLS baseline -> SNV. X: (n, 512) on GRID."""
    out = np.array(Parallel(n_jobs=n_jobs)(delayed(_prep_one)(x) for x in X))
    return (out - out.mean(1, keepdims=True)) / (out.std(1, keepdims=True) + 1e-8)

def to_grid(wn, X):
    o = np.argsort(wn); wn = np.asarray(wn)[o]; X = np.asarray(X)[:, o]
    return np.array([np.interp(GRID, wn, x) for x in X])

# ---------------- CWT scalogram (same for all models) ----------------
_PSI = {}
def _bank(L):
    if L not in _PSI:
        w = 2 * np.pi * np.fft.fftfreq(L)
        scales = np.geomspace(2, L / 4, 64)
        psi = np.stack([(np.pi ** -0.25) * np.exp(-0.5 * (s * w - 6.0) ** 2) * (w > 0) * np.sqrt(s) for s in scales])
        _PSI[L] = torch.tensor(psi, dtype=torch.float32, device=DEV)
    return _PSI[L]

@torch.no_grad()
def scalogram(X, bs=256):
    """(n,512) spectra -> uint8 (n,224,224) Morlet CWT magnitude (log, per-image min-max)."""
    X = np.asarray(X, dtype=np.float32); psi = _bank(X.shape[1]); out = []
    for i in range(0, len(X), bs):
        x = torch.as_tensor(X[i:i + bs], device=DEV)
        c = torch.fft.ifft(torch.fft.fft(x, dim=-1)[:, None, :] * psi[None], dim=-1).abs()
        c = F.interpolate(torch.log1p(c).unsqueeze(1), size=(224, 224), mode="bilinear", align_corners=False)
        mn, mx = c.amin((1, 2, 3), keepdim=True), c.amax((1, 2, 3), keepdim=True)
        out.append((((c - mn) / (mx - mn + 1e-8))[:, 0] * 255).round().to(torch.uint8))
    return torch.cat(out)

import matplotlib
matplotlib.use("Agg")
_LUT = torch.tensor(matplotlib.colormaps["viridis"](np.linspace(0, 1, 256))[:, :3], dtype=torch.float32)
_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1); _STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
def to_input(u8):
    x = _LUT.to(u8.device)[u8.long()].permute(0, 3, 1, 2)
    return (x - _MEAN.to(u8.device)) / _STD.to(u8.device)

# ---------------- models ----------------
class Net(nn.Module):
    def __init__(s, name, dropout=0.0, pretrained=True):
        super().__init__()
        import torchvision.models as tvm
        w = "IMAGENET1K_V1" if pretrained else None
        s.name = name
        if name == "vgg16":
            m = tvm.vgg16(weights=w); m.classifier[6] = nn.Identity(); d = 4096; last = [m.features[24:]]
        elif name == "alexnet":
            m = tvm.alexnet(weights=w); m.classifier[6] = nn.Identity(); d = 4096; last = [m.features[10:]]
        elif name == "resnet50":
            m = tvm.resnet50(weights=w); m.fc = nn.Identity(); d = 2048; last = [m.layer4]
        elif name == "vit_b_16":
            m = tvm.vit_b_16(weights=w); m.heads = nn.Identity(); d = 768; last = [m.encoder.layers[-1], m.encoder.ln]
        elif name == "swin_t":
            m = tvm.swin_t(weights=w); m.head = nn.Identity(); d = 768; last = [m.features[-1], m.norm]
        else:
            raise ValueError(name)
        s.backbone = m; s.drop = nn.Dropout(dropout); s.head = nn.Linear(d, 2); s.dim = d
        s._last = last
    def forward(s, x): return s.head(s.drop(s.backbone(x)))
    def features(s, x): return s.backbone(x)
    def set_stage(s, st):
        for p in s.parameters(): p.requires_grad = False
        for p in s.head.parameters(): p.requires_grad = True
        if st == "last":
            for b in s._last:
                for p in b.parameters(): p.requires_grad = True
    def train(s, mode=True):
        super().train(mode)
        for m in s.modules():
            if isinstance(m, nn.modules.batchnorm._BatchNorm): m.eval()
        return s

_PRE = {}
def load_pretrained(name, dropout=0.0):
    net = Net(name, dropout, pretrained=False)
    if name not in _PRE:
        _PRE[name] = torch.load(f"{CK}/pretrain_{name}.pt", map_location="cpu")
    net.load_state_dict(_PRE[name]); return net.to(DEV)

def _eval_loss(net, X, y, bs=128):
    net.eval(); tot = 0.0
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        for i in range(0, len(X), bs):
            tot += F.cross_entropy(net(to_input(X[i:i + bs])).float(), y[i:i + bs], reduction="sum").item()
    return tot / len(X)

def fit(net, X, y, Xv=None, yv=None, head_ep=5, last_ep=8, lr=1e-3, lr_last=1e-4, wd=1e-4, bs=64, patience=3):
    """Two-stage transfer learning: head only, then head + last block (lower LR). bf16 autocast, early stopping."""
    if SMOKE: head_ep, last_ep = 1, 1
    n = len(X)
    for st, ep, l in [("head", head_ep, lr), ("last", last_ep, lr_last)]:
        net.set_stage(st)
        opt = torch.optim.AdamW([p for p in net.parameters() if p.requires_grad], lr=l, weight_decay=wd)
        best, bestv, bad = None, 1e9, 0
        for e in range(ep):
            net.train(); perm = torch.randperm(n, device=DEV)
            for i in range(0, n, bs):
                idx = perm[i:i + bs]
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    loss = F.cross_entropy(net(to_input(X[idx])).float(), y[idx])
                opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
            if Xv is not None:
                v = _eval_loss(net, Xv, yv)
                if v < bestv: bestv, bad = v, 0; best = {k: t.detach().clone() for k, t in net.state_dict().items()}
                else:
                    bad += 1
                    if bad >= patience: break
        if best is not None: net.load_state_dict(best)
    return net

@torch.no_grad()
def predict_proba(net, X, bs=128):
    net.eval(); out = []
    with torch.autocast("cuda", dtype=torch.bfloat16):
        for i in range(0, len(X), bs):
            out.append(torch.softmax(net(to_input(X[i:i + bs])).float(), 1)[:, 1].cpu())
    return torch.cat(out).numpy()

@torch.no_grad()
def get_features(net, X, bs=128):
    net.eval(); out = []
    with torch.autocast("cuda", dtype=torch.bfloat16):
        for i in range(0, len(X), bs):
            out.append(net.features(to_input(X[i:i + bs])).float().cpu())
    return torch.cat(out).numpy()

from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix, balanced_accuracy_score
def metrics(y, p, thr=0.5):
    y = np.asarray(y); pred = (np.asarray(p) >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return dict(accuracy=accuracy_score(y, pred), balanced_acc=balanced_accuracy_score(y, pred),
                precision=precision_score(y, pred, zero_division=0), recall=recall_score(y, pred, zero_division=0),
                f1=f1_score(y, pred, zero_division=0), specificity=tn / max(tn + fp, 1),
                roc_auc=roc_auc_score(y, p) if len(set(y)) > 1 else float("nan"), tn=int(tn), fp=int(fp), fn=int(fn), tp=int(tp))

def free():
    import gc; gc.collect(); torch.cuda.empty_cache()
