"""Class balancing: SMOTE, SVM-SMOTE, conditional 1D DCGAN (auto-fallback to WGAN-GP)."""
import torch.nn as nn
from imblearn.over_sampling import SMOTE, SVMSMOTE
from common import *
LAST_GAN = {}

class G(nn.Module):
    def __init__(s, zd=64):
        super().__init__(); s.emb = nn.Embedding(2, 16); s.fc = nn.Linear(zd + 16, 128 * 32)
        def up(i, o): return nn.Sequential(nn.ConvTranspose1d(i, o, 4, 2, 1), nn.BatchNorm1d(o), nn.ReLU())
        s.net = nn.Sequential(up(128, 64), up(64, 32), up(32, 16), nn.ConvTranspose1d(16, 8, 4, 2, 1), nn.ReLU(), nn.Conv1d(8, 1, 5, 1, 2))
    def forward(s, z, c): return s.net(s.fc(torch.cat([z, s.emb(c)], 1)).view(-1, 128, 32))[:, 0]
class D(nn.Module):
    def __init__(s, norm=True):
        super().__init__(); s.emb = nn.Embedding(2, 512)
        def dn(i, o): return nn.Sequential(nn.Conv1d(i, o, 4, 2, 1), nn.BatchNorm1d(o) if norm else nn.Identity(), nn.LeakyReLU(0.2))
        s.net = nn.Sequential(dn(2, 16), dn(16, 32), dn(32, 64), dn(64, 128)); s.fc = nn.Linear(128 * 32, 1)
    def forward(s, x, c): return s.fc(s.net(torch.stack([x, s.emb(c)], 1)).flatten(1))[:, 0]

def _train_gan(X, y, mode, steps):
    seed_all(); X = torch.tensor(X, dtype=torch.float32, device=DEV).clamp(-6, 6) / 3; y = torch.tensor(y, device=DEV)
    g, d = G().to(DEV), D(norm=(mode == "dcgan")).to(DEV); bs = 32; hist = []
    betas = (0.5, 0.999) if mode == "dcgan" else (0.5, 0.9); lr = 2e-4 if mode == "dcgan" else 1e-4
    og, od = torch.optim.Adam(g.parameters(), lr, betas=betas), torch.optim.Adam(d.parameters(), lr, betas=betas)
    idx = [torch.where(y == k)[0] for k in (0, 1)]
    def batch():
        i = torch.cat([idx[k][torch.randint(len(idx[k]), (bs // 2,), device=DEV)] for k in (0, 1)]); return X[i], y[i]
    for s in range(steps):
        for _ in range(1 if mode == "dcgan" else 5):
            xr, c = batch(); z = torch.randn(len(c), 64, device=DEV); xf = g(z, c).detach()
            if mode == "dcgan":
                ld = F.binary_cross_entropy_with_logits(d(xr, c), torch.ones(len(c), device=DEV)) + F.binary_cross_entropy_with_logits(d(xf, c), torch.zeros(len(c), device=DEV))
            else:
                a = torch.rand(len(c), 1, device=DEV); xi = (a * xr + (1 - a) * xf).requires_grad_(True)
                gr = torch.autograd.grad(d(xi, c).sum(), xi, create_graph=True)[0]
                ld = d(xf, c).mean() - d(xr, c).mean() + 10 * ((gr.norm(2, dim=1) - 1) ** 2).mean()
            od.zero_grad(); ld.backward(); od.step()
        z = torch.randn(bs, 64, device=DEV); c = torch.randint(0, 2, (bs,), device=DEV); xf = g(z, c)
        lg = F.binary_cross_entropy_with_logits(d(xf, c), torch.ones(bs, device=DEV)) if mode == "dcgan" else -d(xf, c).mean()
        og.zero_grad(); lg.backward(); og.step(); hist.append((ld.item(), lg.item()))
    return g, np.array(hist)

def gan_balance(X, y, steps=None):
    steps = steps or (20 if SMOKE else 1500)
    g, h = _train_gan(X, y, "dcgan", steps); mode = "dcgan"
    tail = h[-max(steps // 5, 5):]
    if tail[:, 0].mean() < 0.1 or tail[:, 1].mean() > 6 or not np.isfinite(h).all():   # D wins / G diverges -> unstable
        log(f"DCGAN unstable (D {tail[:,0].mean():.3f}, G {tail[:,1].mean():.2f}) -> WGAN-GP"); g, h = _train_gan(X, y, "wgangp", max(steps // 2, 10)); mode = "wgangp"
    n0, n1 = int((y == 0).sum()), int((y == 1).sum())
    if n0 == n1: return X, y
    k = 0 if n0 < n1 else 1; need = abs(n0 - n1)
    g.eval()
    with torch.no_grad():
        xs = g(torch.randn(need, 64, device=DEV), torch.full((need,), k, device=DEV)).cpu().numpy() * 3
    xs = (xs - xs.mean(1, keepdims=True)) / (xs.std(1, keepdims=True) + 1e-8)   # same SNV as real data
    LAST_GAN.update(mode=mode, hist=h, synth=xs, synth_label=k)
    return np.vstack([X, xs]), np.concatenate([y, np.full(need, k)])

def balance(method, X, y, seed=SEED):
    if method == "unbalanced" or len(set(y)) < 2: return X, y
    mn = int(min((y == 0).sum(), (y == 1).sum()))
    if method == "smote": return SMOTE(random_state=seed, k_neighbors=max(1, min(5, mn - 1))).fit_resample(X, y)
    if method == "svmsmote":
        try: return SVMSMOTE(random_state=seed, k_neighbors=max(1, min(5, mn - 1)), m_neighbors=min(10, len(y) - 1)).fit_resample(X, y)
        except Exception as e:
            log(f"SVM-SMOTE failed ({e}); falling back to SMOTE for this fold"); return SMOTE(random_state=seed, k_neighbors=max(1, min(5, mn - 1))).fit_resample(X, y)
    if method == "gan": return gan_balance(X, y)
    raise ValueError(method)
