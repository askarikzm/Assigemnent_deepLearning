"""Part 2 steps 5-6: load own Excel data, preprocess (SG -> arPLS -> SNV), plot, split FIRST (80/20)."""
import pandas as pd
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
from common import *
if step_done("s3"): print("s3 already done - skipping"); raise SystemExit(0)
seed_all()
def load(f):
    d = pd.read_excel(f, header=None).apply(pd.to_numeric, errors="coerce").values
    wns = d[:, 0::2]; ints = d[:, 1::2]; assert np.allclose(wns, wns[:, :1], atol=1e-6), "wavenumbers differ between spectra"
    return wns[:, 0], ints.T
wn, Hs = load(f"{DATA}/Healthy_Dataset.xlsx"); wn2, Ds = load(f"{DATA}/Disease_Dataset.xlsx"); assert np.allclose(wn, wn2)
if SMOKE: Hs, Ds = Hs[:8], Ds[:16]
n_nan = int(np.isnan(Hs).sum() + np.isnan(Ds).sum())
rep = [f"Healthy spectra: {len(Hs)}  Disease spectra: {len(Ds)}  points/spectrum: {len(wn)}  range {wn.min():.1f}-{wn.max():.1f} cm-1  NaN: {n_nan}",
       "No patient/sample IDs in the files -> every spectrum is treated as independent (possible replicate leakage, see limitations)"]
imbalanced = max(len(Hs), len(Ds)) / min(len(Hs), len(Ds)) > 1.2; rep.append(f"Imbalance ratio {max(len(Hs),len(Ds))/min(len(Hs),len(Ds)):.2f} -> balancing needed: {imbalanced}")
raw = np.vstack([Hs, Ds]); y = np.array([0] * len(Hs) + [1] * len(Ds))
Xg = preprocess(to_grid(wn, raw)); rawg = to_grid(wn, raw)
tr, te = train_test_split(np.arange(len(y)), test_size=0.2, stratify=y, random_state=SEED)   # split BEFORE any balancing
np.savez(f"{CK}/mydata.npz", X=Xg, y=y, raw=rawg, train=tr, test=te)
rep.append(f"Split: train {len(tr)} (h {int((y[tr]==0).sum())}/d {int((y[tr]==1).sum())}) test {len(te)} (h {int((y[te]==0).sum())}/d {int((y[te]==1).sum())}); test is real spectra only")
open(f"{RES}/metrics/data_inspection.txt", "w").write("\n".join(rep)); [log(r) for r in rep]
fig, ax = plt.subplots(2, 2, figsize=(12, 7), sharex="col")
for j, (k, nm) in enumerate([(0, "Healthy"), (1, "Disease")]):
    ax[0, j].plot(GRID, rawg[y == k].T, lw=.4, alpha=.5); ax[0, j].set_title(f"{nm} - raw (interpolated to grid)")
    ax[1, j].plot(GRID, Xg[y == k].T, lw=.4, alpha=.5); ax[1, j].set_title(f"{nm} - SG + arPLS + SNV"); ax[1, j].set_xlabel("Raman shift (cm$^{-1}$)")
plt.tight_layout(); plt.savefig(f"{RES}/figures/raw_vs_processed.png", dpi=300); plt.close()
fig = plt.figure(figsize=(8, 4)); [plt.plot(GRID, Xg[y == k].mean(0), label=n) for k, n in [(0, "Healthy"), (1, "Disease")]]
plt.legend(); plt.xlabel("Raman shift (cm$^{-1}$)"); plt.title("Mean processed spectra"); plt.savefig(f"{RES}/figures/mean_spectra.png", dpi=300); plt.close()
mark_done("s3")
