import json
cells = []
def md(s): cells.append({"cell_type": "markdown", "id": "c%03d" % len(cells), "metadata": {}, "source": s.strip("\n").splitlines(True)})
def code(s): cells.append({"cell_type": "code", "id": "c%03d" % len(cells), "metadata": {}, "execution_count": None, "outputs": [], "source": s.strip("\n").splitlines(True)})

md(r"""
# Raman Spectroscopy: Healthy vs Disease Classification
### Transfer learning on CWT scalograms: from raw spectra to explainable predictions

This notebook walks through the **whole project from start to end**, one step at a time. Every step has three parts: **what** we do, **why** we do it, and the **graph or table** that shows it.

| # | Step | # | Step |
|---|---|---|---|
| 1 | Setup | 10 | Results: 5 models × 4 balancing methods |
| 2 | Our data | 11 | Choosing the best pipeline (cross-validation) |
| 3 | Public datasets | 12 | Hyperparameter tuning (nested CV) |
| 4 | Preprocessing | 13 | Statistical comparison |
| 5 | Spectrum → image (CWT) | 14 | PCA of learned features |
| 6 | Models & transfer learning | 15 | Explainability (SHAP) |
| 7 | Part 1: public pretraining | 16 | Leakage checks |
| 8 | Part 2: split before balancing | 17 | Conclusions & limitations |
| 9 | Balancing the training data | | |

**How the notebook is built.** The heavy training was run once by the pipeline scripts in this repository (`run_all.sh`, seed 42). The results tables and saved weights from that run are **loaded** here, so the numbers match the report exactly. Everything that is cheap to recompute (plots of the data, preprocessing, scalograms, the balancing demo, PCA of the real model features) is **recomputed live** in the notebook.

![pipeline](architecture.png)
""")

md(r"""
## 1. Setup
Imports, the fixed random seed (**42**, for reproducibility) and plotting style. Blue always means **healthy**, red always means **disease**.
""")
code(r"""
import os, sys, json, warnings; warnings.filterwarnings("ignore")
ROOT = os.environ.get("RAMAN_ROOT", "/workspace/raman"); sys.path.insert(0, f"{ROOT}/code")
import numpy as np, pandas as pd, matplotlib.pyplot as plt, seaborn as sns, torch
from IPython.display import display, Image, Markdown
import common as C
from common import GRID, MODELS, BALANCE
get_ipython().run_line_magic('matplotlib', 'inline')   # common.py selects a non-interactive backend; switch back for inline graphs
C.seed_all()
CK, M, FIG = C.CK, f"{C.RES}/metrics/", f"{C.RES}/figures/"
plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.alpha": .25, "font.size": 10, "axes.titleweight": "bold"})
COL = {"Healthy": "#2E75B6", "Disease": "#C0392B"}; CLS = ["Healthy", "Disease"]
PAL = dict(zip(MODELS, sns.color_palette("Set2", 5)))
print("seed:", C.SEED, "| compute device:", C.DEV, "| common wavenumber grid:", GRID[0], "-", GRID[-1], "cm-1,", len(GRID), "points")
""")

md(r"""
## 2. Our data
**What.** Two Excel files, one for each class. Each spectrum is stored as a pair of columns (wavenumber, intensity).

**Why look first.** Before modelling we must know the sizes, the wavenumber range, missing values and, importantly, whether the files carry **patient or sample IDs**. They do not, so every spectrum has to be treated as an independent sample. That matters for the leakage discussion at the end.
""")
code(r"""
def load(f):
    d = pd.read_excel(f, header=None).apply(pd.to_numeric, errors="coerce").values
    return d[:, 0], d[:, 1::2].T          # wavenumber axis, (n_spectra, n_points)
wn, H = load(f"{ROOT}/data/Healthy_Dataset.xlsx"); _, Dz = load(f"{ROOT}/data/Disease_Dataset.xlsx")
info = pd.DataFrame({"Healthy": [len(H), H.shape[1], int(np.isnan(H).sum())], "Disease": [len(Dz), Dz.shape[1], int(np.isnan(Dz).sum())]},
                    index=["number of spectra", "points per spectrum", "missing values"])
display(info)
print(f"Wavenumber range: {wn.min():.1f} - {wn.max():.1f} cm-1 (point spacing is NOT uniform: {np.diff(wn).min():.2f} to {np.diff(wn).max():.2f} cm-1, mean {np.diff(wn).mean():.2f}, one more reason to interpolate onto a uniform grid). Class ratio disease:healthy = {len(Dz)/len(H):.2f}:1. No patient/sample IDs in the files.")
fig, ax = plt.subplots(1, 3, figsize=(15, 3.8))
ax[0].bar(CLS, [len(H), len(Dz)], color=[COL[c] for c in CLS]); ax[0].set_title("Spectra per class"); [ax[0].text(i, v + 1, v, ha="center") for i, v in enumerate([len(H), len(Dz)])]
for k, (nm, A) in enumerate([("Healthy", H), ("Disease", Dz)]):
    ax[1].plot(wn, A.mean(0), color=COL[nm], label=nm); ax[1].fill_between(wn, A.mean(0) - A.std(0), A.mean(0) + A.std(0), color=COL[nm], alpha=.15)
ax[1].set_title("Raw spectra: mean ± std"); ax[1].set_xlabel("Raman shift (cm$^{-1}$)"); ax[1].set_ylabel("intensity (a.u.)"); ax[1].legend()
for nm, A in [("Healthy", H), ("Disease", Dz)]: ax[2].plot(wn, A[:5].T, color=COL[nm], lw=.7, alpha=.7)
ax[2].set_title("Five raw spectra per class"); ax[2].set_xlabel("Raman shift (cm$^{-1}$)")
plt.tight_layout(); plt.show()
""")
md(r"""
**What we see.** The classes are imbalanced (62 vs 27), so balancing will be needed. Raw spectra differ strongly in overall intensity and baseline between samples, which is exactly why preprocessing is the next step.
""")

md(r"""
## 3. Public datasets (for pretraining)
**What.** Besides ImageNet weights, we first teach the models what Raman spectra look like using **public Raman data**. We kept only datasets that can *honestly* be mapped to healthy/control vs disease and that have a real wavenumber axis.

**Why.** Our own data has only 89 spectra, too few to train a large network. Pretraining on thousands of public spectra gives the model a better starting point.

**Honest limits.** Only **5** valid datasets were found (6 were requested), and three come from the same lab and paper. The liver "control" is adjacent non-tumour tissue of cancer patients, not healthy donors.
""")
code(r"""
ds = pd.read_csv(f"{C.RES}/data_sources.csv")
display(ds[["name", "n_total", "n_used", "n_healthy", "n_disease", "wavenumber_range", "note"]])
display(Markdown("**Excluded candidates and why:**")); display(pd.read_csv(M + "excluded_datasets.csv"))
P = np.load(f"{CK}/public.npz"); PX, Py, Ps = P["X"], P["y"], P["source"]
fig, ax = plt.subplots(1, 6, figsize=(21, 3.4), gridspec_kw={"width_ratios": [1.2, 1, 1, 1, 1, 1]})
ax[0].barh(ds.name, ds.n_healthy, color=COL["Healthy"], label="Healthy"); ax[0].barh(ds.name, ds.n_disease, left=ds.n_healthy, color=COL["Disease"], label="Disease"); ax[0].legend(); ax[0].set_title("Spectra used")
for a, s in zip(ax[1:], ds.name):
    for k, nm in [(0, "Healthy"), (1, "Disease")]: a.plot(GRID, PX[(Ps == s) & (Py == k)].mean(0), color=COL[nm], lw=1)
    a.set_title(s, fontsize=9); a.set_xlabel("cm$^{-1}$")
plt.tight_layout(); plt.show()
""")
md("**What we see.** The mean processed spectra of healthy and disease classes look similar within each dataset; the differences are subtle, which is why we use a powerful model rather than a simple rule.")

md(r"""
## 4. Preprocessing
**What.** Three steps, always in this order, applied identically to public and own data:
1. **Savitzky–Golay smoothing** removes high-frequency noise while keeping peak shapes.
2. **arPLS baseline correction** (`pybaselines`) subtracts the slowly varying background (fluorescence).
3. **SNV normalisation** (standard normal variate) centres each spectrum and scales it to unit standard deviation, removing intensity differences between samples.

Spectra are first interpolated onto a common grid of 512 points between 500 and 1598 cm⁻¹, the range where all public datasets overlap.
""")
code(r"""
from scipy.signal import savgol_filter
from pybaselines import Baseline
x = C.to_grid(wn, Dz[:1])[0]
s = savgol_filter(x, 11, 3); base = Baseline(x_data=GRID).arpls(s, lam=1e5)[0]; c = s - base; z = (c - c.mean()) / c.std()
fig, ax = plt.subplots(1, 4, figsize=(18, 3.6), sharex=True)
ax[0].plot(GRID, x, color="grey", lw=.8, label="raw"); ax[0].plot(GRID, s, color=COL["Disease"], lw=1, label="smoothed"); ax[0].set_title("1  Savitzky-Golay smoothing"); ax[0].legend()
ax[1].plot(GRID, s, color=COL["Disease"], lw=1, label="smoothed"); ax[1].plot(GRID, base, "k--", lw=1.4, label="arPLS baseline"); ax[1].set_title("2  Baseline estimate"); ax[1].legend()
ax[2].plot(GRID, c, color="#7B4EA3", lw=1); ax[2].set_title("2  After baseline removal")
ax[3].plot(GRID, z, color="#1E8449", lw=1); ax[3].set_title("3  After SNV (mean 0, std 1)")
for a in ax: a.set_xlabel("Raman shift (cm$^{-1}$)")
plt.suptitle("Preprocessing of one disease spectrum, step by step", y=1.04, fontweight="bold"); plt.tight_layout(); plt.show()

D2 = np.load(f"{CK}/mydata.npz"); X, y, RAWG, TR, TE = D2["X"], D2["y"], D2["raw"], D2["train"], D2["test"]
fig, ax = plt.subplots(2, 2, figsize=(13, 6), sharex=True)
for j, (k, nm) in enumerate([(0, "Healthy"), (1, "Disease")]):
    for i, (A, t) in enumerate([(RAWG, "raw (on grid)"), (X, "processed (SG + arPLS + SNV)")]):
        ax[i, j].plot(GRID, A[y == k].T, color=COL[nm], lw=.4, alpha=.35); ax[i, j].plot(GRID, A[y == k].mean(0), "k", lw=1.5); ax[i, j].set_title(f"{nm}: {t}")
for a in ax[1]: a.set_xlabel("Raman shift (cm$^{-1}$)")
plt.tight_layout(); plt.show()
fig = plt.figure(figsize=(9, 3.6))
for k, nm in [(0, "Healthy"), (1, "Disease")]: plt.plot(GRID, X[y == k].mean(0), color=COL[nm], label=nm); plt.fill_between(GRID, X[y == k].mean(0) - X[y == k].std(0), X[y == k].mean(0) + X[y == k].std(0), color=COL[nm], alpha=.12)
plt.title("Mean processed spectrum per class (± std)"); plt.xlabel("Raman shift (cm$^{-1}$)"); plt.legend(); plt.show()
""")
md("**What we see.** After processing, the spectra of one class line up on a common scale and the background drift is gone. The class means differ in a few bands, but the spread within each class is large, so the task is hard.")

md(r"""
## 5. From spectrum to image: CWT scalogram
**What.** ImageNet models expect images, so each 1D spectrum is turned into a **224×224×3 scalogram** with a **continuous wavelet transform** (Morlet wavelet, 64 scales). The result shows *which peak widths occur at which wavenumber*.

**Why.** A scalogram turns peak position *and* peak width into visible texture that vision networks can use. The *same* method is used for all five models so the comparison is fair. The magnitude is log-scaled, min–max normalised per image and colour-mapped (viridis).
""")
code(r"""
idx = [np.where(y == 0)[0][0], np.where(y == 0)[0][1], np.where(y == 1)[0][0], np.where(y == 1)[0][1]]
S = C.scalogram(X[idx]).cpu().numpy()
fig, ax = plt.subplots(2, 4, figsize=(16, 6.2), gridspec_kw={"height_ratios": [1, 1.6]})
for j, i in enumerate(idx):
    nm = CLS[y[i]]; ax[0, j].plot(GRID, X[i], color=COL[nm], lw=.9); ax[0, j].set_title(f"{nm} spectrum #{i}"); ax[0, j].set_xlabel("cm$^{-1}$")
    ax[1, j].imshow(S[j], cmap="viridis", aspect="auto", extent=[GRID[0], GRID[-1], 64, 1]); ax[1, j].set_title("CWT scalogram"); ax[1, j].set_xlabel("Raman shift (cm$^{-1}$)"); ax[1, j].set_ylabel("wavelet scale"); ax[1, j].grid(False)
plt.tight_layout(); plt.show()
print("Network input shape per sample:", tuple(C.to_input(torch.tensor(S[:1], device=C.DEV)).shape[1:]), "(3 colour channels, ImageNet-normalised)")
""")
md("**What we see.** The bright region near 1250 cm⁻¹ is the dominant band of the spectrum; its horizontal and vertical extent encodes where it sits and how wide it is. To the eye, the scalograms of healthy and disease spectra look **very similar**: the differences the network has to find are subtle, which fits the moderate accuracy later on.")

md(r"""
## 6. Models and transfer learning
**What.** Five image models with **ImageNet weights**: CNNs (VGG16, AlexNet, ResNet50) and transformers (ViT-B/16, Swin-T). The last layer is replaced by a new **2-output** layer (healthy / disease).

**Two-stage training:**
1. **Stage 1, head only.** The pretrained backbone is frozen, only the new layer learns (learning rate 1e-3).
2. **Stage 2, last block.** The last backbone block is unfrozen and trained with a lower learning rate (1e-4, or 5e-5 for transformers), so pretrained knowledge is adapted gently, not destroyed.

AdamW, batch size 64, mixed precision (bf16) and early stopping on a validation set.
""")
code(r"""
rows = []
for n in MODELS:
    net = C.Net(n, pretrained=False); tot = sum(p.numel() for p in net.parameters())
    net.set_stage("head"); h = sum(p.numel() for p in net.parameters() if p.requires_grad)
    net.set_stage("last"); l = sum(p.numel() for p in net.parameters() if p.requires_grad)
    rows.append(dict(model=n, total_M=tot / 1e6, stage1_head_trainable=h, stage2_trainable_M=l / 1e6, feature_dim=net.dim))
pt = pd.DataFrame(rows).round(2); display(pt)
fig, ax = plt.subplots(figsize=(9, 3.4)); w = .38; xs = np.arange(5)
ax.bar(xs - w / 2, pt.total_M, w, color="#BBBBBB", label="all parameters"); ax.bar(xs + w / 2, pt.stage2_trainable_M, w, color="#E67E22", label="trainable in stage 2")
ax.set_xticks(xs, pt.model); ax.set_ylabel("millions of parameters"); ax.set_title("Only a small part of each network is trained"); ax.legend(); plt.show()
""")
md("**What we see.** In stage 1 only a tiny classification layer is trained; in stage 2 only the last block. This is far cheaper and less prone to over-fitting than training everything from scratch.")

md(r"""
## 7. Part 1: pretraining on public data
**What.** All five models are trained on the merged public data (4165 train / 596 validation / 1190 test spectra). The 80/20 split is **grouped by patient/sample**, so no person appears in both train and test.

**Why grouped.** Spectra from the same person are very similar. If they were split between train and test, the model would be "tested" on near-copies of what it trained on.
""")
code(r"""
r1 = pd.read_csv(M + "part1_public_ranking.csv"); display(r1[["rank", "model", "accuracy", "precision", "recall", "f1", "specificity", "roc_auc"]].round(3))
from sklearn.metrics import roc_curve
fig, ax = plt.subplots(1, 3, figsize=(17, 4))
mt = r1.set_index("model")[["accuracy", "roc_auc"]].loc[r1.model]; xs = np.arange(len(mt)); ax[0].bar(xs - .2, mt.accuracy, .4, label="accuracy", color="#2E75B6"); ax[0].bar(xs + .2, mt.roc_auc, .4, label="ROC-AUC", color="#E67E22")
ax[0].set_xticks(xs, mt.index, rotation=20); ax[0].set_ylim(.5, 1); ax[0].legend(); ax[0].set_title("Public test performance")
for n in r1.model:
    z = np.load(f"{CK}/pretrain_{n}_pred.npz"); f, t, _ = roc_curve(z["y"], z["p"]); ax[1].plot(f, t, color=PAL[n], label=f"{n} (AUC {r1.set_index('model').roc_auc[n]:.2f})")
ax[1].plot([0, 1], [0, 1], "k--"); ax[1].set_xlabel("false positive rate"); ax[1].set_ylabel("true positive rate"); ax[1].set_title("ROC curves"); ax[1].legend(fontsize=8)
b = r1.iloc[0]; cm = np.array([[b.tn, b.fp], [b.fn, b.tp]]); sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False, xticklabels=CLS, yticklabels=CLS, ax=ax[2]); ax[2].set_title(f"Confusion matrix: {b.model} (best)"); ax[2].set_xlabel("predicted"); ax[2].set_ylabel("true"); ax[2].grid(False)
plt.tight_layout(); plt.show()
""")
md("**What we see.** ResNet50 is best on the public test set (about 80 % accuracy). The data is heterogeneous (saliva, serum, tissue), so ~75–80 % is a reasonable level; the point of this stage is a good **starting point**, not a final classifier.")

md(r"""
## 8. Part 2: our data, split *before* balancing
**What.** We now work with our own 89 spectra. The **80/20 train/test split is made first**, stratified by class, with seed 42. Balancing is only ever applied to the training part afterwards.

**Why this order.** If we balanced first, synthetic copies of test-like spectra would leak into training and the test score would be inflated. The test set contains **only real spectra** and is used for the final evaluation.
""")
code(r"""
from sklearn.model_selection import train_test_split
TR2, VA = train_test_split(TR, test_size=0.15, stratify=y[TR], random_state=42)     # same as s4_train.py: validation (real) for early stopping
cnt = pd.DataFrame({n: [(y[i] == 0).sum(), (y[i] == 1).sum()] for n, i in [("train (fit)", TR2), ("validation", VA), ("test", TE)]}, index=CLS).T
display(cnt)
ax = cnt.plot(kind="bar", stacked=True, color=[COL["Healthy"], COL["Disease"]], figsize=(7, 3.4), rot=0); ax.set_title("Split of the 89 spectra (all real)"); ax.set_ylabel("spectra")
for c in ax.containers: ax.bar_label(c, label_type="center", color="white")
plt.show()
""")

md(r"""
## 9. Balancing the training data
**What.** The training part has 19 healthy vs 41 disease spectra. We create synthetic healthy spectra until both classes are equal, with three methods, plus an **unbalanced baseline** for comparison:

| Method | Idea |
|---|---|
| **SMOTE** | new spectra are interpolated between a minority spectrum and its nearest minority neighbours |
| **SVM-SMOTE** | like SMOTE, but new points are created near the class boundary (found with an SVM) |
| **Conditional GAN** | a 1D DCGAN (with automatic fallback to WGAN-GP if training is unstable) learns to generate healthy spectra |

Inside cross-validation, the balancing is re-fitted on each training fold only. **Below, the three methods are re-run live** on the real training part (seed 42) so that you can see what they produce.
""")
code(r"""
import balance as B; B.log = print
from sklearn.decomposition import PCA
Xtr, ytr = X[TR2], y[TR2]; out = {"unbalanced": (Xtr, ytr)}
for m in ["smote", "svmsmote", "gan"]:
    C.seed_all(); out[m] = B.balance(m, Xtr, ytr)
cn = pd.DataFrame({m: [(v[1] == 0).sum(), (v[1] == 1).sum()] for m, v in out.items()}, index=CLS).T; cn["synthetic added"] = cn.sum(1) - len(ytr); display(cn)
pc = PCA(2, random_state=42).fit(Xtr)
fig, ax = plt.subplots(1, 4, figsize=(19, 3.9), sharex=True, sharey=True)
for a, (m, (Xb, yb)) in zip(ax, out.items()):
    n0 = len(ytr); Z = pc.transform(Xb)
    for k, nm in [(0, "Healthy"), (1, "Disease")]: a.scatter(*Z[:n0][ytr == k].T, c=COL[nm], s=22, label=f"real {nm.lower()}", edgecolor="white", lw=.4)
    if len(yb) > n0: a.scatter(*Z[n0:].T, c="#F1C40F", marker="X", s=36, edgecolor="k", lw=.4, label="synthetic healthy")
    a.set_title(m); a.set_xlabel("PC1"); a.legend(fontsize=7)
ax[0].set_ylabel("PC2"); plt.suptitle("Where the synthetic spectra land (PCA fitted on real training data)", y=1.03, fontweight="bold"); plt.tight_layout(); plt.show()
""")
code(r"""
syn = B.LAST_GAN["synth"]; real_h = Xtr[ytr == 0]
fig, ax = plt.subplots(1, 3, figsize=(17, 3.8))
ax[0].plot(GRID, real_h.mean(0), color=COL["Healthy"], label="real healthy (mean)"); ax[0].plot(GRID, syn.mean(0), "--", color="#F39C12", label="GAN synthetic (mean)"); ax[0].fill_between(GRID, syn.mean(0) - syn.std(0), syn.mean(0) + syn.std(0), color="#F39C12", alpha=.15); ax[0].legend(fontsize=8); ax[0].set_title("GAN quality: mean spectrum"); ax[0].set_xlabel("cm$^{-1}$")
sm = out["smote"][0][len(ytr):]; ax[1].plot(GRID, real_h.mean(0), color=COL["Healthy"], label="real healthy"); ax[1].plot(GRID, sm.mean(0), "--", color="#8E44AD", label="SMOTE synthetic"); ax[1].legend(fontsize=8); ax[1].set_title("SMOTE: mean spectrum"); ax[1].set_xlabel("cm$^{-1}$")
h = B.LAST_GAN["hist"]; ax[2].plot(h[:, 0], label="discriminator loss", lw=.8); ax[2].plot(h[:, 1], label="generator loss", lw=.8); ax[2].set_xlabel("training step"); ax[2].set_title(f"GAN training ({B.LAST_GAN['mode'].upper()}, {len(h)} steps)"); ax[2].legend()
plt.tight_layout(); plt.show()
print(f"GAN used: {B.LAST_GAN['mode'].upper()} (stable, so no WGAN-GP fallback needed). Mean |real mean - synthetic mean| = {np.abs(real_h.mean(0) - syn.mean(0)).mean():.3f} (SNV units).")
print(f"Only {len(real_h)} real healthy spectra were available to train the GAN, so the synthetic ones are an approximation, not new biology.")
""")
md("**What we see.** All three methods add 22 synthetic healthy spectra. SMOTE and SVM-SMOTE stay between existing real points; the GAN spreads more freely. The GAN's mean spectrum follows the real one closely, and its losses stay in a stable range.")

md(r"""
## 10. Results: 5 models × 4 balancing conditions
**What.** Every model is fine-tuned from its public-pretrained weights on each balanced training set and evaluated on the **same 18 real test spectra**.

**Read with care.** With 18 test spectra, **one wrong prediction moves accuracy by 5.6 percentage points**, so differences between cells are mostly noise. Always predicting "disease" would already score 72 % (13/18).
""")
code(r"""
d = pd.read_csv(M + "part2_test_results_all_runs.csv")
fig, ax = plt.subplots(1, 3, figsize=(18, 3.9))
for a, v, t in [(ax[0], "accuracy", "Test accuracy"), (ax[1], "roc_auc", "Test ROC-AUC")]:
    sns.heatmap(d.pivot(index="model", columns="balance", values=v)[BALANCE], annot=True, fmt=".2f", cmap="YlGnBu", ax=a, vmin=.4 if v == "roc_auc" else .5, vmax=.9, cbar=False); a.set_title(t); a.set_xlabel(""); a.set_ylabel("")
from sklearn.metrics import roc_curve
for n in MODELS:
    p = np.load(f"{CK}/s4_pred_svmsmote_{n}.npy"); f, t, _ = roc_curve(y[TE], p); ax[2].plot(f, t, color=PAL[n], label=n)
ax[2].plot([0, 1], [0, 1], "k--"); ax[2].set_title("ROC on the 18 test spectra (SVM-SMOTE)"); ax[2].set_xlabel("false positive rate"); ax[2].set_ylabel("true positive rate"); ax[2].legend(fontsize=8)
plt.tight_layout(); plt.show()
display(d[["model", "balance", "accuracy", "precision", "recall", "f1", "specificity", "roc_auc"]].round(3).sort_values("accuracy", ascending=False).head(8))
""")

md(r"""
## 11. Choosing the best pipeline: cross-validation on training data only
**What.** To pick the best model and balancing method we do **not** look at the test accuracy (that would be cheating). Instead we run **5-fold stratified cross-validation inside the training data**, with the *same folds for every model*, refitting the balancing on each training fold. The score is **balanced accuracy** (average of sensitivity and specificity), which is fair under class imbalance.
""")
code(r"""
cv = pd.read_csv(M + "cv_scores_per_fold.csv"); sel = json.load(open(f"{CK}/best.json"))
fig, ax = plt.subplots(1, 2, figsize=(17, 4.2), gridspec_kw={"width_ratios": [1.5, 1]})
sns.boxplot(data=cv, x="model", y="balanced_acc", hue="balance", hue_order=BALANCE, palette="Set2", ax=ax[0], showfliers=False); sns.stripplot(data=cv, x="model", y="balanced_acc", hue="balance", hue_order=BALANCE, dodge=True, color="k", size=2.5, alpha=.5, ax=ax[0], legend=False)
ax[0].axhline(.5, color="grey", ls="--", lw=1); ax[0].set_title("Balanced accuracy per CV fold (5 folds)"); ax[0].set_ylabel("balanced accuracy"); ax[0].set_xlabel(""); ax[0].legend(fontsize=8, ncol=2)
sm = cv.groupby(["model", "balance"]).balanced_acc.mean().unstack()[BALANCE]; sns.heatmap(sm, annot=True, fmt=".2f", cmap="YlGnBu", vmin=.4, vmax=.75, cbar=False, ax=ax[1]); ax[1].set_title("Mean CV balanced accuracy"); ax[1].set_xlabel(""); ax[1].set_ylabel("")
plt.tight_layout(); plt.show()
cs = pd.read_csv(M + "cv_summary.csv"); display(cs[["model", "balance", "balanced_acc_mean", "balanced_acc_std", "roc_auc_mean"]].head(6).round(3))
display(Markdown(f"### Selected by CV: **{sel['model']} + {sel['balance']}** (mean balanced accuracy {sel['cv_balanced_acc']:.3f})"))
""")
md("**Notes.** (1) The winner, **Swin-T + SVM-SMOTE**, leads by a small margin with a large fold-to-fold spread (± 0.17). (2) **ResNet50 scores exactly 0.50 in every fold**: it predicted one class every time under the short CV training schedule. This is a likely training-schedule issue that was not investigated, so its CV score says little about its real ability.")

md(r"""
## 12. Hyperparameter tuning: nested cross-validation
**What.** For the selected model we tune the classification head's **learning rate, weight decay, dropout and batch size**. To save time, the backbone stays **frozen** and its features are cached; only the small head is trained.

**Nested CV** (outer 5 folds, inner 3 folds) gives an honest estimate: hyperparameters are chosen in the *inner* loop, and the *outer* fold, which never influenced the choice, measures the result. Three search strategies are compared: **Grid Search**, **Random Search** and **Optuna (TPE)**, by score and runtime. Balancing is refit inside every inner fold.
""")
code(r"""
nf = pd.read_csv(M + "nested_cv_folds.csv"); nm = pd.read_csv(M + "nested_cv_method_comparison.csv"); display(nm.round(3))
fig, ax = plt.subplots(1, 3, figsize=(17, 3.8))
sns.barplot(data=nf, x="search", y="outer_score", order=["grid", "random", "optuna"], errorbar="sd", palette="Set2", ax=ax[0]); sns.stripplot(data=nf, x="search", y="outer_score", order=["grid", "random", "optuna"], color="k", size=4, ax=ax[0]); ax[0].set_title("Outer-fold score (honest estimate)"); ax[0].set_ylabel("balanced accuracy"); ax[0].set_xlabel("")
sns.barplot(data=nf, x="search", y="runtime_s", order=["grid", "random", "optuna"], errorbar=None, palette="Set2", ax=ax[1]); ax[1].set_title("Search runtime per outer fold (s)"); ax[1].set_xlabel(""); ax[1].set_ylabel("seconds")
for s_, g in nf.groupby("search"): ax[2].scatter(g.runtime_s, g.outer_score, label=s_, s=40)
ax[2].set_xlabel("runtime (s)"); ax[2].set_ylabel("outer score"); ax[2].set_title("Score vs runtime"); ax[2].legend()
plt.tight_layout(); plt.show()
fin = pd.read_csv(M + "final_test_metrics_tuned.csv").iloc[0]; pr = json.loads(fin.params)
display(Markdown(f"**Winning search method:** `{fin.search}`; tuned parameters: learning rate = {pr['lr']:.2e}, weight decay = {pr['wd']:.2e}, dropout = {pr['dropout']:.2f}, batch size = {pr['bs']}"))
""")
md(r"""
### Final model, evaluated **once** on the held-out test set
The tuned head is fitted on the whole balanced training set and then tested a single time on the 18 real test spectra.
""")
code(r"""
from scipy.stats import beta
k, n = int(fin.tn + fin.tp), int(fin.tn + fin.fp + fin.fn + fin.tp); lo, hi = beta.ppf(.025, k, n - k + 1), beta.ppf(.975, k + 1, n - k)
fig, ax = plt.subplots(1, 3, figsize=(16, 3.8), gridspec_kw={"width_ratios": [1, 1.3, 1.1]})
sns.heatmap(np.array([[fin.tn, fin.fp], [fin.fn, fin.tp]]), annot=True, fmt="d", cmap="Blues", cbar=False, xticklabels=CLS, yticklabels=CLS, ax=ax[0], annot_kws={"size": 16}); ax[0].set_title("Final test confusion matrix"); ax[0].set_xlabel("predicted"); ax[0].set_ylabel("true"); ax[0].grid(False)
mm = {"accuracy": fin.accuracy, "balanced_acc": fin.balanced_acc, "precision": fin.precision, "recall": fin.recall, "specificity": fin.specificity, "f1": fin.f1, "roc_auc": fin.roc_auc}
ax[1].barh(list(mm)[::-1], list(mm.values())[::-1], color="#2E75B6"); ax[1].axvline(13 / 18, color="red", ls="--", lw=1.2); ax[1].text(13 / 18 - .01, len(mm) - .35, "always-'disease' accuracy 0.72", color="red", fontsize=8, ha="right"); ax[1].set_xlim(0, 1.05); ax[1].set_title("Final test metrics")
for i, v in enumerate(list(mm.values())[::-1]): ax[1].text(v + .01, i, f"{v:.2f}", va="center", fontsize=8)
ax[2].errorbar([fin.accuracy], [0], xerr=[[fin.accuracy - lo], [hi - fin.accuracy]], fmt="o", color="#C0392B", capsize=6); ax[2].axvline(13 / 18, color="red", ls="--", lw=1.2); ax[2].set_xlim(.3, 1); ax[2].set_yticks([]); ax[2].set_title(f"Accuracy {k}/{n} with 95% interval ({lo:.2f} - {hi:.2f})"); ax[2].set_xlabel("accuracy")
plt.tight_layout(); plt.show()
""")
md("**What we see.** 15 of 18 test spectra are correct (accuracy 0.83, AUC 0.83). That is above the 72 % majority baseline, but the 95 % interval is wide (about 59–96 %) because the test set is so small.")

md(r"""
## 13. Statistical comparison of the five models
**What.** Are the five models *really* different, or is the ranking just noise? Using the **same 5 CV folds for every model** (balancing = SVM-SMOTE) we test:

- **Repeated-measures ANOVA**, then **pairwise paired t-tests with Holm correction** (parametric: assumes roughly normal scores).
- **Friedman test**, then **Nemenyi post-hoc** (non-parametric, safer with only 5 folds).

If p ≥ 0.05, we cannot claim a difference.
""")
code(r"""
fs = pd.read_csv(M + "stats_fold_scores.csv", index_col=0); rk = pd.read_csv(M + "stats_ranking.csv", index_col=0); an = pd.read_csv(M + "stats_rm_anova.csv"); nem = pd.read_csv(M + "stats_nemenyi.csv", index_col=0)
ph = pd.read_csv(M + "stats_posthoc_paired_t_holm.csv")
display(Markdown("**Balanced accuracy per fold (same folds for all models):**")); display(fs.round(3))
display(Markdown("**Repeated-measures ANOVA:**")); display(an.round(4))
display(Markdown("**Ranking table:**")); display(rk.round(3))
pcol = [c for c in ph.columns if c.lower().startswith("p-corr") or c.lower() == "p_corr"]; keep = ["A", "B"] + pcol[:1] if pcol else ["A", "B"]
display(Markdown("**Pairwise paired t-tests, Holm-corrected p-values:**")); display(ph[[c for c in keep if c in ph.columns] + [c for c in ph.columns if c.lower() in ("t", "p-unc")]].round(4))
fig, ax = plt.subplots(1, 3, figsize=(17, 4))
sns.heatmap(fs, annot=True, fmt=".2f", cmap="YlGnBu", vmin=.4, vmax=.9, ax=ax[0], cbar=False); ax[0].set_title("Fold scores"); ax[0].set_ylabel("fold")
sns.heatmap(nem, annot=True, fmt=".2f", cmap="RdYlGn_r", vmin=0, vmax=1, ax=ax[1], cbar_kws={"label": "p-value"}); ax[1].set_title("Nemenyi post-hoc p-values (all > 0.05)")
r = rk.sort_values("mean_rank"); ax[2].barh(r.index[::-1], r.mean_rank[::-1], color=[PAL[m] for m in r.index[::-1]]); ax[2].set_title("Mean Friedman rank (lower = better)"); ax[2].set_xlabel("mean rank over 5 folds")
plt.tight_layout(); plt.show()
print(open(M + "stats_summary.txt").read())
""")
md("**Conclusion.** The differences between models are **not statistically significant** (p ≈ 0.40 and 0.54). Swin-T ranks first, but with 5 folds the tests have low power, so the ranking is **descriptive only**.")

md(r"""
## 14. PCA of the learned features (visualisation only)
**What.** Each fine-tuned model turns a scalogram into a feature vector. **PCA** squeezes these vectors into 2 dimensions so we can *see* whether the classes separate.

**Rule kept.** PCA is used **only for plotting**. It is never fed into a model and never used for SHAP. The features below are computed live from the saved weights (SVM-SMOTE-trained models).
""")
code(r"""
SALL = C.scalogram(X); ist = np.zeros(len(y), bool); ist[TE] = True; ev = {}
fig, ax = plt.subplots(1, 5, figsize=(22, 4.2))
for a, n in zip(ax, MODELS):
    net = C.Net(n, pretrained=False); net.load_state_dict(torch.load(f"{CK}/s4_svmsmote_{n}.pt")); net.to(C.DEV)
    Fm = C.get_features(net, SALL); p = PCA(3, random_state=42).fit(Fm); Z = p.transform(Fm); ev[n] = p.explained_variance_ratio_
    for k, nm in [(0, "Healthy"), (1, "Disease")]:
        for t, mk in [(False, "o"), (True, "^")]: m = (y == k) & (ist == t); a.scatter(Z[m, 0], Z[m, 1], c=COL[nm], marker=mk, s=32, edgecolor="white", lw=.4, label=f"{nm} {'test' if t else 'train'}")
    a.set_title(n); a.set_xlabel(f"PC1 ({ev[n][0]:.0%})"); a.set_ylabel(f"PC2 ({ev[n][1]:.0%})")
    del net; C.free()
ax[0].legend(fontsize=7); plt.suptitle("PCA of model features (circles = train, triangles = test)", y=1.03, fontweight="bold"); plt.tight_layout(); plt.show()
evd = pd.DataFrame(ev, index=["PC1", "PC2", "PC3"]).T; display(evd.round(3))
evd.plot(kind="bar", stacked=True, figsize=(8, 3.2), colormap="Blues_r", rot=0); plt.ylabel("explained variance"); plt.title("Variance explained by the first 3 components"); plt.show()
""")
md("**What we see.** The classes overlap in the 2D view for every model; there is some tendency to separate, but no clean split. That agrees with the moderate accuracy and the non-significant model differences.")

md(r"""
## 15. Explainable AI: SHAP
**What.** Which parts of the spectrum drive a prediction? SHAP assigns each input feature a contribution to the predicted disease probability.

**How (important).** We explain the **original spectrum**, not PCA components. The spectrum is split into **55 bands of 20 cm⁻¹**; the model wrapper is *spectrum → CWT image → Swin-T → disease probability*. A **permutation explainer** replaces bands with a background (mean of 10 training spectra) and measures the change. All 18 test spectra were explained; the additivity check error is ≤ 0.003.
""")
code(r"""
sh = pd.read_csv(M + "shap_top10_bands.csv"); display(sh[["rank", "band_cm1", "mean_abs_shap", "mean_shap_signed"]].round(4))
fig, ax = plt.subplots(figsize=(8, 3.8)); s_ = sh.iloc[::-1]; ax.barh(s_.band_cm1, s_.mean_abs_shap, color=np.where(s_.mean_shap_signed > 0, COL["Disease"], COL["Healthy"]))
ax.set_xlabel("mean |SHAP| (change in disease probability)"); ax.set_title("Top-10 most influential bands (red: pushes toward disease on average)"); plt.show()
print("Biochemical assignment of bands is deliberately NOT given: no verified citation was available, and none are invented.")
""")
md("**Beeswarm and violin plots** show every test spectrum: each dot is one spectrum and one band; colour is the band's intensity, the horizontal position is its effect on the prediction.")
code(r"""
for f, w in [("shap_beeswarm.png", 760), ("shap_violin.png", 760)]: display(Image(FIG + f, width=w))
""")
md("**Waterfall plots** explain *single* predictions: one correctly classified healthy spectrum, one correctly classified disease spectrum, and one **wrong** prediction. Bars show how each band pushes the probability up or down from the baseline.")
code(r"""
for f in ["shap_waterfall_correct_healthy.png", "shap_waterfall_correct_disease.png", "shap_waterfall_wrong_prediction.png"]:
    if os.path.exists(FIG + f): display(Image(FIG + f, width=620))
""")

md(r"""
## 16. Leakage checks
**Why.** A model can look great simply because the test data leaked into training. We checked the usual causes (the 98 % accuracy trigger was never reached).
""")
code(r"""
print(open(M + "leakage_checks.txt").read())
""")

md(r"""
## 17. Conclusions and limitations
""")
code(r"""
r1 = pd.read_csv(M + "part1_public_ranking.csv").iloc[0]; fin = pd.read_csv(M + "final_test_metrics_tuned.csv").iloc[0]; sel = json.load(open(f"{CK}/best.json"))
display(Markdown(f'''
### Result in one table
| Stage | Outcome |
|---|---|
| Public pretraining (grouped test, 1190 spectra) | best **{r1.model}**: accuracy {r1.accuracy:.3f}, AUC {r1.roc_auc:.3f} |
| Selection by 5-fold CV (training data only) | **{sel['model']} + {sel['balance']}**: balanced accuracy {sel['cv_balanced_acc']:.3f} |
| Tuning (nested CV) | best method **{fin.search}** (random search) |
| **Final test, evaluated once (18 spectra)** | **accuracy {fin.accuracy:.3f}, AUC {fin.roc_auc:.3f}, sensitivity {fin.recall:.2f}, specificity {fin.specificity:.2f}** (majority baseline 0.72) |
| Model differences | **not significant** (RM-ANOVA p = 0.40, Friedman p = 0.54) |
'''))
""")
md(r"""
### Limitations (please read)
- **Tiny test set:** 18 spectra (5 healthy). One prediction changes accuracy by 5.6 points; the 95 % interval for 15/18 is about 59–96 %.
- **No patient IDs:** replicate spectra from one person may sit in both train and test, which would make results look better than they are. This cannot be checked from the files.
- **Public data:** only 5 valid datasets (6 requested), three from one lab; the liver "control" is adjacent tissue. Licences are not stated in the package metadata and should be checked at the sources.
- **Swin-T is the *selected* pipeline, not a proven best:** the differences between models are not statistically significant.
- **ResNet50** collapsed to one class in all CV folds (not investigated), so its CV numbers are unreliable.
- **GAN** was trained on only 19 real healthy spectra and did not clearly beat SMOTE.
- Spectra were cropped to 500–1598 cm⁻¹; the final tuned model uses a frozen backbone, so it is not strictly comparable with the fine-tuned runs.

### Reproduce
```bash
bash setup.sh      # environment, ImageNet weights, public datasets
bash run_all.sh    # full pipeline (resumable), writes results/ and raman_results.zip
```
Code, weights (Swin-T, fp16, split into parts), report, metrics and figures: <https://github.com/askarikzm/Assigemnent_deepLearning>
""")

nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python (raman)", "language": "python", "name": "raman"}, "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
json.dump(nb, open("Raman_End_to_End.ipynb", "w"), indent=1)
print("cells:", len(cells))
