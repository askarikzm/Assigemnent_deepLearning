import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
fig, ax = plt.subplots(figsize=(11, 6.2)); ax.set_xlim(0, 110); ax.set_ylim(0, 62); ax.axis("off")
C = dict(data="#DCE9F7", prep="#E3F1E1", bal="#FDEFD0", model="#F6DDE0", eval="#E6E0F3", out="#EEEEEE")
def box(x, y, w, h, txt, c, fs=8.5, bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.3,rounding_size=1.2", fc=c, ec="#444", lw=1))
    ax.text(x + w / 2, y + h / 2, txt, ha="center", va="center", fontsize=fs, fontweight="bold" if bold else "normal", linespacing=1.25)
def arr(x1, y1, x2, y2, st="-|>"):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle=st, mutation_scale=11, lw=1.2, color="#333"))
ax.text(55, 60, "Best pipeline: Raman spectrum → CWT scalogram → Swin-T (transfer learning) → healthy / disease", ha="center", fontsize=11, fontweight="bold")
# row 1: data and preprocessing
box(1, 44, 17, 11, "Own data\n62 disease + 27 healthy\n935 pts, 152–1999 cm⁻¹", C["data"])
box(22, 44, 22, 11, "Preprocessing (order fixed)\n1 Savitzky–Golay smoothing\n2 arPLS baseline\n3 SNV normalisation\n→ grid 500–1598 cm⁻¹, 512 pts", C["prep"], 8)
box(48, 44, 16, 11, "Stratified 80/20 split\nBEFORE balancing\ntrain 71 | test 18 (real)", C["prep"])
box(68, 44, 20, 11, "Balance TRAIN only\nSVM-SMOTE (selected)\nalso SMOTE, cGAN (DCGAN)\n+22 synthetic healthy → 41/41", C["bal"], 8)
box(92, 44, 17, 11, "1D spectrum →\nMorlet CWT scalogram\n224×224×3 (viridis)", C["prep"])
for a, b in [(18, 22), (44, 48), (64, 68), (88, 92)]: arr(a, 49.5, b, 49.5)
# row 2: model
box(1, 22, 24, 15, "Part 1: public pretraining\n5 Raman datasets, same\npreprocessing, grouped 80/20\nSwin-T (ImageNet weights):\nhead → last block", C["model"], 8)
box(30, 22, 25, 15, "Part 2: fine-tune on own data\nSwin-T, head → last block\n(lower LR), bf16, batch 64,\nearly stopping\nused for CV selection, PCA, SHAP", C["model"], 8)
box(60, 22, 27, 15, "Final classifier\nfrozen public-pretrained Swin-T\nfeatures + head tuned by Random\nSearch (lr, wd, dropout, batch)\nnested CV 5 outer / 3 inner", C["model"], 8, True)
box(92, 22, 17, 15, "Output\nP(disease)\nHealthy | Disease", C["out"], 9, True)
arr(25, 29.5, 30, 29.5); arr(55, 29.5, 60, 29.5); arr(87, 29.5, 92, 29.5)
# scalogram feeds the own-data stages (elbow connector)
ax.plot([100.5, 100.5, 42.5], [43.7, 40.2, 40.2], color="#333", lw=1.2); arr(42.5, 40.2, 42.5, 37.4)
ax.text(70, 41, "scalogram images of balanced train set", fontsize=7.5, color="#444", ha="center")
# row 3: evaluation
box(1, 2, 25, 14, "Model selection (train only)\n5-fold CV, same folds, 5 models × 4\nbalancing → Swin-T + SVM-SMOTE\nbalanced acc 0.67 ± 0.17", C["eval"], 8)
box(30, 2, 25, 14, "Statistics (5 folds)\nRM-ANOVA + Holm post-hoc (p=0.40)\nFriedman + Nemenyi (p=0.54)\n→ no significant difference", C["eval"], 8)
box(59, 2, 22, 14, "Explainability\nPCA of features (visual only)\nSHAP permutation, 55 bands\nof the original spectrum", C["eval"], 8)
box(85, 2, 24, 14, "Final test (once, 18 real)\nacc 83.3%, AUC 0.83\nsens 0.85, spec 0.80\nmajority baseline 72%", C["out"], 8, True)
plt.tight_layout(); plt.savefig("architecture.png", dpi=300, bbox_inches="tight"); print("ok")
