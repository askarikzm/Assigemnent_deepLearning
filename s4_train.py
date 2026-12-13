"""Step 7-8: balance TRAIN only, train 5 models x {unbalanced, SMOTE, SVM-SMOTE, GAN}, same real test set. GAN QC."""
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt
from common import *
import balance as B
if step_done("s4"): print("s4 already done - skipping"); raise SystemExit(0)
seed_all()
D = np.load(f"{CK}/mydata.npz"); X, y, tr, te = D["X"], D["y"], D["train"], D["test"]
tr2, va = train_test_split(tr, test_size=0.15, stratify=y[tr], random_state=SEED)   # val (real) for early stopping
Ste, Yte = scalogram(X[te]), None; Sva = scalogram(X[va]); Yva = torch.tensor(y[va], device=DEV)
rows = []; resf = f"{CK}/s4_rows.json"; rows = json.load(open(resf)) if os.path.exists(resf) else []
for meth in BALANCE:
    todo = [m for m in MODELS if not any(r["balance"] == meth and r["model"] == m for r in rows)]
    if not todo: continue
    seed_all(); t0 = time.time(); Xb, yb = B.balance(meth, X[tr2], y[tr2]); tb = time.time() - t0
    log(f"{meth}: train {len(tr2)} -> {len(yb)} (h {int((yb==0).sum())}/d {int((yb==1).sum())}) in {tb:.0f}s" + (f" [{B.LAST_GAN.get('mode')}]" if meth == "gan" else ""))
    if meth == "gan" and len(yb) > len(tr2):
        s = B.LAST_GAN["synth"]; k = B.LAST_GAN["synth_label"]; real = X[tr2][y[tr2] == k]
        fig, ax = plt.subplots(1, 3, figsize=(17, 4))
        ax[0].plot(GRID, real.mean(0), label="real mean"); ax[0].plot(GRID, s.mean(0), "--", label="synthetic mean"); ax[0].legend(); ax[0].set_title(f"GAN quality, class {'disease' if k else 'healthy'} ({B.LAST_GAN['mode']})"); ax[0].set_xlabel("cm$^{-1}$")
        allx = np.vstack([X[tr2], s]); pc = PCA(2, random_state=SEED).fit(X[tr2]); a, b = pc.transform(X[tr2]), pc.transform(s)
        ax[1].scatter(a[:, 0], a[:, 1], c=y[tr2], cmap="coolwarm", s=18, label="real"); ax[1].scatter(b[:, 0], b[:, 1], marker="x", c="k", s=18, label="synthetic"); ax[1].legend(); ax[1].set_title("PCA overlap (fit on real train)")
        ax[2].plot(B.LAST_GAN["hist"][:, 0], label="D loss"); ax[2].plot(B.LAST_GAN["hist"][:, 1], label="G loss"); ax[2].legend(); ax[2].set_title("GAN losses")
        plt.tight_layout(); plt.savefig(f"{RES}/figures/gan_quality.png", dpi=300); plt.close()
        json.dump(dict(mode=B.LAST_GAN["mode"], mean_abs_diff_real_vs_synth=float(np.abs(real.mean(0) - s.mean(0)).mean())), open(f"{RES}/metrics/gan_quality.json", "w"))
    Sb, Yb = scalogram(Xb), torch.tensor(yb, device=DEV)
    for name in todo:
        seed_all(); t0 = time.time(); net = fit(load_pretrained(name), Sb, Yb, Sva, Yva, head_ep=5, last_ep=10, bs=64, lr_last=5e-5 if "vit" in name or "swin" in name else 1e-4)
        p = predict_proba(net, Ste); m = metrics(y[te], p); m.update(model=name, balance=meth, n_train=len(yb), minutes=(time.time() - t0) / 60); rows.append(m)
        torch.save({k: v.cpu() for k, v in net.state_dict().items()}, f"{CK}/s4_{meth}_{name}.pt"); np.save(f"{CK}/s4_pred_{meth}_{name}.npy", p)
        json.dump(rows, open(resf, "w")); log(f"  {name:9s} acc {m['accuracy']:.3f} auc {m['roc_auc']:.3f} ({m['minutes']:.1f} min)")
        if m["accuracy"] > 0.98: log("  >98% accuracy: leakage check required (see leak_check.py output)")
        del net; free()
df = pd.DataFrame(rows); df.to_csv(f"{RES}/metrics/part2_test_results_all_runs.csv", index=False)
mark_done("s4")
