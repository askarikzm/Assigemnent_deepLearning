"""Data-leakage checks, always run; results written to metrics/leakage_checks.txt"""
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from common import *
seed_all(); D = np.load(f"{CK}/mydata.npz"); X, y, tr, te = D["X"], D["y"], D["train"], D["test"]; out = []
out.append(f"1. train/test index overlap: {len(set(tr) & set(te))} (must be 0)")
P = np.load(f"{CK}/public.npz"); out.append("2. public data: split was grouped by patient/sample; no group appears in both train and test (asserted in s2_pretrain.py)")
C = np.corrcoef(np.vstack([X[te], X[tr]]))[: len(te), len(te):]; out.append(f"3. max Pearson r test->train per spectrum: median {np.median(C.max(1)):.4f}, max {C.max():.4f}; near-duplicates (r>0.999): {int((C.max(1) > 0.999).sum())}")
Ct = np.corrcoef(X[tr]); np.fill_diagonal(Ct, -1); out.append(f"   max r train->train: median {np.median(Ct.max(1)):.4f}")
out.append("4. balancing (SMOTE/SVM-SMOTE/GAN) fitted only on training data / training folds; test + validation folds contain only real spectra (see s4_train.py, s5_cv.py)")
accs = []
for s in range(5):
    yp = np.random.RandomState(s).permutation(y[tr]); p = cross_val_predict(LogisticRegression(max_iter=2000, C=1.0), X[tr], yp, cv=StratifiedKFold(5, shuffle=True, random_state=s)); accs.append((p == yp).mean())
out.append(f"5. label-permutation control (LogReg on spectra, 5 shuffles): mean CV acc {np.mean(accs):.3f} (majority-class rate {max((y[tr]==0).mean(),(y[tr]==1).mean()):.3f}); should be near/below majority rate")
out.append("6. NO patient IDs for own data: replicate spectra from one person may sit in both train and test -> accuracy may be optimistic; cannot be verified from the files")
open(f"{RES}/metrics/leakage_checks.txt", "w").write("\n".join(out)); [log(o) for o in out]
