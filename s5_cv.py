"""Model + balancing selection by 5-fold CV on TRAIN only (same folds for every model). Feeds the statistics."""
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from common import *
import balance as B
if step_done("s5"): print("s5 already done - skipping"); raise SystemExit(0)
D = np.load(f"{CK}/mydata.npz"); X, y, tr = D["X"], D["y"], D["train"]
skf = list(StratifiedKFold(5, shuffle=True, random_state=SEED).split(tr, y[tr]))
f = f"{CK}/s5_rows.json"; rows = json.load(open(f)) if os.path.exists(f) else []
for meth in BALANCE:
    for k, (a, b) in enumerate(skf):
        todo = [m for m in MODELS if not any(r["balance"] == meth and r["fold"] == k and r["model"] == m for r in rows)]
        if not todo: continue
        seed_all(); Xb, yb = B.balance(meth, X[tr[a]], y[tr[a]])      # balancing fitted on the training fold only
        Sb, Yb, Sv = scalogram(Xb), torch.tensor(yb, device=DEV), scalogram(X[tr[b]])
        for name in todo:
            seed_all(); net = fit(load_pretrained(name), Sb, Yb, None, None, head_ep=3, last_ep=5, bs=64, lr_last=5e-5 if "vit" in name or "swin" in name else 1e-4)
            m = metrics(y[tr[b]], predict_proba(net, Sv)); m.update(model=name, balance=meth, fold=k); rows.append(m); del net; free()
        json.dump(rows, open(f, "w")); log(f"CV {meth} fold {k} done")
df = pd.DataFrame(rows); df.to_csv(f"{RES}/metrics/cv_scores_per_fold.csv", index=False)
s = df.groupby(["model", "balance"])[["balanced_acc", "roc_auc", "accuracy", "f1"]].agg(["mean", "std"]); s.columns = ["_".join(c) for c in s.columns]
s = s.reset_index().sort_values(["balanced_acc_mean", "roc_auc_mean"], ascending=False); s.to_csv(f"{RES}/metrics/cv_summary.csv", index=False)
best = s.iloc[0]; json.dump(dict(model=best["model"], balance=best["balance"], cv_balanced_acc=float(best["balanced_acc_mean"])), open(f"{CK}/best.json", "w"))
log(f"BEST by CV (train only): {best['model']} + {best['balance']} (bal.acc {best['balanced_acc_mean']:.3f})")
mark_done("s5")
