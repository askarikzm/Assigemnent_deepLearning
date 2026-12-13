"""Steps 2-4: ImageNet transfer learning on merged public data (5 models), grouped 80/20 test, ranking"""
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold
import matplotlib.pyplot as plt
from common import *
seed_all()
D = np.load(f"{CK}/public.npz"); X, y, grp, src = D["X"], D["y"], D["group"], D["source"]
sgk = StratifiedGroupKFold(5, shuffle=True, random_state=SEED)
tr, te = next(sgk.split(X, y, grp)); assert not set(grp[tr]) & set(grp[te])
tr2, va = next(StratifiedGroupKFold(8, shuffle=True, random_state=SEED).split(X[tr], y[tr], grp[tr])); va, tr2 = tr[va], tr[tr2]
log(f"public split train {len(tr2)} val {len(va)} test {len(te)} (grouped, no patient overlap)")
S = {k: scalogram(X[i]) for k, i in [("tr", tr2), ("va", va), ("te", te)]}
Y = {k: torch.tensor(y[i], device=DEV) for k, i in [("tr", tr2), ("va", va), ("te", te)]}
rows = []
for name in MODELS:
    if os.path.exists(f"{CK}/pretrain_{name}.metrics.json"):
        rows.append(json.load(open(f"{CK}/pretrain_{name}.metrics.json"))); continue
    seed_all(); t0 = time.time(); net = Net(name).to(DEV)
    lr_last = 5e-5 if name in ("vit_b_16", "swin_t") else 1e-4
    fit(net, S["tr"], Y["tr"], S["va"], Y["va"], head_ep=4, last_ep=8, lr=1e-3, lr_last=lr_last, bs=64)
    p = predict_proba(net, S["te"]); m = metrics(y[te], p); m.update(model=name, train_min=(time.time() - t0) / 60)
    torch.save({k: v.cpu() for k, v in net.state_dict().items()}, f"{CK}/pretrain_{name}.pt")
    np.savez(f"{CK}/pretrain_{name}_pred.npz", y=y[te], p=p)
    json.dump(m, open(f"{CK}/pretrain_{name}.metrics.json", "w")); rows.append(m)
    log(f"PRETRAIN {name}: acc {m['accuracy']:.3f} auc {m['roc_auc']:.3f} ({m['train_min']:.1f} min)")
    del net; free()
df = pd.DataFrame(rows).sort_values("accuracy", ascending=False); df.insert(0, "rank", range(1, len(df) + 1))
df.to_csv(f"{RES}/metrics/part1_public_ranking.csv", index=False)
# per-dataset test accuracy for best model could be added; confusion matrices + ROC
from sklearn.metrics import roc_curve
fig, ax = plt.subplots(1, 6, figsize=(24, 4))
for a, r in zip(ax, df.itertuples()):
    cm = np.array([[r.tn, r.fp], [r.fn, r.tp]]); a.imshow(cm, cmap="Blues"); a.set_title(f"{r.model} acc={r.accuracy:.3f}")
    for i in range(2):
        for j in range(2): a.text(j, i, cm[i, j], ha="center", va="center")
    a.set_xticks([0, 1], ["Healthy", "Disease"]); a.set_yticks([0, 1], ["Healthy", "Disease"]); a.set_xlabel("Predicted"); a.set_ylabel("True")
for n in df.model:
    z = np.load(f"{CK}/pretrain_{n}_pred.npz"); f, t, _ = roc_curve(z["y"], z["p"]); ax[5].plot(f, t, label=n)
ax[5].plot([0, 1], [0, 1], "k--"); ax[5].legend(fontsize=7); ax[5].set_title("ROC (public test)")
plt.tight_layout(); plt.savefig(f"{RES}/figures/part1_confusion_roc.png", dpi=300); plt.close()
mark_done("s2")
