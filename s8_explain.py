"""Steps 11-12: PCA of model features (visualisation only) and SHAP on ORIGINAL spectrum bands (not PCA)."""
import pandas as pd, shap
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt
from common import *
if step_done("s8"): print("s8 already done - skipping"); raise SystemExit(0)
seed_all(); best = json.load(open(f"{CK}/best.json")); meth = best["balance"]
D = np.load(f"{CK}/mydata.npz"); X, y, tr, te = D["X"], D["y"], D["train"], D["test"]; S = scalogram(X)
# ---- PCA (visualisation only; never used as model input or for SHAP)
ev = []
for name in MODELS:
    net = Net(name, pretrained=False); net.load_state_dict(torch.load(f"{CK}/s4_{meth}_{name}.pt")); net.to(DEV)
    Fm = get_features(net, S); p = PCA(3, random_state=SEED).fit(Fm); Z = p.transform(Fm); ev.append(dict(model=name, **{f"PC{i+1}": v for i, v in enumerate(p.explained_variance_ratio_)}, cum3=p.explained_variance_ratio_.sum()))
    ist = np.zeros(len(y), bool); ist[te] = True
    fig = plt.figure(figsize=(11, 4.5)); a = fig.add_subplot(121); a3 = fig.add_subplot(122, projection="3d")
    for k, c, n in [(0, "tab:blue", "Healthy"), (1, "tab:red", "Disease")]:
        for t, mk in [(False, "o"), (True, "^")]:
            m = (y == k) & (ist == t); a.scatter(Z[m, 0], Z[m, 1], c=c, marker=mk, s=25, label=f"{n} {'test' if t else 'train'}"); a3.scatter(Z[m, 0], Z[m, 1], Z[m, 2], c=c, marker=mk, s=18)
    a.set_xlabel(f"PC1 ({p.explained_variance_ratio_[0]:.1%})"); a.set_ylabel(f"PC2 ({p.explained_variance_ratio_[1]:.1%})"); a.legend(fontsize=7); a.set_title(f"{name} features (PCA, visualisation only)")
    plt.tight_layout(); plt.savefig(f"{RES}/figures/pca_{name}.png", dpi=300); plt.close(); del net; free()
pd.DataFrame(ev).to_csv(f"{RES}/metrics/pca_explained_variance.csv", index=False)
# ---- SHAP
name = best["model"]; net = Net(name, pretrained=False); net.load_state_dict(torch.load(f"{CK}/s4_{meth}_{name}.pt")); net.to(DEV).eval()
edges = np.arange(500, 1598 + 1e-6, 20); nb = len(edges) - 1; bidx = np.clip(np.digitize(GRID, edges) - 1, 0, nb - 1)
Mb = np.zeros((nb, len(GRID)), np.float32); Mb[bidx, np.arange(len(GRID))] = 1
fn = [f"{int(edges[i])}-{int(edges[i+1])} cm⁻¹" for i in range(nb)]
rng = np.random.RandomState(SEED); bg = X[rng.choice(tr, min(10, len(tr)), replace=False)].mean(0)   # background = mean of 10 train spectra
Mt = torch.tensor(Mb, device=DEV)
@torch.no_grad()
def prob_of(spec):
    out = []
    for i in range(0, len(spec), 256): out.append(predict_proba(net, scalogram(spec[i:i + 256]), bs=256))
    return np.concatenate(out)
pte = prob_of(X[te]); order = te[:100]; vals, base, bm, fx = [], [], [], []
nmax = 2 if SMOKE else 100
for i in te[:nmax]:
    xi = torch.tensor(X[i], device=DEV, dtype=torch.float32); bgt = torch.tensor(bg, device=DEV, dtype=torch.float32)
    def f(Z, xi=xi):
        Zt = torch.tensor(np.asarray(Z), device=DEV, dtype=torch.float32); spec = bgt[None] + (Zt @ Mt) * (xi - bgt)[None]
        return prob_of(spec.cpu().numpy())
    ex = shap.PermutationExplainer(f, shap.maskers.Independent(np.zeros((1, nb)), max_samples=1)); sv = ex(np.ones((1, nb)), max_evals=(2 * nb + 1) * (2 if SMOKE else 8))
    vals.append(sv.values[0]); base.append(float(sv.base_values[0] if np.ndim(sv.base_values) else sv.base_values)); bm.append((Mb @ X[i]) / Mb.sum(1)); fx.append(float(f(np.ones((1, nb)))[0]))
    log(f"SHAP sample {len(vals)}/{min(nmax, len(te))}")
V, Bm, base = np.array(vals), np.array(bm), np.array(base); ti = te[:nmax]; pr = (pte[:nmax] >= .5).astype(int); yt = y[ti]
add_err = float(np.abs(base + V.sum(1) - np.array(fx)).max()); log(f"SHAP additivity max error {add_err:.4f}")
E = shap.Explanation(values=V, base_values=base, data=Bm, feature_names=fn)
def pick(cond):
    w = np.where(cond)[0]; return int(w[0]) if len(w) else None
cases = {"correct_healthy": pick((yt == 0) & (pr == 0)), "correct_disease": pick((yt == 1) & (pr == 1)), "wrong_prediction": pick(yt != pr)}
for k, i in cases.items():
    if i is None: log(f"no sample for {k} in test set"); continue
    plt.figure(); shap.plots.waterfall(E[i], max_display=12, show=False); plt.title(f"{k} (true={'D' if yt[i] else 'H'}, P(disease)={pte[i]:.2f})", fontsize=9); plt.savefig(f"{RES}/figures/shap_waterfall_{k}.png", dpi=300, bbox_inches="tight"); plt.close()
plt.figure(); shap.plots.beeswarm(E, max_display=15, show=False); plt.savefig(f"{RES}/figures/shap_beeswarm.png", dpi=300, bbox_inches="tight"); plt.close()
plt.figure(); shap.plots.violin(V, features=Bm, feature_names=fn, max_display=15, show=False); plt.savefig(f"{RES}/figures/shap_violin.png", dpi=300, bbox_inches="tight"); plt.close()
imp = np.abs(V).mean(0); top = np.argsort(-imp)[:10]
pd.DataFrame(dict(rank=range(1, 11), band_cm1=[fn[i] for i in top], mean_abs_shap=imp[top], mean_shap_signed=V.mean(0)[top],
    biochemical_assignment="not assigned: no verified citation (to be added by the user from literature)")).to_csv(f"{RES}/metrics/shap_top10_bands.csv", index=False)
json.dump(dict(n_explained=len(V), test_cases={k: (None if v is None else int(ti[v])) for k, v in cases.items()}, additivity_max_error=add_err, background="mean of 10 random train spectra", band_width_cm1=20), open(f"{RES}/metrics/shap_info.json", "w"))
mark_done("s8")
