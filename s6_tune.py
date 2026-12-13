"""Step 9: nested CV (outer 5 / inner 3) on cached frozen features; GridSearch vs Optuna-TPE vs RandomSearch; final test once."""
import itertools, pandas as pd, optuna
from sklearn.model_selection import StratifiedKFold
from common import *
import balance as B
if step_done("s6"): print("s6 already done - skipping"); raise SystemExit(0)
optuna.logging.set_verbosity(optuna.logging.WARNING)
best = json.load(open(f"{CK}/best.json")); name, meth = best["model"], best["balance"]
D = np.load(f"{CK}/mydata.npz"); X, y, tr, te = D["X"], D["y"], D["train"], D["test"]
net = load_pretrained(name); net.set_stage("head")   # frozen public-pretrained backbone
EP = 3 if SMOKE else 60; NT = 2 if SMOKE else 12
cache = {}
def feats(idx):
    key = tuple(idx)
    if key not in cache:
        Xb, yb = B.balance(meth, X[idx], y[idx]); cache[key] = (get_features(net, scalogram(Xb)), yb)
    return cache[key]
def train_head(Ft, yt, p):
    mu, sd = Ft.mean(0), Ft.std(0) + 1e-6; head = nn.Sequential(nn.Dropout(p["dropout"]), nn.Linear(Ft.shape[1], 2)).to(DEV)
    Z = torch.tensor((Ft - mu) / sd, device=DEV, dtype=torch.float32); Y = torch.tensor(yt, device=DEV)
    opt = torch.optim.AdamW(head.parameters(), lr=p["lr"], weight_decay=p["wd"]); n = len(Y)
    for e in range(EP):
        head.train(); perm = torch.randperm(n, device=DEV)
        for i in range(0, n, p["bs"]):
            j = perm[i:i + p["bs"]]; l = F.cross_entropy(head(Z[j]), Y[j]); opt.zero_grad(); l.backward(); opt.step()
    head.eval(); return lambda Fv: torch.softmax(head(torch.tensor((Fv - mu) / sd, device=DEV, dtype=torch.float32)), 1)[:, 1].detach().cpu().numpy()
def inner_score(idx, p):
    s = []
    for a, b in StratifiedKFold(3, shuffle=True, random_state=SEED).split(idx, y[idx]):
        Ft, yt = feats(idx[a]); pr = train_head(Ft, yt, p)
        Fv = get_features(net, scalogram(X[idx[b]])); s.append(metrics(y[idx[b]], pr(Fv))["balanced_acc"])
    return float(np.mean(s))
GRIDS = dict(lr=[1e-3, 1e-2], wd=[1e-4, 1e-2], dropout=[0.0, 0.3, 0.5], bs=[16, 64])
def search(method, idx):
    t0 = time.time(); rng = np.random.RandomState(SEED)
    if method == "grid":
        cands = [dict(zip(GRIDS, v)) for v in itertools.product(*GRIDS.values())]
        if SMOKE: cands = cands[:2]
        sc = [(inner_score(idx, p), p) for p in cands]; b = max(sc, key=lambda t: t[0])
    elif method == "random":
        cands = [dict(lr=float(10 ** rng.uniform(-4, -1.5)), wd=float(10 ** rng.uniform(-5, -1)), dropout=float(rng.uniform(0, .6)), bs=int(rng.choice([16, 32, 64]))) for _ in range(NT)]
        sc = [(inner_score(idx, p), p) for p in cands]; b = max(sc, key=lambda t: t[0])
    else:
        st = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=SEED))
        def obj(t): return inner_score(idx, dict(lr=t.suggest_float("lr", 1e-4, 3e-2, log=True), wd=t.suggest_float("wd", 1e-5, 1e-1, log=True), dropout=t.suggest_float("dropout", 0, .6), bs=t.suggest_categorical("bs", [16, 32, 64])))
        st.optimize(obj, n_trials=NT); b = (st.best_value, st.best_params)
    return b[1], b[0], time.time() - t0
rows = []; outer = list(StratifiedKFold(5, shuffle=True, random_state=SEED).split(tr, y[tr]))
for k, (a, b) in enumerate(outer):
    for meth_s in ["grid", "random", "optuna"]:
        seed_all(); p, inner, rt = search(meth_s, tr[a]); Ft, yt = feats(tr[a]); pr = train_head(Ft, yt, p)
        o = metrics(y[tr[b]], pr(get_features(net, scalogram(X[tr[b]]))))["balanced_acc"]
        rows.append(dict(outer_fold=k, search=meth_s, inner_score=inner, outer_score=o, runtime_s=rt, params=json.dumps(p))); log(f"nested fold {k} {meth_s}: inner {inner:.3f} outer {o:.3f} ({rt:.0f}s)")
df = pd.DataFrame(rows); df.to_csv(f"{RES}/metrics/nested_cv_folds.csv", index=False)
sm = df.groupby("search").agg(outer_mean=("outer_score", "mean"), outer_std=("outer_score", "std"), inner_mean=("inner_score", "mean"), runtime_s_mean=("runtime_s", "mean")).reset_index()
sm.to_csv(f"{RES}/metrics/nested_cv_method_comparison.csv", index=False)
win = sm.sort_values(["outer_mean", "runtime_s_mean"], ascending=[False, True]).iloc[0]["search"]; log(f"best search method by nested outer score: {win}")
seed_all(); p, inner, _ = search(win, tr); Ft, yt = feats(tr); pr = train_head(Ft, yt, p)
pt = pr(get_features(net, scalogram(X[te]))); m = metrics(y[te], pt); m.update(model=name, balance=meth, search=win, params=json.dumps(p), note="frozen public-pretrained backbone + tuned head; evaluated ONCE on held-out test")
pd.DataFrame([m]).to_csv(f"{RES}/metrics/final_test_metrics_tuned.csv", index=False); log(f"FINAL TUNED TEST: acc {m['accuracy']:.3f} auc {m['roc_auc']:.3f}")
mark_done("s6")
