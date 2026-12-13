"""Step 1: public datasets -> common grid, same preprocessing, source column, data_sources.csv"""
import collections, pandas as pd
from common import *
if step_done("s1"): print("s1 already done - skipping"); raise SystemExit(0)
seed_all()
from raman_data import raman_data as rd
CAP = 40 if SMOKE else 1200
# honest healthy/control vs disease mapping (class-name based). Anything not listed is dropped.
SPEC = {
 "covid19_salvia": dict(h=["CTRL"], d=["COV+"], note="COV- (symptomatic, non-COVID) dropped"),
 "alzheimer": dict(h=["CTRL"], d=["AD"], note="saliva"),
 "parkinson": dict(h=["CTRL"], d=["PD"], note="saliva"),
 "comfile_stroke": dict(h=["Control"], d=["Stroke"], note="SERS serum"),
 "liver_cancer_raman": dict(h=["paracarcinoma"], d=["carcinoma"], note="CAVEAT: control = adjacent non-tumour tissue of cancer patients, not healthy donors"),
}
rng = np.random.RandomState(SEED); Xs, ys, src, grp, rows = [], [], [], [], []
for name, sp in SPEC.items():
    d = rd(name); cn = list(d.class_names); t = np.asarray(d.targets).ravel(); names = np.array([cn[i] for i in t])
    lab = np.full(len(t), -1); lab[np.isin(names, sp["h"])] = 0; lab[np.isin(names, sp["d"])] = 1
    keep = np.where(lab >= 0)[0]; S = np.asarray(d.spectra, dtype=np.float64); wn = np.asarray(d.raman_shifts, dtype=float)
    g = np.asarray(d.group_ids).astype(str) if d.group_ids is not None else np.arange(len(t)).astype(str)
    ok = keep[np.isfinite(S[keep]).all(1)]
    if len(ok) > CAP: ok = np.sort(rng.choice(ok, CAP, replace=False))
    assert wn.min() <= GRID[0] and wn.max() >= GRID[-1], name
    X = preprocess(to_grid(wn, S[ok]))
    Xs.append(X); ys.append(lab[ok]); src += [name] * len(ok); grp += [f"{name}:{x}" for x in g[ok]]
    m = dict(d.info.metadata)
    rows.append(dict(name=name, link=m.get("source", ""), paper=m.get("paper", ""), doi=m.get("doi", ""),
        licence="not stated in raman-data metadata; check source link", n_total=len(t), n_used=len(ok),
        n_healthy=int((lab[ok] == 0).sum()), n_disease=int((lab[ok] == 1).sum()), n_patients_used=len(set(g[ok])),
        classes_mapped=f"healthy={sp['h']} disease={sp['d']}", wavenumber_range=f"{wn.min():.1f}-{wn.max():.1f}", note=sp["note"]))
    log(f"{name}: used {len(ok)}/{len(t)} {collections.Counter(lab[ok])}")
np.savez_compressed(f"{CK}/public.npz", X=np.vstack(Xs), y=np.concatenate(ys), source=np.array(src), group=np.array(grp))
pd.DataFrame(rows).to_csv(f"{RES}/data_sources.csv", index=False)
excl = [("covid19_serum","not downloadable via raman-data (file missing)"),("serum_alzheimer_disease / serum_prostate_cancer / diabetes_skin_*","axis is channel index, not cm-1; cannot be mapped to a wavenumber grid"),
        ("head_neck_cancer","covers only 789-910 cm-1; negligible overlap with the common grid"),("Anaconda dataset search","no access to this catalogue from the session")]
pd.DataFrame(excl, columns=["excluded", "reason"]).to_csv(f"{RES}/metrics/excluded_datasets.csv", index=False)
reduced(f"Only {len(SPEC)} valid public datasets found (target 6); 3 are from one lab/paper. Common grid {GRID[0]}-{GRID[-1]} cm-1, 512 pts. Cap {CAP} spectra/dataset.")
mark_done("s1")
