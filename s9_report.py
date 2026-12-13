"""Collect everything into results/, write REPORT.md, zip, verify zip."""
import shutil, zipfile, pandas as pd
from common import *
def T(f, n=None):
    p = f"{RES}/metrics/{f}"
    return pd.read_csv(p).round(4).to_markdown(index=False) if os.path.exists(p) else "(missing)"
def R(f): p = f"{RES}/metrics/{f}"; return open(p).read() if os.path.exists(p) else "(missing)"
best = json.load(open(f"{CK}/best.json"))
for f in os.listdir(os.path.dirname(os.path.abspath(__file__))):
    if f.endswith((".py", ".sh", ".txt")) and f != "requirements.txt": shutil.copy(os.path.join(os.path.dirname(os.path.abspath(__file__)), f), f"{RES}/code/{f}")
here = os.path.dirname(os.path.abspath(__file__)); shutil.copy(f"{here}/requirements.txt", f"{RES}/requirements.txt"); shutil.copy(f"{here}/run_all.sh", f"{RES}/run_all.sh")
shutil.copy(f"{CK}/s4_{best['balance']}_{best['model']}.pt", f"{RES}/models/best_{best['model']}_{best['balance']}.pt")
shutil.copy(f"{CK}/pretrain_{best['model']}.pt", f"{RES}/models/public_pretrained_{best['model']}.pt")
red = R("../logs/reductions.txt") if os.path.exists(f"{RES}/logs/reductions.txt") else "none"
shap_info = json.load(open(f"{RES}/metrics/shap_info.json")) if os.path.exists(f"{RES}/metrics/shap_info.json") else {}
md = f"""# Raman spectroscopy: Healthy vs Disease (transfer learning)
Disease name: not provided by the user. Seed 42. Generated {time.strftime('%Y-%m-%d %H:%M')} on 1x A100; total pipeline time {(time.time()-T0)/60:.0f} min (this process only).

## Data
{R('data_inspection.txt')}

## Part 1 - public data pretraining
Sources (data_sources.csv):
{T('../data_sources.csv') if False else pd.read_csv(f"{RES}/data_sources.csv").drop(columns=['paper','doi']).to_markdown(index=False)}

Excluded candidates:
{T('excluded_datasets.csv')}

Ranking on the grouped 20% public test set (CWT scalogram 224x224, ImageNet weights, head then last block):
{T('part1_public_ranking.csv')}

## Part 2 - own data, all 20 runs on the same real 20% test set
{T('part2_test_results_all_runs.csv')}

## Selection by cross-validation on training data only (not test accuracy)
{T('cv_summary.csv')}
**Selected: {best['model']} + {best['balance']}**

## Nested CV tuning (outer 5 / inner 3, frozen backbone, tuned head)
{T('nested_cv_method_comparison.csv')}

Final tuned model, evaluated once on the held-out test set:
{T('final_test_metrics_tuned.csv')}

## Statistics (5 folds, same folds for all models, balance = {best['balance']})
{T('stats_ranking.csv')}

{R('stats_summary.txt')}

## PCA (visualisation only)
See figures/pca_*.png and metrics/pca_explained_variance.csv.

## SHAP (original spectrum, 20 cm-1 bands, permutation explainer, best model)
Top bands:
{T('shap_top10_bands.csv')}
Info: {shap_info}. Biochemical assignments were deliberately NOT added without a verified citation.

## Leakage checks
{R('leakage_checks.txt')}

## Reductions / deviations from the brief
{red}

## Limitations
- Only {len(pd.read_csv(f"{RES}/data_sources.csv"))} valid public datasets were available (brief asked for 6); three come from the same lab/paper; the Anaconda dataset search was not accessible.
- Public "healthy" labels are heterogeneous (saliva, serum SERS, adjacent liver tissue); pretraining teaches generic Raman features, not a specific disease.
- Own data: very few spectra, no patient IDs, so the test set is tiny and replicate leakage cannot be excluded. Test metrics have wide confidence intervals; differences between models are often not significant.
- Model/balancing selection used 5-fold CV on {len(np.load(f'{CK}/mydata.npz')['train'])} training spectra; the final tuned model uses a frozen backbone (differs from the fine-tuned runs in the all-runs table).
- Spectra were restricted to the common 500-1598 cm-1 grid, discarding 152-500 and 1598-2000 cm-1 of the own data.
- SHAP uses a mean-spectrum baseline and band-wise masking; attributions describe the model, not biology.
"""
open(f"{RES}/REPORT.md", "w").write(md)
z = f"{ROOT}/raman_results{SUF}.zip"
if os.path.exists(z): os.remove(z)
with zipfile.ZipFile(z, "w", zipfile.ZIP_DEFLATED) as zf:
    for d, _, fs in os.walk(RES):
        for f in fs: zf.write(os.path.join(d, f), os.path.join("results", os.path.relpath(os.path.join(d, f), RES)))
with zipfile.ZipFile(z) as zf: assert zf.testzip() is None; log(f"ZIP OK: {z} {os.path.getsize(z)/1e6:.0f} MB, {len(zf.namelist())} files")
mark_done("s9")
