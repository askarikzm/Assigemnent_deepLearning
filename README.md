# Raman spectroscopy: Healthy vs Disease classification with transfer learning

Binary classification (healthy vs disease) of Raman spectra using ImageNet-pretrained image models on CWT scalograms.

## Method
1. **Public pretraining** – 5 public Raman datasets (saliva COVID-19 / Alzheimer / Parkinson, stroke serum SERS, liver tissue) mapped to healthy/control vs disease, interpolated to a common 500–1598 cm⁻¹ grid (512 pts), preprocessed identically.
2. **Models** – VGG16, AlexNet, ResNet50, ViT-B/16, Swin-T (ImageNet weights). Each 1D spectrum → 224×224×3 Morlet CWT scalogram; new 2-class head; train head, then unfreeze last block at lower LR. Grouped 80/20 split.
3. **Own data** – Savitzky–Golay → arPLS baseline → SNV. Split 80/20 **before** balancing; balance training data only (SMOTE, SVM-SMOTE, conditional 1D DCGAN with WGAN-GP fallback) plus an unbalanced baseline.
4. **Selection** – model + balancing chosen by 5-fold CV on training data (not test accuracy).
5. **Tuning** – nested CV (5 outer / 3 inner) comparing Grid, Random and Optuna-TPE on cached frozen features.
6. **Statistics** – repeated-measures ANOVA + Holm post-hoc; Friedman + Nemenyi.
7. **Interpretation** – PCA of features (visualisation only); SHAP permutation explainer on 20 cm⁻¹ spectral bands of the original spectrum.

Seed 42. Mixed precision (bf16). Every step checkpoints and resumes.

## Run
```bash
bash setup.sh                 # venv, packages, ImageNet weights, public datasets
# put Healthy_Dataset.xlsx and Disease_Dataset.xlsx in $RAMAN_ROOT/data (default /workspace/raman/data)
bash run_all.sh               # full pipeline  (SMOKE=1 for a tiny test)
```
Outputs go to `results/` (metrics CSVs, 300 dpi figures, logs, `REPORT.md`) and are zipped as `raman_results.zip`.

## Documents
- [`docs/Raman_Implementation_Report.pdf`](docs/Raman_Implementation_Report.pdf): full start-to-end implementation report (7 pages)
- [`docs/Raman_Best_Pipeline_2page.docx`](docs/Raman_Best_Pipeline_2page.docx): 2-page summary with architecture diagram, techniques and statistical methods
- [`docs/Raman_End_to_End.ipynb`](docs/Raman_End_to_End.ipynb): one presentable notebook explaining every step with all graphs (outputs included)
- `docs/architecture.png`: architecture diagram

## Limitations
- Only 5 valid public datasets were available (3 from one lab/paper); the liver "control" is adjacent non-tumour tissue.
- Own dataset is small with no patient IDs, so replicate-spectra leakage cannot be excluded; test metrics have wide uncertainty.
- Public datasets' licences are not stated in the `raman-data` metadata; check each source before reuse.
- Raw patient spectra are not included in this repository.
