import os, json, pandas as pd
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib import colors
from reportlab.lib.units import cm
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Image, Table, TableStyle, PageBreak, KeepTogether
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
import matplotlib
fd = os.path.join(os.path.dirname(matplotlib.__file__), "mpl-data/fonts/ttf/")
pdfmetrics.registerFont(TTFont("DV", fd + "DejaVuSans.ttf")); pdfmetrics.registerFont(TTFont("DVB", fd + "DejaVuSans-Bold.ttf"))
pdfmetrics.registerFontFamily("DV", normal="DV", bold="DVB")
R = os.path.expanduser("~/Downloads/raman_run/results/"); M = R + "metrics/"; FG = R + "figures/"
ss = getSampleStyleSheet()
B = ParagraphStyle("B", parent=ss["Normal"], fontName="DV", fontSize=9.2, leading=13, spaceAfter=5)
H1 = ParagraphStyle("H1", parent=B, fontName="DVB", fontSize=14, leading=18, spaceBefore=12, spaceAfter=6, textColor=colors.HexColor("#1F3A5F"), keepWithNext=1)
H2 = ParagraphStyle("H2", parent=B, fontName="DVB", fontSize=10.5, leading=14, spaceBefore=6, spaceAfter=3, keepWithNext=1)
T = ParagraphStyle("T", parent=B, fontName="DVB", fontSize=22, leading=27, textColor=colors.HexColor("#1F3A5F"))
CELL = ParagraphStyle("C", parent=B, fontSize=7.6, leading=9.6, spaceAfter=0)
CAP = ParagraphStyle("CAP", parent=B, fontSize=8, leading=10, textColor=colors.HexColor("#555"), alignment=1)
BUL = ParagraphStyle("BUL", parent=B, leftIndent=12, bulletIndent=2)
def P(t, s=B): return Paragraph(t, s)
def bl(items): return [Paragraph(i, BUL, bulletText="•") for i in items]
def fig(path, w, cap):
    from PIL import Image as I
    iw, ih = I.open(path).size; return KeepTogether([Image(path, w, w * ih / iw), P(cap, CAP), Spacer(1, 6)])
def tbl(df, widths=None, fmt=3):
    rows = [[Paragraph(f"<b>{c}</b>", CELL) for c in df.columns]]
    for r in df.itertuples(index=False):
        rows.append([Paragraph(f"{v:.{fmt}f}" if isinstance(v, float) else str(v), CELL) for v in r])
    t = Table(rows, colWidths=widths, repeatRows=1)
    t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#DCE6F2")), ("GRID", (0, 0), (-1, -1), .4, colors.HexColor("#999")), ("VALIGN", (0, 0), (-1, -1), "TOP"), ("TOPPADDING", (0, 0), (-1, -1), 2), ("BOTTOMPADDING", (0, 0), (-1, -1), 2)]))
    return [t, Spacer(1, 8)]
CM = "cm<super>-1</super>"
S = []
S += [P("Raman Spectroscopy: Healthy vs Disease Classification", T), P("End-to-end implementation report: transfer learning on CWT scalograms, data balancing, nested cross-validation, statistics and explainability", B),
      P("Seed 42 · 1× NVIDIA A100 80 GB · PyTorch 2.15 / CUDA 13.2 · disease name: not provided · code and weights: github.com/askarikzm/Assigemnent_deepLearning", CAP), Spacer(1, 6)]
S += [P("1. Summary", H1)] + bl([
 "<b>Task.</b> Binary classification (healthy vs disease) of Raman spectra: 27 healthy and 62 disease spectra supplied by the user.",
 "<b>Approach.</b> Five ImageNet-pretrained image models (VGG16, AlexNet, ResNet50, ViT-B/16, Swin-T) were first trained on a merged public Raman dataset, then fine-tuned on the user's data after SG → arPLS → SNV preprocessing, a train/test split made <i>before</i> balancing, and balancing (SMOTE, SVM-SMOTE, conditional GAN) on training data only.",
 "<b>Best pipeline (selected by 5-fold CV on training data, not by test accuracy):</b> Swin-T + SVM-SMOTE, with the classification head tuned by Random Search in nested CV.",
 "<b>Final test result (evaluated once, 18 real spectra):</b> accuracy 83.3 %, ROC-AUC 0.83, sensitivity 0.85, specificity 0.80. Always predicting 'disease' would give 72 %, so the gain over the baseline is modest.",
 "<b>Statistics:</b> differences between the five models are <b>not</b> statistically significant (RM-ANOVA p = 0.40; Friedman p = 0.54).",
 "<b>Main limitations:</b> tiny test set, no patient IDs (replicate leakage cannot be excluded), only 5 valid public datasets (6 requested)."])
S += [fig("architecture.png", 17 * cm, "Figure 1. Architecture of the selected pipeline.")]
S += [P("2. Compute and workflow", H1), P("All work ran on a RunPod A100 80 GB (117 GB RAM). Setup, the smoke test and downloads were done first; the full pipeline (10 scripts, <font name='DVB'>run_all.sh</font>) then ran in about 11 minutes of GPU time. Every step writes a checkpoint so a restart resumes rather than repeats. Mixed precision (bf16), batch size 64 and early stopping were used. Steps 6–8 ran partly in parallel. A smoke test (1 epoch, tiny subset) caught three bugs before the real run: a wrong exit code when resuming a finished step, a GAN edge case on already-balanced data, and a changed ANOVA column name.")]
S += [P("3. Own data inspection", H1)] + bl([
 "Two Excel files, each spectrum stored as a (wavenumber, intensity) column pair: 62 disease and 27 healthy spectra, 935 points, 151.9–1999.2 " + CM + ", step ≈ 1.56 " + CM + ". No missing values, no headers, <b>no patient/sample IDs</b>.",
 "Class ratio 2.3 : 1, so balancing is needed. Split: train 71 (22 healthy / 49 disease), test 18 (5 healthy / 13 disease), stratified, seed 42, made before any balancing. The test set contains only real spectra.",
 "Because IDs are missing, each spectrum is treated as independent. If several spectra come from one person, train/test leakage is possible and cannot be checked from the files."])
S += [P("4. Public datasets (Part 1)", H1), P("Datasets were taken from the <font name='DVB'>raman-data</font> package and kept only if a healthy/control vs disease mapping is honest and the axis is a real wavenumber axis. They were interpolated to a common grid (500–1598 " + CM + ", 512 points) and preprocessed identically; a <i>source</i> column was kept. Subsampled to at most 1200 spectra per dataset.")]
ds = pd.read_csv(R + "data_sources.csv")[["name", "n_total", "n_used", "n_healthy", "n_disease", "wavenumber_range", "note"]]
ds.columns = ["Dataset", "Total", "Used", "Healthy", "Disease", "Range", "Mapping / caveat"]
S += tbl(ds, [3.3 * cm, 1.2 * cm, 1.2 * cm, 1.4 * cm, 1.4 * cm, 2.3 * cm, 6.2 * cm])
S += bl(["Sources: saliva COVID-19 / Alzheimer / Parkinson (Bertazioli et al. 2024, doi 10.1016/j.compbiomed.2024.108028); stroke serum SERS (ComFilE, Xue et al. 2025, doi 10.1038/s42256-025-01027-5); liver tissue (Huang et al. 2023, doi 10.1038/s41467-022-35696-2). Licences are not stated in the package metadata and must be checked at each source.",
 "<b>Only 5 valid datasets</b> were found (6 requested). Three come from the same lab and paper. The liver 'control' is adjacent non-tumour tissue of cancer patients, not healthy donors. Excluded: serum Alzheimer / prostate / diabetes-skin (index axes, not " + CM + "), head &amp; neck cancer (only 789–910 " + CM + "), COVID serum (file unavailable). Anaconda's dataset search was not accessible."])
S += [P("5. Preprocessing (same for all data, fixed order)", H1)] + bl(["1) Savitzky–Golay smoothing (window 11, order 3); 2) arPLS baseline correction (pybaselines, λ = 1e5); 3) SNV normalisation. Spectra were first interpolated to the 512-point grid."])
S += [fig(FG + "raw_vs_processed.png", 15 * cm, "Figure 2. Raw vs processed spectra per class (own data).")]
S += [P("6. Spectrum to image and models", H1)] + bl([
 "Each 1D spectrum becomes a 224×224×3 image: Morlet continuous wavelet transform (64 scales, computed on the GPU), log-magnitude, per-image min–max, viridis colour map. The <b>same</b> method is used for every model.",
 "Models (torchvision, ImageNet weights): VGG16, AlexNet, ResNet50, ViT-B/16, Swin-T. The last layer is replaced by 2 outputs. Training is two-stage: head only (lr 1e-3), then the last block unfrozen at a lower learning rate (1e-4, or 5e-5 for the transformers). AdamW, batch 64, bf16, early stopping on a validation set."])
S += [P("7. Part 1: public pretraining results", H1), P("80/20 split grouped by patient/sample (no patient appears in both sets): 4165 train, 596 validation, 1190 test spectra.")]
p1 = pd.read_csv(M + "part1_public_ranking.csv")[["rank", "model", "accuracy", "precision", "recall", "f1", "specificity", "roc_auc"]]
p1.columns = ["Rank", "Model", "Accuracy", "Precision", "Recall", "F1", "Specificity", "ROC-AUC"]
S += tbl(p1) + [fig(FG + "part1_confusion_roc.png", 17 * cm, "Figure 3. Confusion matrices and ROC curves on the public test set.")]
S += [P("8. Part 2: balancing", H1)] + bl([
 "Balancing is applied to training data only; the validation and test data stay real. Inside cross-validation, SMOTE / SVM-SMOTE / GAN are refit on each training fold.",
 "Training part: 60 spectra (19 healthy, 41 disease) → each method brings healthy to 41, i.e. <b>22 synthetic healthy spectra</b> (82 in total). SMOTE and SVM-SMOTE: imbalanced-learn, k = 5. A fourth condition is the unbalanced baseline.",
 "GAN: 1D conditional DCGAN (generator: embedding + transposed convolutions; discriminator: label channel + strided convolutions). Stability rule: if the discriminator loss collapses or the generator diverges, the code switches to WGAN-GP. The DCGAN was stable, so WGAN-GP was not used. Mean absolute difference between real and synthetic mean spectrum: 0.044 (SNV units). Only 19 real healthy spectra were available to train the GAN."])
S += [fig(FG + "gan_quality.png", 17 * cm, "Figure 4. GAN quality: real vs synthetic mean spectrum, PCA overlap, training losses.")]
S += [P("9. Part 2: five models × four balancing conditions", H1), P("All 20 runs use the same 18 real test spectra. Test accuracy (top) and ROC-AUC (bottom):")]
d = pd.read_csv(M + "part2_test_results_all_runs.csv")
for v, nm in [("accuracy", "Accuracy"), ("roc_auc", "ROC-AUC")]:
    t = d.pivot(index="model", columns="balance", values=v)[["unbalanced", "smote", "svmsmote", "gan"]].reset_index(); t.columns = [nm + " – model", "Unbalanced", "SMOTE", "SVM-SMOTE", "GAN"]
    S += tbl(t)
S += bl(["With 18 test spectra one prediction changes accuracy by 5.6 percentage points, so these differences are mostly noise."])
S += [P("10. Model and balancing selection by cross-validation", H1), P("The best combination was chosen from 5-fold stratified CV on the 71 training spectra (same folds for every model; balancing refit per fold), using mean balanced accuracy, not test accuracy. Top rows:")]
cv = pd.read_csv(M + "cv_summary.csv")[["model", "balance", "balanced_acc_mean", "balanced_acc_std", "roc_auc_mean"]].head(6); cv.columns = ["Model", "Balancing", "Bal. acc (mean)", "Bal. acc (std)", "ROC-AUC (mean)"]
S += tbl(cv) + bl(["<b>Selected: Swin-T + SVM-SMOTE</b> (balanced accuracy 0.67 ± 0.17). ResNet50 scored a balanced accuracy of exactly 0.50 in <b>every</b> CV fold under all four balancing conditions, i.e. it predicted a single class. The short CV training schedule (3 head + 5 fine-tune epochs) is a likely cause, but this was not investigated, so ResNet50's CV numbers should not be read as its real ability."])
S += [P("11. Hyperparameter tuning: nested cross-validation", H1), P("Outer 5 folds, inner 3 folds. Features of the frozen public-pretrained Swin-T were cached and only the classification head was tuned, for speed. Search space: learning rate, weight decay, dropout, batch size (16/32/64). Methods: Grid Search (24 combinations), Random Search (12 draws) and Optuna TPE (12 trials). Balancing was refit inside every inner fold.")]
nc = pd.read_csv(M + "nested_cv_method_comparison.csv"); nc.columns = ["Method", "Outer score (mean)", "Outer (std)", "Inner score (mean)", "Runtime s (mean)"]
S += tbl(nc) + bl(["Random Search had the best outer score and was among the fastest, so it was used for the final fit on the whole training set. Because the three scores overlap within their spread, this is not a strong win.",
 "<b>Final model, evaluated once on the 18 held-out spectra:</b> frozen public-pretrained Swin-T features + tuned head (SVM-SMOTE-balanced training data): accuracy 0.833, balanced accuracy 0.823, precision 0.917, recall 0.846, F1 0.880, specificity 0.800, ROC-AUC 0.831 (confusion matrix: TN 4, FP 1, FN 2, TP 11)."])
S += [P("12. Statistical comparison of the five models", H1), P("Balanced accuracy per fold was collected for all five models on the <b>same</b> 5 folds (balancing = SVM-SMOTE). Tests: repeated-measures ANOVA with Holm-corrected paired post-hoc t-tests, and, because 5 folds may violate ANOVA assumptions, the Friedman test with Nemenyi post-hoc.")]
sr = pd.read_csv(M + "stats_ranking.csv"); sr.columns = ["Model", "Mean bal. acc", "Std", "Mean rank"]
S += tbl(sr) + bl(["RM-ANOVA p = 0.398; Friedman χ² = 3.13, p = 0.536. <b>No significant difference between models</b>; the ranking is descriptive only and the tests have low power with 5 folds. Post-hoc tables: stats_posthoc_paired_t_holm.csv and stats_nemenyi.csv."])
S += [P("13. PCA (visualisation only)", H1), P("PCA was applied to each model's extracted features (2D and 3D plots, explained variance in <font name='DVB'>pca_explained_variance.csv</font>). PCA components were never used as model input or for SHAP.")]
S += [fig(FG + "pca_swin_t.png", 14 * cm, "Figure 5. PCA of Swin-T features (train = circles, test = triangles).")]
S += [P("14. Explainable AI (SHAP)", H1), P("SHAP explains the <b>original spectrum</b>: 55 bands of 20 " + CM + " (500–1598) are the features. The wrapped model is spectrum → CWT image → Swin-T → disease probability. A permutation explainer with a one-spectrum background (mean of 10 training spectra) was run on all 18 test spectra; additivity error ≤ 0.003.")]
sh = pd.read_csv(M + "shap_top10_bands.csv")[["rank", "band_cm1", "mean_abs_shap", "mean_shap_signed"]]; sh.columns = ["Rank", "Band", "Mean |SHAP|", "Mean SHAP (signed)"]
S += tbl(sh, fmt=4) + bl(["Biochemical assignments were deliberately not added: no verified citation was available, and none are invented."])
S += [fig(FG + "shap_beeswarm.png", 12 * cm, "Figure 6. SHAP beeswarm over the 55 bands (violin and waterfall plots are in the repository)."), P("15. Leakage checks", H1)]
S += bl(["No train/test index overlap; public split grouped by patient with no shared group (asserted in code).",
 "Maximum test→train spectral correlation r = 0.9975, no near-duplicates (r &gt; 0.999). Median test→train 0.982 vs train→train 0.983 (similar, so no unusual closeness).",
 "Balancing and GAN fitted on training folds only. Label-permutation control (logistic regression, 5 shuffles): CV accuracy 0.617, below the majority rate 0.690, as expected for no leakage.",
 "No run exceeded 98 % accuracy, so the above-98 % trigger was not needed. <b>Not checkable:</b> replicate spectra from one person split across train and test (no IDs)."])
S += [P("16. Deviations from the brief and limitations", H1)] + bl([
 "5 public datasets instead of 6; three from one lab; liver control is adjacent tissue; Anaconda dataset search not accessible; licences not stated in the package metadata.",
 "Own spectra were cropped to the common 500–1598 " + CM + " grid (152–500 and 1598–2000 discarded).",
 "The final tuned model uses a frozen backbone, unlike the fine-tuned runs in section 9, so the two are not strictly comparable.",
 "Tuning used batch sizes 16–64 for the head only (tiny data); the image models used batch 64.",
 "The test set (18 spectra, 5 healthy) gives very wide uncertainty: 15/18 correct has an exact (Clopper–Pearson) 95 % interval of about 59–96 %.",
 "Time budget respected: all steps finished well inside 105 min, so no epochs or trials were reduced; the only reduction was the public-data cap of 1200 spectra per dataset."])
S += [P("17. Files", H1), P("GitHub: github.com/askarikzm/Assigemnent_deepLearning. Code (<font name='DVB'>common.py, s1…s9, balance.py, leak_check.py, run_all.sh, setup.sh</font>), Swin-T weights (fp16, split into parts), REPORT.md, metrics CSVs and 300 dpi figures. Raw patient spectra are not in the repository.")]
def foot(c, d):
    c.saveState(); c.setFont("DV", 7.5); c.setFillColor(colors.HexColor("#777")); c.drawString(2 * cm, 1.2 * cm, "Raman healthy vs disease – implementation report"); c.drawRightString(A4[0] - 2 * cm, 1.2 * cm, f"Page {d.page}"); c.restoreState()
SimpleDocTemplate("Raman_Implementation_Report.pdf", pagesize=A4, leftMargin=2 * cm, rightMargin=2 * cm, topMargin=1.8 * cm, bottomMargin=2 * cm, title="Raman healthy vs disease - implementation report", author="").build(S, onFirstPage=foot, onLaterPages=foot)
print("built")
