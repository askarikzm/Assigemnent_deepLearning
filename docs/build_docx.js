const fs = require("fs");
const { Document, Packer, Paragraph, TextRun, ImageRun, Table, TableRow, TableCell, WidthType, ShadingType, BorderStyle, AlignmentType, LevelFormat, HeadingLevel } = require("docx");
const W = 9602; // content width (A4, 0.8in margins)
const F = "Arial";
const t = (s, o = {}) => new TextRun({ text: s, font: F, size: 19, ...o });
const sup = "cm⁻¹";
const p = (runs, o = {}) => new Paragraph({ spacing: { after: 70, line: 245 }, ...o, children: Array.isArray(runs) ? runs : [t(runs)] });
const h = (s) => new Paragraph({ heading: HeadingLevel.HEADING_1, children: [new TextRun({ text: s, font: F })] });
const b = (runs) => new Paragraph({ numbering: { reference: "b", level: 0 }, spacing: { after: 40, line: 240 }, children: Array.isArray(runs) ? runs : [t(runs)] });
const bd = { style: BorderStyle.SINGLE, size: 4, color: "999999" };
const borders = { top: bd, bottom: bd, left: bd, right: bd };
const cell = (txt, w, o = {}) => new TableCell({ width: { size: w, type: WidthType.DXA }, borders, margins: { top: 40, bottom: 40, left: 90, right: 90 },
  shading: o.head ? { fill: "DCE6F2", type: ShadingType.CLEAR, color: "auto" } : undefined,
  children: [new Paragraph({ spacing: { after: 0, line: 232 }, children: [new TextRun({ text: txt, font: F, size: 17.5, bold: !!(o.head || o.bold) })] })] });
const table = (cols, rows) => new Table({ width: { size: W, type: WidthType.DXA }, columnWidths: cols,
  rows: [new TableRow({ tableHeader: true, children: rows[0].map((x, i) => cell(x, cols[i], { head: true })) }),
         ...rows.slice(1).map(r => new TableRow({ cantSplit: true, children: r.map((x, i) => cell(x, cols[i], { bold: i === 0 })) }))] });
const img = fs.readFileSync("architecture.png");
const IW = 640, IH = Math.round(640 * 1830 / 3270);
const tech = [
  ["Stage", "Technique used"],
  ["Data", "Own: 62 disease + 27 healthy spectra (935 points, 152–1999 " + sup + "). Public: 5 Raman datasets (saliva COVID-19/Alzheimer/Parkinson, stroke serum SERS, liver tissue)"],
  ["Preprocessing", "Savitzky–Golay smoothing → arPLS baseline → SNV; common grid 500–1598 " + sup + ", 512 points"],
  ["Representation", "Morlet continuous wavelet transform (CWT) scalogram, 224×224×3, same for all models"],
  ["Models (transfer learning)", "VGG16, AlexNet, ResNet50, ViT-B/16, Swin-T with ImageNet weights; new 2-class head; train head, then unfreeze last block at lower LR; AdamW, bf16, batch 64, early stopping"],
  ["Splitting", "Stratified 80/20 split made before balancing (public data: grouped by patient); test set is real spectra only"],
  ["Balancing (train only)", "SMOTE, SVM-SMOTE, conditional 1D DCGAN (WGAN-GP fallback, not needed), plus an unbalanced baseline; refit inside each CV fold"],
  ["Selection", "5-fold CV on training data, same folds for all models; chosen: Swin-T + SVM-SMOTE (not chosen from test accuracy)"],
  ["Tuning", "Nested CV (5 outer / 3 inner) on cached frozen features: Grid, Random Search, Optuna TPE over learning rate, weight decay, dropout, batch size"],
  ["Explainability", "PCA of model features (visualisation only); SHAP permutation explainer on 55 bands of 20 " + sup + " of the original spectrum"],
];
const res = [
  ["Stage", "Result"],
  ["Public pretraining (grouped test, 1190 spectra)", "ResNet50 best: accuracy 80.5%, AUC 0.860; Swin-T 75.5%, AUC 0.840"],
  ["CV selection on own training data", "Swin-T + SVM-SMOTE: balanced accuracy 0.67 ± 0.17"],
  ["Nested-CV outer score by search method", "Random 0.84, Grid 0.80, Optuna 0.79 (overlapping spread)"],
  ["Final test, evaluated once (18 spectra)", "Accuracy 83.3%, ROC-AUC 0.83, sensitivity 0.85, specificity 0.80; majority baseline 72%"],
];
const doc = new Document({
  styles: { default: { document: { run: { font: F, size: 19 } } },
    paragraphStyles: [{ id: "Heading1", name: "Heading 1", basedOn: "Normal", next: "Normal", quickFormat: true,
      run: { font: F, size: 23, bold: true, color: "1F3A5F" }, paragraph: { spacing: { before: 140, after: 70 }, keepNext: true, outlineLevel: 0 } }] },
  numbering: { config: [{ reference: "b", levels: [{ level: 0, format: LevelFormat.BULLET, text: "•", alignment: AlignmentType.LEFT, style: { paragraph: { indent: { left: 360, hanging: 220 } } } }] }] },
  sections: [{ properties: { page: { size: { width: 11906, height: 16838 }, margin: { top: 1000, bottom: 900, left: 1152, right: 1152 } } },
    children: [
      new Paragraph({ spacing: { after: 40 }, children: [new TextRun({ text: "Raman Spectroscopy: Healthy vs Disease Classification", font: F, size: 32, bold: true, color: "1F3A5F" })] }),
      p([t("Best pipeline, techniques and statistical methods. Seed 42, 1×A100. Disease name not provided. Code and weights: github.com/askarikzm/Assigemnent_deepLearning", { color: "555555", size: 17 })]),
      p("The best-performing pipeline, chosen by cross-validation on training data only, converts each preprocessed Raman spectrum to a CWT scalogram image and classifies it with an ImageNet-pretrained Swin-T that was first trained on public Raman data, then adapted to our data."),
      new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 20 }, children: [new ImageRun({ type: "png", data: img, transformation: { width: IW, height: IH }, altText: { title: "Architecture", description: "Pipeline architecture diagram", name: "arch" } })] }),
      new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 80 }, children: [t("Figure 1. Architecture of the best pipeline (Swin-T + SVM-SMOTE).", { size: 16, color: "555555" })] }),
      h("Techniques used"),
      table([2000, 7602], tech),
      h("Statistical methods"),
      b([t("Metrics: ", { bold: true }), t("accuracy, balanced accuracy, precision, recall, F1, specificity, ROC-AUC and confusion matrix; the same real test spectra for every run.")]),
      b([t("Model comparison: ", { bold: true }), t("balanced accuracy on the same 5 CV folds for all five models. Repeated-measures ANOVA with Holm-corrected paired post-hoc t-tests (p = 0.398), plus Friedman test with Nemenyi post-hoc (p = 0.536) because 5 folds may violate ANOVA assumptions. Result: no significant difference between models.")]),
      b([t("Tuning comparison: ", { bold: true }), t("nested CV outer scores give an unbiased estimate for Grid, Random and Optuna TPE search; scores and runtime compared.")]),
      b([t("Uncertainty: ", { bold: true }), t("the final test result, 15 of 18 correct, has an exact (Clopper–Pearson) 95% interval of about 59–96%.")]),
      b([t("Leakage controls: ", { bold: true }), t("balancing fitted on training folds only, grouped public split, test–train correlation check (no near-duplicates), and a label-permutation control (CV accuracy 0.617, below the 0.690 majority rate).")]),
      h("Key results"),
      table([3500, 6102], res),
      h("Limitations"),
      p("The test set is only 18 spectra (5 healthy) and the files have no patient IDs, so replicate leakage cannot be excluded. Only 5 valid public datasets were available (6 requested), three from one lab, and the liver control is adjacent non-tumour tissue. Model differences are not statistically significant, so Swin-T is the selected pipeline, not a proven best. The final model uses a frozen backbone with a tuned head."),
    ] }],
});
Packer.toBuffer(doc).then(buf => { fs.writeFileSync("Raman_Best_Pipeline_2page.docx", buf); console.log("docx built"); });
