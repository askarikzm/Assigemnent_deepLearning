# Raman spectroscopy: Healthy vs Disease (transfer learning)
Disease name: not provided by the user. Seed 42. Generated 2026-12-13 16:57 on 1x A100; total pipeline time 0 min (this process only).

## Data
Healthy spectra: 27  Disease spectra: 62  points/spectrum: 935  range 151.9-1999.2 cm-1  NaN: 0
No patient/sample IDs in the files -> every spectrum is treated as independent (possible replicate leakage, see limitations)
Imbalance ratio 2.30 -> balancing needed: True
Split: train 71 (h 22/d 49) test 18 (h 5/d 13); test is real spectra only

## Part 1 - public data pretraining
Sources (data_sources.csv):
| name               | link                                                    | licence                                              |   n_total |   n_used |   n_healthy |   n_disease |   n_patients_used | classes_mapped                                  | wavenumber_range   | note                                                                                |
|:-------------------|:--------------------------------------------------------|:-----------------------------------------------------|----------:|---------:|------------:|------------:|------------------:|:------------------------------------------------|:-------------------|:------------------------------------------------------------------------------------|
| covid19_salvia     | https://github.com/piazzam/Robust-SVM-Raman             | not stated in raman-data metadata; check source link |      2501 |     1200 |         619 |         581 |                64 | healthy=['CTRL'] disease=['COV+']               | 401.3-1598.2       | COV- (symptomatic, non-COVID) dropped                                               |
| alzheimer          | https://github.com/piazzam/Robust-SVM-Raman             | not stated in raman-data metadata; check source link |      1151 |     1151 |         876 |         275 |                46 | healthy=['CTRL'] disease=['AD']                 | 401.3-1598.2       | saliva                                                                              |
| parkinson          | https://github.com/piazzam/Robust-SVM-Raman             | not stated in raman-data metadata; check source link |      1476 |     1200 |         718 |         482 |                60 | healthy=['CTRL'] disease=['PD']                 | 401.3-1598.2       | saliva                                                                              |
| comfile_stroke     | https://figshare.com/articles/dataset/ComFilE_/28107431 | not stated in raman-data metadata; check source link |      4020 |     1200 |         609 |         591 |                20 | healthy=['Control'] disease=['Stroke']          | 200.2-1999.9       | SERS serum                                                                          |
| liver_cancer_raman | https://github.com/AzyroSH/CNN_liver-cancer_Raman       | not stated in raman-data metadata; check source link |      6000 |     1200 |         605 |         595 |               293 | healthy=['paracarcinoma'] disease=['carcinoma'] | 500.0-2000.0       | CAVEAT: control = adjacent non-tumour tissue of cancer patients, not healthy donors |

Excluded candidates:
| excluded                                                          | reason                                                                 |
|:------------------------------------------------------------------|:-----------------------------------------------------------------------|
| covid19_serum                                                     | not downloadable via raman-data (file missing)                         |
| serum_alzheimer_disease / serum_prostate_cancer / diabetes_skin_* | axis is channel index, not cm-1; cannot be mapped to a wavenumber grid |
| head_neck_cancer                                                  | covers only 789-910 cm-1; negligible overlap with the common grid      |
| Anaconda dataset search                                           | no access to this catalogue from the session                           |

Ranking on the grouped 20% public test set (CWT scalogram 224x224, ImageNet weights, head then last block):
|   rank |   accuracy |   balanced_acc |   precision |   recall |     f1 |   specificity |   roc_auc |   tn |   fp |   fn |   tp | model    |   train_min |
|-------:|-----------:|---------------:|------------:|---------:|-------:|--------------:|----------:|-----:|-----:|-----:|-----:|:---------|------------:|
|      1 |     0.805  |         0.7841 |      0.8602 |   0.6455 | 0.7376 |        0.9226 |    0.8599 |  632 |   53 |  179 |  326 | resnet50 |      0.1944 |
|      2 |     0.7647 |         0.7381 |      0.828  |   0.5624 | 0.6698 |        0.9139 |    0.7968 |  626 |   59 |  221 |  284 | vgg16    |      0.3881 |
|      3 |     0.7597 |         0.7441 |      0.7552 |   0.6416 | 0.6938 |        0.8467 |    0.8233 |  580 |  105 |  181 |  324 | vit_b_16 |      0.4081 |
|      4 |     0.7546 |         0.7369 |      0.7579 |   0.6198 | 0.6819 |        0.854  |    0.8402 |  585 |  100 |  192 |  313 | swin_t   |      0.4492 |
|      5 |     0.7479 |         0.7246 |      0.7763 |   0.5703 | 0.6575 |        0.8788 |    0.824  |  602 |   83 |  217 |  288 | alexnet  |      0.08   |

## Part 2 - own data, all 20 runs on the same real 20% test set
|   accuracy |   balanced_acc |   precision |   recall |     f1 |   specificity |   roc_auc |   tn |   fp |   fn |   tp | model    | balance    |   n_train |   minutes |
|-----------:|---------------:|------------:|---------:|-------:|--------------:|----------:|-----:|-----:|-----:|-----:|:---------|:-----------|----------:|----------:|
|     0.7222 |         0.5    |      0.7222 |   1      | 0.8387 |           0   |    0.6462 |    0 |    5 |    0 |   13 | vgg16    | unbalanced |        60 |    0.0743 |
|     0.7222 |         0.5    |      0.7222 |   1      | 0.8387 |           0   |    0.5385 |    0 |    5 |    0 |   13 | alexnet  | unbalanced |        60 |    0.0115 |
|     0.6667 |         0.4615 |      0.7059 |   0.9231 | 0.8    |           0   |    0.5231 |    0 |    5 |    1 |   12 | resnet50 | unbalanced |        60 |    0.0267 |
|     0.7222 |         0.5    |      0.7222 |   1      | 0.8387 |           0   |    0.4308 |    0 |    5 |    0 |   13 | vit_b_16 | unbalanced |        60 |    0.0448 |
|     0.7222 |         0.5    |      0.7222 |   1      | 0.8387 |           0   |    0.5692 |    0 |    5 |    0 |   13 | swin_t   | unbalanced |        60 |    0.0412 |
|     0.7778 |         0.6    |      0.7647 |   1      | 0.8667 |           0.2 |    0.6462 |    1 |    4 |    0 |   13 | vgg16    | smote      |        82 |    0.0377 |
|     0.7222 |         0.5615 |      0.75   |   0.9231 | 0.8276 |           0.2 |    0.4    |    1 |    4 |    1 |   12 | alexnet  | smote      |        82 |    0.0093 |
|     0.7222 |         0.5    |      0.7222 |   1      | 0.8387 |           0   |    0.4769 |    0 |    5 |    0 |   13 | resnet50 | smote      |        82 |    0.0111 |
|     0.6667 |         0.4615 |      0.7059 |   0.9231 | 0.8    |           0   |    0.4    |    0 |    5 |    1 |   12 | vit_b_16 | smote      |        82 |    0.0322 |
|     0.5556 |         0.5077 |      0.7273 |   0.6154 | 0.6667 |           0.4 |    0.5077 |    2 |    3 |    5 |    8 | swin_t   | smote      |        82 |    0.064  |
|     0.8333 |         0.7    |      0.8125 |   1      | 0.8966 |           0.4 |    0.8    |    2 |    3 |    0 |   13 | vgg16    | svmsmote   |        82 |    0.0427 |
|     0.7222 |         0.5615 |      0.75   |   0.9231 | 0.8276 |           0.2 |    0.4308 |    1 |    4 |    1 |   12 | alexnet  | svmsmote   |        82 |    0.018  |
|     0.7222 |         0.5    |      0.7222 |   1      | 0.8387 |           0   |    0.5231 |    0 |    5 |    0 |   13 | resnet50 | svmsmote   |        82 |    0.0161 |
|     0.6667 |         0.4615 |      0.7059 |   0.9231 | 0.8    |           0   |    0.4308 |    0 |    5 |    1 |   12 | vit_b_16 | svmsmote   |        82 |    0.0372 |
|     0.6111 |         0.6077 |      0.8    |   0.6154 | 0.6957 |           0.6 |    0.5692 |    3 |    2 |    5 |    8 | swin_t   | svmsmote   |        82 |    0.0372 |
|     0.7778 |         0.6    |      0.7647 |   1      | 0.8667 |           0.2 |    0.5846 |    1 |    4 |    0 |   13 | vgg16    | gan        |        82 |    0.0309 |
|     0.6667 |         0.5231 |      0.7333 |   0.8462 | 0.7857 |           0.2 |    0.4    |    1 |    4 |    2 |   11 | alexnet  | gan        |        82 |    0.0108 |
|     0.7222 |         0.5    |      0.7222 |   1      | 0.8387 |           0   |    0.4462 |    0 |    5 |    0 |   13 | resnet50 | gan        |        82 |    0.0323 |
|     0.6111 |         0.4231 |      0.6875 |   0.8462 | 0.7586 |           0   |    0.4615 |    0 |    5 |    2 |   11 | vit_b_16 | gan        |        82 |    0.0318 |
|     0.6111 |         0.5462 |      0.75   |   0.6923 | 0.72   |           0.4 |    0.5846 |    2 |    3 |    4 |    9 | swin_t   | gan        |        82 |    0.0718 |

## Selection by cross-validation on training data only (not test accuracy)
| model    | balance    |   balanced_acc_mean |   balanced_acc_std |   roc_auc_mean |   roc_auc_std |   accuracy_mean |   accuracy_std |   f1_mean |   f1_std |
|:---------|:-----------|--------------------:|-------------------:|---------------:|--------------:|----------------:|---------------:|----------:|---------:|
| swin_t   | svmsmote   |              0.6717 |             0.1672 |         0.7123 |        0.146  |          0.6248 |         0.2185 |    0.6027 |   0.3533 |
| swin_t   | smote      |              0.6344 |             0.1583 |         0.7202 |        0.1941 |          0.5952 |         0.1658 |    0.5985 |   0.2573 |
| swin_t   | gan        |              0.6283 |             0.1509 |         0.6772 |        0.1696 |          0.5676 |         0.1828 |    0.5279 |   0.3221 |
| vgg16    | smote      |              0.6194 |             0.0769 |         0.7166 |        0.203  |          0.5771 |         0.1244 |    0.588  |   0.2315 |
| vgg16    | gan        |              0.6156 |             0.1633 |         0.6397 |        0.2444 |          0.6371 |         0.1452 |    0.7051 |   0.1397 |
| vit_b_16 | smote      |              0.615  |             0.214  |         0.59   |        0.2684 |          0.6933 |         0.1807 |    0.7898 |   0.1241 |
| vit_b_16 | unbalanced |              0.6139 |             0.1679 |         0.5656 |        0.2656 |          0.6219 |         0.1367 |    0.7014 |   0.1209 |
| alexnet  | svmsmote   |              0.5928 |             0.2436 |         0.5924 |        0.2516 |          0.6076 |         0.2227 |    0.6871 |   0.1798 |
| alexnet  | smote      |              0.5878 |             0.2598 |         0.5816 |        0.2572 |          0.621  |         0.2255 |    0.7119 |   0.1703 |
| alexnet  | gan        |              0.5744 |             0.2843 |         0.527  |        0.3066 |          0.5514 |         0.2729 |    0.6006 |   0.2394 |
| vit_b_16 | svmsmote   |              0.56   |             0.2066 |         0.5858 |        0.2626 |          0.6381 |         0.1915 |    0.7435 |   0.1495 |
| alexnet  | unbalanced |              0.5439 |             0.1136 |         0.5596 |        0.2732 |          0.6619 |         0.0928 |    0.7772 |   0.0597 |
| vgg16    | svmsmote   |              0.5433 |             0.0805 |         0.6598 |        0.1954 |          0.381  |         0.1104 |    0.2061 |   0.1814 |
| swin_t   | unbalanced |              0.535  |             0.1245 |         0.6812 |        0.1782 |          0.6905 |         0.0937 |    0.8073 |   0.0579 |
| vgg16    | unbalanced |              0.52   |             0.0447 |         0.6733 |        0.2341 |          0.7048 |         0.0213 |    0.8236 |   0.0148 |
| resnet50 | smote      |              0.5    |             0      |         0.7832 |        0.1516 |          0.3095 |         0.0337 |    0      |   0      |
| resnet50 | svmsmote   |              0.5    |             0      |         0.7659 |        0.1234 |          0.3095 |         0.0337 |    0      |   0      |
| resnet50 | gan        |              0.5    |             0      |         0.7558 |        0.1356 |          0.3095 |         0.0337 |    0      |   0      |
| resnet50 | unbalanced |              0.5    |             0      |         0.6535 |        0.1604 |          0.6905 |         0.0337 |    0.8165 |   0.0238 |
| vit_b_16 | gan        |              0.475  |             0.0791 |         0.5474 |        0.2239 |          0.5924 |         0.0701 |    0.7259 |   0.064  |
**Selected: swin_t + svmsmote**

## Nested CV tuning (outer 5 / inner 3, frozen backbone, tuned head)
| search   |   outer_mean |   outer_std |   inner_mean |   runtime_s_mean |
|:---------|-------------:|------------:|-------------:|-----------------:|
| grid     |       0.8039 |      0.097  |       0.7718 |           9.8994 |
| optuna   |       0.79   |      0.0945 |       0.7682 |           4.2036 |
| random   |       0.84   |      0.1069 |       0.762  |           3.7667 |

Final tuned model, evaluated once on the held-out test set:
|   accuracy |   balanced_acc |   precision |   recall |   f1 |   specificity |   roc_auc |   tn |   fp |   fn |   tp | model   | balance   | search   | params                                                                                              | note                                                                            |
|-----------:|---------------:|------------:|---------:|-----:|--------------:|----------:|-----:|-----:|-----:|-----:|:--------|:----------|:---------|:----------------------------------------------------------------------------------------------------|:--------------------------------------------------------------------------------|
|     0.8333 |         0.8231 |      0.9167 |   0.8462 | 0.88 |           0.8 |    0.8308 |    4 |    1 |    2 |   11 | swin_t  | svmsmote  | random   | {"lr": 0.0005774766426997357, "wd": 2.458603276328005e-05, "dropout": 0.4105398159072941, "bs": 64} | frozen public-pretrained backbone + tuned head; evaluated ONCE on held-out test |

## Statistics (5 folds, same folds for all models, balance = svmsmote)
| model    |   mean_bal_acc |    std |   mean_rank |
|:---------|---------------:|-------:|------------:|
| swin_t   |         0.6717 | 0.1672 |         2   |
| vgg16    |         0.5433 | 0.0805 |         3   |
| alexnet  |         0.5928 | 0.2436 |         3   |
| vit_b_16 |         0.56   | 0.2066 |         3.4 |
| resnet50 |         0.5    | 0      |         3.6 |

Repeated-measures ANOVA p=0.3976
Friedman chi2=3.134 p=0.5357
Differences between models are NOT statistically significant (p>=0.05); the ranking is descriptive only. With 5 folds the tests have low power.

## PCA (visualisation only)
See figures/pca_*.png and metrics/pca_explained_variance.csv.

## SHAP (original spectrum, 20 cm-1 bands, permutation explainer, best model)
Top bands:
|   rank | band_cm1       |   mean_abs_shap |   mean_shap_signed | biochemical_assignment                                                       |
|-------:|:---------------|----------------:|-------------------:|:-----------------------------------------------------------------------------|
|      1 | 1560-1580 cm⁻¹ |          0.0269 |             0.0145 | not assigned: no verified citation (to be added by the user from literature) |
|      2 | 1220-1240 cm⁻¹ |          0.0233 |             0.0086 | not assigned: no verified citation (to be added by the user from literature) |
|      3 | 880-900 cm⁻¹   |          0.0228 |             0.0195 | not assigned: no verified citation (to be added by the user from literature) |
|      4 | 1240-1260 cm⁻¹ |          0.0213 |            -0.0099 | not assigned: no verified citation (to be added by the user from literature) |
|      5 | 1040-1060 cm⁻¹ |          0.0213 |             0.0113 | not assigned: no verified citation (to be added by the user from literature) |
|      6 | 780-800 cm⁻¹   |          0.0205 |             0.0182 | not assigned: no verified citation (to be added by the user from literature) |
|      7 | 540-560 cm⁻¹   |          0.0198 |            -0.0004 | not assigned: no verified citation (to be added by the user from literature) |
|      8 | 680-700 cm⁻¹   |          0.0195 |             0.0089 | not assigned: no verified citation (to be added by the user from literature) |
|      9 | 560-580 cm⁻¹   |          0.0192 |             0.0167 | not assigned: no verified citation (to be added by the user from literature) |
|     10 | 1020-1040 cm⁻¹ |          0.0192 |             0.0173 | not assigned: no verified citation (to be added by the user from literature) |
Info: {'n_explained': 18, 'test_cases': {'correct_healthy': 10, 'correct_disease': 51, 'wrong_prediction': 75}, 'additivity_max_error': 0.0030099451541900635, 'background': 'mean of 10 random train spectra', 'band_width_cm1': 20}. Biochemical assignments were deliberately NOT added without a verified citation.

## Leakage checks
1. train/test index overlap: 0 (must be 0)
2. public data: split was grouped by patient/sample; no group appears in both train and test (asserted in s2_pretrain.py)
3. max Pearson r test->train per spectrum: median 0.9824, max 0.9975; near-duplicates (r>0.999): 0
   max r train->train: median 0.9830
4. balancing (SMOTE/SVM-SMOTE/GAN) fitted only on training data / training folds; test + validation folds contain only real spectra (see s4_train.py, s5_cv.py)
5. label-permutation control (LogReg on spectra, 5 shuffles): mean CV acc 0.617 (majority-class rate 0.690); should be near/below majority rate
6. NO patient IDs for own data: replicate spectra from one person may sit in both train and test -> accuracy may be optimistic; cannot be verified from the files

## Reductions / deviations from the brief
Only 5 valid public datasets found (target 6); 3 are from one lab/paper. Common grid 500.0-1598.0 cm-1, 512 pts. Cap 1200 spectra/dataset.


## Limitations
- Only 5 valid public datasets were available (brief asked for 6); three come from the same lab/paper; the Anaconda dataset search was not accessible.
- Public "healthy" labels are heterogeneous (saliva, serum SERS, adjacent liver tissue); pretraining teaches generic Raman features, not a specific disease.
- Own data: very few spectra, no patient IDs, so the test set is tiny and replicate leakage cannot be excluded. Test metrics have wide confidence intervals; differences between models are often not significant.
- Model/balancing selection used 5-fold CV on 71 training spectra; the final tuned model uses a frozen backbone (differs from the fine-tuned runs in the all-runs table).
- Spectra were restricted to the common 500-1598 cm-1 grid, discarding 152-500 and 1598-2000 cm-1 of the own data.
- SHAP uses a mean-spectrum baseline and band-wise masking; attributions describe the model, not biology.
