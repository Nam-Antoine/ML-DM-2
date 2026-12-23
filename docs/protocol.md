# Experimental protocol (T5.1)

Written before any WP5 experiment is run. Nam copies it into the report (section 5). Every rule below applies to T5.2 to T5.11 and to the pipelines that Minh reuses in T3.9.

## 1. Data

- **Inputs:** image pixels and the class label (the folder name) only (README §2.3, rule 0). No `leaf_id`, no provided split lists, no file names or paths, and no `crop` or `disease` column as an input feature. `crop`, `disease` and healthy/diseased are used only as targets or to evaluate.
- **Feature sets (WP3):** handcrafted leaf-only features `hc_leaf` (families `col_`, `tex_`, `shp_`, `les_`), full-image features `hc_full`, HOG, background-only features (T3.8), raw 64 × 64 pixels, and fixed VGG16 features for the color, grayscale and segmented versions. The leaf-only texture counts only the pixel pairs with both pixels in the leaf mask.
- **Row alignment:** row *i* of every feature file is image *i* of the image index `data/metadata.csv` (rule 5). A feature file whose row count or index does not match is rejected, never truncated. The row number is never a feature.
- **Split:** the image-based 80/20 split of T1.6 (`data/split.csv`), stratified by class, with each near-duplicate group (T1.4: clusters of VGG16 vectors inside a class) on one side. It is the only split used for reported numbers.
- **PV-Sub:** at most 300 train images per class, seed 42 (`data/subset_index.csv`), for the costly kernel SVMs.
- **PlantDoc** is never used for training. T3.9 trains on PlantVillage with the parameters of T5.3, once on the shared classes only and once on the 38 classes (the setting of Mohanty et al.), and tests on the PlantDoc images of the mapped folders. PlantDoc images are scaled to 256 pixels on the shorter side, then cropped to the central square.

## 2. Model selection

- 5-fold cross-validation (DM4) on the train split only: `StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)`, with the near-duplicate groups as groups, so that fewer near-identical images sit on both sides of a fold.
- Leave-one-out is not used: with about 43,000 train images it needs about 43,000 fits per configuration.
- The best configuration is the one with the highest mean cross-validated macro-F1 (`cv_mean`). The test split is never used to choose a model, a feature set or a parameter.

## 3. Pipeline

Normalisation, optional reduction and the classifier form one scikit-learn `Pipeline`, fitted on training folds only, so that nothing leaks across folds:

1. scaler: z-score in T5.3; none, min-max and z-score are compared in T5.4 (DM2);
2. `TruncatedSVD(n_components=100)` for HOG only;
3. the classifier.

The choice of CLAHE (T3.1) follows the same rule: a random forest (300 trees) on PV-Sub, 5 grouped folds, 3 seeds; the variant with the higher mean macro-F1 is used.

## 4. Classifiers and grids (DM4, DM5)

| Model | Grid |
|---|---|
| kNN | k ∈ {1, 3, 5, 11, 21}; distance ∈ {Euclidean, Manhattan, Chebyshev, cosine} (DM2) |
| Perceptron (one-vs-rest for 38 classes) | learning rate ∈ {0.01, 0.1, 1} |
| Linear SVM | C ∈ {0.01, 0.1, 1} |
| Polynomial-kernel SVM | degree ∈ {2, 3}, C ∈ {1, 10}, tuned on PV-Sub |
| Gaussian-kernel SVM | C ∈ {1, 10, 100}, γ ∈ {scale, 0.01}, tuned on PV-Sub |
| Decision tree | criterion ∈ {entropy (information gain), Gini}; max_depth ∈ {5, 10, 20, None} |
| Random forest | number of trees K ∈ {50, 100, 300}; features per split m ∈ {√d, 0.3·d} |
| Bagging of decision trees | 100 bootstrap trees using all features at each split |
| Voting ensemble | majority vote of the best kNN, Gaussian SVM and random forest |

Baselines (T5.2): majority class and stratified random guessing. The kernel SVMs are tuned on PV-Sub, then fitted on the full train split. If the estimated fit time (PV-Sub time × (n_train / n_PV-Sub)²) exceeds 1 h, they are fitted on 2 × PV-Sub instead, and the results file says so (`fit_on`).

## 5. Reuse of hyperparameters

T5.4 to T5.10 reuse the best parameters found in T5.3, without new tuning, so that the comparisons change one factor at a time.

## 6. Metrics

- Confusion matrix (normalised by row), precision, recall and accuracy (DM4).
- **Macro-F1 (primary):** the harmonic mean of precision and recall, averaged over the classes present in the test set; a class that is never predicted counts as 0. It is the metric of the benchmark papers and it is not dominated by the large classes.
- Uniform chance = 1/38 ≈ 0.026.
- Cost: training time (s) and inference time per image (ms), measured on the machine in section 9.

## 7. Experiments

| Task | Data | Models | Comparison | Output |
|---|---|---|---|---|
| T5.4 ablation | color, texture, shape, lesion, HOG + SVD, all handcrafted, top-k of T4.1, VGG16, handcrafted + VGG16; scalers on `hc_leaf` | 2 best of T5.3; linear SVM for VGG16 | macro-F1 per feature set and per scaler | `wp5_ablation.csv` |
| T5.5 leakage | train ∪ test | random forest on `hc_leaf`, kNN on VGG16 | random image-level 80/20 vs near-duplicate-grouped 80/20, seeds 42 to 46 | `wp5_leakage.csv` |
| T5.6 bias | 8 border pixels alone (24 values, the comparison with Noyan), and with the 10-pixel frame (36 values); `hc_full` vs `hc_leaf`; VGG16 color, grayscale, segmented | random forest; 2 best; linear SVM | vs chance (0.026) and Noyan (0.490) | `wp5_bias.csv` |
| T5.7 ROC | healthy vs diseased, `hc_leaf` | 4 best of T5.3 | ROC curves, AUC; threshold at TPR ≥ 0.95 | `wp5_binary_roc.csv`, `wp5_binary_auc.csv` |
| T5.8 complexity | `hc_leaf`, T3.6 extraction times | all | course complexity; fit and prediction times measured again, one model at a time on a quiet machine (median of 5 predictions when one takes less than a second); Pareto front | `wp5_complexity.csv` |
| T5.9 benchmark | published numbers (README §7.2); tomato subset (10 classes) | best handcrafted, linear SVM on VGG16 | like-for-like with Tan et al. (2021) | `wp5_benchmark.csv` |

In T5.7 the positive class is "diseased": missing a disease costs more than a false alarm. The threshold that reaches TPR ≥ 0.95 is chosen on out-of-fold scores of the training rows (grouped 5-fold CV), never on the test set; the test TPR and FPR are then reported at that threshold.

## 8. Statistics

T5.5 reports the macro-F1 gap (random minus grouped) as the mean over the 5 seeds, with a paired Student 95 % confidence interval (4 degrees of freedom).

## 9. Hardware and software

- CPU: AMD Ryzen 7 7735HS (8 cores), 15 GB usable RAM, Windows 11; VGG16 features on an NVIDIA RTX 4060 Laptop GPU (T3.5).
- Python 3.12.10, scikit-learn 1.10.0, NumPy 2.5.5, pandas 3.1.2 (`requirements.txt`).
- Seed 42 everywhere (`src/config.py`).
