## WP5: Experiments, benchmark and bias analysis (Joseph)

**What we did:** We compared the course classifiers on the leaf-only handcrafted features: kNN with four distances, a one-vs-rest Perceptron, linear, polynomial and Gaussian SVMs, a decision tree, a random forest, bagging and a majority vote (DM4, DM5), against majority and stratified baselines. Each model sits in one pipeline with its scaler, and its parameters are chosen by grouped 5-fold cross-validation on the image-based train split, so that fewer near-duplicate images sit on both sides of a fold. The kernel SVMs are tuned on PV-Sub. Macro-F1 is the primary metric (DM4). We then measured what the features, the normalisation (DM2), leakage and background bias contribute, ran a healthy-vs-diseased ROC analysis, and compared accuracy and cost with published benchmarks. The full protocol is in `docs/protocol.md`. Every model uses only the image pixels and the class label.

**Results** (full runs, test split of T1.6):
- Classifiers on `hc_leaf`: the linear SVM has the best cross-validated macro-F1 (0.917, test 0.918); the Gaussian SVM has the best test macro-F1 (0.951, CV on PV-Sub 0.911). Random forest 0.887, bagging 0.864, voting 0.925, kNN 0.857, one tree 0.688 (`results/wp5_classifiers.csv`)
- Feature sets, Gaussian SVM: color 0.879, HOG 0.735, texture 0.705, shape 0.371, lesion 0.312, all handcrafted 0.951, the 50 features selected in T4.1 0.946, handcrafted + VGG16 0.977. VGG16 with a linear SVM: 0.921 (`results/wp5_ablation.csv`)
- Scalers, Gaussian SVM: none 0.131, min-max 0.927, z-score 0.951 (`results/wp5_ablation.csv`)
- Macro-F1 gap, random minus grouped split: random forest 0.026 (95 % CI 0.021 to 0.030), kNN on VGG16 0.022 (95 % CI 0.018 to 0.025) (`results/wp5_leakage.csv`)
- Accuracy from background pixels only: 50.3 % with 8 border pixels, 72.4 % with the 10-pixel frame too (chance 2.6 %, Noyan 49.0 %) (`results/wp5_bias.csv`)
- Healthy vs diseased, best AUC: 0.9994, Gaussian SVM (`results/wp5_binary_auc.csv`)
- Control checks (`python -m src.wp5_checks`), Gaussian SVM: grouped cross-validation on the full train split 0.942; accuracy in the field 13.7 % on the 123 features and 16.2 % with the VGG16 features, below the linear SVM on VGG16 (21.6 %) (`results/wp5_checks.csv`)
- Tomato subset, accuracy: handcrafted with a linear SVM 92.2 % (Tan et al. 2021, SVM on color + GLCM: 91.0 %), VGG16 with a linear SVM 90.6 % (their ResNet34: 99.7 %) (`results/wp5_benchmark.csv`)

**Figures to use:** `figures/fig51_ablation.png` (macro-F1 per feature set and per scaler); `figures/fig52_bias.png` (background only, background vs leaf); `figures/fig53_roc.png` (ROC curves, healthy vs diseased); `figures/fig54_pareto.png` (macro-F1 vs time per image); `figures/fig55_confusion.png` (normalised confusion matrix); `figures/fig56_overfitting_ensembles.png` (tree depth and forest size); `figures/fig57_misclassified.png` (misclassified examples). Every misclassified test image is listed in `results/wp5_errors.csv` for the cross-check with the T1.8 label-noise candidates.

**Key findings:**
- RQ5: 8 background pixels are enough for half of the images, and a random split adds 0.02 to 0.03 to the macro-F1. The real effect can be larger (our groups miss many images of the same leaf) or smaller (they also put similar images of different leaves together). With the same 101 color and texture features, the background adds approximately 0.03 to the macro-F1 of the two best SVMs (`results/wp5_checks.csv`).
- RQ2: color carries most of the signal, then HOG and texture. Shape and lesion features are weak alone, but the 123 features together match VGG16 with the same linear SVM.
- Overfitting: a tree with no depth limit gets 1.000 accuracy in training and 0.739 in validation. 300 trees decrease the error from 29.2 % to 8.6 %; independent trees would give almost 0 %, so the trees are correlated.
- Validation: the extraction takes most of the time (147 ms per image), and each classifier then needs less than 5 ms. The Perceptron and the three SVMs are on the Pareto front. The linear SVM trains in 309 s and predicts about 2,000 times faster than the Gaussian SVM, which trains in 23 s and needs 3.3 ms per image (`results/wp5_complexity.csv`)

**Limitations:**
- Kernel SVMs are tuned on PV-Sub, not on the full train split. Their cv_mean comes from a smaller training set than the other models', which biases the "best 2" and "best 4" choices of T5.4 to T5.10 against them.
- The T5.8 times mix parallel models (kNN, random forest and bagging use all 8 cores) with single-core ones.
- Almost half of the healthy images show blueberry, raspberry or soybean, which have no diseased class: the healthy vs diseased AUC is too optimistic.
- The best C of the linear SVM (1) is the largest value of its grid, so a larger C could score higher. The Gaussian SVM was not run on VGG16 alone.
