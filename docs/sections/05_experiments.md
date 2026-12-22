## WP5: Experiments, benchmark and bias analysis (Joseph)

**What we did:** We compared the course classifiers on the leaf-only handcrafted features: kNN with four distances, a one-vs-rest Perceptron, linear, polynomial and Gaussian SVMs, a decision tree, a random forest, bagging and a majority vote (DM4, DM5), against majority and stratified baselines. Each model sits in one pipeline with its scaler, and its parameters are chosen by grouped 5-fold cross-validation on the image-based train split, so that near-duplicate images never sit on both sides of a fold. The kernel SVMs are tuned on PV-Sub. Macro-F1 is the primary metric (DM4). We then measured what the features, the normalisation (DM2), leakage and background bias contribute, ran a healthy-vs-diseased ROC analysis, and compared accuracy and cost with published benchmarks. The full protocol is in `docs/protocol.md`. Every model uses only the image pixels and the class label.

**Results:** TBD until the features (T3.4, T3.5) and the split (T1.6) are final. Each value must come from `results/`:
- Best classifier, macro-F1 on test: TBD (`results/wp5_classifiers.csv`)
- Best feature set and effect of normalisation: TBD (`results/wp5_ablation.csv`)
- Macro-F1 gap, random vs near-duplicate-grouped split, with 95 % CI: TBD (`results/wp5_leakage.csv`)
- Accuracy from background pixels only (chance 0.026, Noyan 0.49): TBD (`results/wp5_bias.csv`)
- Healthy vs diseased, best AUC: TBD (`results/wp5_binary_auc.csv`)
- Tomato subset vs Tan et al. (2021): TBD (`results/wp5_benchmark.csv`)

**Figures to use:** `figures/fig51_ablation.png` (macro-F1 per feature set and per scaler); `figures/fig52_bias.png` (background only, background vs leaf); `figures/fig53_roc.png` (ROC curves, healthy vs diseased); `figures/fig54_pareto.png` (macro-F1 vs time per image); `figures/fig55_confusion.png` (normalised confusion matrix); `figures/fig56_overfitting_ensembles.png` (tree depth and forest size); `figures/fig57_misclassified.png` (misclassified examples). Every misclassified test image is listed in `results/wp5_errors.csv` for the cross-check with the T1.8 label-noise candidates.

**Key findings:** TBD after the runs.
- RQ5: TBD (leakage and background bias)
- Validation: TBD (classifiers vs benchmarks, cost)
- RQ2: TBD (which feature families carry the signal)

**Limitations:**
- Kernel SVMs are tuned on PV-Sub, not on the full train split. Their cv_mean comes from a smaller training set than the other models', which biases the "best 2" and "best 4" choices of T5.4 to T5.10 against them.
- T5.8 timings mix parallel models (kNN, random forest and bagging use all 8 cores) with single-core ones.
- TBD

**Suggested report text (optional):** TBD.
