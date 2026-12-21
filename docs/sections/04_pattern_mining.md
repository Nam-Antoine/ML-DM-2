## WP4: Pattern mining (Igor)

**What we did:** Everything is fitted on train images only, from the pixel descriptors of WP3. Crop and disease are never inputs: they are only used to evaluate, or as the end of a rule.
- *Feature selection (DM2.5):* two filters (variance after min-max scaling, Laplacian score with k = 5), two wrappers (forward and backward search with kNN, k = 5, 5-fold CV) and three embedded scores (random forest with entropy and with Gini, L1 linear SVM). The wrappers run on 100 images per class, after removing the redundant features (|r| > 0.9), because of their cost.
- *Reduced spaces (DM3):* z-score (limited to ±5, because a few images reach 100 on nearly empty histogram bins) and PCA with 90 % of the variance for the handcrafted features, SVD with 100 components for HOG and VGG16.
- *Clustering on PV-Sub (DM3 Clustering):* k-means (K = 2 to 60, 10 random starts), hierarchical clustering (single, complete, average, Ward), DBSCAN (ε from the k-distance plot) and a 20 × 20 SOM, compared with the crop, the disease and healthy/diseased.
- *Rules (DM1, DM2):* ten descriptors cut into tertiles (low, med, high) inside each crop, then Apriori per crop with support ≥ 2 %, confidence ≥ 0.6, lift ≥ 1.5 and at most 3 conditions. The top 3 rules of each disease are checked on the test split.

**Results:** TBD until `data/split.csv` (T1.6) is available. Then run `python -m src.wp4 all`.
- Most discriminative family: TBD (`results/wp4_feature_ranking.csv`)
- kNN accuracy with the top 10, 20 and 50 features against all of them: TBD (`results/wp4_selection_curves.csv`)
- NMI with the crop and with the disease, for each space: TBD (`results/wp4_clustering_metrics.csv`)
- Within a crop, NMI with the disease: TBD (`results/wp4_within_crop.csv`)
- Correlation between class distance and confusion rate: TBD (`results/wp4_similarity_spearman.csv`)
- Confidence of the top rules on train and on test: TBD (`results/wp4_rules_test.csv`)
- Diseases whose rules agree with the known symptoms: TBD (`results/wp4_rules_vs_symptoms.csv`)

**Figures to use:** `figures/fig41_importance_by_family.png` (rank of the features by family), `figures/fig42_cluster_selection.png` (choice of K, crop vs disease), `figures/fig44_dendrogram.png` (similarity tree of the 38 classes), `figures/fig45_som_map.png` (SOM map). For the backup slides: `fig43_within_crop.png`, `fig46_selection_curves.png`, `fig47_linkages.png`, `fig48_kdistance.png`.

**Key findings:** TBD
- RQ2: which descriptors separate the diseases.
- RQ3: whether the images group by crop or by disease, and which diseases look alike.
- RQ4: whether the rules agree with the known symptoms.

**Limitations:**
- The rules only use color, texture and shape summaries. They cannot see the form of a spot (rings, angular edges), which is what separates many leaf spots.
- A class with less than about 2 % of the images of its crop cannot reach the minimum support, and `healthy` cannot reach lift 1.5 when it is more than two thirds of a crop.
- The rankings and the cross-validation use the same train images, so the CV curves are a little optimistic. Compare the feature sets on `knn_accuracy_test`, and in T5.4.
- The lesion descriptors depend on the k-means color codebook of WP3.
