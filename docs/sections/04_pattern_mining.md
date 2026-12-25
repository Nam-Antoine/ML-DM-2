## WP4: Pattern mining (Igor)

**What we did:** Everything is fitted on train images only, from the pixel descriptors of WP3. Crop and disease are never inputs: they are only used to evaluate, or as the end of a rule.
- *Feature selection (DM2.5):* two filters (variance after min-max scaling, Laplacian score with k = 5), two wrappers (forward and backward search with kNN, k = 5, 5-fold CV) and three embedded scores (random forest with entropy and with Gini, L1 linear SVM). The wrappers run on 100 images per class, after removing the redundant features (|r| > 0.9), because of their cost.
- *Reduced spaces (DM3):* z-score (limited to ±5, because a few images reach 100 on nearly empty histogram bins) and PCA with 90 % of the variance for the handcrafted features, SVD with 100 components for HOG and VGG16.
- *Clustering on PV-Sub (DM3 Clustering):* k-means (K = 2 to 60, 10 random starts), hierarchical clustering (single, complete, average, Ward), DBSCAN (ε from the k-distance plot) and a 20 × 20 SOM, compared with the crop, the disease and healthy/diseased.
- *Rules (DM1, DM2):* ten descriptors cut into tertiles (low, med, high) inside each crop, then Apriori per crop with support ≥ 2 %, confidence ≥ 0.6, lift ≥ 1.5 and at most 3 conditions. The top 3 rules of each disease are checked on the test split.

**Results** (official split of T1.6, 43,423 train and 10,856 test images):
- Best family: color, with 52 % of the random forest importance (61 of the 123 features). Backward search takes its 20 features from all families: 12 color, 3 texture, 3 shape, 2 lesion (`results/wp4_feature_ranking.csv`)
- kNN accuracy on test with 10 / 20 / 50 features: backward search 0.74 / 0.83 / not run, L1 SVM 0.69 / 0.79 / 0.83, Laplacian score 0.34 / 0.51 / 0.65, variance 0.36 / 0.50 / 0.66; all 123 features 0.80 (`results/wp4_selection_curves.csv`)
- k-means with K = 38, NMI with the crop and with the disease: 0.35 and 0.37 on the leaf-only features and on the full image, 0.59 and 0.53 on VGG16. DBSCAN finds one dense cluster and 2 % of noise on the leaf-only features (`results/wp4_clustering_metrics.csv`)
- Within a crop, k-means NMI with the disease: tomato 0.35, apple 0.39, corn 0.39, grape 0.61 (`results/wp4_within_crop.csv`)
- Class distance against confusion rate of the linear SVM: Spearman ρ = -0.19, p = 0.001 (`results/wp4_similarity_spearman.csv`)
- Rules: 15 of 24 diseases have rules, with a mean confidence of 0.91 on train and 0.86 on test (`results/wp4_rules_test.csv`). They agree with the known symptoms for 8 diseases (`results/wp4_rules_vs_symptoms.csv`)

**Figures to use:** `figures/fig41_importance_by_family.png` (rank of the features by family), `figures/fig42_cluster_selection.png` (choice of K, crop vs disease), `figures/fig44_dendrogram.png` (similarity tree of the 38 classes), `figures/fig45_som_map.png` (SOM map). For the backup slides: `fig43_within_crop.png`, `fig46_selection_curves.png`, `fig47_linkages.png`, `fig48_kdistance.png`.

**Key findings:**
- RQ2: color is the best family, as in T5.4, but the best small sets mix the four families. With kNN, 20 features chosen by a wrapper are better than all 123. The filters do not use the class and are much weaker.
- RQ3: VGG16 groups the images by crop first, and the handcrafted features are a little nearer to the disease, for every K from 2 to 60. The difference is small, because 15 of the 20 diseases are on one crop only. Without labels, grape black rot and esca, or the three corn diseases, cannot be told apart.
- RQ4: the rules are stable on test, but only 8 of the 15 diseases with rules show the known symptom (example: much yellow for the yellow leaf curl virus). Some rules are indirect: those of potato late blight use an irregular leaf outline, partly because the mask leaves out dark lesions at the edge.

**Limitations:**
- The rules only use color, texture and shape summaries. They cannot see the form of a spot (rings, angular edges), which is what separates many leaf spots.
- 9 diseases have no rule: 6 in tomato, where 3 descriptors do not separate the classes, corn gray leaf spot, and peach bacterial spot and strawberry leaf scorch, which are more than two thirds of their crop, so their lift cannot reach 1.5.
- The rankings and the cross-validation use the same train images, so the CV curves are a little optimistic. Compare the feature sets on `knn_accuracy_test`, and in T5.4.
- The lesion descriptors depend on the k-means color codebook of WP3.
