## WP2: Statistics, PCA and exploratory analysis (Greg)

**What we did:** We described the 54,279 clean images with class counts, imbalance and entropy, and with the mean and variance of nine color channels on the leaf and on the background (PV-Sub, DM3). For each crop with healthy and diseased images, we compared healthy leaves with each disease on seven descriptors: Mann-Whitney U, Holm correction, Cliff's δ. We computed the Pearson correlation of the 123 handcrafted features, a PCA by hand in the five steps of the course, eigenleaves on 64 × 64 images, and t-SNE (DM3, DM2.5). We tested the background with Kruskal-Wallis, and we compared PlantVillage with PlantDoc by the KS statistic and a linear SVM that predicts the dataset (DM4). The tests use one random image per near-duplicate group, because photos of one leaf are not independent. The PCA of the features and the redundant pairs are fitted on the train split only.

**Results:**
- Imbalance: 5,507 images in the largest class and 152 in the smallest, ratio 36.2, normalised entropy 0.92; 72 % of the images are diseased (`results/wp2_imbalance.csv`, `results/wp2_class_stats.csv`)
- Tests: 160 of 168 comparisons are significant after Holm, and 119 have a large effect. The strongest descriptors are the lesion ratio and the brown ratio (median |δ| 0.86 for both), then a* (0.73) (`results/wp2_tests.csv`, `results/wp2_tests_summary.csv`)
- Correlation: 221 pairs with |r| > 0.9, and 205 of them are inside the texture family. Two lesion features are exact copies of two codebook bins (r = 1). Nine features are nearly constant (`results/wp2_redundant_pairs.csv`, `results/wp2_feature_checks.csv`)
- PCA: 12 components keep 80 % of the variance and 22 keep 90 %; the result equals scikit-learn (`results/wp2_pca_summary.csv`)
- Eigenleaves: 100 components keep 84 % of the variance of the 12,288 pixel values, with an error (RMSE) of 17.5 gray levels on test images and 58 times fewer values to store (`results/wp2_eigenleaves.csv`)
- Background: the brightness of the image frame differs between the classes, with ε² = 0.51 over the 38 classes and 0.23 inside tomato (`results/wp2_background_tests.csv`)
- Lab to field: a linear SVM separates PlantVillage from PlantDoc with an AUC of 0.999 on handcrafted features. By family: texture 0.993, color 0.949, shape 0.912, lesion 0.777 (`results/wp2_domain_classifier.csv`, `results/wp2_shift.csv`)

**Figures to use:** `figures/fig21_class_distribution.png`; `figures/fig22_mean_leaves.png` (average image of each class); `figures/fig23_hue_histograms.png`; `figures/fig24_correlation.png`; `figures/fig25_pca.png`; `figures/fig26_tsne.png`; `figures/fig27_background.png`; `figures/fig28_shift.png`; `figures/fig29_eigenleaves.png`. For the slides: 21, 25 and 29 (slide 5), 28 (slide 6).

**Key findings:**
- RQ2: diseased leaves differ from healthy leaves mostly by brown and lesion pixels. The texture features carry much redundant information.
- RQ5: the background is not neutral. The images of corn common rust have an almost black background (mean brightness 26, against 124 or more for every other class, `results/wp2_pixel_stats.csv`), so a model can recognise this class without the leaf.
- RQ6: the two datasets are almost perfectly separable. The texture shifts most (LBP), then the outline of the mask. The lesion features shift least, but T5.4 shows that they are weak alone. The size of the field photos does not explain the texture shift: it is present in each quartile of image size (`results/wp2_shift_by_size.csv`).

**Limitations:**
- With many images, almost every test is significant: read the effect sizes, not the p-values.
- The near-duplicate groups miss photos of the same leaf (T1.4), so the tests still count some leaves more than once.
- Corn leaves can fill the whole image, so their "background" contains leaf pixels. In field photos the mask can contain other leaves, which changes the shape features.
- The domain classifier shows that the datasets differ, not why: camera, compression, background and symptoms are mixed.
- PlantDoc has label errors: 9 pairs of identical files are in two different classes, for example potato early blight and late blight (`results/wp2_plantdoc_copies.csv`). The class "spider mites" was rejected (2 images, both collages). T3.9 must run again with the 16 approved classes.

**Suggested report text:** The dataset is imbalanced: the largest class has 36 times more images than the smallest. Thus, we use the macro-F1. The lesion ratio and the brown ratio separate healthy and diseased leaves best (median |δ| = 0.86). For the handcrafted features, 22 principal components keep 90 % of the variance. A linear SVM can tell laboratory images from field images with an AUC of 0.999. Thus, the field images are outside the distribution that the classifiers learned.
