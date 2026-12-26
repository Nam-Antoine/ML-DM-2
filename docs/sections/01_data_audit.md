## WP1: Data cleaning and integration (Antoine)

**What we did:** We indexed the 54,305 color images; `image_id` is the row number. Each color image is paired with its grayscale and segmented versions by file stem. We checked decoding, size (256 × 256) and color mode, found exact copies with MD5 and similar images with 64-bit pHash and dHash, and measured brightness, contrast, sharpness, saturation and leaf share (DM2, DM1). Only the pixels and the class label are used (README §2.3, rule 0): the leaf map and the split lists that come with the dataset are never read. The groups of the split are clusters of VGG16 vectors inside each class: unit length, PCA with 128 components (DM2), average linkage with cosine distance (DM3).

**Results:**
- 26 images removed, 54,279 kept: 1 RGBA image, 4 with an invalid segmented version, 21 exact copies (`results/wp1_cleaning_log.csv`)
- 21 pairs of exact copies, none with two different labels (`results/wp1_duplicates.csv`)
- 67,253 candidate pairs at a hash distance of 8 or less, 31,241 of them with two different classes (`results/wp1_duplicates.csv`)
- 4,283 images outside the 1st-99th percentile range of at least one quality measure (`results/wp1_quality.csv`)
- 2,578 PlantDoc images, all readable; 17 of the 28 class folders have a candidate PlantVillage class, and Greg approved 16 of them (`results/wp1_plantdoc_integrity.csv`, `configs/plantdoc_mapping.csv`)
- 27,333 groups at the threshold 0.50; 72.0 % of the images are in a group of 2 or more, and the largest group has 129 images (`results/wp1_dup_groups.csv`, effect of the threshold in `results/wp1_dup_groups_by_threshold.csv`)
- Manual review of 50 pairs of clusters: up to the distance 0.50, 17 of 25 pairs show the same leaf; above it, 3 of 25 (`results/wp1_group_review.csv`)
- Split: 43,423 train and 10,856 test images; between 19.7 % and 20.2 % of each class is in the test split (`results/wp1_dup_groups.csv`). PV-Sub: 11,126 images, 122 to 300 per class (`data/subset_index.csv`)
- Anomalies (T1.8): DBSCAN noise 1,588 images, largest 1 % of the distances to the class centroid 547, kNN label disagreement 1,632; 3,285 images in total, 41 in the three lists (`results/wp1_outliers.csv`, `results/wp1_outlier_detectors.csv`)
- Review of the 100 first candidates: 2 probably wrong labels, 4 images without a single leaf, 13 with bad light or blur, 64 rare or weak symptoms, 17 without a visible problem (`results/wp1_outlier_review.csv`)
- Label noise: no wrong label in 200 random images, so 0 % with a Wilson 95 % interval from 0 to 1.9 % (`results/wp1_label_noise.csv`)
- The linear SVM makes an error on 37.4 % of the test images with a kNN label disagreement, against 5.3 % of the images without a flag (`results/wp1_outliers_vs_errors.csv`)
- Review of 50 hash pairs: no pair shows the same leaf, and 33 pairs have two different classes (`results/wp1_duplicate_review_sample.csv`)
- Review of 30 quality outliers: all show one leaf and can be used. 7 have a black background, 4 are blurred, 3 have bad light and 3 show a small leaf (`results/wp1_quality_review.csv`)

**Figures to use:** `figures/fig11_duplicates.png` (candidate pairs from the hashes); `figures/fig12_dup_groups.png` (size of the groups in each class); `figures/fig13_quality.png` (distribution of the quality measures); `figures/fig14_outliers.png` (candidates of the three detectors after the review).

**Key findings:**
- RQ1: the files are in good condition. The cleaning removes 0.05 % of the images.
- RQ1: the perceptual hashes cannot find the photos of one leaf. 46 % of the candidate pairs mix two classes, probably because of the uniform background.
- RQ5: the split needs groups made from the image content, which is why we use VGG16 clusters.
- RQ1: the detectors find unusual images (a fruit, grass, an empty background, weak symptoms), not many wrong labels.

**Limitations:**
- Many photos of the same leaf stay in different groups, so leakage remains and the test scores can be too high.
- 1,196 segmented images are paired after removing a prefix from the file name; nobody checked these pairs by eye (`results/wp1_pairing_review.csv`).
- The label noise comes from a review by eye. A person cannot see a confusion between two similar diseases.
