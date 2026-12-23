## WP1: Data cleaning and integration (Antoine)

**What we did:** We indexed the 54,305 color images; `image_id` is the row number. Each color image is paired with its grayscale and segmented versions by file stem. We checked decoding, size (256 × 256) and color mode, found exact copies with MD5 and similar images with 64-bit pHash and dHash, and measured brightness, contrast, sharpness, saturation and leaf share (DM2, DM1). Only the pixels and the class label are used (README §2.3, rule 0): the leaf map and the split lists that come with the dataset are never read. The groups of the split are clusters of VGG16 vectors inside each class: unit length, PCA with 128 components (DM2), average linkage with cosine distance (DM3).

**Results:**
- 26 images removed, 54,279 kept: 1 RGBA image, 4 with an invalid segmented version, 21 exact copies (`results/wp1_cleaning_log.csv`)
- 21 pairs of exact copies, none with two different labels (`results/wp1_duplicates.csv`)
- 67,253 candidate pairs at a hash distance of 8 or less, 31,241 of them with two different classes (`results/wp1_duplicates.csv`)
- 4,283 images outside the 1st-99th percentile range of at least one quality measure (`results/wp1_quality.csv`)
- 2,578 PlantDoc images, all readable; 17 of the 28 class folders have a candidate PlantVillage class (`results/wp1_plantdoc_integrity.csv`, `configs/plantdoc_mapping.csv`)
- 27,333 groups at the threshold 0.50; 72.0 % of the images are in a group of 2 or more, and the largest group has 129 images (`results/wp1_dup_groups.csv`, effect of the threshold in `results/wp1_dup_groups_by_threshold.csv`)
- Manual review of 50 pairs of clusters: up to the distance 0.50, 17 of 25 pairs show the same leaf; above it, 3 of 25 (`results/wp1_group_review.csv`)
- Split: 43,423 train and 10,856 test images; between 19.7 % and 20.2 % of each class is in the test split (`results/wp1_dup_groups.csv`). PV-Sub: 11,126 images, 122 to 300 per class (`data/subset_index.csv`)

**Figures to use:** `figures/fig11_duplicates.png` (candidate pairs from the hashes); `figures/fig12_dup_groups.png` (size of the groups in each class); `figures/fig13_quality.png` (distribution of the quality measures).

**Key findings:**
- RQ1: the files are in good condition. The cleaning removes 0.05 % of the images.
- RQ1: the perceptual hashes cannot find the photos of one leaf. 46 % of the candidate pairs mix two classes, probably because of the uniform background.
- RQ5: the split needs groups made from the image content, which is why we use VGG16 clusters.

**Limitations:**
- Many photos of the same leaf stay in different groups, so leakage remains and the test scores can be too high.
- 1,196 segmented images are paired after removing a prefix from the file name; nobody checked these pairs by eye (`results/wp1_pairing_review.csv`).
- Still to do by hand: the review of the 30 quality outliers and the PlantDoc mapping (Greg).
