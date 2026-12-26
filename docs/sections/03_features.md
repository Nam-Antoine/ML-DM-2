## WP3: Preprocessing and feature engineering (Minh; full run by Joseph)

**What we did:** We changed each image to HSV, Lab and grayscale, with CLAHE on L* (clip limit 2.0, 8 × 8 tiles) (DM2). k-means with k = 2 on the a*b* values of the pixels gives the leaf mask (DM3): the leaf is the cluster with the higher Excess Green, and its holes are filled. A k-means codebook with k = 8, fitted on leaf pixels of 760 train images (20 per class), names the lesion pixels: yellow or brown. The handcrafted vector has two variants: 101 features on the full image (color, texture) and 123 on the leaf only (plus shape and lesion). We also extracted HOG (1,764 values), 36 background features and VGG16 features with ImageNet weights and no training (512 values, DM2.5) for the color, grayscale and segmented versions and for PlantDoc. Every file has one row per image, in the order of the image index.

**Results:**
- CLAHE: random forest on PV-Sub, macro-F1 0.860 with CLAHE and 0.858 without; the gain is 0.003 (95 % CI 0.0001 to 0.005), so we keep CLAHE, but it hardly matters (`results/wp3_preprocessing_ablation.csv`)
- Leaf masks on 500 random images: mean Dice 0.965 and mean IoU 0.937 with k-means, against 0.827 and 0.752 with ExG + Otsu (`results/wp3_segmentation_summary.csv`)
- Codebook: 6 green centroids, 1 yellow (2 % of the leaf pixels) and 1 brown (5 %) (`results/wp3_codebook.csv`)
- Background regions: 5 % of the 8 border pixels and 6 % of the frame pixels still show the leaf (`results/wp3_border_share.csv`)
- Time per image: 147 ms for the 123 handcrafted features on one core (leaf mask 70 ms, texture 38 ms, shape 17 ms, color 15 ms, lesion 3 ms); HOG 3.2 ms; VGG16 147 ms on 8 CPU cores and 5.4 ms on an RTX 4060 Laptop GPU (`results/wp3_timing.csv`)
- Lab to field: on the 16 shared classes, the best field model (a linear SVM on VGG16) drops from 94.1 % to 21.6 % accuracy (`results/wp3_lab_to_field.csv`)

**Figures to use:** `figures/fig31_preprocessing.png` (L* before and after CLAHE, a* and b*); `figures/fig32_segmentation.png` (a poor, a median and a good mask, IoU of both methods); `figures/fig33_lesions.png` (codebook and lesion pixels; the last image shows a failure); `figures/fig34_lab_to_field.png` (accuracy in the lab and in the field, recall of each class).

**Key findings:**
- RQ2: the a*b* plane separates the leaf from the gray laboratory background, and two of the eight codebook colors describe the lesions.
- RQ5: the 8 border pixels and the frame show almost only the background, so they are a fair test of background bias (T5.6).
- RQ6: No. The best of the four models keeps only 21.6 % accuracy on PlantDoc, against 94.1 % in the laboratory.

**Limitations:**
- The mask loses brown lesions at the edge of the leaf (late blight), and it cuts the corn leaves that fill the whole image. Stems and pale veins can count as lesions. Dark green spots (apple scab) are missed.
- First check of the lesion masks by eye on 5 images per class: healthy leaves have almost no lesion pixels. Minh or Joseph still has to confirm this check (`data/wp3_lesion_review.png`, written by `python -m src.wp3_report lesions`).
- PlantDoc images are cropped to a central square. The field test uses the 16 classes that Greg approved.
