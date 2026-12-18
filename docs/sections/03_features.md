## WP3: Preprocessing and Feature Engineering (Minh)

**What we did:** We implemented an RGB-to-HSV, Lab and grayscale preprocessing pipeline with an optional 3x3 median filter and 8x8 CLAHE (clip limit 2.0) on the L channel. For leaf-only descriptors, color and texture are calculated only from the pixels in the k-means leaf mask (Lab k=2, highest mean Excess Green selected). A train-only k-means k=8 Lab codebook supplies the codebook histogram and yellow/brown lesion descriptors. The handcrafted variants contain full-image descriptors or leaf-only color, texture, shape and lesion descriptors; HOG uses 128x128 grayscale images. VGG16 ImageNet weights are used only as a fixed feature extractor for 512-dimensional pooled features. Segmented PlantVillage images are used only as references to evaluate masks. This work maps to DM2, DM2.5 and DM3 clustering.

**Results:** TBD until the extraction is run. Each value must come from `results/`:
- Preprocessing ablation: TBD (`results/wp3_preprocessing_ablation.csv`)
- Mask IoU and Dice: TBD (`results/wp3_segmentation.csv`)
- Extraction timing and memory: TBD (`results/wp3_timing.csv`)
- Lab-to-field accuracy and macro-F1: TBD (`results/wp3_lab_to_field.csv`)

**Figures to use:** `figures/fig31_preprocessing.png` for preprocessing; `figures/fig32_segmentation.png` for mask quality; `figures/fig33_lesions.png` for the codebook and lesion examples; `figures/fig34_lab_to_field.png` for transfer results.

**Key findings:**
- RQ2: Leaf-only color, texture, shape and lesion features isolate the image pixels used for the visual-pattern analysis.
- RQ5: The background-only experiment is separate from the mask-based handcrafted features and is covered by Joseph's T5.6.
- RQ6: Lab-to-field results will compare PlantVillage train performance with mapped PlantDoc test performance.

**Limitations:**
- The k-means mask can include or miss cluttered field pixels; segmented masks are used only to measure quality on PlantVillage.
- Some lesion centroid labels depend on Lab-to-RGB/HSV color interpretation and require visual review.
- VGG16 and full-data extraction require the project data and appropriate CPU/GPU dependencies.

**Suggested report text (optional):**
The complete feature pipeline uses only pixels selected by the image mask for variant B: color moments and histograms, GLCM and LBP texture, shape, and lesion statistics. The codebook is fitted only on leaf pixels from the image-based train split. This sentence and no file path or filename is used as the row index in the feature arrays.
