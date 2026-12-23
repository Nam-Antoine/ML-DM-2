# Feature Dictionary

Generated descriptors follow the README §3.4 naming rules. Each extraction variant is
identified as `A` (full image) or `B` (leaf-only).

| Name | Family | Definition | Parameters | Expected range | Variant |
|---|---|---|---|---|---|
| `col_*` | Color | Mean, standard deviation and skewness in RGB, HSV and Lab; hue/saturation histograms; ExG mean/std; codebook histogram | 16 hue bins, 8 saturation bins, 8 codebook bins | 0–255 (raw channels), 0–1 (histograms) | A/B |
| `tex_*` | Texture | GLCM contrast, dissimilarity, homogeneity, energy, correlation and ASM | gray levels=32, distances={1,3}, angles={0,45,90,135}; variant B counts only the pairs with both pixels in the leaf | 0–1 or larger for contrast | A/B |
| `tex_lbp8_*`, `tex_lbp16_*` | Texture | Uniform local binary pattern histogram | P=8/R=1 (10 bins); P=16/R=2 (18 bins) | 0–1 | A/B |
| `shp_*` | Shape | Area, perimeter, circularity, eccentricity, solidity, aspect ratio and 7 log-scaled Hu moments | largest connected leaf region | dimensions depend on image scale | B |
| `les_*` | Lesion | Yellow/brown lesion area, blob count/size and lesion Lab statistics | 8-centroid codebook on a\*b\* | 0–1 for ratios | B |
| `hog_*` | Gradient | HOG block/gradient bins | 128x128 grayscale, 9 orientations, 16-pixel cells, 2x2 blocks | 0–1 after HOG normalization | A |
| `bg_*` | Background | `bg_border_*`: RGB of 8 border pixels (24 values); `bg_frame_*`: mean and std of RGB and HSV in the border frame (12 values) | 4 corners, 4 edge midpoints; 10-pixel frame | 0–255 | A |
