# WP3: Preprocessing and feature engineering

## Method

Images are resized only by the feature routines that require fixed input size. The
preprocessing pipeline converts RGB to HSV, Lab and grayscale, optionally applies a
3x3 median filter, and applies a 8x8-tiled CLAHE transform with clip limit 2.0 to
the L channel.

Leaf masks use k-means clustering (k=2) on Lab pixels; the component with the
highest mean Excess Green is selected. An Otsu threshold on ExG provides a baseline.
PlantVillage reference masks are derived from the segmented image and cleaned with
opening and closing.

Handcrafted descriptors are extracted in full-image and leaf-only variants. Texture
uses GLCM and uniform LBP, shape uses the largest leaf region and Hu moments, and
HOG uses 128x128 grayscale images.

VGG16 features use the pretrained ImageNet weights only as a fixed feature extractor.
The 512-dimensional global-average-pooled output from the final convolutional block
is retained for color, grayscale and segmented images.

## Outputs

The build scripts write parquet/NumPy feature arrays keyed by absolute image paths
or `image_id` and CSV summaries under `results/`. Raw images and extracted features
must remain outside Git.
