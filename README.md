# Analysis of Plant Diseases in Leaf Images Using Data Mining Techniques

**Course:** Data Mining and Machine Learning II (USTH) · **Topic:** #1 *Image classification*, applied to plant disease detection
**Team:** Antoine, Greg, Minh, Igor, Joseph, Nam ([Team and roles](#4-team-and-roles)) · **Deliverables:** report (≥ 6 pages) + 10-minute presentation (+ 5 min Q&A, all members present) on **Monday 28 December 2026**

**Final files:** [report (PDF)](report/report.pdf) · [slides (PowerPoint)](slides/V3.pptx), with the text to say in the notes

> **Focus.** This is a **Data Mining** project built on the course lectures DM1 to DM5 ([§3.2](#32-mapping-to-the-course)). The classifiers in WP5 are only a measuring tool: they tell us how much disease information our features carry and how much of the accuracy comes from bias. They are not the goal. We train or fine-tune **no** deep network. A pretrained VGG16 is used only as a fixed feature extractor, as in the course.

---

## Table of contents

- [Results at a glance](#results-at-a-glance)
- [1. Project overview](#1-project-overview)
- [2. Data](#2-data)
- [3. Methodology](#3-methodology)
- [4. Team and roles](#4-team-and-roles)
- [5. Work packages and tasks](#5-work-packages-and-tasks)
- [6. Timeline and milestones](#6-timeline-and-milestones)
- [7. Evaluation and benchmarks](#7-evaluation-and-benchmarks)
- [8. Repository and conventions](#8-repository-and-conventions)
- [9. Report plan](#9-report-plan)
- [10. Presentation plan](#10-presentation-plan)
- [11. Definition of done](#11-definition-of-done)
- [12. Risks and mitigations](#12-risks-and-mitigations)
- [13. References](#13-references)

---

## Results at a glance

> *Fill in at the end of the project (owner: Nam, task T6.8). Every number must come from a file in `results/`.*

| Finding | Value | Source file |
|---|---|---|
| Images removed by cleaning (duplicates, corrupted, label conflicts) | 26 of 54,305 (0.05 %): 21 exact copies, 4 with an invalid segmented version, 1 RGBA image; no label conflict between exact copies | `results/wp1_cleaning_log.csv` |
| Estimated label-noise rate (95 % CI) | 0 of 200 random images: 0 % (0 to 1.9 %). In the 100 first candidates of the detectors: 2 probably wrong labels | `results/wp1_label_noise.csv` |
| Most discriminative feature family (filters, wrappers, embedded) | color: 52 % of the random forest importance (61 of the 123 features), and 12 of the 20 features of the backward search | `results/wp4_feature_ranking.csv` |
| Do images cluster by crop or by disease? (NMI crop vs NMI disease) | k-means, K = 38: VGG16 by crop (0.59 vs 0.53); handcrafted leaf-only features slightly by disease (0.35 vs 0.37) | `results/wp4_clustering_metrics.csv` |
| Best classifier on handcrafted features (macro-F1, test) | Gaussian SVM: 0.951 (linear SVM, best in cross-validation: 0.918) | `results/wp5_classifiers.csv` |
| Best result on VGG16 features (linear SVM, macro-F1, test) | 0.921 (with the handcrafted features, Gaussian SVM: 0.977) | `results/wp5_ablation.csv` |
| Healthy vs diseased: best AUC | 0.9994 (Gaussian SVM) | `results/wp5_binary_auc.csv` |
| Accuracy inflation from leakage (random vs near-duplicate-grouped split) | random forest: +0.026 macro-F1 (95 % CI 0.021 to 0.030); kNN on VGG16: +0.022 macro-F1 (95 % CI 0.018 to 0.025) | `results/wp5_leakage.csv` |
| Accuracy using background pixels only (chance = 2.6 %) | 8 border pixels: 50.3 %; with the 10-pixel frame: 72.4 % | `results/wp5_bias.csv` |
| Lab → field drop (PlantVillage → PlantDoc) | VGG16, linear SVM, shared classes: accuracy 94.1 % → 21.6 % (16 classes approved by Greg) | `results/wp3_lab_to_field.csv` |

---

## 1. Project overview

### 1.1 Motivation

Plant diseases cause major yield losses, and diagnosing them depends on experts who are not always available. Detecting diseases from leaf photos is a classic **image classification** problem. The PlantVillage dataset made it popular: deep CNNs reach a mean F1 of about 0.99 on it (Mohanty et al., 2016). These numbers say little about the data itself:

- **The same physical leaf is photographed several times.** A random split puts near-identical images in both the training and the test set.
- **Images were taken in a lab, on uniform backgrounds.** A model can learn the capture conditions instead of the symptoms. A model that sees only 8 background pixels reaches 49 % accuracy, while chance is 2.6 % (Noyan, 2022).
- **Results drop outside the lab.** The best PlantVillage model falls to about 31 % accuracy on images collected from other sources (Mohanty et al., 2016).

The real problem is to understand **what is in the data**, and that is a data mining problem.

### 1.2 Problem statement

We have about 54k RGB images of single leaves, each labelled with a crop and a disease. Our goals:

1. Discover, describe and validate the visual patterns that characterise plant diseases.
2. Measure how much of the dataset's apparent "learnability" comes from real symptoms and how much from data artefacts.

### 1.3 Research questions

The course (DM1) splits data mining into two objectives: **understanding**, with descriptive methods, and **prediction**, with predictive methods. Our questions are mostly descriptive.

| # | Question | Objective (DM1) | Main WPs |
|---|---|---|---|
| RQ1 | What is the quality and structure of the data (imbalance, duplicates and near-duplicate groups, image quality, label noise)? | Understanding | WP1, WP2 |
| RQ2 | Which visual descriptors (color, texture, shape, lesions, VGG16 features) separate the diseases, and which ones does feature selection keep? | Understanding | WP2, WP3, WP4 |
| RQ3 | Without labels, do images group by crop species or by disease symptom? Which diseases look alike? | Understanding | WP4 |
| RQ4 | Can we mine human-readable rules that link visual patterns to diseases and agree with plant-pathology knowledge? | Understanding | WP4 |
| RQ5 | How much do leakage (near-duplicate images in train and test) and background or capture bias inflate performance? | Prediction | WP2, WP5 |
| RQ6 | How well do patterns mined on lab images transfer to field images? | Prediction | WP2, WP3 |
| Validation | How do the course's classifiers perform on our features compared with published benchmarks, and at what computational cost? | Prediction | WP5 |

### 1.4 Expected contributions

1. A reproducible **data-quality audit** of PlantVillage: duplicates, near-duplicate groups, image-quality outliers and label-noise candidates.
2. A **feature dictionary** of about 125 interpretable descriptors (color, texture, shape, lesions), plus HOG and VGG16 features. Filter, wrapper and embedded selection show which descriptors matter.
3. An unsupervised **disease map**: k-means, hierarchical, DBSCAN and SOM clusterings, a dendrogram of the 38 classes, and **class association rules** that read as "symptom → disease".
4. A **measurement** of leakage and background bias, and of the **lab → field shift**.
5. A **benchmark comparison** of the course classifiers (kNN, Perceptron, SVM, decision tree, random forest, ensembles), with quality criteria, complexity and running time.

### 1.5 Scope

| In scope | Out of scope |
|---|---|
| Data cleaning, integration, transformation and reduction (DM2) | Training or fine-tuning deep networks |
| Statistics, PCA/SVD, feature selection (DM2.5, DM3) | Object detection (bounding boxes) |
| Clustering, association rules, anomaly detection (DM1, DM3) | Model deployment (last stage of the course pipeline) |
| kNN, Perceptron, SVM, decision tree, random forest, bagging and voting (DM4, DM5); a linear SVM on frozen VGG16 features | Live demo (optional in the guidelines, **not planned**) |
| Bias, leakage and lab → field analysis | |

---

## 2. Data

### 2.1 Main dataset: PlantVillage

| Property | Value |
|---|---|
| Content | Single leaves photographed under controlled conditions on a uniform background |
| Size | 54,305 images. The original paper says 54,306 and TensorFlow Datasets says 54,303; task T1.1 documents the difference. |
| Classes | 38 crop–disease classes over 14 crops (26 diseases and 12 healthy classes) |
| Resolution | 256 × 256, RGB |
| Versions | `color` (original), `grayscale`, `segmented` (background removed) |
| Label | The class label is the folder name (e.g. `Tomato___Early_blight`); `crop` and `disease` are parsed from it |
| Metadata | The dataset also ships `leaf_id`, a leaf map and official split lists. **We do not use them** (lecturer's rule, §2.3) |
| Split | Our own 80/20 split built from the images only, with near-duplicate groups kept on one side (T1.6) |
| License | CC BY-SA 3.0. Cite Hughes & Salathé (2015) and Mohanty et al. (2016). |
| Size on disk | About 0.8 GB per version |

**Where to get it:**

- **Recommended:** run `python -m src.download_data`. It fetches the image folders from Hugging Face [`mohanty/PlantVillage`](https://huggingface.co/datasets/mohanty/PlantVillage) (`data.zip`, the GitHub `raw/color`, `raw/grayscale`, `raw/segmented` folders).
- The download also brings `leaf_grouping/` and `splits/`. **Do not use them**: they are metadata (§2.3, rule 0).
- Do not use TensorFlow Datasets `plant_village`, so that everyone works on the same files.

> ⚠️ **Never split PlantVillage image by image for evaluation.** Several images show the same physical leaf, so near-identical images would land in both train and test. Use the split from T1.6, which keeps each group of near-duplicates (found from the pixels, T1.4) on one side. It decreases the leakage but does not remove it.

### 2.2 External test set: PlantDoc (field images)

| Property | Value |
|---|---|
| Content | Images collected from the internet in real field conditions: cluttered backgrounds, several leaves per image, variable lighting |
| Size | 2,598 images, 13 species, 27 classes (17 diseases, 10 healthy) |
| Use in this project | Only the classes it **shares** with PlantVillage. **Never used for training.** It serves the lab → field shift analysis (T2.7) and the transfer test (T3.9). |
| Source | [github.com/pratikkayal/PlantDoc-Dataset](https://github.com/pratikkayal/PlantDoc-Dataset) (classification version) |
| Reference | Singh et al., CoDS-COMAD 2020 |

### 2.3 Data rules (apply to everyone)

0. **Lecturer's rule: images only, converted to vectors.** The only inputs are the image pixels and the class label (the folder name). Every image is converted into a vector (raw pixels, handcrafted descriptors, HOG or VGG16 features) before any analysis. **No metadata of any kind** enters an analysis or a model: no `leaf_id`, no leaf map, no provided split lists, no file names or paths, and no `crop` or `disease` column as an input feature. `crop` and `disease`, parsed from the class label, may be used only as targets or to evaluate results (e.g. NMI against crop). File names are used only to open and pair the image files. *(Lecturer's instruction, received 16 Dec 2026.)*
1. **Images and features are never committed to Git.** `data/` and `features/` are listed in `.gitignore`. Share them through the team's [shared Google Drive folder](https://drive.google.com/drive/folders/1JGbA0ZEFbcRgunC0FQafklL-m7KP5Gd-).
2. **Use one split everywhere:** the image-based 80/20 split from T1.6 (`data/split.csv`), stratified by class, with each near-duplicate group on one side. Cross-validation is grouped the same way. Nothing is ever fitted on test images: no scaler, PCA, feature selection, discretisation bins or rules. Descriptive EDA (WP2) may cover the whole dataset.
3. **PV-Sub** is a stratified subset of the train split, with at most 300 images per class and seed 42. It is defined once in `data/subset_index.csv` (T1.6). Use it for the costly algorithms: t-SNE, hierarchical clustering, DBSCAN, SOM, Laplacian score, wrapper selection and kernel-SVM tuning.
4. Use **seed 42** everywhere. The class order is the alphabetical label order defined in `src/config.py`.
5. **Rows are aligned by row number, never by file name.** Image *i* is row *i* of the image index `data/metadata.csv` (T1.1), and row *i* of every feature file is the same image. `image_id` is this row number (0, 1, 2, …). Do not use file paths or file names as an index or a key, and never use the row number as a feature.

---

## 3. Methodology

### 3.1 KDD pipeline

We follow the **KDD process** presented in DM1 (Fayyad et al., 1996). Each stage is owned by one or more work packages.

```mermaid
flowchart LR
    A["1. Selection<br/>PlantVillage + PlantDoc<br/>(WP1)"] --> B["2. Preprocessing<br/>cleaning, integration,<br/>segmentation (WP1, WP3)"]
    B --> C["3. Transformation<br/>image to vector: color, texture,<br/>shape, lesion, HOG, VGG16 (WP3)"]
    C --> D["4. Data mining<br/>statistics, PCA, feature selection,<br/>clustering, rules, anomalies<br/>(WP2, WP4, T1.8)"]
    D --> E["5. Interpretation & evaluation<br/>classifiers, bias, leakage,<br/>benchmark, lab to field<br/>(WP5, T3.9)"]
    E --> F["Knowledge<br/>report + slides<br/>(WP6)"]
```

| KDD stage | Techniques used | WP |
|---|---|---|
| Selection | Dataset choice, image index, external field set | WP1 |
| Preprocessing | Data cleaning (corrupted files, duplicates by perceptual hashing, quality profiling), data integration (PlantDoc mapping), color spaces, CLAHE, leaf and lesion segmentation by k-means | WP1, WP3 |
| Transformation | Image → vector: color moments, histograms and k-means color codebook, GLCM (Haralick), LBP, shape and Hu moments, lesion descriptors, HOG, VGG16 features; normalisation; discretisation | WP3, WP4, WP5 |
| Data mining | Mean, variance, covariance, Pearson correlation; PCA and SVD; t-SNE; filters (variance, Laplacian score), wrappers (forward/backward search), embedded selection (L1, random forest); k-means, hierarchical clustering, DBSCAN, SOM; Apriori class association rules; anomaly detection | WP2, WP4, WP1 |
| Interpretation and evaluation | kNN, Perceptron, SVM (linear, polynomial, Gaussian), decision tree, random forest, bagging, voting; k-fold cross-validation; confusion matrix, precision, recall, accuracy, ROC/AUC; ablations, leakage and bias tests, complexity, benchmark comparison, lab → field transfer | WP5, WP3 |

### 3.2 Mapping to the course

The project must show that the course methods were applied. This table goes into the report as is (T6.4).

| Lecture | Course content used | Where in the project |
|---|---|---|
| **DM1 Introduction** | KDD steps; data-science pipeline (collection → cleaning → EDA → model building); descriptive vs predictive objectives; association rules, clustering, summarisation/visualisation, anomaly detection, classification; image classification as content-based retrieval | §3.1, RQ framing (§1.3), T1.8, T4.6, T5.3 (retrieval precision@10) |
| **DM2 Data preparation** | Data cleaning (duplicates, corrupted data), transformation (image → vector, normalisation by min-max scaling and z-score, discretisation), integration, reduction; similarity measures (Euclidean, Manhattan, Chebyshev, cosine) | WP1, WP3, T1.7 (integration), T4.6 (discretisation), T5.4 (normalisation), T5.3 (distances) |
| **DM2.5 Feature extraction and selection** | Feature analysis (mean, variance, covariance, Pearson correlation); filters (variance, Laplacian score), wrappers (forward and backward search), embedded methods (L1 regularisation, random forest importance); feature extraction (PCA/SVD, t-SNE, VGG16); the course's "accuracy and NMI vs number of features" experiment | T2.4, T4.1, T3.5, T2.5 |
| **DM3 Statistics and PCA** | Mean, variance, covariance matrix, correlation; eigenvectors; the 5 steps of PCA; keep 80–90 % of the variance; reconstruction and compression; SVD for large *d* | T2.2, T2.4, T2.5 (PCA from scratch, "eigenleaves"), T4.2 (SVD) |
| **DM3 Clustering** | Hierarchical clustering (single and complete linkage, dendrogram), DBSCAN (ε, minPts, noise), k-means (varying K, random restarts), SOM; internal validation (intra/inter-cluster variance, Davies–Bouldin, Dunn) and external validation (accuracy, NMI, Rand, Jaccard); clustering for image segmentation | T3.2–T3.3, T4.3–T4.5, T1.8 |
| **DM4 Classification** | Overfitting; k-fold and leave-p-out cross-validation; bagging; kNN; Perceptron; SVM (margin, soft margin C, linear, polynomial and Gaussian kernels); confusion matrix, precision, recall, accuracy; ROC and AUC | T5.1, T5.3, T5.7, T2.7 |
| **DM5 Ensemble models** | Voting and the binomial ensemble-error argument; decision trees (entropy, information gain, Gini); random forests (bootstrap, m < d features per split, majority vote); complexity θ(K·d·n log n) | T5.3, T4.1 (embedded), T5.8 |

**Beyond the course** (kept on purpose, small): perceptual hashing for duplicates (T1.3); image descriptors GLCM, LBP and HOG, which turn images into vectors (T3.4); two non-parametric tests (T2.3); the F1-score, which is the harmonic mean of the course's precision and recall and is the metric of the benchmark papers. Association rules are listed in DM1 but have no dedicated lecture.

---

## 4. Team and roles

| ID | Member | Role | Owns | Backup for |
|---|---|---|---|---|
| **S1** | **Antoine** | Data Engineer | WP0 setup, WP1 cleaning and integration, T1.8 anomaly and label-noise mining | WP2 |
| **S2** | **Greg** | Data Analyst and presentation owner | WP2 statistics, PCA and EDA, lab → field shift analysis, slide deck and rehearsals | WP1 |
| **S3** | **Minh** | Feature Engineer | WP3 preprocessing, segmentation, features, VGG16 features, bias features, T3.9 lab → field transfer test | WP5 |
| **S4** | **Igor** | Pattern Miner | WP4 feature selection, clustering (k-means, hierarchical, DBSCAN, SOM), similarity tree, association rules | WP3 |
| **S5** | **Joseph** | ML Experiment Lead | WP5 protocol, classifiers and ensembles, ROC, ablation, leakage and bias experiments, complexity, benchmark | WP4 |
| **S6** | **Nam** | Report Lead *(already assigned)* | WP6 report writing, related work, integration, final QA | — (Greg covers slides) |

---

## 5. Work packages and tasks

Each task is owned by its WP owner. Tick the box when the **Done when** condition is met. Each WP ends with a section brief in `docs/sections/`. Nam writes the report from these briefs, so the briefs are mandatory.

### WP0: Project setup (owner Antoine, with everyone) · Phase 0

> **Status reported (20 Dec 2026):** Antoine reports WP0 completed. `data/raw/` and a Python 3.12 environment named `venv` are present locally; team-wide setup, Drive sharing, merge and reading confirmations were not independently rechecked here. The setup notebook's saved outputs are from an earlier Windows run, not proof of the current installation.

> **WP0 evidence:** retain the team's confirmations for the shared Drive, six setup checks, conventions and readings before ticking the tasks below. The Colab notebook expects `ML-DM-2/data/` and `ML-DM-2/features/` on the shared Drive.

- [ ] **T0.1 Repository.** Create the repo with the structure in [§8.1](#81-structure) and a `.gitignore` (data, features, models). The files are present in this checkout; confirm that every member can clone it.
  *Done when* every member can clone the repo.
- [ ] **T0.2 Environment.** Pin versions in `requirements.txt` ([§8.2](#82-environment)). Create `notebooks/00_setup_check.ipynb`, which imports every library and loads 10 images. Add a Colab notebook for GPU steps. The notebook and Colab instructions are present; confirm the check on all six machines or Colab.
  *Done when* the setup check runs on all 6 machines (or on Colab).
- [ ] **T0.3 Data download.** Write `src/download_data.py`: PlantVillage `color`, `grayscale` and `segmented`, plus PlantDoc. The script is present; download the data and upload a copy to the shared Drive.
  *Done when* the data is on Drive and the download script is merged.
- [ ] **T0.4 Shared conventions.** Write `src/config.py` (paths, `SEED = 42`, class order, color palette for 14 crops and 38 classes) and `src/plotting.py` (figure style). Fix the results file format ([§8.3](#83-conventions)). The files are present; announce them to the team.
  *Done when* the files are merged and announced to the team.
- [ ] **T0.5 Literature and course (all members).** Each member re-reads the lecture(s) for their WP ([§3.2](#32-mapping-to-the-course)) and at least 2 papers from [§13](#13-references). Each writes 5 to 8 lines per paper in `docs/literature_notes.md`: problem, data, method, result, and what we reuse.
  *Done when* there are 12 or more notes. These feed the report's background section (T6.3).

### WP1: Data cleaning and integration (owner Antoine) · Phases 0–2

*Goal: know exactly what is in the data (RQ1) and produce the clean index that every other WP uses. Course: DM2 (cleaning, integration), DM1 (anomaly detection).*

> **Status (22 Dec 2026):** the audit was run on the 54,305 images. The split uses the threshold 0.50: 43,423 train images, 10,856 test images and 11,126 images in PV-Sub. `data/*.csv` and `features/vgg16_color*.npy` are not in Git: copy them from the [shared Drive](https://drive.google.com/drive/folders/1JGbA0ZEFbcRgunC0FQafklL-m7KP5Gd-), the CSV files into `data/` and the `.npy` files into `features/`.

> **Run WP1:** in the project environment:
> 1. `python -m src.wp1_audit` writes `data/metadata.csv`, `data/clean_index.csv`, `data/plantdoc_metadata.csv`, `results/wp1_*.csv` and the figures 11 and 13.
> 2. `python -m src.wp1_split review` draws 50 pairs of images on `data/wp1_group_review.png`. Fill in `same_leaf` in `results/wp1_group_review.csv` and choose the threshold.
> 3. `python -m src.wp1_split build --threshold T` writes `data/split.csv`, `data/subset_index.csv`, `results/wp1_dup_groups.csv` and the figure 12. Then upload `data/*.csv` to the shared Drive.
>
> 4. After WP3: `python -m src.wp1_anomalies detect` runs the three detectors of T1.8 and draws the review sheets `data/wp1_outlier_review_*.png`. Fill in `category` in `results/wp1_outlier_review.csv`, then run `python -m src.wp1_anomalies review`.
>
> Step 1 overwrites `results/wp1_duplicate_review_sample.csv` and `results/wp1_quality_review.csv`: copy the annotated files first.

> **Still open:** Greg reviewed the 17 candidates in `configs/plantdoc_mapping.csv`: 16 approved, 1 rejected (spider mites: 2 images, both collages). T3.9 uses the 16 classes. Minh confirms that the feature tables follow the row order of `data/metadata.csv` (M1a).

- [ ] **T1.1 Image index.** One row per image, in a fixed order (sorted by class, then by file), with these columns: `image_id` (the row number, §2.3 rule 5), paths for color, grayscale and segmented, `label` (folder name), `crop`, `disease` and `is_healthy` (parsed from the label), `width`, `height`, `channels`, `file_size`. **No `leaf_id` and no provided split** (§2.3, rule 0). Compare the counts with the published numbers (54,305 / 54,306 / 54,303) and explain the gaps.
  *Output:* `data/metadata.csv`.
- [ ] **T1.2 Integrity checks.** Look for unreadable files, wrong sizes and non-RGB images. Check that every color image has a grayscale and a segmented twin. Pair the versions by identifier or file name. If the Hugging Face configs cannot be paired image by image, use the GitHub `raw/` folders and pair by file-name stem.
  *Output:* `results/wp1_integrity.csv`.
- [ ] **T1.3 Duplicates and near-duplicates.**
  - Use MD5 to find exact duplicates.
  - Use perceptual hashes (pHash and dHash, 64-bit, `imagehash`) to find more duplicates and label conflicts, with a Hamming distance ≤ *t*. Check 50 pairs by eye. The hashes do **not** build the groups of T1.4: they miss the photos of one leaf that was turned or moved (at *t* = 4 they group 1,737 images only; at *t* = 8 one group holds 4,025).
  - Sort every pair into two groups: same class; **different class (label conflict)**.
  - Make a figure that shows example pairs.
  *Output:* `results/wp1_duplicates.csv`, `figures/fig11_duplicates.png`.
- [ ] **T1.4 Near-duplicate groups** *(after the VGG16 color features, T3.5)*. The groups are clusters of VGG16 vectors, with course methods only:
  - Scale each vector to length 1, apply PCA (128 components) and scale each component to unit variance (DM2).
  - Inside each class, run hierarchical clustering (average linkage, cosine distance, DM3) and cut the tree at a distance threshold.
  - Choose the threshold by eye on 50 pairs, never with the leaf map.
  - Plot the size of the groups, by class. Report the share of images in a group of 2 or more, and how the groups change with the threshold.
  - Known limit: many photos of the same leaf stay in different groups, so leakage remains and the test scores can be too high. State it in the report.
  *Output:* `results/wp1_dup_groups.csv`, `results/wp1_dup_groups_by_threshold.csv`, `results/wp1_group_review.csv`, `figures/fig12_dup_groups.png`.
- [ ] **T1.5 Image-quality profiling.**
  - Compute per image: brightness, RMS contrast, sharpness (variance of the Laplacian), mean saturation, and the share of leaf pixels (from the segmented mask).
  - Flag values below the 1st or above the 99th percentile and inspect 30 of them.
  *Output:* `results/wp1_quality.csv`, `figures/fig13_quality.png`.
- [ ] **T1.6 Cleaning and subsets.**
  - Write down the cleaning rules. For example: drop corrupted files, drop images in a label conflict, keep one copy of each exact duplicate within a class.
  - Apply them to produce `data/clean_index.csv` and a cleaning log (rule → number of images removed).
  - Build the **image-based split**: 80/20, stratified by class, seed 42, with each near-duplicate group (T1.4) on one side (`StratifiedGroupKFold` with the groups). It replaces the official split, which we do not use.
  - Draw PV-Sub (§2.3) from the cleaned train split.
  *Output:* `data/clean_index.csv`, `data/split.csv`, `data/subset_index.csv`, `results/wp1_cleaning_log.csv`.
  *Done when* Minh has confirmed that it filters the feature tables correctly. This is milestone **M1a**.
- [ ] **T1.7 PlantDoc preparation (data integration, DM2).**
  - Download PlantDoc and run the integrity checks.
  - Build the class mapping PlantDoc → PlantVillage for shared classes only. Recent work reports 21 shared classes.
  - Greg validates the mapping as a second pair of eyes.
  *Output:* `configs/plantdoc_mapping.csv` (versioned), `data/plantdoc_metadata.csv`.
- [ ] **T1.8 Anomaly and label-noise mining** *(after WP3 features)*. Three detectors, all from the course:
  - **DBSCAN noise points** (DM3), per class, in the PCA-reduced handcrafted space (T4.2): a point that is not density-connected to its class is suspicious.
  - **Distance to the class centroid** (k-means quantisation error, DM3): flag the top 1 % per class.
  - **kNN label disagreement** (DM4) in the VGG16 space: flag an image if 8 or more of its 10 nearest neighbours carry another label.

  Then:
  - Review by eye the top 100 candidates across the three detectors and sort them: likely mislabelled, not a single leaf, extreme lighting, or legitimate rare symptom.
  - Estimate the label-noise rate with a Wilson 95 % confidence interval.
  - Cross-check the candidates with the T1.3 label conflicts.
  *Output:* `results/wp1_outliers.csv`, `results/wp1_label_noise.csv`, `figures/fig14_outliers.png`.
- [ ] **T1.9 Section brief** `docs/sections/01_data_audit.md`.

### WP2: Statistics, PCA and exploratory analysis (owner Greg) · Phases 1–3

*Goal: describe the data statistically (RQ1, RQ2), find evidence of bias (RQ5) and describe the lab → field shift (RQ6). Course: DM3 Statistics and PCA, DM2.5 feature analysis.*

- [ ] **T2.1 Class distribution.**
  - Count images per class, per crop, and healthy vs diseased, for train and test.
  - Compute the imbalance ratio (largest / smallest class) and the normalised Shannon entropy.
  *Output:* `figures/fig21_class_distribution.png`, `results/wp2_class_stats.csv`.
- [ ] **T2.2 Pixel statistics.**
  - For each class, compute the mean and variance of R, G, B, H, S, V, L\*, a\* and b\*, separately on the leaf and on the background (masks from T3.2).
  - Make an "average leaf" grid (mean image of each of the 38 classes) and per-class hue histograms.
  *Output:* `figures/fig22_mean_leaves.png`, `figures/fig23_hue_histograms.png`.
- [ ] **T2.3 Hypothesis tests** *(beyond the course, kept short)*.
  - Choose the key descriptors: mean hue, mean a\*, yellow ratio, brown ratio, lesion ratio, GLCM contrast and LBP entropy.
  - For each crop with at least 2 classes: check normality (D'Agostino), then run Mann–Whitney U for healthy vs each disease.
  - Apply the Holm correction and report Cliff's δ as the effect size.
  *Output:* `results/wp2_tests.csv`, a summary table of the significant descriptors per crop.
- [ ] **T2.4 Feature analysis (DM2.5, DM3).**
  - Compute the covariance matrix and the **Pearson correlation** matrix of the handcrafted features, grouped by family, and draw the heatmap.
  - Answer the course's question "is the data relevant?": flag near-constant features (variance ≈ 0), features with almost only unique values, and highly correlated pairs (|r| > 0.9).
  - Pass the flagged features and redundant pairs to Igor for feature selection.
  *Output:* `figures/fig24_correlation.png`, `results/wp2_redundant_pairs.csv`.
- [ ] **T2.5 PCA, eigenleaves and t-SNE (DM3, DM2.5).**
  - Implement PCA by hand with NumPy, following the 5 steps of the course: center the data, compute the covariance matrix, compute the eigenvectors, keep *p* components, project. Check the result against `sklearn.decomposition.PCA`.
  - On the handcrafted features: draw the scree plot, find the *p* that keeps **80–90 % of the variance** (course rule), and plot PC1 vs PC2 colored by crop and by healthy/diseased. Show that the covariance matrix becomes diagonal after projection.
  - **Eigenleaves**, the course's image-compression example applied to leaves: run PCA on 64 × 64 leaf images from PV-Sub. Show the mean leaf and the first 8 principal components as images. Reconstruct images with p = 5, 20, 50 and 100, and report the reconstruction error and the compression ratio.
  - Run t-SNE on PV-Sub for handcrafted vs VGG16 features, colored by crop and by disease.
  *Output:* `figures/fig25_pca.png`, `figures/fig26_tsne.png`, `figures/fig29_eigenleaves.png`, `results/wp2_pca.csv`.
- [ ] **T2.6 Background statistics (descriptive evidence of bias).**
  - Compute statistics on the 8 border pixels used in T3.8 and on a 10-pixel border frame, per class.
  - Run Kruskal–Wallis on background brightness and hue across classes, with boxplots.
  - Joseph runs the predictive test in T5.6.
  *Output:* `figures/fig27_background.png`, `results/wp2_background_tests.csv`.
- [ ] **T2.7 Lab-vs-field shift.**
  - For the shared classes, compare PlantVillage and PlantDoc on the same descriptors: KS statistic and standardised mean difference per feature, and a joint t-SNE.
  - Train a **domain classifier** (linear SVM, PlantVillage vs PlantDoc) and draw its ROC curve (DM4). An AUC near 1 means a strong shift.
  - Identify which features shift the most and explain why.
  *Output:* `results/wp2_shift.csv`, `figures/fig28_shift.png`.
- [ ] **T2.8 Presentation deck and rehearsals.**
  - Build the template (12 slides, [§10](#10-presentation-plan)) and collect each member's slides.
  - Keep the style consistent, using the figures from `figures/`.
  - Time the talk to 10 minutes and run the rehearsals in the timeline (Phase 5).
  *Output:* `slides/V3.pptx`.
- [ ] **T2.9 Section brief** `docs/sections/02_eda.md`.

### WP3: Preprocessing and feature engineering (owner Minh) · Phases 1–3

*Goal: turn images into vectors (the KDD transformation step) and run the lab → field transfer test. Course: DM2 (image → vector, transformation), DM3 (clustering for image segmentation), DM2.5 (VGG16 feature extraction).*

- [ ] **T3.1 Preprocessing pipeline.**
  - Steps: load, check the size is 256 × 256, convert to HSV, Lab and grayscale, apply an optional 3×3 median filter, and apply CLAHE on the L channel.
  - Write down every parameter and make a before/after figure.
  - Run a small ablation on PV-Sub (random forest, with and without CLAHE) to decide on the final pipeline.
  *Output:* `figures/fig31_preprocessing.png`, `results/wp3_preprocessing_ablation.csv`.
- [ ] **T3.2 Leaf masks (clustering for segmentation, DM3).**
  - Build reference masks from the `segmented` version: non-black pixels, then morphological opening and closing.
  - Build your own unsupervised segmentation for color images: **k-means with k = 2** on the Lab colors of the pixels. Use Excess Green (ExG = 2g − r − b) with an Otsu threshold as a baseline.
  - Compute IoU and Dice against the reference on 500 random images.
  - Use your own k-means masks on **all** images (PlantVillage and PlantDoc), so that every feature comes from the pixels of the image itself (§2.3, rule 0). The reference masks serve only to measure mask quality (IoU, Dice); they are never an input. Report the limitations.
  *Output:* `results/wp3_segmentation.csv`, `figures/fig32_segmentation.png`.
- [ ] **T3.3 Lesion detection with a k-means color codebook.**
  - Sample 200,000 leaf pixels from train images of all classes and run **k-means with k = 8** on their Lab values. This gives a "color codebook".
  - Label each of the 8 centroids by its color: green (healthy tissue), yellow (chlorosis), brown (necrosis) or other.
  - Assign every leaf pixel to its nearest centroid. Lesion pixels are the yellow and brown ones.
  - Check by eye on 5 images per class.
  *Output:* codebook (`features/color_codebook.npy`), lesion masks (on Drive), `figures/fig33_lesions.png`.
- [ ] **T3.4 Handcrafted features (image → vector).** Compute every feature in two variants: **(A) full image** and **(B) leaf only**, using the mask.

  | Family | Prefix | Descriptors | Approx. dim |
  |---|---|---|---|
  | Color | `col_` | Color moments (mean, std, skewness) in RGB, HSV and Lab (27); hue histogram (16 bins); saturation histogram (8 bins); ExG mean and std; codebook histogram (share of pixels per k-means color, 8) | 61 |
  | Texture | `tex_` | GLCM on gray levels quantised to 32, distances {1, 3}, angles {0°, 45°, 90°, 135°} averaged: contrast, dissimilarity, homogeneity, energy, correlation, ASM (12). Uniform LBP with P=8, R=1 (10 bins) and P=16, R=2 (18 bins). | 40 |
  | Shape (B only) | `shp_` | Area, perimeter, circularity, eccentricity, solidity, aspect ratio, 7 log-Hu moments | 13 |
  | Lesion (B only) | `les_` | Lesion area ratio, number of lesion blobs, mean and max blob area, mean L\*a\*b\* of lesions, yellow ratio, brown ratio | ~10 |
  | Gradient | `hog_` | HOG on 128×128 gray images (9 orientations, 16×16 cells, 2×2 blocks), stored raw. SVD is fitted later inside the pipelines (T4.2). | 1,764 |

  Run the extraction in parallel (`joblib`). Remove constant columns and check that there are no NaN or inf values.
  *Output:* `features/hc_full.parquet`, `features/hc_leaf.parquet`, `features/hog.npy` (float16), all in the row order of the image index (row *i* = image *i*).
- [ ] **T3.5 VGG16 features** *(feature extraction as in DM2.5, no training)*.
  - Use VGG16 with ImageNet weights (`torchvision`). Keep the **512-d** global-average-pooled output of the last convolutional block.
  - Compute the features for the **color**, **grayscale** (channel repeated 3 times) and **segmented** versions, and for PlantDoc. Run this on the Colab GPU.
  *Output:* `features/vgg16_{color,gray,segmented,plantdoc}.npy` and their index files.
- [ ] **T3.6 Timing and cost.**
  - Measure the extraction time per image for each feature family: median over 1,000 images. State the CPU or GPU model.
  - Measure the memory used by each feature set.
  *Output:* `results/wp3_timing.csv`, used by T5.8.
- [ ] **T3.7 Feature dictionary** `docs/feature_dictionary.md`. One line per feature: name, family, definition or formula, parameters, expected range and variant (A/B). Igor uses it for rule interpretation; Nam uses it for the report.
- [ ] **T3.8 Bias features.** Build "background-only" features for T5.6:
  - **8 border pixels:** the 4 corners and the 4 edge midpoints (inspired by Noyan, 2022), as raw RGB, giving 24 values.
  - **10-pixel border frame:** mean and std of RGB and HSV, giving 12 values.
  - Report the share of leaf pixels inside these regions.
  *Output:* `features/background.parquet`.
- [ ] **T3.9 Lab → field transfer test** *(with Joseph's pipelines)*.
  - Train a random forest and a linear SVM on PlantVillage train, restricted to the shared classes. Use handcrafted leaf-only features (own k-means segmentation on PlantDoc) and VGG16 features.
  - Test on the mapped PlantDoc images.
  - Report accuracy and macro-F1, the in-domain vs out-of-domain drop, and per-class results. Compare with the ≈ 31 % reported by Mohanty et al. (2016) on internet images, and connect the result with T2.7.
  *Output:* `results/wp3_lab_to_field.csv`, `figures/fig34_lab_to_field.png`.
- [ ] **T3.10 Section brief** `docs/sections/03_features.md`.

### WP4: Pattern mining (owner Igor) · Phases 2–3

*Goal: the core of the project. Find which features matter, which structures exist without labels, and which rules link symptoms to diseases (RQ2, RQ3, RQ4). Course: DM2.5 feature selection, DM3 clustering, DM1 association rules.*

- [ ] **T4.1 Feature selection: filters, wrappers, embedded (DM2.5)** *(train split only)*.
  - **Filters (unsupervised):**
    - variance, computed after min-max scaling so that units do not matter;
    - **Laplacian score**, implemented from the course formula (kNN graph with k = 5, heat kernel), on PV-Sub.
  - **Wrappers:** sequential **forward** and **backward** search (`SequentialFeatureSelector`) with kNN (k = 5), 5-fold CV grouped by near-duplicate group, on PV-Sub, up to 20 features.
  - **Embedded:**
    - random forest importance (information gain and Gini, DM5);
    - an **L1-regularised** linear SVM (features whose weight is pushed to zero are dropped).
  - **Course experiment (DM2.5):** plot k-means clustering accuracy and NMI against the number of selected features, for the Laplacian-score ranking vs the variance ranking. Plot kNN accuracy against the number of features for every method.
  - **Course lab-work:** compare a model that uses only the maximum-variance feature with a model that uses all features.
  - Measure how much the rankings agree (Kendall's τ), aggregate the importance **per family** (color, texture, shape, lesion), and save top-k subsets (k = 10, 20, 50) without the redundant pairs from T2.4.
  *Output:* `results/wp4_feature_ranking.csv`, `results/wp4_selection_curves.csv`, `results/wp4_selected_features.json` (used by Joseph), `figures/fig41_importance_by_family.png`, `figures/fig46_selection_curves.png`.
- [ ] **T4.2 Reduced spaces for mining (DM3).**
  - Handcrafted features: z-score, then PCA with the *p* found in T2.5 (80–90 % of the variance).
  - HOG (d = 1,764) and VGG16 (d = 512): truncated **SVD**, the course's answer to a large *d*.
  - Fit everything on the train split only and save the reduced spaces.
  *Output:* `features/reduced_{hc,hog,vgg16}.npy`.
- [ ] **T4.3 Global clustering (PV-Sub, DM3).**
  - **k-means:** K from 2 to 60, with 10 random initialisations each. Draw the elbow curve of the intra-cluster variance. Measure stability as the Rand index between runs.
  - **Hierarchical clustering:** single and complete linkage (course), plus average and Ward. Draw the dendrograms and cut them at K clusters.
  - **DBSCAN:** choose ε from the k-distance plot (k = minPts), with minPts ∈ {5, 10}. Report the share of noise points.
  - **SOM:** a 2-D 20 × 20 hexagonal map (`minisom`). Draw the U-matrix and the class "hit maps". This gives a visual map of leaf diseases.
  - **Feature spaces:** handcrafted leaf-only, handcrafted full image, and VGG16 (T4.2).
  - **Validation, with the course formulas:**
    - internal: intra/inter-cluster variance, Davies–Bouldin, Dunn;
    - external, against the **crop**, the **disease** and **healthy/diseased** labels: clustering accuracy, NMI (geometric normalisation, as in the course formula), Rand and Jaccard.
    - Dunn, clustering accuracy and Jaccard are computed from the contingency table.
  - Key question: do images cluster by species or by symptom?
  *Output:* `results/wp4_clustering_metrics.csv`, `figures/fig42_cluster_selection.png`, `figures/fig45_som_map.png`.
- [ ] **T4.4 Clustering within a crop.**
  - Crops: Tomato (10 classes), Apple, Grape and Corn (4 classes each). Run k-means and complete-linkage hierarchical clustering with K equal to the number of classes.
  - Build cluster × class contingency tables. Find which diseases cannot be told apart without labels.
  *Output:* `figures/fig43_within_crop.png`.
- [ ] **T4.5 Disease similarity tree.**
  - Run hierarchical clustering (average and complete linkage, cosine distance) on the 38 class centroids and draw the dendrogram.
  - With Joseph, take the confusion matrix from T5.11 and compute the Spearman correlation between centroid distance and confusion rate. Classes that look alike should be confused more often.
  *Output:* `figures/fig44_dendrogram.png`, `results/wp4_similarity_vs_confusion.csv`.
- [ ] **T4.6 Class association rules (DM1).**
  - **Transactions:** discretise interpretable descriptors into tertiles (Low/Med/High). This is the discretisation step of DM2, and the bins come from train quantiles only. Descriptors: yellow ratio, brown ratio, lesion ratio, lesion count, mean hue, mean saturation, GLCM contrast and homogeneity, LBP entropy, circularity. Add the item `class=…`, used only as the consequent. Do not add `crop=…` as an item: the crop is not an input (§2.3, rule 0).
  - **Mining:** run **Apriori** (`mlxtend`) **per crop**, with min support = 2 % of the crop's transactions, confidence ≥ 0.6, lift ≥ 1.5 and at most 3 items in the antecedent. Keep only rules whose consequent is a class (class association rules) or `healthy=yes/no`.
  - **Evaluation:** report the top 3 rules per disease by lift, then their support and confidence on the **test** split (stability), plus coverage and accuracy.
  *Output:* `results/wp4_rules.csv`, `results/wp4_rules_test.csv`.
- [ ] **T4.7 Interpretation with domain knowledge.** Build a table: mined pattern ↔ known symptom ↔ agreement (yes/partly/no). For example, yellowing for viral diseases and brown necrotic spots for early blight. Take symptom descriptions from plant-pathology fact sheets (APS, university extension services) and cite them.
  *Output:* `results/wp4_rules_vs_symptoms.csv`.
- [ ] **T4.8 Section brief** `docs/sections/04_pattern_mining.md`.

### WP5: Experiments, benchmark and bias analysis (owner Joseph) · Phases 2–3

*Goal: measure with the course classifiers what the mined data contains, quantify leakage and bias (RQ5), and compare with published benchmarks, including complexity and running time. Course: DM4 Classification, DM5 Ensemble models, DM2 normalisation and similarity.*

- [ ] **T5.1 Experimental protocol** `docs/protocol.md`, written **before** running anything:
  - Use the image-based split (T1.6). Select models by **5-fold cross-validation** (DM4) on train, grouped by near-duplicate group (`StratifiedGroupKFold`). Explain why leave-one-out is not used (n ≈ 43k fits).
  - Put the normalisation, optional PCA and classifier in one `Pipeline` so that nothing leaks across folds.
  - Metrics: confusion matrix, precision, recall and accuracy (DM4), plus **macro-F1 (primary)**: the harmonic mean of precision and recall, averaged over classes, as in the benchmark papers.
  - Record the hardware and software, and use seed 42.

  Nam copies this protocol into the report.
- [ ] **T5.2 Baselines.** Majority class and stratified random guessing (uniform chance = 1/38 ≈ 2.6 %).
- [ ] **T5.3 Classifier comparison (DM4, DM5)** on handcrafted leaf-only features:

  | Model | Grid |
  |---|---|
  | kNN | k ∈ {1, 3, 5, 11, 21}; distance ∈ {Euclidean, Manhattan, Chebyshev, cosine} (DM2) |
  | Perceptron (one-vs-rest for 38 classes) | learning rate ∈ {0.01, 0.1, 1} |
  | Linear SVM | C ∈ {0.01, 0.1, 1} |
  | Polynomial-kernel SVM | degree ∈ {2, 3}, C ∈ {1, 10}, tuned on PV-Sub |
  | Gaussian-kernel SVM | C ∈ {1, 10, 100}, γ ∈ {scale, 0.01}, tuned on PV-Sub |
  | Decision tree | criterion ∈ {entropy (information gain), Gini}; max_depth ∈ {5, 10, 20, None} |
  | Random forest | number of trees K ∈ {50, 100, 300}; features per split m ∈ {√d, 0.3·d} |
  | Bagging of decision trees | 100 bootstrap trees using all features at each split, to show what the random feature choice of a forest adds |
  | Voting ensemble | majority vote of the best kNN, Gaussian SVM and random forest |

  - Report the CV mean ± std, the test score, the training time and the inference time per image.
  - For kNN, also report the **retrieval precision@10**: the share of the 10 nearest training images with the same label, as in the course's content-based image retrieval example (DM1).
  - **Overfitting and ensembles (DM4, DM5):**
    - plot train vs validation accuracy of the decision tree against max_depth;
    - plot random forest accuracy against the number of trees;
    - compute the error the course's binomial formula predicts for a vote of independent trees, using the mean error of a single tree, and compare it with the real forest error. The gap shows that the trees are correlated.
  *Output:* `results/wp5_classifiers.csv`, `figures/fig56_overfitting_ensembles.png`.
- [ ] **T5.4 Feature-set and normalisation ablation** with the 2 best classifiers.
  - Feature sets: color, texture, shape, lesion, HOG with SVD, all handcrafted features, the top-k from T4.1, VGG16 features (linear SVM), and handcrafted + VGG16.
  - Normalisation (DM2): none vs min-max scaling vs z-score, for kNN, linear SVM and Gaussian SVM.
  *Output:* `results/wp5_ablation.csv`, `figures/fig51_ablation.png`.
- [ ] **T5.5 Leakage experiment.**
  - Merge train and test.
  - Compare a **random image-level 80/20 split** with a **near-duplicate-grouped 80/20 split**, over 5 seeds each.
  - Models: random forest on handcrafted features and kNN on VGG16 features. kNN is the most sensitive to near-duplicates.
  - Report the macro-F1 gap with a 95 % confidence interval.
  *Output:* `results/wp5_leakage.csv`.
- [ ] **T5.6 Bias experiments.**
  - **(a) Background only:** a random forest on the T3.8 features, compared with chance (2.6 %) and with Noyan's 49.0 %.
  - **(b) Background vs leaf:** handcrafted full image (A) vs leaf only (B). VGG16 features on color vs grayscale vs segmented images. Compare the trend with Mohanty et al.'s color/grayscale/segmented results.
  *Output:* `results/wp5_bias.csv`, `figures/fig52_bias.png`.
- [ ] **T5.7 Binary task: healthy vs diseased (ROC and AUC, DM4).**
  - Pool all crops into 2 classes: healthy and diseased.
  - Train the 4 best classifiers and draw their **ROC curves** (true positive rate vs false positive rate) on one figure. Compare them with the **AUC**.
  - Discuss the choice of threshold: missing a disease costs more than a false alarm.
  *Output:* `results/wp5_binary_roc.csv`, `figures/fig53_roc.png`.
- [ ] **T5.8 Complexity and running time.**
  - Fill in the table of theoretical complexity ([§7.3](#73-complexity-and-running-time)), using the course's formulas where it gives them.
  - Add the measured times: feature extraction (T3.6), training, and inference per image for the whole pipeline.
  - Plot macro-F1 against inference time to show the Pareto front.
  *Output:* `results/wp5_complexity.csv`, `figures/fig54_pareto.png`.
- [ ] **T5.9 Benchmark comparison.**
  - Fill in the table in [§7.2](#72-benchmarks-we-compare-against).
  - Rerun the best handcrafted and VGG16 pipelines on the **tomato subset (10 classes)** so the comparison with Tan et al. (2021) is like-for-like.
  *Output:* `results/wp5_benchmark.csv`.
- [ ] **T5.10 Error analysis.**
  - Make a normalised confusion matrix and list the top 10 confused pairs.
  - Show a grid of misclassified examples.
  - Cross-check with Igor's similarity tree (T4.5) and Antoine's label-noise candidates (T1.8).
  *Output:* `figures/fig55_confusion.png`, `results/wp5_confused_pairs.csv`.
- [ ] **T5.11 Hand-over to T4.5.** Share the normalised confusion matrix (`results/wp5_confusion.csv`).
- [ ] **T5.12 Section brief** `docs/sections/05_experiments.md`.

### WP6: Report and integration (owner Nam, already assigned) · Phases 0–4

*Goal: turn the work of all WPs into a clean report of at least 6 pages that follows the course guidelines, with no source code in it.*

- [ ] **T6.1 Report skeleton** *(Phase 0)*. Choose the template (Overleaf/LaTeX or Word), lay out the sections from [§9](#9-report-plan) with a page budget each, and share the section-brief template.
- [ ] **T6.2 Introduction, motivation and contributions.** Based on §1 of this README.
- [ ] **T6.3 Background and related work.**
  - The course framework: the KDD process, descriptive vs predictive methods, data preparation (DM1, DM2).
  - Image classification in general: the handcrafted-feature pipeline vs CNN features. The topic sheet requires this.
  - Plant disease detection literature.
  - Dataset bias.

  Sources: the lectures and the T0.5 notes.
- [ ] **T6.4 Integration of the briefs.**
  - Project process: WP1 and WP3.
  - Data analysis: WP2, WP4 and T1.8.
  - Experiments: protocol, classifiers, complexity (WP5).
  - Evaluation and discussion: WP5, T3.9 and T2.7.
  - Conclusion and perspectives.
  - The course-mapping table of [§3.2](#32-mapping-to-the-course), placed in the methodology section.
- [ ] **T6.5 Figures, tables and notation.**
  - Select 8 to 10 figures and about 5 tables, with consistent numbering, self-contained captions and units.
  - Use the course's notation and formulas (PCA steps, entropy and information gain, NMI, Davies–Bouldin, Dunn, precision and recall) so the lecturer recognises them.
  - **Check every number in the text against `results/`.**
- [ ] **T6.6 References and licenses.** Use one citation style throughout and attribute the datasets (PlantVillage is CC BY-SA 3.0).
- [ ] **T6.7 Review cycle.**
  - Draft v1 goes to each owner, who checks their own section for accuracy within 24 h. Then v2.
  - The whole team proofreads, and the final PDF is produced.
- [ ] **T6.8 Final packaging.** Fill in [Results at a glance](#results-at-a-glance), export `report/report.pdf`, run the [Definition of done](#11-definition-of-done) checklist, and submit.

---

## 6. Timeline and milestones

> **Presentation: Monday 28 December 2026.** All work ends on **Friday 25 December**. The weekend of 26–27 December is kept for rehearsals and Q&A preparation only.

| Phase | Dates (2026) | Main tasks | Milestone |
|---|---|---|---|
| 0. Setup | Sat 12 – Sun 13 Dec | T0.1–T0.5, T1.1–T1.2, T6.1 | **M0** (Sun 13 Dec): repo ready, data on Drive, everyone has run the setup check |
| 1. Cleaning and features | Mon 14 – Wed 16 Dec | T1.3–T1.7, T2.1–T2.2, T3.1–T3.5, T6.2–T6.3 | **M1a** (Tue 15 Dec): clean index frozen (T1.6) · **M1b** (Wed 16 Dec): features v1 frozen (T3.4, T3.5) |
| 2. Mining | Thu 17 – Sun 20 Dec | T2.3–T2.7, T3.6–T3.8, T4.1–T4.4, T5.1–T5.6, T1.8 | **M2** (Sun 20 Dec): first statistics, selection, clustering, classification, leakage and bias results |
| 3. Analysis | Mon 21 – Tue 22 Dec | T4.5–T4.7, T5.7–T5.12, T3.9, all section briefs | **M3 – RESULTS FREEZE** (Tue 22 Dec, 20:00): every CSV and figure is final. After this, only the report and slides change. |
| 4. Writing | Wed 23 – Fri 25 Dec | T6.4–T6.8, T2.8 | **M4** (Fri 25 Dec, 20:00): report PDF and slides final |
| 5. Presentation prep | Sat 26 – Sun 27 Dec | Rehearsals, Q&A drill | **M5** (Sun 27 Dec): 2 full rehearsals done, backup PDF ready |
| Presentation | **Mon 28 Dec** | Present and submit the report | **D-day** |

**Writing and rehearsal days:**

- **Wed 23 Dec:** Nam circulates report v1. Greg circulates slides v1, and each speaker fills in their own slides.
- **Thu 24 Dec:** each owner checks their section and slides within 24 h. Report v2.
- **Fri 25 Dec:** final report PDF and final slides (M4). Each member writes their 3 Q&A questions and answers in `docs/qa_prep.md`.
- **Sat 26 Dec:** rehearsal 1, timed, with all 6 speakers. Fix the slides, then run a Q&A drill in which the team asks each speaker the questions in `docs/qa_prep.md`.
- **Sun 27 Dec:** rehearsal 2, a full dress rehearsal under the real conditions: 10 minutes, then 5 minutes of questions. Copy the slides as PDF onto a USB stick and into the shared Drive as a backup.
- **Mon 28 Dec:** presentation, and report submission if not already done.

**How this schedule holds:**

- Minh does not wait for the clean index. Features and VGG16 features are extracted for **all** images right after M0, and the clean index (M1a) then only filters rows by row number (`image_id`).
- Nam writes the introduction, related work (T6.2–T6.3) and protocol sections during phases 1–3, not at the end.
- If a milestone slips by more than one day, these tasks move to "future work", in this order:
  1. T4.4 (clustering within a crop);
  2. the wrapper methods of T4.1 (keep filters and embedded methods);
  3. the CLAHE ablation in T3.1;
  4. T2.7 and T3.9 (lab → field), only as a last resort.

  The rehearsal weekend is **never** used to catch up.

**Lab sessions with the lecturer (2 × 4 h):** if the sessions are fixed on other dates, keep the same agendas.

- **Session 1** (ideally 15-16 Dec). Agenda: validate the scope, the research questions and the course mapping (§3.2); show the data audit (duplicates, near-duplicate groups) and the first statistics; ask about the expected report format and benchmark comparison; work together on T3.4 and T1.8.
- **Session 2** (ideally Mon 21 Dec, before the results freeze). Agenda: show the feature selection, clustering and classification results (T4.1–T4.3, T5.3–T5.6); get feedback **before the results freeze**; work together on the ROC analysis (T5.7) and the rule mining (T4.6).

**Dependencies:**

```mermaid
flowchart TD
    W0["WP0 Setup (Antoine)"] --> W1["WP1 Cleaning & integration (Antoine)"]
    W1 -->|"clean_index.csv"| W3["WP3 Features (Minh)"]
    W1 --> W2a["T2.1-T2.2 Class & pixel stats (Greg)"]
    W1 -->|"PlantDoc mapping"| W3
    W3 -->|"features/*"| W2b["T2.3-T2.7 Statistics, PCA, shift (Greg)"]
    W3 -->|"vgg16_color.npy"| W1b["T1.4, T1.6 Groups & split (Antoine)"]
    W1b -->|"split.csv"| W4
    W1b -->|"split.csv"| W5
    W3 --> W4["WP4 Pattern mining (Igor)"]
    W3 --> T18["T1.8 Anomalies & label noise (Antoine)"]
    W3 --> W5["WP5 Experiments (Joseph)"]
    W2b -->|"PCA p, redundant pairs"| W4
    W4 -->|"selected_features.json"| W5
    W5 -->|"confusion matrix"| W4
    W5 -->|"pipelines"| T39["T3.9 Lab to field (Minh)"]
    W2a --> W6["WP6 Report (Nam) + slides (Greg)"]
    W2b --> W6
    W4 --> W6
    T18 --> W6
    W5 --> W6
    T39 --> W6
```

---

## 7. Evaluation and benchmarks

### 7.1 Quality criteria

| Task | Criteria |
|---|---|
| Classification (DM4) | Confusion matrix, precision, recall, accuracy; **macro-F1 (primary, because classes are imbalanced)** |
| Binary task (DM4) | ROC curve and AUC |
| Clustering, internal (DM3) | Intra/inter-cluster variance, Davies–Bouldin, Dunn |
| Clustering, external (DM3) | Clustering accuracy, NMI, Rand, Jaccard (against crop, disease and healthy/diseased) |
| Feature selection (DM2.5) | Accuracy and NMI against the number of selected features |
| Dimensionality reduction (DM3) | Explained variance, reconstruction error, compression ratio |
| Association rules | Support, confidence, lift, coverage, and stability on the test split |
| Segmentation | IoU and Dice against the reference masks |
| Statistical tests | p-values with the Holm correction, plus Cliff's δ |
| Cost | Extraction, training and inference time; memory |

### 7.2 Benchmarks we compare against

| Source | Setting | Published result | Our comparable result |
|---|---|---|---|
| Mohanty et al., 2016 | GoogLeNet, transfer learning, **color**, 80-20 | mean F1 = 0.9934 (accuracy 99.35 %) | VGG16, linear SVM: F1 = 0.921 |
| Mohanty et al., 2016 | GoogLeNet, transfer learning, **grayscale**, 80-20 | mean F1 = 0.9800 | VGG16, linear SVM: F1 = 0.860 |
| Mohanty et al., 2016 | GoogLeNet, transfer learning, **segmented**, 80-20 | mean F1 = 0.9925 | VGG16, linear SVM: F1 = 0.901 |
| Mohanty et al., 2016 | Best model tested on internet images | accuracy ≈ 31.4 % | VGG16, linear SVM, PlantDoc: 16.2 % |
| Noyan, 2022 | Model using only 8 background pixels | accuracy 49.0 % (chance 2.6 %) | random forest: 50.3 % |
| Tan et al., 2021 | SVM on color + GLCM, PlantVillage tomato (10 classes) | accuracy 91.0 % | handcrafted, linear SVM: 92.2 % |
| Tan et al., 2021 | ResNet34, PlantVillage tomato (10 classes) | accuracy 99.7 % | VGG16, linear SVM: 90.6 % |

> Our results are **not expected to beat** the deep-learning numbers. The point is to explain **where accuracy comes from** (features, symptoms, bias, leakage) and **what it costs**.

### 7.3 Complexity and running time

Fill in the measured columns (T5.8). *n* = number of samples, *d* = number of features, *c* = number of classes, *K* = number of trees or clusters, *t* = number of iterations.

| Method | Training complexity | Prediction complexity | Measured train time | Measured time / image |
|---|---|---|---|---|
| kNN | none (stores the data) | O(n·d) per query | < 0.1 s | 0.97 ms |
| Perceptron | O(t·n·d) per class | O(c·d) | 8.4 s | < 0.01 ms |
| Linear SVM | about O(n·d) per pass | O(c·d) | 5.2 min | < 0.01 ms |
| Polynomial / Gaussian SVM | O(n²·d) to O(n³) | O(n_SV·d) | 22.5 s / 23.1 s | 1.8 ms / 3.3 ms |
| Decision tree | O(d·n log n) | O(depth) | 52.3 s | < 0.01 ms |
| Random forest | θ(K·d·n log n) (course, DM5) | O(K·depth) | 1.8 min | 0.03 ms |
| k-means | θ(K·n·t) distance computations (course, DM3), each O(d) | O(K·d) | 0.3 s | — |
| Hierarchical clustering | O(n²) to O(n³) (course, DM3) | — | 3.0 s | — |
| DBSCAN | O(n²) naive | — | 0.2 s | — |
| SOM | O(t·n·M·d) for M neurons | — | 7.0 s | — |
| PCA | O(n·d² + d³) (covariance + eigenvectors); SVD for large *d* | O(p·d) | 0.2 s | — |
| Laplacian score | O(n²·d) (kNN graph) | — | 0.3 s | — |
| Apriori | several passes over the data; grows with the number of frequent itemsets | — | 6.6 s | — |
| GLCM + LBP extraction | O(pixels) per image | — | — | 38.2 ms |
| VGG16 features | — | about 15 GFLOPs per 224 × 224 image | — | CPU 146.8 ms, GPU 5.4 ms |

The rows from k-means to Apriori were measured on an Intel Core i7-1185G7 (`results/wp4_timing.csv`): PCA and Apriori on the train images, the others on PV-Sub (11,126 images). The other rows were measured on an AMD Ryzen 7 7735HS.

---

## 8. Repository and conventions

### 8.1 Structure

```
<repo>/
├── README.md
├── requirements.txt
├── .gitignore                 # data/, features/, models/, *.npy, *.parquet
├── configs/
│   └── plantdoc_mapping.csv   # PlantDoc -> PlantVillage class mapping (versioned)
├── data/                      # NOT versioned, shared via Google Drive
│   ├── raw/                   # plantvillage/{color,grayscale,segmented}, plantdoc/
│   ├── metadata.csv           # image index (T1.1): row number, paths to open files, label
│   ├── split.csv              # image-based 80/20 split (T1.6)
│   ├── clean_index.csv
│   └── subset_index.csv       # PV-Sub
├── features/                  # NOT versioned, shared via Google Drive
├── notebooks/
│   ├── 00_setup_check.ipynb
│   ├── colab_gpu_setup.ipynb             # Colab: GPU check, Drive mount, install
│   ├── 01_data_audit.ipynb              # Antoine
│   ├── 02_statistics_pca_eda.ipynb      # Greg
│   ├── 03_preprocessing_segmentation.ipynb  # Minh
│   ├── 04_feature_extraction.ipynb      # Minh
│   ├── 05_vgg16_features_colab.ipynb    # Minh
│   ├── 06_feature_selection.ipynb       # Igor
│   ├── 07_clustering_som.ipynb          # Igor
│   ├── 08_association_rules.ipynb       # Igor
│   ├── 09_anomalies_label_noise.ipynb   # Antoine
│   ├── 10_classification_ensembles.ipynb    # Joseph
│   ├── 11_bias_leakage_roc.ipynb        # Joseph
│   ├── 12_lab_to_field.ipynb            # Greg (shift) + Minh (transfer)
│   └── 13_benchmark_complexity.ipynb    # Joseph
├── src/
│   ├── config.py              # paths, SEED, class order, palette
│   ├── download_data.py
│   ├── io_utils.py
│   ├── preprocessing.py       # color spaces, CLAHE, k-means masks and lesions
│   ├── features.py            # color, texture, shape, lesion, HOG, VGG16
│   ├── mining.py              # PCA, Laplacian score, selection, clustering, rules, anomalies
│   ├── evaluation.py          # course metrics (Dunn, clustering accuracy, Jaccard...), timing
│   └── plotting.py            # shared figure style
├── results/                   # versioned: small CSV/JSON tables (one per result), format in results/README.md
├── figures/                   # versioned: final figures (PNG, 300 dpi)
├── docs/
│   ├── protocol.md            # T5.1
│   ├── feature_dictionary.md  # T3.7
│   ├── literature_notes.md    # T0.5
│   ├── qa_prep.md             # everyone
│   └── sections/              # one brief per WP, input for the report
├── report/                    # report source + final PDF
└── slides/                    # final slides (V3.pptx, text to say in the notes)
```

### 8.2 Environment

Python 3.12 (the pinned environment was tested with Python 3.12.10). Main libraries:

```
numpy  pandas  pyarrow  scipy  statsmodels
scikit-learn>=1.3   # StratifiedGroupKFold, SequentialFeatureSelector, rand_score
scikit-image  opencv-python  imagehash
mlxtend             # Apriori, association rules
minisom             # self-organizing map
torch  torchvision  # VGG16 features (Colab GPU)
datasets            # Hugging Face loader
matplotlib  seaborn  tqdm  joblib  jupyterlab
```

Quick start:

```bash
git clone https://github.com/<org>/<repo>.git && cd <repo>
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m src.download_data          # PlantVillage (3 versions) + PlantDoc
jupyter lab                          # run notebooks 00 → 13 in order
```

### 8.3 Conventions

- **Git:** one branch per task (`wp3/t3.4-handcrafted-features`). A teammate reviews each pull request before it is merged into `main`. Do not push directly to `main`.
- **Notebooks:** "Restart & Run All" must pass before a merge. Reusable code goes into `src/`, not into notebooks.
- **Results:** one CSV or JSON file per result, named `results/wp<k>_<name>.csv`, holding the raw numbers. Every number in the report must be traceable to one of these files.
- **Figures:** `figures/fig<WP><n>_<name>.png`, 300 dpi, made with `src/plotting.py`, English labels, axis units, readable at single-column width.
- **Naming:** use the PlantVillage class labels exactly (e.g. `Tomato___Early_blight`), in the row order of the image index.
- **Course formulas:** when the course gives a formula (NMI, Dunn, Laplacian score, entropy), implement that formula and cite the lecture in the code comment.

### 8.4 Section brief template

Each WP owner writes one brief, at most 1 page, in `docs/sections/`:

```markdown
## <WP title> (owner)
**What we did:** methods + key parameters (no code), with the lecture they come from (DM1–DM5).
**Results:** 3–6 numbers with their source file (results/...), figures to use (figures/...).
**Key findings:** 3 bullet points answering the RQs.
**Limitations:** 1–3 bullet points.
**Suggested report text:** optional draft paragraph(s).
```

---

## 9. Report plan

The report must be **at least 6 pages, with no source code**. The target is about 9 pages.

| # | Section | Course guideline covered | Content | Input from | Pages |
|---|---|---|---|---|---|
| 0 | Abstract | — | Problem, data, method, 3 key findings | all | 0.25 |
| 1 | Introduction | Introduction / Motivation / Contribution | Context, the problem statement, RQ1–RQ6, contributions | §1, Nam | 0.75 |
| 2 | Background and related work | Topic sheet: "study image classification in general" | KDD and the course framework, image classification (handcrafted vs CNN features), plant disease detection, dataset bias | T0.5, Nam | 1 |
| 3 | Project process | Project process | Datasets, cleaning and integration, preprocessing, k-means segmentation, image → vector features, course-mapping table | WP1, WP3, §3.2 | 1.5 |
| 4 | Data analysis | Data analysis (statistical analysis) | Statistics and correlation, PCA and eigenleaves, feature selection, clustering and SOM, rules, anomalies | WP2, WP4, T1.8 | 2 |
| 5 | Experiments | Experimental protocols, complexity, running time | Protocol, classifiers and ensembles, ROC, ablation, leakage and bias experiments, complexity and timing | WP5, T3.6 | 1.5 |
| 6 | Evaluation and discussion | Quality criteria, comparison of models, perspectives | Model comparison, benchmark table, bias and lab → field discussion, limitations, perspectives | WP5, T3.9, T2.7, WP4 | 1.5 |
| 7 | Conclusion | — | Answers to the RQs, future work | Nam | 0.25 |
| — | References | — | All cited works, the course lectures and the dataset licenses | T6.6 | — |

---

## 10. Presentation plan

10 minutes of presentation and 5 minutes of Q&A on **Monday 28 December 2026**. **All 6 members present.** Greg owns the deck, [`slides/V3.pptx`](slides/V3.pptx). The text to say is in the notes of each slide. The times are for 120 words per minute, without the changes of speaker. Rehearsals are on 26 and 27 December ([§6](#6-timeline-and-milestones)).

| # | Slide | Speaker | Time |
|---|---|---|---|
| 1 | Analysis of plant diseases in leaf images using data mining techniques | Nam | 0:15 |
| 2 | The 99 % score only holds in the lab | Nam | 0:50 |
| 3 | The same disease in our two datasets | Antoine | 0:40 |
| 4 | 72 % of the images have a near-duplicate | Antoine | 0:45 |
| 5 | 22 components keep 90 % of the variance of our 123 features | Greg | 0:40 |
| 6 | Lab and field photos are almost perfectly separable | Greg | 0:35 |
| 7 | Each leaf becomes 123 numbers that a person can read | Minh | 0:45 |
| 8 | 20 well-chosen features do better than all 123 | Igor | 0:45 |
| 9 | Rules match the real symptoms for 8 of 15 diseases | Igor | 0:40 |
| 10 | A Gaussian SVM reaches 0.951 macro-F1 without training a deep network | Joseph | 0:50 |
| 11 | The background gives away the class and accuracy drops to 22 % in the field | Joseph | 0:45 |
| 12 | A high score on PlantVillage is not yet a diagnosis in the field | Nam | 0:30 |
| | **Total** | | **8:00** |

**Backup slides** (13 to 17, not presented, used in Q&A): the lectures used, the score of each feature family, the prediction times, the selection curves, and the cleaning rules with the odd images.
**Q&A preparation:** each member adds 3 likely questions and their answers to `docs/qa_prep.md` by Fri 25 Dec. Topics include: why macro-F1? why not fine-tune a CNN? why VGG16? how was the label noise checked? is PV-Sub representative? why do the clusters follow crops (or diseases)?

---

## 11. Definition of done

The project is finished when **every box** below is ticked.

- [ ] All tasks T0.1 to T6.8 are ticked, and all 5 section briefs are merged.
- [ ] Every notebook runs top to bottom from a fresh clone plus `src.download_data`.
- [ ] `results/` contains every number cited in the report, and `figures/` contains every figure used.
- [ ] The report is at least 6 pages, contains every section in [§9](#9-report-plan), and has **no source code**. Each section owner has checked the numbers.
- [ ] The report contains the course-mapping table (§3.2), the benchmark table (§7.2), the complexity and running-time table (§7.3) and the experimental protocol (T5.1).
- [ ] Each research question (RQ1–RQ6) has an explicit answer in the conclusion.
- [ ] The report PDF and slides are final by **Fri 25 Dec** (M4).
- [ ] The slides take 10 minutes, have been rehearsed **twice** (26 and 27 Dec), include all 6 speakers, and have backup slides ready.
- [ ] `docs/qa_prep.md` is complete.
- [ ] [Results at a glance](#results-at-a-glance) is filled in.
- [ ] The presentation is given and the report submitted on **Mon 28 Dec 2026**.

---

## 12. Risks and mitigations

| Risk | Impact | Mitigation |
|---|---|---|
| No GPU for the VGG16 features | T3.5 is delayed | Use Google Colab. Feature extraction is a single forward pass per image, with no training. |
| O(n²) algorithms run out of memory (hierarchical clustering, DBSCAN, Laplacian score, t-SNE) | WP4 crashes | Run them on PV-Sub (§2.3). Say so in the report. |
| Kernel SVMs (polynomial, Gaussian) are too slow on the full train set | T5.3 is delayed | Tune on PV-Sub. Fit the final model on the full train set, or on 2 × PV-Sub if it takes more than 1 h, and document the choice. |
| Wrapper selection is too slow | T4.1 is delayed | PV-Sub only, kNN as the model, at most 20 features. It is second in the fallback list (§6). |
| The color, grayscale and segmented versions cannot be paired | T1.2 and T3.2 are blocked | Fall back to the GitHub `raw/` folders and pair by file-name stem. |
| The PlantDoc class mapping is ambiguous | T2.7 and T3.9 give noisy results | Keep only unambiguous classes, validated by 2 people (T1.7). |
| Results arrive late | The report is rushed | Hard **results freeze** at M3. A late result goes into "future work". The rehearsal weekend is never used to catch up. |
| A member is unavailable | A WP is blocked | Every WP has a named backup (§4). Briefs and the code in `src/` let someone else take over. |
| The numbers in the report and the results files disagree | Loss of credibility | Every number is traceable to `results/`, and owners review their section (T6.5, T6.7). |
| A member cannot present on 28 Dec | Breaks the "all members present" rule | Each slide has a second speaker who knows it from the rehearsals. Warn the lecturer early. |

---

## 13. References

**Course**

1. N.-Q. Doan. *Data Mining and Machine Learning II*, lectures DM1 (Introduction), DM2 (Data Preparation and Analysis), DM2.5 (Feature Extraction and Selection), DM3 (Statistics and Dimensionality Reduction), DM3 (Clustering), DM4 (Classification I), DM5 (Classification II: Ensemble Models). USTH.

**Datasets and plant disease detection**

2. D. P. Hughes, M. Salathé (2015). *An open access repository of images on plant health to enable the development of mobile disease diagnostics.* arXiv:1511.08060.
3. S. P. Mohanty, D. P. Hughes, M. Salathé (2016). *Using Deep Learning for Image-Based Plant Disease Detection.* Frontiers in Plant Science 7:1419. doi:10.3389/fpls.2016.01419.
4. M. A. Noyan (2022). *Uncovering bias in the PlantVillage dataset.* arXiv:2206.04374.
5. D. Singh, N. Jain, P. Jain, P. Kayal, S. Kumawat, N. Batra (2020). *PlantDoc: A Dataset for Visual Plant Disease Detection.* CoDS-COMAD 2020. doi:10.1145/3371158.3371196.
6. L. Tan, J. Lu, H. Jiang (2021). *Tomato Leaf Diseases Classification Based on Leaf Images: A Comparison between Classical Machine Learning and Deep Learning Methods.* AgriEngineering 3(3):35.

**Data mining methods used in the course**

7. U. Fayyad, G. Piatetsky-Shapiro, P. Smyth (1996). *From Data Mining to Knowledge Discovery in Databases.* AI Magazine 17(3).
8. X. He, D. Cai, P. Niyogi (2005). *Laplacian Score for Feature Selection.* NIPS.
9. M. Ester, H.-P. Kriegel, J. Sander, X. Xu (1996). *A Density-Based Algorithm for Discovering Clusters in Large Spatial Databases with Noise.* KDD.
10. T. Kohonen (1982). *Self-Organized Formation of Topologically Correct Feature Maps.* Biological Cybernetics 43.
11. D. L. Davies, D. W. Bouldin (1979). *A Cluster Separation Measure.* IEEE TPAMI 1(2).
12. J. C. Dunn (1973). *A Fuzzy Relative of the ISODATA Process and Its Use in Detecting Compact Well-Separated Clusters.* Journal of Cybernetics 3(3).
13. C. Cortes, V. Vapnik (1995). *Support-Vector Networks.* Machine Learning 20.
14. L. Breiman (2001). *Random Forests.* Machine Learning 45.
15. L. van der Maaten, G. Hinton (2008). *Visualizing Data using t-SNE.* JMLR 9.
16. R. Agrawal, R. Srikant (1994). *Fast Algorithms for Mining Association Rules.* VLDB.
17. B. Liu, W. Hsu, Y. Ma (1998). *Integrating Classification and Association Rule Mining.* KDD.

**Image features**

18. R. M. Haralick, K. Shanmugam, I. Dinstein (1973). *Textural Features for Image Classification.* IEEE Trans. SMC.
19. T. Ojala, M. Pietikäinen, T. Mäenpää (2002). *Multiresolution Gray-Scale and Rotation Invariant Texture Classification with Local Binary Patterns.* IEEE TPAMI.
20. N. Dalal, B. Triggs (2005). *Histograms of Oriented Gradients for Human Detection.* CVPR.
21. K. Simonyan, A. Zisserman (2015). *Very Deep Convolutional Networks for Large-Scale Image Recognition.* ICLR.

---

*Dataset attribution: PlantVillage images © their authors, distributed under CC BY-SA 3.0. PlantDoc © Singh et al. 2020. This repository contains no images.*