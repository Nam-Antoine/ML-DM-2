# Literature notes (T0.5)

Each member re-reads the lecture(s) for their WP (README §3.2) and at least 2 papers from README §13, then writes 5 to 8 lines per paper below. Target: 12 notes or more. Nam uses them for the background section of the report (T6.3).

Copy this block for each paper:

```markdown
### [n] Authors (year). Title. (read by <name>)
- **Problem:**
- **Data:**
- **Method:**
- **Result:** (with the number and its setting)
- **What we reuse:** (task id, e.g. T5.6)
```

## Who reads what (suggested, change freely)

| Member | Lectures | Papers (numbers from README §13) |
|---|---|---|
| Antoine | DM1, DM2 | [2] Hughes & Salathé, [4] Noyan |
| Greg | DM3 Statistics and PCA, DM2.5 | [3] Mohanty et al., [5] Singh et al. (PlantDoc) |
| Minh | DM2, DM2.5, DM3 Clustering | [18] Haralick et al., [19] Ojala et al. |
| Igor | DM2.5, DM3 Clustering, DM1 | [8] He et al., [16] Agrawal & Srikant |
| Joseph | DM4, DM5 | [6] Tan et al., [14] Breiman |
| Nam | DM1 | [7] Fayyad et al., [3] Mohanty et al. |

## Notes

<!-- Add your notes below, one ### heading per paper. -->

### [2] Hughes & Salathé (2015). An open access repository of images on plant health to enable the development of mobile disease diagnostics. (preparation note; Antoine to validate)
- **Problem:** Make curated plant-health imagery available to support computer-vision research and mobile disease diagnosis.
- **Data:** The paper announces more than 50,000 expert-curated images of healthy and infected crop leaves through PlantVillage.
- **Method:** It describes the image repository and its crowdsourcing platform rather than evaluating a trained disease classifier.
- **Result:** The contribution is dataset availability and a platform for continued collection; it does not report a classification-accuracy benchmark.
- **What we reuse:** T1.1 uses this as context for PlantVillage's origin; cite the project's specific split and image counts from our audit, not this paper's broad collection description.
- **Source:** [arXiv:1511.08060](https://arxiv.org/abs/1511.08060).

### [4] Noyan (2022). Uncovering bias in the PlantVillage dataset. (preparation note; Antoine to validate)
- **Problem:** Test whether PlantVillage image backgrounds/capture conditions contain label-correlated signals that can inflate apparent disease-classification performance.
- **Data:** PlantVillage, described as 54,305 RGB images at 256 × 256 pixels across 38 classes and 14 crops.
- **Method:** A Random Forest used only eight border pixels (four corners and four side-centres); its evaluation used a random 80/20 image split.
- **Result:** Accuracy was 49.0% versus 2.6% chance for 38 classes; a blur-only comparison also remained above chance after foreground/background processing.
- **What we reuse:** T2.6 and T5.6 motivate background/capture-bias checks; T1.3 and the official leaf-grouped split matter when interpreting the paper's random-split result.
- **Source:** [arXiv:2206.04374](https://arxiv.org/abs/2206.04374).
