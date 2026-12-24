# Q&A preparation

Each member writes 3 likely questions with short answers (README §10). We use them in the Q&A drills of 26 and 27 December.

## Igor: pattern mining (slides 8 and 9)

**1. Why are the filters worse than the wrappers?**
The filters do not look at the class. For example, variance keeps the features that change a lot, but this is not always what separates the diseases. The wrappers test the features with kNN, so they find features that work well together. With 20 features, backward search gets 0.83 accuracy on the test images and the Laplacian score only 0.51. But wrappers are slow, so we used only 100 images per class for them.
Source: `results/wp4_selection_curves.csv`

**2. Do the clusters follow the crop or the disease, and why?**
It depends on the features. VGG16 was trained to recognise objects, so it probably sees the type of leaf first: NMI is 0.59 with the crop and 0.53 with the disease. Our features measure color, texture and lesions, so they are a little closer to the disease: 0.35 with the crop and 0.37 with the disease. The difference is small because 15 of the 20 diseases are on one crop only.
Source: `results/wp4_clustering_metrics.csv` (k-means, K = 38)

**3. How do you know that the rules are real symptoms and not noise?**
We checked them in two ways. First, on test images that we did not use to find them: the mean confidence is 0.91 on train and 0.86 on test. Second, we wrote the known symptoms before we mined the rules. 15 diseases have rules, and 8 of them match the symptoms. Some rules are indirect: for potato late blight they use the irregular outline of the leaf, partly because our mask cuts out dark spots at the edge.
Source: `results/wp4_rules_test.csv`, `results/wp4_rules_vs_symptoms.csv`
