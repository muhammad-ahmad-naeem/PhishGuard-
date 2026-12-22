# PhishGuard semester project report

## Objective and scope

This project compares machine-learning classifiers on two binary classification tasks. The phishing experiment predicts whether a webpage is legitimate or phishing from features already recorded in the CSV. The Android experiment predicts whether an app is benign or malware from static features such as permission and API indicators. These are separate experiments, each with its own training and test data.

Random Forest achieved the highest test accuracy and F1 in both experiments. Scaled logistic regression had the highest recall on Android.

## Datasets and preprocessing

| Experiment | Raw rows | Raw class counts | Feature columns | Rows after cleaning | Train / test |
| --- | ---: | --- | ---: | ---: | ---: |
| Web phishing | 11,430 | 5,715 legitimate, 5,715 phishing | 87 | 11,256 | 9,004 / 2,252 |
| Android malware | 15,036 | 9,476 benign, 5,560 malware | 215 | 7,261 | 5,808 / 1,453 |

Both experiments used a stratified 80/20 split with random seed 42. Each model within an experiment used the same split. Label `1` represents the malicious class and label `0` represents the legitimate or benign class. The imputer and scaler were fitted on training data. Scaling was applied to KNN and to one of the logistic regression configurations. Decision trees and random forest used unscaled features.

**Web phishing.** The results come from the saved phishing benchmark, which removed the raw URL, duplicate feature-and-label rows, and six constant features. It used median imputation. The original file had no missing cells or exact duplicate rows. After dropping the URL column, 174 rows were duplicates. The cleaned data contained 5,715 legitimate and 5,541 phishing rows.

**Android malware.** The raw target labels `B` and `S` were mapped to benign and malware. The loader removed 7,775 exact duplicate rows and used most-frequent imputation to keep missing binary values in the same feature format. The raw CSV contained five missing cells when `?` is counted as missing. Two missing feature cells remained after cleaning and before imputation. The cleaned data contained 5,540 benign and 1,721 malware rows. About 76% of the cleaned examples were benign.

Sources for the feature datasets appear on the [phishing dataset page](https://www.kaggle.com/datasets/shashwatwork/web-page-phishing-detection-dataset) and the [Android dataset page](https://www.kaggle.com/datasets/shashwatwork/android-malware-dataset-for-machine-learning).

## Exploratory data analysis

- **Web phishing.** The source classes were balanced. The saved EDA shows class counts, distributions for selected features, and correlations with the phishing label. The dataset contains numeric features on different scales. [Class counts](outputs/eda/class_distribution.png) · [Feature distributions](outputs/eda/feature_boxplots.png) · [Correlation heatmap](outputs/eda/correlation_heatmap.png)
- **Android class balance.** Duplicate removal reduced both classes and left a larger benign majority. An always-benign classifier would score 76.32% accuracy on the Android test split while detecting zero malware. This makes recall and precision important alongside accuracy. [Class counts](outputs/android_benchmark/eda/android_malware/class_distribution.png)
- **Android feature patterns.** All 215 features in the cleaned Android data are binary indicators, so the mean represents the share of apps with a feature present. For example, `transact` and `android.os.Binder` had correlations of about −0.51 and −0.50 with the malware label in this dataset. The binary indicators were excluded from the continuous-value outlier check. The charts describe associations in the cleaned data. [Feature distributions](outputs/android_benchmark/eda/android_malware/feature_distributions.png) · [Correlation heatmap](outputs/android_benchmark/eda/android_malware/correlation_heatmap.png) · [Top correlations](outputs/android_benchmark/eda/android_malware/top_correlations.png)

## Web phishing results

| Model | Train accuracy | Test accuracy | Precision | Recall | F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Random Forest, 100 trees | 1.0000 | 0.9596 | 0.9602 | 0.9576 | 0.9589 |
| Gradient Boosting | 0.9645 | 0.9463 | 0.9403 | 0.9513 | 0.9458 |
| Logistic Regression, scaled | 0.9490 | 0.9405 | 0.9396 | 0.9396 | 0.9396 |
| Decision Tree, depth 10 | 0.9806 | 0.9383 | 0.9369 | 0.9378 | 0.9374 |
| KNN, k=7 | 0.9507 | 0.9374 | 0.9523 | 0.9188 | 0.9353 |
| KNN, k=5 | 0.9569 | 0.9352 | 0.9530 | 0.9134 | 0.9328 |
| KNN, k=3 | 0.9682 | 0.9347 | 0.9504 | 0.9152 | 0.9325 |
| Decision Tree, unrestricted | 1.0000 | 0.9329 | 0.9323 | 0.9315 | 0.9319 |
| Decision Tree, depth 4, minimum leaf 10 | 0.9287 | 0.9161 | 0.9244 | 0.9035 | 0.9138 |
| Logistic Regression, unscaled | 0.8244 | 0.8108 | 0.8046 | 0.8133 | 0.8090 |

Random Forest led in accuracy, recall, and F1. It detected 1,062 phishing examples, missed 47, and incorrectly flagged 44 legitimate examples. The unrestricted tree reached 100% training accuracy and 93.29% test accuracy, a 6.71 percentage-point gap. The depth-10 tree performed better on the test set. The shallower depth-4 tree had lower training and test scores, suggesting its limits were too restrictive for this split.

Scaling improved logistic regression test accuracy from 81.08% to 94.05%. The unscaled fit also reached the iteration limit during verification, so its score reflects an unfinished fit. KNN with `k=7` had the best F1 among the three KNN settings, while `k=3` had the highest training accuracy. [Full results CSV](outputs/comparisons/model_comparison.csv) · [Accuracy chart](outputs/comparisons/train_vs_test_accuracy.png) · [Random Forest confusion matrix](outputs/confusion_matrices/random_forest_100_trees.png)

## Android malware results

| Model | Train accuracy | Test accuracy | Precision | Recall | F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Random Forest, 100 trees | 0.9998 | 0.9766 | 0.9844 | 0.9157 | 0.9488 |
| Logistic Regression, scaled | 0.9797 | 0.9697 | 0.9518 | 0.9186 | 0.9349 |
| Logistic Regression, unscaled | 0.9764 | 0.9663 | 0.9511 | 0.9041 | 0.9270 |
| KNN, k=3 | 0.9819 | 0.9663 | 0.9511 | 0.9041 | 0.9270 |
| KNN, k=5 | 0.9757 | 0.9635 | 0.9533 | 0.8895 | 0.9203 |
| Decision Tree, unrestricted | 0.9998 | 0.9422 | 0.8693 | 0.8895 | 0.8793 |
| Decision Tree, depth 4, minimum leaf 10 | 0.9117 | 0.9023 | 0.7590 | 0.8605 | 0.8065 |

Random Forest led in test accuracy and F1. It caught 315 malware samples, missed 29, and flagged five benign apps. Scaled logistic regression led on recall, catching 316 malware samples with 16 benign apps flagged. On this test set, its extra detection came with 11 additional false alarms.

The unrestricted tree reached depth 48 and had a 5.76 percentage-point training-to-test accuracy gap. The depth-4 tree narrowed the gap to 0.94 points, with lower scores on both sets. Scaling gave logistic regression a modest gain in Android test accuracy of 0.34 percentage points. Here the input features already share the same binary range. Among the two KNN settings, `k=3` had the better recall and F1. [Full results CSV](outputs/android_benchmark/comparisons/model_comparison.csv) · [Model comparison chart](outputs/android_benchmark/comparisons/model_comparison.png) · [Random Forest confusion matrix](outputs/android_benchmark/confusion_matrices/random_forest_100_trees.png)

## Conclusion and limitations

Random Forest is the best overall choice on these test splits. For Android screening, scaled logistic regression is worth considering when catching more malware matters more than reviewing extra false alarms. The experiments show that comparing training and test scores is especially useful for tree models, and that the effect of scaling depends on the dataset.

The results come from one split per experiment. In the saved phishing split, 779 test rows shared a hostname with a training row. A hostname-grouped test would give a better estimate for unfamiliar sites. Android results apply to the deduplicated static-feature dataset and its class balance. These scores describe the two datasets and splits used here. Network intrusion detection was outside the scope of this report.

## Reproduce the Android experiment

From the project folder, run `python train_models.py` to regenerate the Android model results and confusion matrices. Run all cells of the [demo notebook](demo.ipynb) to also generate the Android exploratory charts and view the saved phishing results.
