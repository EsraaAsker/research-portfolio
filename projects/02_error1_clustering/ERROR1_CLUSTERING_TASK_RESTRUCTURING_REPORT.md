# Error-1 Clustering and Data-Driven Task Restructuring

## Executive conclusion

The experiment tested whether the Error-1 overlap could be resolved by a reproducible data-driven regrouping rather than by changing the model or the raw labels. Clustering was fitted separately on the training trials inside every fold. The outer test trials were never used to define clusters, choose groupings, tune thresholds, or select a configuration. The result is a negative rescue finding: clustering exposed structure, but no grouping provided a superior, stable replacement for the original task.

## Protocol

The analysis used the official raw-derived 2-second segmented feature matrix for Squat classes 0, 1, and 2, sensor pair 3+6, ExtraTrees with the established settings, and 20 deterministic trial-held-out folds. Window predictions were averaged to one probability/prediction per Trial. Original labels remained unchanged, and no samples were deleted.

## Train-only clustering result

For every fold, the trial-level training representation was standardized using training trials only and clustered with K-means (k=3). The class-to-cluster contingency and class-centroid distances were then saved. The mean standardized centroid distances were:

|   class_a |   class_b |    mean |       std |
|----------:|----------:|--------:|----------:|
|         0 |         1 | 7.34542 | 0.180323  |
|         0 |         2 | 7.4271  | 0.0943456 |
|         1 |         2 | 8.92339 | 0.139974  |


The dominant-cluster fractions were:

|   class |     mean |        std |
|--------:|---------:|-----------:|
|       0 | 0.340445 | 0.00351497 |
|       1 | 0.580718 | 0.00938514 |
|       2 | 0.394139 | 0.00918121 |


These values should be interpreted as descriptive evidence of representation geometry, not as a clinical ground truth. A class may occupy more than one cluster, and a cluster may contain multiple original labels; therefore clustering alone cannot justify relabeling.

## Pre-registered task formulations

| Task | Definition | Accuracy mean ± SD | Balanced Accuracy mean ± SD | Macro-F1 mean ± SD |
|---|---|---:|---:|---:|
| correct1_error2 | pre-registered mapping | 95.74 ± 2.81% | 91.68 ± 5.44% | 93.85 ± 4.27% |
| correct_error12 | pre-registered mapping | 85.91 ± 3.41% | 85.90 ± 3.41% | 85.88 ± 3.41% |
| correct_vs_error2_excluding_error1 | pre-registered mapping | 96.71 ± 3.09% | 95.33 ± 4.13% | 96.19 ± 3.60% |
| original_3class | pre-registered mapping | 85.16 ± 4.08% | 82.50 ± 4.83% | 84.00 ± 4.60% |

The original 3-class task achieved 85.16 ± 4.08% Accuracy, 82.50 ± 4.83% Balanced Accuracy, and 84.00 ± 4.60% Macro-F1 in this diagnostic implementation. The grouping `Correct or Error-1 vs Error-2` had 95.74 ± 2.81% Accuracy but only 91.68 ± 5.44% Balanced Accuracy because Error-2 recall was lower. The grouping `Correct vs Error-1 or Error-2` achieved 85.91 ± 3.41% Accuracy and 85.90 ± 3.41% Balanced Accuracy. The final binary task excluding Error-1 achieved 96.71 ± 3.09% Accuracy, 95.33 ± 4.13% Balanced Accuracy, and 96.19 ± 3.60% Macro-F1 in this clustering evaluator. These are different task definitions and are not evidence of improvement of the original 3-class task.

## Class-wise behavior

| task                               | class              |   precision |   recall |       f1 |   support |
|:-----------------------------------|:-------------------|------------:|---------:|---------:|----------:|
| original_3class                    | Correct            |    0.801964 | 0.936902 | 0.864198 |       523 |
| original_3class                    | Error-1            |    0.831633 | 0.605948 | 0.701075 |       269 |
| original_3class                    | Error-2            |    0.988048 | 0.932331 | 0.959381 |       266 |
| correct_error12                    | Correct            |    0.855513 | 0.860421 | 0.85796  |       523 |
| correct_error12                    | Error-1_or_2       |    0.862782 | 0.857944 | 0.860356 |       535 |
| correct1_error2                    | Correct_or_Error-1 |    0.947305 | 0.998737 | 0.972342 |       792 |
| correct1_error2                    | Error-2            |    0.995516 | 0.834586 | 0.907975 |       266 |
| correct_vs_error2_excluding_error1 | Correct            |    0.955963 | 0.996176 | 0.975655 |       523 |
| correct_vs_error2_excluding_error1 | Error-2            |    0.991803 | 0.909774 | 0.94902  |       266 |


The original 3-class Error-1 recall was 60.59%, compared with 93.69% for Correct and 93.23% for Error-2. This asymmetric pattern is consistent with a difficult/overlapping Error-1 boundary.

## Statistical comparisons

| comparison                                            | metric            |   W |     p_value |
|:------------------------------------------------------|:------------------|----:|------------:|
| original_3class_vs_correct_error12                    | accuracy          |  54 | 0.465588    |
| original_3class_vs_correct_error12                    | balanced_accuracy |  30 | 0.00365448  |
| original_3class_vs_correct_error12                    | macro_f1          |  66 | 0.153646    |
| original_3class_vs_correct1_error2                    | accuracy          |   0 | 8.49917e-05 |
| original_3class_vs_correct1_error2                    | balanced_accuracy |   3 | 9.53674e-06 |
| original_3class_vs_correct1_error2                    | macro_f1          |   0 | 1.90735e-06 |
| original_3class_vs_correct_vs_error2_excluding_error1 | accuracy          |   0 | 8.81987e-05 |
| original_3class_vs_correct_vs_error2_excluding_error1 | balanced_accuracy |   0 | 8.84492e-05 |
| original_3class_vs_correct_vs_error2_excluding_error1 | macro_f1          |   0 | 1.90735e-06 |


The Wilcoxon tests are paired over the same fold indices. They test differences between task formulations, not a claim that one target is clinically better. If multiple comparisons are interpreted inferentially, correction should be applied; here the main conclusion is descriptive and methodological.

## Interpretation and decision

Clustering did not demonstrate that Error-1 naturally belongs to Correct or Error-2 in a way that supports a universally valid relabeling. The cluster assignments varied across folds and the class centroids were not sufficient to define a stable observable boundary. The pre-registered binary grouping that combines Correct with Error-1 and separates Error-2 produced high raw Accuracy but a lower Balanced Accuracy and an Error-2 recall of 83.46%, so it is not a generalizable rescue.

The defensible conclusion is therefore that data-driven task restructuring did not solve the overlap. Error-1 remains in the original dataset and raw labels. The final observable Correct-versus-Error-2 task remains a separate task definition, not a tuned replacement selected from outer-test performance.

## Files

The output directory contains fold assignments, train-only cluster affinity, centroid distances, cluster contingency, fold results, Trial predictions, per-class metrics, confusion matrices, summary mean ± SD, and paired Wilcoxon results.
