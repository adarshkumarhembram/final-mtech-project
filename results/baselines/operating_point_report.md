# Stage 3: Leakage-safe Operating-point Analysis

- Model: B1 character TF-IDF + Logistic Regression
- Outer evaluation: saved repeated 5-fold CV x 3
- Threshold selection: inner stratified CV on outer training fold
- Specificity-constrained threshold: maximize sensitivity subject to specificity >= 0.90
- Youden threshold: maximize sensitivity + specificity - 1
- Outer validation labels were not used for threshold selection
- Lockbox was not used

## Results

| task   | method         |   sensitivity_mean |   sensitivity_std |   specificity_mean |   specificity_std |   precision_mean |   precision_std |   f1_mean |   f1_std |   balanced_accuracy_mean |   balanced_accuracy_std |   roc_auc_mean |   roc_auc_std |   pr_auc_mean |   pr_auc_std |   tn_mean |   tn_std |   fp_mean |   fp_std |   fn_mean |   fn_std |   tp_mean |   tp_std |
|:-------|:---------------|-------------------:|------------------:|-------------------:|------------------:|-----------------:|----------------:|----------:|---------:|-------------------------:|------------------------:|---------------:|--------------:|--------------:|-------------:|----------:|---------:|----------:|---------:|----------:|---------:|----------:|---------:|
| GAD    | specificity_90 |             0.6696 |            0.0087 |             0.8939 |            0.0039 |           0.4287 |          0.0061 |    0.5226 |   0.0028 |                   0.7818 |                  0.0026 |         0.8896 |        0.0030 |        0.4514 |       0.0107 |  865.3333 |   3.7859 |  102.6667 |   3.7859 |   38.0000 |   1.0000 |   77.0000 |   1.0000 |
| GAD    | youden         |             0.8029 |            0.0392 |             0.8023 |            0.0303 |           0.3275 |          0.0262 |    0.4643 |   0.0205 |                   0.8026 |                  0.0084 |         0.8896 |        0.0030 |        0.4514 |       0.0107 |  776.6667 |  29.2973 |  191.3333 |  29.2973 |   22.6667 |   4.5092 |   92.3333 |   4.5092 |
| PHQ    | specificity_90 |             0.5769 |            0.0026 |             0.8978 |            0.0035 |           0.5886 |          0.0076 |    0.5826 |   0.0030 |                   0.7373 |                  0.0012 |         0.8392 |        0.0025 |        0.5818 |       0.0042 |  775.6667 |   3.0551 |   88.3333 |   3.0551 |   92.6667 |   0.5774 |  126.3333 |   0.5774 |
| PHQ    | youden         |             0.7671 |            0.0199 |             0.7531 |            0.0047 |           0.4406 |          0.0103 |    0.5597 |   0.0134 |                   0.7601 |                  0.0117 |         0.8392 |        0.0025 |        0.5818 |       0.0042 |  650.6667 |   4.0415 |  213.3333 |   4.0415 |   51.0000 |   4.3589 |  168.0000 |   4.3589 |

## Important interpretation

The 0.90 specificity requirement applies to inner training OOF predictions. Outer validation specificity may be above or below 0.90.
