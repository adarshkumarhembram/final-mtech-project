# Stage 3: Baseline Results

Evaluation uses saved student-level repeated stratified CV.
Lockbox students were not used.

## Models
- B0: Majority/prior predictor
- B1: Character TF-IDF (1-3 grams) + Logistic Regression
- B2: Character TF-IDF (1-3 grams) + Ridge regression

TF-IDF vocabulary was fitted separately on each training fold.
Metrics below are calculated on pooled out-of-fold predictions
within each repeat. Summary reports mean and standard deviation
across the three repeats.

## Results

| task   | model   |   roc_auc_mean |   roc_auc_std |   pr_auc_mean |   pr_auc_std |   f1_mean |   f1_std |   balanced_accuracy_mean |   balanced_accuracy_std |   precision_mean |   precision_std |   sensitivity_mean |   sensitivity_std |   specificity_mean |   specificity_std |   tn_mean |   tn_std |   fp_mean |   fp_std |   fn_mean |   fn_std |   tp_mean |   tp_std |   mae_mean |   mae_std |   rmse_mean |   rmse_std |   pearson_r_mean |   pearson_r_std |   spearman_rho_mean |   spearman_rho_std |   r2_mean |   r2_std |
|:-------|:--------|---------------:|--------------:|--------------:|-------------:|----------:|---------:|-------------------------:|------------------------:|-----------------:|----------------:|-------------------:|------------------:|-------------------:|------------------:|----------:|---------:|----------:|---------:|----------:|---------:|----------:|---------:|-----------:|----------:|------------:|-----------:|-----------------:|----------------:|--------------------:|-------------------:|----------:|---------:|
| GAD    | B0      |         0.4994 |        0.0000 |        0.1061 |       0.0000 |    0.0000 |   0.0000 |                   0.5000 |                  0.0000 |           0.0000 |          0.0000 |             0.0000 |            0.0000 |             1.0000 |            0.0000 |  968.0000 |   0.0000 |    0.0000 |   0.0000 |  115.0000 |   0.0000 |    0.0000 |   0.0000 |   nan      |  nan      |    nan      |   nan      |         nan      |        nan      |            nan      |           nan      |  nan      | nan      |
| GAD    | B1      |         0.8896 |        0.0030 |        0.4514 |       0.0107 |    0.5026 |   0.0121 |                   0.7457 |                  0.0073 |           0.4453 |          0.0131 |             0.5768 |            0.0133 |             0.9146 |            0.0036 |  885.3333 |   3.5119 |   82.6667 |   3.5119 |   48.6667 |   1.5275 |   66.3333 |   1.5275 |   nan      |  nan      |    nan      |   nan      |         nan      |        nan      |            nan      |           nan      |  nan      | nan      |
| GAD    | B2      |       nan      |      nan      |      nan      |     nan      |  nan      | nan      |                 nan      |                nan      |         nan      |        nan      |           nan      |          nan      |           nan      |          nan      |  nan      | nan      |  nan      | nan      |  nan      | nan      |  nan      | nan      |     2.4673 |    0.0101 |      3.3355 |     0.0082 |           0.6401 |          0.0033 |              0.6270 |             0.0052 |    0.3838 |   0.0030 |
| PHQ    | B0      |         0.4977 |        0.0000 |        0.2014 |       0.0000 |    0.0000 |   0.0000 |                   0.5000 |                  0.0000 |           0.0000 |          0.0000 |             0.0000 |            0.0000 |             1.0000 |            0.0000 |  864.0000 |   0.0000 |    0.0000 |   0.0000 |  219.0000 |   0.0000 |    0.0000 |   0.0000 |   nan      |  nan      |    nan      |   nan      |         nan      |        nan      |            nan      |           nan      |  nan      | nan      |
| PHQ    | B1      |         0.8392 |        0.0025 |        0.5818 |       0.0042 |    0.5750 |   0.0100 |                   0.7428 |                  0.0065 |           0.5332 |          0.0103 |             0.6240 |            0.0095 |             0.8615 |            0.0037 |  744.3333 |   3.2146 |  119.6667 |   3.2146 |   82.3333 |   2.0817 |  136.6667 |   2.0817 |   nan      |  nan      |    nan      |   nan      |         nan      |        nan      |            nan      |           nan      |  nan      | nan      |
| PHQ    | B2      |       nan      |      nan      |      nan      |     nan      |  nan      | nan      |                 nan      |                nan      |         nan      |        nan      |           nan      |          nan      |           nan      |          nan      |  nan      | nan      |  nan      | nan      |  nan      | nan      |  nan      | nan      |     2.4424 |    0.0031 |      3.1931 |     0.0021 |           0.6142 |          0.0016 |              0.5849 |             0.0008 |    0.3578 |   0.0008 |

## Important
- B0 and B1 are binary classification baselines.
- B2 predicts raw PHQ/GAD scores (regression).
- No lockbox evaluation was performed.
- No augmentation was applied.
