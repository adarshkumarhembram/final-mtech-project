# Student-level Bootstrap Confidence Intervals

- Bootstrap samples: 1000
- Random seed: 42
- Resampling unit: student ID
- CI method: percentile 95% interval
- Repeat-level metrics averaged within each bootstrap sample

| task   | model   | metric            |   bootstrap_mean |   CI_95_lower |   CI_95_upper |   valid_bootstraps |
|:-------|:--------|:------------------|-----------------:|--------------:|--------------:|-------------------:|
| GAD    | B0      | ROC_AUC           |           0.4992 |        0.4723 |        0.5264 |               1000 |
| GAD    | B0      | PR_AUC            |           0.1069 |        0.0882 |        0.1269 |               1000 |
| GAD    | B0      | F1                |           0.0000 |        0.0000 |        0.0000 |               1000 |
| GAD    | B0      | balanced_accuracy |           0.5000 |        0.5000 |        0.5000 |               1000 |
| GAD    | B0      | precision         |           0.0000 |        0.0000 |        0.0000 |               1000 |
| GAD    | B0      | sensitivity       |           0.0000 |        0.0000 |        0.0000 |               1000 |
| GAD    | B0      | specificity       |           1.0000 |        1.0000 |        1.0000 |               1000 |
| GAD    | B1      | ROC_AUC           |           0.8893 |        0.8620 |        0.9136 |               1000 |
| GAD    | B1      | PR_AUC            |           0.4570 |        0.3699 |        0.5464 |               1000 |
| GAD    | B1      | F1                |           0.5017 |        0.4285 |        0.5670 |               1000 |
| GAD    | B1      | balanced_accuracy |           0.7455 |        0.7034 |        0.7883 |               1000 |
| GAD    | B1      | precision         |           0.4456 |        0.3686 |        0.5227 |               1000 |
| GAD    | B1      | sensitivity       |           0.5764 |        0.4941 |        0.6581 |               1000 |
| GAD    | B1      | specificity       |           0.9146 |        0.8974 |        0.9304 |               1000 |
| GAD    | B2      | MAE               |           2.4676 |        2.3442 |        2.6100 |               1000 |
| GAD    | B2      | RMSE              |           3.3341 |        3.1306 |        3.5560 |               1000 |
| GAD    | B2      | Pearson           |           0.6400 |        0.6024 |        0.6775 |               1000 |
| GAD    | B2      | Spearman          |           0.6265 |        0.5890 |        0.6653 |               1000 |
| GAD    | B2      | R2                |           0.3830 |        0.3463 |        0.4172 |               1000 |
| PHQ    | B0      | ROC_AUC           |           0.4974 |        0.4750 |        0.5182 |               1000 |
| PHQ    | B0      | PR_AUC            |           0.2014 |        0.1774 |        0.2280 |               1000 |
| PHQ    | B0      | F1                |           0.0000 |        0.0000 |        0.0000 |               1000 |
| PHQ    | B0      | balanced_accuracy |           0.5000 |        0.5000 |        0.5000 |               1000 |
| PHQ    | B0      | precision         |           0.0000 |        0.0000 |        0.0000 |               1000 |
| PHQ    | B0      | sensitivity       |           0.0000 |        0.0000 |        0.0000 |               1000 |
| PHQ    | B0      | specificity       |           1.0000 |        1.0000 |        1.0000 |               1000 |
| PHQ    | B1      | ROC_AUC           |           0.8395 |        0.8106 |        0.8668 |               1000 |
| PHQ    | B1      | PR_AUC            |           0.5847 |        0.5112 |        0.6510 |               1000 |
| PHQ    | B1      | F1                |           0.5749 |        0.5228 |        0.6239 |               1000 |
| PHQ    | B1      | balanced_accuracy |           0.7428 |        0.7103 |        0.7752 |               1000 |
| PHQ    | B1      | precision         |           0.5334 |        0.4755 |        0.5909 |               1000 |
| PHQ    | B1      | sensitivity       |           0.6244 |        0.5647 |        0.6849 |               1000 |
| PHQ    | B1      | specificity       |           0.8613 |        0.8399 |        0.8828 |               1000 |
| PHQ    | B2      | MAE               |           2.4446 |        2.3329 |        2.5661 |               1000 |
| PHQ    | B2      | RMSE              |           3.1928 |        3.0129 |        3.3858 |               1000 |
| PHQ    | B2      | Pearson           |           0.6144 |        0.5775 |        0.6503 |               1000 |
| PHQ    | B2      | Spearman          |           0.5843 |        0.5396 |        0.6236 |               1000 |
| PHQ    | B2      | R2                |           0.3573 |        0.3213 |        0.3915 |               1000 |
