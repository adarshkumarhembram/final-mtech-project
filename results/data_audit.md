# Stage 1 Data Audit

## Dataset
- Total students: 1275
- SHA-256: `fd16506254e5f397acf70696f8e3552512ebbdfe63ad4ce392f7f960d6f0608f`
- One row per student
- Unicode NFKC normalization applied
- Short answers retained
- No synthetic records

## Utterance count
- Minimum: 4
- Maximum: 10
- Distribution: {8: 395, 7: 789, 9: 63, 6: 19, 4: 2, 10: 2, 5: 5}

## Text length statistics
- Mean: 331.816
- Median: 220.0
- Minimum: 30
- Maximum: 3975
- Percentage >96: 85.25%
- Percentage >128: 74.67%
- Percentage >256: 43.69%
- Percentage >512: 18.67%

## Labels
- PHQ binary: {0: 1017, 1: 258}
- GAD binary: {0: 1139, 1: 136}
- PHQ severity: {1: 581, 0: 436, 2: 258}
- GAD severity: {0: 883, 1: 256, 2: 136}

## Duplicate audit
- Exact duplicate groups: 0
- Near duplicate pairs: 0
- Near duplicate detection: character TF-IDF 2-5 grams
- Duplicate candidates are retained for manual review

## Data splits
- Development students: 1083
- Lockbox students: 192
- Lockbox: 15%, random_state=0
- Development: 5-fold cross-validation, 3 repeats
- Student-level split; no student overlap
- No augmentation performed

## Reproducibility
- Split IDs saved in data/processed/splits.json
- Preprocessing must be fitted only on training folds
- Augmentation, if used later, must be training-fold-only
