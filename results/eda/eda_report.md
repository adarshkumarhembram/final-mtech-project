# Stage 2: Exploratory Data Analysis

## Dataset
- Students: 1275
- Utterances: 9417
- Tokenizer: bert-base-chinese

## Character length
- Mean: 331.82
- Median: 220.00
- Minimum: 30
- Maximum: 3975

## BERT token length
- Mean: 326.80
- Median: 212.00
- Minimum: 26
- Maximum: 3969

## Truncation analysis
- Max length 96: 83.76% records truncated; mean retained token fraction 50.96%
- Max length 128: 72.47% records truncated; mean retained token fraction 60.94%
- Max length 256: 43.22% records truncated; mean retained token fraction 81.63%
- Max length 512: 18.35% records truncated; mean retained token fraction 93.86%

## Binary class distribution
- PHQ negative: 1017
- PHQ positive: 258
- GAD negative: 1139
- GAD positive: 136

## Severity distribution
- PHQ 0-4: 436
- PHQ 5-9: 581
- PHQ >=10: 258
- GAD 0-4: 883
- GAD 5-9: 256
- GAD >=10: 136

## Most common utterances

See `common_utterances.csv` for the top 100 normalized utterances.

## Outputs
- student_token_lengths.csv
- common_utterances.csv
- binary_class_distribution.csv
- severity_distribution.csv
- character_length_distribution.png
- token_length_distribution.png
- binary_class_distribution.png
- severity_distribution.png
