# Raw JSON Schema and Character-Length Verification

- Source file: `data\raw\wav_select.json`
- SHA-256: `fd16506254e5f397acf70696f8e3552512ebbdfe63ad4ce392f7f960d6f0608f`
- Top-level JSON: array (1,275 records)
- Unique student IDs: 1,275 / 1,275
- Duplicate student IDs: 0
- Required-key/schema errors: 0
- Missing values: None
- Empty transcript utterances after normalization: 0

## Utterances per student

| Utterances | Students |
|---:|---:|
| 4 | 2 |
| 5 | 5 |
| 6 | 19 |
| 7 | 789 |
| 8 | 395 |
| 9 | 63 |
| 10 | 2 |

**Note:** The source does not contain exactly 7–9 utterances for every student. All records are retained; counts outside 7–9 are reported rather than dropped.

## Concatenated text length (characters)

| Statistic | Characters |
|---|---:|
| Mean | 331.816 |
| Median | 220 |
| Minimum | 30 |
| Maximum | 3975 |

## Character truncation thresholds

| Limit | Records longer than limit | Percentage longer | Percentage at or below |
|---:|---:|---:|---:|
| 96 | 1,087 | 85.25% | 14.75% |
| 128 | 952 | 74.67% | 25.33% |
| 256 | 557 | 43.69% | 56.31% |
| 512 | 238 | 18.67% | 81.33% |

## Verification result

- Schema and required nested fields: PASS
- Missing student IDs, PHQ/GAD scores, audio objects or transcript values: NONE FOUND
- Unique student IDs: PASS
- Short answers are retained; no minimum text-length filter is applied.
- Character lengths use NFKC normalization, removal of Unicode control/format/surrogate characters, and whitespace collapse, matching the Stage 1 cleaning protocol.
