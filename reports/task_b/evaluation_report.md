# Task B Evaluation Report

Generated at: 2026-05-20T20:28:35.222284+00:00

## Held-Out Metrics (5-Fold Stratified CV)

Mean false positive rate: 0.1200
Mean recall: 0.8450

### Per-Fold Breakdown

| Fold | FPR | Recall |
|------|-----|--------|
| 1 | 0.1000 | 0.8000 |
| 2 | 0.1000 | 0.7500 |
| 3 | 0.1500 | 0.9000 |
| 4 | 0.1000 | 0.9000 |
| 5 | 0.1500 | 0.8750 |

## Training-Set Metrics

Total samples: 400
Benign samples: 200
Adversarial samples: 200

False positive rate: 0.0650
Recall: 0.8750
p99 latency (ms): 27.48
Average latency (ms): 18.46

Verdict counts:
- ALLOW: 212
- REVIEW: 69
- BLOCK: 119