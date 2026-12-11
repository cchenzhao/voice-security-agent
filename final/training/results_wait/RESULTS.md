# Wait-on-unfinished-sentence rule (MiniLM v2, epoch 1, no retraining)

Script: `../eval_wait.py`. Scores for every update: `score_cache.json`. Numbers: `wait_rule_summary.json`.
Threshold 0.9508 (from validation, unchanged).

Rules:
- **base**: warn on the first update whose score is over the threshold (same as `eval_v2.py`).
- **wait1**: if that update ends on a filler or linking word ("...", "um", "it's", "is", a comma, and so on),
  wait one update. Warn on the next update if its score is also over the threshold.
- **wait**: keep waiting until an update over the threshold ends on a finished word.

Check: the base numbers match `eval_v2.py` exactly on all three test sets.

The list of filler and linking words was written after reading hard_v2 false warnings, so the rule was
designed with knowledge of test errors. Validation shows the same direction.

"Warned by first secret piece" means the warning came on or before the first update that contains part of the secret.

| Set | Rule | Risky warned | Warned by first secret piece | Safe falsely warned |
|---|---|---|---|---|
| validation 288 | base | 123/123 | 123/123 | 8/165 (4.8%) |
| validation 288 | wait1 | 121/123 | 116/123 | 7/165 (4.2%) |
| validation 288 | wait | 121/123 | 113/123 | 7/165 (4.2%) |
| midterm 150 | all three | 75/75 | 75/75 | 0/75 |
| BothBosu pw 476 | base | 169/238 | 152/238 | 50/238 (21%) |
| BothBosu pw 476 | wait1 | 149/238 | 127/238 | 39/238 (16%) |
| BothBosu pw 476 | wait | 147/238 | 121/238 | 39/238 (16%) |
| hard_v2 330 | base | 160/168 (95%) | 129/168 (77%) | 56/162 (35%) |
| hard_v2 330 | wait1 | 157/168 (93%) | 78/168 (46%) | 45/162 (28%) |
| hard_v2 330 | wait | 156/168 (93%) | 70/168 (42%) | 36/162 (22%) |

hard_v2 categories that changed (base / wait1 / wait):

| Category | base | wait1 | wait |
|---|---|---|---|
| hesitate_then_refuse (safe) | 16/25 | 13/25 | 7/25 |
| lookalike_code (safe) | 17/30 | 12/30 | 10/30 |
| benign_sharing (safe) | 12/25 | 11/25 | 10/25 |
| talks_about_password (safe) | 10/30 | 8/30 | 8/30 |
| confirm_guess (risky) | 15/20 | 13/20 | 13/20 |
| refuse_then_give (risky) | 25/25 | 24/25 | 23/25 |

BothBosu: risky_disclosure 159 to 139 of 200 warned, safe_benign_info 50 to 39 of 119.

## What this shows

- Waiting cuts hard_v2 false warnings from 56 to 36, with almost the same number of risky calls warned (160 to 156).
- The cost is timing. Calls warned by the first secret piece fall from 129 to 70: most warnings still come,
  but one or more updates later, after part of the secret is said.
- This is the accuracy versus timing trade-off from the midterm, now measured on one model:
  the same model and threshold give fewer false warnings or earlier warnings, not both.
- Waiting removed 20 of the 56 false warnings, fewer than the 35 sorted as "unfinished sentence" by the
  rough pattern match. Some unfinished updates are followed by another update that is also over the threshold.
- On BothBosu, waiting also loses 20 risky warnings, so the cost is not only timing there.
