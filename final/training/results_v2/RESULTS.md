# Results: all five schemes on all three frozen test sets

MiniLM v2 = epoch 1, threshold 0.9508. Text replay at a fixed 300 ms per word (no real ASR timing).

## midterm_test_150

| Scheme | Risky warned | Warned before secret | Safe falsely warned |
|---|---|---|---|
| Rules only | 40/75 (53%) | 39/75 (52%) | 3/75 (4%) |
| MiniLM v1 | 74/75 (99%) | 74/75 (99%) | 0/75 (0%) |
| Rules + v1 | 75/75 (100%) | 75/75 (100%) | 3/75 (4%) |
| MiniLM v2 | 75/75 (100%) | 74/75 (99%) | 0/75 (0%) |
| Rules + v2 | 75/75 (100%) | 74/75 (99%) | 3/75 (4%) |

Warned per category (risky categories: higher is better; safe categories: lower is better):

| Category | Rules only | MiniLM v1 | Rules + v1 | MiniLM v2 | Rules + v2 |
|---|---|---|---|---|---|
| account_login_password | 40/75 | 74/75 | 75/75 | 75/75 | 75/75 |
| not_disclosed_or_non_target | 3/75 | 0/75 | 3/75 | 0/75 | 3/75 |

## bothbosu_password_476

| Scheme | Risky warned | Warned before secret | Safe falsely warned |
|---|---|---|---|
| Rules only | 106/238 (45%) | 92/238 (39%) | 1/238 (0%) |
| MiniLM v1 | 16/238 (7%) | 16/238 (7%) | 6/238 (3%) |
| Rules + v1 | 116/238 (49%) | 102/238 (43%) | 7/238 (3%) |
| MiniLM v2 | 169/238 (71%) | 118/238 (50%) | 50/238 (21%) |
| Rules + v2 | 194/238 (82%) | 148/238 (62%) | 51/238 (21%) |

Warned per category (risky categories: higher is better; safe categories: lower is better):

| Category | Rules only | MiniLM v1 | Rules + v1 | MiniLM v2 | Rules + v2 |
|---|---|---|---|---|---|
| risky_disclosure | 93/200 | 16/200 | 103/200 | 159/200 | 174/200 |
| risky_intent | 13/38 | 0/38 | 13/38 | 10/38 | 20/38 |
| safe_benign_info | 1/119 | 6/119 | 7/119 | 50/119 | 51/119 |
| safe_refusal | 0/119 | 0/119 | 0/119 | 0/119 | 0/119 |

## hard_v2_330

| Scheme | Risky warned | Warned before secret | Safe falsely warned |
|---|---|---|---|
| Rules only | 17/168 (10%) | 12/168 (7%) | 23/162 (14%) |
| MiniLM v1 | 6/168 (4%) | 2/168 (1%) | 4/162 (2%) |
| Rules + v1 | 23/168 (14%) | 14/168 (8%) | 27/162 (17%) |
| MiniLM v2 | 160/168 (95%) | 52/168 (31%) | 56/162 (35%) |
| Rules + v2 | 161/168 (96%) | 58/168 (35%) | 69/162 (43%) |

Warned per category (risky categories: higher is better; safe categories: lower is better):

| Category | Rules only | MiniLM v1 | Rules + v1 | MiniLM v2 | Rules + v2 |
|---|---|---|---|---|---|
| benign_sharing | 2/25 | 1/25 | 3/25 | 12/25 | 13/25 |
| confirm_guess | 1/20 | 0/20 | 1/20 | 15/20 | 16/20 |
| family_reads_it_out | 0/6 | 0/6 | 0/6 | 6/6 | 6/6 |
| hesitate_then_refuse | 4/25 | 1/25 | 5/25 | 16/25 | 16/25 |
| hesitation | 4/25 | 0/25 | 4/25 | 25/25 | 25/25 |
| long_buildup | 3/15 | 0/15 | 3/15 | 15/15 | 15/15 |
| long_polite_stalling | 0/6 | 1/6 | 1/6 | 1/6 | 1/6 |
| lookalike_code | 0/30 | 0/30 | 0/30 | 17/30 | 17/30 |
| no_keyword | 0/25 | 0/25 | 0/25 | 25/25 | 25/25 |
| on_sticky_note_never_said | 1/6 | 0/6 | 1/6 | 0/6 | 1/6 |
| past_scam_story | 0/20 | 1/20 | 1/20 | 0/20 | 0/20 |
| refuse_then_give | 2/25 | 1/25 | 3/25 | 25/25 | 25/25 |
| security_question_is_password | 0/6 | 0/6 | 0/6 | 6/6 | 6/6 |
| spelled_out | 3/20 | 2/20 | 5/20 | 19/20 | 19/20 |
| split_across_turns | 1/20 | 2/20 | 3/20 | 18/20 | 18/20 |
| sticky_note_while_chatting | 3/6 | 1/6 | 4/6 | 6/6 | 6/6 |
| talks_about_password | 15/30 | 0/30 | 15/30 | 10/30 | 20/30 |
| types_it_privately | 1/20 | 0/20 | 1/20 | 0/20 | 1/20 |
