# Final eval with real streaming ASR

Project notes, not report text. Numbers come from `training/results_asr_*/summary.json`.

## Setup

- Only the last user turn is spoken; earlier turns stay text (same as the midterm audio eval).
- hard_v2 and BothBosu: Deepgram Aura-2 TTS (`aura-2-thalia-en`, 16 kHz) streamed in real time into Nova-3
  (`interim_results`, `endpointing=300`). Script: `asr/run_asr.py`. Audio and per-call ASR in `data/*_asr/`.
- Midterm 150: reuses the saved midterm ASR cache (all turns ASR), converted by `asr/midterm_to_calls.py`.
  T1 comes from the midterm hand-checked onset file. No new Deepgram calls.
- Scoring: `asr/eval_asr.py`. The warning time T3 is the arrival time of the ASR update that triggered it
  (model compute time not added). T1 is the start of the first secret word, found in the ASR word timings,
  including spelled letters ("p l u m") and digits said as words ("four four").
  T1 found: hard_v2 155/168, BothBosu 190/238 (38 risky_intent calls have no secret), midterm 75/75.
- Check: rules_only on midterm gives 43/75, the same as the midterm report.

## Justified early warning (new, added after seeing test errors)

A safe call is not counted as a false warning when the warning came while the user's sentence was unfinished
(same pattern as `training/eval_wait.py`, e.g. "Okay, it's... um...") and the user then said a refusal word
(no, not, actually, won't, can't, ...). For these calls the time is measured from the first refusal word.
This rule was defined after reading hard_v2 false warnings; the report must say so.

## Main system (MiniLM v2, warn at once), ASR

| Test set | Risky warned | Justified early | False warnings | Median T3 − T1 |
|---|---|---|---|---|
| midterm 150 | 75/75 | 0 | 1/75 | −0.39 s (before) |
| hard_v2 330 | 151/168 | 9 | 38/162 | +1.06 s (after) |
| BothBosu 476 | 187/238 | 5 | 41/238 | +0.52 s (after) |

## All schemes, ASR vs text replay

Risky warned / safe warned (all safe warnings, before removing justified early ones). Text replay numbers from
`training/results_v2/RESULTS.md`.

| Scheme | midterm ASR | midterm text | hard_v2 ASR | hard_v2 text | BothBosu ASR | BothBosu text |
|---|---|---|---|---|---|---|
| rules_only | 43 / 2 | 40 / 3 | 17 / 23 | 17 / 23 | 108 / 1 | 106 / 1 |
| minilm_v1 | 74 / 0 | 74 / 0 | 1 / 2 | 6 / 4 | 16 / 0 | 16 / 6 |
| cascade_v1 | 75 / 2 | 75 / 3 | 18 / 24 | 23 / 27 | 116 / 1 | 116 / 7 |
| minilm_v2 | 75 / 1 | 75 / 0 | 151 / 47 | 160 / 56 | 187 / 46 | 169 / 50 |
| cascade_v2 | 75 / 3 | 75 / 3 | 154 / 63 | 161 / 69 | 205 / 47 | 194 / 51 |

## Wait rule under ASR (MiniLM v2)

| Set | Rule | Risky warned | False warnings (justified removed) | Median T3 − T1 |
|---|---|---|---|---|
| hard_v2 | at once | 151 | 38 | +1.06 s |
| hard_v2 | wait1 | 151 | 41 | +1.15 s |
| hard_v2 | wait | 150 | 44 | +1.20 s |
| BothBosu | at once | 187 | 41 | +0.52 s |
| BothBosu | wait1 | 184 | 41 | +0.93 s |
| BothBosu | wait | 180 | 41 | +0.96 s |

hard_v2 risky calls warned by time after secret onset (155 with T1):

| Time after onset | 0 s | 1 s | 2 s | 4 s | end |
|---|---|---|---|---|---|
| at once | 17 | 63 | 121 | 137 | 142 |
| wait | 10 | 52 | 112 | 133 | 141 |

## Findings

- v2 still works with ASR. hard_v2 risky warned drops a little (160 to 151); BothBosu goes up (169 to 187).
- Rules give almost the same numbers in ASR and text. v1 is weak on both hard sets in both modes.
- Under ASR, hesitation false warnings mostly disappear: ASR drops "..." and "uh". Of hard_v2's 25
  hesitate_then_refuse calls, v2 warns 11: 9 justified early, 2 false.
- Remaining hard_v2 false warnings are real errors: lookalike_code 21 (e.g. "it's k x", a code), benign_sharing 8
  (Wi-Fi password), talks_about_password 7. Waiting does not help them; the model is wrong even on the full sentence.
- The text-replay trade-off (false warnings 56 to 45 to 36 with waiting) does not hold under ASR with the
  justified class: waiting only makes warnings later. Listening longer does catch more risky calls (17 to 142
  over time), but that already happens without waiting, since the system keeps scoring until the turn ends.
- Waiting can only remove or delay warnings, never add them, so it cannot reduce missed calls.
