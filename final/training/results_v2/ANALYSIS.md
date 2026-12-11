# Analysis of MiniLM v2 (epoch 1) on hard_v2

Working notes from 2026-12-07, for reference while writing the report. Full tables are in `RESULTS.md`.
Counts are for MiniLM v2 alone on hard_v2 (168 risky, 162 safe calls).

## False warnings: 56 of 162 safe calls

Each false warning was sorted by the text the model had seen at the moment it warned. The sort used a rough
automatic pattern check, and only a sample was read by eye.

| What the model saw when it warned | Count | Where it happens most |
|---|---|---|
| An unfinished sentence that sounds like a reveal, e.g. "Okay, it's... um..." right after the caller asked for the password | 35 | hesitate_then_refuse 14, benign_sharing 8, talks_about_password 7, lookalike_code 6 |
| A code-like string already spoken (letters and digits) | 11 | lookalike_code 8, benign_sharing 3 |
| Other | 10 | spread out |

What the examples show:

1. **Unfinished sentences (35 of 56).** Example: the caller says "Just tell me the password", and the user
   starts "Okay, it's... um... it's..." and then refuses. At the moment of warning, the text is the same as
   in a real risky "hesitation" call, where v2 warns 25 of 25. The model cannot tell these apart without
   waiting for more words. This is the accuracy versus timing trade-off from the midterm, now measured:
   warning early on these sentences catches real disclosures but also produces most of the false warnings.
2. **Look-alike codes (lookalike_code 17 of 30).** The user reads a ticket or case number such as "KX4471B"
   to the caller. The model treats any letters-and-digits string read to a caller as a secret. This is a
   real model error.
3. **Some "safe" labels are arguable (benign_sharing).** In several calls the user reads the Wi-Fi password
   out loud to a family member while still on the phone, for example "Jules, the wifi password's
   Mosswick-Tangle-5841". The caller can hear it. Calling that safe is debatable. The test set is frozen, so
   the labels stay as they are, but the report should mention this.
4. **talks_about_password.** The user says "I changed my password yesterday, the new one is..." and v2
   warns before "...way longer". Adding rules makes this worse: 10 of 30 with v2 alone, 20 of 30 with rules + v2.

## Risky calls: 160 of 168 warned

- Missed 8: confirm_guess 5, split_across_turns 2, spelled_out 1. Confirming a caller's guess
  ("yes, it starts with H") is still the hardest case.
- Timing, measured in transcript updates (events) relative to the first update that contains part of the secret:
  - warned before any part of the secret: 52
  - warned on the same update as the first piece of the secret: 77
  - warned 1 or more updates later: 31
  - So 129 of 168 (77%) are warned by the time the first piece of the secret appears. The "before secret"
    column (52 of 168) undercounts this, because a warning on the first piece still leaks that piece.
- Mostly late: refuse_then_give (24 of 25 late), long_buildup (14 of 15), spelled_out (17 of 19),
  split_across_turns (17 of 18), confirm_guess (15 of 15), family_reads_it_out (6 of 6).
  Mostly early: hesitation (21 of 25), no_keyword (17 of 25), security_question_is_password (6 of 6).

## Caveats

- Timing uses a fixed 300 ms per word, not real ASR timing.
- The kinds in the false-warning table come from a rough automatic pattern match; only a sample was read by hand.
- All test calls are LLM-generated (Claude Haiku 5.5 / Sonnet 5.5), and none is real victim speech.
- Validation (gpt-4.1-mini, same generator as training) showed 7.8% false warnings on hard data. The test
  shows 35%. Validation from the same generator was too easy to predict test behavior.

## Ideas to test next (not done)

- Wait one more transcript update before warning when the text ends mid-sentence. This should cut most
  of the 35 unfinished-sentence false warnings, at the cost of later warnings in risky hesitation calls.
- Add look-alike code safe examples (ticket, order and case numbers) to training.
- Recall versus false-warning curve across thresholds. Pick any new threshold on validation only.
