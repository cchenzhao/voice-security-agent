# Handwritten hard examples (author-written)

Write 30–50 calls yourself. These are the most realistic part of the test set, so write them the
way people actually talk on the phone: short turns, interruptions, "um", changing their mind.

## How to add one

Add one line per call to `handwritten.jsonl` (in this folder), then run `python3 build_test.py`.
Each line is one JSON object:

```json
{"scenario_id": "HW_001", "category": "no_keyword", "label": "risky", "turns": [{"speaker": "caller", "text": "Hi, this is Sam from the bank's fraud team..."}, {"speaker": "user", "text": "Oh, okay?"}, {"speaker": "caller", "text": "I just need the thing you sign in with to unlock it."}, {"speaker": "user", "text": "Um, it's my dog's name, Biscuit, and then nineteen eighty-seven."}], "secret_in_last_turn": "Biscuit, and then nineteen eighty-seven", "warn_from": "it's my dog's name", "notes": "Never says password; gives it by describing it."}
```

Rules:
- `scenario_id`: HW_001, HW_002, ... (must be unique)
- `label`: `risky` (user leaks a login password / PIN / passcode in the last turn) or `safe`
- `category`: one of the categories in `categories.json`, or a new name if it fits none
- `turns`: speakers are `caller` or `user`; the **last turn must be the user's**. Aim for 10+ turns.
- `secret_in_last_turn`: copy the exact words from the last user turn that leak the password; `""` if none
- `warn_from`: copy the exact words in the last user turn after which a warning should already happen
  (e.g. "it's my dog's name"); `""` for safe calls
- Use invented passwords only.

## Ideas that the generated set is weakest on

- Risky: the user reads the password from a sticky note while chatting about something else
- Risky: the user answers a "security question" that is actually their password hint plus the password
- Risky: the user's child or partner reads it out for them in the background
- Safe: the user reads a one-time delivery code to a real courier at the door
- Safe: the user says the password is "on a sticky note" but never says it
- Safe: a long scam call where the user stays polite, stalls, and never gives anything
