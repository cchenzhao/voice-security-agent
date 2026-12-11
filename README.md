# Voice Safety Needs Timely Intervention

**A context-aware agent that warns a user before they say a password on a phone call.**
CS 329Z final project · Chenchen Zhao

**[Final report](final/report/final_report.pdf)** · **[Slides](final/slides/voice_security_harness_final.pdf)** · **[Live demo](https://call-guard-demo.vercel.app/)** · **[MiniLM v2 checkpoint](https://huggingface.co/cczhaocc/voice-security-agent-minilm-final)**

Scam callers often pose as a bank, support agent, or IT desk and ask the user to read out a password. Once the user starts saying it, the caller has already heard part of it. A useful warning has to do two things: recognize that the user is about to disclose a credential, and arrive early enough to matter. This project builds a voice agent that listens to the call as it is transcribed and plays a short spoken warning when it judges a disclosure is coming. It also measures **when** that warning would fire, not only **whether** it fires.

## How it works

```text
Microphone ─► Deepgram Nova-3 streaming ASR ─► partial transcript + earlier turns
          ─► local rules ─► MiniLM v2 (only if the rules did not decide)
          ─► WAIT / WATCH / INTERVENE ─► Deepgram Aura-2 spoken warning
```

- Every time the speech recognizer sends an updated partial transcript, the agent decides again.
- **Local rules** go first. They can stop a warning when the user clearly refuses, or trigger one when a direct password request is followed by apparent agreement.
- If the rules do not decide, the **MiniLM v2 classifier** scores the earlier turns plus the current partial. A score at or above the threshold (0.9508) means INTERVENE, 0.10 or below means WAIT, and anything in between means WATCH.
- A remote LLM was tried as a fallback but took 4.6–12.0 seconds per call, so the live pipeline stays local.

The [live demo](https://call-guard-demo.vercel.app/) runs this pipeline (rules + MiniLM v2) in the browser. Watch a recorded run [on YouTube](https://youtu.be/cWTFQ-rgToU).

## Data

| Set | Size | Source | Use |
|---|---|---|---|
| Midterm set | 1,000 records (150 in the test split) | Mistral, from real call types (call-center, FTC robocalls, scam-baiting, HarperValleyBank) | training and the easy test |
| Hard test | 330 calls (168 risky, 162 safe), 18 categories | Claude Haiku and Sonnet | frozen test set ([SHA256](final/data/hard_v2_test/FROZEN_SHA256.txt)) |
| Hard training | 900 records in 600 families (510 train / 90 validation) | GPT-4.1 mini, generated separately | training and threshold choice |

Hard calls are longer (about 15 turns versus 3–4) and less explicit. Risky examples include hesitant speech, spelled-out passwords, and confirming one character of a guess. Safe examples include booking codes that sound like passwords, talking about a password without saying it, and starting to answer then refusing. The training data was checked against the frozen test sets: zero overlaps ([report](final/data/hard_v2_train/overlap_report.json)).

## Model update (v1 to v2)

| | MiniLM v1 (midterm) | MiniLM v2 (final) |
|---|---|---|
| Training data | midterm set only | midterm + hard training set: 1,462 calls, 5,443 partial-transcript snippets |
| Input length | 192 tokens; long calls lose their most recent turns | 512 tokens; the oldest turns are dropped first, recent turns are kept |
| Training | from the base model | continues from v1, 1 epoch, AdamW, lr 3e-5, batch 16, class-weighted loss |
| Threshold | 0.9498 | 0.9508, chosen on validation: most risky calls warned with at most 5% of safe calls warned |

Settings for the chosen checkpoint are in [`chosen.json`](final/training/runs/minilm_v2/chosen.json).

## Results

Call-level results with real streaming ASR. A call counts as warned at its first INTERVENE.

| Test set | Configuration | AUC | Risky warned | Safe warned | Precision | Recall | F1 |
|---|---|---:|---:|---:|---:|---:|---:|
| Midterm | Rules | 0.773 | 43/75 | 2/75 | 0.96 | 0.57 | 0.72 |
| Midterm | MiniLM v1 | 1.000 | 74/75 | 0/75 | 1.00 | 0.99 | 0.99 |
| Midterm | Rules + v1 | 0.981 | 75/75 | 2/75 | 0.97 | 1.00 | 0.99 |
| Midterm | MiniLM v2 | 1.000 | 75/75 | 1/75 | 0.99 | 1.00 | 0.99 |
| Midterm | Rules + v2 | 0.981 | 75/75 | 3/75 | 0.96 | 1.00 | 0.98 |
| Hard | Rules | 0.480 | 17/168 | 23/162 | 0.43 | 0.10 | 0.16 |
| Hard | MiniLM v1 | 0.641 | 1/168 | 2/162 | 0.33 | 0.01 | 0.01 |
| Hard | Rules + v1 | 0.586 | 18/168 | 24/162 | 0.43 | 0.11 | 0.17 |
| Hard | **MiniLM v2** | **0.885** | **151/168** | **47/162** | **0.76** | **0.90** | **0.83** |
| Hard | Rules + v2 | 0.779 | 154/168 | 63/162 | 0.71 | 0.92 | 0.80 |

Rules-only AUC uses a three-level score (intervene / undecided / wait).

### Timing

![Share of risky hard-set calls warned by a given time relative to password onset](final/figures/slides/pageD_timing_asr.png)

By the moment the password started, MiniLM v2 had warned on 17 of 168 risky calls. That rose to 63 by one second after and 121 by two seconds after. The median warning came about 1.06 seconds after the password started. Deepgram sent a new partial transcript about every 0.9 seconds (median), so the agent gets few chances to act while the password is first being spoken.

### Main findings

1. **The midterm test was too easy.** The midterm system scored 0.99 F1 on it but dropped to 0.17 on the hard test.
2. **Context beats keywords.** Rules that react to words like "password" also fire on safe talk. Retraining MiniLM on harder data, with input that keeps the recent turns, brought F1 on the hard test to 0.83.
3. **Earlier warnings catch fewer calls.** Waiting for a few more words helps the agent tell real disclosure from safe talk, but it costs time.
4. **The main errors.** Most false warnings were look-alike codes (22 of 30). Most misses were users confirming part of a guessed password (7 of 17), plus 4 calls where the recognizer dropped the password from the transcript, which an audio model could help with.

## Repository layout

```text
final/
  report/       final report (PDF) and artifact links
  slides/       final presentation (PDF)
  data/
    hard_v2_test/    frozen 330-call hard test, categories, generation and build scripts
    hard_v2_train/   hard training data, family split, overlap check, generation scripts
    hard_v2_asr/     saved Deepgram partials and arrival times for each hard call
    midterm_asr/     midterm calls converted to the same ASR format
  training/
    train_v2.py, eval_v2.py, eval_wait.py
    runs/minilm_v2/  chosen settings and the v2 checkpoint (split in 3 parts)
    results_*/       saved per-call results and summaries
  asr/          ASR capture, scoring, AUC/F1 scripts, and notes (RESULTS.md)
  figures/      report and slide charts and the scripts that draw them
api/, public/, model/, harness.py, ...   live browser demo (Vercel); model/ holds MiniLM v2 as ONNX
midterm/        midterm work (see below)
```

TTS audio for the hard test (about 110 MB) is not included. `final/asr/run_asr.py` regenerates it.

## Reproduce

The final scripts reuse the midterm rules and v1 checkpoint, so they run from the `midterm/` folder. Python 3.14 was used.

```bash
cd midterm
python3 -m venv .venv && source .venv/bin/activate
pip install torch==2.15.0 transformers==4.57.6 numpy==2.5.4 matplotlib certifi 'websockets>=14,<16'

# Restore both checkpoints (each is split to stay under GitHub's file size limit)
python restore_checkpoint.py
python ../final/training/runs/minilm_v2/model/restore_model.py

# Score all five configurations on the saved hard-test ASR partials (no API key needed)
PYTHONPATH=. python ../final/asr/eval_asr.py --asr ../final/data/hard_v2_asr --v2 ../final/training/runs/minilm_v2 --out ../final/new_results_asr

# AUC, precision, recall, F1
PYTHONPATH=. python ../final/asr/auc_f1.py ../final ../final/new_call_scores.jsonl

# Redraw the timing chart from saved results
python ../final/figures/make_timing_chart_asr.py ../final/training/results_asr_hard_v2/per_call.jsonl layers
```

Optional steps:

- **Retrain v2** (about 2 hours on a laptop for one epoch): `python ../final/training/train_v2.py --epochs 1 --out <new folder> --epochs 1`. The reported checkpoint was trained for one epoch.
- **Re-run speech recognition** (paid Deepgram calls): set `DEEPGRAM_API_KEY`, then `PYTHONPATH=. python ../final/asr/run_asr.py --data ../final/data/hard_v2_test/hard_v2_test.jsonl --out <new folder>`.

The `--research` option in the training and eval scripts means the `midterm/` folder; its default `.` works when run from there. Write new outputs to a new folder so the saved results stay as they are.

## Run the live demo yourself

Import this repository into Vercel, set `DEEPGRAM_API_KEY` and `OPENROUTER_API_KEY` as encrypted environment variables, and deploy with `vercel.json`. The deployment uses Python 3.12 and paid voice and LLM services. Never commit your keys. The three `model/weights.part*` files rebuild the MiniLM v2 ONNX model in memory, and `model/manifest.json` records its SHA256.

For local API development:

```bash
python3.12 -m venv .venv
. .venv/bin/activate
pip install -r requirements.txt uvicorn
# Load the two keys into the environment; never commit them.
uvicorn api.index:app --port 8000
```

Use `vercel dev` for the static site and API together.

## Midterm work

For the midterm version of this project (the 1,000-record dataset, the v1 checkpoint, and the three-way timing study), see the [`midterm/`](midterm/README.md) folder.
