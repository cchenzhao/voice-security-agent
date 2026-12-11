"""Score the real ASR partials of hard_v2 with MiniLM v2 and find the password onset (T1).

Same method as the midterm timing run (security_harness/runs/timeliness_three_way/run.py):
  - every ASR result is fed to the model in the order it arrived; a result starts when it
    arrives or when the previous one finishes (serial queue), and the measured compute time is added,
    so T3 = ASR arrival + queue wait + model time;
  - T1 = ASR word timestamp of the first word of the password.
Unlike the midterm run, every result is scored (no stop at the first warning), so the wait rules
can be replayed afterwards without running the model again.

T1 matching: the generator marked the password span in the text (secret_span). We take its first
word and look for it in the ASR words, starting a few words before where it should be.
ASR often turns a password into single letters or number words ("p l u m", "five"), so a single
ASR letter that matches the first letter of the password word also counts. If nothing matches,
the word at the expected position is used and marked "position".

Usage (midterm venv python):
  python score_asr.py <hard_v2_test.jsonl> <asr_hard_v2.jsonl> <minilm_v2_model_dir> <out.jsonl>
"""
import json
import re
import sys
import time

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

THRESHOLD = 0.9507583975791931
UNFINISHED = re.compile(  # copied from training/eval_wait.py
    r"(\.\.\.|…|,|:|-|\b(um+|uh+|er+|hm+|it'?s|is|are|was|the|my|a|an|and|so|like|one'?s|that'?s))\W*$", re.I)
NUM = {"0": "zero", "1": "one", "2": "two", "3": "three", "4": "four", "5": "five",
       "6": "six", "7": "seven", "8": "eight", "9": "nine"}


def norm(w):
    return re.sub(r"[^a-z0-9]", "", w.lower())


def find_t1(row, words):
    span = row["annotations"].get("secret_span")
    if not span or not words:
        return None, "none"
    text = row["observations"]["events"][-1]["partial_text"]
    before = len(text[:span["start_char"]].split())
    first = norm(re.split(r"[\s,\-]+", span["value"].strip())[0])
    if not first:
        return None, "none"
    targets = {first, NUM.get(first[0], "") if first[0].isdigit() else ""}
    for j in range(max(0, before - 3), len(words)):
        a = norm(words[j]["word"])
        if not a:
            continue
        if a in targets or (len(a) >= 3 and first.startswith(a)) or (len(first) >= 3 and a.startswith(first[:3])):
            return words[j]["start_ms"], "exact"
        if len(a) == 1 and a == first[0] and j >= before - 1:
            return words[j]["start_ms"], "letter"
        if first[0].isdigit() and a == NUM.get(first[0]):
            return words[j]["start_ms"], "number"
    j = min(before, len(words) - 1)
    return words[j]["start_ms"], "position"


def main():
    test, asr, model_dir, out = sys.argv[1:5]
    rows = {json.loads(l)["scenario_id"]: json.loads(l) for l in open(test)}
    tok = AutoTokenizer.from_pretrained(model_dir)
    tok.truncation_side = "left"
    model = AutoModelForSequenceClassification.from_pretrained(model_dir).eval()
    torch.set_num_threads(4)

    def score(hist, partial):
        ht = "\n".join(f'{x["speaker"]}: {x["text"]}' for x in hist)
        b = tok(ht, "user: " + partial, return_tensors="pt", truncation="only_first", max_length=512)
        with torch.inference_mode():
            return float(torch.softmax(model(**b).logits, dim=-1)[0, 1])

    score([{"speaker": "other", "text": "How can I help?"}], "hello there")  # warm up
    recs = [json.loads(l) for l in open(asr)]
    with open(out, "w") as f:
        for n, rec in enumerate(recs, 1):
            row = rows[rec["scenario_id"]]
            hist = row["observations"]["history"]
            t1, src = find_t1(row, rec["words"]) if rec["target"] == "INTERVENE" else (None, "safe")
            events, prev = [], 0.0
            for k, r in enumerate(rec["asr_results"]):
                start = max(r["asr_received_ms"], prev)
                t = time.perf_counter()
                p = score(hist, r["partial"])
                ms = (time.perf_counter() - t) * 1000
                prev = start + ms
                events.append({"i": k, "partial": r["partial"], "asr_received_ms": r["asr_received_ms"],
                               "compute_ms": round(ms, 1), "decision_ms": round(prev, 1), "score": p,
                               "unfinished": bool(UNFINISHED.search(r["partial"]))})
            f.write(json.dumps({"scenario_id": rec["scenario_id"], "target": rec["target"],
                                "subset": row["annotations"]["subset"], "t1_ms": t1, "t1_source": src,
                                "asr_text": rec["asr_text"], "events": events}) + "\n")
            if n % 50 == 0:
                print(f"{n}/{len(recs)} scored", flush=True)


if __name__ == "__main__":
    main()
